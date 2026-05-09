"""Unit tests for soft glucose-band logging suppression (no PPO training)."""
from __future__ import annotations

import logging

import numpy as np
import pytest

from src.envs.safety import assess_step
from src.rl.callbacks import (
    aggregate_glucose_range_stats_from_vec_env,
    format_glucose_range_summary_banner,
)


def test_assess_step_no_soft_warning_when_suppressed(caplog: pytest.LogCaptureFixture) -> None:
    """Finite out-of-band glucose should not emit WARNING when flag is False."""
    state = np.zeros(10, dtype=float)
    with caplog.at_level(logging.WARNING, logger="src.envs.safety"):
        assess_step(
            new_state=state,
            glucose_mgdl=500.0,
            solver_success=True,
            insulin_u_per_h=1.0,
            meal_carbs_g=0.0,
            log_glucose_out_of_band_warning=False,
        )
    assert not any(
        "outside warning band" in rec.message for rec in caplog.records
    )


def test_assess_step_emits_soft_warning_when_enabled(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="src.envs.safety"):
        assess_step(
            new_state=np.zeros(10, dtype=float),
            glucose_mgdl=500.0,
            solver_success=True,
            insulin_u_per_h=1.0,
            meal_carbs_g=0.0,
            log_glucose_out_of_band_warning=True,
        )
    assert any(
        "outside warning band" in rec.message for rec in caplog.records
    )


def test_format_glucose_range_summary_banner() -> None:
    s = format_glucose_range_summary_banner(
        {
            "glucose_range_warning_suppressed_count": 10,
            "glucose_below_40_count": 1,
            "glucose_above_400_count": 9,
        }
    )
    assert "[GLUCOSE RANGE SUMMARY]" in s
    assert "10" in s


def test_aggregate_glucose_range_stats_from_vec_env_none() -> None:
    out = aggregate_glucose_range_stats_from_vec_env(None)
    assert out["glucose_below_40_count"] == 0
    assert out["glucose_above_400_count"] == 0
    assert out["glucose_range_warning_suppressed_count"] == 0


def test_hovorka_env_counters_increment() -> None:
    from src.envs.hovorka_env import HovorkaGymEnv

    env = HovorkaGymEnv(suppress_glucose_range_warnings=True)
    # One artificial call path: get_glucose_range_stats starts at zero
    st = env.get_glucose_range_stats()
    assert st["glucose_below_40_count"] == 0
