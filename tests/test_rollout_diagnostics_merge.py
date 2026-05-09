"""Unit tests for rollout diagnostic aggregation (no env / SB3)."""

from __future__ import annotations

import pytest

from src.rl.rollout_diagnostics import merge_rollout_diag_rows


def test_merge_rollout_diag_rows_pools_two_workers() -> None:
    rows = [
        {
            "steps": 100,
            "shield_hits": 10,
            "shield_intervention_rate": 0.1,
            "raw_n": 100,
            "raw_mean_basal": 0.80,
            "raw_std_basal": 0.05,
            "raw_mean_bolus": 0.01,
            "raw_std_bolus": 0.02,
            "safe_n": 100,
            "safe_mean_basal": 0.79,
            "safe_std_basal": 0.06,
            "safe_mean_bolus": 0.009,
            "safe_std_bolus": 0.019,
        },
        {
            "steps": 50,
            "shield_hits": 5,
            "shield_intervention_rate": 0.1,
            "raw_n": 50,
            "raw_mean_basal": 0.90,
            "raw_std_basal": 0.10,
            "raw_mean_bolus": 0.02,
            "raw_std_bolus": 0.04,
            "safe_n": 50,
            "safe_mean_basal": 0.91,
            "safe_std_basal": 0.11,
            "safe_mean_bolus": 0.021,
            "safe_std_bolus": 0.041,
        },
    ]
    out = merge_rollout_diag_rows(rows)
    assert out["rollout_agg_steps"] == 150.0
    assert out["rollout_shield_intervention_rate"] == pytest.approx(
        15 / 150
    )
    # Pooled raw basal mean: (100*0.8 + 50*0.9) / 150
    assert out["rollout_raw_mean_basal"] == pytest.approx(
        (80.0 + 45.0) / 150.0
    )


def test_merge_rollout_diag_rows_empty() -> None:
    assert merge_rollout_diag_rows([]) == {}
