"""Unit tests for :mod:`src.envs.reward` (final insulin RL cost / reward)."""
from __future__ import annotations

import math

import pytest

from src.envs.reward import TERMINAL_PENALTY, compute_reward, kovatchev_f


def test_glucose_only_near_zero_at_110_no_action_change() -> None:
    """Glucose ~110 mg/dL with zero smoothness should yield negligible cost."""
    r, terminated, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=0.8,
        micro_bolus_u=0.0,
        prev_basal_multiplier=0.8,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert not terminated
    assert info["failure_reason"] is None
    assert info["smoothness_cost"] == 0.0
    assert info["total_cost"] is not None
    assert info["total_cost"] < 0.01
    assert pytest.approx(r, rel=0, abs=0.001) == -info["total_cost"]


def test_cost_at_54_mgdl_approx_2_18() -> None:
    """At G=54, below-70 term is active; below-54 term is zero at exactly 54."""
    r, terminated, info = compute_reward(
        glucose_mgdl=54.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert not terminated
    assert info["below_54_cost"] == 0.0
    assert info["below_70_cost"] == pytest.approx(2.0, rel=0, abs=1e-9)
    assert info["total_cost"] == pytest.approx(2.184613647682042, rel=0, abs=1e-6)
    assert r == pytest.approx(-2.184613647682042, rel=0, abs=1e-6)


def test_clinical_threshold_strictly_below_40() -> None:
    r40, term40, i40 = compute_reward(
        glucose_mgdl=40.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert not term40
    assert i40["failure_reason"] is None

    r39, term39, i39 = compute_reward(
        glucose_mgdl=39.9,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert term39
    assert i39["failure_reason"] == "glucose_below_40"
    assert i39["terminal_penalty"] == TERMINAL_PENALTY
    assert r39 == pytest.approx(-float(i39["total_cost"]) - TERMINAL_PENALTY)


def test_glucose_above_450_terminates() -> None:
    _, terminated, info = compute_reward(
        glucose_mgdl=451.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert terminated
    assert info["failure_reason"] == "glucose_above_450"


def test_prolonged_below_54_six_steps() -> None:
    _, terminated, info = compute_reward(
        glucose_mgdl=50.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=6,
    )
    assert terminated
    assert info["failure_reason"] == "prolonged_below_54"


def test_full_action_jump_smoothness_cost() -> None:
    _, _, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=1.5,
        micro_bolus_u=0.20,
        prev_basal_multiplier=0.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert info["smoothness_cost"] == pytest.approx(0.10, rel=0, abs=1e-12)


def test_solver_failure() -> None:
    r, terminated, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
        solver_failed=True,
    )
    assert terminated
    assert r == pytest.approx(-TERMINAL_PENALTY)
    assert info["failure_reason"] == "solver_failure"
    assert info["terminal_penalty"] == TERMINAL_PENALTY


def test_invalid_glucose_non_positive() -> None:
    r, terminated, info = compute_reward(
        glucose_mgdl=0.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert terminated
    assert r == pytest.approx(-TERMINAL_PENALTY)
    assert info["failure_reason"] == "invalid_glucose"


def test_nan_glucose_is_solver_failure_path() -> None:
    r, terminated, info = compute_reward(
        glucose_mgdl=float("nan"),
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert terminated
    assert info["failure_reason"] == "solver_failure"
    assert r == pytest.approx(-TERMINAL_PENALTY)


def test_log_domain_uses_ln_not_log10() -> None:
    """Guard against accidental log10(G): f(110) should match natural log."""
    f = kovatchev_f(110.0)
    expected = 1.509 * ((math.log(110.0)) ** 1.084 - 5.381)
    assert f == pytest.approx(expected)
