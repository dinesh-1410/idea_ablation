"""Unit tests for :mod:`src.envs.reward` (insulin RL cost / reward)."""
from __future__ import annotations

import math

import pytest

from src.envs.reward import TERMINAL_PENALTY, compute_reward, kovatchev_f


def _no_insulin_no_smooth(g: float) -> dict:
    _, _, info = compute_reward(
        glucose_mgdl=g,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    return info


def test_glucose_only_near_zero_at_110_scheduled_basal_no_action_change() -> None:
    """G ~110 mg/dL, m=1, b=0, no smoothness: cost near zero."""
    r, terminated, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert not terminated
    assert info["failure_reason"] is None
    assert info["smoothness_cost"] == 0.0
    assert info["excess_insulin_cost"] == 0.0
    assert info["glucose_cost"] == pytest.approx(0.00017774630280357876, abs=1e-9)
    assert info["total_cost"] is not None
    assert info["total_cost"] < 0.01
    assert pytest.approx(r, rel=0, abs=0.001) == -info["total_cost"]


@pytest.mark.parametrize(
    "g,expected_cg",
    [
        (40.0, 30.051675467661923),
        (50.0, 6.4750044545257435),
        (54.0, 3.184613647682042),
        (60.0, 1.3075810237154644),
        (70.0, 0.07755205570609446),
        (110.0, 0.00017774630280357876),
        (180.0, 0.07729311510542555),
        (200.0, 0.12421074653575583),
        (250.0, 0.3243619966662121),
        (300.0, 1.2711525283018812),
        (350.0, 3.596553371176028),
        (450.0, 12.374377026054844),
    ],
)
def test_glucose_only_cost_reference_table(g: float, expected_cg: float) -> None:
    info = _no_insulin_no_smooth(g)
    assert info["glucose_cost"] == pytest.approx(expected_cg, rel=0, abs=1e-9)
    assert info["total_cost"] == pytest.approx(expected_cg, rel=0, abs=1e-9)


def test_cost_at_54_mgdl_matches_reference() -> None:
    """At G=54, below-54 term zero; below-70 active; scheduled basal."""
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
    assert info["below_70_cost"] == pytest.approx(3.0, rel=0, abs=1e-9)
    assert info["above_180_cost"] == 0.0
    assert info["above_250_cost"] == 0.0
    assert info["excess_insulin_cost"] == 0.0
    assert info["smoothness_cost"] == 0.0
    assert info["glucose_cost"] == pytest.approx(3.184613647682042, rel=0, abs=1e-6)
    assert info["total_cost"] == pytest.approx(3.184613647682042, rel=0, abs=1e-6)
    assert r == pytest.approx(-3.184613647682042, rel=0, abs=1e-6)


def test_edge_thresholds_glucose_terms() -> None:
    """Exact thresholds: below-54/below-70/above-180/above-250 inactive at edges."""
    i70 = _no_insulin_no_smooth(70.0)
    assert i70["below_70_cost"] == 0.0

    i54 = _no_insulin_no_smooth(54.0)
    assert i54["below_54_cost"] == 0.0

    i180 = _no_insulin_no_smooth(180.0)
    assert i180["above_180_cost"] == 0.0

    i250 = _no_insulin_no_smooth(250.0)
    assert i250["above_250_cost"] == 0.0
    assert i250["above_180_cost"] == pytest.approx(0.10, rel=0, abs=1e-12)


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
    assert i40["glucose_cost"] == pytest.approx(30.051675467661923, abs=1e-6)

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


def test_glucose_above_450_terminates_with_penalty() -> None:
    r, terminated, info = compute_reward(
        glucose_mgdl=451.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert terminated
    assert info["failure_reason"] == "glucose_above_450"
    assert r == pytest.approx(-float(info["total_cost"]) - TERMINAL_PENALTY)


def test_prolonged_below_54_six_steps() -> None:
    """Prolonged hypo uses consecutive counter (env increments only when G < 54)."""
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


def test_at_exactly_54_consecutive_counter_not_incremented_in_reward() -> None:
    """Reward logic treats prolonged_only via counter; G=54 has below_54_cost=0."""
    _, term, info = compute_reward(
        glucose_mgdl=54.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=5,
    )
    assert not term
    assert info["below_54_cost"] == 0.0


def test_scheduled_basal_excess_insulin_cost_zero() -> None:
    _, _, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert info["excess_insulin_cost"] == 0.0


def test_conservative_basal_m_0_8_excess_cost_zero() -> None:
    _, _, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=0.8,
        micro_bolus_u=0.0,
        prev_basal_multiplier=0.8,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert info["excess_insulin_u"] == 0.0
    assert info["excess_insulin_cost"] == 0.0


def test_suspend_m_0_excess_cost_zero() -> None:
    _, _, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=0.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=0.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    assert info["excess_insulin_u"] == 0.0
    assert info["excess_insulin_cost"] == 0.0


def test_max_action_excess_insulin_cost_exact() -> None:
    _, _, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=1.5,
        micro_bolus_u=0.20,
        prev_basal_multiplier=1.5,
        prev_micro_bolus_u=0.20,
        consecutive_below_54_steps=0,
    )
    assert info["excess_insulin_cost"] == pytest.approx(0.020, rel=0, abs=1e-12)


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


def test_reward_breakdown_present_and_negates_glucose_cost() -> None:
    _, _, info = compute_reward(
        glucose_mgdl=110.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    rb = info["reward_breakdown"]
    assert rb["iob_penalty_cost"] == 0.0
    assert rb["glucose_risk_penalty_cost"] == pytest.approx(float(info["risk_cost"]))
    assert rb["glucose_only_reward"] == pytest.approx(-float(info["glucose_cost"]))
    assert rb["terminal_penalty"] == 0.0


def test_reward_breakdown_on_terminal_path() -> None:
    r, _, info = compute_reward(
        glucose_mgdl=39.0,
        basal_multiplier=1.0,
        micro_bolus_u=0.0,
        prev_basal_multiplier=1.0,
        prev_micro_bolus_u=0.0,
        consecutive_below_54_steps=0,
    )
    rb = info["reward_breakdown"]
    assert rb["terminal_penalty"] == pytest.approx(float(TERMINAL_PENALTY))
    assert r < -float(TERMINAL_PENALTY)
