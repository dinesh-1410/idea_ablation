"""Safety shield tests.

Includes:

* Legacy OpenAPS positive-IOB cap via :class:`src.controllers.safety_shield.IOBSafetyShield`.
* Full RL insulin safety rules via :class:`src.safety.insulin_rl_safety_shield.InsulinRLSafetyShield`.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.controllers.safety_shield import (
    DEFAULT_MAX_POSITIVE_NET_IOB_U,
    IOBSafetyShield,
)
from src.envs.hovorka_env import HovorkaGymEnv
from src.safety.insulin_rl_safety_shield import (
    InsulinRLSafetyShield,
    InsulinRLSafetyShieldConfig,
)
from src.safety.iob import HUMALOG_DIA_MIN, InsulinEvent, compute_total_iob


_SCHED_REF = 0.38
_DT = 5.0


def _shield_apply(
    shield: InsulinRLSafetyShield,
    raw: tuple[float, float],
    glucose_mgdl: float,
    iob_current: float,
    *,
    recent: tuple[float, ...] = (),
) -> tuple[np.ndarray, dict]:
    safe, info = shield.apply(
        np.array(raw, dtype=np.float32),
        glucose_mgdl,
        iob_current,
        scheduled_basal_u_per_h=_SCHED_REF,
        dt_min=_DT,
        recent_glucose_history=list(recent) if recent else None,
    )
    return safe, info


def _bolus(time_min: float, units: float) -> InsulinEvent:
    return InsulinEvent(
        time_min=float(time_min), insulin_units=float(units), kind="bolus"
    )


# ---------------------------------------------------------------------------
# Pass-through behaviour (under cap)
# ---------------------------------------------------------------------------

def test_shield_passes_through_when_iob_well_below_cap() -> None:
    shield = IOBSafetyShield(scheduled_basal_ref_u_per_h=_SCHED_REF)
    decision = shield.clip_basal(
        candidate_u_per_h=0.5,
        current_time_min=0.0,
        dt_min=5.0,
        events=[],
    )
    assert decision.cap_hit is False
    assert decision.clipped_u_per_h == 0.5


def test_shield_does_not_clip_negative_iob() -> None:
    shield = IOBSafetyShield(scheduled_basal_ref_u_per_h=_SCHED_REF)
    decision = shield.clip_basal(
        candidate_u_per_h=0.0,
        current_time_min=0.0,
        dt_min=5.0,
        events=[],
    )
    assert decision.cap_hit is False
    assert decision.clipped_u_per_h == 0.0
    # Resulting projected IOB is negative (basal under-delivery vs ref).
    assert decision.projected_iob < 0.0


# ---------------------------------------------------------------------------
# Cap-clipping behaviour
# ---------------------------------------------------------------------------

def test_shield_clips_when_existing_bolus_iob_already_high() -> None:
    """Existing 6 U bolus at age=0 -> any positive-deviation candidate must be
    reduced so projected_iob <= 6 U."""
    shield = IOBSafetyShield(
        max_positive_net_iob_u=DEFAULT_MAX_POSITIVE_NET_IOB_U,
        scheduled_basal_ref_u_per_h=_SCHED_REF,
    )
    events = [_bolus(time_min=0.0, units=6.0)]  # 6 U just delivered
    candidate = 5.0  # U/h, far above scheduled
    decision = shield.clip_basal(
        candidate_u_per_h=candidate,
        current_time_min=0.0,
        dt_min=5.0,
        events=events,
    )
    assert decision.cap_hit is True
    assert decision.clipped_u_per_h <= candidate
    # Projection after clipping must respect the cap (within tiny FP noise).
    assert decision.projected_iob_after_clip <= DEFAULT_MAX_POSITIVE_NET_IOB_U + 1e-9


def test_clipped_basal_drops_to_scheduled_when_existing_iob_at_cap() -> None:
    """If existing IOB already sits at the cap, the shield reduces basal to
    at most the scheduled reference (zero deviation event)."""
    shield = IOBSafetyShield(scheduled_basal_ref_u_per_h=_SCHED_REF)
    events = [_bolus(time_min=0.0, units=DEFAULT_MAX_POSITIVE_NET_IOB_U)]
    decision = shield.clip_basal(
        candidate_u_per_h=2.0,
        current_time_min=0.0,
        dt_min=5.0,
        events=events,
    )
    assert decision.cap_hit is True
    assert decision.clipped_u_per_h == pytest.approx(_SCHED_REF, abs=1e-9)


def test_clipped_basal_floored_at_min_when_existing_iob_above_cap() -> None:
    shield = IOBSafetyShield(
        scheduled_basal_ref_u_per_h=_SCHED_REF,
        min_basal_u_per_h=0.0,
    )
    # 8 U existing > 6 U cap; the shield wants negative basal but is
    # floored to 0.
    events = [_bolus(time_min=0.0, units=8.0)]
    decision = shield.clip_basal(
        candidate_u_per_h=1.0,
        current_time_min=0.0,
        dt_min=5.0,
        events=events,
    )
    assert decision.cap_hit is True
    assert decision.clipped_u_per_h == 0.0


def test_shield_input_validation() -> None:
    shield = IOBSafetyShield(scheduled_basal_ref_u_per_h=_SCHED_REF)
    with pytest.raises(ValueError):
        shield.clip_basal(
            candidate_u_per_h=-0.1,
            current_time_min=0.0,
            dt_min=5.0,
            events=[],
        )
    with pytest.raises(ValueError):
        shield.clip_basal(
            candidate_u_per_h=0.5,
            current_time_min=0.0,
            dt_min=0.0,
            events=[],
        )


# ---------------------------------------------------------------------------
# Env integration
# ---------------------------------------------------------------------------

def test_env_exposes_iob_summary_and_equilibrium_basal() -> None:
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.4)
    obs, info = env.reset(seed=0)
    assert "iob" in info
    assert info["iob"]["iob"] == 0.0
    assert info["iob"]["active_event_count"] == 0
    assert "equilibrium_basal_u_per_h" in info
    assert info["equilibrium_basal_u_per_h"] > 0.0


def test_env_records_basal_deviation_event_per_step() -> None:
    """At basal multiplier=0.5 the env delivers ~0.5 * 0.38 = 0.19 U/h,
    below the equilibrium reference (~0.38 U/h), so each step adds a
    *negative* basal-deviation event."""
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.31)
    env.reset(seed=0)
    n_steps = 6  # 30 minutes
    for _ in range(n_steps):
        obs, _, _, _, info = env.step(np.array([0.5, 0.0], dtype=np.float32))
    assert info["iob"]["iob"] < 0.0
    assert info["iob"]["bolus_iob"] == 0.0
    assert info["iob"]["basal_iob"] < 0.0
    assert info["iob"]["positive_iob"] == 0.0
    assert info["iob"]["active_event_count"] == n_steps


def test_env_with_attached_shield_clips_high_basal() -> None:
    # A tight cap means even at the env's max basal multiplier (1.5)
    # the shield must clip within a few steps.
    shield = IOBSafetyShield(
        max_positive_net_iob_u=0.05,
        scheduled_basal_ref_u_per_h=_SCHED_REF,
    )
    env = HovorkaGymEnv(
        conservative_basal_u_per_h=0.4,
        safety_shield=shield,
    )
    env.reset(seed=0)
    n_steps = 6
    info = None
    saw_clip = False
    for _ in range(n_steps):
        obs, _, _, _, info = env.step(np.array([1.5, 0.0], dtype=np.float32))
        assert info["shield_decision"] is not None
        if info["shield_decision"]["cap_hit"]:
            saw_clip = True
    assert info is not None
    assert saw_clip, "Tight cap should have triggered at least one clip"
    # After several clipped steps the realised positive IOB stays at or
    # under the (tiny) cap, modulo the natural decay of older events.
    assert info["iob"]["positive_iob"] <= 0.05 + 1e-6


def test_env_iob_event_pruning_after_dia_window() -> None:
    """Events older than 300 min are pruned from the active list."""
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.31)
    env.reset(seed=0)
    n_steps = int(HUMALOG_DIA_MIN / 5) + 5  # > DIA
    for _ in range(n_steps):
        env.step(np.array([1.0, 0.0], dtype=np.float32))
    # The internal log holds only events whose age < DIA at current t.
    summary = env.current_iob_summary()
    # At least the most recent ~60 events (300 min / 5 min) are still
    # contributing; nothing older should remain in the event log.
    for event in env.iob_events:
        assert env._t_min - event["time_min"] < HUMALOG_DIA_MIN
    assert summary["active_event_count"] == len(env.iob_events)


def test_env_add_insulin_event_registers_bolus_iob() -> None:
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.31)
    env.reset(seed=0)
    env.add_insulin_event(units=1.5, kind="meal_bolus")
    obs, _, _, _, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
    # The bolus shows up as positive bolus IOB; its decay is governed
    # by the OpenAPS curve.
    assert info["iob"]["bolus_iob"] > 1.0
    assert info["iob"]["bolus_iob"] <= 1.5 + 1e-9


def test_compute_total_iob_matches_env_summary() -> None:
    """The env-side summary equals a direct call on the event log."""
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.31)
    env.reset(seed=0)
    for _ in range(3):
        env.step(np.array([1.0, 0.0], dtype=np.float32))
    direct = compute_total_iob(env.iob_events, env._t_min)
    via_env = env.current_iob_summary()
    assert direct == via_env


# ---------------------------------------------------------------------------
# InsulinRLSafetyShield (glucose rules + IOB step ceiling)
# ---------------------------------------------------------------------------


def test_invalid_action_sanitized() -> None:
    shield = InsulinRLSafetyShield()
    safe, info = _shield_apply(shield, (float("nan"), float("inf")), 110.0, 0.0)
    assert np.all(np.isfinite(safe))
    assert 0.0 <= safe[0] <= 1.5
    assert 0.0 <= safe[1] <= 0.20
    assert "invalid_action_sanitized" in info["shield_reasons"]


def test_action_clipping() -> None:
    shield = InsulinRLSafetyShield()
    # Use G >= 250 so the micro cap (0.20) matches the env maximum after clipping.
    safe, info = _shield_apply(shield, (-1.0, 5.0), 260.0, 0.0)
    assert safe[0] == pytest.approx(0.0, abs=1e-6)
    assert safe[1] == pytest.approx(0.20, abs=1e-6)
    assert "action_clipped" in info["shield_reasons"]


def test_micro_bolus_zero_below_140() -> None:
    shield = InsulinRLSafetyShield()
    safe, info = _shield_apply(shield, (1.0, 0.15), 139.0, 0.0)
    assert safe[1] == pytest.approx(0.0, abs=1e-9)
    assert "micro_bolus_zero_below_140" in info["shield_reasons"]


def test_micro_bolus_caps_140_180() -> None:
    shield = InsulinRLSafetyShield()
    safe, info = _shield_apply(shield, (1.0, 0.20), 160.0, 0.0)
    assert safe[1] == pytest.approx(0.05, abs=1e-9)
    assert "micro_bolus_cap_140_180" in info["shield_reasons"]


def test_micro_bolus_caps_180_250() -> None:
    shield = InsulinRLSafetyShield()
    safe, info = _shield_apply(shield, (1.0, 0.20), 200.0, 0.0)
    assert safe[1] == pytest.approx(0.10, abs=1e-9)
    assert "micro_bolus_cap_180_250" in info["shield_reasons"]


def test_micro_bolus_cap_above_250_unchanged() -> None:
    shield = InsulinRLSafetyShield()
    safe, info = _shield_apply(shield, (1.0, 0.20), 260.0, 0.0)
    assert safe[1] == pytest.approx(0.20, abs=1e-9)


def test_severe_low_does_not_terminate() -> None:
    shield = InsulinRLSafetyShield()
    safe, info = _shield_apply(shield, (1.2, 0.05), 50.0, 0.0)
    assert safe[0] == pytest.approx(0.0, abs=1e-9)
    assert safe[1] == pytest.approx(0.0, abs=1e-9)
    assert "severe_low_insulin_shutoff" in info["shield_reasons"]
    assert "terminated" not in info


def test_low_glucose_basal_limited() -> None:
    shield = InsulinRLSafetyShield()
    safe, info = _shield_apply(shield, (1.2, 0.10), 65.0, 0.0)
    assert safe[0] == pytest.approx(0.5, abs=1e-9)
    assert safe[1] == pytest.approx(0.0, abs=1e-9)
    assert "low_glucose_basal_limited" in info["shield_reasons"]


def test_low_glucose_does_not_force_full_shutdown() -> None:
    shield = InsulinRLSafetyShield()
    safe, _ = _shield_apply(shield, (1.2, 0.05), 65.0, 0.0)
    assert safe[0] == pytest.approx(0.5, abs=1e-9)


def test_post_severe_low_lockout() -> None:
    shield = InsulinRLSafetyShield()
    hist = (100.0, 52.0, 90.0)
    safe, info = _shield_apply(
        shield, (1.0, 0.08), 100.0, 0.0, recent=hist
    )
    assert safe[1] == pytest.approx(0.0, abs=1e-9)
    assert float(safe[0]) <= 0.5 + 1e-9
    assert "post_severe_low_lockout" in info["shield_reasons"]


def test_no_post_low_lockout_after_mild_low_only() -> None:
    shield = InsulinRLSafetyShield()
    hist = (72.0, 65.0, 68.0)
    safe, info = _shield_apply(
        shield, (1.0, 0.08), 255.0, 0.0, recent=hist
    )
    assert safe[0] == pytest.approx(1.0, abs=1e-6)
    assert safe[1] == pytest.approx(0.08, abs=1e-6)
    assert "post_severe_low_lockout" not in info["shield_reasons"]


def test_iob_projection_reduces_micro_bolus_first() -> None:
    cfg = InsulinRLSafetyShieldConfig(iob_max_u=6.0)
    shield = InsulinRLSafetyShield(cfg)
    dt_h = _DT / 60.0
    m, b = 0.5, 0.15
    basal_u = m * _SCHED_REF * dt_h
    remaining = 0.14
    proposed = basal_u + b
    excess = proposed - remaining
    iob_current = 6.0 - remaining
    # G >= 250 keeps b=0.15 through micro-by-glucose rules.
    safe, info = _shield_apply(shield, (m, b), 255.0, iob_current)
    assert safe[0] == pytest.approx(m, abs=1e-6)
    assert safe[1] == pytest.approx(b - excess, abs=1e-6)
    assert "iob_ceiling_projection" in info["shield_reasons"]


def test_iob_projection_reduces_basal_after_micro_bolus_zero() -> None:
    cfg = InsulinRLSafetyShieldConfig(iob_max_u=6.0)
    shield = InsulinRLSafetyShield(cfg)
    dt_h = _DT / 60.0
    remaining = 0.02
    iob_current = 6.0 - remaining
    m, b = 1.0, 0.05
    basal_u = m * _SCHED_REF * dt_h
    excess = basal_u + b - remaining
    micro_red = min(b, excess)
    basal_after = basal_u - (excess - micro_red)
    m_expected = basal_after / (_SCHED_REF * dt_h)
    safe, info = _shield_apply(shield, (m, b), 200.0, iob_current)
    assert safe[1] == pytest.approx(0.0, abs=1e-6)
    assert safe[0] == pytest.approx(m_expected, abs=1e-4)
    assert "iob_ceiling_projection" in info["shield_reasons"]


def test_iob_projection_already_exceeded() -> None:
    shield = InsulinRLSafetyShield()
    safe, info = _shield_apply(shield, (1.0, 0.10), 200.0, 6.0)
    assert safe[0] == pytest.approx(0.0, abs=1e-9)
    assert safe[1] == pytest.approx(0.0, abs=1e-9)
    assert "iob_ceiling_already_exceeded" in info["shield_reasons"]
    assert "iob_ceiling_projection" in info["shield_reasons"]


def test_info_logging() -> None:
    shield = InsulinRLSafetyShield()
    _, info = _shield_apply(shield, (-5.0, 1.0), 110.0, 0.0)
    assert "raw_action" in info
    assert "shielded_action" in info
    assert "shield_intervened" in info
    assert "shield_reasons" in info
    assert info["shield_intervened"] is True


def test_env_new_safety_shield_integration_raw_vs_delivered() -> None:
    """Severe low does not terminate from shield; obs reflects delivered action."""
    shield = InsulinRLSafetyShield()
    env = HovorkaGymEnv(
        conservative_basal_u_per_h=0.4,
        safety_shield=shield,
        max_episode_steps=288,
    )
    env.reset(seed=0, options={"initial_glucose_mgdl": 50.0})

    act = np.array([1.5, 0.20], dtype=np.float32)
    obs1, _, terminated, truncated, info = env.step(act)

    assert "safety_shield" in info
    assert info["safety_shield"]["raw_action"][0] == pytest.approx(1.5, abs=1e-4)
    assert info["safety_shield"]["raw_action"][1] == pytest.approx(0.20, abs=1e-4)
    assert info["delivered_basal_multiplier"] == pytest.approx(0.0, abs=1e-6)
    assert info["delivered_micro_bolus_u"] == pytest.approx(0.0, abs=1e-6)
    assert not terminated
    assert not truncated

    obs2, _, _, _, _ = env.step(np.array([1.0, 0.05], dtype=np.float32))
    assert obs1[4] == pytest.approx(0.0, abs=1e-4)
    _ = obs2
