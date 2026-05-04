"""Unit tests for the IOB-aware safety shield.

The shield wraps :class:`src.controllers.safety_shield.IOBSafetyShield`.
It enforces a single rule: clip the candidate basal so that
``max(0, projected_iob)`` stays at or below
:data:`DEFAULT_MAX_POSITIVE_NET_IOB_U`. Negative net IOB is allowed.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.controllers.safety_shield import (
    DEFAULT_MAX_POSITIVE_NET_IOB_U,
    IOBSafetyShield,
)
from src.envs.hovorka_env import HovorkaGymEnv
from src.safety.iob import HUMALOG_DIA_MIN, InsulinEvent, compute_total_iob


_SCHED_REF = 0.38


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
    """At basal multiplier=1.0 the env delivers conservative basal
    (~0.31 U/h), which is below the equilibrium reference (~0.38 U/h),
    so each step adds a *negative* basal-deviation event."""
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.31)
    env.reset(seed=0)
    n_steps = 6  # 30 minutes
    for _ in range(n_steps):
        obs, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert info["iob"]["iob"] < 0.0
    assert info["iob"]["bolus_iob"] == 0.0
    assert info["iob"]["basal_iob"] < 0.0
    assert info["iob"]["positive_iob"] == 0.0
    assert info["iob"]["active_event_count"] == n_steps


def test_env_with_attached_shield_clips_high_basal() -> None:
    # Construct a shield with a tiny cap so even moderate over-basal
    # exceeds it within a few steps.
    shield = IOBSafetyShield(
        max_positive_net_iob_u=0.05,
        scheduled_basal_ref_u_per_h=_SCHED_REF,
    )
    env = HovorkaGymEnv(
        conservative_basal_u_per_h=2.0,  # action=1.0 -> 2.0 U/h, way above ref
        safety_shield=shield,
    )
    env.reset(seed=0)
    n_steps = 4
    info = None
    for _ in range(n_steps):
        obs, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
        # Each step's commanded basal must be <= the shield's analytic
        # clip target (otherwise the projection would exceed the cap).
        assert info["shield_decision"] is not None
        assert info["shield_decision"]["clipped_u_per_h"] <= 2.0 + 1e-9
    assert info is not None
    # After several clipped steps the realised positive IOB stays at or
    # under the (tiny) cap, modulo the natural decay of older events.
    assert info["iob"]["positive_iob"] <= 0.05 + 1e-6


def test_env_iob_event_pruning_after_dia_window() -> None:
    """Events older than 300 min are pruned from the active list."""
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.31)
    env.reset(seed=0)
    n_steps = int(HUMALOG_DIA_MIN / 5) + 5  # > DIA
    for _ in range(n_steps):
        env.step(np.array([1.0], dtype=np.float32))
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
    obs, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    # The bolus shows up as positive bolus IOB; its decay is governed
    # by the OpenAPS curve.
    assert info["iob"]["bolus_iob"] > 1.0
    assert info["iob"]["bolus_iob"] <= 1.5 + 1e-9


def test_compute_total_iob_matches_env_summary() -> None:
    """The env-side summary equals a direct call on the event log."""
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.31)
    env.reset(seed=0)
    for _ in range(3):
        env.step(np.array([1.0], dtype=np.float32))
    direct = compute_total_iob(env.iob_events, env._t_min)
    via_env = env.current_iob_summary()
    assert direct == via_env
