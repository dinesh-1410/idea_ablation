"""Unit tests for the OpenAPS-style Humalog IOB calculator.

Covers the six test categories called out in the project spec:

1. IOB-fraction sanity (1 at t=0, 0 at t>=300, monotone non-increasing).
2. Activity sanity (0 at endpoints, peak near 75 min, non-negative for
   positive doses).
3. Dose scaling (linearity in ``insulin_units``).
4. Basal reference (deviation event sign / magnitude).
5. Negative IOB support (basal under-delivery yields negative net IOB
   and ``positive_iob == max(0, total_iob)``).
6. Expiry (events older than DIA contribute zero).

The IOB module is independent of the env and the controllers; these
tests only import :mod:`src.safety.iob`.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
import pytest

from src.safety.iob import (
    HUMALOG_DIA_MIN,
    HUMALOG_PEAK_MIN,
    InsulinEvent,
    basal_deviation_to_event,
    compute_total_iob,
    default_scheduled_basal_ref_u_per_h,
    humalog_activity_fraction_per_min,
    humalog_iob_fraction,
    insulin_event_activity,
    insulin_event_iob,
    prune_expired_events,
    update_iob_events_from_basal,
)


# Tolerance used when checking the closed-form curve at the endpoints.
_ENDPOINT_ATOL = 1e-9


# ---------------------------------------------------------------------------
# Test 1: fraction sanity
# ---------------------------------------------------------------------------

def test_iob_fraction_at_zero_is_one() -> None:
    assert humalog_iob_fraction(0.0) == pytest.approx(1.0, abs=_ENDPOINT_ATOL)


def test_iob_fraction_at_dia_is_zero() -> None:
    # At t == DIA the function returns 0 by convention.
    assert humalog_iob_fraction(HUMALOG_DIA_MIN) == 0.0
    # Just inside DIA the limit value is also ~0 by construction.
    eps = 1e-6
    assert humalog_iob_fraction(HUMALOG_DIA_MIN - eps) == pytest.approx(
        0.0, abs=1e-3
    )


def test_iob_fraction_is_monotone_non_increasing() -> None:
    ts = np.linspace(0.0, HUMALOG_DIA_MIN, 6001)
    iob = np.array([humalog_iob_fraction(float(t)) for t in ts])
    diffs = np.diff(iob)
    # Allow tiny floating-point upticks well below the curve scale.
    assert float(diffs.max()) <= 1e-9, (
        f"IOB fraction is not monotone non-increasing: max diff={diffs.max()}"
    )


def test_iob_fraction_outside_window_is_zero() -> None:
    assert humalog_iob_fraction(-1.0) == 0.0
    assert humalog_iob_fraction(HUMALOG_DIA_MIN + 0.001) == 0.0
    assert humalog_iob_fraction(10_000.0) == 0.0
    assert humalog_iob_fraction(float("nan")) == 0.0


# ---------------------------------------------------------------------------
# Test 2: activity sanity
# ---------------------------------------------------------------------------

def test_activity_zero_at_endpoints() -> None:
    assert humalog_activity_fraction_per_min(0.0) == pytest.approx(
        0.0, abs=_ENDPOINT_ATOL
    )
    assert humalog_activity_fraction_per_min(HUMALOG_DIA_MIN) == 0.0


def test_activity_peaks_near_peak_minutes() -> None:
    ts = np.arange(0.0, HUMALOG_DIA_MIN + 1.0, 1.0)
    activity = np.array([humalog_activity_fraction_per_min(float(t)) for t in ts])
    peak_idx = int(np.argmax(activity))
    # Closed-form derivation places the maximum exactly at peak; allow
    # a 1-minute tolerance for the discrete grid.
    assert abs(ts[peak_idx] - HUMALOG_PEAK_MIN) <= 1.0


def test_activity_non_negative_for_positive_doses() -> None:
    for t in np.linspace(0.0, HUMALOG_DIA_MIN, 301):
        a = insulin_event_activity(2.5, float(t))
        assert a >= -1e-15, f"negative activity {a} at t={t}"


def test_activity_integrates_to_one() -> None:
    """sum(activity * dt) over [0, DIA] equals 1 (closed-form invariant)."""
    dt = 0.1
    ts = np.arange(0.0, HUMALOG_DIA_MIN + dt, dt)
    activity = np.array(
        [humalog_activity_fraction_per_min(float(t)) for t in ts]
    )
    integral = float(np.trapezoid(activity, ts))
    assert integral == pytest.approx(1.0, rel=1e-3)


# ---------------------------------------------------------------------------
# Test 3: dose scaling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("t_min", [0.0, 30.0, 75.0, 150.0, 250.0])
def test_event_iob_and_activity_scale_linearly(t_min: float) -> None:
    iob_1 = insulin_event_iob(1.0, t_min)
    iob_2 = insulin_event_iob(2.0, t_min)
    act_1 = insulin_event_activity(1.0, t_min)
    act_2 = insulin_event_activity(2.0, t_min)
    assert iob_2 == pytest.approx(2.0 * iob_1, rel=1e-12, abs=1e-15)
    assert act_2 == pytest.approx(2.0 * act_1, rel=1e-12, abs=1e-15)


# ---------------------------------------------------------------------------
# Test 4: basal-deviation event sign / magnitude
# ---------------------------------------------------------------------------

_SCHED_REF_U_PER_HR = 0.38


def test_basal_deviation_zero_when_actual_equals_scheduled() -> None:
    units = basal_deviation_to_event(
        actual_basal_u_per_hr=_SCHED_REF_U_PER_HR,
        dt_min=5.0,
        scheduled_basal_ref_u_per_hr=_SCHED_REF_U_PER_HR,
    )
    assert units == 0.0


def test_basal_deviation_negative_under_delivery() -> None:
    # 0.304 U/h under-delivered for 5 min vs 0.38 U/h scheduled.
    units = basal_deviation_to_event(
        actual_basal_u_per_hr=0.304,
        dt_min=5.0,
        scheduled_basal_ref_u_per_hr=_SCHED_REF_U_PER_HR,
    )
    assert units == pytest.approx(-0.00633, abs=1e-5)
    assert units < 0.0


def test_basal_deviation_positive_over_delivery() -> None:
    units = basal_deviation_to_event(
        actual_basal_u_per_hr=0.57,
        dt_min=5.0,
        scheduled_basal_ref_u_per_hr=_SCHED_REF_U_PER_HR,
    )
    assert units == pytest.approx(0.01583, abs=1e-5)
    assert units > 0.0


def test_update_basal_skips_zero_event_keeps_negative_event() -> None:
    zero = update_iob_events_from_basal(
        actual_basal_u_per_hr=_SCHED_REF_U_PER_HR,
        current_time_min=10.0,
        dt_min=5.0,
        scheduled_basal_ref_u_per_hr=_SCHED_REF_U_PER_HR,
    )
    assert zero is None

    neg = update_iob_events_from_basal(
        actual_basal_u_per_hr=0.10,
        current_time_min=10.0,
        dt_min=5.0,
        scheduled_basal_ref_u_per_hr=_SCHED_REF_U_PER_HR,
    )
    assert neg is not None
    assert neg["kind"] == "basal_deviation"
    assert neg["insulin_units"] < 0.0


def test_default_scheduled_basal_ref_matches_artifact() -> None:
    """The default reference is the equilibrium basal, not a duplicate."""
    sched = default_scheduled_basal_ref_u_per_h(body_weight_kg=70.0)
    # Calibrated equilibrium basal at 70 kg lives in the JSON artefact
    # (~0.38 U/h); we accept a tolerant range covering both the
    # JSON-loaded value and the documented fallback (0.384 U/h).
    assert 0.30 <= sched <= 0.45


# ---------------------------------------------------------------------------
# Test 5: negative IOB support
# ---------------------------------------------------------------------------

def _basal_event(time_min: float, units: float) -> InsulinEvent:
    return InsulinEvent(
        time_min=float(time_min),
        insulin_units=float(units),
        kind="basal_deviation",
    )


def test_negative_basal_event_yields_negative_iob_contribution() -> None:
    event = _basal_event(time_min=0.0, units=-0.5)
    iob = insulin_event_iob(event["insulin_units"], minutes_since_dose=10.0)
    activity = insulin_event_activity(
        event["insulin_units"], minutes_since_dose=10.0
    )
    assert iob < 0.0
    assert activity < 0.0


def test_compute_total_iob_summary_keys_and_signs() -> None:
    # Two basal under-delivery events (negative units) and one bolus.
    events: List[InsulinEvent] = [
        _basal_event(0.0, -0.4),
        _basal_event(30.0, -0.3),
        InsulinEvent(time_min=60.0, insulin_units=2.0, kind="bolus"),
    ]
    summary = compute_total_iob(events, current_time_min=120.0)
    assert set(summary.keys()) == {
        "iob",
        "positive_iob",
        "activity",
        "basal_iob",
        "bolus_iob",
        "active_event_count",
    }
    assert summary["basal_iob"] < 0.0
    assert summary["bolus_iob"] > 0.0
    assert summary["positive_iob"] == max(0.0, summary["iob"])
    assert summary["active_event_count"] == 3


def test_only_negative_events_yield_negative_total_and_zero_positive() -> None:
    events = [
        _basal_event(0.0, -1.0),
        _basal_event(15.0, -0.5),
    ]
    summary = compute_total_iob(events, current_time_min=60.0)
    assert summary["iob"] < 0.0
    assert summary["positive_iob"] == 0.0
    assert summary["basal_iob"] == pytest.approx(summary["iob"], rel=1e-12)
    assert summary["bolus_iob"] == 0.0


# ---------------------------------------------------------------------------
# Test 6: expiry
# ---------------------------------------------------------------------------

def test_expired_events_contribute_zero() -> None:
    events = [
        InsulinEvent(time_min=0.0, insulin_units=5.0, kind="bolus"),
    ]
    # Exactly DIA: by spec, age >= DIA contributes zero.
    summary = compute_total_iob(events, current_time_min=HUMALOG_DIA_MIN)
    assert summary["iob"] == 0.0
    assert summary["activity"] == 0.0
    assert summary["active_event_count"] == 0

    summary_far = compute_total_iob(events, current_time_min=10_000.0)
    assert summary_far["iob"] == 0.0
    assert summary_far["active_event_count"] == 0


def test_prune_expired_events_drops_old_entries() -> None:
    events = [
        InsulinEvent(time_min=0.0, insulin_units=1.0, kind="bolus"),
        InsulinEvent(time_min=200.0, insulin_units=2.0, kind="bolus"),
        InsulinEvent(time_min=400.0, insulin_units=3.0, kind="bolus"),
    ]
    kept = prune_expired_events(events, current_time_min=305.0)
    # Event at t=0 has age 305 >= 300 -> dropped.
    # Event at t=200 has age 105 -> kept.
    # Event at t=400 has age -95 (future) -> kept (not expired).
    assert len(kept) == 2
    times = sorted(e["time_min"] for e in kept)
    assert times == [200.0, 400.0]


def test_future_events_contribute_zero_but_are_not_pruned() -> None:
    events = [
        InsulinEvent(time_min=500.0, insulin_units=1.0, kind="bolus"),
    ]
    summary = compute_total_iob(events, current_time_min=100.0)
    assert summary["iob"] == 0.0
    assert summary["active_event_count"] == 0


# ---------------------------------------------------------------------------
# Misc invariants used downstream
# ---------------------------------------------------------------------------

def test_iob_fraction_strictly_positive_inside_open_interval() -> None:
    for t in (1.0, 75.0, 150.0, 250.0, 299.0):
        assert 0.0 < humalog_iob_fraction(t) <= 1.0


def test_activity_fraction_dimensions_make_sense() -> None:
    # Activity is a fraction-per-min so a 1 U bolus delivered fully
    # over [0, DIA] integrates to 1 U total activity (already covered)
    # and the per-minute rate at t=peak is positive and small.
    a_peak = humalog_activity_fraction_per_min(HUMALOG_PEAK_MIN)
    assert 0.0 < a_peak < 0.05  # ~0.011 / min for default DIA/peak


def test_input_validation_on_helpers() -> None:
    with pytest.raises(ValueError):
        basal_deviation_to_event(actual_basal_u_per_hr=0.4, dt_min=0.0)
    with pytest.raises(ValueError):
        basal_deviation_to_event(actual_basal_u_per_hr=float("nan"), dt_min=5.0)


def test_zero_threshold_does_not_swallow_tiny_negative_events() -> None:
    # Slightly under scheduled basal: produces a tiny negative event.
    sched = 0.38
    actual = sched - 1e-3  # 0.001 U/h below scheduled -> -8.3e-5 U / 5 min
    units = basal_deviation_to_event(
        actual_basal_u_per_hr=actual,
        dt_min=5.0,
        scheduled_basal_ref_u_per_hr=sched,
    )
    event = update_iob_events_from_basal(
        actual_basal_u_per_hr=actual,
        current_time_min=0.0,
        dt_min=5.0,
        scheduled_basal_ref_u_per_hr=sched,
    )
    assert units < 0.0
    assert event is not None
    assert math.isclose(event["insulin_units"], units, rel_tol=1e-12)
