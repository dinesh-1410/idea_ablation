"""OpenAPS-style insulin-on-board (IOB) calculator for rapid-acting insulin.

This module implements the *exponential* OpenAPS IOB / activity curve
parameterised for Humalog-like rapid-acting insulin (DIA = 300 min,
peak = 75 min). It deliberately does **not** use a linear decay model.

Net IOB convention
------------------
IOB is computed *net of scheduled basal*: the simulator's drift-free
fasting equilibrium basal rate is the OpenAPS "scheduled basal", and
only **deviations** from that rate are converted into basal events fed
to this calculator. Scheduled basal itself is *not* counted as extra
IOB. Negative IOB is allowed and represents prior under-delivery
relative to the equilibrium reference.

The scheduled basal reference is **not** duplicated here; it is read
from the existing simulator artefact at
:func:`src.envs.hovorka_env.load_equilibrium_basal_u_per_h` (per-kg
field ``equilibrium_basal_u_per_kg_h`` in
``artifacts/nominal_basal.json``, ≈ 0.384 U/h at 70 kg).

Math (OpenAPS exponential model)
--------------------------------
Let ``end = DIA``, ``peak`` (both in minutes). For ``0 <= t < end`` define::

    tau = peak * (1 - peak / end) / (1 - 2 * peak / end)
    a   = 2 * tau / end
    S   = 1 / (1 - a + (1 + a) * exp(-end / tau))

Activity fraction per minute (units of 1 / min, integrates to 1 over
``[0, end]``)::

    activity(t) = (S / tau**2) * t * (1 - t / end) * exp(-t / tau)

Remaining IOB fraction (1 at ``t = 0``, 0 at ``t = end``)::

    iob(t) = 1 - S * (1 - a) * (
        (t**2 / (tau * end * (1 - a)) - t / tau - 1) * exp(-t / tau) + 1
    )

For ``t < 0`` everything is zero (event has not happened yet); for
``t >= end`` everything is zero (insulin has fully decayed).

Event representation
--------------------
Each insulin event is a small dict with the canonical keys::

    {
        "time_min": float,                # absolute episode time
        "insulin_units": float,           # signed; basal events may be < 0
        "kind": "bolus" | "basal_deviation" | "meal_bolus" | "correction",
    }

Disclaimer: academic simulation-only research code; not a medical
device.
"""
from __future__ import annotations

import logging
import math
from typing import Iterable, List, Optional, Sequence, TypedDict

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Curve parameters
# ---------------------------------------------------------------------------

HUMALOG_DIA_MIN: float = 300.0
"""Default duration of insulin action for Humalog-like rapid-acting (min)."""

HUMALOG_PEAK_MIN: float = 75.0
"""Default peak-activity time for Humalog-like rapid-acting (min)."""

VALID_EVENT_KINDS: tuple = (
    "bolus",
    "basal_deviation",
    "meal_bolus",
    "correction",
)
"""Allowed values for the ``"kind"`` field on an insulin event dict."""

_DEFAULT_BODY_WEIGHT_KG: float = 70.0
"""Reference adult body weight (kg) used when callers do not supply one."""

_ZERO_EVENT_THRESHOLD_U: float = 1e-12
"""Magnitudes below this (in U) are treated as exact zero for storage."""


class InsulinEvent(TypedDict):
    """Canonical insulin-event record consumed by :func:`compute_total_iob`."""

    time_min: float
    insulin_units: float
    kind: str


# ---------------------------------------------------------------------------
# Curve coefficients (cached for the default DIA/peak)
# ---------------------------------------------------------------------------

def _curve_coeffs(
    dia_min: float = HUMALOG_DIA_MIN,
    peak_min: float = HUMALOG_PEAK_MIN,
) -> tuple:
    """Return ``(tau, a, S, end)`` for the OpenAPS exponential model.

    Closed form derived in the module docstring. ``end = dia_min`` is
    returned alongside for convenience.
    """
    end = float(dia_min)
    peak = float(peak_min)
    if not (0.0 < peak < end / 2.0):
        raise ValueError(
            "OpenAPS exponential model requires 0 < peak < dia/2; "
            f"got peak={peak}, dia={end}"
        )
    tau = peak * (1.0 - peak / end) / (1.0 - 2.0 * peak / end)
    a = 2.0 * tau / end
    S = 1.0 / (1.0 - a + (1.0 + a) * math.exp(-end / tau))
    return tau, a, S, end


_TAU, _A, _S, _END = _curve_coeffs()


# ---------------------------------------------------------------------------
# IOB / activity fractions
# ---------------------------------------------------------------------------

def humalog_iob_fraction(minutes_since_dose: float) -> float:
    """Remaining IOB fraction from a 1 U event of age ``minutes_since_dose``.

    Returns 1 at ``t = 0``, 0 outside ``[0, DIA]``, and is monotonically
    non-increasing on ``[0, DIA]``.
    """
    t = float(minutes_since_dose)
    if not math.isfinite(t):
        return 0.0
    if t < 0.0 or t >= _END:
        return 0.0
    if t == 0.0:
        return 1.0
    inner = (
        (t * t) / (_TAU * _END * (1.0 - _A))
        - t / _TAU
        - 1.0
    ) * math.exp(-t / _TAU) + 1.0
    return float(1.0 - _S * (1.0 - _A) * inner)


def humalog_activity_fraction_per_min(minutes_since_dose: float) -> float:
    """Activity fraction per minute from a 1 U event.

    Equals ``-d/dt humalog_iob_fraction(t)`` and integrates to 1 over
    ``[0, DIA]``. Returns 0 at the endpoints and outside ``[0, DIA]``.
    """
    t = float(minutes_since_dose)
    if not math.isfinite(t):
        return 0.0
    if t <= 0.0 or t >= _END:
        return 0.0
    return float(
        (_S / (_TAU * _TAU)) * t * (1.0 - t / _END) * math.exp(-t / _TAU)
    )


# ---------------------------------------------------------------------------
# Per-event helpers
# ---------------------------------------------------------------------------

def insulin_event_iob(units: float, minutes_since_dose: float) -> float:
    """IOB contribution from a (signed) insulin event of ``units``."""
    return float(units) * humalog_iob_fraction(minutes_since_dose)


def insulin_event_activity(units: float, minutes_since_dose: float) -> float:
    """Activity contribution from a (signed) insulin event of ``units``."""
    return float(units) * humalog_activity_fraction_per_min(minutes_since_dose)


# ---------------------------------------------------------------------------
# Total IOB summary
# ---------------------------------------------------------------------------

def compute_total_iob(
    events: Sequence[dict],
    current_time_min: float,
) -> dict:
    """Sum IOB and activity across an event list at ``current_time_min``.

    Events with ``age < 0`` (future) or ``age >= DIA`` (expired) contribute
    zero. Returns a summary dict::

        {
            "iob": float,                 # signed net IOB (U)
            "positive_iob": float,        # max(0, iob)
            "activity": float,            # signed activity (U/min)
            "basal_iob": float,           # net basal-deviation IOB (U)
            "bolus_iob": float,           # bolus + correction + meal_bolus IOB (U)
            "active_event_count": int,
        }
    """
    t_now = float(current_time_min)
    total_iob = 0.0
    total_activity = 0.0
    basal_iob = 0.0
    bolus_iob = 0.0
    n_active = 0

    for event in events:
        age = t_now - float(event["time_min"])
        if age < 0.0 or age >= _END:
            continue
        units = float(event["insulin_units"])
        contrib_iob = insulin_event_iob(units, age)
        contrib_activity = insulin_event_activity(units, age)
        total_iob += contrib_iob
        total_activity += contrib_activity
        kind = event.get("kind", "bolus")
        if kind == "basal_deviation":
            basal_iob += contrib_iob
        else:
            bolus_iob += contrib_iob
        n_active += 1

    return {
        "iob": float(total_iob),
        "positive_iob": float(max(0.0, total_iob)),
        "activity": float(total_activity),
        "basal_iob": float(basal_iob),
        "bolus_iob": float(bolus_iob),
        "active_event_count": int(n_active),
    }


# ---------------------------------------------------------------------------
# Basal-deviation event helpers
# ---------------------------------------------------------------------------

def basal_deviation_to_event(
    actual_basal_u_per_hr: float,
    dt_min: float,
    *,
    scheduled_basal_ref_u_per_hr: Optional[float] = None,
) -> float:
    """Insulin-equivalent (U) of the basal deviation over ``dt_min``.

    ``scheduled_basal_ref_u_per_hr`` defaults to the simulator's
    drift-free fasting equilibrium basal (loaded via
    :func:`default_scheduled_basal_ref_u_per_h`). Returns
    ``(actual - scheduled) * dt / 60``; negative values indicate
    under-delivery relative to scheduled.
    """
    if not math.isfinite(actual_basal_u_per_hr):
        raise ValueError(
            f"actual_basal_u_per_hr must be finite, got {actual_basal_u_per_hr!r}"
        )
    if dt_min <= 0.0 or not math.isfinite(dt_min):
        raise ValueError(f"dt_min must be > 0, got {dt_min!r}")
    sched = (
        scheduled_basal_ref_u_per_hr
        if scheduled_basal_ref_u_per_hr is not None
        else default_scheduled_basal_ref_u_per_h()
    )
    return (float(actual_basal_u_per_hr) - float(sched)) * (float(dt_min) / 60.0)


def update_iob_events_from_basal(
    actual_basal_u_per_hr: float,
    current_time_min: float,
    dt_min: float,
    *,
    scheduled_basal_ref_u_per_hr: Optional[float] = None,
    skip_zero: bool = True,
) -> Optional[InsulinEvent]:
    """Build a ``basal_deviation`` event for the just-completed step.

    Returns ``None`` when the deviation is exactly zero and
    ``skip_zero`` is True (the calling event log has nothing to add).
    Negative deviations are *not* skipped.
    """
    units = basal_deviation_to_event(
        actual_basal_u_per_hr,
        dt_min,
        scheduled_basal_ref_u_per_hr=scheduled_basal_ref_u_per_hr,
    )
    if skip_zero and abs(units) <= _ZERO_EVENT_THRESHOLD_U:
        return None
    return InsulinEvent(
        time_min=float(current_time_min),
        insulin_units=float(units),
        kind="basal_deviation",
    )


def prune_expired_events(
    events: Iterable[dict],
    current_time_min: float,
    *,
    dia_min: float = HUMALOG_DIA_MIN,
) -> List[dict]:
    """Return only events whose age is within ``[0, dia_min)``.

    Future events (``age < 0``) are kept (they have not yet started
    contributing); only expired events are dropped. This is convenient
    because callers can append a fresh event with ``time_min ==
    current_time_min`` before pruning without losing it.
    """
    t_now = float(current_time_min)
    end = float(dia_min)
    kept: List[dict] = []
    for event in events:
        age = t_now - float(event["time_min"])
        if age >= end:
            continue
        kept.append(event)
    return kept


# ---------------------------------------------------------------------------
# Scheduled basal reference (alias to the simulator's equilibrium basal)
# ---------------------------------------------------------------------------

def default_scheduled_basal_ref_u_per_h(
    body_weight_kg: float = _DEFAULT_BODY_WEIGHT_KG,
    *,
    json_path: Optional[str] = None,
) -> float:
    """Return the simulator's drift-free fasting equilibrium basal (U/h).

    This *aliases* the existing source of truth -- the
    ``equilibrium_basal_u_per_kg_h`` field in
    ``artifacts/nominal_basal.json`` -- via
    :func:`src.envs.hovorka_env.load_equilibrium_basal_u_per_h`. The IOB
    module never invents a new scheduled-basal value; if the artefact
    is missing, the loader's documented fallback (~0.384 U/h at 70 kg)
    is used and a warning is logged.
    """
    # Imported here to avoid a circular import at module load time
    # (``hovorka_env`` itself does not depend on safety code).
    from src.envs.hovorka_env import (
        DEFAULT_BASAL_JSON_PATH,
        load_equilibrium_basal_u_per_h,
    )

    path = json_path if json_path is not None else DEFAULT_BASAL_JSON_PATH
    value, _source = load_equilibrium_basal_u_per_h(
        path, body_weight_kg=float(body_weight_kg)
    )
    return float(value)
