"""Safety primitives shared by the env and the controller stack.

Currently this subpackage exposes the OpenAPS-style insulin-on-board
(IOB) calculator (:mod:`src.safety.iob`). It is intentionally
independent of the RL controllers and the env; both can call into it
without creating a circular dependency.
"""
from __future__ import annotations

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

__all__ = [
    "HUMALOG_DIA_MIN",
    "HUMALOG_PEAK_MIN",
    "InsulinEvent",
    "basal_deviation_to_event",
    "compute_total_iob",
    "default_scheduled_basal_ref_u_per_h",
    "humalog_activity_fraction_per_min",
    "humalog_iob_fraction",
    "insulin_event_activity",
    "insulin_event_iob",
    "prune_expired_events",
    "update_iob_events_from_basal",
]
