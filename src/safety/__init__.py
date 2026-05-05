"""Safety primitives shared by the env and the controller stack.

Currently this subpackage exposes the OpenAPS-style insulin-on-board
(IOB) calculator (:mod:`src.safety.iob`). The RL insulin safety shield
lives in :mod:`src.safety.insulin_rl_safety_shield` (import that module
directly to avoid import cycles with :mod:`src.controllers.safety_shield`).

Disclaimer: academic simulation-only research code; not a medical device.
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
