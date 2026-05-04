"""Reproducible dataset generation for the insulin-RL controller.

This subpackage builds the *static* virtual-patient population, the
randomized 24h meal-day schedules, and the deterministic patient-day
pair orders consumed by training and evaluation. All artefacts are
written under ``data/generated/`` and are reproducible from a small
set of recorded seeds.

CGM/noise modelling is intentionally deferred to future work; this
package does **not** model sensor lag, AR error, dropout, or pressure
attenuation -- the policy-facing observation layer remains
:class:`src.envs.cgm_sensor.IdentityObservationLayer`.
"""
from __future__ import annotations

from src.data.loaders import (
    DEFAULT_DATA_DIR,
    initial_glucose_mgdl_from_record,
    load_meal_days,
    load_patient_day_pairs,
    load_patients,
    meal_schedule_from_record,
)

__all__ = [
    "DEFAULT_DATA_DIR",
    "load_patients",
    "load_meal_days",
    "load_patient_day_pairs",
    "meal_schedule_from_record",
    "initial_glucose_mgdl_from_record",
]
