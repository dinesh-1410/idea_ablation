"""Tests for simplified closed-form meal absorption in Hovorka model."""
from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from src.envs.hovorka_model import (
    STATE_NAMES,
    gut_glucose_appearance_from_latest_meal,
)
from src.envs.meals import MealEvent, MealSchedule
from src.envs.parameters import get_nominal_patient_params


def test_delivery_window_api_removed():
    assert "D1" not in STATE_NAMES
    assert "D2" not in STATE_NAMES
    assert not hasattr(MealEvent, "duration_min")
    assert not hasattr(MealSchedule, "get_rate_g_per_min")
    assert not hasattr(MealSchedule, "get_rate_mmol_per_min")


def test_meal_event_contains_only_time_and_dg():
    names = [f.name for f in fields(MealEvent)]
    assert names == ["time_min", "DG_mmol_per_kg"]


def test_ug_zero_before_first_meal():
    params = get_nominal_patient_params()
    meals = MealSchedule.from_iterable([MealEvent(time_min=30.0, DG_mmol_per_kg=5.0)])
    latest = meals.latest_event_at(29.9)
    ug = gut_glucose_appearance_from_latest_meal(29.9, params, latest)
    assert ug == pytest.approx(0.0)


def test_ug_zero_at_tau_zero():
    params = get_nominal_patient_params()
    meal = MealEvent(time_min=30.0, DG_mmol_per_kg=5.0)
    ug = gut_glucose_appearance_from_latest_meal(30.0, params, meal)
    assert ug == pytest.approx(0.0)


def test_ug_peaks_around_tmaxg():
    params = get_nominal_patient_params()
    meal = MealEvent(time_min=10.0, DG_mmol_per_kg=10.0)
    taus = np.linspace(0.0, 4.0 * params.TmaxG, 801)
    ug = np.array([
        gut_glucose_appearance_from_latest_meal(meal.time_min + tau, params, meal)
        for tau in taus
    ])
    tau_peak = float(taus[int(np.argmax(ug))])
    assert tau_peak == pytest.approx(params.TmaxG, rel=0.03)


def test_only_latest_meal_contributes():
    params = get_nominal_patient_params()
    older = MealEvent(time_min=0.0, DG_mmol_per_kg=12.0)
    newer = MealEvent(time_min=240.0, DG_mmol_per_kg=3.0)
    meals = MealSchedule.from_iterable([older, newer])
    t = 245.0
    ug_schedule = gut_glucose_appearance_from_latest_meal(
        t, params, meals.latest_event_at(t)
    )
    ug_newer_only = gut_glucose_appearance_from_latest_meal(t, params, newer)
    ug_older_tail = gut_glucose_appearance_from_latest_meal(t, params, older)
    assert ug_schedule == pytest.approx(ug_newer_only, rel=1e-12)
    assert ug_schedule != pytest.approx(ug_newer_only + ug_older_tail, rel=1e-6)


def test_older_meal_ignored_after_newer_exists():
    params = get_nominal_patient_params()
    meals = MealSchedule.from_iterable([
        MealEvent(time_min=0.0, DG_mmol_per_kg=20.0),
        MealEvent(time_min=300.0, DG_mmol_per_kg=1.0),
    ])
    t = 305.0
    latest = meals.latest_event_at(t)
    assert latest is not None
    assert latest.time_min == 300.0

    ug = gut_glucose_appearance_from_latest_meal(t, params, latest)
    ug_if_older = gut_glucose_appearance_from_latest_meal(
        t, params, MealEvent(time_min=0.0, DG_mmol_per_kg=20.0)
    )
    assert ug > 0.0
    assert ug_if_older > 0.0
    assert ug != pytest.approx(ug_if_older, rel=1e-6)


def test_ag_and_tmaxg_are_from_params_only():
    params = get_nominal_patient_params()
    meal = MealEvent(time_min=10.0, DG_mmol_per_kg=8.0)
    t = 25.0

    base = gut_glucose_appearance_from_latest_meal(t, params, meal)
    high_ag = gut_glucose_appearance_from_latest_meal(
        t, replace(params, AG=params.AG * 1.5), meal
    )
    high_tmax = gut_glucose_appearance_from_latest_meal(
        t, replace(params, TmaxG=params.TmaxG * 1.5), meal
    )

    assert high_ag != pytest.approx(base)
    assert high_tmax != pytest.approx(base)
