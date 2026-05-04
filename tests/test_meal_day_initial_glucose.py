"""Tests for per-meal-day initial plasma glucose wiring into the env.

These cover the contract that:

    1. ``HovorkaGymEnv.reset(options=...)`` honours the meal-day's
       ``initial_glucose_mgdl`` and initialises the model's mass state
       (``Q1 = mgdl_to_mmol_l(G) * VG``) consistently.
    2. The env falls back to 110 mg/dL when no override is supplied
       (preserving existing nominal-tests behaviour).
    3. The :mod:`src.data` helper pair
       ``(meal_schedule_from_record, initial_glucose_mgdl_from_record)``
       produces the same env state as wiring the meal-day fields by hand.

CGM/observation noise modelling is intentionally deferred elsewhere;
``initial_glucose_mgdl`` is *true* simulator glucose at t=0, not a CGM
reading.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pytest

from src.data.generate_datasets import (
    INITIAL_GLUCOSE_RANGE_MGDL,
    generate_meal_days_for_split,
    SEEDS,
)
from src.data.loaders import (
    initial_glucose_mgdl_from_record,
    meal_schedule_from_record,
)
from src.envs.hovorka_env import DEFAULT_BODY_WEIGHT_KG, HovorkaGymEnv
from src.envs.hovorka_model import IDX_Q1
from src.envs.patient_profiles import DEFAULT_FASTING_GLUCOSE_MGDL
from src.utils.units import mgdl_to_mmol_l


GLUCOSE_TOL_MGDL = 0.5
"""Floating-point tolerance for the mg/dL <-> mmol/L round-trip at reset."""


def _make_env() -> HovorkaGymEnv:
    return HovorkaGymEnv(
        conservative_basal_u_per_h=0.4,
        body_weight_kg=DEFAULT_BODY_WEIGHT_KG,
        max_episode_steps=8,
    )


def _q1_from_state_raw(info: Dict[str, Any]) -> float:
    state_raw = info["state_raw"]
    return float(state_raw[IDX_Q1])


def test_reset_uses_meal_day_initial_glucose_via_options() -> None:
    """Reset honours the meal-day's initial_glucose_mgdl (point 4).

    Q1 must be initialised consistently with the requested *true* plasma
    glucose: ``Q1 = mgdl_to_mmol_l(G) * VG`` (mmol/kg).
    """
    env = _make_env()
    target_g_mgdl = 95.0
    _, info = env.reset(
        seed=0,
        options={"initial_glucose_mgdl": target_g_mgdl},
    )
    assert info["glucose_mgdl"] == pytest.approx(target_g_mgdl, abs=GLUCOSE_TOL_MGDL)
    expected_q1 = mgdl_to_mmol_l(target_g_mgdl) * env.patient_params.VG
    assert _q1_from_state_raw(info) == pytest.approx(expected_q1, rel=1e-9)


def test_reset_falls_back_to_110_when_meal_day_omits_initial_glucose() -> None:
    """Reset falls back to 110 mg/dL when no override is supplied (point 5)."""
    env = _make_env()
    _, info = env.reset(seed=0)
    assert DEFAULT_FASTING_GLUCOSE_MGDL == 110.0
    assert info["glucose_mgdl"] == pytest.approx(
        DEFAULT_FASTING_GLUCOSE_MGDL, abs=GLUCOSE_TOL_MGDL
    )
    expected_q1 = mgdl_to_mmol_l(DEFAULT_FASTING_GLUCOSE_MGDL) * env.patient_params.VG
    assert _q1_from_state_raw(info) == pytest.approx(expected_q1, rel=1e-9)


def test_reset_with_legacy_record_falls_back_to_110() -> None:
    """A legacy meal-day record without ``initial_glucose_mgdl`` resolves to 110."""
    legacy_record = {"day_id": "legacy_day", "split": "train", "meals": []}
    g0 = initial_glucose_mgdl_from_record(legacy_record)
    assert g0 == DEFAULT_FASTING_GLUCOSE_MGDL


def test_initial_glucose_from_record_uses_stored_value() -> None:
    record = {"initial_glucose_mgdl": 132.0, "meals": []}
    assert initial_glucose_mgdl_from_record(record) == 132.0


def test_helper_round_trip_matches_options_path() -> None:
    """The data-loader helpers reproduce the env state of the manual options path."""
    days = generate_meal_days_for_split(
        split="train", n_meal_days=4, seed=SEEDS["meal_days_train"]
    )
    record = days[0]
    bw = DEFAULT_BODY_WEIGHT_KG

    schedule = meal_schedule_from_record(record, body_weight_kg=bw)
    g0 = initial_glucose_mgdl_from_record(record)

    env = HovorkaGymEnv(
        conservative_basal_u_per_h=0.4,
        body_weight_kg=bw,
        meal_schedule=schedule,
        max_episode_steps=4,
    )
    _, info = env.reset(seed=7, options={"initial_glucose_mgdl": g0})

    assert info["glucose_mgdl"] == pytest.approx(g0, abs=GLUCOSE_TOL_MGDL)
    expected_q1 = mgdl_to_mmol_l(g0) * env.patient_params.VG
    assert _q1_from_state_raw(info) == pytest.approx(expected_q1, rel=1e-9)


def test_meal_day_initial_glucose_lies_in_range_after_helper_lookup() -> None:
    """Sanity check that the helper exposes a value inside the configured range."""
    days = generate_meal_days_for_split(
        split="train", n_meal_days=8, seed=SEEDS["meal_days_train"]
    )
    g_lo, g_hi = INITIAL_GLUCOSE_RANGE_MGDL
    for r in days:
        g0 = initial_glucose_mgdl_from_record(r)
        assert g_lo <= g0 <= g_hi


def test_meal_schedule_helper_rejects_bad_body_weight() -> None:
    record = {"meals": [{"meal_name": "breakfast", "time_min": 60, "carbs_g": 30}]}
    with pytest.raises(ValueError):
        meal_schedule_from_record(record, body_weight_kg=0.0)
    with pytest.raises(ValueError):
        meal_schedule_from_record(record, body_weight_kg=-5.0)


def test_existing_nominal_default_glucose_unchanged() -> None:
    """Point 6: nominal env reset (no overrides) still starts at 110 mg/dL."""
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.4)
    _, info = env.reset(seed=123)
    assert info["glucose_mgdl"] == pytest.approx(
        DEFAULT_FASTING_GLUCOSE_MGDL, abs=GLUCOSE_TOL_MGDL
    )


def test_two_meal_days_with_different_initial_glucose_yield_different_q1() -> None:
    days = generate_meal_days_for_split(
        split="train", n_meal_days=64, seed=SEEDS["meal_days_train"]
    )
    distinct = sorted({float(r["initial_glucose_mgdl"]) for r in days})
    assert len(distinct) >= 2, (
        f"Expected meal-day diversity, got only {distinct!r}"
    )

    g_a, g_b = distinct[0], distinct[-1]
    env = _make_env()
    _, info_a = env.reset(seed=0, options={"initial_glucose_mgdl": g_a})
    _, info_b = env.reset(seed=0, options={"initial_glucose_mgdl": g_b})
    q1_a = _q1_from_state_raw(info_a)
    q1_b = _q1_from_state_raw(info_b)
    assert not np.isclose(q1_a, q1_b), (
        f"Q1 should differ across distinct initial glucose values "
        f"({g_a} vs {g_b}), got {q1_a} vs {q1_b}"
    )
