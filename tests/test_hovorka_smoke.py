"""Hovorka simulator smoke tests (Task 7 #2, #3, #4).

These exercise ``simulate_step`` directly, independent of the Gym env,
so they cover the ODE core and unit-conversion plumbing in isolation.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pytest

from src.envs.hovorka_model import (
    IDX_I,
    IDX_S1,
    IDX_S2,
    glucose_mmol_l_from_state,
    simulate_step,
)
from src.envs.insulin import BolusEvent, make_insulin_input_fn
from src.envs.meals import MealEvent, MealSchedule
from src.envs.parameters import get_nominal_patient_params
from src.envs.patient_profiles import build_fasting_state
from src.utils.units import (
    carbs_g_to_mmol,
    mmol_l_to_mgdl,
    u_per_h_to_mu_per_min,
    u_to_mu,
)


DT_MIN = 5.0
# The simulator core is per-kg; the tests still express insulin in
# clinical U/h and boluses in U for readability and convert at the
# boundary using this fixed reference adult body weight.
BODY_WEIGHT_KG: float = 70.0


def _bolus_per_kg(time_min: float, bolus_u: float, duration_min: float) -> BolusEvent:
    return BolusEvent(
        time_min=time_min,
        bolus_u_per_kg=bolus_u / BODY_WEIGHT_KG,
        duration_min=duration_min,
    )


def _run_steps(
    state: np.ndarray,
    n_steps: int,
    basal_u_per_h: float,
    meal_schedule: MealSchedule | None = None,
    bolus_clinical: Tuple[float, float, float] | None = None,
) -> Tuple[np.ndarray, List[np.ndarray], bool]:
    """Run ``n_steps`` of size DT_MIN and return (states, success).

    ``basal_u_per_h`` and ``bolus_clinical`` are clinical (absolute) and
    converted to per-kg here; ``bolus_clinical`` is
    ``(time_min, bolus_u, duration_min)``.
    """
    params = get_nominal_patient_params()
    states: List[np.ndarray] = [state.copy()]
    success = True
    bolus_event = (
        _bolus_per_kg(*bolus_clinical) if bolus_clinical is not None else None
    )
    basal_mu_per_kg_min = u_per_h_to_mu_per_min(basal_u_per_h) / BODY_WEIGHT_KG

    for k in range(n_steps):
        t0 = k * DT_MIN

        def insulin_input(t_local: float, _t0=t0) -> float:
            r = basal_mu_per_kg_min
            if bolus_event is not None:
                r += bolus_event.rate_mu_per_kg_min(_t0 + t_local)
            return r

        def meal_event_fn(t_local: float, _t0=t0):
            if meal_schedule is None:
                return None
            event = meal_schedule.latest_event_at(_t0 + t_local)
            if event is None:
                return None
            return MealEvent(
                time_min=event.time_min - _t0,
                DG_mmol_per_kg=event.DG_mmol_per_kg,
            )

        result = simulate_step(
            state=states[-1],
            patient_params=params,
            insulin_input_fn=insulin_input,
            dt_min=DT_MIN,
            meal_event_fn=meal_event_fn,
        )
        if not result.success:
            success = False
            break
        states.append(result.state)

    return states[-1], states, success


def _glucose_trace_mgdl(states: List[np.ndarray]) -> np.ndarray:
    params = get_nominal_patient_params()
    return np.array(
        [mmol_l_to_mgdl(glucose_mmol_l_from_state(s, params)) for s in states]
    )


# ---------------------------------------------------------------------------
# Test 2: basal-only no-meal smoke test (Task 7 #2)
# ---------------------------------------------------------------------------

def test_basal_only_24h():
    params = get_nominal_patient_params()
    basal = 0.5  # clinical U/h nominal guess; equilibrium handled by Task 8
    state = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=basal / BODY_WEIGHT_KG,
    )

    n_steps = int(24 * 60 / DT_MIN)  # 288 steps = 24 h
    final, traj, success = _run_steps(state, n_steps, basal_u_per_h=basal)
    assert success, "Solver failed during 24h basal-only run"

    g = _glucose_trace_mgdl(traj)
    assert np.all(np.isfinite(g)), "Non-finite glucose during basal-only run"
    # No catastrophic explosion in either direction.
    assert np.all(g > 10.0)
    assert np.all(g < 600.0)
    # All states stay (effectively) non-negative.
    arr = np.asarray(traj)
    assert np.all(arr > -1e-6), f"Large negative state: min={arr.min()}"


# ---------------------------------------------------------------------------
# Test 3: meal response smoke test (Task 7 #3)
# ---------------------------------------------------------------------------

def test_meal_response():
    params = get_nominal_patient_params()
    basal = 0.5
    state = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=basal / BODY_WEIGHT_KG,
    )

    meals = MealSchedule.from_iterable([
        MealEvent(
            time_min=60.0,
            DG_mmol_per_kg=carbs_g_to_mmol(60.0) / BODY_WEIGHT_KG,
        ),
    ])

    n_steps = int(8 * 60 / DT_MIN)  # 8 hours
    final, traj, success = _run_steps(
        state, n_steps, basal_u_per_h=basal, meal_schedule=meals,
    )
    assert success
    g = _glucose_trace_mgdl(traj)
    assert np.all(np.isfinite(g))

    # Glucose should rise after the meal compared to t=0.
    g_initial = g[0]
    # Look at the 90-180 min window where meal absorption is in full swing.
    t_min = np.arange(len(g)) * DT_MIN
    window = (t_min >= 90.0) & (t_min <= 180.0)
    g_peak = float(np.max(g[window]))
    assert g_peak > g_initial + 5.0, (
        f"Glucose did not rise meaningfully after meal: peak={g_peak:.1f}, "
        f"initial={g_initial:.1f}"
    )

    arr = np.asarray(traj)
    assert np.all(arr > -1e-6)


# ---------------------------------------------------------------------------
# Test 4: insulin bolus smoke test (Task 7 #4)
# ---------------------------------------------------------------------------

def test_bolus_response():
    params = get_nominal_patient_params()
    basal = 0.3  # low basal so the bolus signal is clearly distinguishable
    state = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=basal / BODY_WEIGHT_KG,
    )

    n_steps = int(6 * 60 / DT_MIN)  # 6 hours
    final, traj, success = _run_steps(
        state, n_steps, basal_u_per_h=basal,
        bolus_clinical=(30.0, 2.0, 1.0),
    )
    assert success
    arr = np.asarray(traj)
    g = _glucose_trace_mgdl(traj)
    assert np.all(np.isfinite(g))
    assert np.all(np.isfinite(arr))

    # Insulin compartments must rise after the bolus (per-kg).
    s1_initial = float(arr[0, IDX_S1])
    s2_initial = float(arr[0, IDX_S2])
    I_initial = float(arr[0, IDX_I])

    s1_max = float(np.max(arr[:, IDX_S1]))
    s2_max = float(np.max(arr[:, IDX_S2]))
    I_max = float(np.max(arr[:, IDX_I]))

    # Bolus contributes ~ u_to_mu(2) / BW = 2000/70 mU/kg over 1 min,
    # then decays. S1 (per-kg) should at least transiently exceed its
    # basal steady state by a meaningful margin.
    bolus_mu_per_kg = u_to_mu(2.0) / BODY_WEIGHT_KG
    assert s1_max > s1_initial + 0.05 * bolus_mu_per_kg, (
        f"S1 did not rise after bolus: max={s1_max:.4f}, init={s1_initial:.4f}"
    )
    assert s2_max > s2_initial + 0.01 * bolus_mu_per_kg, (
        f"S2 did not rise after bolus: max={s2_max:.4f}, init={s2_initial:.4f}"
    )
    assert I_max > I_initial * 1.05 or I_max > I_initial + 1e-3, (
        f"Plasma insulin I did not rise after bolus: max={I_max:.4f}, "
        f"init={I_initial:.4f}"
    )

    # No catastrophic glucose excursion (no meal, modest dose).
    assert np.all(arr > -1e-6)


# ---------------------------------------------------------------------------
# Sanity: insulin input function shape
# ---------------------------------------------------------------------------

def test_insulin_input_basal_only_constant():
    """``make_insulin_input_fn`` is per-kg: it accepts U/(kg*h) and emits mU/(kg*min)."""
    basal_u_per_kg_h = 1.2 / BODY_WEIGHT_KG
    fn = make_insulin_input_fn(basal_u_per_kg_h=basal_u_per_kg_h)
    expected = u_per_h_to_mu_per_min(basal_u_per_kg_h)
    assert fn(0.0) == pytest.approx(expected, rel=1e-12)
    assert fn(5.0) == pytest.approx(expected, rel=1e-12)


def test_insulin_input_with_bolus_window():
    bolus = _bolus_per_kg(time_min=10.0, bolus_u=1.0, duration_min=1.0)
    basal_u_per_kg_h = 1.0 / BODY_WEIGHT_KG
    fn = make_insulin_input_fn(basal_u_per_kg_h=basal_u_per_kg_h, bolus=bolus)
    base = u_per_h_to_mu_per_min(basal_u_per_kg_h)
    assert fn(5.0) == pytest.approx(base, rel=1e-12)
    bolus_pulse = u_to_mu(1.0 / BODY_WEIGHT_KG) / 1.0
    assert fn(10.5) == pytest.approx(base + bolus_pulse, rel=1e-12)
    assert fn(11.5) == pytest.approx(base, rel=1e-12)
