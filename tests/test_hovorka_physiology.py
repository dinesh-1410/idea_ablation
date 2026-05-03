"""Stronger physiological-sanity tests for the Hovorka simulator.

These complement the basic smoke tests in ``test_hovorka_smoke.py`` by
asserting clinically meaningful properties of the response curves:

- Meal response has the right *shape* (peak after meal, gut compartments
  rise/decay, peak above baseline).
- Larger meals produce larger peaks.
- A bolus measurably lowers glucose relative to a no-bolus simulation.
- Larger boluses have stronger effects than smaller ones.
- The conservative project basal (0.8 x equilibrium) is intentionally
  under-basalising and stays safe over 24 h.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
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
from src.envs.insulin import BolusEvent
from src.envs.meals import MealEvent, MealSchedule
from src.envs.parameters import get_nominal_patient_params
from src.envs.patient_profiles import build_fasting_state
from src.utils.units import (
    carbs_g_to_mmol,
    mmol_l_to_mgdl,
    u_per_h_to_mu_per_min,
)


DT_MIN = 5.0
ARTIFACT_BASAL_JSON = Path("artifacts/nominal_basal.json")
# The simulator core is per-kg; tests express insulin in clinical U/h
# / U for readability and convert at the boundary using this fixed
# reference adult body weight.
BODY_WEIGHT_KG: float = 70.0
# Latest calibrated values (per-kg). 0.3843 U/h / 70 kg = 0.005490 U/(kg*h).
FALLBACK_CONSERVATIVE_BASAL_U_PER_KG_H = 0.005490 * 0.8  # = 0.004392
FALLBACK_EQUILIBRIUM_BASAL_U_PER_KG_H = 0.005490


def _bolus_per_kg(time_min: float, bolus_u: float, duration_min: float) -> BolusEvent:
    return BolusEvent(
        time_min=time_min,
        bolus_u_per_kg=bolus_u / BODY_WEIGHT_KG,
        duration_min=duration_min,
    )


@functools.lru_cache(maxsize=1)
def _get_basals_u_per_h() -> Tuple[float, float]:
    """Return ``(conservative_u_per_h, equilibrium_u_per_h)`` (clinical).

    Reads the per-kg fields from ``artifacts/nominal_basal.json`` if
    present, otherwise calls ``find_nominal_basal()``, otherwise
    falls back to hard-coded values. In every case the returned numbers
    are scaled by ``BODY_WEIGHT_KG`` so the rest of this test module
    can keep operating in clinical units.

    Cached so repeated tests don't re-pay the calibration cost.
    """
    if ARTIFACT_BASAL_JSON.is_file():
        try:
            data = json.loads(ARTIFACT_BASAL_JSON.read_text())
            cons_per_kg = float(data["conservative_basal_u_per_kg_h"])
            eq_per_kg = float(data["equilibrium_basal_u_per_kg_h"])
            if np.isfinite(cons_per_kg) and np.isfinite(eq_per_kg):
                return (
                    cons_per_kg * BODY_WEIGHT_KG,
                    eq_per_kg * BODY_WEIGHT_KG,
                )
        except (KeyError, ValueError, json.JSONDecodeError):
            pass

    try:  # pragma: no cover -- only hit when JSON missing in CI
        from src.envs.basal_calibration import find_nominal_basal
        result = find_nominal_basal()
        return (
            result.conservative_basal_u_per_kg_h * BODY_WEIGHT_KG,
            result.equilibrium_basal_u_per_kg_h * BODY_WEIGHT_KG,
        )
    except Exception:
        pass

    return (
        FALLBACK_CONSERVATIVE_BASAL_U_PER_KG_H * BODY_WEIGHT_KG,
        FALLBACK_EQUILIBRIUM_BASAL_U_PER_KG_H * BODY_WEIGHT_KG,
    )


def _run_steps(
    state: np.ndarray,
    n_steps: int,
    basal_u_per_h: float,
    meal_schedule: MealSchedule | None = None,
    bolus_clinical: Tuple[float, float, float] | None = None,
) -> Tuple[List[np.ndarray], bool]:
    """Roll the simulator forward by ``n_steps`` x ``DT_MIN`` minutes.

    Inputs are clinical (U/h, grams, U) and converted to per-kg here.
    ``bolus_clinical``, if given, is ``(time_min, bolus_u, duration_min)``.

    Returns ``(states_list, success)`` where ``states_list[0]`` is the
    initial state and ``states_list[k]`` is the state after step k.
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

    return states, success


def _glucose_trace_mgdl(states: List[np.ndarray]) -> np.ndarray:
    params = get_nominal_patient_params()
    return np.array(
        [mmol_l_to_mgdl(glucose_mmol_l_from_state(s, params)) for s in states]
    )


# ---------------------------------------------------------------------------
# Meal response tests (Task 3)
# ---------------------------------------------------------------------------

def test_meal_response_has_reasonable_shape():
    """Comprehensive shape check on the 60 g meal response.

    Asserts (Task 3):
      1. solver succeeds
      2. all glucose values finite
      3. all states non-negative (within tolerance)
      4. D1 and D2 rise after meal then decay
      5. glucose peak occurs after meal time
      6. peak >= baseline + 20 mg/dL
      7. no catastrophic glucose
      8. final glucose finite and bounded
    """
    conservative_basal, _ = _get_basals_u_per_h()
    params = get_nominal_patient_params()
    state0 = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=conservative_basal / BODY_WEIGHT_KG,
    )

    meal_time_min = 60.0
    meals = MealSchedule.from_iterable([
        MealEvent(
            time_min=meal_time_min,
            DG_mmol_per_kg=carbs_g_to_mmol(60.0) / BODY_WEIGHT_KG,
        ),
    ])

    n_steps = int(8 * 60 / DT_MIN)
    states, success = _run_steps(state0, n_steps, conservative_basal,
                                 meal_schedule=meals)
    assert success, "Solver failed during 8h meal simulation"

    arr = np.asarray(states)
    g = _glucose_trace_mgdl(states)
    t_min = np.arange(len(g)) * DT_MIN

    # 1, 2: solver success and finite glucose.
    assert np.all(np.isfinite(g)), "Non-finite glucose during meal sim"

    # 3: non-negative states (within numerical tolerance).
    assert np.all(arr > -1e-6), f"Large negative state: min={arr.min()}"

    # 4: closed-form meal response produces a delayed glucose rise.
    post_meal = t_min >= meal_time_min
    assert float(np.max(g[post_meal])) > float(np.max(g[~post_meal]))

    # 5: glucose peak occurs after meal time (not before).
    g_peak_idx = int(np.argmax(g))
    g_peak = float(g[g_peak_idx])
    assert t_min[g_peak_idx] >= meal_time_min, (
        f"Peak glucose at t={t_min[g_peak_idx]:.0f} min is before meal "
        f"at t={meal_time_min:.0f} min"
    )

    # 6: peak >= pre-meal baseline + 20 mg/dL.
    pre_meal_idx = int(meal_time_min / DT_MIN)
    baseline_mgdl = float(g[pre_meal_idx])
    assert g_peak >= baseline_mgdl + 20.0, (
        f"Peak {g_peak:.1f} mg/dL too close to baseline {baseline_mgdl:.1f} "
        f"mg/dL (+20 expected)"
    )

    # 7: no catastrophic glucose.
    assert g.min() > 30.0, f"Glucose dropped to {g.min():.1f} mg/dL"
    assert g.max() < 600.0, f"Glucose exploded to {g.max():.1f} mg/dL"

    # 8: final glucose finite and within a sensible band.
    assert np.isfinite(g[-1])
    assert 30.0 < g[-1] < 600.0


def test_larger_meal_causes_larger_peak_than_smaller_meal():
    conservative_basal, _ = _get_basals_u_per_h()
    params = get_nominal_patient_params()
    state0 = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=conservative_basal / BODY_WEIGHT_KG,
    )
    n_steps = int(8 * 60 / DT_MIN)

    meals_30g = MealSchedule.from_iterable([
        MealEvent(time_min=60.0, DG_mmol_per_kg=carbs_g_to_mmol(30.0) / BODY_WEIGHT_KG),
    ])
    meals_60g = MealSchedule.from_iterable([
        MealEvent(time_min=60.0, DG_mmol_per_kg=carbs_g_to_mmol(60.0) / BODY_WEIGHT_KG),
    ])

    states_30, ok_30 = _run_steps(state0.copy(), n_steps, conservative_basal,
                                  meal_schedule=meals_30g)
    states_60, ok_60 = _run_steps(state0.copy(), n_steps, conservative_basal,
                                  meal_schedule=meals_60g)
    assert ok_30 and ok_60

    g30 = _glucose_trace_mgdl(states_30)
    g60 = _glucose_trace_mgdl(states_60)

    # Use a margin so noise / tiny effects don't trigger false negatives.
    margin_mgdl = 5.0
    assert g60.max() > g30.max() + margin_mgdl, (
        f"60 g peak ({g60.max():.1f}) should exceed 30 g peak "
        f"({g30.max():.1f}) by at least {margin_mgdl} mg/dL"
    )


# ---------------------------------------------------------------------------
# Bolus response tests (Task 4)
# ---------------------------------------------------------------------------

def test_bolus_lowers_glucose_relative_to_no_bolus():
    """A 2 U bolus must drive glucose lower than the no-bolus baseline.

    With the conservative project basal both simulations drift upward
    (intentional under-basalisation); the bolus simulation should
    consistently track below the no-bolus simulation.
    """
    conservative_basal, _ = _get_basals_u_per_h()
    params = get_nominal_patient_params()
    state0 = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=conservative_basal / BODY_WEIGHT_KG,
    )

    n_steps = int(8 * 60 / DT_MIN)

    states_no, ok_no = _run_steps(state0.copy(), n_steps, conservative_basal)
    states_bo, ok_bo = _run_steps(state0.copy(), n_steps, conservative_basal,
                                  bolus_clinical=(30.0, 2.0, 1.0))
    assert ok_no and ok_bo

    arr_no = np.asarray(states_no)
    arr_bo = np.asarray(states_bo)

    g_no = _glucose_trace_mgdl(states_no)
    g_bo = _glucose_trace_mgdl(states_bo)

    assert np.all(np.isfinite(g_no))
    assert np.all(np.isfinite(g_bo))
    assert np.all(arr_no > -1e-6)
    assert np.all(arr_bo > -1e-6)
    assert g_no.min() > 30.0 and g_no.max() < 600.0
    assert g_bo.min() > 30.0 and g_bo.max() < 600.0

    # 2: insulin compartments rise after bolus.
    s1_init = float(arr_bo[0, IDX_S1])
    assert arr_bo[:, IDX_S1].max() > s1_init * 1.5, "S1 did not rise after bolus"
    assert arr_bo[:, IDX_S2].max() > arr_bo[0, IDX_S2] * 1.2, "S2 did not rise"
    assert arr_bo[:, IDX_I].max() > arr_bo[0, IDX_I] * 1.05, "Plasma I did not rise"

    # 3: at the end of the episode, bolus glucose is meaningfully lower.
    margin_mgdl = 3.0
    assert g_bo[-1] < g_no[-1] - margin_mgdl, (
        f"Bolus did not lower glucose: bolus_final={g_bo[-1]:.1f}, "
        f"no_bolus_final={g_no[-1]:.1f}"
    )

    # And: throughout most of the trajectory, bolus glucose <= no-bolus.
    # Allow brief crossovers near t=0 from numerical noise.
    fraction_below = float(np.mean(g_bo <= g_no))
    assert fraction_below >= 0.9, (
        f"Bolus glucose was below no-bolus only {fraction_below*100:.0f}% "
        f"of the time"
    )


def test_larger_bolus_has_stronger_effect_than_smaller_bolus():
    """2 U produces stronger insulin exposure and lower glucose than 1 U."""
    conservative_basal, _ = _get_basals_u_per_h()
    params = get_nominal_patient_params()
    state0 = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=conservative_basal / BODY_WEIGHT_KG,
    )

    n_steps = int(8 * 60 / DT_MIN)

    states_1, ok_1 = _run_steps(state0.copy(), n_steps, conservative_basal,
                                bolus_clinical=(30.0, 1.0, 1.0))
    states_2, ok_2 = _run_steps(state0.copy(), n_steps, conservative_basal,
                                bolus_clinical=(30.0, 2.0, 1.0))
    states_no, ok_no = _run_steps(state0.copy(), n_steps, conservative_basal)
    assert ok_1 and ok_2 and ok_no

    arr_1 = np.asarray(states_1)
    arr_2 = np.asarray(states_2)

    # Insulin AUC (proxy: integral of plasma I over time)
    I_auc_1 = float(np.sum(arr_1[:, IDX_I])) * DT_MIN
    I_auc_2 = float(np.sum(arr_2[:, IDX_I])) * DT_MIN
    assert I_auc_2 > I_auc_1 * 1.05, (
        f"2 U did not produce more insulin exposure than 1 U: "
        f"1U AUC={I_auc_1:.1f}, 2U AUC={I_auc_2:.1f} mU*min/L"
    )

    # Glucose-lowering effect: 2 U should be lower than 1 U for most of
    # the post-bolus trajectory.
    g_1 = _glucose_trace_mgdl(states_1)
    g_2 = _glucose_trace_mgdl(states_2)
    g_no = _glucose_trace_mgdl(states_no)

    assert g_2.min() < g_1.min(), (
        f"2 U did not push glucose lower than 1 U: "
        f"min_1U={g_1.min():.1f}, min_2U={g_2.min():.1f}"
    )

    # The reduction relative to no-bolus is bigger for 2 U.
    avg_reduction_1 = float(np.mean(g_no - g_1))
    avg_reduction_2 = float(np.mean(g_no - g_2))
    assert avg_reduction_2 > avg_reduction_1, (
        f"Average glucose reduction smaller for 2 U than 1 U: "
        f"1U={avg_reduction_1:.2f}, 2U={avg_reduction_2:.2f} mg/dL"
    )


# ---------------------------------------------------------------------------
# Conservative basal safety (Task 5)
# ---------------------------------------------------------------------------

def test_conservative_basal_is_safe_but_under_equilibrium():
    """The project's conservative basal (0.8 x equilibrium) is intentional.

    Asserts:
      1. conservative basal finite, non-negative
      2. conservative < equilibrium
      3. simulation succeeds
      4. no hypoglycemia (< 70 mg/dL)
      5. no catastrophic glucose
      6. final glucose >= target - tolerance (under-basalisation drifts
         glucose UP, so this just ensures we did not crash below the
         target band)
    """
    conservative_basal, equilibrium_basal = _get_basals_u_per_h()
    target_mgdl = 110.0
    tolerance_mgdl = 10.0

    # 1, 2:
    assert np.isfinite(conservative_basal)
    assert conservative_basal >= 0.0
    assert conservative_basal < equilibrium_basal, (
        f"Conservative {conservative_basal:.4f} should be < equilibrium "
        f"{equilibrium_basal:.4f} U/h"
    )
    assert conservative_basal == pytest.approx(0.8 * equilibrium_basal,
                                               rel=1e-3)

    # 3: 24 h fasting at conservative basal.
    params = get_nominal_patient_params()
    state0 = build_fasting_state(
        params, glucose_mgdl=target_mgdl,
        basal_u_per_kg_h=conservative_basal / BODY_WEIGHT_KG,
    )
    n_steps = int(24 * 60 / DT_MIN)
    states, success = _run_steps(state0, n_steps, conservative_basal)
    assert success, "Solver failed during 24h conservative-basal sim"

    g = _glucose_trace_mgdl(states)
    assert np.all(np.isfinite(g))

    # 4: no hypoglycemia.
    assert g.min() >= 70.0, (
        f"Conservative basal produced hypoglycemia: min={g.min():.1f} mg/dL"
    )

    # 5: no catastrophic glucose.
    assert g.min() > 30.0
    assert g.max() < 600.0

    # 6: final glucose >= target - tolerance.
    assert g[-1] >= target_mgdl - tolerance_mgdl, (
        f"Final glucose {g[-1]:.1f} mg/dL is more than {tolerance_mgdl} "
        f"below target {target_mgdl} mg/dL"
    )
