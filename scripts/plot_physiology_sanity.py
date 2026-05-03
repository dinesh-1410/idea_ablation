"""Physiological-sanity plots for the Hovorka simulator.

Generates the following plots into ``artifacts/plots/physiology/``:

1. ``basal_equilibrium_vs_conservative.png``
2. ``meal_30g_vs_60g.png``
3. ``bolus_0u_1u_2u.png``
4. ``closed_form_ug_after_meal.png``
5. ``insulin_compartments_after_bolus.png``

Each scenario is also summarised on stdout (peak / final / min glucose).

Uses matplotlib only (no seaborn).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # non-interactive backend, safe in CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.envs.hovorka_model import (  # noqa: E402
    IDX_I,
    IDX_S1,
    IDX_S2,
    glucose_mmol_l_from_state,
    gut_glucose_appearance_from_latest_meal,
    simulate_step,
)
from src.envs.insulin import BolusEvent  # noqa: E402
from src.envs.meals import MealEvent, MealSchedule  # noqa: E402
from src.envs.parameters import get_nominal_patient_params  # noqa: E402
from src.envs.patient_profiles import build_fasting_state  # noqa: E402
from src.utils.units import (  # noqa: E402
    carbs_g_to_mmol, mmol_l_to_mgdl, u_per_h_to_mu_per_min,
)


DT_MIN = 5.0
PLOTS_DIR = REPO_ROOT / "artifacts" / "plots" / "physiology"
ARTIFACT_BASAL_JSON = REPO_ROOT / "artifacts" / "nominal_basal.json"

# The simulator core is per-kg; this script presents results in
# clinical (U/h, U, grams) units for a 70 kg reference adult.
BODY_WEIGHT_KG = 70.0


# ---------------------------------------------------------------------------
# Basal lookup
# ---------------------------------------------------------------------------

def _load_basals() -> Tuple[float, float]:
    """Return ``(equilibrium_u_per_h, conservative_u_per_h)`` (clinical).

    Reads the per-kg fields from ``artifacts/nominal_basal.json`` if
    present, otherwise calls ``find_nominal_basal()`` directly. In both
    cases the per-kg values are scaled by ``BODY_WEIGHT_KG`` for
    display.
    """
    if ARTIFACT_BASAL_JSON.is_file():
        try:
            data = json.loads(ARTIFACT_BASAL_JSON.read_text())
            return (
                float(data["equilibrium_basal_u_per_kg_h"]) * BODY_WEIGHT_KG,
                float(data["conservative_basal_u_per_kg_h"]) * BODY_WEIGHT_KG,
            )
        except (KeyError, ValueError, json.JSONDecodeError):
            pass

    print("[plot_physiology_sanity] Calibration JSON missing or invalid; "
          "running find_nominal_basal() now.")
    from src.envs.basal_calibration import find_nominal_basal
    result = find_nominal_basal()
    return (
        result.equilibrium_basal_u_per_kg_h * BODY_WEIGHT_KG,
        result.conservative_basal_u_per_kg_h * BODY_WEIGHT_KG,
    )


# ---------------------------------------------------------------------------
# Simulation harness (mirrors tests/test_hovorka_physiology.py)
# ---------------------------------------------------------------------------

def _run_steps(
    state0: np.ndarray,
    n_steps: int,
    basal_u_per_h: float,
    meal_schedule: MealSchedule | None = None,
    bolus_clinical: Tuple[float, float, float] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Roll the simulator forward; return ``(states_array, t_min_array)``.

    Inputs are in clinical units; this function converts to per-kg
    using ``BODY_WEIGHT_KG`` before forwarding to the simulator.

    ``bolus_clinical``, if given, is ``(time_min, bolus_u, duration_min)``.
    """
    params = get_nominal_patient_params()
    bolus_event = (
        BolusEvent(
            time_min=bolus_clinical[0],
            bolus_u_per_kg=bolus_clinical[1] / BODY_WEIGHT_KG,
            duration_min=bolus_clinical[2],
        )
        if bolus_clinical is not None
        else None
    )

    states: List[np.ndarray] = [state0.copy()]
    for k in range(n_steps):
        t0 = k * DT_MIN

        def insulin_input(t_local: float, _t0=t0) -> float:
            r_kg = u_per_h_to_mu_per_min(basal_u_per_h) / BODY_WEIGHT_KG
            if bolus_event is not None:
                r_kg += bolus_event.rate_mu_per_kg_min(_t0 + t_local)
            return r_kg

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
            raise RuntimeError(f"Solver failed at step {k}")
        states.append(result.state)

    arr = np.asarray(states)
    t = np.arange(len(states)) * DT_MIN
    return arr, t


def _glucose_mgdl(arr: np.ndarray) -> np.ndarray:
    params = get_nominal_patient_params()
    return np.array([
        mmol_l_to_mgdl(glucose_mmol_l_from_state(arr[i], params))
        for i in range(arr.shape[0])
    ])


def _summary(name: str, t_min: np.ndarray, g_mgdl: np.ndarray) -> str:
    return (
        f"  {name:<32s}  peak={g_mgdl.max():6.1f} mg/dL "
        f"@ t={t_min[int(np.argmax(g_mgdl))] / 60.0:5.2f} h"
        f"   min={g_mgdl.min():6.1f}  final={g_mgdl[-1]:6.1f}"
    )


# ---------------------------------------------------------------------------
# Individual plots
# ---------------------------------------------------------------------------

def plot_basal_equilibrium_vs_conservative(eq: float, cons: float) -> dict:
    params = get_nominal_patient_params()
    state0_eq = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=eq / BODY_WEIGHT_KG,
    )
    state0_cons = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=cons / BODY_WEIGHT_KG,
    )

    n_steps = int(24 * 60 / DT_MIN)
    arr_eq, t = _run_steps(state0_eq, n_steps, eq)
    arr_cons, _ = _run_steps(state0_cons, n_steps, cons)
    g_eq = _glucose_mgdl(arr_eq)
    g_cons = _glucose_mgdl(arr_cons)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t / 60.0, g_eq, label=f"equilibrium basal {eq:.4f} U/h",
            color="tab:blue", linewidth=2)
    ax.plot(t / 60.0, g_cons,
            label=f"conservative basal {cons:.4f} U/h (0.8 x eq)",
            color="tab:orange", linewidth=2)
    ax.axhline(110.0, color="grey", linestyle="--", linewidth=1, label="target 110 mg/dL")
    ax.axhline(70.0, color="red", linestyle=":", linewidth=1, label="hypo limit 70")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("plasma glucose (mg/dL)")
    ax.set_title("24 h fasting: equilibrium vs conservative basal")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "basal_equilibrium_vs_conservative.png", dpi=150)
    plt.close(fig)

    return {
        "equilibrium_basal": (t, g_eq),
        "conservative_basal": (t, g_cons),
    }


def plot_meal_30g_vs_60g(cons: float) -> dict:
    params = get_nominal_patient_params()
    state0 = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=cons / BODY_WEIGHT_KG,
    )
    n_steps = int(8 * 60 / DT_MIN)

    meals_30 = MealSchedule.from_iterable([
        MealEvent(time_min=60.0, DG_mmol_per_kg=carbs_g_to_mmol(30.0) / BODY_WEIGHT_KG),
    ])
    meals_60 = MealSchedule.from_iterable([
        MealEvent(time_min=60.0, DG_mmol_per_kg=carbs_g_to_mmol(60.0) / BODY_WEIGHT_KG),
    ])

    arr30, t = _run_steps(state0.copy(), n_steps, cons, meal_schedule=meals_30)
    arr60, _ = _run_steps(state0.copy(), n_steps, cons, meal_schedule=meals_60)
    g30 = _glucose_mgdl(arr30)
    g60 = _glucose_mgdl(arr60)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t / 60.0, g30, label="30 g meal", color="tab:green", linewidth=2)
    ax.plot(t / 60.0, g60, label="60 g meal", color="tab:red", linewidth=2)
    ax.axvline(1.0, color="grey", linestyle="--", linewidth=1, label="meal time")
    ax.axhline(110.0, color="grey", linestyle=":", linewidth=1, label="target")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("plasma glucose (mg/dL)")
    ax.set_title(f"Meal response at conservative basal {cons:.4f} U/h")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "meal_30g_vs_60g.png", dpi=150)
    plt.close(fig)

    return {
        "meal_30g": (t, g30),
        "meal_60g": (t, g60),
        "_arr60": arr60,  # used by gut-compartments plot
    }


def plot_closed_form_ug_after_meal(meals: MealSchedule, t: np.ndarray) -> None:
    params = get_nominal_patient_params()
    ug = np.zeros_like(t, dtype=float)
    for i, t_i in enumerate(t):
        ug[i] = gut_glucose_appearance_from_latest_meal(
            float(t_i),
            params,
            meals.latest_event_at(float(t_i)),
        )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t / 60.0, ug, label="UG closed-form", color="tab:purple", linewidth=2)
    ax.axvline(1.0, color="grey", linestyle="--", linewidth=1, label="meal time")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("UG (mmol/(kg*min))")
    ax.set_title("Closed-form Hovorka UG after a 60 g meal")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "closed_form_ug_after_meal.png", dpi=150)
    plt.close(fig)


def plot_bolus_0u_1u_2u(cons: float) -> dict:
    params = get_nominal_patient_params()
    state0 = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=cons / BODY_WEIGHT_KG,
    )
    n_steps = int(8 * 60 / DT_MIN)

    arr0, t = _run_steps(state0.copy(), n_steps, cons)
    arr1, _ = _run_steps(state0.copy(), n_steps, cons,
                         bolus_clinical=(30.0, 1.0, 1.0))
    arr2, _ = _run_steps(state0.copy(), n_steps, cons,
                         bolus_clinical=(30.0, 2.0, 1.0))
    g0 = _glucose_mgdl(arr0)
    g1 = _glucose_mgdl(arr1)
    g2 = _glucose_mgdl(arr2)

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    ax = axes[0]
    ax.plot(t / 60.0, g0, label="no bolus", color="tab:blue", linewidth=2)
    ax.plot(t / 60.0, g1, label="1 U bolus", color="tab:orange", linewidth=2)
    ax.plot(t / 60.0, g2, label="2 U bolus", color="tab:red", linewidth=2)
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=1, label="bolus time")
    ax.axhline(110.0, color="grey", linestyle=":", linewidth=1, label="target")
    ax.axhline(70.0, color="red", linestyle=":", linewidth=1)
    ax.set_ylabel("plasma glucose (mg/dL)")
    ax.set_title(f"Bolus response at conservative basal {cons:.4f} U/h")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(t / 60.0, arr0[:, IDX_I], label="no bolus", color="tab:blue", linewidth=2)
    ax.plot(t / 60.0, arr1[:, IDX_I], label="1 U bolus", color="tab:orange", linewidth=2)
    ax.plot(t / 60.0, arr2[:, IDX_I], label="2 U bolus", color="tab:red", linewidth=2)
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("plasma insulin I (mU/L)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "bolus_0u_1u_2u.png", dpi=150)
    plt.close(fig)

    return {
        "no_bolus": (t, g0),
        "bolus_1U": (t, g1),
        "bolus_2U": (t, g2),
        "_arr2": arr2,  # used by insulin compartments plot
    }


def plot_insulin_compartments_after_bolus(arr2: np.ndarray, t: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t / 60.0, arr2[:, IDX_S1], label="S1 (subq compartment 1)",
            color="tab:cyan", linewidth=2)
    ax.plot(t / 60.0, arr2[:, IDX_S2], label="S2 (subq compartment 2)",
            color="tab:olive", linewidth=2)
    ax.plot(t / 60.0, arr2[:, IDX_I], label="I (plasma insulin, mU/L)",
            color="tab:red", linewidth=2, linestyle="--")
    ax.axvline(0.5, color="grey", linestyle=":", linewidth=1, label="bolus time")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("insulin (mU/kg for S1/S2; mU/L for I)")
    ax.set_title("Insulin compartments after a 2 U bolus (per-kg)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "insulin_compartments_after_bolus.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    eq, cons = _load_basals()
    print()
    print("=" * 64)
    print("Physiology sanity plots")
    print("=" * 64)
    print(f"  equilibrium basal              : {eq:.4f} U/h")
    print(f"  conservative basal (project)   : {cons:.4f} U/h")
    print(f"  output dir                     : {PLOTS_DIR}")
    print("=" * 64)

    print()
    print("[1/5] basal_equilibrium_vs_conservative.png")
    basal_traces = plot_basal_equilibrium_vs_conservative(eq, cons)
    for name, (t, g) in basal_traces.items():
        print(_summary(name, t, g))

    print()
    print("[2/5] meal_30g_vs_60g.png")
    meal_traces = plot_meal_30g_vs_60g(cons)
    for name in ("meal_30g", "meal_60g"):
        t, g = meal_traces[name]
        print(_summary(name, t, g))

    print()
    print("[3/5] closed_form_ug_after_meal.png")
    meals_60 = MealSchedule.from_iterable([
        MealEvent(time_min=60.0, DG_mmol_per_kg=carbs_g_to_mmol(60.0) / BODY_WEIGHT_KG),
    ])
    n_meal = meal_traces["_arr60"].shape[0]
    t_meal = np.arange(n_meal) * DT_MIN
    plot_closed_form_ug_after_meal(meals_60, t_meal)

    print()
    print("[4/5] bolus_0u_1u_2u.png")
    bolus_traces = plot_bolus_0u_1u_2u(cons)
    for name in ("no_bolus", "bolus_1U", "bolus_2U"):
        t, g = bolus_traces[name]
        print(_summary(name, t, g))

    print()
    print("[5/5] insulin_compartments_after_bolus.png")
    arr2 = bolus_traces["_arr2"]
    n_bol = arr2.shape[0]
    t_bol = np.arange(n_bol) * DT_MIN
    plot_insulin_compartments_after_bolus(arr2, t_bol)
    print(f"  S1: peak={arr2[:, IDX_S1].max():8.4f} mU/kg  "
          f"final={arr2[-1, IDX_S1]:8.4f} mU/kg")
    print(f"  S2: peak={arr2[:, IDX_S2].max():8.4f} mU/kg  "
          f"final={arr2[-1, IDX_S2]:8.4f} mU/kg")
    print(f"  I : peak={arr2[:, IDX_I].max():8.2f} mU/L   "
          f"final={arr2[-1, IDX_I]:8.2f} mU/L")

    print()
    print("=" * 64)
    print("All physiology sanity plots written.")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
