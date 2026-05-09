"""Smoke-test the Hovorka simulator on the nominal patient.

Runs three short simulations on the nominal (mean-of-population) patient
and saves a glucose / insulin / meal plot for each into
``artifacts/plots/``:

    1. basal_only.png  - 24 h fasting at the conservative nominal basal.
    2. meal.png        - basal + a single 60 g meal at t=60 min over 8 h.
    3. bolus.png       - basal + a single 2 U bolus at t=30 min over 6 h.

All scripts read the conservative basal from ``artifacts/nominal_basal.json``
if it exists; otherwise they fall back to the same paired defaults as
:data:`src.envs.hovorka_env.DEFAULT_FALLBACK_CONSERVATIVE_BASAL_U_PER_H`
(~0.307 U/h at 70 kg with equilibrium ~0.384 U/h).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

# Make the repo importable when running as a plain script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.envs.hovorka_env import (  # noqa: E402
    DEFAULT_BODY_WEIGHT_KG,
    DEFAULT_FALLBACK_BASAL_U_PER_H,
    load_conservative_basal_u_per_h,
)
from src.envs.hovorka_model import (  # noqa: E402
    IDX_I,
    glucose_mmol_l_from_state,
    simulate_step,
)
from src.envs.insulin import BolusEvent  # noqa: E402
from src.envs.meals import MealEvent, MealSchedule  # noqa: E402
from src.envs.parameters import get_nominal_patient_params  # noqa: E402
from src.envs.patient_profiles import build_fasting_state  # noqa: E402
from src.utils.units import (  # noqa: E402
    carbs_g_to_mmol,
    mmol_l_to_mgdl,
    u_per_h_to_mu_per_min,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_nominal_smoke_tests")

DT_MIN = 5.0
PLOT_DIR = REPO_ROOT / "artifacts" / "plots"

# The simulator core is per-kg; this script presents results in
# clinical units for a 70 kg reference adult.
BODY_WEIGHT_KG: float = DEFAULT_BODY_WEIGHT_KG


def _simulate(
    duration_min: float,
    basal_u_per_h: float,
    meals: MealSchedule | None = None,
    bolus_clinical: Tuple[float, float, float] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(t_min, glucose_mgdl, insulin_u_per_h, latest_meal_dg)``.

    Inputs are in clinical units; converted to per-kg for the simulator
    core via ``BODY_WEIGHT_KG`` at the boundary.

    ``bolus_clinical``, if given, is ``(time_min, bolus_u, duration_min)``.
    """
    params = get_nominal_patient_params()
    state = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=basal_u_per_h / BODY_WEIGHT_KG,
    )

    n_steps = int(round(duration_min / DT_MIN))
    t_min = np.zeros(n_steps + 1)
    g_mgdl = np.zeros(n_steps + 1)
    insulin_u_per_h = np.zeros(n_steps + 1)
    latest_meal_dg = np.zeros(n_steps + 1)
    g_mgdl[0] = mmol_l_to_mgdl(glucose_mmol_l_from_state(state, params))
    insulin_u_per_h[0] = basal_u_per_h
    event0 = meals.latest_event_at(0.0) if meals else None
    latest_meal_dg[0] = event0.DG_mmol_per_kg if event0 is not None else 0.0

    basal_mu_per_kg_min = u_per_h_to_mu_per_min(basal_u_per_h) / BODY_WEIGHT_KG
    bolus_event = (
        BolusEvent(
            time_min=bolus_clinical[0],
            bolus_u_per_kg=bolus_clinical[1] / BODY_WEIGHT_KG,
            duration_min=bolus_clinical[2],
        )
        if bolus_clinical is not None
        else None
    )

    for k in range(n_steps):
        t0 = k * DT_MIN

        def insulin_input(t_local: float, _t0=t0) -> float:
            r = basal_mu_per_kg_min
            if bolus_event is not None:
                r += bolus_event.rate_mu_per_kg_min(_t0 + t_local)
            return r

        def meal_event_fn(t_local: float, _t0=t0):
            if meals is None:
                return None
            event = meals.latest_event_at(_t0 + t_local)
            if event is None:
                return None
            return MealEvent(
                time_min=event.time_min - _t0,
                DG_mmol_per_kg=event.DG_mmol_per_kg,
            )

        result = simulate_step(
            state=state,
            patient_params=params,
            insulin_input_fn=insulin_input,
            dt_min=DT_MIN,
            meal_event_fn=meal_event_fn,
        )
        if not result.success:
            logger.error("solver failed at step %d: %s", k, result.message)
            break
        state = result.state
        t_min[k + 1] = (k + 1) * DT_MIN
        g_mgdl[k + 1] = mmol_l_to_mgdl(glucose_mmol_l_from_state(state, params))
        # Effective average insulin command this step (clinical):
        insulin_u_per_h[k + 1] = basal_u_per_h
        event = meals.latest_event_at(t_min[k + 1]) if meals else None
        latest_meal_dg[k + 1] = event.DG_mmol_per_kg if event is not None else 0.0

    return t_min, g_mgdl, insulin_u_per_h, latest_meal_dg


def _plot_traces(
    title: str,
    out_path: Path,
    t_min: np.ndarray,
    g_mgdl: np.ndarray,
    insulin_u_per_h: np.ndarray,
    latest_meal_dg: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_h = t_min / 60.0

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(t_h, g_mgdl, color="tab:blue")
    axes[0].axhspan(70, 180, color="tab:green", alpha=0.1, label="70-180 mg/dL")
    axes[0].set_ylabel("Glucose (mg/dL)")
    axes[0].set_title(title)
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_h, insulin_u_per_h, color="tab:orange")
    axes[1].set_ylabel("Insulin (U/h)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(t_h, latest_meal_dg, color="tab:red")
    axes[2].set_ylabel("Latest meal DG (mmol/kg)")
    axes[2].set_xlabel("Time (h)")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("saved %s", out_path)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--basal-json",
        default="artifacts/nominal_basal.json",
        help="Path to nominal_basal.json (falls back to %.3f U/h)"
        % DEFAULT_FALLBACK_BASAL_U_PER_H,
    )
    parser.add_argument("--out-dir", default=str(PLOT_DIR))
    args = parser.parse_args(argv)

    basal, source = load_conservative_basal_u_per_h(
        json_path=args.basal_json,
        body_weight_kg=BODY_WEIGHT_KG,
        fallback_u_per_h=DEFAULT_FALLBACK_BASAL_U_PER_H,
    )
    logger.info(
        "conservative basal = %.4f U/h (= %.6f U/(kg*h) at %.0f kg, source=%s)",
        basal, basal / BODY_WEIGHT_KG, BODY_WEIGHT_KG, source,
    )

    out_dir = Path(args.out_dir)

    # 1. basal-only 24 h
    t, g, ins, meal = _simulate(duration_min=24 * 60, basal_u_per_h=basal)
    _plot_traces(
        "Basal-only 24 h (nominal patient)", out_dir / "basal_only.png",
        t, g, ins, meal,
    )

    # 2. meal 8 h
    meals = MealSchedule.from_iterable([
        MealEvent(time_min=60.0, DG_mmol_per_kg=carbs_g_to_mmol(60.0) / BODY_WEIGHT_KG),
    ])
    t, g, ins, meal = _simulate(
        duration_min=8 * 60, basal_u_per_h=basal, meals=meals,
    )
    _plot_traces(
        "Meal response: 60 g at t=60 min (8 h)", out_dir / "meal.png",
        t, g, ins, meal,
    )

    # 3. bolus 6 h
    t, g, ins, meal = _simulate(
        duration_min=6 * 60, basal_u_per_h=basal,
        bolus_clinical=(30.0, 2.0, 1.0),
    )
    _plot_traces(
        "Bolus response: 2 U at t=30 min (6 h)", out_dir / "bolus.png",
        t, g, ins, meal,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
