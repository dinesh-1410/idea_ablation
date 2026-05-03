"""Calibrate the project-level nominal per-kg basal insulin rate.

Runs ``find_nominal_basal`` on the nominal patient and saves the result
to ``artifacts/nominal_basal.json`` (which the Gym env will then pick up
on subsequent runs). The simulator core is body-weight normalised, so
the calibrated basal is reported per-kg of body weight (U/(kg*h)).
For human readability the script also prints the absolute U/h
equivalent for the conventional 70 kg reference adult.

Also prints, side by side:

- ``equilibrium_basal_u_per_kg_h``     -- holds glucose at target (per-kg)
- ``conservative_basal_u_per_kg_h``    -- 0.8 x equilibrium (project basal)
- conservative / equilibrium ratio
- absolute U/h equivalents for a 70 kg adult
- final glucose after a 24 h fasting simulation at each basal
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.envs.basal_calibration import (  # noqa: E402
    SolverConfig,
    _simulate_fasting,
    calibrate_and_save,
)
from src.envs.parameters import get_nominal_patient_params  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("calibrate_nominal_basal")


REFERENCE_ADULT_BODY_WEIGHT_KG: float = 70.0
"""Conventional reference adult body weight, used here only to print
absolute U/h equivalents alongside the per-kg calibration result."""


def _final_glucose_at(basal_u_per_kg_h: float, duration_hours: float,
                      target_glucose_mgdl: float, dt_min: float = 5.0) -> float:
    """Return final glucose (mg/dL) after a fasting sim at ``basal_u_per_kg_h``."""
    params = get_nominal_patient_params()
    _, G, success = _simulate_fasting(
        patient_params=params,
        basal_u_per_kg_h=basal_u_per_kg_h,
        duration_min=duration_hours * 60.0,
        dt_min=dt_min,
        solver_config=SolverConfig(),
        initial_glucose_mgdl=target_glucose_mgdl,
    )
    if not success:
        return float("nan")
    return float(G[-1])


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/nominal_basal.json")
    parser.add_argument("--target-glucose-mgdl", type=float, default=110.0)
    parser.add_argument("--duration-hours", type=float, default=24.0)
    parser.add_argument("--basal-min-u-per-kg-h", type=float, default=0.0)
    parser.add_argument("--basal-max-u-per-kg-h", type=float, default=0.05)
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    result, path = calibrate_and_save(
        json_path=str(out_path),
        target_glucose_mgdl=args.target_glucose_mgdl,
        duration_hours=args.duration_hours,
        basal_bounds_u_per_kg_h=(
            args.basal_min_u_per_kg_h, args.basal_max_u_per_kg_h,
        ),
    )

    eq_per_kg = result.equilibrium_basal_u_per_kg_h
    cons_per_kg = result.conservative_basal_u_per_kg_h
    ratio = cons_per_kg / eq_per_kg if eq_per_kg > 0 else float("nan")

    bw_ref = REFERENCE_ADULT_BODY_WEIGHT_KG
    eq_abs = eq_per_kg * bw_ref
    cons_abs = cons_per_kg * bw_ref

    g_final_eq = _final_glucose_at(
        eq_per_kg, args.duration_hours, args.target_glucose_mgdl
    )
    g_final_cons = _final_glucose_at(
        cons_per_kg, args.duration_hours, args.target_glucose_mgdl
    )

    print()
    print("=" * 72)
    print("Nominal-basal calibration summary (per-kg simulator core)")
    print("=" * 72)
    print(f"  target glucose                       : {args.target_glucose_mgdl:7.2f} mg/dL")
    print(f"  simulation duration                  : {args.duration_hours:7.2f} h")
    print(f"  equilibrium basal (per-kg)           : {eq_per_kg:9.6f} U/(kg*h)")
    print(f"  conservative basal (0.8 x eq.)       : {cons_per_kg:9.6f} U/(kg*h)")
    print(f"  conservative / equilibrium           : {ratio:7.4f}")
    print(f"  -- absolute equivalents at {bw_ref:.0f} kg --")
    print(f"  equilibrium basal                    : {eq_abs:7.4f} U/h")
    print(f"  conservative basal                   : {cons_abs:7.4f} U/h")
    print(f"  -- trajectory check --")
    print(f"  final glucose at equilibrium         : {g_final_eq:7.2f} mg/dL")
    print(f"  final glucose at conservative        : {g_final_cons:7.2f} mg/dL")
    print(f"  optimiser objective                  : {result.objective_value:9.4f}")
    print(f"  last-6h drift at equilibrium         : {result.last_6h_drift_mgdl:+7.3f} mg/dL")
    print(f"  solver success                       : {result.solver_success}")
    print("=" * 72)
    print(f"  wrote calibration to                 : {path}")
    print("=" * 72)
    print()

    logger.info(
        "calibration complete: equilibrium=%.6f U/(kg*h) (%.4f U/h @ 70 kg), "
        "conservative=%.6f U/(kg*h) (%.4f U/h @ 70 kg), ratio=%.3f, "
        "G_final_eq=%.2f mg/dL, G_final_cons=%.2f mg/dL",
        eq_per_kg, eq_abs, cons_per_kg, cons_abs, ratio,
        g_final_eq, g_final_cons,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
