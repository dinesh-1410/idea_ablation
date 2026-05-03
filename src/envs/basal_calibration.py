"""Calibrate the project-level nominal basal insulin rate (per-kg).

The simulator core is body-weight normalised, so the calibrated basal
is reported per-kg of body weight (U/(kg*h)). Clinical callers (the
Gym env, scripts) recover an absolute U/h pump rate by multiplying by
the patient body weight at the boundary (``HovorkaGymEnv.body_weight_kg``,
default 70 kg).

Procedure (per project plan)
----------------------------
- Use the *nominal* (mean-of-population) Hovorka patient.
- Run a meal-free, bolus-free, fasting simulation at constant per-kg basal.
- Sweep per-kg basal rate over a bracketed range and pick the rate
  whose 24-hour fasting trajectory ends nearest to ``target_glucose_mgdl``
  with low drift in the last 6 hours; heavy penalty for hypoglycemia
  or solver failure.
- Once an equilibrium per-kg basal is identified, store
  ``conservative_basal = 0.8 * equilibrium_basal`` as the project
  nominal per-kg basal -- shared across *all* patients (no per-patient
  personalisation, by design).

Output
------
A small JSON file at ``artifacts/nominal_basal.json``:

::

    {
        "equilibrium_basal_u_per_kg_h": ...,
        "conservative_basal_u_per_kg_h": ...,
        "target_glucose_mgdl": ...,
        "duration_hours": ...,
        "timestamp": "...ISO8601...",
        "parameter_set": {...},
        "objective_value": ...,
        "trajectory_summary": {...}
    }
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from src.envs.hovorka_model import (
    SolverConfig,
    glucose_mmol_l_from_state,
    simulate_step,
)
from src.envs.parameters import (
    HovorkaConstants,
    HovorkaPatientParams,
    get_nominal_patient_params,
    get_population_parameter_table,
)
from src.envs.patient_profiles import build_fasting_state
from src.utils.units import (
    mgdl_to_mmol_l,
    mmol_l_to_mgdl,
    u_per_h_to_mu_per_min,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    equilibrium_basal_u_per_kg_h: float
    conservative_basal_u_per_kg_h: float
    target_glucose_mgdl: float
    duration_hours: float
    objective_value: float
    final_glucose_mgdl: float
    last_6h_drift_mgdl: float
    solver_success: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "equilibrium_basal_u_per_kg_h": self.equilibrium_basal_u_per_kg_h,
            "conservative_basal_u_per_kg_h": self.conservative_basal_u_per_kg_h,
            "target_glucose_mgdl": self.target_glucose_mgdl,
            "duration_hours": self.duration_hours,
            "objective_value": self.objective_value,
            "final_glucose_mgdl": self.final_glucose_mgdl,
            "last_6h_drift_mgdl": self.last_6h_drift_mgdl,
            "solver_success": self.solver_success,
        }


# ---------------------------------------------------------------------------
# Internal: simulate fasting at a given basal
# ---------------------------------------------------------------------------

def _simulate_fasting(
    patient_params: HovorkaPatientParams,
    basal_u_per_kg_h: float,
    duration_min: float,
    dt_min: float,
    solver_config: SolverConfig,
    initial_glucose_mgdl: float,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Run a fasting simulation at constant per-kg basal.

    ``basal_u_per_kg_h`` is the per-kg basal infusion rate (U/(kg*h));
    the simulator core is body-weight normalised throughout.

    Returns ``(t_min, glucose_mgdl, success)``. ``glucose_mgdl`` is the
    glucose trajectory at every control step (including t=0).
    """
    state = build_fasting_state(
        patient_params,
        glucose_mgdl=initial_glucose_mgdl,
        basal_u_per_kg_h=basal_u_per_kg_h,
    )

    n_steps = int(round(duration_min / dt_min))
    t = np.zeros(n_steps + 1)
    G = np.zeros(n_steps + 1)
    G[0] = initial_glucose_mgdl
    success = True

    basal_mu_per_kg_min = u_per_h_to_mu_per_min(basal_u_per_kg_h)

    def insulin_input_fn(_t_local: float) -> float:
        return basal_mu_per_kg_min

    for k in range(n_steps):
        result = simulate_step(
            state=state,
            patient_params=patient_params,
            insulin_input_fn=insulin_input_fn,
            dt_min=dt_min,
            solver_config=solver_config,
            debug=False,
        )
        if not result.success or not np.all(np.isfinite(result.state)):
            success = False
            t[k + 1:] = np.arange(k + 1, n_steps + 1) * dt_min
            G[k + 1:] = np.nan
            return t, G, success
        state = result.state
        g_mmol_l = glucose_mmol_l_from_state(state, patient_params)
        G[k + 1] = mmol_l_to_mgdl(g_mmol_l)
        t[k + 1] = (k + 1) * dt_min

    return t, G, success


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def _objective(
    basal_u_per_kg_h: float,
    *,
    patient_params: HovorkaPatientParams,
    duration_min: float,
    dt_min: float,
    solver_config: SolverConfig,
    target_glucose_mgdl: float,
    initial_glucose_mgdl: float,
    hypo_threshold_mgdl: float,
) -> float:
    """Project objective J(per-kg basal).

    J = (G_final - target)^2
        + 0.1 * (G_last - G_6h_before)^2
        + hypo_penalty * any glucose below hypo_threshold (sum of squares)
        + instability_penalty if solver failed.
    """
    if basal_u_per_kg_h < 0:
        return 1e9

    t, G, success = _simulate_fasting(
        patient_params=patient_params,
        basal_u_per_kg_h=basal_u_per_kg_h,
        duration_min=duration_min,
        dt_min=dt_min,
        solver_config=solver_config,
        initial_glucose_mgdl=initial_glucose_mgdl,
    )

    if not success or np.any(~np.isfinite(G)):
        return 1e9

    G_final = float(G[-1])
    target_term = (G_final - target_glucose_mgdl) ** 2

    six_h_min = 6.0 * 60.0
    n_back = int(round(six_h_min / dt_min))
    if n_back >= len(G):
        drift_term = 0.0
    else:
        drift_term = (G_final - float(G[-1 - n_back])) ** 2

    hypo_mask = G < hypo_threshold_mgdl
    hypo_penalty = float(np.sum((hypo_threshold_mgdl - G[hypo_mask]) ** 2)) * 100.0

    return float(target_term + 0.1 * drift_term + hypo_penalty)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def find_nominal_basal(
    patient_params: Optional[HovorkaPatientParams] = None,
    target_glucose_mgdl: float = 110.0,
    duration_hours: float = 24.0,
    basal_bounds_u_per_kg_h: Tuple[float, float] = (0.0, 0.05),
    dt_min: float = 5.0,
    solver_config: Optional[SolverConfig] = None,
    initial_glucose_mgdl: Optional[float] = None,
    hypo_threshold_mgdl: float = 70.0,
    conservative_factor: float = 0.8,
) -> CalibrationResult:
    """Calibrate the project-level nominal per-kg basal insulin rate.

    Uses :func:`scipy.optimize.minimize_scalar` with the bounded method
    over ``basal_bounds_u_per_kg_h``. The default upper bound of
    0.05 U/(kg*h) corresponds to ~3.5 U/h for a 70 kg adult, comfortably
    above any plausible adult fasting basal.

    Returns
    -------
    ``CalibrationResult`` with both the equilibrium per-kg basal and the
    conservative per-kg basal
    (``conservative_factor * equilibrium``, default factor 0.8 per
    project plan).
    """
    patient_params = patient_params if patient_params is not None else get_nominal_patient_params()
    solver_config = solver_config if solver_config is not None else SolverConfig()
    initial_g = initial_glucose_mgdl if initial_glucose_mgdl is not None else target_glucose_mgdl
    duration_min = float(duration_hours) * 60.0

    def _obj(b: float) -> float:
        return _objective(
            float(b),
            patient_params=patient_params,
            duration_min=duration_min,
            dt_min=dt_min,
            solver_config=solver_config,
            target_glucose_mgdl=target_glucose_mgdl,
            initial_glucose_mgdl=initial_g,
            hypo_threshold_mgdl=hypo_threshold_mgdl,
        )

    res = minimize_scalar(
        _obj,
        bounds=basal_bounds_u_per_kg_h,
        method="bounded",
        options={"xatol": 1e-5},
    )

    equilibrium = float(
        np.clip(res.x, basal_bounds_u_per_kg_h[0], basal_bounds_u_per_kg_h[1])
    )
    conservative = float(conservative_factor * equilibrium)

    # Re-simulate at the chosen basal to record final glucose / drift.
    t, G, success = _simulate_fasting(
        patient_params=patient_params,
        basal_u_per_kg_h=equilibrium,
        duration_min=duration_min,
        dt_min=dt_min,
        solver_config=solver_config,
        initial_glucose_mgdl=initial_g,
    )

    n_back = int(round(6.0 * 60.0 / dt_min))
    G_final = float(G[-1]) if np.all(np.isfinite(G)) else float("nan")
    drift = (
        float(G[-1] - G[-1 - n_back])
        if (np.all(np.isfinite(G)) and n_back < len(G))
        else float("nan")
    )

    return CalibrationResult(
        equilibrium_basal_u_per_kg_h=equilibrium,
        conservative_basal_u_per_kg_h=conservative,
        target_glucose_mgdl=float(target_glucose_mgdl),
        duration_hours=float(duration_hours),
        objective_value=float(res.fun),
        final_glucose_mgdl=G_final,
        last_6h_drift_mgdl=drift,
        solver_success=bool(success),
    )


def save_calibration_json(
    result: CalibrationResult,
    json_path: str = "artifacts/nominal_basal.json",
    parameter_set_name: str = "hovorka_2004_nominal",
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist a calibration result to a JSON artifact."""
    out = Path(json_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pop = get_population_parameter_table()
    parameter_summary = {
        name: {
            "mean": p.mean,
            "std": p.std,
            "unit": p.unit,
            "source": p.source,
            "sampled": p.sampled,
        }
        for name, p in pop.items()
    }
    constants = HovorkaConstants()
    constants_summary = {
        "TmaxI_min": constants.TmaxI_min,
        "AG": constants.AG,
    }

    payload: Dict[str, Any] = {
        **result.to_dict(),
        "parameter_set_name": parameter_set_name,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "constants": constants_summary,
        "population_parameters": parameter_summary,
    }
    if extra:
        payload["extra"] = extra

    out.write_text(json.dumps(payload, indent=2))
    logger.info("Wrote nominal-basal calibration to %s", out)
    return out


# Convenience for ``scripts/calibrate_nominal_basal.py``: kept here so
# the script stays a thin wrapper.
def calibrate_and_save(
    json_path: str = "artifacts/nominal_basal.json",
    target_glucose_mgdl: float = 110.0,
    duration_hours: float = 24.0,
    basal_bounds_u_per_kg_h: Tuple[float, float] = (0.0, 0.05),
) -> Tuple[CalibrationResult, Path]:
    result = find_nominal_basal(
        target_glucose_mgdl=target_glucose_mgdl,
        duration_hours=duration_hours,
        basal_bounds_u_per_kg_h=basal_bounds_u_per_kg_h,
    )
    path = save_calibration_json(result, json_path=json_path)
    return result, path


__all__ = [
    "CalibrationResult",
    "calibrate_and_save",
    "find_nominal_basal",
    "save_calibration_json",
]


# Reference-only: keep imports referenced for type-checking IDEs.
_ = mgdl_to_mmol_l
