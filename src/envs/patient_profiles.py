"""Patient profile helpers: nominal patient + fasting initial state.

Thin wrappers around :mod:`src.envs.parameters` plus a single utility
``build_fasting_state`` that constructs a physiologically reasonable
8-state initial vector for the simplified Hovorka ODE.

This module does *not* sample patients itself -- that lives in
``parameters.sample_virtual_patient``. It only provides initial-state
construction and a couple of convenience re-exports.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from src.envs.hovorka_model import (
    IDX_I,
    IDX_Q1,
    IDX_Q2,
    IDX_S1,
    IDX_S2,
    IDX_X1,
    IDX_X2,
    IDX_X3,
    STATE_DIM,
)
from src.envs.parameters import (
    HovorkaConstants,
    HovorkaPatientParams,
    get_nominal_patient_params,
    sample_virtual_patient,
)
from src.utils.units import mgdl_to_mmol_l, u_per_h_to_mu_per_min

__all__ = [
    "HovorkaConstants",
    "HovorkaPatientParams",
    "get_nominal_patient_params",
    "sample_virtual_patient",
    "build_fasting_state",
    "DEFAULT_FASTING_GLUCOSE_MGDL",
]


DEFAULT_FASTING_GLUCOSE_MGDL: float = 110.0
"""Default fasting glucose target used for initial-state construction."""


def build_fasting_state(
    params: HovorkaPatientParams,
    glucose_mgdl: float = DEFAULT_FASTING_GLUCOSE_MGDL,
    basal_u_per_kg_h: Optional[float] = None,
) -> np.ndarray:
    """Construct a fasting initial state (no gut content, no recent meal).

    The simulator works in per-kg units, so ``basal_u_per_kg_h`` is a
    body-weight normalised basal infusion rate (U/(kg*h)). Clinical
    callers (env / scripts) divide their absolute U/h pump rate by the
    patient body weight before calling this.

    If ``basal_u_per_kg_h`` is provided, the subcutaneous + plasma
    insulin compartments are initialised at the basal-insulin steady
    state, and the insulin-action variables ``x1, x2, x3`` are set to
    their corresponding equilibria. ``Q2`` is initialised at its
    quasi-steady-state value given ``x1, x2`` (which keeps the glucose
    subsystem from drifting wildly during the first few minutes of
    integration).

    If ``basal_u_per_kg_h`` is None, all insulin / insulin-action
    compartments are zero. Q1 still reflects ``glucose_mgdl``.
    """
    G_mmol_l = mgdl_to_mmol_l(glucose_mgdl)

    state = np.zeros(STATE_DIM, dtype=float)
    # Q1 in mmol/kg = (mmol/L) * (L/kg)
    state[IDX_Q1] = G_mmol_l * params.VG

    if basal_u_per_kg_h is None:
        state[IDX_Q2] = state[IDX_Q1]
        return state

    # Per-kg insulin infusion rate (mU/(kg*min)); the unit conversion
    # itself is body-weight-independent so we reuse u_per_h_to_mu_per_min.
    u_mu_per_kg_min = u_per_h_to_mu_per_min(basal_u_per_kg_h)

    # Subcutaneous compartments (per-kg): dS1/dt = u - S1/TmaxI = 0 -> S1 = u * TmaxI
    S1_eq = u_mu_per_kg_min * params.TmaxI
    S2_eq = S1_eq  # dS2/dt = S1/TmaxI - S2/TmaxI = 0 -> S2 = S1

    # Plasma insulin: dI/dt = S2/(TmaxI*VI) - ke*I = 0 -> I = S2/(TmaxI*VI*ke)
    I_eq = S2_eq / (params.TmaxI * params.VI * params.ke)

    # Insulin action: dxi/dt = -kai*xi + kbi*I = 0 -> xi = kbi*I/kai
    x1_eq = params.kb1 * I_eq / params.ka1
    x2_eq = params.kb2 * I_eq / params.ka2
    x3_eq = params.kb3 * I_eq / params.ka3

    # Glucose Q2 quasi-steady: x1*Q1 - (k12+x2)*Q2 = 0
    Q2_eq = x1_eq * state[IDX_Q1] / (params.k12 + x2_eq) if (params.k12 + x2_eq) > 0 else state[IDX_Q1]

    state[IDX_Q2] = Q2_eq
    state[IDX_S1] = S1_eq
    state[IDX_S2] = S2_eq
    state[IDX_I] = I_eq
    state[IDX_X1] = x1_eq
    state[IDX_X2] = x2_eq
    state[IDX_X3] = x3_eq
    return state
