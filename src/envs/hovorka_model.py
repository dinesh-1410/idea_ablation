"""Hovorka 2004 glucose-insulin ODE model (per-kg / body-weight normalised).

This module implements the compact non-linear Hovorka model using an
8-state ODE for glucose, insulin kinetics, and insulin action. Gut
appearance uses a simplified Hovorka 2004 closed-form expression driven
by discrete meal events.

The simulator core is fully body-weight normalised: extensive states are
interpreted as per-kg masses, and boundary insulin input is a per-kg
rate. Body weight enters the system only at the env / boundary layer
(``HovorkaGymEnv``) when converting clinical quantities to per-kg units.

State vector ``y`` (8-dim, model-internal per-kg units):

    index   name   meaning                                          unit
    -----   ----   ----------------------------------------------   --------
    0       Q1     accessible glucose mass per kg                   mmol/kg
    1       Q2     non-accessible glucose mass per kg               mmol/kg
    2       S1     subcutaneous insulin compartment 1 per kg        mU/kg
    3       S2     subcutaneous insulin compartment 2 per kg        mU/kg
    4       I      plasma insulin concentration                     mU/L
    5       x1    insulin action on glucose distribution            1/min
    6       x2    insulin action on glucose disposal                1/min
    7       x3    insulin action on endogenous production           dimensionless
Plasma glucose concentration ``G = Q1 / VG`` (with VG in L/kg) and
plasma insulin ``I`` are intensive and therefore unchanged by the
per-kg interpretation.

Meals are handled as discrete events (time, DG in mmol/kg), and gut
appearance ``UG`` is computed with the simplified closed-form Hovorka
expression using only the latest meal. This is intentional for the
training environment where meal spacing is enforced to be large enough
that older tails are negligible.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from src.envs.meals import MealEvent
from src.envs.parameters import HovorkaPatientParams

# ---------------------------------------------------------------------------
# State vector layout
# ---------------------------------------------------------------------------

STATE_DIM: int = 8

IDX_Q1, IDX_Q2 = 0, 1
IDX_S1, IDX_S2 = 2, 3
IDX_I = 4
IDX_X1, IDX_X2, IDX_X3 = 5, 6, 7

STATE_NAMES: Tuple[str, ...] = (
    "Q1", "Q2", "S1", "S2", "I", "x1", "x2", "x3",
)


# ---------------------------------------------------------------------------
# Solver configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SolverConfig:
    """Adaptive ODE solver configuration for ``simulate_step``.

    Defaults follow the project plan:
        - LSODA (auto stiff/non-stiff switching) with BDF / RK45 fallback.
        - Tight tolerances for biological smoothness.
        - ``max_step=1.0`` minute keeps the solver from striding past
          short bolus / meal transients.
    """

    method: str = "LSODA"
    rtol: float = 1e-6
    atol: float = 1e-8
    max_step_min: float = 1.0
    fallback_methods: Tuple[str, ...] = ("BDF", "RK45")


# ---------------------------------------------------------------------------
# Right-hand side
# ---------------------------------------------------------------------------

# Type aliases for boundary inputs.
InsulinInputFn = Callable[[float], float]
MealEventFn = Callable[[float], Optional[MealEvent]]


def gut_glucose_appearance_from_latest_meal(
    t_min: float,
    params: HovorkaPatientParams,
    latest_meal: Optional[MealEvent],
) -> float:
    """Compute closed-form gut appearance ``UG`` from latest discrete meal.

    Uses:
        UG = DG * AG * tau * exp(-tau / TmaxG) / TmaxG^2

    where DG is the latest meal amount in mmol/kg and tau is elapsed
    minutes since that meal.
    """
    if latest_meal is None:
        return 0.0
    tau = t_min - latest_meal.time_min
    if tau < 0.0:
        return 0.0
    DG = latest_meal.DG_mmol_per_kg
    return float(
        DG * params.AG * tau * np.exp(-tau / params.TmaxG) / (params.TmaxG ** 2)
    )


def hovorka_rhs(
    t_min: float,
    y: np.ndarray,
    params: HovorkaPatientParams,
    insulin_input_fn: InsulinInputFn,
    meal_event_fn: Optional[MealEventFn] = None,
) -> np.ndarray:
    """Right-hand side of the simplified Hovorka 8-state per-kg ODE.

    Parameters
    ----------
    t_min
        Time in minutes (passed to ``inputs``).
    y
        State vector in model-internal per-kg units (see module docstring).
    params
        Concrete patient parameters (per-kg).
    insulin_input_fn
        Callable returning insulin input ``u(t)`` in mU/(kg*min), which
        enters S1.
    meal_event_fn
        Optional callable returning the latest discrete meal at ``t_min``.
        If omitted (or no meal exists yet), gut appearance is zero.

    Returns
    -------
    dy/dt with the same shape and indexing as ``y``.
    """
    Q1 = y[IDX_Q1]
    Q2 = y[IDX_Q2]
    S1 = y[IDX_S1]
    S2 = y[IDX_S2]
    I_plasma = y[IDX_I]
    x1 = y[IDX_X1]
    x2 = y[IDX_X2]
    x3 = y[IDX_X3]
    # Boundary input (per-kg rate) -------------------------------------------
    insulin_input_mu_per_kg_min = insulin_input_fn(t_min)

    # Auxiliary quantities ---------------------------------------------------
    VG = params.VG
    VI = params.VI

    G_mmol_l = Q1 / VG  # plasma glucose concentration

    c = params.constants
    # Eq. (F01_c) Non-insulin-dependent glucose flux saturation at low G.
    if G_mmol_l >= c.glucose_threshold_low_mmol_l:
        F01_c = params.F01
    else:
        F01_c = params.F01 * G_mmol_l / c.glucose_threshold_low_mmol_l

    # Eq. (FR) Renal glucose clearance switches on above 9 mmol/L.
    if G_mmol_l < c.glucose_threshold_renal_mmol_l:
        FR = 0.0
    else:
        FR = c.renal_clearance_coeff * (G_mmol_l - c.glucose_threshold_renal_mmol_l) * VG

    latest_meal = meal_event_fn(t_min) if meal_event_fn is not None else None
    # Simplified Hovorka 2004 closed-form gut appearance from latest meal.
    UG = gut_glucose_appearance_from_latest_meal(t_min, params, latest_meal)

    # Allocate derivative vector
    dy = np.empty_like(y)

    # Glucose subsystem -------------------------------------------------------
    # Eq. (1) dQ1/dt = -F01_c - x1*Q1 + k12*Q2 - FR + UG + EGP0*(1 - x3)
    dy[IDX_Q1] = (
        -F01_c
        - x1 * Q1
        + params.k12 * Q2
        - FR
        + UG
        + params.EGP0 * (1.0 - x3)
    )
    # Eq. (2) dQ2/dt = x1*Q1 - (k12 + x2)*Q2
    dy[IDX_Q2] = x1 * Q1 - (params.k12 + x2) * Q2

    # Subcutaneous insulin absorption ----------------------------------------
    # Eq. (3) dS1/dt = u(t) - S1 / TmaxI       u(t) is in mU/(kg*min)
    dy[IDX_S1] = insulin_input_mu_per_kg_min - S1 / params.TmaxI
    # Eq. (4) dS2/dt = S1 / TmaxI - S2 / TmaxI
    dy[IDX_S2] = S1 / params.TmaxI - S2 / params.TmaxI
    # Eq. (5) dI/dt  = S2 / (TmaxI * VI) - ke * I    plasma insulin (mU/L)
    # I stays intensive: S2 in mU/kg and VI in L/kg cancel the kg.
    dy[IDX_I] = S2 / (params.TmaxI * VI) - params.ke * I_plasma

    # Insulin action ----------------------------------------------------------
    # Eq. (6) dx1/dt = -ka1*x1 + kb1*I
    dy[IDX_X1] = -params.ka1 * x1 + params.kb1 * I_plasma
    # Eq. (7) dx2/dt = -ka2*x2 + kb2*I
    dy[IDX_X2] = -params.ka2 * x2 + params.kb2 * I_plasma
    # Eq. (8) dx3/dt = -ka3*x3 + kb3*I
    dy[IDX_X3] = -params.ka3 * x3 + params.kb3 * I_plasma

    return dy


# ---------------------------------------------------------------------------
# Adaptive single-step integrator
# ---------------------------------------------------------------------------

@dataclass
class SimulateStepResult:
    """Output of a single ``simulate_step`` call."""

    state: np.ndarray
    """Final state vector at ``t = dt_min`` (8-d)."""

    success: bool
    """Whether ``solve_ivp`` reported success."""

    method_used: str
    """Solver method that actually produced the result."""

    message: str
    """``solve_ivp.message`` for diagnostics."""

    t_eval: np.ndarray
    """Time grid of the returned trajectory (just the endpoint by default)."""

    y_eval: np.ndarray
    """Trajectory at ``t_eval`` (shape (10, len(t_eval)))."""


def simulate_step(
    state: np.ndarray,
    patient_params: HovorkaPatientParams,
    insulin_input_fn: InsulinInputFn,
    dt_min: float = 5.0,
    solver_config: Optional[SolverConfig] = None,
    debug: bool = False,
    n_eval_points: int = 1,
    meal_event_fn: Optional[MealEventFn] = None,
) -> SimulateStepResult:
    """Integrate the Hovorka ODE forward by ``dt_min`` minutes.

    Parameters
    ----------
    state
        Current state vector (10-d, model-internal units).
    patient_params
        Concrete patient parameters.
    insulin_input_fn
        ``insulin_input_fn(t_min)`` returning per-kg insulin input
        (mU/(kg*min)). Time is measured relative to this integration step.
    dt_min
        Step length in minutes (default 5.0, the project control interval).
    solver_config
        ``SolverConfig`` overriding the default. Defaults to ``SolverConfig()``.
    debug
        If True, raise ``RuntimeError`` on solver failure. If False, return
        a result object with ``success=False`` (used by the Gym env).
    n_eval_points
        Number of points to keep on the trajectory. ``1`` keeps just the
        endpoint (typical for the env hot-loop); higher values are useful
        for scripts that want a 1-min trace.
    meal_event_fn
        Optional closure returning the latest discrete meal at the queried
        local time. If ``None``, no meal effect is applied.

    Returns
    -------
    ``SimulateStepResult``.
    """
    if solver_config is None:
        solver_config = SolverConfig()

    if state.shape != (STATE_DIM,):
        raise ValueError(
            f"state must have shape ({STATE_DIM},), got {state.shape}"
        )

    if not np.all(np.isfinite(state)):
        msg = "Input state contains non-finite values (NaN/Inf)."
        if debug:
            raise RuntimeError(msg)
        return SimulateStepResult(
            state=state.copy(), success=False, method_used="none",
            message=msg, t_eval=np.array([dt_min]),
            y_eval=state.reshape(-1, 1).copy(),
        )

    if n_eval_points < 1:
        raise ValueError("n_eval_points must be >= 1")
    if n_eval_points == 1:
        t_eval = np.array([dt_min], dtype=float)
    else:
        t_eval = np.linspace(0.0, dt_min, n_eval_points, dtype=float)

    methods_to_try = (solver_config.method,) + tuple(solver_config.fallback_methods)

    last_error: Optional[Exception] = None
    last_message: str = ""
    last_method: str = solver_config.method
    for method in methods_to_try:
        try:
            sol = solve_ivp(
                fun=lambda t, y: hovorka_rhs(
                    t,
                    y,
                    patient_params,
                    insulin_input_fn,
                    meal_event_fn=meal_event_fn,
                ),
                t_span=(0.0, dt_min),
                y0=state,
                method=method,
                t_eval=t_eval,
                rtol=solver_config.rtol,
                atol=solver_config.atol,
                max_step=solver_config.max_step_min,
            )
        except Exception as exc:  # solver itself blew up
            last_error = exc
            last_message = f"{method}: {exc}"
            continue

        last_method = method
        last_message = sol.message
        if sol.success and sol.y.shape[1] == t_eval.shape[0]:
            final_state = sol.y[:, -1]
            if not np.all(np.isfinite(final_state)):
                last_message = f"{method}: solver returned non-finite state"
                continue
            return SimulateStepResult(
                state=final_state,
                success=True,
                method_used=method,
                message=sol.message,
                t_eval=sol.t,
                y_eval=sol.y,
            )

    msg = f"solve_ivp failed for all methods {methods_to_try}: {last_message}"
    if debug:
        raise RuntimeError(msg) from last_error
    return SimulateStepResult(
        state=state.copy(),
        success=False,
        method_used=last_method,
        message=msg,
        t_eval=t_eval,
        y_eval=np.tile(state.reshape(-1, 1), (1, t_eval.shape[0])),
    )


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def glucose_mmol_l_from_state(state: np.ndarray, params: HovorkaPatientParams) -> float:
    """Compute plasma glucose concentration G = Q1 / VG (mmol/L)."""
    return float(state[IDX_Q1] / params.VG)


def plasma_insulin_mu_per_l_from_state(state: np.ndarray) -> float:
    """Return the plasma-insulin state component I (mU/L)."""
    return float(state[IDX_I])
