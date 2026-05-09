"""Kovatchev-style glucose risk + one-sided insulin excess cost for RL training.

Pure penalty reward ``r_t = -C_t`` with an optional shared terminal penalty
(``-200``) on clinical or numerical failure. IOB is **not** part of the cost;
IOB limiting is handled only by the safety shield and observations.

Insulin above the **scheduled** per-step delivery (``m=1``, ``b=0`` at the
environment scheduled basal rate U/h over the control interval) is penalised;
reductions below schedule incur **no** insulin-magnitude penalty.

Disclaimer: academic simulation-only research code; not a medical device.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.envs.rl_spec import (
    BASAL_MULTIPLIER_MAX,
    CONTROL_INTERVAL_MIN,
    MICRO_BOLUS_MAX_U,
    SCHEDULED_BASAL_U_PER_HR,
)

# ---------------------------------------------------------------------------
# Scheduling reference for reward (aligned with :data:`SCHEDULED_BASAL_U_PER_HR`)
# ---------------------------------------------------------------------------

SCHEDULED_BASAL_RATE_U_PER_HR: float = float(SCHEDULED_BASAL_U_PER_HR)
STEP_MINUTES: float = float(CONTROL_INTERVAL_MIN)
STEP_HOURS: float = STEP_MINUTES / 60.0
MAX_BASAL_MULTIPLIER: float = float(BASAL_MULTIPLIER_MAX)
MAX_MICRO_BOLUS_U: float = float(MICRO_BOLUS_MAX_U)

U_SCHEDULED_STEP_U: float = (
    1.0 * SCHEDULED_BASAL_RATE_U_PER_HR * STEP_HOURS
)
U_MAX_STEP_U: float = (
    MAX_MICRO_BOLUS_U
    + MAX_BASAL_MULTIPLIER * SCHEDULED_BASAL_RATE_U_PER_HR * STEP_HOURS
)
U_EXCESS_MAX_U: float = U_MAX_STEP_U - U_SCHEDULED_STEP_U

# ---------------------------------------------------------------------------
# Cost coefficients (5-minute control step)
# ---------------------------------------------------------------------------

TERMINAL_PENALTY: float = 200.0

_DENOM_BELOW_70: float = 16.0
_DENOM_BELOW_54: float = 16.0
_DENOM_ABOVE_180: float = 70.0
_DENOM_ABOVE_250: float = 70.0

_RISK_WEIGHT: float = 0.01
_BELOW_70_WEIGHT: float = 3.0
_BELOW_54_WEIGHT: float = 25.0
_ABOVE_180_WEIGHT: float = 0.10
_ABOVE_250_WEIGHT: float = 1.25
_EXCESS_INSULIN_WEIGHT: float = 0.020
_SMOOTHNESS_WEIGHT: float = 0.050


def _attach_reward_breakdown(
    reward_info: Dict[str, Any],
    *,
    glucose_risk_penalty_cost: float,
    glucose_cost: float,
    below_70_cost: float,
    below_54_cost: float,
    above_180_cost: float,
    above_250_cost: float,
    excess_insulin_cost: float,
    action_change_cost: float,
    terminal_penalty: float,
) -> None:
    """Single structured view of per-step costs for logging (not used in reward math).

    IOB is **not** penalised in the cost; ``iob_penalty_cost`` is always ``0``.
    """
    gc = float(glucose_cost)
    h180 = float(above_180_cost)
    h250 = float(above_250_cost)
    reward_info["reward_breakdown"] = {
        "glucose_risk_penalty_cost": float(glucose_risk_penalty_cost),
        "glucose_cost": gc,
        "glucose_only_reward": float(-gc),
        "hypo_threshold_penalty_cost": float(below_70_cost),
        "severe_hypo_penalty_cost": float(below_54_cost),
        "hyperglycemia_180_penalty_cost": h180,
        "hyperglycemia_250_penalty_cost": h250,
        "hyperglycemia_penalty_cost_total": float(h180 + h250),
        "insulin_excess_penalty_cost": float(excess_insulin_cost),
        "action_change_penalty_cost": float(action_change_cost),
        "iob_penalty_cost": 0.0,
        "terminal_penalty": float(terminal_penalty),
    }


def _delivered_insulin_step_u(
    basal_multiplier: float,
    micro_bolus_u: float,
    *,
    scheduled_basal_u_per_h: float,
) -> float:
    return float(micro_bolus_u) + float(basal_multiplier) * float(
        scheduled_basal_u_per_h * STEP_HOURS
    )


def kovatchev_f(glucose_mgdl: float) -> float:
    """Risk transform f(G) with G in mg/dL (Kovatchev / CONTROL-IE style)."""
    return float(
        1.509 * ((math.log(glucose_mgdl)) ** 1.084 - 5.381)
    )


def kovatchev_risk_r_k(glucose_mgdl: float) -> float:
    """R_K(G) = 10 * f(G)^2."""
    f_g = kovatchev_f(glucose_mgdl)
    return float(10.0 * f_g * f_g)


def compute_reward(
    glucose_mgdl: float,
    basal_multiplier: float,
    micro_bolus_u: float,
    prev_basal_multiplier: float,
    prev_micro_bolus_u: float,
    consecutive_below_54_steps: int,
    solver_failed: bool = False,
    *,
    scheduled_basal_u_per_h: Optional[float] = None,
) -> Tuple[float, bool, Dict[str, Any]]:
    """Return ``(reward, terminated, reward_info)`` for one env step.

    * **Normal:** ``reward = -C_t`` with decomposed costs in ``reward_info``.
    * **Clinical terminal:** same cost plus ``-TERMINAL_PENALTY``; episode ends.
    * **Solver / non-finite glucose:** ``reward = -TERMINAL_PENALTY``;
      no glucose cost terms.
    * **Glucose <= 0:** ``invalid_glucose``; ``reward = -TERMINAL_PENALTY``.

    Delivered insulin for the excess penalty uses the same scheduled basal
    rate (U/h) as :meth:`src.envs.hovorka_env.HovorkaGymEnv.step` pump scaling.
    When ``scheduled_basal_u_per_h`` is omitted, uses
    :data:`src.envs.rl_spec.SCHEDULED_BASAL_U_PER_HR` (fallback / unit tests).
    """
    sched_rate = (
        float(scheduled_basal_u_per_h)
        if scheduled_basal_u_per_h is not None
        else float(SCHEDULED_BASAL_U_PER_HR)
    )
    u_t = _delivered_insulin_step_u(
        basal_multiplier,
        micro_bolus_u,
        scheduled_basal_u_per_h=sched_rate,
    )
    u_scheduled = float(1.0 * sched_rate * STEP_HOURS)
    excess_u = max(0.0, u_t - u_scheduled)
    u_max_step = float(
        MAX_MICRO_BOLUS_U
        + MAX_BASAL_MULTIPLIER * sched_rate * STEP_HOURS
    )
    u_excess_max = max(u_max_step - u_scheduled, 1e-12)

    reward_info: Dict[str, Any] = {
        "glucose_mgdl": float(glucose_mgdl),
        "kovatchev_f": None,
        "kovatchev_risk_raw": None,
        "risk_cost": None,
        "below_70_cost": None,
        "below_54_cost": None,
        "above_180_cost": None,
        "above_250_cost": None,
        "glucose_cost": None,
        "insulin_delivered_u": float(u_t),
        "scheduled_basal_u_per_h_used": float(sched_rate),
        "excess_insulin_u": float(excess_u),
        "excess_insulin_cost": None,
        "smoothness_cost": None,
        "total_cost": None,
        "terminal_penalty": 0.0,
        "failure_reason": None,
    }

    if solver_failed:
        reward_info["failure_reason"] = "solver_failure"
        reward_info["total_cost"] = 0.0
        reward_info["terminal_penalty"] = float(TERMINAL_PENALTY)
        reward_info["excess_insulin_cost"] = None
        _attach_reward_breakdown(
            reward_info,
            glucose_risk_penalty_cost=0.0,
            glucose_cost=0.0,
            below_70_cost=0.0,
            below_54_cost=0.0,
            above_180_cost=0.0,
            above_250_cost=0.0,
            excess_insulin_cost=0.0,
            action_change_cost=0.0,
            terminal_penalty=float(TERMINAL_PENALTY),
        )
        return -TERMINAL_PENALTY, True, reward_info

    if not np.isfinite(glucose_mgdl):
        reward_info["failure_reason"] = "solver_failure"
        reward_info["total_cost"] = 0.0
        reward_info["terminal_penalty"] = float(TERMINAL_PENALTY)
        reward_info["excess_insulin_cost"] = None
        _attach_reward_breakdown(
            reward_info,
            glucose_risk_penalty_cost=0.0,
            glucose_cost=0.0,
            below_70_cost=0.0,
            below_54_cost=0.0,
            above_180_cost=0.0,
            above_250_cost=0.0,
            excess_insulin_cost=0.0,
            action_change_cost=0.0,
            terminal_penalty=float(TERMINAL_PENALTY),
        )
        return -TERMINAL_PENALTY, True, reward_info

    if glucose_mgdl <= 0.0:
        reward_info["failure_reason"] = "invalid_glucose"
        reward_info["total_cost"] = 0.0
        reward_info["terminal_penalty"] = float(TERMINAL_PENALTY)
        reward_info["excess_insulin_cost"] = None
        _attach_reward_breakdown(
            reward_info,
            glucose_risk_penalty_cost=0.0,
            glucose_cost=0.0,
            below_70_cost=0.0,
            below_54_cost=0.0,
            above_180_cost=0.0,
            above_250_cost=0.0,
            excess_insulin_cost=0.0,
            action_change_cost=0.0,
            terminal_penalty=float(TERMINAL_PENALTY),
        )
        return -TERMINAL_PENALTY, True, reward_info

    f_g = kovatchev_f(glucose_mgdl)
    r_k = kovatchev_risk_r_k(glucose_mgdl)
    risk_cost = _RISK_WEIGHT * r_k

    below_70_term = max(0.0, (70.0 - glucose_mgdl) / _DENOM_BELOW_70)
    below_70_cost = _BELOW_70_WEIGHT * below_70_term * below_70_term

    below_54_term = max(0.0, (54.0 - glucose_mgdl) / _DENOM_BELOW_54)
    below_54_cost = _BELOW_54_WEIGHT * below_54_term * below_54_term

    above_180_term = max(0.0, (glucose_mgdl - 180.0) / _DENOM_ABOVE_180)
    above_180_cost = _ABOVE_180_WEIGHT * above_180_term * above_180_term

    above_250_term = max(0.0, (glucose_mgdl - 250.0) / _DENOM_ABOVE_250)
    above_250_cost = _ABOVE_250_WEIGHT * above_250_term * above_250_term

    glucose_cost = float(
        risk_cost
        + below_70_cost
        + below_54_cost
        + above_180_cost
        + above_250_cost
    )

    norm_excess = max(0.0, excess_u / u_excess_max)
    excess_insulin_cost = _EXCESS_INSULIN_WEIGHT * norm_excess * norm_excess

    dm = (float(basal_multiplier) - float(prev_basal_multiplier)) / float(
        MAX_BASAL_MULTIPLIER
    )
    db = (float(micro_bolus_u) - float(prev_micro_bolus_u)) / float(
        MAX_MICRO_BOLUS_U
    )
    smoothness_cost = _SMOOTHNESS_WEIGHT * (dm * dm + db * db)

    total_cost = float(
        glucose_cost + excess_insulin_cost + smoothness_cost
    )

    reward_info.update(
        {
            "kovatchev_f": float(f_g),
            "kovatchev_risk_raw": float(r_k),
            "risk_cost": float(risk_cost),
            "below_70_cost": float(below_70_cost),
            "below_54_cost": float(below_54_cost),
            "above_180_cost": float(above_180_cost),
            "above_250_cost": float(above_250_cost),
            "glucose_cost": float(glucose_cost),
            "excess_insulin_cost": float(excess_insulin_cost),
            "smoothness_cost": float(smoothness_cost),
            "total_cost": float(total_cost),
        }
    )

    reward = -total_cost
    terminated = False
    failure_reason: Optional[str] = None
    terminal_penalty = 0.0

    if glucose_mgdl < 40.0:
        terminated = True
        failure_reason = "glucose_below_40"
        terminal_penalty = float(TERMINAL_PENALTY)
        reward -= terminal_penalty
    elif glucose_mgdl > 450.0:
        terminated = True
        failure_reason = "glucose_above_450"
        terminal_penalty = float(TERMINAL_PENALTY)
        reward -= terminal_penalty
    elif consecutive_below_54_steps >= 6:
        terminated = True
        failure_reason = "prolonged_below_54"
        terminal_penalty = float(TERMINAL_PENALTY)
        reward -= terminal_penalty

    reward_info["terminal_penalty"] = float(terminal_penalty)
    reward_info["failure_reason"] = failure_reason

    _attach_reward_breakdown(
        reward_info,
        glucose_risk_penalty_cost=float(risk_cost),
        glucose_cost=glucose_cost,
        below_70_cost=below_70_cost,
        below_54_cost=below_54_cost,
        above_180_cost=above_180_cost,
        above_250_cost=above_250_cost,
        excess_insulin_cost=excess_insulin_cost,
        action_change_cost=smoothness_cost,
        terminal_penalty=float(terminal_penalty),
    )

    return float(reward), bool(terminated), reward_info


__all__ = [
    "MAX_BASAL_MULTIPLIER",
    "MAX_MICRO_BOLUS_U",
    "SCHEDULED_BASAL_RATE_U_PER_HR",
    "STEP_HOURS",
    "STEP_MINUTES",
    "TERMINAL_PENALTY",
    "U_EXCESS_MAX_U",
    "U_MAX_STEP_U",
    "U_SCHEDULED_STEP_U",
    "compute_reward",
    "kovatchev_f",
    "kovatchev_risk_r_k",
]
