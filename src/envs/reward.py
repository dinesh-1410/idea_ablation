"""Kovatchev-style glucose risk + smoothness cost for Hovorka RL training.

Pure penalty reward ``r_t = -C_t`` with an optional shared terminal penalty
(``-200``) on clinical or numerical failure. IOB is **not** part of the cost;
IOB limiting is handled only by the safety shield and observations.

Disclaimer: academic simulation-only research code; not a medical device.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.envs.rl_spec import BASAL_MULTIPLIER_MAX, MICRO_BOLUS_MAX_U

# ---------------------------------------------------------------------------
# Cost coefficients (5-minute control step)
# ---------------------------------------------------------------------------

TERMINAL_PENALTY: float = 200.0

_RISK_WEIGHT: float = 0.01
_BELOW_70_WEIGHT: float = 2.0
_BELOW_54_WEIGHT: float = 8.0
_ABOVE_250_WEIGHT: float = 1.0
_SMOOTHNESS_WEIGHT: float = 0.050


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
) -> Tuple[float, bool, Dict[str, Any]]:
    """Return ``(reward, terminated, reward_info)`` for one env step.

    * **Normal:** ``reward = -C_t`` with decomposed costs in ``reward_info``.
    * **Clinical terminal:** same cost plus ``-TERMINAL_PENALTY``; episode ends.
    * **Solver / invalid numerical glucose:** ``reward = -TERMINAL_PENALTY``;
      no glucose cost terms.

    Parameters
    ----------
    glucose_mgdl
        True simulator plasma glucose (mg/dL), not CGM.
    basal_multiplier, micro_bolus_u
        *Delivered* action this step (after any safety shield).
    prev_basal_multiplier, prev_micro_bolus_u
        Delivered action from the previous step (initialised at reset).
    consecutive_below_54_steps
        Count of consecutive steps with ``G < 54`` *including* the current
        step (update this in the env **before** calling).
    solver_failed
        True if the ODE integrator failed or the state is otherwise numerically
        unusable (env responsibility to set).
    """
    reward_info: Dict[str, Any] = {
        "glucose_mgdl": float(glucose_mgdl),
        "kovatchev_f": None,
        "kovatchev_risk_raw": None,
        "risk_cost": None,
        "below_70_cost": None,
        "below_54_cost": None,
        "above_250_cost": None,
        "smoothness_cost": None,
        "total_cost": None,
        "terminal_penalty": 0.0,
        "failure_reason": None,
    }

    if solver_failed:
        reward_info["failure_reason"] = "solver_failure"
        reward_info["total_cost"] = 0.0
        reward_info["terminal_penalty"] = float(TERMINAL_PENALTY)
        return -TERMINAL_PENALTY, True, reward_info

    if not np.isfinite(glucose_mgdl):
        reward_info["failure_reason"] = "solver_failure"
        reward_info["total_cost"] = 0.0
        reward_info["terminal_penalty"] = float(TERMINAL_PENALTY)
        return -TERMINAL_PENALTY, True, reward_info

    if glucose_mgdl <= 0.0:
        reward_info["failure_reason"] = "invalid_glucose"
        reward_info["total_cost"] = 0.0
        reward_info["terminal_penalty"] = float(TERMINAL_PENALTY)
        return -TERMINAL_PENALTY, True, reward_info

    f_g = kovatchev_f(glucose_mgdl)
    r_k = kovatchev_risk_r_k(glucose_mgdl)
    risk_cost = _RISK_WEIGHT * r_k

    below_70_term = max(0.0, (70.0 - glucose_mgdl) / 16.0)
    below_70_cost = _BELOW_70_WEIGHT * below_70_term * below_70_term

    below_54_term = max(0.0, (54.0 - glucose_mgdl) / 16.0)
    below_54_cost = _BELOW_54_WEIGHT * below_54_term * below_54_term

    above_250_term = max(0.0, (glucose_mgdl - 250.0) / 100.0)
    above_250_cost = _ABOVE_250_WEIGHT * above_250_term * above_250_term

    dm = (float(basal_multiplier) - float(prev_basal_multiplier)) / float(
        BASAL_MULTIPLIER_MAX
    )
    db = (float(micro_bolus_u) - float(prev_micro_bolus_u)) / float(
        MICRO_BOLUS_MAX_U
    )
    smoothness_cost = _SMOOTHNESS_WEIGHT * (dm * dm + db * db)

    total_cost = float(
        risk_cost
        + below_70_cost
        + below_54_cost
        + above_250_cost
        + smoothness_cost
    )

    reward_info.update(
        {
            "kovatchev_f": float(f_g),
            "kovatchev_risk_raw": float(r_k),
            "risk_cost": float(risk_cost),
            "below_70_cost": float(below_70_cost),
            "below_54_cost": float(below_54_cost),
            "above_250_cost": float(above_250_cost),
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

    return float(reward), bool(terminated), reward_info


__all__ = [
    "TERMINAL_PENALTY",
    "compute_reward",
    "kovatchev_f",
    "kovatchev_risk_r_k",
]
