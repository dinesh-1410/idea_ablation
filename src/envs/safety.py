"""Numerical & physiological safety / sanity checks for the simulator.

Used by both :func:`src.envs.hovorka_model.simulate_step` (indirectly,
through the env) and :class:`src.envs.hovorka_env.HovorkaGymEnv`.
Threshold checks use **true** simulator plasma glucose (mg/dL), not the
post-observation-layer value seen by the policy.

The checks fall in three categories:

1. *Numerical* -- finite values, no NaN/Inf, no large negative biological
   compartments. ``sanitize_state`` clips tiny negatives (within
   ``tolerance``) to zero and raises on large negatives.
2. *Glucose-range* -- soft warning band (40-400 mg/dL by default) and
   catastrophic terminate band (30/600 mg/dL).
3. *Input validity* -- insulin and meal inputs must be non-negative.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Threshold constants (clinical / mg/dL)
# ---------------------------------------------------------------------------

MIN_GLUCOSE_MGDL_WARNING: float = 40.0
MAX_GLUCOSE_MGDL_WARNING: float = 400.0
CATASTROPHIC_LOW_MGDL: float = 30.0
CATASTROPHIC_HIGH_MGDL: float = 600.0

DEFAULT_NEGATIVE_STATE_TOLERANCE: float = 1e-8
"""Tiny negative values within this band are treated as numerical noise."""

DEFAULT_FAIL_NEGATIVE_TOLERANCE: float = 1e-6
"""States more negative than this trigger a hard failure."""


# ---------------------------------------------------------------------------
# Safety flag container
# ---------------------------------------------------------------------------

@dataclass
class SafetyFlags:
    """Diagnostic flags returned in ``info`` from the env each step."""

    state_finite: bool = True
    state_non_negative: bool = True
    glucose_in_warning_band: bool = True
    glucose_catastrophic: bool = False
    solver_success: bool = True
    insulin_input_valid: bool = True
    meal_input_valid: bool = True
    notes: List[str] = field(default_factory=list)

    @property
    def terminate(self) -> bool:
        """Whether the episode should terminate immediately."""
        return (
            self.glucose_catastrophic
            or (not self.state_finite)
            or (not self.solver_success)
            or (not self.state_non_negative)
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "state_finite": self.state_finite,
            "state_non_negative": self.state_non_negative,
            "glucose_in_warning_band": self.glucose_in_warning_band,
            "glucose_catastrophic": self.glucose_catastrophic,
            "solver_success": self.solver_success,
            "insulin_input_valid": self.insulin_input_valid,
            "meal_input_valid": self.meal_input_valid,
            "terminate": self.terminate,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Sanitization
# ---------------------------------------------------------------------------

def sanitize_state(
    state: np.ndarray,
    tolerance: float = DEFAULT_NEGATIVE_STATE_TOLERANCE,
    fail_tolerance: float = DEFAULT_FAIL_NEGATIVE_TOLERANCE,
    raise_on_failure: bool = True,
) -> np.ndarray:
    """Clip tiny negatives and check for catastrophic conditions.

    Parameters
    ----------
    state
        State vector (10-d).
    tolerance
        Magnitudes ``|x| < tolerance`` (where the value is negative) get
        clipped to zero.
    fail_tolerance
        Negative magnitudes ``|x| > fail_tolerance`` are considered a
        hard failure.
    raise_on_failure
        If True, raise ``ValueError`` on hard failure. If False, return
        the (possibly mangled) state and let the caller inspect it.
    """
    if not np.all(np.isfinite(state)):
        msg = "State contains non-finite values (NaN/Inf)."
        if raise_on_failure:
            raise ValueError(msg)
        return state

    cleaned = state.copy()
    neg_mask = cleaned < 0.0
    if np.any(neg_mask):
        # Tiny noise: clip to 0
        small_neg = neg_mask & (cleaned > -tolerance)
        cleaned[small_neg] = 0.0
        # Large negatives: failure
        big_neg = neg_mask & (cleaned <= -fail_tolerance)
        if np.any(big_neg):
            msg = (
                f"State has large negative components beyond tolerance="
                f"{fail_tolerance}: indices={np.where(big_neg)[0].tolist()}, "
                f"values={cleaned[big_neg].tolist()}"
            )
            if raise_on_failure:
                raise ValueError(msg)
            return cleaned
    return cleaned


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def validate_inputs(
    insulin_u_per_h: float,
    meal_carbs_g: float,
) -> None:
    """Raise ``ValueError`` for negative insulin or meal commands."""
    if insulin_u_per_h < 0:
        raise ValueError(
            f"Insulin command must be non-negative U/h, got {insulin_u_per_h}"
        )
    if meal_carbs_g < 0:
        raise ValueError(
            f"Meal carbs must be non-negative grams, got {meal_carbs_g}"
        )


# ---------------------------------------------------------------------------
# Combined per-step assessment
# ---------------------------------------------------------------------------

def assess_step(
    new_state: np.ndarray,
    glucose_mgdl: float,
    solver_success: bool,
    insulin_u_per_h: float,
    meal_carbs_g: float,
    *,
    log_glucose_out_of_band_warning: bool = True,
) -> SafetyFlags:
    """Build a ``SafetyFlags`` object summarising the post-step health.

    This function does *not* raise on failure -- it only sets flags. The
    caller (typically the Gym env) decides whether to terminate.
    """
    flags = SafetyFlags()

    flags.state_finite = bool(np.all(np.isfinite(new_state)))
    if not flags.state_finite:
        flags.notes.append("non-finite state")

    if flags.state_finite:
        # We allow tiny numerical negatives at the env layer; anything
        # bigger is flagged.
        flags.state_non_negative = bool(
            np.all(new_state > -DEFAULT_FAIL_NEGATIVE_TOLERANCE)
        )
        if not flags.state_non_negative:
            flags.notes.append("state has large negative components")

    flags.solver_success = bool(solver_success)
    if not flags.solver_success:
        flags.notes.append("solver_success=False")

    flags.insulin_input_valid = insulin_u_per_h >= 0
    if not flags.insulin_input_valid:
        flags.notes.append(f"insulin_u_per_h<0 ({insulin_u_per_h})")

    flags.meal_input_valid = meal_carbs_g >= 0
    if not flags.meal_input_valid:
        flags.notes.append(f"meal_carbs_g<0 ({meal_carbs_g})")

    if np.isfinite(glucose_mgdl):
        flags.glucose_in_warning_band = (
            MIN_GLUCOSE_MGDL_WARNING <= glucose_mgdl <= MAX_GLUCOSE_MGDL_WARNING
        )
        flags.glucose_catastrophic = (
            glucose_mgdl <= CATASTROPHIC_LOW_MGDL
            or glucose_mgdl >= CATASTROPHIC_HIGH_MGDL
        )
        if flags.glucose_catastrophic:
            flags.notes.append(
                f"catastrophic glucose ({glucose_mgdl:.1f} mg/dL)"
            )
        elif not flags.glucose_in_warning_band:
            if log_glucose_out_of_band_warning:
                logger.warning(
                    "Glucose %.1f mg/dL outside warning band [%.0f, %.0f]",
                    glucose_mgdl,
                    MIN_GLUCOSE_MGDL_WARNING,
                    MAX_GLUCOSE_MGDL_WARNING,
                )
    else:
        flags.glucose_in_warning_band = False
        flags.glucose_catastrophic = True
        flags.notes.append("non-finite glucose")

    return flags
