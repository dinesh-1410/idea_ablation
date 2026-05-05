"""Deterministic RL insulin safety shield (glucose bands, IOB step ceiling).

Transforms a raw 2-D Gymnasium action into a safe delivered command before the
simulator integrates insulin. Does **not** terminate episodes; termination
remains the responsibility of the environment / reward logic.

Disclaimer: academic simulation-only research code; not a medical device.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Aligned with :data:`src.controllers.safety_shield.DEFAULT_MAX_POSITIVE_NET_IOB_U`.
DEFAULT_RL_SHIELD_IOB_MAX_U: float = 6.0

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (single source for shield constants)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InsulinRLSafetyShieldConfig:
    basal_multiplier_min: float = 0.0
    basal_multiplier_max: float = 1.5

    micro_bolus_min: float = 0.0
    micro_bolus_max: float = 0.20

    micro_bolus_threshold: float = 140.0
    micro_bolus_cap_140_180: float = 0.05
    micro_bolus_cap_180_250: float = 0.10
    micro_bolus_cap_above_250: float = 0.20

    severe_low_threshold: float = 54.0
    low_glucose_threshold: float = 70.0
    low_glucose_max_basal_multiplier: float = 0.5

    post_severe_low_lockout_steps: int = 6

    invalid_action_default_basal_multiplier: float = 0.8
    invalid_action_default_micro_bolus: float = 0.0

    iob_max_u: float = DEFAULT_RL_SHIELD_IOB_MAX_U


class InsulinRLSafetyShield:
    """Post-process ``[basal_multiplier, micro_bolus_u]`` before pump delivery."""

    def __init__(self, config: Optional[InsulinRLSafetyShieldConfig] = None) -> None:
        self.config = (
            config if config is not None else InsulinRLSafetyShieldConfig()
        )

    def reset(self) -> None:
        """API hook for episode resets (stateless shield: no-op)."""
        return None

    def apply(
        self,
        raw_action: np.ndarray,
        glucose_mgdl: float,
        iob_current: float,
        *,
        scheduled_basal_u_per_h: float,
        dt_min: float = 5.0,
        recent_glucose_history: Optional[Sequence[float]] = None,
        step_index: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Return ``(safe_action float32 (2,), info_dict)``.

        Parameters
        ----------
        raw_action
            Agent output **before** Gymnasium Box clipping (may be NaN/Inf).
        glucose_mgdl
            True simulator plasma glucose (mg/dL) at the **start** of the step.
        iob_current
            Signed net IOB (U) from the project's IOB calculator, **before**
            this step's delivery is booked.
        scheduled_basal_u_per_h
            Env scheduled basal reference (U/h); must match pump scaling.
        dt_min
            Control interval (minutes); default 5.
        recent_glucose_history
            Glucose (mg/dL) at the end of recent prior steps, oldest first.
            Used only for post-severe-hypo lockout (any value ``< 54`` in
            window).
        step_index
            Reserved for future use; ignored.
        """
        _ = step_index  # reserved
        cfg = self.config

        raw_a = np.asarray(raw_action, dtype=np.float64).reshape(-1)
        if raw_a.size < 2:
            raise ValueError(
                f"raw_action must have length >= 2, got shape {raw_action.shape}"
            )
        raw_snapshot = np.array(
            [float(raw_a[0]), float(raw_a[1])], dtype=np.float32
        )

        reasons: List[str] = []
        intervened = False

        m = float(raw_a[0])
        b = float(raw_a[1])

        # 1. Sanitize non-finite values
        if not (math.isfinite(m) and math.isfinite(b)):
            logger.warning(
                "InsulinRLSafetyShield: non-finite action %s -> defaults",
                (m, b),
            )
            m = float(cfg.invalid_action_default_basal_multiplier)
            b = float(cfg.invalid_action_default_micro_bolus)
            reasons.append("invalid_action_sanitized")
            intervened = True

        # 2. Clip to environment bounds
        m_prev_clip = m
        b_prev_clip = b
        m = float(
            min(
                max(m, cfg.basal_multiplier_min),
                cfg.basal_multiplier_max,
            )
        )
        b = float(
            min(max(b, cfg.micro_bolus_min), cfg.micro_bolus_max)
        )
        if m != m_prev_clip or b != b_prev_clip:
            reasons.append("action_clipped")
            intervened = True

        g = glucose_mgdl
        g_finite = math.isfinite(g)

        # 3. Micro-bolus caps by glucose (before low-glucose suspend)
        if g_finite:
            if g < cfg.micro_bolus_threshold:
                b_new = 0.0
                if b_new != b:
                    reasons.append("micro_bolus_zero_below_140")
                    intervened = True
                b = b_new
            elif g < 180.0:
                cap = cfg.micro_bolus_cap_140_180
                b_new = min(b, cap)
                if b_new != b:
                    reasons.append("micro_bolus_cap_140_180")
                    intervened = True
                b = b_new
            elif g < 250.0:
                cap = cfg.micro_bolus_cap_180_250
                b_new = min(b, cap)
                if b_new != b:
                    reasons.append("micro_bolus_cap_180_250")
                    intervened = True
                b = b_new
            else:
                cap = cfg.micro_bolus_cap_above_250
                b_new = min(b, cap)
                if b_new != b:
                    reasons.append("micro_bolus_cap_above_250")
                    intervened = True
                b = b_new

        # 4. Low-glucose suspend / basal cap (no episode termination)
        if g_finite:
            if g < cfg.severe_low_threshold:
                m_new = 0.0
                if m_new != m:
                    reasons.append("severe_low_insulin_shutoff")
                    intervened = True
                m = m_new
            elif g < cfg.low_glucose_threshold:
                m_new = min(m, cfg.low_glucose_max_basal_multiplier)
                if m_new != m:
                    reasons.append("low_glucose_basal_limited")
                    intervened = True
                m = m_new

        # 5. Post severe-hypo lockout window (only if G<54 occurred recently)
        hist = recent_glucose_history or ()
        severe_in_window = any(
            (math.isfinite(x) and float(x) < cfg.severe_low_threshold)
            for x in hist
        )
        if severe_in_window:
            m_before = m
            b_before = b
            m = min(m, cfg.low_glucose_max_basal_multiplier)
            b = 0.0
            if m != m_before or b != b_before:
                reasons.append("post_severe_low_lockout")
                intervened = True

        # 6. IOB step ceiling (treat step insulin as additive load)
        dt_hours = float(dt_min) / 60.0
        sched = float(scheduled_basal_u_per_h)
        iob_max = float(cfg.iob_max_u)
        iob_val = float(iob_current)

        remaining_capacity = iob_max - iob_val
        if remaining_capacity <= 0.0:
            if m != 0.0 or b != 0.0:
                intervened = True
            reasons.append("iob_ceiling_already_exceeded")
            reasons.append("iob_ceiling_projection")
            m, b = 0.0, 0.0
        else:
            basal_units = m * sched * dt_hours
            proposed = basal_units + b
            if proposed > remaining_capacity + 1e-12:
                excess = proposed - remaining_capacity
                b_new = b
                basal_u_new = basal_units

                micro_reduction = min(b_new, excess)
                b_new -= micro_reduction
                excess -= micro_reduction

                basal_reduction = min(basal_u_new, excess)
                basal_u_new -= basal_reduction
                excess -= basal_reduction

                if sched > 0.0 and dt_hours > 0.0:
                    m_new = basal_u_new / (sched * dt_hours)
                else:
                    m_new = 0.0

                if abs(m_new - m) > 1e-9 or abs(b_new - b) > 1e-9:
                    reasons.append("iob_ceiling_projection")
                    intervened = True
                m, b = float(m_new), float(b_new)

        # 7. Final defensive clip
        m = float(
            min(
                max(m, cfg.basal_multiplier_min),
                cfg.basal_multiplier_max,
            )
        )
        b = float(
            min(max(b, cfg.micro_bolus_min), cfg.micro_bolus_max)
        )

        safe = np.array([m, b], dtype=np.float32)
        info: Dict[str, Any] = {
            "raw_action": raw_snapshot,
            "shielded_action": safe.copy(),
            "shield_intervened": bool(intervened),
            "shield_reasons": list(reasons),
        }
        return safe, info


# Backwards-compatible alias
SafetyShield = InsulinRLSafetyShield

__all__ = [
    "DEFAULT_RL_SHIELD_IOB_MAX_U",
    "InsulinRLSafetyShield",
    "InsulinRLSafetyShieldConfig",
    "SafetyShield",
]
