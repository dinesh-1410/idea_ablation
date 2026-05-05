"""Safety shield for insulin dosing.

This module implements the post-hoc safety filter applied to a
controller's commanded basal rate. Currently it enforces a single rule:

* **Positive-IOB cap.** OpenAPS-style net IOB (computed by
  :mod:`src.safety.iob`) is projected forward by adding the candidate
  basal-deviation event the env *would* commit at the current step. If
  ``max(0, projected_iob)`` exceeds :data:`DEFAULT_MAX_POSITIVE_NET_IOB_U`,
  the candidate basal is reduced (clipped) until the projection lies at
  the cap. Negative net IOB is **not** treated as a violation -- it
  simply represents prior under-delivery relative to the simulator's
  drift-free fasting equilibrium basal reference.

The shield is intentionally controller-agnostic. The IOB calculator is
imported but does not import the controllers, so this module is the
final boundary between any controller and the simulator pump input.

Disclaimer: academic simulation-only research code; not a medical
device.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from src.safety.iob import (
    InsulinEvent,
    basal_deviation_to_event,
    compute_total_iob,
    default_scheduled_basal_ref_u_per_h,
)

logger = logging.getLogger(__name__)


DEFAULT_MAX_POSITIVE_NET_IOB_U: float = 6.0
"""Cap on positive net IOB (U). Candidate basal commands that would push
``max(0, projected_net_iob)`` above this value are clipped down."""

DEFAULT_MIN_BASAL_U_PER_H: float = 0.0
"""Lower bound on the clipped basal (U/h). Cannot drop below 0 (suspend)."""


@dataclass
class IOBShieldDecision:
    """Diagnostic record for a single shield invocation."""

    candidate_u_per_h: float
    clipped_u_per_h: float
    pre_action_iob: float
    projected_iob: float
    projected_iob_after_clip: float
    cap_hit: bool
    reason: str = ""
    candidate_micro_bolus_u: float = 0.0
    clipped_micro_bolus_u: float = 0.0

    def to_dict(self) -> dict:
        return {
            "candidate_u_per_h": float(self.candidate_u_per_h),
            "clipped_u_per_h": float(self.clipped_u_per_h),
            "pre_action_iob": float(self.pre_action_iob),
            "projected_iob": float(self.projected_iob),
            "projected_iob_after_clip": float(self.projected_iob_after_clip),
            "cap_hit": bool(self.cap_hit),
            "reason": self.reason,
            "candidate_micro_bolus_u": float(self.candidate_micro_bolus_u),
            "clipped_micro_bolus_u": float(self.clipped_micro_bolus_u),
        }


@dataclass
class IOBSafetyShield:
    """Stateless IOB-cap shield applied to candidate basal commands.

    Parameters
    ----------
    max_positive_net_iob_u
        Cap on positive net IOB in U. Defaults to
        :data:`DEFAULT_MAX_POSITIVE_NET_IOB_U` (6 U).
    scheduled_basal_ref_u_per_h
        OpenAPS-style scheduled basal reference. Defaults to the
        simulator's equilibrium basal via
        :func:`src.safety.iob.default_scheduled_basal_ref_u_per_h` --
        i.e. the alias to the existing
        ``equilibrium_basal_u_per_kg_h`` artefact, *not* a new
        constant.
    body_weight_kg
        Used only when ``scheduled_basal_ref_u_per_h`` is None to query
        the equilibrium-basal loader. Defaults to 70 kg.
    min_basal_u_per_h
        Hard lower bound on the clipped command. Defaults to 0 (insulin
        suspend).

    Notes
    -----
    The shield projects the candidate basal as a single
    ``basal_deviation`` event added at ``current_time_min``; that event
    has age 0 and therefore contributes its full units to current IOB.
    The projection is therefore exact (closed-form) and the clip is
    analytic, no numerical search.
    """

    max_positive_net_iob_u: float = DEFAULT_MAX_POSITIVE_NET_IOB_U
    scheduled_basal_ref_u_per_h: Optional[float] = None
    body_weight_kg: float = 70.0
    min_basal_u_per_h: float = DEFAULT_MIN_BASAL_U_PER_H
    decisions: List[IOBShieldDecision] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_positive_net_iob_u < 0.0 or not math.isfinite(
            self.max_positive_net_iob_u
        ):
            raise ValueError(
                "max_positive_net_iob_u must be a non-negative finite number, "
                f"got {self.max_positive_net_iob_u!r}"
            )
        if self.min_basal_u_per_h < 0.0:
            raise ValueError(
                f"min_basal_u_per_h must be >= 0, got {self.min_basal_u_per_h!r}"
            )
        if self.scheduled_basal_ref_u_per_h is None:
            self.scheduled_basal_ref_u_per_h = default_scheduled_basal_ref_u_per_h(
                body_weight_kg=self.body_weight_kg
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def project_iob(
        self,
        candidate_u_per_h: float,
        current_time_min: float,
        dt_min: float,
        events: Sequence[dict],
    ) -> Tuple[float, float]:
        """Return ``(pre_action_iob, projected_iob)`` for a candidate basal.

        ``projected_iob`` is the *signed* net IOB if the candidate basal
        were committed for one ``dt_min`` window. Use ``max(0, ...)`` to
        compare against :attr:`max_positive_net_iob_u`.
        """
        pre = compute_total_iob(events, current_time_min)["iob"]
        delta_u = basal_deviation_to_event(
            candidate_u_per_h,
            dt_min,
            scheduled_basal_ref_u_per_hr=self.scheduled_basal_ref_u_per_h,
        )
        # The candidate event would be inserted at age 0; iob_fraction(0) == 1
        # so the contribution is exactly delta_u.
        return float(pre), float(pre + delta_u)

    def clip_basal(
        self,
        candidate_u_per_h: float,
        current_time_min: float,
        dt_min: float,
        events: Sequence[dict],
    ) -> IOBShieldDecision:
        """Clip ``candidate_u_per_h`` to keep positive net IOB <= cap.

        Returns an :class:`IOBShieldDecision`; the clipped command is
        ``decision.clipped_u_per_h``. The decision is also appended to
        :attr:`decisions` for offline diagnostics.
        """
        if candidate_u_per_h < 0.0 or not math.isfinite(candidate_u_per_h):
            raise ValueError(
                "candidate_u_per_h must be a non-negative finite number, "
                f"got {candidate_u_per_h!r}"
            )
        if dt_min <= 0.0 or not math.isfinite(dt_min):
            raise ValueError(f"dt_min must be > 0, got {dt_min!r}")

        pre, projected = self.project_iob(
            candidate_u_per_h, current_time_min, dt_min, events
        )

        # Negative projected IOB is allowed; the shield only caps the
        # *positive* side.
        if max(0.0, projected) <= self.max_positive_net_iob_u:
            decision = IOBShieldDecision(
                candidate_u_per_h=float(candidate_u_per_h),
                clipped_u_per_h=float(candidate_u_per_h),
                pre_action_iob=pre,
                projected_iob=projected,
                projected_iob_after_clip=projected,
                cap_hit=False,
                reason="under_cap",
            )
            self.decisions.append(decision)
            return decision

        # Solve for the largest basal whose projected IOB sits at the
        # cap (analytic, since iob_fraction(0) == 1 makes the projection
        # linear in the candidate basal).
        sched = float(self.scheduled_basal_ref_u_per_h)
        max_basal = sched + (
            (self.max_positive_net_iob_u - pre) * 60.0 / float(dt_min)
        )
        clipped = max(self.min_basal_u_per_h, min(candidate_u_per_h, max_basal))
        # Re-project after clipping for the diagnostic record.
        _, projected_after = self.project_iob(
            clipped, current_time_min, dt_min, events
        )
        decision = IOBShieldDecision(
            candidate_u_per_h=float(candidate_u_per_h),
            clipped_u_per_h=float(clipped),
            pre_action_iob=pre,
            projected_iob=projected,
            projected_iob_after_clip=projected_after,
            cap_hit=True,
            reason="positive_iob_cap",
        )
        self.decisions.append(decision)
        return decision

    def clip_action(
        self,
        candidate_basal_u_per_h: float,
        candidate_micro_bolus_u: float,
        current_time_min: float,
        dt_min: float,
        events: Sequence[dict],
    ) -> IOBShieldDecision:
        """Clip a 2-D ``(basal_u_per_h, micro_bolus_u)`` action under the IOB cap.

        The combined effect of the candidate basal-deviation event and
        the candidate micro-bolus is projected forward one ``dt_min``
        window. If ``max(0, projected_iob)`` exceeds
        :attr:`max_positive_net_iob_u`, the bolus is removed first and
        the basal is then reduced as in :meth:`clip_basal`. This
        matches the spec: "the safety shield should use
        projected_positive_iob = max(0, projected_iob_after_candidate_action)
        and clip/reject the candidate insulin action".

        Negative net IOB never triggers a clip.
        """
        if candidate_basal_u_per_h < 0.0 or not math.isfinite(
            candidate_basal_u_per_h
        ):
            raise ValueError(
                "candidate_basal_u_per_h must be a non-negative finite number, "
                f"got {candidate_basal_u_per_h!r}"
            )
        if candidate_micro_bolus_u < 0.0 or not math.isfinite(
            candidate_micro_bolus_u
        ):
            raise ValueError(
                "candidate_micro_bolus_u must be a non-negative finite number, "
                f"got {candidate_micro_bolus_u!r}"
            )
        if dt_min <= 0.0 or not math.isfinite(dt_min):
            raise ValueError(f"dt_min must be > 0, got {dt_min!r}")

        pre = compute_total_iob(events, current_time_min)["iob"]
        delta_basal = basal_deviation_to_event(
            candidate_basal_u_per_h,
            dt_min,
            scheduled_basal_ref_u_per_hr=self.scheduled_basal_ref_u_per_h,
        )
        # Both the new basal-deviation event and the candidate micro-bolus
        # are inserted at age 0; iob_fraction(0) == 1 makes the projection
        # exactly linear in their unit values.
        projected = pre + delta_basal + float(candidate_micro_bolus_u)

        cap = float(self.max_positive_net_iob_u)
        if max(0.0, projected) <= cap:
            decision = IOBShieldDecision(
                candidate_u_per_h=float(candidate_basal_u_per_h),
                clipped_u_per_h=float(candidate_basal_u_per_h),
                pre_action_iob=pre,
                projected_iob=projected,
                projected_iob_after_clip=projected,
                cap_hit=False,
                reason="under_cap",
                candidate_micro_bolus_u=float(candidate_micro_bolus_u),
                clipped_micro_bolus_u=float(candidate_micro_bolus_u),
            )
            self.decisions.append(decision)
            return decision

        # 1) Drop the bolus first (bigger marginal IOB per U than basal
        #    over a single dt window).
        clipped_bolus = 0.0
        projected_after_bolus_drop = pre + delta_basal
        if max(0.0, projected_after_bolus_drop) <= cap:
            # Bolus alone caused the violation; partially restore it.
            allowed = cap - (pre + delta_basal)
            clipped_bolus = max(0.0, min(float(candidate_micro_bolus_u), allowed))
            sched = float(self.scheduled_basal_ref_u_per_h)
            clipped_basal = float(candidate_basal_u_per_h)
            projected_after_clip = pre + delta_basal + clipped_bolus
        else:
            # Bolus dropped, basal still over cap -> clip basal too.
            sched = float(self.scheduled_basal_ref_u_per_h)
            max_basal = sched + ((cap - pre) * 60.0 / float(dt_min))
            clipped_basal = max(
                self.min_basal_u_per_h,
                min(float(candidate_basal_u_per_h), max_basal),
            )
            new_delta = basal_deviation_to_event(
                clipped_basal,
                dt_min,
                scheduled_basal_ref_u_per_hr=sched,
            )
            projected_after_clip = pre + new_delta

        decision = IOBShieldDecision(
            candidate_u_per_h=float(candidate_basal_u_per_h),
            clipped_u_per_h=float(clipped_basal),
            pre_action_iob=pre,
            projected_iob=projected,
            projected_iob_after_clip=float(projected_after_clip),
            cap_hit=True,
            reason="positive_iob_cap",
            candidate_micro_bolus_u=float(candidate_micro_bolus_u),
            clipped_micro_bolus_u=float(clipped_bolus),
        )
        self.decisions.append(decision)
        return decision

    def reset(self) -> None:
        """Clear the diagnostic decision log (call at episode start)."""
        self.decisions = []
