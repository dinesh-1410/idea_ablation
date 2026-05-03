"""Subcutaneous insulin pump command -> per-kg model insulin input.

Translates per-kg pump commands (basal in U/(kg*h), bolus in U/kg) into
the per-kg model-internal insulin input rate (mU/(kg*min)) that feeds
the Hovorka S1 compartment.

Body weight enters the system only at the env / boundary layer
(``HovorkaGymEnv``); this module is body-weight agnostic. Callers that
hold clinical-side quantities (U/h, U) are responsible for dividing
by the patient body weight before constructing input functions here.

Design notes
------------
- A *basal* command is a continuous infusion. Conversion is just a unit
  change: ``mU/(kg*min) = (U/(kg*h)) * 1000 / 60``.
- A *bolus* is conventionally a Dirac-style instantaneous dose. We
  approximate it as a short *finite* infusion (default 1.0 min) at a
  constant high per-kg rate. This keeps the RHS continuous, plays well
  with ``solve_ivp`` adaptive step control, and integrates to exactly
  the prescribed per-kg dose. Total mU/kg delivered equals the
  prescribed U/kg dose (times 1000); only the time profile is smoothed
  over the bolus window.
- The function returned by ``make_insulin_input_fn`` is a closure with
  no shared state, suitable for use inside parallel envs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from src.utils.units import (
    u_per_h_to_mu_per_min,
    u_to_mu,
)


# Default duration over which a bolus is administered. 1 minute is a
# common compromise between Dirac fidelity and solver stability.
DEFAULT_BOLUS_DURATION_MIN: float = 1.0


@dataclass(frozen=True)
class BolusEvent:
    """A single insulin bolus modelled as a finite-duration per-kg infusion.

    The bolus dose is stored body-weight-normalised (``U/kg``) so this
    module stays body-weight agnostic. Clinical callers convert their
    absolute U bolus by dividing by the patient body weight before
    constructing the event.
    """

    time_min: float
    bolus_u_per_kg: float
    duration_min: float = DEFAULT_BOLUS_DURATION_MIN

    def __post_init__(self) -> None:
        if self.bolus_u_per_kg < 0:
            raise ValueError(
                f"BolusEvent.bolus_u_per_kg must be non-negative, got {self.bolus_u_per_kg}"
            )
        if self.duration_min <= 0:
            raise ValueError(
                f"BolusEvent.duration_min must be positive, got {self.duration_min}"
            )

    @property
    def end_min(self) -> float:
        return self.time_min + self.duration_min

    def rate_mu_per_kg_min(self, t_min: float) -> float:
        """Constant per-kg infusion rate (mU/(kg*min)) inside the bolus window."""
        if t_min < self.time_min or t_min >= self.end_min:
            return 0.0
        return u_to_mu(self.bolus_u_per_kg) / self.duration_min


def make_insulin_input_fn(
    basal_u_per_kg_h: float,
    bolus: Optional[BolusEvent] = None,
) -> Callable[[float], float]:
    """Build an ``insulin_mu_per_kg_min(t_min)`` function from per-kg inputs.

    Parameters
    ----------
    basal_u_per_kg_h
        Continuous basal rate per kg of body weight (U/(kg*h)). Must be
        non-negative.
    bolus
        Optional ``BolusEvent`` (in U/kg) to add on top of the basal
        during one step.

    Returns
    -------
    Callable mapping ``t_min`` (min, relative to the current solver step)
    to ``insulin_mu_per_kg_min`` (mU/(kg*min)) consumed by ``hovorka_rhs``.
    """
    if basal_u_per_kg_h < 0:
        raise ValueError(
            f"basal_u_per_kg_h must be non-negative, got {basal_u_per_kg_h}"
        )

    basal_mu_per_kg_min = u_per_h_to_mu_per_min(basal_u_per_kg_h)

    if bolus is None:
        def fn_basal_only(_t: float) -> float:
            return basal_mu_per_kg_min
        return fn_basal_only

    def fn_with_bolus(t_min: float) -> float:
        return basal_mu_per_kg_min + bolus.rate_mu_per_kg_min(t_min)

    return fn_with_bolus
