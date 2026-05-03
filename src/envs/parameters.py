"""Hovorka 2004 parameter system.

Cleanly separates:
    A. Constants (held fixed, never sampled) -- ``HovorkaConstants``.
    B. Population parameters (with mean and either an SD for normal
       sampling or an engineering range for uniform sampling) --
       ``HovorkaPopulationParameter`` / ``get_population_parameter_table``.
    C. The concrete per-patient parameter set used by the ODE --
       ``HovorkaPatientParams``.

Important modelling decisions encoded here:

- ``TmaxI`` is a *constant* (lives in ``HovorkaConstants``,
  ``sampled=False``). It is never drawn by ``sample_virtual_patient``.
- Basal insulin is *not* patient-specific. Whoever needs the nominal
  basal must use the project-level value computed by
  ``src.envs.basal_calibration`` and stored in
  ``artifacts/nominal_basal.json``.
- Each population row carries an explicit ``sampling_mode``:
  ``"normal"`` (uses ``mean`` / ``std``), ``"uniform"`` (uses
  ``lower`` / ``upper``), or ``"fixed"`` (always returns ``mean``).
- ``TmaxG_min`` is sampled *uniformly* on an engineering range
  ([20, 80] min) because Hovorka 2004 / Wilinska 2010 do not publish a
  clean per-patient SD for it. See ``docs/model_audit.md`` section 5b
  for the rationale.

Nominal values follow Hovorka 2004 (`Nonlinear model predictive control
of glucose concentration in subjects with type 1 diabetes`,
Physiol. Meas. 25:905--920) and Wilinska 2010 where indicated.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional

import numpy as np


# ---------------------------------------------------------------------------
# A. Constants
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HovorkaConstants:
    """Parameters deliberately held fixed across patients and episodes.

    These are *not* part of population variability sampling.
    """

    TmaxI_min: float = 55.0
    """Time-to-maximum of subcutaneous insulin absorption (min). Constant."""

    AG: float = 0.8
    """Carbohydrate bioavailability (dimensionless). Constant."""

    glucose_threshold_low_mmol_l: float = 4.5
    """Threshold below which non-insulin-dependent glucose flux F01_c scales
    linearly with G (Hovorka 2004 eq. for F01_c)."""

    glucose_threshold_renal_mmol_l: float = 9.0
    """Renal-clearance threshold; FR is zero below this glucose level."""

    renal_clearance_coeff: float = 0.003
    """Renal clearance rate coefficient (1/min) used in
    ``FR = 0.003 * (G - 9) * VG`` for ``G >= 9 mmol/L``."""


# ---------------------------------------------------------------------------
# B. Population parameter table
# ---------------------------------------------------------------------------

SamplingMode = str  # one of: "fixed", "normal", "uniform"

VALID_SAMPLING_MODES = ("fixed", "normal", "uniform")


@dataclass(frozen=True)
class HovorkaPopulationParameter:
    """One row of the Hovorka population parameter table.

    The combination of ``sampled`` and ``sampling_mode`` controls how
    ``sample_virtual_patient`` treats this row:

    - ``sampled=False`` -> always use ``mean`` (regardless of mode).
    - ``sampled=True`` and ``sampling_mode="fixed"`` -> use ``mean``.
    - ``sampled=True`` and ``sampling_mode="normal"`` -> draw from
      ``Normal(mean, std)`` truncated at +/- N sigma; requires
      ``std is not None``.
    - ``sampled=True`` and ``sampling_mode="uniform"`` -> draw from
      ``Uniform(lower, upper)``; requires ``lower`` and ``upper``
      both set.
    """

    name: str
    mean: float
    std: Optional[float]
    unit: str
    source: str
    sampled: bool
    lower: Optional[float] = None
    upper: Optional[float] = None
    sampling_mode: SamplingMode = "normal"

    def __post_init__(self) -> None:
        if self.sampling_mode not in VALID_SAMPLING_MODES:
            raise ValueError(
                f"{self.name}: sampling_mode must be one of {VALID_SAMPLING_MODES}, "
                f"got {self.sampling_mode!r}"
            )
        if self.sampled and self.sampling_mode == "normal" and self.std is None:
            raise ValueError(
                f"{self.name}: sampling_mode='normal' requires std (got std=None)"
            )
        if self.sampled and self.sampling_mode == "uniform" and (
            self.lower is None or self.upper is None
        ):
            raise ValueError(
                f"{self.name}: sampling_mode='uniform' requires lower and upper "
                f"(got lower={self.lower}, upper={self.upper})"
            )
        if self.lower is not None and self.upper is not None and self.lower >= self.upper:
            raise ValueError(
                f"{self.name}: lower ({self.lower}) must be < upper ({self.upper})"
            )

    def has_valid_sampling_spec(self) -> bool:
        """True if the row's sampling configuration is internally consistent.

        Used by tests to verify that no row is ``sampled=True`` without
        a usable distribution attached.
        """
        if not self.sampled:
            return True
        if self.sampling_mode == "fixed":
            return True
        if self.sampling_mode == "normal":
            return self.std is not None
        if self.sampling_mode == "uniform":
            return self.lower is not None and self.upper is not None
        return False


def get_population_parameter_table() -> Dict[str, HovorkaPopulationParameter]:
    """Return the canonical Hovorka 2004 population parameter table.

    Keys are short Python identifiers used elsewhere in the code (matching
    ``HovorkaPatientParams`` fields). Values carry the mean, SD (if
    available), unit, citation, and a ``sampled`` flag.

    Notes on units used here (model-internal, body-weight normalised):
        - Volumes of distribution VG, VI in L/kg.
        - First-order rate constants in 1/min.
        - Insulin sensitivities S_IT, S_ID, S_IE in (mU * L / min)^-1.
        - Endogenous fluxes F01, EGP0 in mmol/(kg*min).
        - Time-to-max TmaxG in min.

    The Hovorka simulator core works entirely in per-kg state and
    inputs (``Q1, Q2`` in mmol/kg, ``S1, S2`` in mU/kg, insulin input
    in mU/(kg*min), meal input in mmol/(kg*min)). Body weight only
    enters the system at the env / boundary layer
    (``HovorkaGymEnv.body_weight_kg``) when converting clinical
    quantities (U/h pump rates, gram meals) to or from per-kg
    quantities consumed by the ODE.
    """
    table: Dict[str, HovorkaPopulationParameter] = {
        # Distribution volumes (Hovorka 2004 Table 2)
        "VG_L_per_kg": HovorkaPopulationParameter(
            name="VG_L_per_kg", mean=0.16, std=0.02,
            unit="L/kg", source="Hovorka 2004 Tab 2", sampled=True,
        ),
        "VI_L_per_kg": HovorkaPopulationParameter(
            name="VI_L_per_kg", mean=0.12, std=0.012,
            unit="L/kg", source="Hovorka 2004 Tab 2", sampled=True,
        ),

        # Insulin-action deactivation rates
        "ka1_per_min": HovorkaPopulationParameter(
            name="ka1_per_min", mean=0.006, std=0.0023,
            unit="1/min", source="Hovorka 2004 Tab 2", sampled=True,
        ),
        "ka2_per_min": HovorkaPopulationParameter(
            name="ka2_per_min", mean=0.06, std=0.012,
            unit="1/min", source="Hovorka 2004 Tab 2", sampled=True,
        ),
        "ka3_per_min": HovorkaPopulationParameter(
            name="ka3_per_min", mean=0.03, std=0.011,
            unit="1/min", source="Hovorka 2004 Tab 2", sampled=True,
        ),

        # Insulin sensitivities (used to derive kb1, kb2, kb3)
        "SIT": HovorkaPopulationParameter(
            name="SIT", mean=51.2e-4, std=32.09e-4,
            unit="(mU*L/min)^-1", source="Hovorka 2004 Tab 2", sampled=True,
        ),
        "SID": HovorkaPopulationParameter(
            name="SID", mean=8.2e-4, std=4.69e-4,
            unit="(mU*L/min)^-1", source="Hovorka 2004 Tab 2", sampled=True,
        ),
        "SIE": HovorkaPopulationParameter(
            name="SIE", mean=520e-4, std=306.2e-4,
            unit="(mU*L/min)^-1", source="Hovorka 2004 Tab 2", sampled=True,
        ),

        # Plasma insulin elimination + glucose intercompartment transfer
        "ke_per_min": HovorkaPopulationParameter(
            name="ke_per_min", mean=0.138, std=0.036,
            unit="1/min", source="Hovorka 2004 Tab 2", sampled=True,
        ),
        "k12_per_min": HovorkaPopulationParameter(
            name="k12_per_min", mean=0.066, std=0.023,
            unit="1/min", source="Hovorka 2004 Tab 2", sampled=True,
        ),

        # Endogenous fluxes (Hovorka 2004 Table 2; per-kg)
        "F01_mmol_per_kg_min": HovorkaPopulationParameter(
            name="F01_mmol_per_kg_min", mean=0.0097, std=0.0022,
            unit="mmol/(kg*min)", source="Hovorka 2004 Tab 2", sampled=True,
        ),
        "EGP0_mmol_per_kg_min": HovorkaPopulationParameter(
            name="EGP0_mmol_per_kg_min", mean=0.0161, std=0.0039,
            unit="mmol/(kg*min)", source="Hovorka 2004 Tab 2", sampled=True,
        ),

        # Gut absorption time-to-max. Hovorka 2004 / Wilinska 2010 do
        # not publish a clean per-patient SD, so we use a deliberately
        # widened uniform engineering range [20, 80] min.
        # See docs/model_audit.md section 5b for rationale.
        "TmaxG_min": HovorkaPopulationParameter(
            name="TmaxG_min", mean=40.0, std=None,
            unit="min", source="Hovorka 2004 (mean) + project-level engineering range",
            sampled=True,
            lower=20.0, upper=80.0, sampling_mode="uniform",
        ),
    }
    return table


# ---------------------------------------------------------------------------
# C. Concrete patient parameter set used by the ODE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HovorkaPatientParams:
    """Concrete per-kg patient parameters consumed by ``hovorka_model.rhs``.

    All extensive quantities are body-weight normalised (per-kg). Body
    weight is *not* a parameter of the simulator: the ODE state vector
    is interpreted as per-kg masses (``Q1, Q2`` in mmol/kg, ``S1, S2``
    in mU/kg, ``D1, D2`` in mmol/kg) and the boundary inputs are per-kg
    rates (insulin in mU/(kg*min), meal carbs in mmol/(kg*min)). Body
    weight only enters at the env / boundary layer
    (``HovorkaGymEnv.body_weight_kg``) when converting clinical
    quantities to or from these per-kg internals.
    """

    # Compartment volumes (L/kg)
    VG: float
    VI: float

    # Insulin-action deactivation (1/min)
    ka1: float
    ka2: float
    ka3: float

    # Insulin-action activation (1/min per (mU/L))
    kb1: float
    kb2: float
    kb3: float

    # Plasma insulin elimination + glucose redistribution (1/min)
    ke: float
    k12: float

    # Endogenous fluxes (mmol/(kg*min))
    F01: float
    EGP0: float

    # Gut absorption time-to-max (min)
    TmaxG: float

    # Constants kept for convenience and traceability
    TmaxI: float
    AG: float
    constants: HovorkaConstants = field(default_factory=HovorkaConstants)

    @property
    def kb1_per_min(self) -> float:
        return self.kb1

    def with_overrides(self, **kwargs) -> "HovorkaPatientParams":
        """Return a copy with the given fields replaced (frozen-safe)."""
        return replace(self, **kwargs)


def _build_patient_from_means(
    table: Dict[str, HovorkaPopulationParameter],
    constants: HovorkaConstants,
) -> HovorkaPatientParams:
    """Assemble a ``HovorkaPatientParams`` from a parameter map.

    Reads per-kg means straight off the population table, derives
    ``kb1/kb2/kb3`` from the sensitivities, and copies the constants in.
    """
    ka1 = table["ka1_per_min"].mean
    ka2 = table["ka2_per_min"].mean
    ka3 = table["ka3_per_min"].mean
    SIT = table["SIT"].mean
    SID = table["SID"].mean
    SIE = table["SIE"].mean

    return HovorkaPatientParams(
        VG=table["VG_L_per_kg"].mean,
        VI=table["VI_L_per_kg"].mean,
        ka1=ka1,
        ka2=ka2,
        ka3=ka3,
        # kbi = kai * SIi  (Hovorka 2004 -- insulin action eqs)
        kb1=ka1 * SIT,
        kb2=ka2 * SID,
        kb3=ka3 * SIE,
        ke=table["ke_per_min"].mean,
        k12=table["k12_per_min"].mean,
        F01=table["F01_mmol_per_kg_min"].mean,
        EGP0=table["EGP0_mmol_per_kg_min"].mean,
        TmaxG=table["TmaxG_min"].mean,
        TmaxI=constants.TmaxI_min,
        AG=constants.AG,
        constants=constants,
    )


def get_nominal_patient_params(
    constants: Optional[HovorkaConstants] = None,
) -> HovorkaPatientParams:
    """Return the nominal (mean-of-population) Hovorka patient.

    Parameters
    ----------
    constants
        Optional override for the constants block. Defaults to a fresh
        ``HovorkaConstants()``.
    """
    constants = constants if constants is not None else HovorkaConstants()
    return _build_patient_from_means(get_population_parameter_table(), constants)


def sample_virtual_patient(
    seed: Optional[int] = None,
    constants: Optional[HovorkaConstants] = None,
    truncate_at_n_sigma: float = 3.0,
    min_value_eps: float = 1e-9,
) -> HovorkaPatientParams:
    """Sample a virtual patient from the population parameter table.

    Sampling rules per row (see ``HovorkaPopulationParameter``):

    - ``sampled=False`` or ``sampling_mode="fixed"`` -> keep ``mean``.
    - ``sampling_mode="normal"`` -> draw from
      ``Normal(mean, std)`` clipped to ``mean +/- truncate_at_n_sigma * std``
      and then to ``min_value_eps`` to keep rate constants strictly
      positive.
    - ``sampling_mode="uniform"`` -> draw from ``Uniform(lower, upper)``.

    Constants (e.g. ``TmaxI``) are *never* drawn.

    The sampler uses ``numpy.random.default_rng(seed)`` so calls with
    the same ``seed`` are bit-for-bit reproducible.
    """
    rng = np.random.default_rng(seed)
    table = get_population_parameter_table()
    constants = constants if constants is not None else HovorkaConstants()

    sampled_table: Dict[str, HovorkaPopulationParameter] = {}
    for name, p in table.items():
        if not p.sampled or p.sampling_mode == "fixed":
            sampled_table[name] = p
            continue

        if p.sampling_mode == "normal":
            assert p.std is not None  # enforced by HovorkaPopulationParameter.__post_init__
            lo = p.mean - truncate_at_n_sigma * p.std
            hi = p.mean + truncate_at_n_sigma * p.std
            draw = float(np.clip(rng.normal(loc=p.mean, scale=p.std), lo, hi))
        elif p.sampling_mode == "uniform":
            assert p.lower is not None and p.upper is not None
            draw = float(rng.uniform(low=p.lower, high=p.upper))
        else:  # pragma: no cover -- guarded by __post_init__
            raise ValueError(
                f"{name}: unknown sampling_mode {p.sampling_mode!r}"
            )

        draw = max(draw, min_value_eps)
        sampled_table[name] = HovorkaPopulationParameter(
            name=p.name, mean=draw, std=p.std, unit=p.unit,
            source=p.source, sampled=p.sampled,
            lower=p.lower, upper=p.upper, sampling_mode=p.sampling_mode,
        )

    return _build_patient_from_means(sampled_table, constants)
