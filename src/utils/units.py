"""Unit conversion helpers.

Centralizes every conversion between clinical (user-facing) and model
(internal Hovorka) units so the rest of the codebase never multiplies by
magic numbers inline.

External / clinical units (boundary):
    glucose            mg/dL
    carbohydrate       g
    insulin            U, U/h, U/min

Internal / model units (Hovorka ODE):
    glucose            mmol/L (concentration), mmol (mass in compartments)
    carbohydrate       mmol (and mmol/min for gut input rate)
    insulin            mU, mU/min (and mU/L for plasma concentration)
    time               min

Conversion constants
--------------------
- 1 mmol/L glucose = 18.018 mg/dL  (molar mass of glucose 180.156 g/mol)
- 1 g glucose       = 1000 / 180.156 mmol approx 5.5509 mmol
- 1 U insulin       = 1000 mU (milliunits)
"""
from __future__ import annotations

GLUCOSE_MOLAR_MASS_G_PER_MOL: float = 180.156
"""Molar mass of glucose in g/mol."""

MGDL_PER_MMOL_L: float = GLUCOSE_MOLAR_MASS_G_PER_MOL / 10.0
"""Conversion factor from mmol/L to mg/dL for glucose (approx 18.0156)."""

MMOL_PER_G_GLUCOSE: float = 1000.0 / GLUCOSE_MOLAR_MASS_G_PER_MOL
"""Conversion factor from grams of glucose to mmol (approx 5.5509)."""

MU_PER_U: float = 1000.0
"""Conversion factor from U (units of insulin) to mU (milliunits)."""

MIN_PER_HOUR: float = 60.0


# Glucose ---------------------------------------------------------------------

def mgdl_to_mmol_l(g_mgdl: float) -> float:
    """Convert plasma glucose concentration from mg/dL to mmol/L."""
    return g_mgdl / MGDL_PER_MMOL_L


def mmol_l_to_mgdl(g_mmol_l: float) -> float:
    """Convert plasma glucose concentration from mmol/L to mg/dL."""
    return g_mmol_l * MGDL_PER_MMOL_L


# Carbohydrate ----------------------------------------------------------------

def carbs_g_to_mmol(carbs_g: float) -> float:
    """Convert grams of carbohydrate to mmol (glucose-equivalent)."""
    return carbs_g * MMOL_PER_G_GLUCOSE


def carbs_mmol_to_g(carbs_mmol: float) -> float:
    """Convert mmol of carbohydrate (glucose-equivalent) to grams."""
    return carbs_mmol / MMOL_PER_G_GLUCOSE


# Insulin amount --------------------------------------------------------------

def u_to_mu(units: float) -> float:
    """Convert insulin units (U) to milliunits (mU)."""
    return units * MU_PER_U


def mu_to_u(milliunits: float) -> float:
    """Convert insulin milliunits (mU) to units (U)."""
    return milliunits / MU_PER_U


# Insulin rate ----------------------------------------------------------------

def u_per_h_to_u_per_min(rate_u_per_h: float) -> float:
    """Convert insulin rate from U/h to U/min."""
    return rate_u_per_h / MIN_PER_HOUR


def u_per_min_to_u_per_h(rate_u_per_min: float) -> float:
    """Convert insulin rate from U/min to U/h."""
    return rate_u_per_min * MIN_PER_HOUR


def u_per_min_to_mu_per_min(rate_u_per_min: float) -> float:
    """Convert insulin rate from U/min to mU/min (model-side units)."""
    return rate_u_per_min * MU_PER_U


def mu_per_min_to_u_per_min(rate_mu_per_min: float) -> float:
    """Convert insulin rate from mU/min to U/min (clinical-side units)."""
    return rate_mu_per_min / MU_PER_U


def u_per_h_to_mu_per_min(rate_u_per_h: float) -> float:
    """Convenience: clinical basal rate (U/h) to model basal rate (mU/min)."""
    return u_per_min_to_mu_per_min(u_per_h_to_u_per_min(rate_u_per_h))


def mu_per_min_to_u_per_h(rate_mu_per_min: float) -> float:
    """Convenience: model basal rate (mU/min) to clinical basal rate (U/h)."""
    return u_per_min_to_u_per_h(mu_per_min_to_u_per_min(rate_mu_per_min))
