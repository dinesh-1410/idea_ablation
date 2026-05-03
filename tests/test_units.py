"""Unit-conversion sanity checks (Task 7 #5)."""
from __future__ import annotations

import math

import pytest

from src.utils.units import (
    MGDL_PER_MMOL_L,
    MMOL_PER_G_GLUCOSE,
    carbs_g_to_mmol,
    carbs_mmol_to_g,
    mgdl_to_mmol_l,
    mmol_l_to_mgdl,
    mu_per_min_to_u_per_h,
    mu_per_min_to_u_per_min,
    mu_to_u,
    u_per_h_to_mu_per_min,
    u_per_h_to_u_per_min,
    u_per_min_to_mu_per_min,
    u_per_min_to_u_per_h,
    u_to_mu,
)


def test_glucose_round_trip():
    assert mmol_l_to_mgdl(10.0) == pytest.approx(180.156, rel=1e-6)
    assert mgdl_to_mmol_l(180.156) == pytest.approx(10.0, rel=1e-6)
    # Spec example: 180.18 mg/dL -> ~10 mmol/L (allow tolerance for the
    # conventional 18.018 rounding mentioned in the task).
    assert mgdl_to_mmol_l(180.18) == pytest.approx(10.0, rel=2e-4)
    assert mmol_l_to_mgdl(mgdl_to_mmol_l(123.4)) == pytest.approx(123.4, rel=1e-12)


def test_glucose_constant_value():
    # 1 mmol/L glucose ~ 18.018 mg/dL; we use the more precise 18.0156.
    assert MGDL_PER_MMOL_L == pytest.approx(18.0156, rel=1e-4)


def test_carb_conversions():
    # 1 g glucose -> ~5.551 mmol
    assert carbs_g_to_mmol(1.0) == pytest.approx(5.551, abs=1e-3)
    assert MMOL_PER_G_GLUCOSE == pytest.approx(5.551, abs=1e-3)
    # round-trip
    assert carbs_mmol_to_g(carbs_g_to_mmol(60.0)) == pytest.approx(60.0, rel=1e-12)


def test_insulin_amount_round_trip():
    assert u_to_mu(1.0) == 1000.0
    assert mu_to_u(1000.0) == 1.0
    assert mu_to_u(u_to_mu(2.5)) == pytest.approx(2.5, rel=1e-12)


def test_insulin_rate_round_trip():
    assert u_per_h_to_u_per_min(60.0) == pytest.approx(1.0, rel=1e-12)
    assert u_per_min_to_u_per_h(1.0) == pytest.approx(60.0, rel=1e-12)
    assert u_per_min_to_mu_per_min(0.01) == pytest.approx(10.0, rel=1e-12)
    assert mu_per_min_to_u_per_min(10.0) == pytest.approx(0.01, rel=1e-12)
    # Composite helpers
    assert u_per_h_to_mu_per_min(1.0) == pytest.approx(1000.0 / 60.0, rel=1e-12)
    assert mu_per_min_to_u_per_h(1000.0 / 60.0) == pytest.approx(1.0, rel=1e-12)


def test_insulin_rate_chain_round_trip():
    for r in [0.0, 0.5, 1.2, 3.7, 10.0]:
        assert math.isclose(
            u_per_min_to_u_per_h(u_per_h_to_u_per_min(r)), r, rel_tol=1e-12
        )
        assert math.isclose(
            mu_per_min_to_u_per_min(u_per_min_to_mu_per_min(r)), r, rel_tol=1e-12
        )
