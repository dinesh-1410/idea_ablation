"""Hovorka RHS derivative sanity tests (Task 7 #1).

Replaces the original ``tests/test_hovorka_model.py`` stub.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.envs.hovorka_model import STATE_DIM, hovorka_rhs
from src.envs.parameters import (
    HovorkaConstants,
    get_nominal_patient_params,
    get_population_parameter_table,
    sample_virtual_patient,
)
from src.envs.patient_profiles import build_fasting_state


# Reference adult body weight used to rescale clinical (U/h) basals
# into the per-kg form consumed by the simulator core.
BODY_WEIGHT_KG: float = 70.0


def _zero_inputs(_t):
    return 0.0


def _basal_only_inputs(basal_mu_per_kg_min: float):
    def fn(_t):
        return basal_mu_per_kg_min
    return fn


def _basal_inputs_from_u_per_h(basal_u_per_h: float):
    """Build a basal-only inputs function from a clinical U/h rate."""
    basal_mu_per_kg_min = (basal_u_per_h * 1000.0 / 60.0) / BODY_WEIGHT_KG
    return _basal_only_inputs(basal_mu_per_kg_min)


def test_rhs_returns_correct_shape_and_finite():
    params = get_nominal_patient_params()
    state = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=0.5 / BODY_WEIGHT_KG,
    )
    dy = hovorka_rhs(0.0, state, params, _basal_inputs_from_u_per_h(0.5))
    assert dy.shape == (STATE_DIM,)
    assert np.all(np.isfinite(dy))


def test_rhs_at_strict_zero_state_finite():
    params = get_nominal_patient_params()
    state = np.zeros(STATE_DIM, dtype=float)
    dy = hovorka_rhs(0.0, state, params, _zero_inputs)
    assert dy.shape == (STATE_DIM,)
    assert np.all(np.isfinite(dy))


def test_rhs_no_absurdly_large_values():
    """At fasting steady state with the calibrated-ish basal, the RHS
    should be small in magnitude (we're near equilibrium)."""
    params = get_nominal_patient_params()
    state = build_fasting_state(
        params, glucose_mgdl=110.0,
        basal_u_per_kg_h=0.5 / BODY_WEIGHT_KG,
    )
    dy = hovorka_rhs(0.0, state, params, _basal_inputs_from_u_per_h(0.5))
    # Plenty of headroom; just guarding against pathological cases.
    assert np.max(np.abs(dy)) < 1e3, f"RHS magnitudes too large: {dy}"


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_rhs_finite_for_random_perturbed_state(seed: int):
    params = get_nominal_patient_params()
    rng = np.random.default_rng(seed)
    state = build_fasting_state(
        params, glucose_mgdl=120.0,
        basal_u_per_kg_h=0.6 / BODY_WEIGHT_KG,
    )
    state = state + rng.uniform(0.0, 0.1, size=STATE_DIM) * np.abs(state)
    dy = hovorka_rhs(10.0, state, params, _basal_inputs_from_u_per_h(0.6))
    assert np.all(np.isfinite(dy))


def test_population_table_has_valid_sampling_specs():
    """Every population row must declare a usable distribution.

    Replaces the old ``test_population_table_warns_on_missing_std_but_does_not_fail``
    now that the schema supports both normal and uniform sampling.
    """
    table = get_population_parameter_table()
    invalid = [name for name, p in table.items() if not p.has_valid_sampling_spec()]
    assert not invalid, (
        f"Rows with sampled=True but no usable distribution: {invalid}"
    )


def test_tmaxi_is_constant_not_in_population_table():
    """TmaxI must live in HovorkaConstants and never be sampled."""
    table = get_population_parameter_table()
    assert "TmaxI_min" not in table
    constants = HovorkaConstants()
    assert constants.TmaxI_min == 55.0


def test_tmaxg_is_constant_not_in_population_table():
    """TmaxG must live in HovorkaConstants and never be sampled."""
    table = get_population_parameter_table()
    assert "TmaxG_min" not in table
    constants = HovorkaConstants()
    assert constants.TmaxG_min == 40.0


@pytest.mark.parametrize("seed", [0, 1, 42, 100])
def test_sample_virtual_patient_fixed_blocks_match_constants(seed: int):
    c = HovorkaConstants()
    p = sample_virtual_patient(seed=seed)
    assert p.VG == c.VG_L_per_kg == 0.16
    assert p.VI == c.VI_L_per_kg == 0.12
    assert p.ka1 == c.ka1_per_min == 0.006
    assert p.ka2 == c.ka2_per_min == 0.06
    assert p.ka3 == c.ka3_per_min == 0.03
    assert p.ke == c.ke_per_min == 0.138
    assert p.k12 == c.k12_per_min == 0.066
    assert p.TmaxG == c.TmaxG_min == 40.0
    assert p.TmaxI == c.TmaxI_min


def test_volume_and_rate_constants_not_in_population_table():
    table = get_population_parameter_table()
    for key in (
        "VG_L_per_kg",
        "VI_L_per_kg",
        "ka1_per_min",
        "ka2_per_min",
        "ka3_per_min",
        "ke_per_min",
        "k12_per_min",
    ):
        assert key not in table


def test_sample_virtual_patient_is_reproducible():
    """Same seed -> bit-identical patient parameters."""
    a = sample_virtual_patient(seed=12345)
    b = sample_virtual_patient(seed=12345)
    for field_name in ("VG", "VI", "ka1", "ka2", "ka3", "kb1", "kb2", "kb3",
                       "ke", "k12", "F01", "EGP0", "TmaxG"):
        assert getattr(a, field_name) == getattr(b, field_name), (
            f"{field_name} differs across calls with the same seed"
        )


def test_sample_virtual_patient_different_seeds_differ():
    a = sample_virtual_patient(seed=0)
    b = sample_virtual_patient(seed=1)
    # At least one rate constant must differ; with truncated normal +
    # uniform sampling the probability of all matching is ~0.
    differ = any(
        getattr(a, f) != getattr(b, f)
        for f in ("kb1", "kb2", "kb3", "F01", "EGP0")
    )
    assert differ
