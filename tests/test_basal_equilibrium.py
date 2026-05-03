"""Tests for the fasting basal-equilibrium calibration (Task 7 + Task 8).

The simulator core is body-weight normalised; the calibration produces
a per-kg basal in U/(kg*h) which is what the artifact stores. Clinical
U/h pump rates are recovered at the env layer by multiplying by
``HovorkaGymEnv.body_weight_kg`` (default 70 kg).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.envs.basal_calibration import (
    CalibrationResult,
    calibrate_and_save,
    find_nominal_basal,
    save_calibration_json,
)


def test_find_nominal_basal_runs():
    """Calibration should run, produce finite, non-negative per-kg basal."""
    result = find_nominal_basal(
        target_glucose_mgdl=110.0,
        duration_hours=24.0,
        basal_bounds_u_per_kg_h=(0.0, 0.05),
    )
    assert isinstance(result, CalibrationResult)
    assert math.isfinite(result.equilibrium_basal_u_per_kg_h)
    assert math.isfinite(result.conservative_basal_u_per_kg_h)
    assert result.equilibrium_basal_u_per_kg_h >= 0.0
    assert result.conservative_basal_u_per_kg_h >= 0.0
    # Acceptance criterion 6: conservative is exactly 0.8 * equilibrium.
    assert result.conservative_basal_u_per_kg_h == pytest.approx(
        0.8 * result.equilibrium_basal_u_per_kg_h, rel=1e-12
    )


def test_find_nominal_basal_within_bounds():
    bounds = (0.0, 0.05)
    result = find_nominal_basal(
        target_glucose_mgdl=110.0,
        duration_hours=24.0,
        basal_bounds_u_per_kg_h=bounds,
    )
    assert bounds[0] <= result.equilibrium_basal_u_per_kg_h <= bounds[1]


def test_calibrate_and_save_writes_json(tmp_path: Path):
    out_json = tmp_path / "nominal_basal.json"
    result, path = calibrate_and_save(
        json_path=str(out_json),
        target_glucose_mgdl=110.0,
        duration_hours=24.0,
        basal_bounds_u_per_kg_h=(0.0, 0.05),
    )
    assert path.is_file()
    data = json.loads(path.read_text())
    for key in (
        "equilibrium_basal_u_per_kg_h",
        "conservative_basal_u_per_kg_h",
        "target_glucose_mgdl",
        "duration_hours",
        "timestamp",
        "constants",
        "population_parameters",
    ):
        assert key in data, f"missing key in JSON: {key}"

    # Numeric sanity
    assert math.isfinite(float(data["equilibrium_basal_u_per_kg_h"]))
    assert math.isfinite(float(data["conservative_basal_u_per_kg_h"]))
    assert float(data["conservative_basal_u_per_kg_h"]) == pytest.approx(
        0.8 * float(data["equilibrium_basal_u_per_kg_h"]), rel=1e-12
    )


def test_save_calibration_json_round_trip(tmp_path: Path):
    out = tmp_path / "nb.json"
    fake = CalibrationResult(
        equilibrium_basal_u_per_kg_h=0.01,
        conservative_basal_u_per_kg_h=0.008,
        target_glucose_mgdl=110.0,
        duration_hours=24.0,
        objective_value=0.5,
        final_glucose_mgdl=109.5,
        last_6h_drift_mgdl=0.1,
        solver_success=True,
    )
    p = save_calibration_json(fake, json_path=str(out))
    data = json.loads(p.read_text())
    assert float(data["equilibrium_basal_u_per_kg_h"]) == 0.01
    assert float(data["conservative_basal_u_per_kg_h"]) == 0.008
