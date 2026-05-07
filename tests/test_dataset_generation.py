"""Reproducibility and validity tests for the dataset generator.

CGM/noise modelling is intentionally deferred to future work; these
tests exercise only the patient / meal-day / pair generation pipeline.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, List

import pytest

from src.data import (
    load_meal_days,
    load_patient_day_pairs,
    load_patients,
)
from src.data.generate_datasets import (
    CARB_GRID_G,
    CONFIG_FILENAME,
    EPS,
    INITIAL_GLUCOSE_GRID_MGDL,
    INITIAL_GLUCOSE_RANGE_MGDL,
    MANIFEST_FILENAME,
    MEAL_CARB_RANGES_G,
    MEAL_WINDOWS_MIN,
    MEAL_DAY_FILES,
    PAIR_FILES,
    PATIENT_FILES,
    SEEDS,
    TIME_GRID_MIN,
    _sampleable_rows,
    generate_all,
    generate_meal_days_for_split,
    lognormal_moments_from_actual,
    main as generate_datasets_main,
    validate_all,
)
from src.data.loaders import (
    load_generation_config,
    load_generation_manifest,
)
from src.envs.parameters import HovorkaConstants, get_population_parameter_table


SMALL_SPLIT_SIZES: Dict[str, Dict[str, int]] = {
    "train": {"n_patients": 8, "n_meal_days": 16},
    "val":   {"n_patients": 4, "n_meal_days": 4},
    "test":  {"n_patients": 4, "n_meal_days": 8},
}

FIXED_TIMESTAMP = "2026-05-03T00:00:00Z"


@pytest.fixture(scope="module")
def generated_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("generated_small")
    generate_all(
        out_dir,
        split_sizes=SMALL_SPLIT_SIZES,
        timestamp_utc=FIXED_TIMESTAMP,
    )
    return out_dir


# ---------------------------------------------------------------------------
# Lognormal math
# ---------------------------------------------------------------------------

def test_lognormal_moment_conversion_matches_closed_form() -> None:
    m, s = 0.005, 0.002
    mu, sigma = lognormal_moments_from_actual(m, s)

    expected_sigma_sq = math.log(1.0 + (s / m) ** 2)
    expected_sigma = math.sqrt(expected_sigma_sq)
    expected_mu = math.log(m) - 0.5 * expected_sigma_sq
    assert sigma == pytest.approx(expected_sigma, rel=1e-12)
    assert mu == pytest.approx(expected_mu, rel=1e-12)

    actual_mean = math.exp(mu + 0.5 * sigma * sigma)
    actual_var = (math.exp(sigma * sigma) - 1.0) * math.exp(2.0 * mu + sigma * sigma)
    assert actual_mean == pytest.approx(m, rel=1e-12)
    assert math.sqrt(actual_var) == pytest.approx(s, rel=1e-12)


def test_lognormal_moments_reject_non_positive_inputs() -> None:
    with pytest.raises(ValueError):
        lognormal_moments_from_actual(0.0, 1.0)
    with pytest.raises(ValueError):
        lognormal_moments_from_actual(1.0, 0.0)


# ---------------------------------------------------------------------------
# Patients
# ---------------------------------------------------------------------------

def test_patient_counts_match_split_table(generated_dir: Path) -> None:
    for split, sizes in SMALL_SPLIT_SIZES.items():
        patients = load_patients(split, data_dir=generated_dir)
        assert len(patients) == sizes["n_patients"]


def test_sampled_patients_within_one_std(generated_dir: Path) -> None:
    table = get_population_parameter_table()
    sampleable = _sampleable_rows(table)
    for split in SMALL_SPLIT_SIZES:
        for r in load_patients(split, data_dir=generated_dir):
            sampled = r["sampled_population_values"]
            assert set(sampled.keys()) == set(sampleable.keys()), (
                f"{r['patient_id']}: sampled keys differ from sampleable rows"
            )
            for name, val in sampled.items():
                p = sampleable[name]
                m, s = float(p.mean), float(p.std)  # type: ignore[arg-type]
                lo = max(m - s, EPS)
                hi = m + s
                assert lo <= val <= hi, (
                    f"{r['patient_id']}.{name}={val} outside [{lo}, {hi}]"
                )
                assert val > 0.0


def test_constant_fields_passthrough(generated_dir: Path) -> None:
    consts = HovorkaConstants()
    for split in SMALL_SPLIT_SIZES:
        for r in load_patients(split, data_dir=generated_dir):
            params = r["patient_params"]
            assert params["VG"] == pytest.approx(consts.VG_L_per_kg)
            assert params["VI"] == pytest.approx(consts.VI_L_per_kg)
            assert params["ka1"] == pytest.approx(consts.ka1_per_min)
            assert params["ka2"] == pytest.approx(consts.ka2_per_min)
            assert params["ka3"] == pytest.approx(consts.ka3_per_min)
            assert params["ke"] == pytest.approx(consts.ke_per_min)
            assert params["k12"] == pytest.approx(consts.k12_per_min)
            assert params["TmaxG"] == pytest.approx(consts.TmaxG_min)
            assert params["TmaxI"] == pytest.approx(consts.TmaxI_min)
            assert params["AG"] == pytest.approx(consts.AG)
            for kb in ("kb1", "kb2", "kb3"):
                assert params[kb] > 0.0
                assert math.isfinite(params[kb])


# ---------------------------------------------------------------------------
# Meal days
# ---------------------------------------------------------------------------

def test_meal_day_counts_match_split_table(generated_dir: Path) -> None:
    for split, sizes in SMALL_SPLIT_SIZES.items():
        meal_days = load_meal_days(split, data_dir=generated_dir)
        assert len(meal_days) == sizes["n_meal_days"]


def test_meal_times_within_windows_and_on_grid(generated_dir: Path) -> None:
    for split in SMALL_SPLIT_SIZES:
        for r in load_meal_days(split, data_dir=generated_dir):
            names = [m["meal_name"] for m in r["meals"]]
            assert names == ["breakfast", "lunch", "dinner"]
            for m in r["meals"]:
                lo, hi = MEAL_WINDOWS_MIN[m["meal_name"]]
                assert lo <= m["time_min"] <= hi
                assert m["time_min"] % TIME_GRID_MIN == 0


def test_meal_windows_breakfast_lunch_min_four_hour_gap() -> None:
    """Latest possible breakfast and earliest possible lunch >= 4 h apart."""
    b_lo, b_hi = MEAL_WINDOWS_MIN["breakfast"]
    l_lo, l_hi = MEAL_WINDOWS_MIN["lunch"]
    assert l_lo - b_hi >= 240
    assert b_lo % TIME_GRID_MIN == b_hi % TIME_GRID_MIN == 0
    assert l_lo % TIME_GRID_MIN == l_hi % TIME_GRID_MIN == 0
    assert MEAL_WINDOWS_MIN["dinner"] == (1140, 1260)


def test_meal_carbs_within_range_and_on_grid(generated_dir: Path) -> None:
    for split in SMALL_SPLIT_SIZES:
        for r in load_meal_days(split, data_dir=generated_dir):
            for m in r["meals"]:
                lo, hi = MEAL_CARB_RANGES_G[m["meal_name"]]
                assert lo <= m["carbs_g"] <= hi
                assert m["carbs_g"] > 0
                assert m["carbs_g"] % CARB_GRID_G == 0


# ---------------------------------------------------------------------------
# Per-meal-day initial plasma glucose (true G at t=0; not CGM)
# ---------------------------------------------------------------------------

def test_every_meal_day_has_initial_glucose(generated_dir: Path) -> None:
    for split in SMALL_SPLIT_SIZES:
        for r in load_meal_days(split, data_dir=generated_dir):
            assert "initial_glucose_mgdl" in r, (
                f"meal_days[{split}].{r['day_id']}: missing 'initial_glucose_mgdl'"
            )
            g0 = r["initial_glucose_mgdl"]
            assert isinstance(g0, (int, float))
            assert math.isfinite(float(g0))


def test_initial_glucose_within_configured_range(generated_dir: Path) -> None:
    g_lo, g_hi = INITIAL_GLUCOSE_RANGE_MGDL
    for split in SMALL_SPLIT_SIZES:
        for r in load_meal_days(split, data_dir=generated_dir):
            g0 = float(r["initial_glucose_mgdl"])
            assert g_lo <= g0 <= g_hi, (
                f"meal_days[{split}].{r['day_id']}: initial_glucose_mgdl={g0} "
                f"outside [{g_lo}, {g_hi}]"
            )
            # Must lie on the configured 1 mg/dL grid (relative to lo).
            offset = g0 - g_lo
            assert offset == pytest.approx(round(offset / INITIAL_GLUCOSE_GRID_MGDL)
                                            * INITIAL_GLUCOSE_GRID_MGDL)


def test_initial_glucose_regeneration_is_reproducible() -> None:
    a = generate_meal_days_for_split(
        split="train", n_meal_days=32, seed=SEEDS["meal_days_train"]
    )
    b = generate_meal_days_for_split(
        split="train", n_meal_days=32, seed=SEEDS["meal_days_train"]
    )
    assert [r["initial_glucose_mgdl"] for r in a] == [
        r["initial_glucose_mgdl"] for r in b
    ]


def test_initial_glucose_range_is_configurable() -> None:
    custom_lo, custom_hi = 100, 105
    days = generate_meal_days_for_split(
        split="val",
        n_meal_days=64,
        seed=SEEDS["meal_days_val"],
        initial_glucose_range_mgdl=(custom_lo, custom_hi),
    )
    for r in days:
        g0 = float(r["initial_glucose_mgdl"])
        assert custom_lo <= g0 <= custom_hi


def test_validation_rejects_meal_day_missing_initial_glucose() -> None:
    days = generate_meal_days_for_split(
        split="train", n_meal_days=2, seed=SEEDS["meal_days_train"]
    )
    days[0].pop("initial_glucose_mgdl")
    failures = validate_all(
        patients_by_split={"train": [], "val": [], "test": []},
        meal_days_by_split={"train": days, "val": [], "test": []},
        pairs_by_split={"train": [], "val": [], "test": []},
        split_sizes={
            "train": {"n_patients": 0, "n_meal_days": len(days)},
            "val":   {"n_patients": 0, "n_meal_days": 0},
            "test":  {"n_patients": 0, "n_meal_days": 0},
        },
    )
    assert any(
        "missing 'initial_glucose_mgdl'" in f for f in failures
    ), f"expected missing-field failure, got {failures}"


def test_validation_rejects_meal_day_initial_glucose_out_of_range() -> None:
    days = generate_meal_days_for_split(
        split="train", n_meal_days=2, seed=SEEDS["meal_days_train"]
    )
    days[0]["initial_glucose_mgdl"] = float(INITIAL_GLUCOSE_RANGE_MGDL[1] + 50)
    failures = validate_all(
        patients_by_split={"train": [], "val": [], "test": []},
        meal_days_by_split={"train": days, "val": [], "test": []},
        pairs_by_split={"train": [], "val": [], "test": []},
        split_sizes={
            "train": {"n_patients": 0, "n_meal_days": len(days)},
            "val":   {"n_patients": 0, "n_meal_days": 0},
            "test":  {"n_patients": 0, "n_meal_days": 0},
        },
    )
    assert any("initial_glucose_mgdl=" in f and "outside" in f for f in failures), (
        f"expected out-of-range failure, got {failures}"
    )


def test_generation_config_records_initial_glucose_range(generated_dir: Path) -> None:
    cfg = load_generation_config(data_dir=generated_dir)
    assert cfg["initial_glucose_range_mgdl"] == list(INITIAL_GLUCOSE_RANGE_MGDL)
    assert cfg["initial_glucose_grid_mgdl"] == INITIAL_GLUCOSE_GRID_MGDL


# ---------------------------------------------------------------------------
# Patient-day pairs
# ---------------------------------------------------------------------------

def test_patient_day_pair_counts(generated_dir: Path) -> None:
    for split, sizes in SMALL_SPLIT_SIZES.items():
        pairs = load_patient_day_pairs(split, data_dir=generated_dir)
        assert len(pairs) == sizes["n_patients"] * sizes["n_meal_days"]


def test_pair_references_resolve_within_split(generated_dir: Path) -> None:
    for split in SMALL_SPLIT_SIZES:
        patient_ids = {r["patient_id"] for r in load_patients(split, data_dir=generated_dir)}
        day_ids = {r["day_id"] for r in load_meal_days(split, data_dir=generated_dir)}
        pairs = load_patient_day_pairs(split, data_dir=generated_dir)
        pair_ids: List[str] = [r["pair_id"] for r in pairs]
        assert len(set(pair_ids)) == len(pair_ids)
        seen_combos: set = set()
        for r in pairs:
            assert r["split"] == split
            assert r["patient_id"] in patient_ids
            assert r["day_id"] in day_ids
            seen_combos.add((r["patient_id"], r["day_id"]))
        assert len(seen_combos) == len(pairs), "pairs contain duplicates"


def test_train_val_test_id_disjointness(generated_dir: Path) -> None:
    p_ids = {s: {r["patient_id"] for r in load_patients(s, data_dir=generated_dir)}
             for s in SMALL_SPLIT_SIZES}
    d_ids = {s: {r["day_id"] for r in load_meal_days(s, data_dir=generated_dir)}
             for s in SMALL_SPLIT_SIZES}
    splits = list(SMALL_SPLIT_SIZES)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            assert not (p_ids[a] & p_ids[b]), f"patient_id leak {a}/{b}"
            assert not (d_ids[a] & d_ids[b]), f"day_id leak {a}/{b}"


# ---------------------------------------------------------------------------
# Reproducibility (byte-identical regeneration)
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_regeneration_is_byte_identical(tmp_path: Path) -> None:
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    generate_all(out_a, split_sizes=SMALL_SPLIT_SIZES, timestamp_utc=FIXED_TIMESTAMP)
    generate_all(out_b, split_sizes=SMALL_SPLIT_SIZES, timestamp_utc=FIXED_TIMESTAMP)

    files = [CONFIG_FILENAME, MANIFEST_FILENAME]
    for split in SMALL_SPLIT_SIZES:
        files += [PATIENT_FILES[split], MEAL_DAY_FILES[split], PAIR_FILES[split]]
    for fname in files:
        h_a = _sha256_file(out_a / fname)
        h_b = _sha256_file(out_b / fname)
        assert h_a == h_b, f"hash mismatch for {fname}"


def test_manifest_records_match_files(generated_dir: Path) -> None:
    manifest = load_generation_manifest(data_dir=generated_dir)
    assert manifest["validation_passed"] is True
    assert manifest["validation_failures"] == []
    by_path = {entry["path"]: entry for entry in manifest["files"]}
    for fname in [CONFIG_FILENAME] + [
        f for split in SMALL_SPLIT_SIZES
        for f in (PATIENT_FILES[split], MEAL_DAY_FILES[split], PAIR_FILES[split])
    ]:
        assert fname in by_path, f"manifest missing {fname}"
        assert by_path[fname]["sha256"] == _sha256_file(generated_dir / fname)


# ---------------------------------------------------------------------------
# Loader / config
# ---------------------------------------------------------------------------

def test_loader_round_trip(generated_dir: Path) -> None:
    for split, sizes in SMALL_SPLIT_SIZES.items():
        patients = load_patients(split, data_dir=generated_dir)
        meal_days = load_meal_days(split, data_dir=generated_dir)
        pairs = load_patient_day_pairs(split, data_dir=generated_dir)
        assert len(patients) == sizes["n_patients"]
        assert len(meal_days) == sizes["n_meal_days"]
        assert len(pairs) == sizes["n_patients"] * sizes["n_meal_days"]


def test_loader_rejects_unknown_split(generated_dir: Path) -> None:
    with pytest.raises(ValueError):
        load_patients("unknown", data_dir=generated_dir)


def test_loader_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_patients("train", data_dir=tmp_path)


def test_generation_config_records_seeds_and_settings(generated_dir: Path) -> None:
    cfg = load_generation_config(data_dir=generated_dir)
    assert cfg["seeds"] == SEEDS
    assert cfg["time_grid_min"] == TIME_GRID_MIN
    assert cfg["carb_grid_g"] == CARB_GRID_G
    assert cfg["meal_windows_min"]["breakfast"] == list(MEAL_WINDOWS_MIN["breakfast"])
    assert "deferred" in cfg["notes"].lower()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_refuses_overwrite_without_flag(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rc = generate_datasets_main(["--output-dir", str(tmp_path), "--quiet"])
    assert rc == 0
    rc2 = generate_datasets_main(["--output-dir", str(tmp_path), "--quiet"])
    assert rc2 == 2
    rc3 = generate_datasets_main(["--output-dir", str(tmp_path), "--overwrite", "--quiet"])
    assert rc3 == 0
