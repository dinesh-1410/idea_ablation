"""Reproducible dataset generation: virtual patients, meal-days, pairs.

Generates and persists three artefacts per data split (train / val / test)
plus one config file and one manifest:

- ``patients_<split>.json``        -- virtual patients (lognormal-sampled
  variable parameters from ``parameters.py``, fixed
  :class:`HovorkaConstants` for the rest).
- ``meal_days_<split>.json``       -- one randomized 24h meal-day schedule
  per record (breakfast / lunch / dinner on the 5-min control grid; default
  minute windows: breakfast 390–510, lunch 750–870, dinner 1140–1260,
  giving at least 4 h between the latest breakfast and earliest lunch)
  plus a per-day ``initial_glucose_mgdl`` (true plasma glucose at t=0,
  *not* a CGM reading; sampled on the same per-day RNG as the meals).
- ``<split>_patient_day_pairs.json`` -- full Cartesian product of the
  split's patients and meal-days, shuffled once with a fixed seed.
- ``generation_config.json``       -- seeds, sizes, windows, carb ranges,
  grid increments, schema version, generation timestamp.
- ``generation_manifest.json``     -- per-file SHA256 hashes plus the
  result of all in-process validation checks.

Lognormal interpretation
------------------------
The mean / std declared in
:func:`src.envs.parameters.get_population_parameter_table` are treated as
the moments of the *actual* (lognormal) distribution, not of the
underlying normal. For each sampleable row we convert
``(m, s) -> (mu, sigma)`` via

    sigma2 = log(1 + (s / m) ** 2)
    sigma  = sqrt(sigma2)
    mu     = log(m) - 0.5 * sigma2

then rejection-sample ``LogNormal(mu, sigma)`` until the draw lies in
``[max(m - s, EPS), m + s]``. Clipping is intentionally avoided so the
distribution shape inside the band stays correct.

CGM / observation noise
-----------------------
CGM/noise modelling is intentionally deferred to future work. This module
does not model sensor noise, dropout, pressure attenuation, or lag.

CLI
---
``python -m src.data.generate_datasets [--output-dir DIR] [--overwrite] [--quiet]``

Exit codes: ``0`` success, ``1`` validation failed, ``2`` would overwrite
existing files without ``--overwrite``.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import logging
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.envs.parameters import (  # noqa: E402  (path setup above)
    HovorkaConstants,
    HovorkaPopulationParameter,
    _build_patient_from_means,
    get_population_parameter_table,
)
from src.utils.seeding import derive_independent_seeds  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants and configuration
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.2.0"

BASE_SEED = 20260503
SEEDS: Dict[str, int] = {
    "patients_train":  BASE_SEED + 101,
    "patients_val":    BASE_SEED + 102,
    "patients_test":   BASE_SEED + 103,
    "meal_days_train": BASE_SEED + 201,
    "meal_days_val":   BASE_SEED + 202,
    "meal_days_test":  BASE_SEED + 203,
    "pairs_train":     BASE_SEED + 301,
    "pairs_val":       BASE_SEED + 302,
    "pairs_test":      BASE_SEED + 303,
}

DEFAULT_SPLIT_SIZES: Dict[str, Dict[str, int]] = {
    "train": {"n_patients": 200, "n_meal_days": 500},
    "val":   {"n_patients": 50,  "n_meal_days": 50},
    "test":  {"n_patients": 50,  "n_meal_days": 100},
}

# Inclusive minute bounds (relative to t=0 = midnight; episode is 24h).
# Breakfast/lunch are chosen so the *latest* breakfast (hi) and *earliest*
# lunch (lo) are at least 4 h apart on the 5-min grid (510 -> 750 => 240 min).
MEAL_WINDOWS_MIN: Dict[str, Tuple[int, int]] = {
    "breakfast": (390, 510),
    "lunch":     (750, 870),
    "dinner":    (1140, 1260),
}

# Inclusive grams.
MEAL_CARB_RANGES_G: Dict[str, Tuple[int, int]] = {
    "breakfast": (30, 70),
    "lunch":     (45, 90),
    "dinner":    (45, 100),
}

# Inclusive mg/dL bounds for the per-meal-day initial plasma glucose. This
# is *true* simulator glucose at t=0, not a CGM reading; CGM/noise
# modelling is intentionally deferred elsewhere in the codebase.
INITIAL_GLUCOSE_RANGE_MGDL: Tuple[int, int] = (90, 140)
INITIAL_GLUCOSE_GRID_MGDL: int = 1

TIME_GRID_MIN = 5  # matches DEFAULT_DT_MIN in src/envs/hovorka_env.py
CARB_GRID_G = 5
EPS = 1e-9

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "generated"

PATIENT_FILES = {s: f"patients_{s}.json" for s in DEFAULT_SPLIT_SIZES}
MEAL_DAY_FILES = {s: f"meal_days_{s}.json" for s in DEFAULT_SPLIT_SIZES}
PAIR_FILES = {s: f"{s}_patient_day_pairs.json" for s in DEFAULT_SPLIT_SIZES}
CONFIG_FILENAME = "generation_config.json"
MANIFEST_FILENAME = "generation_manifest.json"


# ---------------------------------------------------------------------------
# Lognormal sampling
# ---------------------------------------------------------------------------

def lognormal_moments_from_actual(mean: float, std: float) -> Tuple[float, float]:
    """Convert (actual_mean, actual_std) of a lognormal to (mu, sigma).

    ``mu`` and ``sigma`` parametrise the *underlying normal*, i.e. they
    are the arguments accepted by ``numpy.random.Generator.lognormal``.
    """
    if mean <= 0.0:
        raise ValueError(f"lognormal mean must be > 0, got {mean}")
    if std <= 0.0:
        raise ValueError(f"lognormal std must be > 0, got {std}")
    sigma_sq = math.log(1.0 + (std * std) / (mean * mean))
    sigma = math.sqrt(sigma_sq)
    mu = math.log(mean) - 0.5 * sigma_sq
    return mu, sigma


def _sampleable_rows(
    table: Dict[str, HovorkaPopulationParameter],
) -> Dict[str, HovorkaPopulationParameter]:
    """Return the subset of population rows the lognormal sampler operates on."""
    return {
        name: p
        for name, p in table.items()
        if p.sampled and p.sampling_mode == "normal" and p.std is not None
    }


def _sample_one_patient(
    rng: np.random.Generator,
    sampleable: Dict[str, HovorkaPopulationParameter],
    *,
    max_rejects_per_param: int = 100_000,
) -> Dict[str, float]:
    """Draw one set of sampled population values via per-row rejection sampling."""
    sampled: Dict[str, float] = {}
    for name, p in sampleable.items():
        m, s = float(p.mean), float(p.std)  # type: ignore[arg-type]
        mu, sigma = lognormal_moments_from_actual(m, s)
        lo = max(m - s, EPS)
        hi = m + s
        for _ in range(max_rejects_per_param):
            x = float(rng.lognormal(mean=mu, sigma=sigma))
            if lo <= x <= hi:
                sampled[name] = x
                break
        else:  # pragma: no cover -- pathological
            raise RuntimeError(
                f"Lognormal rejection sampler failed for {name!r} after "
                f"{max_rejects_per_param} draws (m={m}, s={s})"
            )
    return sampled


def _build_patient_record(
    patient_id: str,
    split: str,
    patient_index: int,
    seed: int,
    sampled: Dict[str, float],
    table: Dict[str, HovorkaPopulationParameter],
    constants: HovorkaConstants,
) -> Dict[str, Any]:
    """Assemble a JSON-serialisable patient record."""
    sampled_table = {
        name: replace(row, mean=sampled.get(name, row.mean))
        for name, row in table.items()
    }
    patient = _build_patient_from_means(sampled_table, constants)
    return {
        "patient_id": patient_id,
        "split": split,
        "patient_index": patient_index,
        "seed": int(seed),
        "sampled_population_values": {k: float(v) for k, v in sampled.items()},
        "patient_params": _patient_params_to_jsonable(patient),
    }


def _patient_params_to_jsonable(patient: Any) -> Dict[str, Any]:
    """Serialise a ``HovorkaPatientParams`` dataclass to plain types."""
    raw = dataclasses.asdict(patient)
    return _floatify(raw)


def _floatify(obj: Any) -> Any:
    """Recursively coerce numpy scalars to plain Python floats / ints."""
    if isinstance(obj, dict):
        return {k: _floatify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_floatify(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def generate_patients_for_split(
    split: str,
    n_patients: int,
    seed: int,
    *,
    table: Optional[Dict[str, HovorkaPopulationParameter]] = None,
    constants: Optional[HovorkaConstants] = None,
) -> List[Dict[str, Any]]:
    """Generate ``n_patients`` virtual patients for one split.

    Each patient gets an independent child seed via
    :func:`src.utils.seeding.derive_independent_seeds`, so the order of
    generation is irrelevant: patient ``i`` is identical regardless of
    ``n_patients``.
    """
    table = table if table is not None else get_population_parameter_table()
    constants = constants if constants is not None else HovorkaConstants()
    sampleable = _sampleable_rows(table)

    child_seeds = derive_independent_seeds(seed, n_patients)
    pad = max(4, len(str(max(n_patients - 1, 0))))
    records: List[Dict[str, Any]] = []
    for idx, child_seed in enumerate(child_seeds):
        patient_id = f"{split}_patient_{idx:0{pad}d}"
        rng = np.random.default_rng(child_seed)
        sampled = _sample_one_patient(rng, sampleable)
        records.append(
            _build_patient_record(
                patient_id=patient_id,
                split=split,
                patient_index=idx,
                seed=child_seed,
                sampled=sampled,
                table=table,
                constants=constants,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Meal-day generation
# ---------------------------------------------------------------------------

def _grid_choice(rng: np.random.Generator, lo: int, hi: int, step: int) -> int:
    """Sample a value uniformly from ``range(lo, hi + 1, step)``."""
    grid = np.arange(lo, hi + 1, step)
    return int(rng.choice(grid))


def _build_meal_day_record(
    day_id: str,
    split: str,
    day_index: int,
    seed: int,
    rng: np.random.Generator,
    *,
    initial_glucose_range_mgdl: Tuple[int, int] = INITIAL_GLUCOSE_RANGE_MGDL,
    initial_glucose_grid_mgdl: int = INITIAL_GLUCOSE_GRID_MGDL,
) -> Dict[str, Any]:
    meals: List[Dict[str, Any]] = []
    for meal_name in ("breakfast", "lunch", "dinner"):
        t_lo, t_hi = MEAL_WINDOWS_MIN[meal_name]
        c_lo, c_hi = MEAL_CARB_RANGES_G[meal_name]
        time_min = _grid_choice(rng, t_lo, t_hi, TIME_GRID_MIN)
        carbs_g = _grid_choice(rng, c_lo, c_hi, CARB_GRID_G)
        meals.append({"meal_name": meal_name, "time_min": time_min, "carbs_g": carbs_g})
    g_lo, g_hi = initial_glucose_range_mgdl
    # Sample initial plasma glucose from the *same* per-day RNG so a fixed
    # ``seed`` reproduces the entire meal-day record, including initial
    # glucose, regardless of generation order.
    initial_glucose_mgdl = float(
        _grid_choice(rng, int(g_lo), int(g_hi), int(initial_glucose_grid_mgdl))
    )
    return {
        "day_id": day_id,
        "split": split,
        "day_index": day_index,
        "seed": int(seed),
        "meals": meals,
        "initial_glucose_mgdl": initial_glucose_mgdl,
    }


def generate_meal_days_for_split(
    split: str,
    n_meal_days: int,
    seed: int,
    *,
    initial_glucose_range_mgdl: Tuple[int, int] = INITIAL_GLUCOSE_RANGE_MGDL,
    initial_glucose_grid_mgdl: int = INITIAL_GLUCOSE_GRID_MGDL,
) -> List[Dict[str, Any]]:
    """Generate ``n_meal_days`` randomized meal-day schedules for one split.

    Each record carries a per-day ``initial_glucose_mgdl`` sampled from
    ``initial_glucose_range_mgdl`` (inclusive, on a
    ``initial_glucose_grid_mgdl`` mg/dL grid) using the *same* per-day
    RNG as the meals, so regeneration with the same seed yields a
    byte-identical record (including initial glucose).
    """
    child_seeds = derive_independent_seeds(seed, n_meal_days)
    pad = max(4, len(str(max(n_meal_days - 1, 0))))
    records: List[Dict[str, Any]] = []
    for idx, child_seed in enumerate(child_seeds):
        day_id = f"{split}_day_{idx:0{pad}d}"
        rng = np.random.default_rng(child_seed)
        records.append(
            _build_meal_day_record(
                day_id,
                split,
                idx,
                child_seed,
                rng,
                initial_glucose_range_mgdl=initial_glucose_range_mgdl,
                initial_glucose_grid_mgdl=initial_glucose_grid_mgdl,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Patient-day pair generation
# ---------------------------------------------------------------------------

def generate_patient_day_pairs(
    split: str,
    patients: List[Dict[str, Any]],
    meal_days: List[Dict[str, Any]],
    seed: int,
) -> List[Dict[str, Any]]:
    """Build the Cartesian product, shuffle once with a fixed seed."""
    n_pairs = len(patients) * len(meal_days)
    pad = max(6, len(str(max(n_pairs - 1, 0))))
    pairs: List[Tuple[str, str]] = [
        (p["patient_id"], d["day_id"]) for p in patients for d in meal_days
    ]
    rng = np.random.default_rng(seed)
    indices = np.arange(len(pairs), dtype=np.int64)
    rng.shuffle(indices)
    records: List[Dict[str, Any]] = []
    for new_idx, src_idx in enumerate(indices):
        patient_id, day_id = pairs[int(src_idx)]
        records.append({
            "pair_id": f"{split}_pair_{new_idx:0{pad}d}",
            "patient_id": patient_id,
            "day_id": day_id,
            "split": split,
        })
    return records


# ---------------------------------------------------------------------------
# Config + manifest
# ---------------------------------------------------------------------------

def build_generation_config(
    split_sizes: Dict[str, Dict[str, int]],
    *,
    timestamp_utc: Optional[str] = None,
    initial_glucose_range_mgdl: Tuple[int, int] = INITIAL_GLUCOSE_RANGE_MGDL,
    initial_glucose_grid_mgdl: int = INITIAL_GLUCOSE_GRID_MGDL,
) -> Dict[str, Any]:
    if timestamp_utc is None:
        timestamp_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": timestamp_utc,
        "base_seed": BASE_SEED,
        "seeds": dict(SEEDS),
        "splits": split_sizes,
        "meal_windows_min": {k: list(v) for k, v in MEAL_WINDOWS_MIN.items()},
        "meal_carb_ranges_g": {k: list(v) for k, v in MEAL_CARB_RANGES_G.items()},
        "initial_glucose_range_mgdl": list(initial_glucose_range_mgdl),
        "initial_glucose_grid_mgdl": int(initial_glucose_grid_mgdl),
        "time_grid_min": TIME_GRID_MIN,
        "carb_grid_g": CARB_GRID_G,
        "epsilon": EPS,
        "lognormal": {
            "interpretation": (
                "parameters.py mean/std are treated as the actual mean/std "
                "of the lognormal patient-parameter distribution"
            ),
            "rejection_bounds": "[max(mean - std, epsilon), mean + std]",
            "no_clipping": True,
        },
        "parameters_source": "src/envs/parameters.py::get_population_parameter_table",
        "constants_source": "src/envs/parameters.py::HovorkaConstants",
        "files": {
            "patients": dict(PATIENT_FILES),
            "meal_days": dict(MEAL_DAY_FILES),
            "patient_day_pairs": dict(PAIR_FILES),
        },
        "notes": (
            "CGM/noise modelling is intentionally deferred to future work; "
            "this generator does not produce CGM signals. "
            "Meal-day breakfast/lunch windows enforce >=4 h between latest "
            "breakfast and earliest lunch (see meal_windows_min)."
        ),
    }


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    output_dir: Path,
    files_to_hash: Iterable[Tuple[str, int]],
    *,
    validation_passed: bool,
    validation_failures: Optional[List[str]] = None,
) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    for fname, n_records in files_to_hash:
        path = output_dir / fname
        entries.append({
            "path": fname,
            "n_records": int(n_records),
            "sha256": _sha256_of_file(path),
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "files": entries,
        "validation_passed": bool(validation_passed),
        "validation_failures": list(validation_failures or []),
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_all(
    patients_by_split: Dict[str, List[Dict[str, Any]]],
    meal_days_by_split: Dict[str, List[Dict[str, Any]]],
    pairs_by_split: Dict[str, List[Dict[str, Any]]],
    split_sizes: Dict[str, Dict[str, int]],
    *,
    table: Optional[Dict[str, HovorkaPopulationParameter]] = None,
    constants: Optional[HovorkaConstants] = None,
    initial_glucose_range_mgdl: Tuple[int, int] = INITIAL_GLUCOSE_RANGE_MGDL,
) -> List[str]:
    """Run all validation checks; return a list of human-readable failures.

    An empty list means the dataset is valid.
    """
    table = table if table is not None else get_population_parameter_table()
    constants = constants if constants is not None else HovorkaConstants()
    sampleable = _sampleable_rows(table)
    failures: List[str] = []

    # ---- Patients ----
    all_patient_ids: Dict[str, set] = {}
    for split, recs in patients_by_split.items():
        expected = split_sizes[split]["n_patients"]
        if len(recs) != expected:
            failures.append(f"patients[{split}]: expected {expected}, got {len(recs)}")
        ids = {r["patient_id"] for r in recs}
        if len(ids) != len(recs):
            failures.append(f"patients[{split}]: patient_id values are not unique")
        all_patient_ids[split] = ids
        for r in recs:
            for name, val in r["sampled_population_values"].items():
                if name not in sampleable:
                    failures.append(
                        f"patients[{split}].{r['patient_id']}: sampled "
                        f"{name!r} is not in the sampleable population table"
                    )
                    continue
                if not (val > 0.0):
                    failures.append(
                        f"patients[{split}].{r['patient_id']}: {name}={val} not positive"
                    )
                p = sampleable[name]
                m, s = float(p.mean), float(p.std)  # type: ignore[arg-type]
                lo = max(m - s, EPS)
                hi = m + s
                if not (lo <= val <= hi):
                    failures.append(
                        f"patients[{split}].{r['patient_id']}: {name}={val} "
                        f"outside [{lo}, {hi}]"
                    )
            params = r["patient_params"]
            for k, v in params.items():
                if isinstance(v, dict):
                    continue
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    failures.append(
                        f"patients[{split}].{r['patient_id']}.patient_params.{k} "
                        f"is non-finite ({v!r})"
                    )
            for kb in ("kb1", "kb2", "kb3"):
                if params.get(kb, 0.0) < 0.0:
                    failures.append(
                        f"patients[{split}].{r['patient_id']}.patient_params.{kb} "
                        f"is negative ({params[kb]!r})"
                    )
    splits = list(patients_by_split.keys())
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            overlap = all_patient_ids[a] & all_patient_ids[b]
            if overlap:
                failures.append(
                    f"patient_id leakage between {a} and {b}: "
                    f"{sorted(overlap)[:5]}..."
                )

    # ---- Meal-days ----
    all_day_ids: Dict[str, set] = {}
    for split, recs in meal_days_by_split.items():
        expected = split_sizes[split]["n_meal_days"]
        if len(recs) != expected:
            failures.append(
                f"meal_days[{split}]: expected {expected}, got {len(recs)}"
            )
        ids = {r["day_id"] for r in recs}
        if len(ids) != len(recs):
            failures.append(f"meal_days[{split}]: day_id values are not unique")
        all_day_ids[split] = ids
        for r in recs:
            names = [m["meal_name"] for m in r["meals"]]
            if names != ["breakfast", "lunch", "dinner"]:
                failures.append(
                    f"meal_days[{split}].{r['day_id']}: meal order/names {names!r}"
                    f" != ['breakfast', 'lunch', 'dinner']"
                )
                continue
            for m in r["meals"]:
                t_lo, t_hi = MEAL_WINDOWS_MIN[m["meal_name"]]
                c_lo, c_hi = MEAL_CARB_RANGES_G[m["meal_name"]]
                t = m["time_min"]
                c = m["carbs_g"]
                if not (t_lo <= t <= t_hi):
                    failures.append(
                        f"meal_days[{split}].{r['day_id']}.{m['meal_name']}: "
                        f"time_min={t} outside [{t_lo}, {t_hi}]"
                    )
                if t % TIME_GRID_MIN != 0:
                    failures.append(
                        f"meal_days[{split}].{r['day_id']}.{m['meal_name']}: "
                        f"time_min={t} not on the {TIME_GRID_MIN}-min grid"
                    )
                if not (c_lo <= c <= c_hi):
                    failures.append(
                        f"meal_days[{split}].{r['day_id']}.{m['meal_name']}: "
                        f"carbs_g={c} outside [{c_lo}, {c_hi}]"
                    )
                if c <= 0:
                    failures.append(
                        f"meal_days[{split}].{r['day_id']}.{m['meal_name']}: "
                        f"carbs_g={c} not positive"
                    )
            # Per-day initial plasma glucose (true G, not CGM).
            if "initial_glucose_mgdl" not in r:
                failures.append(
                    f"meal_days[{split}].{r['day_id']}: missing "
                    f"'initial_glucose_mgdl' field"
                )
            else:
                g0 = r["initial_glucose_mgdl"]
                g_lo, g_hi = initial_glucose_range_mgdl
                if not isinstance(g0, (int, float)) or not math.isfinite(float(g0)):
                    failures.append(
                        f"meal_days[{split}].{r['day_id']}: "
                        f"initial_glucose_mgdl={g0!r} is not a finite number"
                    )
                elif not (float(g_lo) <= float(g0) <= float(g_hi)):
                    failures.append(
                        f"meal_days[{split}].{r['day_id']}: "
                        f"initial_glucose_mgdl={g0} outside [{g_lo}, {g_hi}]"
                    )
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            overlap = all_day_ids[a] & all_day_ids[b]
            if overlap:
                failures.append(
                    f"day_id leakage between {a} and {b}: "
                    f"{sorted(overlap)[:5]}..."
                )

    # ---- Pairs ----
    for split, recs in pairs_by_split.items():
        n_p = split_sizes[split]["n_patients"]
        n_d = split_sizes[split]["n_meal_days"]
        expected = n_p * n_d
        if len(recs) != expected:
            failures.append(
                f"pairs[{split}]: expected {expected}, got {len(recs)}"
            )
        valid_p = all_patient_ids.get(split, set())
        valid_d = all_day_ids.get(split, set())
        ids = {r["pair_id"] for r in recs}
        if len(ids) != len(recs):
            failures.append(f"pairs[{split}]: pair_id values are not unique")
        for r in recs:
            if r["split"] != split:
                failures.append(
                    f"pairs[{split}].{r['pair_id']}: split={r['split']!r}"
                )
            if r["patient_id"] not in valid_p:
                failures.append(
                    f"pairs[{split}].{r['pair_id']}: unknown patient_id "
                    f"{r['patient_id']!r}"
                )
            if r["day_id"] not in valid_d:
                failures.append(
                    f"pairs[{split}].{r['pair_id']}: unknown day_id "
                    f"{r['day_id']!r}"
                )

    return failures


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _existing_targets(output_dir: Path, split_sizes: Dict[str, Dict[str, int]]) -> List[Path]:
    candidates = [output_dir / CONFIG_FILENAME, output_dir / MANIFEST_FILENAME]
    for split in split_sizes:
        candidates += [
            output_dir / PATIENT_FILES[split],
            output_dir / MEAL_DAY_FILES[split],
            output_dir / PAIR_FILES[split],
        ]
    return [p for p in candidates if p.exists()]


def generate_all(
    output_dir: Path,
    *,
    split_sizes: Optional[Dict[str, Dict[str, int]]] = None,
    timestamp_utc: Optional[str] = None,
    overwrite: bool = False,
    initial_glucose_range_mgdl: Tuple[int, int] = INITIAL_GLUCOSE_RANGE_MGDL,
    initial_glucose_grid_mgdl: int = INITIAL_GLUCOSE_GRID_MGDL,
) -> Dict[str, Any]:
    """Generate every artefact, validate, write to disk, return a summary.

    Raises
    ------
    FileExistsError
        If ``overwrite`` is False and any target file already exists.
    RuntimeError
        If any validation check fails.
    """
    split_sizes = split_sizes if split_sizes is not None else DEFAULT_SPLIT_SIZES
    output_dir = Path(output_dir)
    if not overwrite:
        existing = _existing_targets(output_dir, split_sizes)
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite {len(existing)} existing file(s) in "
                f"{output_dir}; pass overwrite=True. First: {existing[0].name}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    config = build_generation_config(
        split_sizes,
        timestamp_utc=timestamp_utc,
        initial_glucose_range_mgdl=initial_glucose_range_mgdl,
        initial_glucose_grid_mgdl=initial_glucose_grid_mgdl,
    )
    _write_json(output_dir / CONFIG_FILENAME, config)

    table = get_population_parameter_table()
    constants = HovorkaConstants()

    patients_by_split: Dict[str, List[Dict[str, Any]]] = {}
    meal_days_by_split: Dict[str, List[Dict[str, Any]]] = {}
    pairs_by_split: Dict[str, List[Dict[str, Any]]] = {}

    for split, sizes in split_sizes.items():
        patients_by_split[split] = generate_patients_for_split(
            split=split,
            n_patients=sizes["n_patients"],
            seed=SEEDS[f"patients_{split}"],
            table=table,
            constants=constants,
        )
        meal_days_by_split[split] = generate_meal_days_for_split(
            split=split,
            n_meal_days=sizes["n_meal_days"],
            seed=SEEDS[f"meal_days_{split}"],
            initial_glucose_range_mgdl=initial_glucose_range_mgdl,
            initial_glucose_grid_mgdl=initial_glucose_grid_mgdl,
        )
        pairs_by_split[split] = generate_patient_day_pairs(
            split=split,
            patients=patients_by_split[split],
            meal_days=meal_days_by_split[split],
            seed=SEEDS[f"pairs_{split}"],
        )

    failures = validate_all(
        patients_by_split=patients_by_split,
        meal_days_by_split=meal_days_by_split,
        pairs_by_split=pairs_by_split,
        split_sizes=split_sizes,
        table=table,
        constants=constants,
        initial_glucose_range_mgdl=initial_glucose_range_mgdl,
    )
    if failures:
        for f in failures:
            logger.error("validation: %s", f)
        raise RuntimeError(
            f"Dataset validation failed with {len(failures)} issue(s); "
            f"first: {failures[0]}"
        )

    files_to_hash: List[Tuple[str, int]] = [
        (CONFIG_FILENAME, 0),
    ]
    for split in split_sizes:
        _write_json(output_dir / PATIENT_FILES[split], patients_by_split[split])
        _write_json(output_dir / MEAL_DAY_FILES[split], meal_days_by_split[split])
        _write_json(output_dir / PAIR_FILES[split], pairs_by_split[split])
        files_to_hash.append((PATIENT_FILES[split], len(patients_by_split[split])))
        files_to_hash.append((MEAL_DAY_FILES[split], len(meal_days_by_split[split])))
        files_to_hash.append((PAIR_FILES[split], len(pairs_by_split[split])))

    manifest = build_manifest(
        output_dir,
        files_to_hash,
        validation_passed=True,
        validation_failures=[],
    )
    _write_json(output_dir / MANIFEST_FILENAME, manifest)

    return {
        "output_dir": output_dir,
        "split_sizes": split_sizes,
        "patient_counts": {s: len(v) for s, v in patients_by_split.items()},
        "meal_day_counts": {s: len(v) for s, v in meal_days_by_split.items()},
        "pair_counts": {s: len(v) for s, v in pairs_by_split.items()},
        "manifest_path": output_dir / MANIFEST_FILENAME,
        "config_path": output_dir / CONFIG_FILENAME,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _format_summary(result: Dict[str, Any]) -> str:
    pc = result["patient_counts"]
    dc = result["meal_day_counts"]
    rc = result["pair_counts"]
    out = [
        f"[generate_datasets] Wrote to {result['output_dir']}",
        f"  patients:   train={pc['train']}  val={pc['val']}  test={pc['test']}",
        f"  meal_days:  train={dc['train']}  val={dc['val']}  test={dc['test']}",
        f"  pairs:      train={rc['train']}  val={rc['val']}  test={rc['test']}",
        f"  config:     {result['config_path']}",
        f"  manifest:   {result['manifest_path']}",
        "  validation: PASSED",
    ]
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for generated dataset files (default: data/generated).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing dataset files in --output-dir.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the per-split summary printed on success.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    try:
        result = generate_all(out_dir, overwrite=args.overwrite)
    except FileExistsError as exc:
        logger.error("%s", exc)
        return 2
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    if not args.quiet:
        print(_format_summary(result))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
