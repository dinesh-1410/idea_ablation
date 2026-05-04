"""Read-only loaders for the generated dataset artefacts.

Future training/evaluation code consumes the dataset through these
helpers rather than re-sampling patients or meal-days at runtime. This
keeps the controller's "training set" deterministic and inspectable.

Convenience helpers (:func:`meal_schedule_from_record`,
:func:`initial_glucose_mgdl_from_record`) translate a stored meal-day
record into the env-side objects expected by
:class:`src.envs.hovorka_env.HovorkaGymEnv` so callers do not duplicate
unit/scaling boilerplate. ``initial_glucose_mgdl`` is *true* plasma
glucose at t=0, not a CGM reading; CGM/sensor modelling is intentionally
deferred to future work elsewhere in the codebase.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.envs.meals import MealEvent, MealSchedule  # noqa: E402  (path setup above)
from src.envs.patient_profiles import DEFAULT_FASTING_GLUCOSE_MGDL  # noqa: E402
from src.utils.units import carbs_g_to_mmol  # noqa: E402

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "generated"

_VALID_SPLITS = ("train", "val", "test")


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}. Run "
            f"`python -m src.data.generate_datasets --output-dir "
            f"{path.parent}` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _check_split(split: str) -> None:
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {_VALID_SPLITS}, got {split!r}")


def load_patients(
    split: str,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> List[Dict[str, Any]]:
    """Load the ``patients_<split>.json`` records as a list of dicts."""
    _check_split(split)
    return _load_json(Path(data_dir) / f"patients_{split}.json")


def load_meal_days(
    split: str,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> List[Dict[str, Any]]:
    """Load the ``meal_days_<split>.json`` records as a list of dicts."""
    _check_split(split)
    return _load_json(Path(data_dir) / f"meal_days_{split}.json")


def load_patient_day_pairs(
    split: str,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> List[Dict[str, Any]]:
    """Load the ``<split>_patient_day_pairs.json`` records as a list of dicts.

    The list order is the canonical training order; iterate sequentially
    rather than reshuffling.
    """
    _check_split(split)
    return _load_json(Path(data_dir) / f"{split}_patient_day_pairs.json")


def load_generation_config(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """Load ``generation_config.json``."""
    return _load_json(Path(data_dir) / "generation_config.json")


def load_generation_manifest(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """Load ``generation_manifest.json`` (with per-file SHA256s)."""
    return _load_json(Path(data_dir) / "generation_manifest.json")


# ---------------------------------------------------------------------------
# Meal-day record -> env-side objects
# ---------------------------------------------------------------------------

def meal_schedule_from_record(
    record: Dict[str, Any],
    *,
    body_weight_kg: float,
) -> MealSchedule:
    """Build a per-kg :class:`MealSchedule` from a stored meal-day record.

    The stored record carries clinical-side carbohydrate amounts (grams)
    and times (minutes since midnight). The simulator core uses per-kg
    units, so each event's ``DG_mmol_per_kg`` is computed via
    :func:`src.utils.units.carbs_g_to_mmol` divided by the patient body
    weight.
    """
    if not (body_weight_kg > 0.0):
        raise ValueError(
            f"body_weight_kg must be positive, got {body_weight_kg!r}"
        )
    events = [
        MealEvent(
            time_min=float(m["time_min"]),
            DG_mmol_per_kg=carbs_g_to_mmol(float(m["carbs_g"])) / float(body_weight_kg),
        )
        for m in record["meals"]
    ]
    return MealSchedule.from_iterable(events)


def initial_glucose_mgdl_from_record(
    record: Dict[str, Any],
    *,
    default: float = DEFAULT_FASTING_GLUCOSE_MGDL,
) -> float:
    """Return ``record['initial_glucose_mgdl']`` with a configurable fallback.

    If the meal-day record does not carry ``initial_glucose_mgdl`` (e.g.
    legacy datasets generated before this field existed), fall back to
    ``default`` (110 mg/dL by default, matching
    :data:`src.envs.patient_profiles.DEFAULT_FASTING_GLUCOSE_MGDL`).
    """
    val = record.get("initial_glucose_mgdl", None)
    if val is None:
        return float(default)
    return float(val)
