"""Read-only loaders for the generated dataset artefacts.

Future training/evaluation code consumes the dataset through these
helpers rather than re-sampling patients or meal-days at runtime. This
keeps the controller's "training set" deterministic and inspectable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
