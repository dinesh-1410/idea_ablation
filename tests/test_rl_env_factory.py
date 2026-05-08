"""Step 1: lightweight unit tests for env factory + patient-day assignment.

These tests avoid PPO, vectorized envs, long rollouts, and repository-scale
datasets. Optional integration coverage (one ``reset``) runs only when
``data/generated/train_patient_day_pairs.json`` is present.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.envs.parameters import get_nominal_patient_params
from src.rl.env_factory import (
    PatientDayAssigner,
    VALID_FACTORY_SPLITS,
    clear_env_factory_json_cache,
    load_patient_day_pairs,
    make_env,
)
from src.rl.ppo_config import PPOConfig, get_env_seed
from src.envs.rl_spec import OBSERVATION_DIM

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATED_TRAIN_PAIRS = REPO_ROOT / "data" / "generated" / "train_patient_day_pairs.json"


@pytest.fixture(autouse=True)
def _clear_json_cache() -> None:
    clear_env_factory_json_cache()
    yield
    clear_env_factory_json_cache()


def _minimal_meal_day(day_id: str) -> Dict[str, Any]:
    return {
        "day_id": day_id,
        "split": "train",
        "meals": [
            {"meal_name": "breakfast", "time_min": 400, "carbs_g": 50},
            {"meal_name": "lunch", "time_min": 780, "carbs_g": 60},
            {"meal_name": "dinner", "time_min": 1200, "carbs_g": 55},
        ],
        "initial_glucose_mgdl": 112.0,
    }


def _minimal_patient_record(patient_id: str) -> Dict[str, Any]:
    pp = dataclasses.asdict(get_nominal_patient_params())
    return {"patient_id": patient_id, "split": "train", "patient_params": pp}


def _write_tiny_train_dataset(out_dir: Path) -> None:
    patients: List[Dict[str, Any]] = [
        _minimal_patient_record("fix_p0"),
        _minimal_patient_record("fix_p1"),
    ]
    meal_days: List[Dict[str, Any]] = [
        _minimal_meal_day("fix_d0"),
        _minimal_meal_day("fix_d1"),
    ]
    pairs: List[Dict[str, Any]] = [
        {
            "pair_id": "fix_pair_0",
            "patient_id": "fix_p0",
            "day_id": "fix_d0",
            "split": "train",
        },
        {
            "pair_id": "fix_pair_1",
            "patient_id": "fix_p1",
            "day_id": "fix_d1",
            "split": "train",
        },
    ]
    (out_dir / "patients_train.json").write_text(
        json.dumps(patients), encoding="utf-8"
    )
    (out_dir / "meal_days_train.json").write_text(
        json.dumps(meal_days), encoding="utf-8"
    )
    (out_dir / "train_patient_day_pairs.json").write_text(
        json.dumps(pairs), encoding="utf-8"
    )


def _config_train_paths(tmp: Path) -> PPOConfig:
    cfg = PPOConfig()
    cfg.paths.train_patients_path = tmp / "patients_train.json"
    cfg.paths.train_meal_day_schedule_path = tmp / "meal_days_train.json"
    cfg.paths.train_patient_day_pairs_path = tmp / "train_patient_day_pairs.json"
    return cfg


def test_load_patient_day_pairs_from_tiny_json_fixture(tmp_path: Path) -> None:
    _write_tiny_train_dataset(tmp_path)
    cfg = _config_train_paths(tmp_path)
    pairs = load_patient_day_pairs(cfg, "train")
    assert len(pairs) == 2
    assert pairs[0]["patient_id"] == "fix_p0"
    assert pairs[0]["day_id"] == "fix_d0"
    assert pairs[1]["day_id"] == "fix_d1"


def test_load_patient_day_pairs_empty_file_raises(tmp_path: Path) -> None:
    _write_tiny_train_dataset(tmp_path)
    cfg = _config_train_paths(tmp_path)
    cfg.paths.train_patient_day_pairs_path.write_text("[]", encoding="utf-8")
    clear_env_factory_json_cache()
    with pytest.raises(ValueError, match="empty"):
        load_patient_day_pairs(cfg, "train")


def test_load_patient_day_pairs_missing_required_keys_raises(
    tmp_path: Path,
) -> None:
    cfg = _config_train_paths(tmp_path)
    bad = [{"patient_id": "only_this"}]
    (tmp_path / "train_patient_day_pairs.json").write_text(
        json.dumps(bad), encoding="utf-8"
    )
    clear_env_factory_json_cache()
    with pytest.raises(ValueError, match="missing required keys"):
        load_patient_day_pairs(cfg, "train")


def test_patient_day_assigner_strides_two_envs() -> None:
    pairs = [{"idx": i} for i in range(6)]
    rank0 = PatientDayAssigner(pairs=list(pairs), rank=0, n_envs=2)
    rank1 = PatientDayAssigner(pairs=list(pairs), rank=1, n_envs=2)
    r0 = [rank0.next_pair()["idx"] for _ in range(3)]
    r1 = [rank1.next_pair()["idx"] for _ in range(3)]
    assert r0 == [0, 2, 4]
    assert r1 == [1, 3, 5]

    rank0.reset_iteration()
    assert rank0.peek_global_index() == 0
    assert rank0.next_pair()["idx"] == 0
    assert rank0.next_pair()["idx"] == 2
    assert rank0.next_pair()["idx"] == 4
    assert rank0.next_pair()["idx"] == 0


def test_invalid_split_raises_for_load_and_make_env(tmp_path: Path) -> None:
    cfg = _config_train_paths(tmp_path)
    with pytest.raises(ValueError, match="split must be one of"):
        load_patient_day_pairs(cfg, "val")
    with pytest.raises(ValueError, match="split must be one of"):
        load_patient_day_pairs(cfg, "foo")
    with pytest.raises(ValueError, match="split must be one of"):
        make_env(cfg, "not_a_split", rank=0, n_envs=1)


def test_valid_splits_tuple_matches_make_env_contract() -> None:
    assert VALID_FACTORY_SPLITS == ("train", "validation", "test")


def test_missing_pair_file_raises_file_not_found(tmp_path: Path) -> None:
    cfg = _config_train_paths(tmp_path)
    missing = tmp_path / "no_such_pairs.json"
    cfg.paths.train_patient_day_pairs_path = missing
    with pytest.raises(FileNotFoundError) as exc:
        load_patient_day_pairs(cfg, "train")
    msg = str(exc.value).lower()
    assert "not found" in msg or "file" in msg
    assert "generate_datasets" in str(exc.value)


def test_make_env_thunk_raises_when_pair_file_missing(tmp_path: Path) -> None:
    cfg = _config_train_paths(tmp_path)
    cfg.paths.train_patient_day_pairs_path = tmp_path / "missing_pairs.json"
    thunk = make_env(cfg, split="train", rank=0, n_envs=1)
    with pytest.raises(FileNotFoundError):
        thunk()


def test_get_env_seed_base_plus_rank() -> None:
    assert get_env_seed(42, 0) == 42
    assert get_env_seed(42, 3) == 45
    assert get_env_seed(100, 2, stride=10) == 120
    with pytest.raises(ValueError, match="stride"):
        get_env_seed(1, 1, stride=0)


@pytest.mark.skipif(
    not GENERATED_TRAIN_PAIRS.is_file(),
    reason=(
        "Integration: requires generated datasets under data/generated/ "
        "(run `python -m src.data.generate_datasets`)."
    ),
)
def test_integration_make_env_reset_once_uses_generated_dataset() -> None:
    """One ``reset()`` only; no rollouts. Skipped in minimal CI checkouts.

    Frame stacking is *disabled* here so this test continues to exercise the
    14-D base observation contract added in Step 1; the Step 2 wrapper is
    covered separately in ``tests/test_rl_frame_stack.py``.
    """
    cfg = PPOConfig()
    env = make_env(
        cfg, split="train", rank=0, n_envs=1, seed=123, use_frame_stack=False
    )()
    try:
        obs, info = env.reset()
        assert obs.shape == (OBSERVATION_DIM,)
        assert env.action_space.shape == (2,)
        assert "patient_id" in info and "day_id" in info
        assert info["split"] == "train"
        assert info["env_rank"] == 0
        assert info["timestep"] == 0
        g0 = info.get("glucose_mgdl")
        assert g0 is not None and float(g0) > 0
    finally:
        env.close()
