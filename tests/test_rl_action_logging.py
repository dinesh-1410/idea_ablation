"""Step 3: lightweight unit tests for the action/safety logging wrapper.

Uses a tiny dummy Gymnasium env so these tests do not depend on the Hovorka
simulator, generated datasets, PPO, or vectorized envs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces

from src.envs.rl_spec import OBSERVATION_DIM
from src.rl.action_logging import (
    ActionSafetyLoggingWrapper,
    DEFAULT_ACTION_LOG_FIELDS,
    wrap_with_action_logging,
)
from src.rl.ppo_config import PPOConfig


# -----------------------------------------------------------------------------
# Tiny env that mimics the relevant info-dict surface of HovorkaGymEnv +
# PatientDayHovorkaEnv (Step 1).
# -----------------------------------------------------------------------------


class _DummyHovorkaLikeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        obs_dim: int = OBSERVATION_DIM,
        patient_id: str = "fix_p0",
        day_id: str = "fix_d0",
        pair_id: str = "fix_pair_0",
        split: str = "train",
        env_rank: int = 0,
        n_envs: int = 1,
        glucose_seq: Tuple[float, ...] = (110.0, 130.0, 150.0, 170.0),
        iob_seq: Tuple[float, ...] = (0.0, 0.5, 0.8, 1.1),
        shield_clamps_basal_to: float = 1.0,
        shield_clamps_bolus_to: float = 0.05,
    ) -> None:
        super().__init__()
        self._obs_dim = int(obs_dim)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.5, 0.20], dtype=np.float32),
            dtype=np.float32,
        )
        self._patient_id = patient_id
        self._day_id = day_id
        self._pair_id = pair_id
        self._split = split
        self._env_rank = env_rank
        self._n_envs = n_envs
        self._glucose_seq = tuple(glucose_seq)
        self._iob_seq = tuple(iob_seq)
        self._shield_basal_cap = float(shield_clamps_basal_to)
        self._shield_bolus_cap = float(shield_clamps_bolus_to)
        self._step_idx: int = 0

    def _next_glucose(self) -> float:
        idx = min(self._step_idx, len(self._glucose_seq) - 1)
        return float(self._glucose_seq[idx])

    def _next_iob(self) -> float:
        idx = min(self._step_idx, len(self._iob_seq) - 1)
        return float(self._iob_seq[idx])

    def reset(  # type: ignore[override]
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._step_idx = 0
        obs = np.zeros((self._obs_dim,), dtype=np.float32)
        info = {
            "patient_id": self._patient_id,
            "day_id": self._day_id,
            "pair_id": self._pair_id,
            "split": self._split,
            "env_rank": self._env_rank,
            "n_envs": self._n_envs,
            "episode_index": 0,
            "timestep": 0,
            "glucose_mgdl": self._next_glucose(),
            "iob_u": self._next_iob(),
        }
        return obs, info

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        raw_basal = float(a[0])
        raw_bolus = float(a[1])
        safe_basal = float(min(raw_basal, self._shield_basal_cap))
        safe_bolus = float(min(raw_bolus, self._shield_bolus_cap))
        intervened = (safe_basal != raw_basal) or (safe_bolus != raw_bolus)
        reasons = []
        if safe_basal != raw_basal:
            reasons.append("basal_capped")
        if safe_bolus != raw_bolus:
            reasons.append("bolus_capped")

        self._step_idx += 1
        obs = np.zeros((self._obs_dim,), dtype=np.float32)
        glucose = self._next_glucose()
        iob = self._next_iob()
        reward = -abs(glucose - 110.0) / 100.0
        terminated = False
        truncated = False
        info = {
            "patient_id": self._patient_id,
            "day_id": self._day_id,
            "pair_id": self._pair_id,
            "split": self._split,
            "env_rank": self._env_rank,
            "n_envs": self._n_envs,
            "episode_index": 0,
            "timestep": self._step_idx,
            "raw_basal_multiplier": raw_basal,
            "raw_micro_bolus_u": raw_bolus,
            "delivered_basal_multiplier": safe_basal,
            "delivered_micro_bolus_u": safe_bolus,
            "glucose_mgdl": glucose,
            "iob_u": iob,
            "scheduled_basal_u_per_h": 0.38,
            "insulin_u_per_h": safe_basal * 0.38,
            "total_insulin_u_this_step": safe_basal * 0.38 * (5.0 / 60.0)
            + safe_bolus,
            "latest_meal_carbs_g": 0.0,
            "time_since_latest_meal_min": 240.0,
            "solver_success": True,
            "failure_reason": None,
            "safety_shield": {
                "raw_action": np.array([raw_basal, raw_bolus], dtype=np.float32),
                "shielded_action": np.array(
                    [safe_basal, safe_bolus], dtype=np.float32
                ),
                "shield_intervened": bool(intervened),
                "shield_reasons": reasons,
            },
        }
        return obs, float(reward), terminated, truncated, info


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _read_csv(path: Path) -> Tuple[Tuple[str, ...], list[dict]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = tuple(reader.fieldnames or ())
        rows = [dict(row) for row in reader]
    return fields, rows


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_passthrough_obs_reward_done_info(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="train", env_rank=0, log_dir=tmp_path
    )
    obs0, info0 = env.reset()
    assert obs0.shape == (OBSERVATION_DIM,)
    assert info0["patient_id"] == "fix_p0"
    obs, reward, terminated, truncated, info = env.step(
        np.array([0.8, 0.0], dtype=np.float32)
    )
    assert obs.shape == (OBSERVATION_DIM,)
    assert isinstance(reward, float)
    assert terminated is False and truncated is False
    # Underlying info must be preserved (not renamed/destroyed).
    assert info["patient_id"] == "fix_p0"
    assert info["day_id"] == "fix_d0"
    assert "safety_shield" in info
    assert info["delivered_basal_multiplier"] == pytest.approx(0.8, rel=1e-6)
    env.close()


def test_raw_action_logged_correctly(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="train", env_rank=0, log_dir=tmp_path
    )
    env.reset()
    env.step(np.array([1.4, 0.18], dtype=np.float32))
    env.close()
    log_path = (
        tmp_path / cfg.logging.action_log_subdir / "actions_train_rank000.csv"
    )
    assert log_path.is_file()
    fields, rows = _read_csv(log_path)
    assert fields == DEFAULT_ACTION_LOG_FIELDS
    assert len(rows) == 1
    row = rows[0]
    assert float(row["raw_basal_multiplier"]) == pytest.approx(1.4)
    assert float(row["raw_micro_bolus"]) == pytest.approx(0.18)


def test_safe_action_from_info_logged_correctly(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv(
        shield_clamps_basal_to=1.0, shield_clamps_bolus_to=0.05
    )
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="train", env_rank=0, log_dir=tmp_path
    )
    env.reset()
    env.step(np.array([1.4, 0.18], dtype=np.float32))
    env.close()
    fields, rows = _read_csv(
        tmp_path / cfg.logging.action_log_subdir / "actions_train_rank000.csv"
    )
    row = rows[0]
    assert float(row["safe_basal_multiplier"]) == pytest.approx(1.0)
    assert float(row["safe_micro_bolus"]) == pytest.approx(0.05)
    assert int(row["shield_intervened"]) == 1
    reasons = json.loads(row["shield_reasons"])
    assert "basal_capped" in reasons
    assert "bolus_capped" in reasons
    assert float(row["glucose_mgdl"]) == pytest.approx(130.0)
    assert float(row["iob_u"]) == pytest.approx(0.5)
    assert row["patient_id"] == "fix_p0"
    assert row["day_id"] == "fix_d0"


def test_info_dict_keys_preserved(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="train", env_rank=0, log_dir=tmp_path
    )
    _, info_reset = env.reset()
    expected_reset_keys = {
        "patient_id",
        "day_id",
        "pair_id",
        "split",
        "env_rank",
        "n_envs",
        "episode_index",
        "timestep",
        "glucose_mgdl",
        "iob_u",
    }
    assert expected_reset_keys.issubset(info_reset.keys())
    _, _, _, _, info_step = env.step(np.array([0.8, 0.0], dtype=np.float32))
    expected_step_keys = expected_reset_keys | {
        "raw_basal_multiplier",
        "raw_micro_bolus_u",
        "delivered_basal_multiplier",
        "delivered_micro_bolus_u",
        "safety_shield",
        "scheduled_basal_u_per_h",
    }
    assert expected_step_keys.issubset(info_step.keys())
    env.close()


def test_reset_does_not_create_action_rows(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="train", env_rank=0, log_dir=tmp_path
    )
    env.reset()
    env.reset()
    env.flush()
    log_path = (
        tmp_path / cfg.logging.action_log_subdir / "actions_train_rank000.csv"
    )
    assert log_path.is_file()
    _, rows = _read_csv(log_path)
    assert rows == []
    env.close()


def test_per_rank_log_filenames(tmp_path: Path) -> None:
    cfg = PPOConfig()
    base0 = _DummyHovorkaLikeEnv(env_rank=0)
    base5 = _DummyHovorkaLikeEnv(env_rank=5)
    env0 = ActionSafetyLoggingWrapper(
        base0, cfg, split="validation", env_rank=0, log_dir=tmp_path
    )
    env5 = ActionSafetyLoggingWrapper(
        base5, cfg, split="validation", env_rank=5, log_dir=tmp_path
    )
    env0.reset(); env5.reset()
    env0.step(np.array([0.5, 0.0], dtype=np.float32))
    env5.step(np.array([0.5, 0.0], dtype=np.float32))
    env0.close(); env5.close()
    sub = tmp_path / cfg.logging.action_log_subdir
    assert (sub / "actions_validation_rank000.csv").is_file()
    assert (sub / "actions_validation_rank005.csv").is_file()


def test_logging_stops_after_early_action_log_steps(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="train", env_rank=0, log_dir=tmp_path, log_early_steps=3
    )
    env.reset()
    for _ in range(7):
        env.step(np.array([0.5, 0.0], dtype=np.float32))
    env.close()
    _, rows = _read_csv(
        tmp_path / cfg.logging.action_log_subdir / "actions_train_rank000.csv"
    )
    assert len(rows) == 3


def test_disabled_logging_creates_no_files(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base,
        cfg,
        split="train",
        env_rank=0,
        log_dir=tmp_path,
        enable_logging=False,
    )
    env.reset()
    env.step(np.array([0.5, 0.0], dtype=np.float32))
    env.close()
    sub = tmp_path / cfg.logging.action_log_subdir
    assert not sub.exists() or not any(sub.iterdir())


def test_episode_summary_written_on_next_reset(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="train", env_rank=0, log_dir=tmp_path
    )
    env.reset()
    for _ in range(3):
        env.step(np.array([0.5, 0.0], dtype=np.float32))
    env.reset()
    env.flush()
    summary_path = (
        tmp_path
        / cfg.logging.action_log_subdir
        / "episode_summary_train_rank000.csv"
    )
    assert summary_path.is_file()
    fields, rows = _read_csv(summary_path)
    assert "episode_length" in fields
    assert len(rows) == 1
    row = rows[0]
    assert int(row["episode_length"]) == 3
    assert int(row["episode_index"]) == 0
    assert row["patient_id"] == "fix_p0"
    env.close()


def test_jsonl_format_round_trip(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    cfg.logging.action_log_format = "jsonl"
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="test", env_rank=0, log_dir=tmp_path
    )
    env.reset()
    env.step(np.array([1.4, 0.18], dtype=np.float32))
    env.close()
    log_path = (
        tmp_path / cfg.logging.action_log_subdir / "actions_test_rank000.jsonl"
    )
    assert log_path.is_file()
    lines = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 1
    assert lines[0]["raw_basal_multiplier"] == pytest.approx(1.4)
    assert lines[0]["safe_basal_multiplier"] == pytest.approx(1.0)
    assert lines[0]["shield_intervened"] is True


def test_observation_and_action_spaces_unchanged(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = ActionSafetyLoggingWrapper(
        base, cfg, split="train", env_rank=0, log_dir=tmp_path
    )
    assert env.observation_space is base.observation_space
    assert env.action_space is base.action_space


def test_helper_factory_passes_config_defaults(tmp_path: Path) -> None:
    base = _DummyHovorkaLikeEnv()
    cfg = PPOConfig()
    env = wrap_with_action_logging(
        base, cfg, split="train", env_rank=2, log_dir=tmp_path
    )
    assert isinstance(env, ActionSafetyLoggingWrapper)
    assert env.env_rank == 2
    assert env.split == "train"
    env.close()
