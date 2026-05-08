"""Step 2: lightweight unit tests for :mod:`src.rl.frame_stack`.

These tests use a tiny dummy Gymnasium env so they do *not* depend on the
Hovorka simulator, generated datasets, PPO, or vectorized envs.

The Hovorka-backed integration coverage (Step 1 + Step 2) is exercised in
:mod:`tests.test_rl_env_factory`'s skip-on-missing-data integration test.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces

from src.envs.rl_spec import OBSERVATION_DIM
from src.rl.frame_stack import (
    DEFAULT_FRAME_STACK_SIZE,
    FlatFrameStackWrapper,
    wrap_with_frame_stack,
)
from src.rl.ppo_config import PPOConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATED_TRAIN_PAIRS = REPO_ROOT / "data" / "generated" / "train_patient_day_pairs.json"


# -----------------------------------------------------------------------------
# Tiny dummy env utilities
# -----------------------------------------------------------------------------


class _Dummy1DEnv(gym.Env):
    """Minimal Gymnasium env: 1-D Box obs, 2-D Box action.

    Each ``reset`` returns ``[base_value, ..., base_value]``; each ``step``
    increments an internal counter and returns
    ``[base_value + counter, ..., base_value + counter]``. Info dicts thread a
    ``"tag"`` field so wrapper-preservation can be asserted.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        obs_dim: int = OBSERVATION_DIM,
        base_value: float = 1.0,
    ) -> None:
        super().__init__()
        self._obs_dim = int(obs_dim)
        self._base_value = float(base_value)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.5, 0.20], dtype=np.float32),
            dtype=np.float32,
        )
        self._counter: int = 0

    def _obs(self, value: float) -> np.ndarray:
        return np.full((self._obs_dim,), float(value), dtype=np.float32)

    def reset(  # type: ignore[override]
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._counter = 0
        info = {"tag": "reset", "episode_index": 0, "split": "dummy"}
        return self._obs(self._base_value), info

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._counter += 1
        obs = self._obs(self._base_value + self._counter)
        reward = float(self._counter)
        terminated = False
        truncated = False
        info = {"tag": f"step_{self._counter}", "timestep": self._counter}
        return obs, reward, terminated, truncated, info


class _BadObsEnv(gym.Env):
    """Env with a 2-D Box observation; should be rejected by the wrapper."""

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(4, 3), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)


class _NaNEnv(gym.Env):
    """Reset returns a NaN-laced observation so finite-checks fire."""

    metadata = {"render_modes": []}

    def __init__(self, obs_dim: int = OBSERVATION_DIM) -> None:
        super().__init__()
        self._obs_dim = int(obs_dim)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

    def reset(  # type: ignore[override]
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        bad = np.zeros((self._obs_dim,), dtype=np.float32)
        bad[0] = np.nan
        return bad, {}

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        return self.reset()[0], 0.0, False, False, {}


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_reset_returns_672_dim_with_initial_frame_replicated() -> None:
    base = _Dummy1DEnv(obs_dim=14, base_value=1.0)
    env = FlatFrameStackWrapper(base, stack_size=48)
    stacked, info = env.reset()
    assert stacked.shape == (48 * 14,)
    assert stacked.dtype == np.float32
    reshaped = stacked.reshape(48, 14)
    assert np.all(reshaped == 1.0)
    assert info.get("tag") == "reset"


def test_step_rolls_buffer_oldest_out_newest_in() -> None:
    base = _Dummy1DEnv(obs_dim=14, base_value=1.0)
    env = FlatFrameStackWrapper(base, stack_size=48)
    env.reset()
    stacked, reward, terminated, truncated, info = env.step(
        np.array([0.0, 0.0], dtype=np.float32)
    )
    assert stacked.shape == (48 * 14,)
    assert reward == 1.0
    assert not terminated and not truncated
    reshaped = stacked.reshape(48, 14)
    # frames 0..46 should be the (replicated) initial obs (== 1.0); frame 47
    # (newest) should be the just-stepped obs (== 2.0).
    assert np.all(reshaped[:47] == 1.0)
    assert np.all(reshaped[47] == 2.0)
    # Subsequent steps should keep shifting the window.
    stacked2, _, _, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    reshaped2 = stacked2.reshape(48, 14)
    assert np.all(reshaped2[:46] == 1.0)
    assert np.all(reshaped2[46] == 2.0)
    assert np.all(reshaped2[47] == 3.0)
    assert info.get("tag") == "step_1"


def test_observation_and_action_spaces() -> None:
    base = _Dummy1DEnv(obs_dim=14, base_value=0.0)
    env = FlatFrameStackWrapper(base, stack_size=48)
    assert isinstance(env.observation_space, spaces.Box)
    assert env.observation_space.shape == (672,)
    assert env.observation_space.dtype == np.float32
    # Action space must be passed through unchanged.
    assert env.action_space is base.action_space
    assert env.action_space.shape == (2,)


def test_info_dict_preserved_through_reset_and_step() -> None:
    base = _Dummy1DEnv(obs_dim=14, base_value=0.0)
    env = FlatFrameStackWrapper(base, stack_size=48)
    _, info_reset = env.reset()
    assert info_reset["tag"] == "reset"
    assert info_reset["episode_index"] == 0
    assert info_reset["split"] == "dummy"
    _, _, _, _, info_step = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert info_step["tag"] == "step_1"
    assert info_step["timestep"] == 1


def test_invalid_base_observation_space_raises_value_error() -> None:
    bad = _BadObsEnv()
    with pytest.raises(ValueError, match="1-D"):
        FlatFrameStackWrapper(bad, stack_size=48)


def test_expected_base_dim_mismatch_raises_value_error() -> None:
    base = _Dummy1DEnv(obs_dim=10, base_value=0.0)
    with pytest.raises(ValueError, match="base_obs_dim"):
        FlatFrameStackWrapper(base, stack_size=48, expected_base_dim=14)


def test_invalid_stack_size_raises() -> None:
    base = _Dummy1DEnv(obs_dim=14)
    with pytest.raises(ValueError, match="stack_size"):
        FlatFrameStackWrapper(base, stack_size=0)


def test_nan_in_base_observation_raises() -> None:
    env = FlatFrameStackWrapper(_NaNEnv(), stack_size=48)
    with pytest.raises(ValueError, match="NaN"):
        env.reset()


def test_zero_initialised_buffer_optional() -> None:
    base = _Dummy1DEnv(obs_dim=14, base_value=7.0)
    env = FlatFrameStackWrapper(base, stack_size=48, zero_initialised=True)
    stacked, _ = env.reset()
    reshaped = stacked.reshape(48, 14)
    assert np.all(reshaped[:47] == 0.0)
    assert np.all(reshaped[47] == 7.0)


def test_episode_boundaries_do_not_leak_history() -> None:
    base = _Dummy1DEnv(obs_dim=14, base_value=1.0)
    env = FlatFrameStackWrapper(base, stack_size=48)
    env.reset()
    for _ in range(5):
        env.step(np.array([0.0, 0.0], dtype=np.float32))
    # New episode -- buffer should be fully refilled with the new initial obs.
    base._base_value = 9.0  # type: ignore[attr-defined]
    stacked, _ = env.reset()
    reshaped = stacked.reshape(48, 14)
    assert np.all(reshaped == 9.0)


def test_default_frame_stack_size_constant_matches_config() -> None:
    cfg = PPOConfig()
    assert DEFAULT_FRAME_STACK_SIZE == cfg.observation.frame_stack_length == 48
    assert cfg.observation.stacked_obs_dim == 672
    assert cfg.observation.use_frame_stack is True


def test_wrap_with_frame_stack_helper_uses_config_dims() -> None:
    base = _Dummy1DEnv(obs_dim=14, base_value=0.0)
    cfg = PPOConfig()
    wrapped = wrap_with_frame_stack(base, cfg)
    assert isinstance(wrapped, FlatFrameStackWrapper)
    assert wrapped.observation_space.shape == (cfg.observation.stacked_obs_dim,)
    assert wrapped.stack_size == cfg.observation.frame_stack_length
    assert wrapped.base_obs_dim == cfg.observation.base_obs_dim


# -----------------------------------------------------------------------------
# Optional integration: real env factory + frame stacking
# -----------------------------------------------------------------------------


@pytest.mark.skipif(
    not GENERATED_TRAIN_PAIRS.is_file(),
    reason=(
        "Integration: requires generated datasets under data/generated/ "
        "(run `python -m src.data.generate_datasets`)."
    ),
)
def test_integration_make_env_with_frame_stack_returns_672() -> None:
    """End-to-end: env factory + FlatFrameStackWrapper. One reset only."""
    from src.rl.env_factory import make_env

    cfg = PPOConfig()
    env = make_env(
        cfg, split="train", rank=0, n_envs=1, seed=7, use_frame_stack=True
    )()
    try:
        obs, info = env.reset()
        assert obs.shape == (cfg.observation.stacked_obs_dim,)
        assert obs.dtype == np.float32
        assert env.observation_space.shape == (cfg.observation.stacked_obs_dim,)
        assert env.action_space.shape == (2,)
        # Step 1 metadata still present.
        assert info.get("split") == "train"
        assert "patient_id" in info and "day_id" in info
        # Initial-replication invariant: every 14-frame slice equals frame 0.
        reshaped = obs.reshape(cfg.observation.frame_stack_length, cfg.observation.base_obs_dim)
        assert np.allclose(reshaped, reshaped[0:1, :])
    finally:
        env.close()
