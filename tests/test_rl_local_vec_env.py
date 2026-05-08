"""Step 7: lightweight tests for the local DummyVecEnv builder.

These tests do **not** train PPO and do not rely on cloud multiprocessing.
A tiny dummy ``env_fn_factory`` lets us build the actual SB3
``DummyVecEnv`` without requiring the Hovorka simulator or a generated
dataset; an opt-in integration test exercises the real
:func:`src.rl.env_factory.make_env` path when the generated artefacts are
present.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces

from src.rl.ppo_config import (
    PPOConfig,
    ROLLOUT_TOTAL_BATCH_SIZE,
    compute_rollout_n_steps,
)
from src.rl.vec_env import (
    LOCAL_DEBUG_N_ENVS,
    LOCAL_DEBUG_N_STEPS,
    build_local_dummy_vec_env,
    debug_check_local_dummy_vec_env,
)

try:
    import stable_baselines3  # noqa: F401

    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False

requires_sb3 = pytest.mark.skipif(
    not _SB3_AVAILABLE,
    reason="stable-baselines3 not installed; DummyVecEnv tests skipped.",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATED_TRAIN_PAIRS = (
    REPO_ROOT / "data" / "generated" / "train_patient_day_pairs.json"
)


# -----------------------------------------------------------------------------
# Tiny dummy env + matching env_fn_factory (no Hovorka, no datasets)
# -----------------------------------------------------------------------------


class _DummyStackedEnv(gym.Env):
    """672-D stacked observation, 2-D continuous action; PPO-shaped."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        rank: int,
        n_envs: int,
        seed: int,
        episode_length: int = 4,
    ) -> None:
        super().__init__()
        self._rank = int(rank)
        self._n_envs = int(n_envs)
        self._seed = int(seed)
        self._episode_length = int(episode_length)
        self._step = 0
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(672,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.5, 0.20], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(  # type: ignore[override]
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._step = 0
        obs = np.full((672,), float(self._rank), dtype=np.float32)
        info = {
            "env_rank": self._rank,
            "n_envs": self._n_envs,
            "split": "train",
        }
        return obs, info

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step += 1
        terminated = self._step >= self._episode_length
        obs = np.full((672,), float(self._rank), dtype=np.float32)
        info = {"env_rank": self._rank, "step": self._step}
        return obs, 0.0, bool(terminated), False, info


def _dummy_env_fn_factory(
    config: Any,
    *,
    split: str,
    rank: int,
    n_envs: int,
    seed: Optional[int] = None,
    body_weight_kg: Optional[float] = None,
    use_frame_stack: Optional[bool] = None,
    use_action_logging: Optional[bool] = None,
    log_dir: Optional[Union[str, Path]] = None,
) -> Callable[[], gym.Env]:
    """Match the ``make_env`` signature so it can be injected for tests."""
    captured_rank = int(rank)
    captured_n_envs = int(n_envs)
    captured_seed = int(seed) if seed is not None else 0

    def _init() -> gym.Env:
        return _DummyStackedEnv(
            rank=captured_rank,
            n_envs=captured_n_envs,
            seed=captured_seed,
        )

    return _init


# -----------------------------------------------------------------------------
# Test 2 + 3: rollout invariants (no SB3 needed)
# -----------------------------------------------------------------------------


def test_local_debug_runtime_n_envs_2_n_steps_12288() -> None:
    cfg = PPOConfig(run_mode="local_debug")
    runtime = cfg.resolved_run_mode()
    assert runtime.fixed_n_envs == LOCAL_DEBUG_N_ENVS == 2
    assert runtime.fixed_n_steps == LOCAL_DEBUG_N_STEPS == 12288
    assert cfg.effective_n_envs() == 2
    assert cfg.effective_n_steps() == 12288


def test_local_rollout_invariant_holds() -> None:
    assert LOCAL_DEBUG_N_ENVS * LOCAL_DEBUG_N_STEPS == ROLLOUT_TOTAL_BATCH_SIZE == 24576
    assert compute_rollout_n_steps(LOCAL_DEBUG_N_ENVS) == LOCAL_DEBUG_N_STEPS


# -----------------------------------------------------------------------------
# Test 5: invalid local n_envs is rejected (no SB3 needed)
# -----------------------------------------------------------------------------


def test_build_local_dummy_vec_env_rejects_n_envs_4_in_local_debug() -> None:
    cfg = PPOConfig(run_mode="local_debug", n_envs_override=4)
    with pytest.raises(ValueError, match="n_envs_override"):
        build_local_dummy_vec_env(
            cfg, split="train", env_fn_factory=_dummy_env_fn_factory
        )


def test_build_local_dummy_vec_env_rejects_non_local_run_mode() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke")
    with pytest.raises(ValueError, match="local_debug"):
        build_local_dummy_vec_env(
            cfg, split="train", env_fn_factory=_dummy_env_fn_factory
        )


# -----------------------------------------------------------------------------
# Test 1 + 4: DummyVecEnv builds with n_envs=2 and reset/step shapes are right
# -----------------------------------------------------------------------------


@requires_sb3
def test_build_local_dummy_vec_env_with_dummy_factory_succeeds() -> None:
    cfg = PPOConfig()  # run_mode defaults to local_debug
    vec_env = build_local_dummy_vec_env(
        cfg,
        split="train",
        env_fn_factory=_dummy_env_fn_factory,
        use_monitor=False,
    )
    try:
        assert vec_env.num_envs == 2
        assert tuple(vec_env.observation_space.shape) == (672,)
        assert tuple(vec_env.action_space.shape) == (2,)
    finally:
        vec_env.close()


@requires_sb3
def test_dummy_vec_env_reset_returns_batched_672_obs() -> None:
    cfg = PPOConfig()
    vec_env = build_local_dummy_vec_env(
        cfg,
        split="train",
        env_fn_factory=_dummy_env_fn_factory,
        use_monitor=False,
    )
    try:
        obs = vec_env.reset()
        obs = np.asarray(obs)
        assert obs.shape == (2, 672)
        assert np.allclose(obs[0], 0.0)
        assert np.allclose(obs[1], 1.0)
    finally:
        vec_env.close()


@requires_sb3
def test_dummy_vec_env_step_accepts_2x2_action_batch() -> None:
    cfg = PPOConfig()
    vec_env = build_local_dummy_vec_env(
        cfg,
        split="train",
        env_fn_factory=_dummy_env_fn_factory,
        use_monitor=False,
    )
    try:
        vec_env.reset()
        actions = np.array(
            [[0.8, 0.0], [0.5, 0.05]],
            dtype=np.float32,
        )
        next_obs, rewards, dones, infos = vec_env.step(actions)
        assert np.asarray(next_obs).shape == (2, 672)
        assert np.asarray(rewards).shape == (2,)
        assert np.asarray(dones).shape == (2,)
        assert isinstance(infos, (list, tuple))
        assert len(infos) == 2
    finally:
        vec_env.close()


@requires_sb3
def test_debug_check_returns_expected_shapes() -> None:
    cfg = PPOConfig()
    summary = debug_check_local_dummy_vec_env(
        cfg,
        split="train",
        env_fn_factory=_dummy_env_fn_factory,
        use_monitor=False,
    )
    assert summary["n_envs"] == 2
    assert summary["obs_shape"] == (2, 672)
    assert summary["next_obs_shape"] == (2, 672)
    assert summary["rewards_shape"] == (2,)
    assert summary["dones_shape"] == (2,)
    assert summary["num_infos"] == 2
    assert summary["obs_space_shape"] == (672,)
    assert summary["action_space_shape"] == (2,)


# -----------------------------------------------------------------------------
# Monitor wrapping creates per-rank CSV files
# -----------------------------------------------------------------------------


@requires_sb3
def test_monitor_writes_per_rank_csv_files(tmp_path: Path) -> None:
    cfg = PPOConfig()
    vec_env = build_local_dummy_vec_env(
        cfg,
        split="train",
        env_fn_factory=_dummy_env_fn_factory,
        use_monitor=True,
        log_dir=tmp_path,
    )
    try:
        vec_env.reset()
        actions = np.zeros((2, 2), dtype=np.float32)
        for _ in range(6):  # _DummyStackedEnv terminates after 4 steps
            vec_env.step(actions)
    finally:
        vec_env.close()
    assert (tmp_path / "monitor_train_rank000.monitor.csv").is_file()
    assert (tmp_path / "monitor_train_rank001.monitor.csv").is_file()


# -----------------------------------------------------------------------------
# Test 6: optional integration test using real make_env (auto-skipped)
# -----------------------------------------------------------------------------


@requires_sb3
@pytest.mark.skipif(
    not GENERATED_TRAIN_PAIRS.is_file(),
    reason=(
        "Integration: requires generated datasets under data/generated/ "
        "(run `python -m src.data.generate_datasets`)."
    ),
)
def test_integration_real_make_env_local_dummy_vec_env_resets_to_2_672() -> None:
    cfg = PPOConfig()
    vec_env = build_local_dummy_vec_env(
        cfg, split="train", use_monitor=False, use_action_logging=False
    )
    try:
        obs = vec_env.reset()
        obs = np.asarray(obs)
        assert obs.shape == (2, 672)
        assert tuple(vec_env.observation_space.shape) == (672,)
        assert tuple(vec_env.action_space.shape) == (2,)
    finally:
        vec_env.close()
