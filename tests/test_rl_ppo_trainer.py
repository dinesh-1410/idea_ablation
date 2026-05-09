"""Step 4: lightweight unit tests for the SB3 PPO trainer foundation.

These tests do NOT call ``model.learn()``. They build (and immediately drop)
an SB3 PPO model on a tiny dummy env, verify space validation, save/load
helpers, and policy_kwargs. If stable-baselines3 / torch are not installed,
model-construction tests are skipped. The ``tensorboard`` package is required
to start pytest (see ``tests/conftest.py``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces

from src.rl.ppo_config import PPOConfig
from src.rl.ppo_trainer import (
    PPOTrainer,
    apply_conservative_initial_policy_bias,
    build_ppo_model,
    build_ppo_policy_kwargs,
    load_ppo_model,
    validate_ppo_env_spaces,
)

try:  # SB3 is optional in some environments (pure-simulator checkouts).
    import stable_baselines3  # noqa: F401
    import torch  # noqa: F401

    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False

requires_sb3 = pytest.mark.skipif(
    not _SB3_AVAILABLE,
    reason="stable-baselines3 / torch not installed; SB3 model construction skipped.",
)


# -----------------------------------------------------------------------------
# Tiny dummy envs
# -----------------------------------------------------------------------------


class _DummyStackedEnv(gym.Env):
    """672-D stacked observation, 2-D continuous action; the shape PPO expects."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        obs_dim: int = 672,
        action_low: Tuple[float, float] = (0.0, 0.0),
        action_high: Tuple[float, float] = (1.5, 0.20),
    ) -> None:
        super().__init__()
        self._obs_dim = int(obs_dim)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array(action_low, dtype=np.float32),
            high=np.array(action_high, dtype=np.float32),
            dtype=np.float32,
        )

    def reset(  # type: ignore[override]
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(self._obs_dim, dtype=np.float32), {}

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        return (
            np.zeros(self._obs_dim, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


class _DummyBaseObsEnv(gym.Env):
    """14-D base observation -- intentionally wrong shape for PPO."""

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.5, 0.20], dtype=np.float32),
            dtype=np.float32,
        )


class _DummyWrongActionEnv(gym.Env):
    """672-D observation, 1-D action -- wrong action shape for PPO."""

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(672,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )


# -----------------------------------------------------------------------------
# Validation tests (do not require SB3)
# -----------------------------------------------------------------------------


def test_validate_ppo_env_spaces_accepts_672_and_2() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    validate_ppo_env_spaces(env, cfg)  # should not raise


def test_validate_ppo_env_spaces_rejects_unstacked_observation() -> None:
    cfg = PPOConfig()
    env = _DummyBaseObsEnv()
    with pytest.raises(ValueError, match="observation_space shape"):
        validate_ppo_env_spaces(env, cfg)


def test_validate_ppo_env_spaces_rejects_wrong_action_shape() -> None:
    cfg = PPOConfig()
    env = _DummyWrongActionEnv()
    with pytest.raises(ValueError, match="action_space shape"):
        validate_ppo_env_spaces(env, cfg)


def test_validate_ppo_env_spaces_rejects_bad_action_bounds() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv(action_high=(2.0, 1.0))  # too wide
    with pytest.raises(ValueError, match="action bounds mismatch"):
        validate_ppo_env_spaces(env, cfg)


def test_build_ppo_policy_kwargs_uses_512_512() -> None:
    cfg = PPOConfig()
    kwargs = build_ppo_policy_kwargs(cfg)
    assert kwargs["net_arch"]["pi"] == [512, 512]
    assert kwargs["net_arch"]["vf"] == [512, 512]


def test_build_ppo_policy_kwargs_rejects_empty_arch() -> None:
    cfg = PPOConfig()
    cfg.architecture.policy_net_arch = ()
    with pytest.raises(ValueError, match=">=1 hidden layer"):
        build_ppo_policy_kwargs(cfg)


def test_apply_conservative_initial_policy_bias_rejects_non_sb3_model() -> None:
    """Step 6 made this function real; it now rejects a non-SB3 sentinel.

    The real biasing behavior (zeroing actor weights, setting bias to
    ``[0.8, 0.0]``, preserving trainability) is covered by
    ``tests/test_rl_ppo_conservative_init.py`` once SB3/torch are installed.
    """
    cfg = PPOConfig()
    sentinel: object = object()
    if not _SB3_AVAILABLE:
        pytest.skip("torch not installed; conservative-init function needs torch.")
    with pytest.raises(ValueError, match="policy"):
        apply_conservative_initial_policy_bias(sentinel, cfg)


# -----------------------------------------------------------------------------
# SB3-dependent tests (skipped if SB3/torch are not installed)
# -----------------------------------------------------------------------------


@requires_sb3
def test_build_ppo_model_returns_sb3_ppo_instance() -> None:
    from stable_baselines3 import PPO

    cfg = PPOConfig()
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg)
    assert isinstance(model, PPO)
    # Hyperparameters should match the central config.
    assert model.n_epochs == cfg.hyperparams.n_epochs
    assert model.batch_size == cfg.hyperparams.batch_size
    assert model.gamma == pytest.approx(cfg.hyperparams.gamma)
    assert model.gae_lambda == pytest.approx(cfg.hyperparams.gae_lambda)
    assert model.target_kl == pytest.approx(cfg.hyperparams.target_kl)
    # net_arch should propagate to the actual policy.
    pi = list(getattr(model.policy, "net_arch", {}).get("pi", []))
    vf = list(getattr(model.policy, "net_arch", {}).get("vf", []))
    assert pi == [512, 512]
    assert vf == [512, 512]


@requires_sb3
def test_build_ppo_model_rejects_target_kl_none() -> None:
    cfg = PPOConfig()
    cfg.hyperparams.target_kl = None  # type: ignore[assignment]
    env = _DummyStackedEnv()
    with pytest.raises(ValueError, match="target_kl"):
        build_ppo_model(env, cfg)


@requires_sb3
def test_build_ppo_model_resolves_n_steps_from_local_debug_default() -> None:
    cfg = PPOConfig()  # run_mode = "local_debug" -> fixed_n_steps = 12288
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg)
    assert int(model.n_steps) == 12288


@requires_sb3
def test_build_ppo_model_rejects_invalid_obs_shape() -> None:
    cfg = PPOConfig()
    with pytest.raises(ValueError, match="observation_space shape"):
        build_ppo_model(_DummyBaseObsEnv(), cfg)


@requires_sb3
def test_build_ppo_model_rejects_invalid_action_shape() -> None:
    cfg = PPOConfig()
    with pytest.raises(ValueError, match="action_space shape"):
        build_ppo_model(_DummyWrongActionEnv(), cfg)


@requires_sb3
def test_ppo_trainer_save_and_load_round_trip(tmp_path: Path) -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    trainer = PPOTrainer(cfg, env)
    trainer.build_model()
    save_path = trainer.save(tmp_path / "ppo_dummy")
    assert save_path.exists()

    fresh_env = _DummyStackedEnv()
    loaded = PPOTrainer.load(save_path, cfg, fresh_env)
    assert loaded.model is not None
    assert int(loaded.model.n_steps) == int(trainer.model.n_steps)


@requires_sb3
def test_load_ppo_model_helper(tmp_path: Path) -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    trainer = PPOTrainer(cfg, env)
    trainer.build_model()
    out = trainer.save(tmp_path / "ppo_helper")
    fresh_env = _DummyStackedEnv()
    model = load_ppo_model(out, env=fresh_env, config=cfg)
    assert int(model.n_steps) == int(trainer.model.n_steps)


@requires_sb3
def test_ppo_trainer_learn_rejects_non_positive_total_timesteps() -> None:
    """``learn`` must refuse to start when total_timesteps resolves to <=0.

    This guards future runners that might forget to set the value, without
    actually running any optimisation steps in CI.
    """
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    trainer = PPOTrainer(cfg, env)
    trainer.build_model()
    with pytest.raises(ValueError, match="total_timesteps"):
        trainer.learn(total_timesteps=0)
