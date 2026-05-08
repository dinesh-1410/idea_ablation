"""Step 6: lightweight tests for the conservative PPO actor initialization.

These tests do **not** call ``model.learn()`` and do not construct vec envs.
They build a tiny dummy Gymnasium env (672-D obs, 2-D action with the same
bounds as the real Hovorka env) and inspect the SB3 ``MlpPolicy`` after
:func:`build_ppo_model` returns.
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
    inspect_initial_policy_action,
    load_ppo_model,
)

try:
    import stable_baselines3  # noqa: F401
    import torch  # noqa: F401

    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False

requires_sb3 = pytest.mark.skipif(
    not _SB3_AVAILABLE,
    reason="stable-baselines3 / torch not installed; conservative-init tests skipped.",
)


# -----------------------------------------------------------------------------
# Tiny dummy env matching the Hovorka stacked-obs / action contract
# -----------------------------------------------------------------------------


class _DummyStackedEnv(gym.Env):
    """672-D stacked observation, 2-D continuous action; matches PPO spaces."""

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


def _sample_obs(env: gym.Env) -> np.ndarray:
    obs, _ = env.reset()
    return obs.astype(np.float32, copy=True)


# -----------------------------------------------------------------------------
# Test 1: deterministic prediction is close to [0.8, 0.0]
# -----------------------------------------------------------------------------


@requires_sb3
def test_fresh_model_predicts_close_to_conservative_action() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg, verbose=0)

    obs = _sample_obs(env)
    action, _ = model.predict(obs, deterministic=True)
    action = np.asarray(action, dtype=np.float64).reshape(-1)

    target_basal, target_micro = cfg.initial_action_mean()
    assert action.shape == (2,)
    assert abs(float(action[0]) - target_basal) <= 0.05, (
        f"basal multiplier {action[0]} is not within ±0.05 of {target_basal}"
    )
    assert abs(float(action[1]) - target_micro) <= 0.02, (
        f"micro-bolus {action[1]} is not within ±0.02 of {target_micro}"
    )


@requires_sb3
def test_inspect_helper_matches_direct_predict() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg, verbose=0)

    inspected = inspect_initial_policy_action(model, env=env, deterministic=True)
    inspected = np.asarray(inspected, dtype=np.float64).reshape(-1)
    target_basal, target_micro = cfg.initial_action_mean()
    assert abs(float(inspected[0]) - target_basal) <= 0.05
    assert abs(float(inspected[1]) - target_micro) <= 0.02


# -----------------------------------------------------------------------------
# Test 2: action_net.bias is exactly [0.8, 0.0] (and weights are zeroed)
# -----------------------------------------------------------------------------


@requires_sb3
def test_action_net_bias_and_weight_after_conservative_init() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg, verbose=0)

    bias = model.policy.action_net.bias.detach().cpu().numpy().reshape(-1)
    weight = model.policy.action_net.weight.detach().cpu().numpy()

    target = np.asarray(cfg.initial_action_mean(), dtype=np.float64)
    assert bias.shape == (2,)
    assert np.allclose(bias, target, atol=1e-6), f"bias {bias} != {target}"
    assert np.allclose(weight, 0.0, atol=1e-6), (
        "Conservative init must zero the actor output weights so the initial "
        "mean does not depend on the observation."
    )


# -----------------------------------------------------------------------------
# Test 3: actor parameters still require gradients (no freezing)
# -----------------------------------------------------------------------------


@requires_sb3
def test_all_actor_parameters_remain_trainable() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg, verbose=0)

    assert model.policy.action_net.weight.requires_grad
    assert model.policy.action_net.bias.requires_grad
    assert model.policy.log_std.requires_grad
    for name, param in model.policy.named_parameters():
        assert param.requires_grad, f"parameter {name} unexpectedly frozen"


# -----------------------------------------------------------------------------
# Test 4: log_std is initialized close to config.initial_log_std
# -----------------------------------------------------------------------------


@requires_sb3
def test_log_std_initialized_close_to_config() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg, verbose=0)

    log_std = model.policy.log_std.detach().cpu().numpy().reshape(-1)
    expected = float(cfg.initial_policy.initial_log_std)
    assert log_std.shape == (2,)
    assert np.allclose(log_std, expected, atol=1e-6), (
        f"log_std {log_std} != initial_log_std {expected}"
    )


# -----------------------------------------------------------------------------
# Test 5: load_ppo_model preserves saved bias and does not re-bias
# -----------------------------------------------------------------------------


@requires_sb3
def test_load_ppo_model_does_not_reapply_conservative_bias(tmp_path: Path) -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    trainer = PPOTrainer(cfg, env, verbose=0)
    trainer.build_model()

    learned_bias = np.array([0.42, 0.07], dtype=np.float32)
    learned_weight_value = 0.123
    with torch.no_grad():
        trainer.model.policy.action_net.bias.copy_(
            torch.tensor(learned_bias, dtype=trainer.model.policy.action_net.bias.dtype)
        )
        trainer.model.policy.action_net.weight.fill_(learned_weight_value)
        trainer.model.policy.log_std.fill_(-1.0)

    save_path = trainer.save(tmp_path / "ppo_learned")
    fresh_env = _DummyStackedEnv()
    loaded = load_ppo_model(save_path, env=fresh_env, config=cfg)

    bias = loaded.policy.action_net.bias.detach().cpu().numpy().reshape(-1)
    weight = loaded.policy.action_net.weight.detach().cpu().numpy()
    log_std = loaded.policy.log_std.detach().cpu().numpy().reshape(-1)
    assert np.allclose(bias, learned_bias, atol=1e-6), (
        f"loaded action_net.bias {bias} was rewritten; expected {learned_bias}"
    )
    assert np.allclose(weight, learned_weight_value, atol=1e-6), (
        "loaded action_net.weight was rewritten by conservative init; expected to "
        "preserve learned weights."
    )
    assert np.allclose(log_std, -1.0, atol=1e-6)


# -----------------------------------------------------------------------------
# Test 6: disabling the toggle skips the biasing function
# -----------------------------------------------------------------------------


@requires_sb3
def test_disabling_conservative_init_leaves_default_bias() -> None:
    cfg = PPOConfig()
    cfg.initial_policy.use_conservative_policy_init = False
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg, verbose=0)

    bias = model.policy.action_net.bias.detach().cpu().numpy().reshape(-1)
    target = np.asarray(cfg.initial_action_mean(), dtype=np.float64)
    assert not np.allclose(bias, target, atol=1e-6), (
        "Conservative init was disabled but action_net.bias still equals the "
        f"conservative target {target.tolist()}."
    )


@requires_sb3
def test_apply_initial_bias_false_skips_biasing_even_when_enabled() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg, verbose=0, apply_initial_bias=False)

    bias = model.policy.action_net.bias.detach().cpu().numpy().reshape(-1)
    target = np.asarray(cfg.initial_action_mean(), dtype=np.float64)
    assert not np.allclose(bias, target, atol=1e-6)


# -----------------------------------------------------------------------------
# Direct-call sanity check: bias function is idempotent on its target
# -----------------------------------------------------------------------------


@requires_sb3
def test_apply_conservative_initial_policy_bias_is_idempotent() -> None:
    cfg = PPOConfig()
    env = _DummyStackedEnv()
    model = build_ppo_model(env, cfg, verbose=0)

    apply_conservative_initial_policy_bias(model, cfg)

    bias = model.policy.action_net.bias.detach().cpu().numpy().reshape(-1)
    target = np.asarray(cfg.initial_action_mean(), dtype=np.float64)
    assert np.allclose(bias, target, atol=1e-6)
