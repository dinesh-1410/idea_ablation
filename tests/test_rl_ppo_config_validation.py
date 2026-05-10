"""Step 5: lightweight unit tests for the PPO architecture / hyperparameter lock.

These tests do **not** train PPO and do **not** construct vec envs. They only
verify that the central :class:`src.rl.ppo_config.PPOConfig` is centralized,
validated, and consistent between local debug and cloud modes.
"""
from __future__ import annotations

import json

import pytest

from src.rl.ppo_config import (
    LOCKED_BATCH_SIZE,
    LOCKED_POLICY_NET_ARCH,
    LOCKED_STACKED_OBS_DIM,
    LOCKED_VALUE_NET_ARCH,
    ROLLOUT_TOTAL_BATCH_SIZE,
    PPOConfig,
    ceil_timesteps_to_rollout_multiple,
    compute_rollout_n_steps,
    default_ppo_config,
    ppo_config_to_mapping,
    save_ppo_config_snapshot,
    validate_ppo_config,
)


# -----------------------------------------------------------------------------
# Tests 1-3: defaults and strict validation
# -----------------------------------------------------------------------------


def test_validate_ppo_config_passes_with_default_config() -> None:
    cfg = default_ppo_config()
    validate_ppo_config(cfg)  # strict=True default; should not raise


def test_default_policy_net_arch_is_512_512() -> None:
    cfg = PPOConfig()
    assert tuple(cfg.architecture.policy_net_arch) == (512, 512)
    assert tuple(cfg.architecture.policy_net_arch) == LOCKED_POLICY_NET_ARCH


def test_default_value_net_arch_is_512_512() -> None:
    cfg = PPOConfig()
    assert tuple(cfg.architecture.value_net_arch) == (512, 512)
    assert tuple(cfg.architecture.value_net_arch) == LOCKED_VALUE_NET_ARCH


# -----------------------------------------------------------------------------
# Test 4: local_debug rollout invariant
# -----------------------------------------------------------------------------


def test_local_debug_runtime_uses_n_envs_2_and_n_steps_12288() -> None:
    cfg = PPOConfig(run_mode="local_debug")
    runtime = cfg.resolved_run_mode()
    assert runtime.fixed_n_envs == 2
    assert runtime.fixed_n_steps == 12288
    assert runtime.fixed_n_envs * runtime.fixed_n_steps == ROLLOUT_TOTAL_BATCH_SIZE
    assert cfg.effective_n_envs() == 2
    assert cfg.effective_n_steps() == 12288


# -----------------------------------------------------------------------------
# Test 5: cloud helper computes consistent n_steps
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_envs,expected_n_steps",
    [(4, 6144), (8, 3072), (12, 2048), (16, 1536)],
)
def test_compute_rollout_n_steps_invariant(n_envs: int, expected_n_steps: int) -> None:
    n_steps = compute_rollout_n_steps(n_envs)
    assert n_steps == expected_n_steps
    assert n_envs * n_steps == ROLLOUT_TOTAL_BATCH_SIZE


def test_cloud_smoke_with_n_envs_override_8_resolves_n_steps_3072() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke", n_envs_override=8)
    assert cfg.effective_n_envs() == 8
    assert cfg.effective_n_steps() == 3072
    validate_ppo_config(cfg)


def test_compute_rollout_n_steps_rejects_non_divisor() -> None:
    with pytest.raises(ValueError, match="does not divide"):
        compute_rollout_n_steps(7)  # 24576 is not divisible by 7


def test_ceil_timesteps_to_rollout_multiple_cloud_smoke_budget() -> None:
    assert ceil_timesteps_to_rollout_multiple(100_000) == 122_880
    assert ceil_timesteps_to_rollout_multiple(100_000, rollout_batch_size=24576) == 122_880
    assert ceil_timesteps_to_rollout_multiple(24576) == 24576


def test_validate_rejects_non_divisor_n_envs_override() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke", n_envs_override=7)
    with pytest.raises(ValueError, match="does not divide rollout_total_batch_size"):
        validate_ppo_config(cfg)


# -----------------------------------------------------------------------------
# Test 6: batch_size cleanly divides rollout
# -----------------------------------------------------------------------------


def test_batch_size_divides_rollout_total_batch_size() -> None:
    assert ROLLOUT_TOTAL_BATCH_SIZE % LOCKED_BATCH_SIZE == 0
    assert ROLLOUT_TOTAL_BATCH_SIZE // LOCKED_BATCH_SIZE == 24


def test_validate_rejects_batch_size_that_does_not_divide_rollout() -> None:
    cfg = PPOConfig()
    cfg.hyperparams.batch_size = 257  # 24576 % 257 != 0
    with pytest.raises(ValueError, match="divisible by batch_size"):
        validate_ppo_config(cfg, strict=False)


# -----------------------------------------------------------------------------
# Test 7: locked architecture cannot be silently downsized
# -----------------------------------------------------------------------------


def test_changing_policy_net_arch_to_256_256_fails_strict_validation() -> None:
    cfg = PPOConfig()
    cfg.architecture.policy_net_arch = (256, 256)
    with pytest.raises(ValueError, match="policy_net_arch is locked"):
        validate_ppo_config(cfg)


def test_changing_value_net_arch_to_128_128_fails_strict_validation() -> None:
    cfg = PPOConfig()
    cfg.architecture.value_net_arch = (128, 128)
    with pytest.raises(ValueError, match="value_net_arch is locked"):
        validate_ppo_config(cfg)


def test_non_strict_validation_accepts_smaller_arch_for_explicit_experiments() -> None:
    cfg = PPOConfig()
    cfg.architecture.policy_net_arch = (256, 256)
    cfg.architecture.value_net_arch = (256, 256)
    validate_ppo_config(cfg, strict=False)


# -----------------------------------------------------------------------------
# Same algorithm used across run modes
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["local_debug", "cloud_smoke", "cloud_final"])
def test_architecture_and_hparams_match_across_run_modes(mode: str) -> None:
    cfg = PPOConfig(run_mode=mode)  # type: ignore[arg-type]
    assert tuple(cfg.architecture.policy_net_arch) == LOCKED_POLICY_NET_ARCH
    assert tuple(cfg.architecture.value_net_arch) == LOCKED_VALUE_NET_ARCH
    assert cfg.hyperparams.batch_size == LOCKED_BATCH_SIZE
    assert cfg.hyperparams.rollout_total_batch_size == ROLLOUT_TOTAL_BATCH_SIZE
    assert cfg.observation.stacked_obs_dim == LOCKED_STACKED_OBS_DIM
    validate_ppo_config(cfg)


# -----------------------------------------------------------------------------
# Snapshot includes the Step-5 design summary
# -----------------------------------------------------------------------------


def test_snapshot_includes_design_summary(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = PPOConfig()
    out = save_ppo_config_snapshot(cfg, tmp_path / "snapshot.json")
    payload = json.loads(out.read_text(encoding="utf-8"))
    summary = payload["ppo_design_summary"]
    assert summary["policy_net_arch"] == [512, 512]
    assert summary["value_net_arch"] == [512, 512]
    assert summary["batch_size"] == 1024
    assert summary["rollout_total_batch_size"] == 24576
    assert summary["n_envs"] == 2
    assert summary["n_steps"] == 12288
    assert summary["base_obs_dim"] == 14
    assert summary["frame_stack_length"] == 48
    assert summary["stacked_obs_dim"] == 672
    assert summary["action_dim"] == 2
    assert summary["algorithm"] == "PPO"
    assert summary["library"] == "stable-baselines3"
    assert summary["policy"] == "MlpPolicy"


def test_mapping_exposes_effective_n_envs_and_n_steps_for_cloud_with_override() -> None:
    cfg = PPOConfig(run_mode="cloud_final", n_envs_override=12)
    mapping = ppo_config_to_mapping(cfg)
    assert mapping["effective_n_envs"] == 12
    assert mapping["effective_n_steps"] == 2048
    assert mapping["ppo_design_summary"]["n_envs"] == 12
    assert mapping["ppo_design_summary"]["n_steps"] == 2048


# -----------------------------------------------------------------------------
# Hyperparameter sanity guards
# -----------------------------------------------------------------------------


def test_validate_rejects_negative_learning_rate() -> None:
    cfg = PPOConfig()
    cfg.hyperparams.learning_rate = -1e-4
    with pytest.raises(ValueError, match="learning_rate"):
        validate_ppo_config(cfg)


def test_validate_rejects_target_kl_none() -> None:
    cfg = PPOConfig()
    cfg.hyperparams.target_kl = None  # type: ignore[assignment]
    with pytest.raises(ValueError, match="target_kl"):
        validate_ppo_config(cfg)


def test_validate_rejects_gamma_above_one() -> None:
    cfg = PPOConfig()
    cfg.hyperparams.gamma = 1.5
    with pytest.raises(ValueError, match="gamma"):
        validate_ppo_config(cfg)


def test_min_best_checkpoint_timestep_defaults_by_run_mode() -> None:
    cfg_short = PPOConfig(run_mode="local_debug", total_timesteps=150_000)
    assert cfg_short.effective_min_best_checkpoint_timestep() == 100_000
    cfg_long = PPOConfig(run_mode="local_debug", total_timesteps=300_000)
    assert cfg_long.effective_min_best_checkpoint_timestep() == 200_000
    assert (
        PPOConfig(run_mode="cloud_smoke").effective_min_best_checkpoint_timestep()
        == 30_000
    )
    assert (
        PPOConfig(run_mode="cloud_final").effective_min_best_checkpoint_timestep()
        == 1_500_000
    )
    assert (
        PPOConfig(run_mode="cloud_final_1m").effective_min_best_checkpoint_timestep()
        == 500_000
    )
    assert (
        PPOConfig(run_mode="cloud_final_5m").effective_min_best_checkpoint_timestep()
        == 1_500_000
    )
    ovr = PPOConfig(run_mode="local_debug")
    ovr.validation.min_best_checkpoint_timestep = 5_000
    assert ovr.effective_min_best_checkpoint_timestep() == 5_000


def test_min_best_checkpoint_warmup_guard_clamps_when_above_total(
    tmp_path: Path,
) -> None:
    cfg = PPOConfig(run_mode="local_debug", total_timesteps=50_000)
    cfg.paths.experiment_output_root = tmp_path
    cfg.validation.best_checkpoint_updates_enabled = True
    cfg.validation.min_best_checkpoint_timestep = 100_000
    validate_ppo_config(cfg)
    assert cfg.effective_min_best_checkpoint_timestep() == 25_000
