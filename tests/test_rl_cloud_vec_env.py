"""Step 8: lightweight tests for the cloud SubprocVecEnv builder.

These tests do **not** spawn real subprocesses and do not run PPO. They
verify:

- adaptive ``n_envs`` resolution from a synthetic vCPU count,
- the rollout invariant ``n_envs * n_steps == 24576`` after resolution,
- manual ``n_envs`` override behavior (valid + invalid),
- the cloud-final no-fallback rule and the cloud-smoke
  opt-in fallback to ``DummyVecEnv``,
- per-rank Monitor wiring (no shared writers).

A tiny dummy ``env_fn_factory`` is injected so the build path can be
exercised without requiring the Hovorka simulator or generated datasets.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces

from src.rl import vec_env as vec_env_module
from src.rl.ppo_config import PPOConfig, ROLLOUT_TOTAL_BATCH_SIZE
from src.rl.vec_env import (
    CloudVecEnvPlan,
    build_cloud_subproc_vec_env,
    choose_cloud_n_envs,
    detect_available_cpus,
    resolve_cloud_vectorization_plan,
)

try:
    import stable_baselines3  # noqa: F401

    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False

requires_sb3 = pytest.mark.skipif(
    not _SB3_AVAILABLE,
    reason="stable-baselines3 not installed; cloud SubprocVecEnv tests skipped.",
)


# -----------------------------------------------------------------------------
# Tiny dummy env + matching env_fn_factory (no Hovorka, no datasets)
# -----------------------------------------------------------------------------


class _DummyStackedEnv(gym.Env):
    """672-D obs, 2-D action; matches PPO + Hovorka contract."""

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
        info = {"env_rank": self._rank, "n_envs": self._n_envs, "split": "train"}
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
# Test 1: CPU detection fallback when sched_getaffinity is unavailable
# -----------------------------------------------------------------------------


def test_detect_available_cpus_returns_at_least_one() -> None:
    cpus = detect_available_cpus()
    assert isinstance(cpus, int)
    assert cpus >= 1


def test_detect_available_cpus_falls_back_to_cpu_count(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Simulate platforms (Windows / macOS) where sched_getaffinity is missing."""
    import os as _os

    monkeypatch.delattr(_os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(_os, "cpu_count", lambda: 13)
    cpus = detect_available_cpus()
    assert cpus == 13


# -----------------------------------------------------------------------------
# Tests 2-4: adaptive n_envs / n_steps from synthetic vCPU counts
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "available_cpus,expected_n_envs,expected_n_steps,expected_usable",
    [
        (12, 8, 3072, 11),  # Test 2: typical Colab 12-vCPU
        (16, 12, 2048, 15),  # Test 3
        (8, 6, 4096, 7),    # Test 4
        (4, 3, 8192, 3),
        (2, 1, 24576, 1),
        (1, 1, 24576, 1),    # extreme: 1 CPU; reserved + max(1, ...) keeps 1 worker
    ],
)
def test_choose_cloud_n_envs_adapts_to_available_cpus(
    available_cpus: int,
    expected_n_envs: int,
    expected_n_steps: int,
    expected_usable: int,
) -> None:
    cfg = PPOConfig(run_mode="cloud_smoke")
    plan = choose_cloud_n_envs(cfg, available_cpus=available_cpus)
    assert isinstance(plan, CloudVecEnvPlan)
    assert plan.available_cpus == available_cpus
    assert plan.usable_workers == expected_usable
    assert plan.n_envs == expected_n_envs
    assert plan.n_steps == expected_n_steps
    assert plan.n_envs * plan.n_steps == ROLLOUT_TOTAL_BATCH_SIZE
    assert plan.manual_override is False


def test_resolve_alias_matches_choose() -> None:
    cfg = PPOConfig(run_mode="cloud_final")
    a = resolve_cloud_vectorization_plan(cfg, available_cpus=12)
    b = choose_cloud_n_envs(cfg, available_cpus=12)
    assert a.as_dict() == b.as_dict()


def test_choose_cloud_n_envs_rejects_local_debug() -> None:
    cfg = PPOConfig(run_mode="local_debug")
    with pytest.raises(ValueError, match="cloud run modes"):
        choose_cloud_n_envs(cfg, available_cpus=12)


# -----------------------------------------------------------------------------
# Test 5: manual n_envs override gives n_steps = total / n_envs
# -----------------------------------------------------------------------------


def test_manual_n_envs_override_4_yields_n_steps_6144() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke", n_envs_override=4)
    plan = choose_cloud_n_envs(cfg, available_cpus=12)
    assert plan.manual_override is True
    assert plan.n_envs == 4
    assert plan.n_steps == 6144
    assert plan.n_envs * plan.n_steps == ROLLOUT_TOTAL_BATCH_SIZE


def test_manual_override_within_usable_workers_is_accepted() -> None:
    cfg = PPOConfig(run_mode="cloud_final", n_envs_override=8)
    plan = choose_cloud_n_envs(cfg, available_cpus=16)
    assert plan.n_envs == 8
    assert plan.n_steps == 3072


# -----------------------------------------------------------------------------
# Test 6: invalid manual n_envs values raise ValueError
# -----------------------------------------------------------------------------


def test_manual_n_envs_override_11_raises_because_24576_mod_11_nonzero() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke", n_envs_override=11)
    with pytest.raises(ValueError, match="does not divide rollout_total_batch_size"):
        choose_cloud_n_envs(cfg, available_cpus=12)


def test_manual_n_envs_override_exceeds_usable_workers_without_oversubscription() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke", n_envs_override=16)
    with pytest.raises(ValueError, match="exceeds usable_workers"):
        choose_cloud_n_envs(cfg, available_cpus=8)


def test_manual_n_envs_override_oversubscription_when_explicitly_allowed() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke", n_envs_override=16)
    cfg.cloud_vec_env.allow_oversubscription = True
    plan = choose_cloud_n_envs(cfg, available_cpus=8)
    assert plan.n_envs == 16
    assert plan.n_steps == 1536


def test_manual_n_envs_override_zero_raises() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke", n_envs_override=0)
    with pytest.raises(ValueError, match=">= 1"):
        choose_cloud_n_envs(cfg, available_cpus=8)


# -----------------------------------------------------------------------------
# Tests 7-8: SubprocVecEnv failure handling (no real subprocesses spawned)
# -----------------------------------------------------------------------------


class _ExplodingSubprocVecEnv:
    """Stand-in for SB3 ``SubprocVecEnv`` that always fails to construct."""

    def __init__(self, env_fns, start_method=None):  # type: ignore[no-untyped-def]
        raise RuntimeError(
            "synthetic SubprocVecEnv construction failure (unit test)"
        )


def _quiet_cloud_config(run_mode: str, *, n_envs_override: Optional[int] = None) -> PPOConfig:
    """Cloud config that uses 'spawn' so tests don't emit start-method warnings."""
    cfg = PPOConfig(run_mode=run_mode, n_envs_override=n_envs_override)  # type: ignore[arg-type]
    cfg.cloud_vec_env.subproc_start_method = "spawn"
    return cfg


@requires_sb3
def test_cloud_final_does_not_fall_back_to_dummy_vec_env(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg = _quiet_cloud_config("cloud_final", n_envs_override=2)
    monkeypatch.setattr(
        vec_env_module, "_import_subproc_vec_env", lambda: _ExplodingSubprocVecEnv
    )
    with pytest.raises(RuntimeError, match="refusing to silently fall back"):
        build_cloud_subproc_vec_env(
            cfg,
            split="train",
            env_fn_factory=_dummy_env_fn_factory,
            use_monitor=False,
            available_cpus=4,
            skip_dataset_preflight=True,
        )


@requires_sb3
def test_cloud_smoke_does_not_fall_back_by_default(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg = _quiet_cloud_config("cloud_smoke", n_envs_override=2)
    assert cfg.cloud_vec_env.allow_cloud_dummy_fallback is False
    monkeypatch.setattr(
        vec_env_module, "_import_subproc_vec_env", lambda: _ExplodingSubprocVecEnv
    )
    with pytest.raises(RuntimeError, match="refusing to silently fall back"):
        build_cloud_subproc_vec_env(
            cfg,
            split="train",
            env_fn_factory=_dummy_env_fn_factory,
            use_monitor=False,
            available_cpus=4,
            skip_dataset_preflight=True,
        )


@requires_sb3
def test_cloud_smoke_falls_back_to_dummy_when_explicitly_allowed(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg = _quiet_cloud_config("cloud_smoke", n_envs_override=2)
    cfg.cloud_vec_env.allow_cloud_dummy_fallback = True
    monkeypatch.setattr(
        vec_env_module, "_import_subproc_vec_env", lambda: _ExplodingSubprocVecEnv
    )
    with pytest.warns(UserWarning, match="Falling back to DummyVecEnv"):
        vec_env, plan = build_cloud_subproc_vec_env(
            cfg,
            split="train",
            env_fn_factory=_dummy_env_fn_factory,
            use_monitor=False,
            available_cpus=4,
            skip_dataset_preflight=True,
        )
    try:
        from stable_baselines3.common.vec_env import DummyVecEnv

        assert isinstance(vec_env, DummyVecEnv)
        assert plan.n_envs == 2
        assert plan.n_steps == 12288
        obs = vec_env.reset()
        assert np.asarray(obs).shape == (2, 672)
    finally:
        vec_env.close()


# -----------------------------------------------------------------------------
# Build path with a stub VecEnv class (no real subprocesses)
# -----------------------------------------------------------------------------


class _CapturingDummyVecEnvStub:
    """Records the env_fns and start_method instead of spawning subprocesses."""

    def __init__(self, env_fns, start_method=None):  # type: ignore[no-untyped-def]
        self.env_fns = list(env_fns)
        self.start_method = start_method
        # Build the first env to expose the spaces; do NOT call all thunks
        # so we keep this as cheap as possible.
        sample_env = self.env_fns[0]()
        self.observation_space = sample_env.observation_space
        self.action_space = sample_env.action_space
        self.num_envs = len(self.env_fns)

    def close(self) -> None:
        pass

    def reset(self):  # type: ignore[no-untyped-def]
        return None

    def step(self, actions):  # type: ignore[no-untyped-def]
        raise NotImplementedError


@requires_sb3
def test_build_cloud_subproc_vec_env_passes_env_fns_and_start_method(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg = PPOConfig(run_mode="cloud_smoke")
    cfg.cloud_vec_env.subproc_start_method = "spawn"  # quiet on Windows runners
    monkeypatch.setattr(
        vec_env_module, "_import_subproc_vec_env", lambda: _CapturingDummyVecEnvStub
    )
    vec_env, plan = build_cloud_subproc_vec_env(
        cfg,
        split="train",
        env_fn_factory=_dummy_env_fn_factory,
        use_monitor=False,
        available_cpus=12,
        skip_dataset_preflight=True,
    )
    try:
        assert isinstance(vec_env, _CapturingDummyVecEnvStub)
        # Step-2 plan: 12 cpus -> usable 11 -> n_envs=8, n_steps=3072.
        assert plan.n_envs == 8
        assert plan.n_steps == 3072
        assert vec_env.num_envs == 8
        assert tuple(vec_env.observation_space.shape) == (672,)
        assert tuple(vec_env.action_space.shape) == (2,)
        assert vec_env.start_method in {"forkserver", "spawn", "fork"}
        assert plan.subproc_start_method == "spawn"
    finally:
        vec_env.close()


@requires_sb3
def test_build_cloud_subproc_vec_env_creates_per_rank_monitor_logs(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    cfg = _quiet_cloud_config("cloud_smoke", n_envs_override=4)
    monkeypatch.setattr(
        vec_env_module, "_import_subproc_vec_env", lambda: _CapturingDummyVecEnvStub
    )
    vec_env, plan = build_cloud_subproc_vec_env(
        cfg,
        split="train",
        env_fn_factory=_dummy_env_fn_factory,
        use_monitor=True,
        log_dir=tmp_path,
        available_cpus=12,
        skip_dataset_preflight=True,
    )
    try:
        # Instantiating each thunk once via the captured env_fns is what would
        # happen in a real SB3 SubprocVecEnv; trigger that here so each rank's
        # Monitor wrapper actually creates its CSV.
        envs = [fn() for fn in vec_env.env_fns]
        try:
            for rank in range(plan.n_envs):
                assert (
                    tmp_path / f"monitor_train_rank{rank:03d}.monitor.csv"
                ).is_file()
        finally:
            for env in envs:
                env.close()
    finally:
        vec_env.close()


# -----------------------------------------------------------------------------
# Misc sanity checks on candidate filtering
# -----------------------------------------------------------------------------


def test_no_valid_candidate_raises() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke")
    cfg.cloud_vec_env.cloud_n_env_candidates = (5, 7)  # neither divides 24576
    with pytest.raises(ValueError, match="No candidate n_envs"):
        choose_cloud_n_envs(cfg, available_cpus=8)


def test_dataset_preflight_raises_on_missing_files(tmp_path: Path) -> None:
    cfg = PPOConfig(run_mode="cloud_smoke", n_envs_override=2)
    cfg.paths.train_patient_day_pairs_path = tmp_path / "missing_pairs.json"
    with pytest.raises(FileNotFoundError):
        # No env_fn_factory -> dataset preflight runs.
        build_cloud_subproc_vec_env(
            cfg,
            split="train",
            use_monitor=False,
            available_cpus=4,
        )
