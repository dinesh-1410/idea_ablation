"""Step 14: lightweight tests for the cloud-final 1M / 3M training scripts.

These tests do **NOT** call ``model.learn``, never spawn SubprocVecEnv,
and never train a real PPO model. They cover:

1. effective timestep rounding (``1_007_616`` for 1M, ``3_022_848`` for 3M);
2. the overshoot stays under one rollout batch (``< 24576``);
3. the 1M script disables :class:`NumericalEmergencyStopCallback`;
4. the 3M script enables :class:`NumericalEmergencyStopCallback`;
5. the 1M script **never** updates ``best_validation_model.zip`` (validation
   metrics only);
6. the 3M script sets ``best_checkpoint_updates_enabled=True`` plus
   ``min_best_checkpoint_timestep=2_000_000``;
7. validation **before** 2M timesteps in the 3M run does not update
   ``best_validation_model.zip``;
8. validation **at/after** 2M timesteps in the 3M run can update
   ``best_validation_model.zip`` when the score improves;
9. ``checkpoint_freq_steps`` and ``validation_freq_steps`` are both
   ``250_000`` for both scripts;
10. the experiment layout exposes a TensorBoard log directory.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces

from src.rl.callbacks import (
    ValidationCallback,
    resolve_checkpoint_paths,
)
from src.rl.cloud_final_runner import (
    CLOUD_FINAL_CHECKPOINT_FREQ_STEPS,
    CLOUD_FINAL_VALIDATION_FREQ_STEPS,
    CloudFinalRunSpec,
    compute_overshoot_summary,
    resolve_cloud_final_config,
    resolve_post_training_test_eval_model,
)
from src.rl.ppo_config import (
    PPOConfig,
    ROLLOUT_TOTAL_BATCH_SIZE,
    create_experiment_layout,
)


try:
    import stable_baselines3  # noqa: F401

    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False

requires_sb3 = pytest.mark.skipif(
    not _SB3_AVAILABLE,
    reason="stable-baselines3 not installed; cloud-final tests skipped.",
)


# -----------------------------------------------------------------------------
# Script module loader (no scripts/__init__.py exists, so go path-based)
# -----------------------------------------------------------------------------


_SCRIPTS_DIR: Path = (
    Path(__file__).resolve().parents[1] / "scripts"
).resolve()


def _load_script_module(script_name: str) -> ModuleType:
    """Import ``scripts/<script_name>.py`` without requiring an __init__.py."""
    script_path = _SCRIPTS_DIR / f"{script_name}.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Cloud-final script not found: {script_path}")
    full_name = f"scripts.{script_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script_1m() -> ModuleType:
    return _load_script_module("train_ppo_cloud_1m")


@pytest.fixture(scope="module")
def script_3m() -> ModuleType:
    return _load_script_module("train_ppo_cloud_3m")


@pytest.fixture(scope="module")
def script_1_5m() -> ModuleType:
    return _load_script_module("run_cloud_ppo_1_5m_no_best_update")


# -----------------------------------------------------------------------------
# Test 1 + 2: effective timestep calculation and overshoot
# -----------------------------------------------------------------------------


def test_compute_overshoot_for_1m_round_to_one_rollout_above_request() -> None:
    overshoot = compute_overshoot_summary(
        requested_total_timesteps=1_000_000,
        rollout_total_batch_size=ROLLOUT_TOTAL_BATCH_SIZE,
    )
    assert overshoot.effective_total_timesteps == 1_007_616
    assert overshoot.requested_total_timesteps == 1_000_000
    assert overshoot.overshoot == 7_616
    assert overshoot.overshoot < ROLLOUT_TOTAL_BATCH_SIZE


def test_compute_overshoot_for_1_5m_exact_rollout_multiple() -> None:
    overshoot = compute_overshoot_summary(
        requested_total_timesteps=1_523_712,
        rollout_total_batch_size=ROLLOUT_TOTAL_BATCH_SIZE,
    )
    assert overshoot.effective_total_timesteps == 1_523_712
    assert overshoot.overshoot == 0


def test_compute_overshoot_for_3m_round_to_one_rollout_above_request() -> None:
    overshoot = compute_overshoot_summary(
        requested_total_timesteps=3_000_000,
        rollout_total_batch_size=ROLLOUT_TOTAL_BATCH_SIZE,
    )
    assert overshoot.effective_total_timesteps == 3_022_848
    assert overshoot.requested_total_timesteps == 3_000_000
    assert overshoot.overshoot == 22_848
    assert overshoot.overshoot < ROLLOUT_TOTAL_BATCH_SIZE


def test_overshoot_is_at_most_one_rollout_batch_for_arbitrary_requests() -> None:
    for requested in (
        ROLLOUT_TOTAL_BATCH_SIZE - 1,
        ROLLOUT_TOTAL_BATCH_SIZE,
        ROLLOUT_TOTAL_BATCH_SIZE + 1,
        100_000,
        1_000_000,
        3_000_000,
        5_000_000,
        10_000_000,
    ):
        overshoot = compute_overshoot_summary(
            requested_total_timesteps=int(requested),
        )
        assert overshoot.overshoot >= 0
        assert overshoot.overshoot < ROLLOUT_TOTAL_BATCH_SIZE
        assert (
            overshoot.effective_total_timesteps % ROLLOUT_TOTAL_BATCH_SIZE == 0
        )
        assert overshoot.effective_total_timesteps >= int(requested)


# -----------------------------------------------------------------------------
# Tests 3-6: spec-level config flags for 1M and 5M
# -----------------------------------------------------------------------------


def test_1m_spec_disables_emergency_stop_and_best_updates(
    script_1m: ModuleType,
) -> None:
    spec: CloudFinalRunSpec = script_1m.CLOUD_FINAL_1M_SPEC
    assert spec.run_mode == "cloud_final_1m"
    assert spec.requested_total_timesteps == 1_000_000
    assert spec.best_checkpoint_updates_enabled is False
    assert spec.include_numerical_emergency_stop is False


def test_3m_spec_enables_emergency_stop_and_best_updates_after_2m(
    script_3m: ModuleType,
) -> None:
    spec: CloudFinalRunSpec = script_3m.CLOUD_FINAL_3M_SPEC
    assert spec.run_mode == "cloud_final_3m"
    assert spec.requested_total_timesteps == 3_000_000
    assert spec.best_checkpoint_updates_enabled is True
    assert spec.min_best_checkpoint_timestep == 2_000_000
    assert spec.include_numerical_emergency_stop is True


def test_both_specs_use_250k_checkpoint_and_validation_freq(
    script_1m: ModuleType, script_3m: ModuleType
) -> None:
    s1: CloudFinalRunSpec = script_1m.CLOUD_FINAL_1M_SPEC
    s3: CloudFinalRunSpec = script_3m.CLOUD_FINAL_3M_SPEC
    assert s1.checkpoint_freq_steps == 250_000
    assert s1.validation_freq_steps == 250_000
    assert s3.checkpoint_freq_steps == 250_000
    assert s3.validation_freq_steps == 250_000
    # And the module-level constants the scripts are built on agree.
    assert CLOUD_FINAL_CHECKPOINT_FREQ_STEPS == 250_000
    assert CLOUD_FINAL_VALIDATION_FREQ_STEPS == 250_000


def test_both_specs_compute_expected_effective_timesteps(
    script_1m: ModuleType, script_3m: ModuleType
) -> None:
    assert script_1m.CLOUD_FINAL_1M_SPEC.effective_total_timesteps == 1_007_616
    assert script_3m.CLOUD_FINAL_3M_SPEC.effective_total_timesteps == 3_022_848


# -----------------------------------------------------------------------------
# resolve_cloud_final_config produces the expected PPOConfig flags
# -----------------------------------------------------------------------------


def _empty_args(**overrides: Any) -> argparse.Namespace:
    """Return an argparse.Namespace with all CLI fields the runner expects.

    These mirror :func:`build_cli_parser`. Tests that only need a subset
    can override individual fields via kwargs.
    """
    defaults: Dict[str, Any] = {
        "experiment_name": None,
        "seed": None,
        "n_envs": None,
        "subproc_start_method": None,
        "device": "cpu",
        "validation_episodes": None,
        "resume_latest": False,
        "resume_best": False,
        "resume_path": None,
        "no_action_logging": False,
        "show_glucose_range_warnings": False,
        "verbose": 1,
        "run_test_eval": None,
        "no_test_eval_fallback_to_final": False,
        "debug_total_timesteps": None,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_resolved_1m_config_disables_emergency_stop(
    tmp_path: Path, script_1m: ModuleType
) -> None:
    spec: CloudFinalRunSpec = script_1m.CLOUD_FINAL_1M_SPEC
    args = _empty_args(experiment_name="test_1m_resolve")
    cfg = resolve_cloud_final_config(spec, args)
    cfg.paths.experiment_output_root = tmp_path
    assert cfg.run_mode == "cloud_final_1m"
    assert cfg.emergency_stop.enabled is False
    assert cfg.validation.best_checkpoint_updates_enabled is False
    assert cfg.checkpoint.checkpoint_freq_steps == 250_000
    assert cfg.validation.validation_freq_steps == 250_000


def test_resolved_3m_config_enables_emergency_stop_and_2m_warmup(
    tmp_path: Path, script_3m: ModuleType
) -> None:
    spec: CloudFinalRunSpec = script_3m.CLOUD_FINAL_3M_SPEC
    args = _empty_args(experiment_name="test_3m_resolve")
    cfg = resolve_cloud_final_config(spec, args)
    cfg.paths.experiment_output_root = tmp_path
    assert cfg.run_mode == "cloud_final_3m"
    assert cfg.emergency_stop.enabled is True
    assert cfg.validation.best_checkpoint_updates_enabled is True
    assert cfg.validation.min_best_checkpoint_timestep == 2_000_000
    assert cfg.effective_min_best_checkpoint_timestep() == 2_000_000
    assert cfg.validation.training_validation_episodes == 50
    assert cfg.checkpoint.checkpoint_freq_steps == 250_000
    assert cfg.validation.validation_freq_steps == 250_000


def test_resolved_1_5m_config_matches_script_spec(
    tmp_path: Path, script_1_5m: ModuleType
) -> None:
    spec: CloudFinalRunSpec = script_1_5m.CLOUD_FINAL_1_5M_SPEC
    args = _empty_args(experiment_name="test_1_5m_resolve")
    cfg = resolve_cloud_final_config(spec, args)
    cfg.paths.experiment_output_root = tmp_path
    assert cfg.run_mode == "cloud_final_1_5m"
    assert cfg.emergency_stop.enabled is True
    assert cfg.validation.best_checkpoint_updates_enabled is False
    assert cfg.validation.training_validation_episodes == 50
    assert cfg.checkpoint.milestone_checkpoint_steps == (
        script_1_5m.CLOUD_FINAL_1_5M_CHECKPOINT_MILESTONES
    )
    assert cfg.validation.milestone_validation_steps == (
        script_1_5m.CLOUD_FINAL_1_5M_VALIDATION_MILESTONES
    )
    assert cfg.progress.long_run_min_interval == 100_000
    assert spec.effective_total_timesteps == 1_523_712
    assert spec.test_eval_model_source == "final"
    assert spec.generate_diagnostic_evaluation_report is True


# -----------------------------------------------------------------------------
# Test 10: TensorBoard log dir is set in the experiment layout
# -----------------------------------------------------------------------------


def test_experiment_layout_exposes_tensorboard_log_dir(tmp_path: Path) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_3m",
        experiment_name="cloud_final_3m_test_layout",
    )
    cfg.paths.experiment_output_root = tmp_path
    layout = create_experiment_layout(
        cfg.paths, experiment_name=cfg.experiment_name
    )
    assert layout.tensorboard_log_dir.is_dir()
    assert (
        layout.tensorboard_log_dir
        == layout.experiment_root / "logs" / "tensorboard"
    )


def test_resolved_config_marks_run_mode_default_for_1m(tmp_path: Path) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_1m",
        experiment_name="cloud_final_1m_default",
        total_timesteps=1_000_000,
    )
    cfg.paths.experiment_output_root = tmp_path
    assert cfg.validation.best_checkpoint_updates_enabled is False
    assert cfg.effective_min_best_checkpoint_timestep() == 500_000


# -----------------------------------------------------------------------------
# Tests 7 + 8: validation gating (before / after 2M for the 3M run)
# -----------------------------------------------------------------------------


class _SingleStepValidationEnv(gym.Env):
    """One-step validation env emitting one fixed in-range glucose reading.

    Each ``reset()`` advances the patient/day pair index so the episode
    metadata threading exercised by :func:`run_validation_episode` matches
    the production env factory contract.
    """

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(672,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.5, 0.20], dtype=np.float32),
            dtype=np.float32,
        )
        self._episode_index: int = -1

    def reset(  # type: ignore[override]
        self, *, seed: int | None = None, options: Any = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._episode_index += 1
        return (
            np.zeros(672, dtype=np.float32),
            {
                "split": "validation",
                "patient_id": f"p{self._episode_index}",
                "day_id": f"d{self._episode_index}",
                "pair_id": f"pair_{self._episode_index}",
            },
        )

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        info: Dict[str, Any] = {
            "glucose_mgdl": 130.0,
            "raw_basal_multiplier": 0.8,
            "raw_micro_bolus_u": 0.0,
            "delivered_basal_multiplier": 0.8,
            "delivered_micro_bolus_u": 0.0,
            "total_insulin_u_this_step": 0.05,
            "basal_units_this_step": 0.03,
            "shield_intervened": False,
            "solver_success": True,
            "reward_breakdown": {
                "glucose_risk_penalty_cost": 0.0,
                "glucose_only_reward": 1.0,
                "hypo_threshold_penalty_cost": 0.0,
                "severe_hypo_penalty_cost": 0.0,
                "hyperglycemia_180_penalty_cost": 0.0,
                "hyperglycemia_250_penalty_cost": 0.0,
                "hyperglycemia_penalty_cost_total": 0.0,
                "insulin_excess_penalty_cost": 0.0,
                "action_change_penalty_cost": 0.0,
                "iob_penalty_cost": 0.0,
                "terminal_penalty": 0.0,
            },
        }
        return (
            np.zeros(672, dtype=np.float32),
            1.0,
            True,
            False,
            info,
        )


class _SaveTrackingModel:
    """Mock SB3 model: ``predict`` + ``save`` + ``num_timesteps``."""

    def __init__(self) -> None:
        self.num_timesteps: int = 0
        self.save_calls: List[str] = []

    def predict(  # noqa: D401 - mirrors SB3 signature
        self, obs: Any, deterministic: bool = True
    ) -> Tuple[np.ndarray, None]:
        return np.array([0.8, 0.0], dtype=np.float32), None

    def save(self, path: str, **kwargs: Any) -> None:
        target = Path(path).with_suffix(".zip")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-zip")
        self.save_calls.append(str(target))


def _build_validation_callback_for(
    *, cfg: PPOConfig, paths: Any, model: Any
) -> Any:
    cb = ValidationCallback(
        cfg,
        paths,
        env_factory=lambda: _SingleStepValidationEnv(),
        n_episodes_override=1,
    )
    cb.model = model  # type: ignore[attr-defined]
    cb._on_training_start()  # type: ignore[attr-defined]
    return cb


@requires_sb3
def test_3m_validation_before_2m_does_not_update_best_validation_model(
    tmp_path: Path,
) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_3m",
        experiment_name="cloud_final_3m_pre_2m",
        total_timesteps=3_000_000,
    )
    cfg.paths.experiment_output_root = tmp_path
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()
    model = _SaveTrackingModel()
    cb = _build_validation_callback_for(cfg=cfg, paths=paths, model=model)

    outcome = cb.run_once(num_timesteps=1_000_000)

    assert outcome.best_checkpoint_updates_enabled is True
    assert outcome.eligible_for_best_checkpoint is False
    assert outcome.is_best_validation_model is False
    assert (
        outcome.best_update_skipped_reason
        == "before min_best_checkpoint_timestep"
    )
    assert not paths.best_model_path.is_file()
    assert not paths.best_metadata_path.is_file()
    history_text = paths.validation_history_path.read_text(encoding="utf-8")
    assert "best_checkpoint_updates_enabled" in history_text.splitlines()[0]
    assert "before min_best_checkpoint_timestep" in history_text


@requires_sb3
def test_3m_validation_after_2m_updates_best_validation_model(
    tmp_path: Path,
) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_3m",
        experiment_name="cloud_final_3m_post_2m",
        total_timesteps=3_000_000,
    )
    cfg.paths.experiment_output_root = tmp_path
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()
    model = _SaveTrackingModel()
    cb = _build_validation_callback_for(cfg=cfg, paths=paths, model=model)

    outcome = cb.run_once(num_timesteps=2_000_000)

    assert outcome.best_checkpoint_updates_enabled is True
    assert outcome.eligible_for_best_checkpoint is True
    assert outcome.is_best_validation_model is True
    assert outcome.best_update_skipped_reason == ""
    assert paths.best_model_path.is_file()
    assert paths.best_metadata_path.is_file()
    payload = json.loads(
        paths.best_metadata_path.read_text(encoding="utf-8")
    )
    assert int(payload["num_timesteps"]) == 2_000_000
    assert payload["eligible_for_best_checkpoint"] is True


@requires_sb3
def test_1m_validation_does_not_update_best_validation_model(
    tmp_path: Path,
) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_1m",
        experiment_name="cloud_final_1m_no_best_update",
        total_timesteps=1_000_000,
    )
    cfg.paths.experiment_output_root = tmp_path
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()
    model = _SaveTrackingModel()
    cb = _build_validation_callback_for(cfg=cfg, paths=paths, model=model)

    outcome = cb.run_once(num_timesteps=1_007_616)

    assert outcome.best_checkpoint_updates_enabled is False
    assert outcome.eligible_for_best_checkpoint is False
    assert outcome.is_best_validation_model is False
    assert (
        outcome.best_update_skipped_reason
        == "best_validation_model updates disabled for this run"
    )
    assert not paths.best_model_path.is_file()
    assert not paths.best_metadata_path.is_file()


def test_1m_spec_post_training_test_eval_defaults(script_1m: ModuleType) -> None:
    spec: CloudFinalRunSpec = script_1m.CLOUD_FINAL_1M_SPEC
    assert spec.auto_run_test_eval is True
    assert spec.test_eval_model_source == "auto"
    assert spec.test_eval_allow_fallback_to_final is True
    assert spec.test_eval_output_subdir == "final_evaluation_1m"


def test_3m_spec_post_training_test_eval_defaults(script_3m: ModuleType) -> None:
    spec: CloudFinalRunSpec = script_3m.CLOUD_FINAL_3M_SPEC
    assert spec.auto_run_test_eval is True
    assert spec.test_eval_model_source == "auto"
    assert spec.test_eval_allow_fallback_to_final is True
    assert spec.test_eval_output_subdir == "final_evaluation_3m"


def test_resolve_post_training_prefers_best_then_final_then_latest(
    tmp_path: Path,
) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_1m",
        experiment_name="resolve_ckpt",
        total_timesteps=100_000,
    )
    cfg.paths.experiment_output_root = tmp_path
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()
    ck = paths.checkpoint_dir
    (ck / "latest_model.zip").write_bytes(b"a")
    path, kind, warns = resolve_post_training_test_eval_model(
        paths,
        allow_fallback_to_final=True,
    )
    assert kind == "latest"
    assert path.name == "latest_model.zip"
    assert warns

    (ck / "final_model.zip").write_bytes(b"b")
    path, kind, warns = resolve_post_training_test_eval_model(
        paths,
        allow_fallback_to_final=True,
    )
    assert kind == "final"
    assert path.name == "final_model.zip"

    (paths.best_model_path).write_bytes(b"c")
    path, kind, warns = resolve_post_training_test_eval_model(
        paths,
        allow_fallback_to_final=True,
    )
    assert kind == "best_validation"
    assert not warns


def test_resolve_post_training_final_prefers_final_over_best(
    tmp_path: Path,
) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_1_5m",
        experiment_name="final_pref",
        total_timesteps=100_000,
    )
    cfg.paths.experiment_output_root = tmp_path
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()
    ck = paths.checkpoint_dir
    (ck / "final_model.zip").write_bytes(b"f")
    (paths.best_model_path).write_bytes(b"b")
    path, kind, warns = resolve_post_training_test_eval_model(
        paths,
        allow_fallback_to_final=True,
        model_source_preference="final",
    )
    assert kind == "final"
    assert path.name == "final_model.zip"
    assert not warns
