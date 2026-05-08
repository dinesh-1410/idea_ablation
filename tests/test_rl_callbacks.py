"""Steps 9 & 10: lightweight tests for checkpointing, validation, progress.

These tests do **not** call ``model.learn()`` or run real episodes. They
verify the helper functions and standalone callback paths used by the
trainer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces

from src.rl.callbacks import (
    CheckpointPaths,
    ValidationCallback,
    ValidationOutcome,
    format_checkpoint_step_filename,
    prune_numbered_checkpoints,
    remaining_timesteps_for_resume,
    resolve_checkpoint_to_load,
    write_resume_metadata,
    write_validation_history_row,
    write_validation_run_artifacts,
)
from src.rl.ppo_config import (
    PPOConfig,
    compute_validation_score,
    progress_interval_steps_for_total,
)
from src.rl.validation import (
    DEFAULT_PER_EPISODE_FIELDS,
    EpisodeMetrics,
    aggregate_validation_metrics,
    run_validation_episode,
    run_validation_rollout,
)


try:
    import stable_baselines3  # noqa: F401

    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False

requires_sb3 = pytest.mark.skipif(
    not _SB3_AVAILABLE,
    reason="stable-baselines3 not installed; SB3-dependent callback tests skipped.",
)


# -----------------------------------------------------------------------------
# Test 1: progress interval helper
# -----------------------------------------------------------------------------


def test_progress_interval_for_short_run_is_25k() -> None:
    assert progress_interval_steps_for_total(100_000) == 25_000
    assert progress_interval_steps_for_total(200_000) == 25_000
    assert progress_interval_steps_for_total(50_000) == 25_000


def test_progress_interval_for_long_runs_uses_min_interval_or_fraction() -> None:
    assert progress_interval_steps_for_total(5_000_000) == 250_000
    # 10M / 20 = 500_000 > 250_000 floor
    assert progress_interval_steps_for_total(10_000_000) == 500_000
    # 600k > 200k threshold; 600k / 20 = 30k < 250k floor -> 250k
    assert progress_interval_steps_for_total(600_000) == 250_000


def test_progress_interval_rejects_non_positive() -> None:
    with pytest.raises(ValueError, match="total_timesteps"):
        progress_interval_steps_for_total(0)


def test_progress_interval_method_on_config() -> None:
    cfg = PPOConfig()
    assert cfg.resolve_progress_interval(100_000) == 25_000
    assert cfg.resolve_progress_interval(5_000_000) == 250_000


# -----------------------------------------------------------------------------
# Test 2: validation_score on a known metric dict
# -----------------------------------------------------------------------------


def test_validation_score_matches_specification_example() -> None:
    metrics = {
        "mean_TIR_70_180": 65.0,
        "mean_TBR_70": 3.0,
        "mean_TBR_54": 0.5,
        "mean_TAR_250": 8.0,
        "failure_rate": 0.0,
    }
    # 65 - 2*3 - 5*0.5 - 0.5*8 - 1*0 = 52.5
    assert compute_validation_score(metrics) == pytest.approx(52.5)


def test_validation_score_handles_missing_or_nonfinite_metrics() -> None:
    metrics = {
        "mean_TIR_70_180": float("nan"),
        "failure_rate": None,
        # rest missing
    }
    score = compute_validation_score(metrics)
    assert isinstance(score, float)
    assert score == pytest.approx(0.0)


def test_aggregate_drops_nonfinite_episodes() -> None:
    rows = [
        {
            "time_in_range_70_180_percent": 70.0,
            "time_below_70_percent": 1.0,
            "time_below_54_percent": 0.0,
            "time_above_250_percent": 5.0,
            "mean_glucose": 140.0,
            "glucose_cv": 30.0,
            "total_daily_insulin": 40.0,
            "shield_intervention_rate": 0.05,
            "total_reward": 100.0,
            "solver_failure": False,
            "time_in_range_70_250_percent": 90.0,
            "time_above_180_percent": 12.0,
        },
        {
            "time_in_range_70_180_percent": float("nan"),
            "solver_failure": True,
        },
    ]
    aggregate = aggregate_validation_metrics(rows)
    assert aggregate["n_episodes"] == 2
    assert aggregate["mean_TIR_70_180"] == pytest.approx(70.0)
    assert aggregate["failure_rate"] == pytest.approx(0.5)


# -----------------------------------------------------------------------------
# Test 3: checkpoint filename formatting
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "steps,expected",
    [
        (100_000, "checkpoint_step_000100000.zip"),
        (5_000_000, "checkpoint_step_005000000.zip"),
        (1, "checkpoint_step_000000001.zip"),
    ],
)
def test_format_checkpoint_step_filename(steps: int, expected: str) -> None:
    assert format_checkpoint_step_filename(steps) == expected


def test_format_checkpoint_step_filename_rejects_negative() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        format_checkpoint_step_filename(-1)


# -----------------------------------------------------------------------------
# Test 4: retention policy preserves latest + best
# -----------------------------------------------------------------------------


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_prune_numbered_checkpoints_keeps_last_n_only(tmp_path: Path) -> None:
    cdir = tmp_path / "checkpoints"
    files = [
        _touch(cdir / format_checkpoint_step_filename(s))
        for s in (100_000, 200_000, 300_000, 400_000, 500_000, 600_000, 700_000)
    ]
    latest = _touch(cdir / "latest_model.zip")
    best = _touch(cdir / "best_validation_model.zip")

    deleted = prune_numbered_checkpoints(cdir, keep_last_n=3)
    assert len(deleted) == 4
    deleted_names = {p.name for p in deleted}
    assert "checkpoint_step_000100000.zip" in deleted_names
    assert "checkpoint_step_000400000.zip" in deleted_names
    # The newest 3 numbered files survive.
    surviving = sorted(p.name for p in cdir.glob("checkpoint_step_*.zip"))
    assert surviving == [
        "checkpoint_step_000500000.zip",
        "checkpoint_step_000600000.zip",
        "checkpoint_step_000700000.zip",
    ]
    # Latest + best are never touched.
    assert latest.is_file()
    assert best.is_file()


def test_prune_numbered_checkpoints_no_op_when_below_limit(tmp_path: Path) -> None:
    cdir = tmp_path / "checkpoints"
    for s in (100_000, 200_000):
        _touch(cdir / format_checkpoint_step_filename(s))
    deleted = prune_numbered_checkpoints(cdir, keep_last_n=5)
    assert deleted == []


def test_prune_numbered_checkpoints_keep_zero_is_safe(tmp_path: Path) -> None:
    cdir = tmp_path / "checkpoints"
    for s in (100_000, 200_000):
        _touch(cdir / format_checkpoint_step_filename(s))
    # keep_last_n <= 0 should be a no-op (defensive).
    assert prune_numbered_checkpoints(cdir, keep_last_n=0) == []


# -----------------------------------------------------------------------------
# Test 5: resume path resolution
# -----------------------------------------------------------------------------


def _checkpoint_paths_for_tmp(tmp_path: Path) -> CheckpointPaths:
    cdir = tmp_path / "checkpoints"
    vdir = tmp_path / "validation"
    ldir = tmp_path / "logs"
    sdir = tmp_path / "config_snapshots"
    return CheckpointPaths(
        experiment_root=tmp_path,
        checkpoint_dir=cdir,
        validation_dir=vdir,
        logs_dir=ldir,
        config_snapshots_dir=sdir,
        latest_model_path=cdir / "latest_model.zip",
        best_model_path=cdir / "best_validation_model.zip",
        best_metadata_path=cdir / "best_validation_metadata.json",
        resume_metadata_path=cdir / "resume_metadata.json",
        progress_log_path=ldir / "progress.log",
        checkpoint_log_path=ldir / "checkpoint_log.csv",
        validation_history_path=vdir / "validation_history.csv",
        config_snapshot_path=sdir / "ppo_config_snapshot.json",
    )


def test_resolve_resume_returns_none_when_no_flag(tmp_path: Path) -> None:
    cfg = PPOConfig()
    paths = _checkpoint_paths_for_tmp(tmp_path)
    assert resolve_checkpoint_to_load(cfg, paths=paths) is None


def test_resolve_resume_from_latest(tmp_path: Path) -> None:
    cfg = PPOConfig()
    cfg.resume.from_latest = True
    paths = _checkpoint_paths_for_tmp(tmp_path)
    _touch(paths.latest_model_path)
    resolved = resolve_checkpoint_to_load(cfg, paths=paths)
    assert resolved == paths.latest_model_path


def test_resolve_resume_from_best(tmp_path: Path) -> None:
    cfg = PPOConfig()
    cfg.resume.from_best = True
    paths = _checkpoint_paths_for_tmp(tmp_path)
    _touch(paths.best_model_path)
    resolved = resolve_checkpoint_to_load(cfg, paths=paths)
    assert resolved == paths.best_model_path


def test_resolve_resume_explicit_path_takes_priority(tmp_path: Path) -> None:
    cfg = PPOConfig()
    explicit = tmp_path / "explicit.zip"
    _touch(explicit)
    cfg.resume.explicit_path = explicit
    cfg.resume.from_latest = True
    paths = _checkpoint_paths_for_tmp(tmp_path)
    _touch(paths.latest_model_path)
    resolved = resolve_checkpoint_to_load(cfg, paths=paths)
    assert resolved == explicit


def test_resolve_resume_missing_file_raises(tmp_path: Path) -> None:
    cfg = PPOConfig()
    cfg.resume.from_latest = True
    paths = _checkpoint_paths_for_tmp(tmp_path)
    with pytest.raises(FileNotFoundError, match="latest_model.zip"):
        resolve_checkpoint_to_load(cfg, paths=paths)


def test_resolve_resume_legacy_resume_checkpoint_path(tmp_path: Path) -> None:
    explicit = tmp_path / "legacy.zip"
    _touch(explicit)
    cfg = PPOConfig(resume_checkpoint_path=explicit)
    paths = _checkpoint_paths_for_tmp(tmp_path)
    resolved = resolve_checkpoint_to_load(cfg, paths=paths)
    assert resolved == explicit


# -----------------------------------------------------------------------------
# Resume timestep math
# -----------------------------------------------------------------------------


def test_remaining_timesteps_subtracts_already_trained() -> None:
    cfg = PPOConfig(total_timesteps=5_000_000)
    assert (
        remaining_timesteps_for_resume(cfg, already_trained=1_200_000)
        == 3_800_000
    )


def test_remaining_timesteps_clamps_at_zero() -> None:
    cfg = PPOConfig(total_timesteps=100_000)
    assert remaining_timesteps_for_resume(cfg, already_trained=200_000) == 0


def test_remaining_timesteps_uses_run_mode_default_when_unset() -> None:
    cfg = PPOConfig(run_mode="cloud_smoke")
    # cloud_smoke default is 100_000.
    assert remaining_timesteps_for_resume(cfg, already_trained=0) == 100_000


def test_remaining_timesteps_explicit_override() -> None:
    cfg = PPOConfig()
    assert (
        remaining_timesteps_for_resume(
            cfg, already_trained=10_000, requested_total=50_000
        )
        == 40_000
    )


# -----------------------------------------------------------------------------
# Test 6: ValidationCallback best-model selection (without SB3 BaseCallback)
# -----------------------------------------------------------------------------


class _FakeValidationCallback:
    """Standalone implementation of the best-score gating logic.

    Mirrors :class:`ValidationCallback._update_best_if_improved` so the
    selection contract can be verified without SB3 / a real env.
    """

    def __init__(self, mode: str = "max") -> None:
        self.mode = mode
        self.best: float | None = None

    def update(self, score: float) -> bool:
        if self.best is None:
            self.best = float(score)
            return True
        if self.mode == "min":
            if score < self.best:
                self.best = float(score)
                return True
            return False
        if score > self.best:
            self.best = float(score)
            return True
        return False


def test_best_score_improves_then_stagnates_then_improves() -> None:
    cb = _FakeValidationCallback()
    assert cb.update(50.0) is True   # first becomes best
    assert cb.best == 50.0
    assert cb.update(48.0) is False  # worse, ignore
    assert cb.best == 50.0
    assert cb.update(52.5) is True   # new best
    assert cb.best == 52.5
    assert cb.update(52.5) is False  # tied, not strictly better


# -----------------------------------------------------------------------------
# Test 7: validation history row writing
# -----------------------------------------------------------------------------


def test_write_validation_history_row_creates_header_and_appends(
    tmp_path: Path,
) -> None:
    history = tmp_path / "validation_history.csv"
    row1 = {
        "num_timesteps": 100_000,
        "timestamp_utc": "2026-05-08T10:00:00+00:00",
        "validation_score": 52.5,
        "is_best": 1,
        "best_validation_score_so_far": 52.5,
        "best_model_path": str(tmp_path / "best.zip"),
        "mean_TIR_70_180": 65.0,
        "mean_TBR_70": 3.0,
        "mean_TBR_54": 0.5,
        "mean_TAR_250": 8.0,
        "failure_rate": 0.0,
    }
    write_validation_history_row(history, row1)
    assert history.is_file()

    row2 = dict(row1)
    row2["num_timesteps"] = 200_000
    row2["validation_score"] = 55.0
    write_validation_history_row(history, row2)

    text = history.read_text(encoding="utf-8")
    lines = text.strip().splitlines()
    # header + 2 rows
    assert len(lines) == 3
    assert lines[0].startswith("num_timesteps,")
    assert "100000,2026-05-08T10:00:00+00:00,52.5,1," in text
    assert "200000," in text


def test_write_validation_run_artifacts_writes_json_and_csv(tmp_path: Path) -> None:
    rows = [
        {key: 0.0 for key in DEFAULT_PER_EPISODE_FIELDS},
        {key: 1.0 for key in DEFAULT_PER_EPISODE_FIELDS},
    ]
    rows[0]["patient_id"] = "p0"
    rows[1]["patient_id"] = "p1"
    aggregate = {"n_episodes": 2, "mean_TIR_70_180": 70.0, "failure_rate": 0.0}
    artifacts = write_validation_run_artifacts(
        validation_dir=tmp_path,
        num_timesteps=300_000,
        rows=rows,
        aggregate=aggregate,
        score=42.0,
        score_mode="max",
        is_best=True,
        best_score=42.0,
        json_template="validation_step_{steps:09d}.json",
        csv_template="validation_step_{steps:09d}.csv",
    )
    assert artifacts["json"].name == "validation_step_000300000.json"
    assert artifacts["csv"].name == "validation_step_000300000.csv"
    payload = json.loads(artifacts["json"].read_text(encoding="utf-8"))
    assert payload["num_timesteps"] == 300_000
    assert payload["validation_score"] == 42.0
    assert payload["is_best"] is True
    assert payload["aggregate"]["n_episodes"] == 2
    assert len(payload["episodes"]) == 2
    csv_text = artifacts["csv"].read_text(encoding="utf-8")
    assert csv_text.splitlines()[0].startswith("split,patient_id,day_id,")


def test_write_resume_metadata_includes_expected_fields(tmp_path: Path) -> None:
    cfg = PPOConfig(total_timesteps=5_000_000, experiment_name="exp9_smoke")
    paths = _checkpoint_paths_for_tmp(tmp_path)
    written = write_resume_metadata(
        cfg,
        paths=paths,
        num_timesteps=1_200_000,
        checkpoint_path=paths.latest_model_path,
    )
    assert written.is_file()
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["num_timesteps"] == 1_200_000
    assert payload["experiment_name"] == "exp9_smoke"
    assert payload["total_timesteps_target"] == 5_000_000
    assert payload["seed"] == cfg._effective_seed()
    assert "ppo_hyperparameters" in payload
    assert payload["frame_stack_length"] == 48
    assert payload["stacked_obs_dim"] == 672
    assert payload["action_dim"] == 2
    assert payload["action_bounds"]["basal_multiplier_high"] == 1.5


# -----------------------------------------------------------------------------
# Validation rollout end-to-end with a tiny dummy env + dummy model
# -----------------------------------------------------------------------------


class _DummyValidationEnv(gym.Env):
    """Generates deterministic glucose trajectories per pair (no Hovorka)."""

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
        self._episode_index = -1
        self._step = 0
        # Three "patient-days" with very different glucose profiles.
        self._patterns: List[List[float]] = [
            [110.0, 115.0, 120.0, 125.0, 118.0],   # mostly TIR
            [60.0, 62.0, 58.0, 55.0, 50.0],         # mostly TBR (severe)
            [220.0, 240.0, 260.0, 270.0, 280.0],   # mostly TAR
        ]

    def reset(  # type: ignore[override]
        self, *, seed: int | None = None, options: Any = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._episode_index += 1
        self._step = 0
        info: Dict[str, Any] = {
            "split": "validation",
            "patient_id": f"p{self._episode_index}",
            "day_id": f"d{self._episode_index}",
            "pair_id": f"pair_{self._episode_index}",
        }
        return np.zeros(672, dtype=np.float32), info

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        pattern = self._patterns[self._episode_index % len(self._patterns)]
        glucose = pattern[self._step]
        self._step += 1
        terminated = self._step >= len(pattern)
        info: Dict[str, Any] = {
            "glucose_mgdl": glucose,
            "total_insulin_u_this_step": 0.05,
            "shield_intervened": False,
            "solver_success": True,
        }
        reward = 1.0 if 70.0 <= glucose <= 180.0 else -1.0
        return (
            np.zeros(672, dtype=np.float32),
            float(reward),
            bool(terminated),
            False,
            info,
        )


class _DummyModel:
    """``model.predict``-compatible stub that always returns [0.8, 0.0]."""

    def predict(
        self, obs: Any, deterministic: bool = True
    ) -> Tuple[np.ndarray, None]:
        return np.array([0.8, 0.0], dtype=np.float32), None


def test_run_validation_rollout_collects_per_episode_and_aggregate() -> None:
    env = _DummyValidationEnv()
    rows, aggregate = run_validation_rollout(
        lambda: env,
        _DummyModel(),
        n_episodes=3,
        deterministic=True,
    )
    assert len(rows) == 3
    assert aggregate["n_episodes"] == 3
    # First episode is mostly in range.
    assert rows[0]["time_in_range_70_180_percent"] == pytest.approx(100.0)
    # Second is severe TBR throughout (pattern: 60, 62, 58, 55, 50).
    assert rows[1]["time_below_70_percent"] == pytest.approx(100.0)
    # Only the last sample (50.0) is below 54 -> 1/5 = 20%.
    assert rows[1]["time_below_54_percent"] == pytest.approx(20.0)
    # Third is mostly TAR.
    assert rows[2]["time_above_180_percent"] >= 80.0
    # No solver failures from our deterministic dummy env.
    assert aggregate["failure_rate"] == pytest.approx(0.0)


def test_run_validation_episode_metadata_threaded() -> None:
    env = _DummyValidationEnv()
    metrics = run_validation_episode(env, _DummyModel(), episode_index=7)
    row = metrics.to_row()
    assert row["episode_index"] == 7
    assert row["split"] == "validation"
    assert row["patient_id"] == "p0"
    assert row["pair_id"] == "pair_0"
    assert row["episode_length"] == 5


def test_episode_metrics_handles_zero_step_episode() -> None:
    metrics = EpisodeMetrics()
    row = metrics.to_row()
    assert row["episode_length"] == 0
    # Glucose-derived metrics should be NaN, not crash.
    assert row["mean_glucose"] != row["mean_glucose"]  # NaN check


# -----------------------------------------------------------------------------
# Test 8: no validation-metric-based emergency stop in this step
# -----------------------------------------------------------------------------


def test_callbacks_module_does_not_implement_emergency_stop_on_metrics() -> None:
    """Step 9/10 must not gate training on validation metrics.

    NaN/Inf emergency-stop is a separate later step; this test is a
    structural guard so a future refactor doesn't accidentally reintroduce
    metric-based stopping here.
    """
    from src.rl import callbacks

    src = Path(callbacks.__file__).read_text(encoding="utf-8").lower()
    forbidden_substrings = (
        "emergency_stop",
        "early_stop",
        "early stopping",
        "abort training",
        "stop training due to",
    )
    for needle in forbidden_substrings:
        assert needle not in src, (
            f"src/rl/callbacks.py must not contain {needle!r} in Step 9/10"
        )


# -----------------------------------------------------------------------------
# build_training_callbacks composition (SB3-dependent, no learn() call)
# -----------------------------------------------------------------------------


@requires_sb3
def test_build_training_callbacks_composes_three_callbacks(tmp_path: Path) -> None:
    from src.rl.callbacks import build_training_callbacks
    from stable_baselines3.common.callbacks import CallbackList

    cfg = PPOConfig(experiment_name="exp_callbacks_compose")
    cfg.paths.experiment_output_root = tmp_path
    cfg.total_timesteps = 100_000

    cb_list = build_training_callbacks(
        cfg,
        total_timesteps=100_000,
        validation_env_factory=lambda: _DummyValidationEnv(),
    )
    assert isinstance(cb_list, CallbackList)
    inner = list(cb_list.callbacks)
    # progress + checkpoint + validation
    assert len(inner) == 3


@requires_sb3
def test_build_training_callbacks_disables_validation_when_off(
    tmp_path: Path,
) -> None:
    from src.rl.callbacks import build_training_callbacks

    cfg = PPOConfig(experiment_name="exp_callbacks_no_val")
    cfg.paths.experiment_output_root = tmp_path
    cfg.validation.enabled = False
    cfg.total_timesteps = 100_000
    cb_list = build_training_callbacks(
        cfg,
        total_timesteps=100_000,
    )
    inner = list(cb_list.callbacks)
    # progress + checkpoint only
    assert len(inner) == 2
