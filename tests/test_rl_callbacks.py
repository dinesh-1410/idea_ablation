"""Steps 9 & 10: lightweight tests for checkpointing, validation, progress.

These tests do **not** call ``model.learn()`` or run real episodes. They
verify the helper functions and standalone callback paths used by the
trainer.
"""
from __future__ import annotations

import csv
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
    format_checkpoint_milestone_filename,
    format_checkpoint_step_filename,
    format_emergency_checkpoint_filename,
    format_emergency_metadata_filename,
    is_finite_array,
    prune_numbered_checkpoints,
    remaining_timesteps_for_resume,
    resolve_checkpoint_to_load,
    scan_value_for_naninf,
    write_emergency_metadata,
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


@requires_sb3
def test_cloud_final_3m_training_validation_episode_budget_independent_of_warmup(
    tmp_path: Path,
) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_3m",
        experiment_name="ep_budget",
        total_timesteps=3_000_000,
    )
    cfg.paths.experiment_output_root = tmp_path
    assert cfg.validation.training_validation_episodes == 50
    paths = _checkpoint_paths_for_tmp(tmp_path)
    cb = ValidationCallback(cfg, paths)
    assert cb._resolve_n_episodes(at_timesteps=500_000) == 50
    assert cb._resolve_n_episodes(at_timesteps=2_000_000) == 50


@requires_sb3
def test_cloud_final_3m_validation_n_episodes_overrides_training_cap(
    tmp_path: Path,
) -> None:
    cfg = PPOConfig(
        run_mode="cloud_final_3m",
        experiment_name="n_ep_ovr",
        total_timesteps=3_000_000,
    )
    cfg.paths.experiment_output_root = tmp_path
    cfg.validation.n_episodes = 12
    paths = _checkpoint_paths_for_tmp(tmp_path)
    cb = ValidationCallback(cfg, paths)
    assert cb._resolve_n_episodes(at_timesteps=500_000) == 12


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


def test_validation_score_scales_failure_as_percent_not_fraction() -> None:
    """failure_rate=0.9 must penalise like 90 percentage points, not 0.9."""
    metrics = {
        "mean_TIR_70_180": 100.0,
        "mean_TBR_70": 0.0,
        "mean_TBR_54": 0.0,
        "mean_TAR_250": 0.0,
        "failure_rate": 0.9,
    }
    assert compute_validation_score(metrics) == pytest.approx(10.0)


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
    assert aggregate["failure_count"] == 1
    assert aggregate["failure_rate_percent"] == pytest.approx(50.0)


# -----------------------------------------------------------------------------
# Test 3: checkpoint filename formatting
# -----------------------------------------------------------------------------


def test_format_checkpoint_milestone_filename() -> None:
    assert (
        format_checkpoint_milestone_filename(250_000)
        == "checkpoint_step_0250000.zip"
    )
    assert (
        format_checkpoint_milestone_filename(1_523_712)
        == "checkpoint_step_1523712.zip"
    )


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


def test_remaining_timesteps_prefers_sb3_total_timesteps_target() -> None:
    cfg = PPOConfig(
        total_timesteps=100_000,
        sb3_total_timesteps_target=122_880,
    )
    assert remaining_timesteps_for_resume(cfg, already_trained=0) == 122_880
    assert remaining_timesteps_for_resume(cfg, already_trained=100_000) == 22_880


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
        "min_best_checkpoint_timestep": 30_000,
        "eligible_for_best_checkpoint": 1,
        "is_best_validation_model": 1,
        "best_validation_score_so_far": 52.5,
        "best_validation_model_path": str(tmp_path / "best.zip"),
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
    assert len(lines) == 3
    assert "min_best_checkpoint_timestep" in lines[0]
    assert "is_best_validation_model" in lines[0]
    with history.open("r", encoding="utf-8") as fh:
        parsed = list(csv.DictReader(fh))
    assert parsed[0]["num_timesteps"] == "100000"
    assert parsed[0]["min_best_checkpoint_timestep"] == "30000"
    assert parsed[0]["is_best_validation_model"] == "1"
    assert parsed[1]["num_timesteps"] == "200000"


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
    assert payload["is_best_validation_model"] is True
    assert payload["eligible_for_best_checkpoint"] is True
    assert payload["min_best_checkpoint_timestep"] == 0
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
        gcost = 0.1 if 70.0 <= glucose <= 180.0 else 1.0
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        rb = float(a[0]) if a.size > 0 else 0.8
        rbol = float(a[1]) if a.size > 1 else 0.0
        info: Dict[str, Any] = {
            "glucose_mgdl": glucose,
            "raw_basal_multiplier": rb,
            "raw_micro_bolus_u": rbol,
            "delivered_basal_multiplier": rb,
            "delivered_micro_bolus_u": rbol,
            "total_insulin_u_this_step": 0.05,
            "basal_units_this_step": 0.03,
            "shield_intervened": False,
            "solver_success": True,
            "reward_breakdown": {
                "glucose_risk_penalty_cost": 0.01,
                "glucose_only_reward": -gcost,
                "hypo_threshold_penalty_cost": max(0.0, 70.0 - glucose) / 70.0,
                "severe_hypo_penalty_cost": max(0.0, 54.0 - glucose) / 54.0,
                "hyperglycemia_180_penalty_cost": max(0.0, glucose - 180.0)
                / 180.0,
                "hyperglycemia_250_penalty_cost": max(0.0, glucose - 250.0)
                / 250.0,
                "hyperglycemia_penalty_cost_total": max(0.0, glucose - 180.0)
                / 180.0
                + max(0.0, glucose - 250.0) / 250.0,
                "insulin_excess_penalty_cost": 0.01,
                "action_change_penalty_cost": 0.02,
                "iob_penalty_cost": 0.0,
                "terminal_penalty": 200.0 if terminated and glucose < 40 else 0.0,
            },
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
    assert row["reward_per_step"] == pytest.approx(
        float(row["total_reward"]) / 5.0
    )
    assert row["glucose_only_reward_total"] != pytest.approx(0.0)
    assert row["hypo_threshold_penalty_total"] >= 0.0


def test_run_validation_episode_action_collector_matches_steps() -> None:
    from src.rl.validation import ActionStepCollector, aggregate_action_step_collector

    env = _DummyValidationEnv()
    col = ActionStepCollector()
    metrics = run_validation_episode(
        env, _DummyModel(), episode_index=0, action_collector=col
    )
    agg = aggregate_action_step_collector(col)
    assert int(agg["n_raw_action_steps"]) == int(metrics.episode_length)
    assert agg["fraction_actions_exactly_baseline_or_near_baseline"] == pytest.approx(
        1.0
    )


def test_parse_training_monitor_episodes_reads_r_l_rows(tmp_path: Path) -> None:
    from src.rl.validation import parse_training_monitor_episodes

    csv_path = tmp_path / "monitor_train_rank000.monitor.csv"
    csv_path.write_text(
        "# metadata line\nr,l,t\n10.5,100,0.0\n-3.2,50,1.0\n",
        encoding="utf-8",
    )
    rows = parse_training_monitor_episodes(
        tmp_path, split="train", n_envs=1
    )
    assert len(rows) == 2
    assert rows[0]["episode_total_reward"] == pytest.approx(10.5)
    assert rows[0]["episode_length"] == 100
    assert rows[0]["reward_per_step"] == pytest.approx(0.105)


def test_episode_metrics_handles_zero_step_episode() -> None:
    metrics = EpisodeMetrics()
    row = metrics.to_row()
    assert row["episode_length"] == 0
    # Glucose-derived metrics should be NaN, not crash.
    assert row["mean_glucose"] != row["mean_glucose"]  # NaN check


# -----------------------------------------------------------------------------
# Test 8: no validation-metric-based emergency stop in this step
# -----------------------------------------------------------------------------


def test_callbacks_module_does_not_implement_metric_based_emergency_stop() -> None:
    """Steps 9 / 10 / 11 must not gate training on validation metrics.

    Numerical NaN/Inf emergency-stop is allowed (Step 11), but training
    must never abort because TIR is low / TBR is high / the validation
    score is bad / shield interventions are frequent / the model is
    "not improving". This is a structural guard so a future refactor
    cannot accidentally reintroduce metric-based stopping here.
    """
    from src.rl import callbacks

    src = Path(callbacks.__file__).read_text(encoding="utf-8").lower()
    # Forbidden: any phrasing that would imply stopping training on
    # validation / clinical metrics.
    forbidden_substrings = (
        "stop_on_low_tir",
        "stop_on_high_tbr",
        "stop_on_bad_score",
        "stop_on_validation_score",
        "stop_on_validation_metric",
        "validation_metric_emergency_stop",
        "tir_emergency_stop",
        "tbr_emergency_stop",
        "early stopping",
        "early_stopping_on_validation",
    )
    for needle in forbidden_substrings:
        assert needle not in src, (
            f"src/rl/callbacks.py must not contain {needle!r}; validation "
            "metrics are only for checkpoint selection and reporting."
        )


# -----------------------------------------------------------------------------
# build_training_callbacks composition (SB3-dependent, no learn() call)
# -----------------------------------------------------------------------------


@requires_sb3
def test_build_training_callbacks_composes_all_callbacks(tmp_path: Path) -> None:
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
    # progress + 100k progress + checkpoint + validation + numerical emergency stop
    assert len(inner) == 5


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
    # progress + 100k progress + checkpoint + numerical emergency stop
    assert len(inner) == 4


# -----------------------------------------------------------------------------
# Step 11: numerical (NaN / Inf) emergency-stop callback tests
# -----------------------------------------------------------------------------


def test_format_emergency_checkpoint_filename() -> None:
    assert (
        format_emergency_checkpoint_filename(123_456)
        == "emergency_naninf_step_000123456.zip"
    )
    assert (
        format_emergency_metadata_filename(123_456)
        == "emergency_naninf_step_000123456.json"
    )


def test_format_emergency_filenames_reject_negative() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        format_emergency_checkpoint_filename(-1)
    with pytest.raises(ValueError, match=">= 0"):
        format_emergency_metadata_filename(-1)


def test_is_finite_array_handles_python_scalars_and_arrays() -> None:
    assert is_finite_array(None) is True
    assert is_finite_array(0.0) is True
    assert is_finite_array(float("nan")) is False
    assert is_finite_array(float("inf")) is False
    assert is_finite_array(np.array([1.0, 2.0, 3.0])) is True
    assert is_finite_array(np.array([1.0, np.nan, 3.0])) is False
    assert is_finite_array(np.array([1.0, np.inf, 3.0])) is False
    # Strings and unknown objects: treat as 'not something we can check'.
    assert is_finite_array("hello") is True
    assert is_finite_array({"foo": "bar"}) is True


def test_scan_value_for_naninf_reports_nan_or_inf() -> None:
    assert scan_value_for_naninf(np.array([1.0, 2.0])) is None
    assert scan_value_for_naninf(np.array([np.nan, 2.0])) == "NaN"
    assert scan_value_for_naninf(np.array([np.inf, 2.0])) == "Inf"
    assert scan_value_for_naninf(float("nan")) == "NaN"
    assert scan_value_for_naninf(float("inf")) == "Inf"
    # Disabled flags suppress detection.
    assert (
        scan_value_for_naninf(
            np.array([np.nan, 2.0]), stop_on_nan=False, stop_on_inf=False
        )
        is None
    )
    assert (
        scan_value_for_naninf(np.array([np.nan]), stop_on_nan=False) is None
    )
    assert scan_value_for_naninf(np.array([np.inf]), stop_on_inf=False) is None


def test_write_emergency_metadata_writes_expected_fields(tmp_path: Path) -> None:
    cfg = PPOConfig(total_timesteps=100_000, experiment_name="exp_emergency")
    metadata_path = tmp_path / "emergency_naninf_step_000123456.json"
    written = write_emergency_metadata(
        metadata_path=metadata_path,
        config=cfg,
        num_timesteps=123_456,
        detected_field="info.glucose",
        detected_value_type="NaN",
        env_rank=3,
        patient_id="p7",
        day_id="d4",
        pair_id="pair_07_04",
        episode_index=12,
        timestep_within_episode=87,
        latest_checkpoint_path=tmp_path / "latest_model.zip",
        emergency_checkpoint_path=metadata_path.with_suffix(".zip"),
        elapsed_seconds=42.5,
    )
    assert written.is_file()
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["num_timesteps"] == 123_456
    assert payload["detected_field"] == "info.glucose"
    assert payload["detected_value_type"] == "NaN"
    assert payload["env_rank"] == 3
    assert payload["patient_id"] == "p7"
    assert payload["day_id"] == "d4"
    assert payload["pair_id"] == "pair_07_04"
    assert payload["episode_index"] == 12
    assert payload["timestep_within_episode"] == 87
    assert payload["elapsed_seconds"] == pytest.approx(42.5)
    assert payload["stop_on_nan"] is True
    assert payload["stop_on_inf"] is True
    assert payload["emergency_check_model_params"] is True


# ---- End-to-end callback trip checks (no SB3 BaseCallback dependency) -------
# We exercise the same private hooks SB3 would call on the callback to keep
# these tests fast and deterministic. Each test builds the lazy SB3
# constructor via NumericalEmergencyStopCallback(...) which still requires
# SB3 (BaseCallback subclassing) so we gate them on requires_sb3.


class _FakeModel:
    """Minimal stand-in for an SB3 PPO model.

    Provides the attributes the emergency callback touches:
    ``num_timesteps``, ``policy.named_parameters()``, ``logger``,
    ``save(path)``.
    """

    def __init__(
        self,
        *,
        num_timesteps: int = 1_000,
        nan_param: bool = False,
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        self._save_calls: List[str] = []

        class _Policy:
            def __init__(self, broken: bool) -> None:
                self._broken = broken

            def named_parameters(self) -> List[Tuple[str, Any]]:
                try:
                    import torch
                except ImportError:  # pragma: no cover
                    return []
                weights = torch.zeros(2, 2)
                if self._broken:
                    weights[0, 0] = float("nan")
                return [("policy.fake_layer.weight", weights)]

        class _Logger:
            def __init__(self) -> None:
                self.name_to_value: Dict[str, float] = {}

        self.policy = _Policy(nan_param)
        self.logger = _Logger()

    @property
    def save_calls(self) -> List[str]:
        return list(self._save_calls)

    def save(self, path: str, **_kwargs: Any) -> None:
        # Mimic SB3 save: write a minimal zip-like file.
        target = Path(path).with_suffix(".zip")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-zip")
        self._save_calls.append(str(target))


def _build_emergency_callback(
    tmp_path: Path,
    *,
    cfg: PPOConfig | None = None,
    fake_model: _FakeModel | None = None,
) -> Tuple[Any, _FakeModel, CheckpointPaths]:
    from src.rl.callbacks import NumericalEmergencyStopCallback

    cfg = cfg or PPOConfig(experiment_name="exp_emergency")
    paths = _checkpoint_paths_for_tmp(tmp_path)
    paths.ensure_directories()
    cb = NumericalEmergencyStopCallback(cfg, paths)
    model = fake_model or _FakeModel()
    cb.model = model  # type: ignore[attr-defined]
    cb.locals = {}  # type: ignore[attr-defined]
    cb._on_training_start()  # type: ignore[attr-defined]
    return cb, model, paths


@requires_sb3
def test_emergency_callback_trips_on_nan_reward(tmp_path: Path) -> None:
    cb, model, paths = _build_emergency_callback(tmp_path)
    cb.locals = {  # type: ignore[attr-defined]
        "rewards": np.array([0.5, float("nan")], dtype=np.float64),
        "dones": np.array([False, False]),
        "infos": [{"glucose": 110.0}, {"glucose": 120.0}],
    }
    keep_going = cb._on_step()  # type: ignore[attr-defined]
    assert keep_going is False
    assert cb.triggered is True
    assert cb.trigger_field == "rewards"
    assert cb.trigger_value_type == "NaN"
    assert cb.emergency_checkpoint_path is not None
    assert cb.emergency_checkpoint_path.is_file()
    assert cb.emergency_metadata_path is not None
    payload = json.loads(
        cb.emergency_metadata_path.read_text(encoding="utf-8")
    )
    assert payload["detected_field"] == "rewards"
    assert payload["detected_value_type"] == "NaN"


@requires_sb3
def test_emergency_callback_trips_on_inf_reward(tmp_path: Path) -> None:
    cb, _, _ = _build_emergency_callback(tmp_path)
    cb.locals = {  # type: ignore[attr-defined]
        "rewards": np.array([float("inf"), 0.0], dtype=np.float64),
        "dones": np.array([False, False]),
        "infos": [{}, {}],
    }
    assert cb._on_step() is False  # type: ignore[attr-defined]
    assert cb.triggered is True
    assert cb.trigger_value_type == "Inf"


@requires_sb3
def test_emergency_callback_trips_on_nan_glucose_in_info(tmp_path: Path) -> None:
    cb, _, _ = _build_emergency_callback(tmp_path)
    cb.locals = {  # type: ignore[attr-defined]
        "rewards": np.array([0.0, 0.0], dtype=np.float64),
        "dones": np.array([False, False]),
        "infos": [
            {"glucose": 120.0, "patient_id": "p_ok"},
            {
                "glucose": float("nan"),
                "patient_id": "p_bad",
                "day_id": "d_bad",
                "env_rank": 1,
                "episode_index": 4,
                "timestep": 27,
            },
        ],
    }
    assert cb._on_step() is False  # type: ignore[attr-defined]
    assert cb.trigger_field == "info.glucose"
    assert cb.trigger_value_type == "NaN"
    payload = json.loads(
        cb.emergency_metadata_path.read_text(encoding="utf-8")
    )
    assert payload["env_rank"] == 1
    assert payload["patient_id"] == "p_bad"
    assert payload["day_id"] == "d_bad"
    assert payload["episode_index"] == 4
    assert payload["timestep_within_episode"] == 27


@requires_sb3
def test_emergency_callback_trips_on_inf_iob_in_info(tmp_path: Path) -> None:
    cb, _, _ = _build_emergency_callback(tmp_path)
    cb.locals = {  # type: ignore[attr-defined]
        "rewards": np.array([0.0, 0.0], dtype=np.float64),
        "dones": np.array([False, False]),
        "infos": [
            {"glucose": 110.0, "iob": 1.5},
            {"glucose": 120.0, "iob_u": float("inf")},
        ],
    }
    assert cb._on_step() is False  # type: ignore[attr-defined]
    assert cb.trigger_field == "info.iob_u"
    assert cb.trigger_value_type == "Inf"


@requires_sb3
def test_emergency_callback_trips_on_nan_action(tmp_path: Path) -> None:
    cb, _, _ = _build_emergency_callback(tmp_path)
    cb.locals = {  # type: ignore[attr-defined]
        "actions": np.array(
            [[0.8, 0.0], [float("nan"), 0.0]], dtype=np.float64
        ),
        "rewards": np.array([0.0, 0.0]),
        "dones": np.array([False, False]),
        "infos": [{}, {}],
    }
    assert cb._on_step() is False  # type: ignore[attr-defined]
    assert cb.trigger_field == "actions"
    assert cb.trigger_value_type == "NaN"


@requires_sb3
def test_emergency_callback_does_not_trip_on_finite_step(tmp_path: Path) -> None:
    cb, _, _ = _build_emergency_callback(tmp_path)
    cb.locals = {  # type: ignore[attr-defined]
        "actions": np.array([[0.8, 0.0], [0.9, 0.0]], dtype=np.float64),
        "rewards": np.array([0.5, 0.4], dtype=np.float64),
        "dones": np.array([False, False]),
        "infos": [
            {"glucose": 120.0, "iob": 1.5, "solver_failed": False},
            {"glucose": 130.0, "iob": 1.6, "solver_failed": False},
        ],
    }
    assert cb._on_step() is True  # type: ignore[attr-defined]
    assert cb.triggered is False
    assert cb.emergency_checkpoint_path is None


@requires_sb3
def test_emergency_callback_does_not_trip_on_bad_validation_metrics(
    tmp_path: Path,
) -> None:
    """Validation metrics never trigger numerical emergency stop."""
    cb, _, _ = _build_emergency_callback(tmp_path)
    # Even if we feed catastrophic-looking validation metrics through
    # the callback's external surface, the numerical emergency callback
    # must not abort training.
    cb.locals = {  # type: ignore[attr-defined]
        "rewards": np.array([0.0, 0.0], dtype=np.float64),
        "dones": np.array([False, False]),
        "infos": [
            {
                "glucose": 50.0,  # severely hypoglycemic, but finite
                "iob": 5.0,
                "validation_score": -1000.0,
                "mean_TBR_70": 95.0,
                "mean_TIR_70_180": 5.0,
                "failure_rate": 1.0,
            },
            {
                "glucose": 60.0,
                "iob": 4.5,
                "validation_score": -500.0,
            },
        ],
    }
    assert cb._on_step() is True  # type: ignore[attr-defined]
    assert cb.triggered is False


@requires_sb3
def test_emergency_callback_disabled_does_not_trip(tmp_path: Path) -> None:
    cfg = PPOConfig(experiment_name="exp_emergency_off")
    cfg.emergency_stop.enabled = False
    cb, _, _ = _build_emergency_callback(tmp_path, cfg=cfg)
    cb.locals = {  # type: ignore[attr-defined]
        "rewards": np.array([float("nan"), 0.0], dtype=np.float64),
        "dones": np.array([False, False]),
        "infos": [{}, {}],
    }
    assert cb._on_step() is True  # type: ignore[attr-defined]
    assert cb.triggered is False


@requires_sb3
def test_emergency_callback_writes_metadata_with_emergency_checkpoint(
    tmp_path: Path,
) -> None:
    cb, model, paths = _build_emergency_callback(tmp_path)
    cb.locals = {  # type: ignore[attr-defined]
        "rewards": np.array([float("inf"), 0.0], dtype=np.float64),
        "dones": np.array([False, False]),
        "infos": [{}, {}],
    }
    cb._on_step()  # type: ignore[attr-defined]
    assert cb.emergency_checkpoint_path is not None
    assert cb.emergency_checkpoint_path.parent == paths.checkpoint_dir
    expected_zip = paths.checkpoint_dir / format_emergency_checkpoint_filename(
        int(model.num_timesteps)
    )
    expected_json = paths.checkpoint_dir / format_emergency_metadata_filename(
        int(model.num_timesteps)
    )
    assert expected_zip.is_file()
    assert expected_json.is_file()


# -----------------------------------------------------------------------------
# Step 11: build_training_callbacks composition with emergency stop
# -----------------------------------------------------------------------------


@requires_sb3
def test_build_training_callbacks_includes_emergency_when_enabled(
    tmp_path: Path,
) -> None:
    from src.rl.callbacks import build_training_callbacks

    cfg = PPOConfig(experiment_name="exp_callbacks_emergency_on")
    cfg.paths.experiment_output_root = tmp_path
    cfg.total_timesteps = 100_000
    cb_list = build_training_callbacks(
        cfg,
        total_timesteps=100_000,
        validation_env_factory=lambda: _DummyValidationEnv(),
    )
    inner = list(cb_list.callbacks)
    # progress + 100k progress + checkpoint + validation + emergency = 5
    assert len(inner) == 5


@requires_sb3
def test_build_training_callbacks_excludes_emergency_when_disabled(
    tmp_path: Path,
) -> None:
    from src.rl.callbacks import build_training_callbacks

    cfg = PPOConfig(experiment_name="exp_callbacks_emergency_off")
    cfg.paths.experiment_output_root = tmp_path
    cfg.total_timesteps = 100_000
    cfg.emergency_stop.enabled = False
    cb_list = build_training_callbacks(
        cfg,
        total_timesteps=100_000,
        validation_env_factory=lambda: _DummyValidationEnv(),
    )
    inner = list(cb_list.callbacks)
    # progress + 100k progress + checkpoint + validation
    assert len(inner) == 4


# -----------------------------------------------------------------------------
# Step 11: local_debug smoke target now defaults to 45,000 timesteps
# -----------------------------------------------------------------------------


def test_local_debug_smoke_total_timesteps_is_45_000() -> None:
    cfg = PPOConfig(run_mode="local_debug")
    runtime = cfg.resolved_run_mode()
    assert runtime.smoke_total_timesteps == 45_000
    assert cfg.effective_total_timesteps() == 45_000
