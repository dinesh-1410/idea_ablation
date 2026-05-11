"""Step 14: shared runner for the final cloud PPO training scripts.

The Step-14 cloud-final scripts (:mod:`scripts.train_ppo_cloud_1m`,
:mod:`scripts.train_ppo_cloud_1_5m`, and :mod:`scripts.train_ppo_cloud_3m`)
each drive a long ``SubprocVecEnv`` PPO run on cloud-style hardware via
:class:`CloudFinalRunSpec`. They differ in ``run_mode``, timestep targets,
``best_validation_model.zip`` policy (including milestone checkpoints on the
1.5M run), emergency-stop defaults, and related flags; see each script's
module docstring for the exact behavior.

This module is *not* part of pytest -- it spawns SubprocVecEnv worker
processes and runs PPO ``learn`` for hours.

Public surface
--------------
- :class:`CloudFinalRunSpec` -- per-script config knobs.
- :func:`build_cli_parser` -- shared :class:`argparse.ArgumentParser`.
- :func:`resolve_cloud_final_config` -- assembles a validated
  :class:`PPOConfig` for the run.
- :func:`run_cloud_final_training` -- the actual driver. Builds the
  vec-env, PPO model, callbacks, calls ``learn``, writes
  ``run_summary.json``, and prints final banners.

The module is also imported (without invoking ``run_cloud_final_training``)
by :mod:`tests.test_rl_cloud_final_scripts` so the lightweight pytest
checks can construct the configs and inspect the resulting flags
without ever running PPO.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import shutil
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.rl.cloud_diagnostics import (
    CloudRunDiagnostics,
    PHASE_CLEANUP,
    PHASE_CONFIG_RESOLUTION,
    PHASE_ENV_CONSTRUCTION,
    PHASE_FINAL_MODEL_SAVE,
    PHASE_FINAL_TEST_EVALUATION,
    PHASE_MODEL_CREATION,
    PHASE_PDF_REPORT_GENERATION,
    PHASE_STARTUP,
    PHASE_TRAINING,
    collect_torch_device_probe,
    cuda_cpu_mismatch_warning_dict,
    default_failure_traceback_path,
    write_failure_traceback_file,
)
from src.rl.callbacks import (
    CheckpointPaths,
    aggregate_glucose_range_stats_from_vec_env,
    build_training_callbacks,
    format_glucose_range_summary_banner,
    remaining_timesteps_for_resume,
    resolve_checkpoint_paths,
    resolve_checkpoint_to_load,
)
from src.rl.ppo_config import (
    PPOConfig,
    ROLLOUT_TOTAL_BATCH_SIZE,
    create_experiment_layout,
    print_resolved_ppo_training_hyperparameters,
    resolve_effective_total_timesteps,
    save_ppo_config_snapshot,
    validate_ppo_config,
)
from src.rl.ppo_trainer import PPOTrainer
from src.rl.vec_env import build_cloud_subproc_vec_env

from src.evaluation.diagnostic_report import (
    generate_diagnostic_evaluation_report,
)
from src.evaluation.final_evaluation import (
    DEFAULT_BASELINE_ACTION,
    DEFAULT_BASELINE_LABEL,
    DEFAULT_N_TEST_EPISODES,
    DEFAULT_PPO_LABEL,
    EvaluationTiming,
    build_evaluation_metadata,
    build_final_test_100_pairs,
    compute_aggregate_deltas,
    compute_aggregate_metrics,
    merge_paired_per_episode_deltas,
    resolve_evaluation_output_paths,
    run_final_evaluation,
    save_aggregate_csv,
    save_aggregate_json,
    save_evaluation_metadata,
    save_final_test_100_pairs_json,
    save_per_episode_csv,
    save_per_step_csv,
    validate_final_test_100_pairs,
)
from src.evaluation.final_report import (
    generate_all_plots,
    generate_markdown_summary,
    generate_pdf_report,
)
from src.rl.env_factory import make_env
from src.rl.validation import FixedActionValidationModel

try:
    from stable_baselines3 import PPO
except ImportError:  # pragma: no cover - optional in some dev envs
    PPO = None  # type: ignore[misc, assignment]

__all__ = [
    "CloudFinalRunSpec",
    "build_cli_parser",
    "compute_overshoot_summary",
    "format_run_complete_banner",
    "format_run_failed_banner",
    "format_startup_summary",
    "format_training_completed_report_failed_banner",
    "main_cloud_script",
    "resolve_cloud_final_config",
    "run_cloud_final_training",
]

logger = logging.getLogger(__name__)

CLOUD_FINAL_CHECKPOINT_FREQ_STEPS: int = 250_000
"""Periodic-checkpoint cadence in env timesteps for both 1M and 3M runs."""

CLOUD_FINAL_VALIDATION_FREQ_STEPS: int = 250_000
"""Validation cadence in env timesteps for both 1M and 3M runs."""

# Hard bound on the rollout-rounding overshoot (one extra rollout batch).
# `resolve_effective_total_timesteps` should never exceed
# ``requested + ROLLOUT_TOTAL_BATCH_SIZE``; we enforce this with a
# ``RuntimeError`` so a config bug surfaces immediately rather than silently
# adding multiple rollouts of overshoot.
MAX_OVERSHOOT_BATCHES: int = 1


# -----------------------------------------------------------------------------
# Per-script run spec
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class CloudFinalRunSpec:
    """Per-script configuration for the Step-14 cloud-final runners.

    ``script_name`` is informational only -- it appears in the run summary
    and the final banner so reviewers can tell which script produced an
    artefact directory.
    """

    script_name: str
    run_mode: str
    requested_total_timesteps: int
    best_checkpoint_updates_enabled: bool
    min_best_checkpoint_timestep: Optional[int]
    include_numerical_emergency_stop: bool
    default_experiment_name_prefix: str
    rollout_total_batch_size: int = ROLLOUT_TOTAL_BATCH_SIZE
    checkpoint_freq_steps: int = CLOUD_FINAL_CHECKPOINT_FREQ_STEPS
    validation_freq_steps: int = CLOUD_FINAL_VALIDATION_FREQ_STEPS
    checkpoint_milestones: Optional[Tuple[int, ...]] = None
    """Optional explicit env-timestep crossings for numbered checkpoints."""
    validation_milestones: Optional[Tuple[int, ...]] = None
    """Optional explicit env-timestep crossings for validation passes."""
    final_model_step_basename: Optional[str] = None
    """When set, ``run_cloud_final_training`` copies ``final_model.zip`` to this name."""
    generate_diagnostic_evaluation_report: bool = False
    """When True, run :func:`generate_diagnostic_evaluation_report` after test eval."""
    # Post-training read-only test-set evaluation (Step 15 + 16).
    auto_run_test_eval: bool = True
    test_eval_model_source: str = "auto"
    """Legacy hint only. Post-training checkpoint selection is always:
    ``best_validation_model.zip`` if present, else ``final_model.zip``, else
    ``latest_model.zip`` (unless ``--no-test-eval-fallback-to-final`` forbids
    falling back when the best checkpoint is missing).
    """
    test_eval_allow_fallback_to_final: bool = True
    """When ``True`` (default), post-training evaluation may use ``final`` /
    ``latest`` if no best-validation checkpoint exists."""
    test_eval_output_subdir: str = "final_evaluation"

    def __post_init__(self) -> None:
        if self.requested_total_timesteps <= 0:
            raise ValueError(
                "requested_total_timesteps must be positive; got "
                f"{self.requested_total_timesteps}."
            )
        if self.run_mode not in (
            "cloud_final_1m",
            "cloud_final_3m",
            "cloud_final_1_5m",
        ):
            raise ValueError(
                "CloudFinalRunSpec.run_mode must be one of "
                "('cloud_final_1m', 'cloud_final_3m', 'cloud_final_1_5m'); got "
                f"{self.run_mode!r}."
            )
        allowed = ("auto", "final", "best_validation")
        if self.test_eval_model_source not in allowed:
            raise ValueError(
                "test_eval_model_source must be one of "
                f"{allowed}; got {self.test_eval_model_source!r}."
            )

    @property
    def effective_total_timesteps(self) -> int:
        return int(
            resolve_effective_total_timesteps(
                int(self.requested_total_timesteps),
                rollout_total_batch_size=int(self.rollout_total_batch_size),
            )
        )


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def build_cli_parser(spec: CloudFinalRunSpec) -> argparse.ArgumentParser:
    """Argparse parser shared by the Step-14 cloud-final training scripts."""
    parser = argparse.ArgumentParser(
        description=(
            f"{spec.script_name}: cloud SubprocVecEnv PPO training "
            f"(run_mode={spec.run_mode}, "
            f"requested_total_timesteps={spec.requested_total_timesteps:,})."
        )
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help=(
            "Optional experiment subdirectory name. Defaults to "
            f"'{spec.default_experiment_name_prefix}_<UTC timestamp>'."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override PPOConfig random seed.",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=None,
        help=(
            "Manual SubprocVecEnv n_envs override (must divide "
            f"{ROLLOUT_TOTAL_BATCH_SIZE}). When omitted the cloud builder "
            "auto-selects the largest valid candidate that fits the "
            "available vCPUs."
        ),
    )
    parser.add_argument(
        "--subproc-start-method",
        choices=("forkserver", "spawn", "fork"),
        default=None,
        help=(
            "Override multiprocessing start method (default: "
            "PPOCloudVecEnvConfig.subproc_start_method = 'forkserver')."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=(
            "Override training device (e.g. 'cpu' or 'cuda'). Defaults to "
            "the auto-detected device on PPOConfig.training_device."
        ),
    )
    parser.add_argument(
        "--validation-episodes",
        type=int,
        default=None,
        help=(
            "Optional override for the number of validation episodes per "
            "validation pass. Default leaves the config value untouched, "
            "which evaluates every patient/day pair in the validation "
            "split."
        ),
    )
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        default=False,
        help="Resume from checkpoints/latest_model.zip in the experiment dir.",
    )
    parser.add_argument(
        "--resume-best",
        action="store_true",
        default=False,
        help="Resume from checkpoints/best_validation_model.zip.",
    )
    parser.add_argument(
        "--resume-path",
        type=str,
        default=None,
        help="Explicit path to a saved SB3 PPO model (.zip) to resume from.",
    )
    parser.add_argument(
        "--no-action-logging",
        action="store_true",
        default=False,
        help="Disable per-rank action/safety logging for this run.",
    )
    parser.add_argument(
        "--show-glucose-range-warnings",
        action="store_true",
        default=False,
        dest="show_glucose_range_warnings",
        help=(
            "Log soft glucose band (40–400 mg/dL) warnings each env step "
            "(very noisy). Default suppresses them for readable cloud logs."
        ),
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        help="SB3 PPO verbose flag (0/1/2).",
    )
    te_group = parser.add_mutually_exclusive_group()
    te_group.add_argument(
        "--run-test-eval",
        dest="run_test_eval",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Force post-training read-only 100 patient-day test evaluation "
            "(overrides the script default)."
        ),
    )
    te_group.add_argument(
        "--skip-test-eval",
        dest="run_test_eval",
        action="store_const",
        const=False,
        default=None,
        help=(
            "Skip post-training test-set evaluation (no final_evaluation_* outputs)."
        ),
    )
    parser.add_argument(
        "--no-test-eval-fallback-to-final",
        action="store_true",
        default=False,
        help=(
            "For long cloud-final (3M) runs that request best_validation_model.zip: do NOT "
            "fall back to final_model.zip if the best-validation checkpoint is "
            "missing."
        ),
    )
    parser.add_argument(
        "--debug-total-timesteps",
        type=int,
        default=None,
        help=(
            "Diagnostic override for the requested training horizon (still "
            "rollout-rounded to SB3 totals). Intended for short cloud-debug "
            "runs without editing the script constant."
        ),
    )
    return parser


# -----------------------------------------------------------------------------
# Config resolution
# -----------------------------------------------------------------------------


def resolve_cloud_dataset_paths_absolute(cfg: PPOConfig) -> None:
    """Resolve project/generated JSON paths to absolute Paths for SubprocVecEnv."""

    def _abs(p: Optional[Path]) -> Optional[Path]:
        if p is None:
            return None
        return Path(p).resolve()

    pc = cfg.paths
    pc.project_root = Path(pc.project_root).resolve()
    pc.generated_dataset_root = Path(pc.generated_dataset_root).resolve()
    pc.experiment_output_root = Path(pc.experiment_output_root).resolve()
    pc.train_patients_path = _abs(pc.train_patients_path)
    pc.validation_patients_path = _abs(pc.validation_patients_path)
    pc.test_patients_path = _abs(pc.test_patients_path)
    pc.train_meal_day_schedule_path = _abs(pc.train_meal_day_schedule_path)
    pc.validation_meal_day_schedule_path = _abs(pc.validation_meal_day_schedule_path)
    pc.test_meal_day_schedule_path = _abs(pc.test_meal_day_schedule_path)
    pc.train_patient_day_pairs_path = _abs(pc.train_patient_day_pairs_path)
    pc.validation_patient_day_pairs_path = _abs(pc.validation_patient_day_pairs_path)
    pc.test_patient_day_pairs_path = _abs(pc.test_patient_day_pairs_path)


def _default_experiment_name(spec: CloudFinalRunSpec) -> str:
    return (
        f"{spec.default_experiment_name_prefix}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )


def resolve_cloud_final_config(
    spec: CloudFinalRunSpec,
    args: argparse.Namespace,
) -> PPOConfig:
    """Build a fully validated :class:`PPOConfig` for ``spec`` + CLI args."""
    cfg = PPOConfig(run_mode=spec.run_mode)  # type: ignore[arg-type]
    cfg.experiment_name = (
        str(args.experiment_name)
        if getattr(args, "experiment_name", None)
        else _default_experiment_name(spec)
    )
    if getattr(args, "seed", None) is not None:
        cfg.seed_override = int(args.seed)
    if getattr(args, "device", None) is not None:
        cfg.training_device = str(args.device)

    requested_ts = int(spec.requested_total_timesteps)
    if getattr(args, "debug_total_timesteps", None) is not None:
        requested_ts = int(args.debug_total_timesteps)
    cfg.total_timesteps = requested_ts

    cfg.checkpoint.checkpoint_freq_steps = int(spec.checkpoint_freq_steps)
    cfg.validation.validation_freq_steps = int(spec.validation_freq_steps)

    cfg.validation.best_checkpoint_updates_enabled = bool(
        spec.best_checkpoint_updates_enabled
    )
    if spec.min_best_checkpoint_timestep is not None:
        cfg.validation.min_best_checkpoint_timestep = int(
            spec.min_best_checkpoint_timestep
        )

    # NumericalEmergencyStopCallback master switch lives on
    # PPOEmergencyStopConfig. We keep its other defaults (NaN/Inf scans,
    # emergency checkpointing, etc.) and only flip the master switch.
    cfg.emergency_stop.enabled = bool(spec.include_numerical_emergency_stop)

    if getattr(args, "validation_episodes", None) is not None:
        cfg.validation.n_episodes = int(args.validation_episodes)
    elif spec.run_mode == "cloud_final_1m":
        cfg.validation.n_episodes = 10

    if getattr(args, "n_envs", None) is not None:
        n_envs_override = int(args.n_envs)
        if n_envs_override <= 0:
            raise ValueError(
                f"--n-envs must be positive; got {n_envs_override}."
            )
        cfg.n_envs_override = n_envs_override
    if getattr(args, "subproc_start_method", None) is not None:
        cfg.cloud_vec_env.subproc_start_method = str(args.subproc_start_method)
    # Cloud-final runs MUST never silently fall back to DummyVecEnv.
    cfg.cloud_vec_env.allow_cloud_dummy_fallback = False

    if getattr(args, "resume_path", None) is not None:
        cfg.resume_checkpoint_path = Path(args.resume_path)
    if getattr(args, "resume_latest", False):
        cfg.resume.from_latest = True
    if getattr(args, "resume_best", False):
        cfg.resume.from_best = True

    if getattr(args, "no_action_logging", False):
        cfg.logging.log_actions = False
    if getattr(args, "show_glucose_range_warnings", False):
        cfg.logging.suppress_glucose_range_warnings = False

    cfg.__post_init__()
    if spec.run_mode in ("cloud_final_1m", "cloud_final_1_5m"):
        cfg.validation.best_checkpoint_updates_enabled = False
    if spec.run_mode == "cloud_final_1_5m":
        cfg.progress.long_run_min_interval = 100_000
    if spec.checkpoint_milestones is not None:
        cfg.checkpoint.milestone_checkpoint_steps = tuple(
            int(x) for x in spec.checkpoint_milestones
        )
    if spec.validation_milestones is not None:
        cfg.validation.milestone_validation_steps = tuple(
            int(x) for x in spec.validation_milestones
        )
    validate_ppo_config(cfg)
    resolve_cloud_dataset_paths_absolute(cfg)
    return cfg


# -----------------------------------------------------------------------------
# Overshoot helper
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class OvershootSummary:
    requested_total_timesteps: int
    effective_total_timesteps: int
    rollout_total_batch_size: int
    overshoot: int
    overshoot_percent: float


def compute_overshoot_summary(
    *,
    requested_total_timesteps: int,
    rollout_total_batch_size: int = ROLLOUT_TOTAL_BATCH_SIZE,
) -> OvershootSummary:
    """Resolve the rollout-rounded total timesteps and report the overshoot.

    Raises
    ------
    RuntimeError
        When the resolved effective total timesteps exceeds
        ``requested + rollout_total_batch_size`` (which would mean the
        rollout-rounding helper produced more than one extra batch).
    """
    eff = int(
        resolve_effective_total_timesteps(
            int(requested_total_timesteps),
            rollout_total_batch_size=int(rollout_total_batch_size),
        )
    )
    overshoot = int(eff) - int(requested_total_timesteps)
    upper = int(requested_total_timesteps) + (
        int(rollout_total_batch_size) * MAX_OVERSHOOT_BATCHES
    )
    if eff > upper:
        raise RuntimeError(
            "resolve_effective_total_timesteps overshoot exceeded one "
            "rollout batch: "
            f"effective={eff:,} > requested={requested_total_timesteps:,} "
            f"+ {MAX_OVERSHOOT_BATCHES} x "
            f"rollout_batch={rollout_total_batch_size:,}"
        )
    pct = 0.0
    if int(requested_total_timesteps) > 0:
        pct = 100.0 * float(overshoot) / float(requested_total_timesteps)
    return OvershootSummary(
        requested_total_timesteps=int(requested_total_timesteps),
        effective_total_timesteps=int(eff),
        rollout_total_batch_size=int(rollout_total_batch_size),
        overshoot=int(overshoot),
        overshoot_percent=float(pct),
    )


# -----------------------------------------------------------------------------
# Banners
# -----------------------------------------------------------------------------


def _format_elapsed(seconds: float) -> str:
    if not (seconds == seconds) or seconds < 0:
        return "00:00:00"
    seconds_int = int(seconds)
    h, rem = divmod(seconds_int, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_startup_summary(
    *,
    spec: CloudFinalRunSpec,
    cfg: PPOConfig,
    overshoot: OvershootSummary,
    plan: Any,
    paths: CheckpointPaths,
    tensorboard_log_dir: Path,
) -> str:
    lines = [
        "[STARTUP]",
        f"requested_timesteps = {overshoot.requested_total_timesteps:,}",
        f"effective_timesteps = {overshoot.effective_total_timesteps:,}",
        f"Script: {spec.script_name}",
        f"Run mode: {cfg.run_mode}",
        f"Requested timesteps: {overshoot.requested_total_timesteps:,}",
        f"Effective SB3 timesteps: {overshoot.effective_total_timesteps:,}",
        f"Rollout batch size: {overshoot.rollout_total_batch_size:,}",
        f"Overshoot: {overshoot.overshoot:,}",
        f"Overshoot percent: {overshoot.overshoot_percent:.4f}%",
    ]
    if plan is not None:
        lines.extend(
            [
                f"Available vCPUs: {int(getattr(plan, 'available_cpus', 0))}",
                f"Usable workers: {int(getattr(plan, 'usable_workers', 0))}",
                f"n_envs: {int(getattr(plan, 'n_envs', 0))}",
                f"n_steps: {int(getattr(plan, 'n_steps', 0))}",
                f"Subproc start method: "
                f"{getattr(plan, 'subproc_start_method', 'unknown')}",
            ]
        )
    lines.extend(
        [
            f"Device: {cfg.training_device}",
            f"Checkpoint frequency: {spec.checkpoint_freq_steps:,} steps",
            f"Validation frequency: {spec.validation_freq_steps:,} steps",
            "Best checkpoint updates enabled: "
            f"{'YES' if cfg.validation.best_checkpoint_updates_enabled else 'NO'}",
            "Min best checkpoint timestep: "
            f"{cfg.effective_min_best_checkpoint_timestep():,}",
            "NumericalEmergencyStopCallback: "
            f"{'ENABLED' if cfg.emergency_stop.enabled else 'DISABLED'}",
            f"TensorBoard log dir: {tensorboard_log_dir}",
            f"Experiment dir: {paths.experiment_root}",
        ]
    )
    return "\n".join(lines)


def format_run_complete_banner(
    *,
    spec: CloudFinalRunSpec,
    cfg: PPOConfig,
    overshoot: OvershootSummary,
    completed_total: int,
    elapsed_seconds: float,
    plan: Any,
    paths: CheckpointPaths,
    tensorboard_log_dir: Path,
    final_model_path: Optional[Path],
    latest_model_path: Optional[Path],
    best_model_path: Optional[Path],
    best_validation_score: Optional[float],
    test_eval_status: Optional[str] = None,
    test_eval_pdf_path: Optional[Path] = None,
    extra_completion_summary: Optional[Sequence[str]] = None,
) -> str:
    speed = (
        float(completed_total) / float(elapsed_seconds)
        if elapsed_seconds > 0
        else float("nan")
    )
    speed_str = (
        f"{speed:.1f}" if math.isfinite(speed) else "n/a"
    )
    best_score_str = (
        f"{best_validation_score:.3f}"
        if best_validation_score is not None
        and math.isfinite(float(best_validation_score))
        else "n/a"
    )
    lines = [
        "[RUN COMPLETE]",
        f"Script: {spec.script_name}",
        f"Run mode: {cfg.run_mode}",
        f"Requested timesteps: {overshoot.requested_total_timesteps:,}",
        f"Effective timesteps: {overshoot.effective_total_timesteps:,}",
        f"Completed timesteps: {int(completed_total):,}",
        f"Overshoot: {overshoot.overshoot:,}",
        f"Elapsed time: {_format_elapsed(float(elapsed_seconds))}",
        f"Average speed: {speed_str} steps/sec",
    ]
    if plan is not None:
        lines.extend(
            [
                f"Available vCPUs: {int(getattr(plan, 'available_cpus', 0))}",
                f"Usable workers: {int(getattr(plan, 'usable_workers', 0))}",
                f"n_envs: {int(getattr(plan, 'n_envs', 0))}",
                f"n_steps: {int(getattr(plan, 'n_steps', 0))}",
            ]
        )
    lines.extend(
        [
            f"Device: {cfg.training_device}",
            "Best checkpoint updates enabled: "
            f"{'YES' if cfg.validation.best_checkpoint_updates_enabled else 'NO'}",
            "Min best checkpoint timestep: "
            f"{cfg.effective_min_best_checkpoint_timestep():,}",
            f"Latest checkpoint: {latest_model_path}",
            f"Final model: {final_model_path}",
            f"Best validation checkpoint: {best_model_path}",
            f"Best validation score: {best_score_str}",
            f"TensorBoard log dir: {tensorboard_log_dir}",
        ]
    )
    if test_eval_status is not None:
        lines.append(f"Final test evaluation: {test_eval_status}")
        pdf_disp = (
            str(test_eval_pdf_path) if test_eval_pdf_path is not None else "n/a"
        )
        lines.append(f"PDF report: {pdf_disp}")
    if extra_completion_summary:
        lines.append("")
        lines.extend(list(extra_completion_summary))
    return "\n".join(lines)


def format_training_completed_report_failed_banner(
    *,
    experiment_root: Path,
    final_model_path: Optional[Path],
    recovery_script: str = "scripts/recover_cloud_final_test_evaluation.py",
    traceback_path: Optional[Path] = None,
    detail: Optional[str] = None,
) -> str:
    """Banner when PPO training finished and checkpoints exist but reporting failed."""
    exp = Path(experiment_root).resolve()
    ckpt_dir = exp / "checkpoints"
    ckpt_lines: List[str] = []
    for name in (
        "final_model_step_1523712.zip",
        "final_model.zip",
        "latest_model.zip",
    ):
        p = ckpt_dir / name
        if p.is_file():
            ckpt_lines.append(f"  found: {p}")
    if not ckpt_lines:
        ckpt_lines.append(f"  (no common checkpoint names under {ckpt_dir})")
    if final_model_path and Path(final_model_path).is_file():
        ckpt_lines.insert(0, f"  final_model_path: {Path(final_model_path).resolve()}")

    tb_disp = str(traceback_path) if traceback_path is not None else "n/a"
    det = detail.strip() if detail else ""
    lines = [
        "",
        "=" * 72,
        "TRAINING COMPLETED, REPORT GENERATION FAILED",
        "=" * 72,
        "Model weights were saved before this failure; you do not need to retrain.",
        f"Experiment directory:\n  {exp}",
        "",
        "Checkpoint files (verify on disk):",
        *ckpt_lines,
        "",
        f"Traceback file: {tb_disp}",
        "",
        "Evaluation-only recovery (100 test days, PPO vs baseline, full report):",
        f'  python {recovery_script} --experiment-dir "{exp}"',
        "",
        "Or call evaluate_ppo_test_100.py directly with --model-path pointing at",
        "your saved checkpoint under checkpoints/.",
        "=" * 72,
    ]
    if det:
        lines.insert(4, f"Detail: {det}")
    return "\n".join(lines)


def format_run_failed_banner(
    *,
    spec: CloudFinalRunSpec,
    run_mode: str,
    failed_at_timestep: Optional[int],
    elapsed_seconds: float,
    error_message: str,
    error_type: Optional[str] = None,
    current_phase: Optional[str] = None,
    traceback_path: Optional[Path] = None,
) -> str:
    tb_disp = str(traceback_path) if traceback_path is not None else "n/a"
    phase_disp = current_phase if current_phase is not None else "unknown"
    type_disp = error_type if error_type is not None else "unknown"
    return "\n".join(
        [
            "[RUN FAILED]",
            f"Script: {spec.script_name}",
            f"Run mode: {run_mode}",
            f"Current phase: {phase_disp}",
            "Failed at timestep: "
            f"{failed_at_timestep if failed_at_timestep is not None else 'unknown'}",
            f"Elapsed time before failure: "
            f"{_format_elapsed(float(elapsed_seconds))}",
            f"Error type: {type_disp}",
            f"Error message: {error_message}",
            f"Traceback saved to: {tb_disp}",
        ]
    )


# -----------------------------------------------------------------------------
# Run summary
# -----------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, out)
    return out


def _read_best_validation_metadata(
    paths: CheckpointPaths,
) -> Tuple[Optional[Path], Optional[float]]:
    """Return the on-disk best checkpoint path and its score (if any)."""
    best_path: Optional[Path] = (
        paths.best_model_path if paths.best_model_path.is_file() else None
    )
    best_score: Optional[float] = None
    if paths.best_metadata_path.is_file():
        try:
            payload = json.loads(
                paths.best_metadata_path.read_text(encoding="utf-8")
            )
            score = payload.get("best_validation_score_so_far")
            if score is None:
                score = payload.get("validation_score")
            if score is not None:
                best_score = float(score)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            best_score = None
    return best_path, best_score


def _read_last_validation_from_history(
    paths: CheckpointPaths,
) -> Tuple[Optional[float], Optional[int]]:
    """Last row of ``validation_history.csv`` score and timestep (if any)."""
    hist = paths.validation_history_path
    if not hist.is_file():
        return None, None
    last_score: Optional[float] = None
    last_ts: Optional[int] = None
    try:
        with hist.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ts_raw = row.get("num_timesteps")
                if ts_raw is not None and str(ts_raw).strip() != "":
                    try:
                        last_ts = int(float(ts_raw))
                    except (TypeError, ValueError):
                        pass
                sc_raw = row.get("validation_score")
                if sc_raw is not None and str(sc_raw).strip() != "":
                    try:
                        last_score = float(sc_raw)
                    except (TypeError, ValueError):
                        pass
    except OSError:
        return None, None
    return last_score, last_ts


def build_run_summary(
    *,
    spec: CloudFinalRunSpec,
    cfg: PPOConfig,
    paths: CheckpointPaths,
    overshoot: OvershootSummary,
    plan: Any,
    completed_total: int,
    elapsed_seconds: float,
    start_iso: str,
    end_iso: Optional[str],
    final_model_path: Optional[Path],
    latest_model_path: Optional[Path],
    best_model_path: Optional[Path],
    best_validation_score: Optional[float],
    tensorboard_log_dir: Path,
    emergency_triggered: bool,
    emergency_reason: Optional[Dict[str, Any]] = None,
    failed: bool = False,
    failure_message: Optional[str] = None,
    failure_at_step: Optional[int] = None,
    diagnostics_summary: Optional[Dict[str, Any]] = None,
    device_probe: Optional[Dict[str, Any]] = None,
    training_status: str = "UNKNOWN",
    test_eval_status: str = "UNKNOWN",
    pdf_status: str = "UNKNOWN",
    failure_phase: Optional[str] = None,
    actual_vec_env_class: Optional[str] = None,
    fallback_to_dummy_vec_env: bool = False,
    traceback_path: Optional[str] = None,
    validation_n_episodes_effective: Optional[int] = None,
    glucose_range_summary: Optional[Dict[str, int]] = None,
    test_eval_checkpoint_type: Optional[str] = None,
    test_eval_checkpoint_path: Optional[str] = None,
    last_validation_score: Optional[float] = None,
    last_validation_timestep: Optional[int] = None,
    pdf_report_saved_path: Optional[str] = None,
    report_generation_error: Optional[str] = None,
    metadata_report_status: str = "UNKNOWN",
    metadata_report_error: Optional[str] = None,
) -> Dict[str, Any]:
    avg_speed = (
        float(completed_total) / float(elapsed_seconds)
        if elapsed_seconds > 0
        else None
    )
    payload: Dict[str, Any] = {
        "script": spec.script_name,
        "run_mode": cfg.run_mode,
        "experiment_name": cfg.experiment_name,
        "experiment_dir": str(paths.experiment_root),
        "checkpoint_dir": str(paths.checkpoint_dir),
        "validation_dir": str(paths.validation_dir),
        "tensorboard_log_dir": str(tensorboard_log_dir),
        "requested_total_timesteps": int(overshoot.requested_total_timesteps),
        "effective_total_timesteps": int(overshoot.effective_total_timesteps),
        "rollout_total_batch_size": int(overshoot.rollout_total_batch_size),
        "overshoot": int(overshoot.overshoot),
        "overshoot_percent": float(overshoot.overshoot_percent),
        "completed_total_timesteps": int(completed_total),
        "checkpoint_freq_steps": int(spec.checkpoint_freq_steps),
        "validation_freq_steps": int(spec.validation_freq_steps),
        "best_checkpoint_updates_enabled": bool(
            cfg.validation.best_checkpoint_updates_enabled
        ),
        "min_best_checkpoint_timestep": int(
            cfg.effective_min_best_checkpoint_timestep()
        ),
        "numerical_emergency_stop_enabled": bool(
            cfg.emergency_stop.enabled
        ),
        "emergency_stop_triggered": bool(emergency_triggered),
        "emergency_stop_reason": emergency_reason,
        "device": str(cfg.training_device),
        "seed": int(cfg._effective_seed()),
        "available_vcpus": (
            int(getattr(plan, "available_cpus", 0)) if plan is not None else None
        ),
        "usable_workers": (
            int(getattr(plan, "usable_workers", 0)) if plan is not None else None
        ),
        "n_envs": (
            int(getattr(plan, "n_envs", 0)) if plan is not None else None
        ),
        "n_steps": (
            int(getattr(plan, "n_steps", 0)) if plan is not None else None
        ),
        "subproc_start_method": (
            str(getattr(plan, "subproc_start_method", ""))
            if plan is not None
            else None
        ),
        "vec_env_type": str(actual_vec_env_class or "SubprocVecEnv"),
        "actual_vec_env_class": actual_vec_env_class,
        "fallback_to_dummy_vec_env": bool(fallback_to_dummy_vec_env),
        "training_status": str(training_status),
        "test_eval_status": str(test_eval_status),
        "pdf_status": str(pdf_status),
        "metadata_report_status": str(metadata_report_status),
        "failure_phase": failure_phase,
        "device_probe": device_probe,
        "traceback_path": traceback_path,
        "validation_n_episodes_effective": validation_n_episodes_effective,
        "elapsed_seconds": float(elapsed_seconds),
        "elapsed_hhmmss": _format_elapsed(float(elapsed_seconds)),
        "average_steps_per_second": avg_speed,
        "run_start_iso": str(start_iso),
        "run_end_iso": end_iso,
        "latest_checkpoint_path": (
            None if latest_model_path is None else str(latest_model_path)
        ),
        "final_model_path": (
            None if final_model_path is None else str(final_model_path)
        ),
        "best_validation_checkpoint_path": (
            None if best_model_path is None else str(best_model_path)
        ),
        "best_validation_score": (
            float(best_validation_score)
            if best_validation_score is not None
            else None
        ),
        "last_validation_score": (
            float(last_validation_score)
            if last_validation_score is not None
            else None
        ),
        "last_validation_timestep": (
            int(last_validation_timestep)
            if last_validation_timestep is not None
            else None
        ),
        "training_completed": str(training_status) == "COMPLETE",
        "latest_checkpoint_exists": bool(
            latest_model_path is not None and Path(latest_model_path).is_file()
        ),
        "final_model_exists": bool(
            final_model_path is not None and Path(final_model_path).is_file()
        ),
        "best_validation_checkpoint_exists": bool(
            best_model_path is not None and Path(best_model_path).is_file()
        ),
        "test_evaluation_checkpoint_used": (
            str(test_eval_checkpoint_type)
            if test_eval_checkpoint_type is not None
            else "none"
        ),
        "test_eval_checkpoint_path": test_eval_checkpoint_path,
        "test_evaluation_checkpoint_path": test_eval_checkpoint_path,
        "pdf_report_generation": str(pdf_status),
        "pdf_report_path": pdf_report_saved_path,
        "report_generation_error": report_generation_error,
        "metadata_report_error": metadata_report_error,
        "failed": bool(failed),
        "failure_message": failure_message,
        "failure_at_timestep": failure_at_step,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if glucose_range_summary is not None:
        payload["glucose_below_40_count"] = int(
            glucose_range_summary.get("glucose_below_40_count", 0)
        )
        payload["glucose_above_400_count"] = int(
            glucose_range_summary.get("glucose_above_400_count", 0)
        )
        payload["glucose_range_warning_suppressed_count"] = int(
            glucose_range_summary.get(
                "glucose_range_warning_suppressed_count", 0
            )
        )
    if diagnostics_summary:
        payload["diagnostics_timing"] = diagnostics_summary
    return payload


def save_run_summary(payload: Dict[str, Any], experiment_root: Path) -> Path:
    """Write ``run_summary.json`` to the experiment root."""
    return _atomic_write_json(
        Path(experiment_root) / "run_summary.json", payload
    )


def resolve_post_training_test_eval_model(
    paths: CheckpointPaths,
    *,
    allow_fallback_to_final: bool,
    model_source_preference: str = "auto",
) -> Tuple[Path, str, List[str]]:
    """Pick the checkpoint for post-training test evaluation (1M and 3M).

    Returns ``(path, model_source, warning_lines)`` where ``model_source`` is
    ``best_validation``, ``final``, or ``latest``.

    Resolution when ``model_source_preference`` is ``"auto"`` (default):

    1. ``checkpoints/best_validation_model.zip`` if it exists.
    2. Else ``final_model.zip`` if fallback is allowed and the file exists.
    3. Else ``latest_model.zip`` if fallback is allowed and the file exists.
    4. Else raise :class:`FileNotFoundError` with a clear message.

    When ``model_source_preference`` is ``"final"``, only ``final_model.zip``
    (then ``latest_model.zip``) are considered — **never** the best-validation
    checkpoint — so test evaluation always reflects the training endpoint model.

    When ``model_source_preference`` is ``"best_validation"`` and the best checkpoint
    is missing, behaviour matches ``"auto"`` if fallback is allowed.

    When ``allow_fallback_to_final`` is ``False`` for modes that require best,
    a :class:`FileNotFoundError` is raised.
    """
    final_z = paths.checkpoint_dir / "final_model.zip"
    latest_z = paths.checkpoint_dir / "latest_model.zip"
    best_z = paths.best_model_path
    warnings: List[str] = []

    def _warn(msg: str) -> None:
        print(msg, flush=True)
        logger.warning("%s", msg.replace("\n", " | "))
        warnings.append(msg)

    pref = str(model_source_preference or "auto").strip().lower()
    if pref not in ("auto", "final", "best_validation"):
        raise ValueError(
            f"model_source_preference must be 'auto', 'final', or "
            f"'best_validation'; got {model_source_preference!r}."
        )

    if pref == "final":
        if final_z.is_file():
            return final_z, "final", warnings
        if latest_z.is_file():
            _warn(
                "[TEST EVAL] Using latest_model.zip because final_model.zip "
                "was not found (preference=final)."
            )
            return latest_z, "latest", warnings
        raise FileNotFoundError(
            "Post-training test evaluation requested final_model.zip "
            f"(preference=final), but neither {final_z.name} nor "
            f"{latest_z.name} was found."
        )

    if pref == "best_validation" and best_z.is_file():
        return best_z, "best_validation", warnings

    if pref == "auto" and best_z.is_file():
        return best_z, "best_validation", warnings

    if not allow_fallback_to_final:
        raise FileNotFoundError(
            "No model checkpoint found for post-training test evaluation "
            f"({best_z.name} is missing and fallback is disabled via "
            "--no-test-eval-fallback-to-final)."
        )

    if final_z.is_file():
        _warn(
            "[TEST EVAL] Using final_model.zip because "
            "best_validation_model.zip was not found."
        )
        return final_z, "final", warnings

    if latest_z.is_file():
        _warn(
            "[TEST EVAL] Using latest_model.zip because "
            "best_validation_model.zip and final_model.zip were not found."
        )
        return latest_z, "latest", warnings

    raise FileNotFoundError(
        "No model checkpoint found for post-training test evaluation "
        f"(tried {best_z.name}, {final_z.name}, {latest_z.name})."
    )


def run_post_training_test_evaluation(
    *,
    spec: CloudFinalRunSpec,
    cfg: PPOConfig,
    paths: CheckpointPaths,
    args: Any,
    run_test_eval: bool,
    device_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the Step-15 read-only 100 patient-day suite under the experiment root.

    Returns ``{status, pdf_path, output_dir, error, warnings}``.
    """
    out: Dict[str, Any] = {
        "status": "SKIPPED",
        "pdf_path": None,
        "output_dir": None,
        "error": None,
        "warnings": [],
        "checkpoint_type": None,
        "checkpoint_path": None,
        "pdf_report_status": None,
        "evaluation_status": None,
        "pdf_report_error": None,
        "metadata_report_status": None,
        "metadata_report_error": None,
    }
    if not run_test_eval:
        out["pdf_report_status"] = "SKIPPED"
        out["evaluation_status"] = "SKIPPED"
        out["metadata_report_status"] = "SKIPPED"
        return out

    allow_fb = bool(spec.test_eval_allow_fallback_to_final) and not bool(
        getattr(args, "no_test_eval_fallback_to_final", False)
    )
    try:
        model_path, model_source, warns = resolve_post_training_test_eval_model(
            paths,
            allow_fallback_to_final=allow_fb,
            model_source_preference=str(spec.test_eval_model_source),
        )
        out["warnings"] = list(warns)
        out["checkpoint_type"] = str(model_source)
        out["checkpoint_path"] = str(model_path)

        eval_root = paths.experiment_root / str(spec.test_eval_output_subdir)
        out_paths = resolve_evaluation_output_paths(eval_root)
        out_paths.ensure_directories()

        pairs = build_final_test_100_pairs(cfg)
        validate_final_test_100_pairs(pairs)
        save_final_test_100_pairs_json(pairs, out_paths.pairs_json)

        split = str(cfg.observation.split_test or "test")

        def fresh_env() -> Any:
            return make_env(
                cfg,
                split=split,
                rank=0,
                n_envs=1,
                seed=int(cfg._effective_seed()),
                use_frame_stack=True,
                use_action_logging=False,
                log_dir=None,
                pair_list_override=pairs,
            )()

        probe = fresh_env()
        try:
            import numpy as np

            obs_space = getattr(probe, "observation_space", None)
            act_space = getattr(probe, "action_space", None)
            if obs_space is None or act_space is None:
                raise ValueError("Test env is missing observation_space / action_space.")
            obs_shape = tuple(obs_space.shape or ())
            obs_dim = int(cfg.observation.stacked_obs_dim)
            if obs_shape != (obs_dim,):
                raise ValueError(
                    f"observation shape {obs_shape} != expected ({obs_dim},)."
                )
            low = np.asarray(act_space.low, dtype=np.float64).reshape(-1)
            high = np.asarray(act_space.high, dtype=np.float64).reshape(-1)
            bounds = {
                "basal_multiplier_low": float(low[0]),
                "basal_multiplier_high": float(high[0]),
                "micro_bolus_low": float(low[1]),
                "micro_bolus_high": float(high[1]),
            }
        finally:
            try:
                probe.close()
            except Exception:
                pass

        if PPO is None:
            raise RuntimeError("stable-baselines3 is required for test evaluation.")
        assert model_path is not None  # noqa: S101
        assert model_source in {  # noqa: S101
            "best_validation",
            "final",
            "latest",
        }
        device = str(device_override or cfg.training_device)
        ppo_model = PPO.load(str(model_path), device=device)

        timing = EvaluationTiming()
        ppo_steps, ppo_eps = run_final_evaluation(
            controller=DEFAULT_PPO_LABEL,
            model=ppo_model,
            env_factory=fresh_env,
            n_episodes=int(DEFAULT_N_TEST_EPISODES),
            deterministic=True,
        )
        base_steps, base_eps = run_final_evaluation(
            controller=DEFAULT_BASELINE_LABEL,
            model=FixedActionValidationModel(list(DEFAULT_BASELINE_ACTION)),
            env_factory=fresh_env,
            n_episodes=int(DEFAULT_N_TEST_EPISODES),
            deterministic=True,
        )
        timing.stop()

        best_validation_checkpoint_path_meta, best_score_from_metadata = (
            _read_best_validation_metadata(paths)
        )
        hist_val_score, hist_val_ts = _read_last_validation_from_history(paths)
        report_best_validation = (
            best_score_from_metadata
            if best_score_from_metadata is not None
            else hist_val_score
        )

        ppo_m, base_m = merge_paired_per_episode_deltas(ppo_eps, base_eps)
        all_step = list(ppo_steps) + list(base_steps)
        all_ep = list(ppo_m) + list(base_m)

        save_per_step_csv(all_step, out_paths.per_step_csv)
        save_per_episode_csv(all_ep, out_paths.per_episode_csv)

        ppo_agg = compute_aggregate_metrics(ppo_m, controller=DEFAULT_PPO_LABEL)
        base_agg = compute_aggregate_metrics(base_m, controller=DEFAULT_BASELINE_LABEL)
        deltas = compute_aggregate_deltas(ppo_agg, base_agg)
        save_aggregate_json(
            ppo_aggregate=ppo_agg,
            baseline_aggregate=base_agg,
            deltas=deltas,
            path=out_paths.aggregate_json,
        )
        save_aggregate_csv(
            aggregates=[ppo_agg, base_agg],
            path=out_paths.aggregate_csv,
        )

        out["output_dir"] = eval_root
        out["evaluation_status"] = "PASS"

        run_label = (
            "1M cloud-final"
            if spec.run_mode == "cloud_final_1m"
            else (
                "1.5M cloud-final (no best checkpoint; test eval = final model)"
                if spec.run_mode == "cloud_final_1_5m"
                else f"{spec.run_mode} cloud-final"
            )
        )
        pairing_summary = {
            "n_unique_patients": 50,
            "n_pairs": 100,
            "pairs_json_path": str(out_paths.pairs_json),
            "run_type_label": run_label,
        }
        artefact_paths = {
            "per_step_csv": str(out_paths.per_step_csv),
            "per_episode_csv": str(out_paths.per_episode_csv),
            "aggregate_json": str(out_paths.aggregate_json),
            "aggregate_csv": str(out_paths.aggregate_csv),
            "metadata_json": str(out_paths.metadata_json),
            "summary_md": str(out_paths.summary_md),
            "pairs_json": str(out_paths.pairs_json),
            "plots_dir": str(out_paths.plots_dir),
        }

        meta: Optional[Dict[str, Any]] = None
        plot_result: Any = None
        aggregate_payload: Dict[str, Any] = {}

        try:
            meta = build_evaluation_metadata(
                model_path=model_path,
                model_source=model_source,
                test_split_path=cfg.paths.test_patient_day_pairs_path,
                n_test_episodes=int(DEFAULT_N_TEST_EPISODES),
                evaluation_seed=int(cfg._effective_seed()),
                output_dir=out_paths.output_dir,
                base_obs_dim=int(cfg.observation.base_obs_dim),
                frame_stack_length=int(cfg.observation.frame_stack_length),
                stacked_obs_dim=int(cfg.observation.stacked_obs_dim),
                action_bounds=bounds,
                safety_shield_enabled=True,
                deterministic_policy=True,
                best_validation_score=report_best_validation,
                validation_checkpoint_timestep=hist_val_ts,
                best_validation_checkpoint_path=best_validation_checkpoint_path_meta,
                extra={
                    "experiment_dir": str(paths.experiment_root),
                    "post_training_test_eval": True,
                    "run_mode": cfg.run_mode,
                    "script": spec.script_name,
                    "elapsed_seconds": float(timing.elapsed_seconds),
                    "elapsed_hhmmss": timing.elapsed_hhmmss,
                    "last_validation_score_from_history": hist_val_score,
                    "best_validation_metadata_score": best_score_from_metadata,
                    "best_validation_checkpoint_path_disk": (
                        str(best_validation_checkpoint_path_meta)
                        if best_validation_checkpoint_path_meta is not None
                        else None
                    ),
                },
            )
            save_evaluation_metadata(meta, out_paths.metadata_json)

            plot_result = generate_all_plots(
                per_step_rows=[r.to_row() for r in all_step],
                per_episode_rows=all_ep,
                plots_dir=out_paths.plots_dir,
            )
            aggregate_payload = {
                "controllers": {
                    DEFAULT_PPO_LABEL: ppo_agg,
                    DEFAULT_BASELINE_LABEL: base_agg,
                },
                "ppo_minus_baseline": deltas,
            }
            generate_markdown_summary(
                metadata=meta,
                aggregate_payload=aggregate_payload,
                per_episode_rows=all_ep,
                plot_result=plot_result,
                output_path=out_paths.summary_md,
                per_step_rows=[r.to_row() for r in all_step],
                patients_json_path=Path(cfg.paths.test_patients_path),
                meal_days_json_path=Path(cfg.paths.test_meal_day_schedule_path),
            )
            out["metadata_report_status"] = "PASS"
        except Exception as meta_exc:
            out["metadata_report_status"] = "FAILED"
            out["metadata_report_error"] = (
                f"{type(meta_exc).__name__}: {meta_exc}"
            )
            logger.exception(
                "cloud_final_runner: metadata / markdown / plots failed after "
                "successful test-rollout artefacts (evaluation_status remains PASS)."
            )

        out["status"] = "COMPLETE"

        if meta is None:
            out["pdf_report_status"] = "SKIPPED"
            out["pdf_path"] = None
            skip_reason = (
                out.get("metadata_report_error") or "metadata unavailable"
            )
            out["pdf_report_error"] = (
                f"PDF skipped ({skip_reason}); fix metadata/report prep first."
            )
        else:
            try:
                pdf_path = generate_pdf_report(
                    metadata=meta,
                    aggregate_payload=aggregate_payload,
                    per_episode_rows=all_ep,
                    plot_result=plot_result,
                    pairing_summary=pairing_summary,
                    output_path=out_paths.pdf_report,
                    artefact_paths=artefact_paths,
                    per_step_rows=[r.to_row() for r in all_step],
                    patients_json_path=Path(cfg.paths.test_patients_path),
                    meal_days_json_path=Path(cfg.paths.test_meal_day_schedule_path),
                )
                out["pdf_path"] = pdf_path
                out["pdf_report_status"] = "PASS" if pdf_path else "FAILED"
                if not pdf_path:
                    out["pdf_report_error"] = (
                        "generate_pdf_report returned falsy path"
                    )
                if bool(spec.generate_diagnostic_evaluation_report):
                    try:
                        diag = generate_diagnostic_evaluation_report(
                            output_dir=out_paths.output_dir,
                            per_step_rows=[r.to_row() for r in all_step],
                            per_episode_rows=all_ep,
                            aggregate_payload=aggregate_payload,
                            metadata=meta,
                            patients_json_path=Path(cfg.paths.test_patients_path),
                            meal_days_json_path=Path(
                                cfg.paths.test_meal_day_schedule_path
                            ),
                        )
                        out["diagnostic_report_html"] = str(diag.html_path)
                        for w in diag.warnings[:20]:
                            logger.warning("diagnostic eval: %s", w)
                    except Exception as diag_exc:
                        out["diagnostic_report_error"] = str(diag_exc)
                        logger.warning(
                            "diagnostic evaluation report failed: %s",
                            diag_exc,
                            exc_info=True,
                        )
            except Exception as pdf_exc:
                out["pdf_path"] = None
                out["pdf_report_status"] = "FAILED"
                out["pdf_report_error"] = (
                    f"{type(pdf_exc).__name__}: {pdf_exc}"
                )
                logger.exception(
                    "cloud_final_runner: PDF generation failed after successful "
                    "test evaluation"
                )

    except Exception as exc:
        out["status"] = "FAILED"
        out["evaluation_status"] = "FAILED"
        out["pdf_report_status"] = "SKIPPED"
        out["pdf_path"] = None
        out["error"] = str(exc)
        out["pdf_report_error"] = None
        if out.get("metadata_report_status") is None:
            out["metadata_report_status"] = "SKIPPED"
        logger.warning(
            "cloud_final_runner.run_post_training_test_evaluation failed: %s",
            exc,
            exc_info=True,
        )
    return out


# -----------------------------------------------------------------------------
# Main runner
# -----------------------------------------------------------------------------


def _emergency_callback_state(
    callback_list: Any,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Inspect ``callback_list`` for a tripped numerical emergency stop."""
    if callback_list is None:
        return False, None
    for cb in getattr(callback_list, "callbacks", []) or []:
        if cb.__class__.__name__ != "NumericalEmergencyStopCallback":
            continue
        if not bool(getattr(cb, "triggered", False)):
            return False, None
        return True, {
            "field": getattr(cb, "trigger_field", None),
            "value_type": getattr(cb, "trigger_value_type", None),
            "checkpoint_path": str(
                getattr(cb, "emergency_checkpoint_path", None)
            ),
            "metadata_path": str(
                getattr(cb, "emergency_metadata_path", None)
            ),
        }
    return False, None


def _close_vec_env_quietly(vec_env: Any) -> None:
    if vec_env is None:
        return
    try:
        vec_env.close()
    except Exception:  # pragma: no cover - defensive
        logger.warning(
            "rl.cloud_final_runner: error closing vec_env", exc_info=True
        )


def main_cloud_script(
    spec: CloudFinalRunSpec,
    argv: Optional[Sequence[str]] = None,
    *,
    repo_root: Optional[Path] = None,
) -> int:
    """Top-level ``main`` for cloud-final scripts (1m / 1.5m / 3m) and debug.

    Catches uncaught exceptions that occur before or outside the inner
    :func:`run_cloud_final_training` handler (e.g. config resolution, early
    I/O) and still writes traceback text to ``<repo>/logs/run_failure_traceback.txt``.
    """
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    t0 = time.time()
    try:
        from src.rl.smoke_runner import ensure_tensorboard_for_sb3

        ensure_tensorboard_for_sb3()
        return int(run_cloud_final_training(spec, argv=argv))
    except SystemExit as exc:
        code = exc.code
        if code is None:
            raise
        if isinstance(code, int):
            return code
        if isinstance(code, (str, bytes)):
            return 1
        return 1
    except BaseException as exc:
        elapsed = time.time() - t0
        tb_text = traceback.format_exc()
        log_dir = root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_path = log_dir / "run_failure_traceback.txt"
        try:
            out_path.write_text(tb_text, encoding="utf-8")
            path_for_banner: Optional[Path] = out_path
        except OSError:
            path_for_banner = None
        print(
            format_run_failed_banner(
                spec=spec,
                run_mode=spec.run_mode,
                failed_at_timestep=None,
                elapsed_seconds=elapsed,
                error_message=str(exc),
                error_type=type(exc).__name__,
                current_phase="startup_or_pre_runner",
                traceback_path=path_for_banner,
            ),
            flush=True,
        )
        return 1


def run_cloud_final_training(
    spec: CloudFinalRunSpec,
    argv: Optional[Sequence[str]] = None,
) -> int:
    """Drive a single Step-14 cloud-final PPO run.

    Returns
    -------
    int
        Process exit code: ``0`` on a clean completion, ``1`` on a
        general exception, ``2`` on numerical emergency stop, and
        ``130`` on KeyboardInterrupt.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_cli_parser(spec)
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = resolve_cloud_final_config(spec, args)
    overshoot = compute_overshoot_summary(
        requested_total_timesteps=int(cfg.total_timesteps),
        rollout_total_batch_size=int(spec.rollout_total_batch_size),
    )
    cfg.sb3_total_timesteps_target = int(overshoot.effective_total_timesteps)

    layout = create_experiment_layout(
        cfg.paths, experiment_name=cfg.experiment_name
    )
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()
    save_ppo_config_snapshot(cfg, paths.config_snapshot_path)
    print_resolved_ppo_training_hyperparameters(cfg)

    diagnostics = CloudRunDiagnostics()
    diagnostics.effective_total_timesteps = int(overshoot.effective_total_timesteps)
    diagnostics.rollout_total_batch_size = int(overshoot.rollout_total_batch_size)

    start_time = time.time()
    start_iso = datetime.now(timezone.utc).isoformat()
    end_iso: Optional[str] = None
    completed_total = 0
    final_model_path: Optional[Path] = None
    latest_model_path: Optional[Path] = None
    best_model_path: Optional[Path] = None
    best_validation_score: Optional[float] = None
    failure_message: Optional[str] = None
    failure_at_step: Optional[int] = None
    emergency_triggered: bool = False
    emergency_reason: Optional[Dict[str, Any]] = None
    plan: Any = None
    vec_env: Any = None
    trainer: Optional[PPOTrainer] = None
    callback_list: Any = None  # set only when model.learn runs
    exit_code: int = 0
    failure_phase: Optional[str] = None
    actual_vec_class: Optional[str] = None
    fallback_dummy: bool = False
    device_probe_data: Dict[str, Any] = {}
    traceback_file_written: Optional[str] = None
    training_status_out: str = "FAILED"
    test_eval_status_out: str = "SKIPPED"
    pdf_status_out: str = "SKIPPED"
    metadata_report_status_out: str = "SKIPPED"
    te_result_holder: Dict[str, Any] = {}
    glucose_range_summary: Dict[str, int] = {}
    report_stage_traceback_path: Optional[Path] = None

    try:
        diagnostics.set_phase(PHASE_ENV_CONSTRUCTION)
        t_env = time.perf_counter()
        vec_env, plan = build_cloud_subproc_vec_env(
            cfg,
            split="train",
            log_dir=paths.experiment_root / "logs",
            use_monitor=True,
        )
        env_dt = time.perf_counter() - t_env
        actual_vec_class = type(vec_env).__name__
        fallback_dummy = actual_vec_class != "SubprocVecEnv"
        if fallback_dummy:
            raise RuntimeError(
                f"Cloud-final runs require SubprocVecEnv; got {actual_vec_class!r} "
                f"(fallback_to_dummy_vec_env=True is not allowed)."
            )
        env_line = (
            f"[TIMER] env construction took {env_dt:.3f}s "
            f"({actual_vec_class}, n_envs={plan.n_envs}, n_steps={plan.n_steps})"
        )
        print(env_line, flush=True)
        pline = paths.progress_log_path
        if bool(cfg.progress.log_to_file) and pline is not None:
            pline.parent.mkdir(parents=True, exist_ok=True)
            with pline.open("a", encoding="utf-8") as fh:
                fh.write(env_line + "\n")

        print(
            "[CLOUD VECTORIZATION]\n"
            f"  vec_env_class: {actual_vec_class}\n"
            f"  available_cpus: {plan.available_cpus}\n"
            f"  usable_workers: {plan.usable_workers}\n"
            f"  chosen n_envs: {plan.n_envs}\n"
            f"  chosen n_steps: {plan.n_steps}\n"
            f"  n_envs * n_steps: {plan.n_envs * plan.n_steps}\n"
            f"  rollout_total_batch_size: {plan.rollout_total_batch_size}\n"
            f"  subproc_start_method: {plan.subproc_start_method}\n"
            f"  fallback_to_dummy_vec_env: {fallback_dummy}\n",
            flush=True,
        )
        # Pin n_envs/n_steps from the plan so PPO's rollout shape matches
        # the cloud builder's choice. Without this, PPOTrainer falls back
        # to local_n_steps=12288 and SB3 stops one rollout in.
        cfg.n_envs_override = int(plan.n_envs)
        rollout_batch = int(plan.n_envs) * int(plan.n_steps)
        if rollout_batch != int(cfg.hyperparams.rollout_total_batch_size):
            raise RuntimeError(
                "cloud rollout invariant violated: "
                f"n_envs * n_steps = {rollout_batch} != "
                f"rollout_total_batch_size="
                f"{cfg.hyperparams.rollout_total_batch_size}"
            )
        cfg.__post_init__()
        validate_ppo_config(cfg)

        n_val_ep = cfg.validation.n_episodes
        print(
            "[VALIDATION SETTINGS]\n"
            f"  validation episodes (config): {n_val_ep!r}\n"
            f"  validation freq: {spec.validation_freq_steps:,}\n"
            f"  best_checkpoint_updates_enabled: "
            f"{cfg.validation.best_checkpoint_updates_enabled}\n",
            flush=True,
        )
        print(
            "[ACTION LOGGING]\n"
            f"  log_actions: {cfg.logging.log_actions}\n"
            f"  log_early_actions: {cfg.logging.log_early_actions} "
            f"(first {cfg.logging.early_action_log_steps} steps per env rank)\n",
            flush=True,
        )
        print(
            "[GLUCOSE RANGE LOGGING]\n"
            f"  suppress_glucose_range_warnings: "
            f"{cfg.logging.suppress_glucose_range_warnings}\n",
            flush=True,
        )

        device_probe_data = collect_torch_device_probe(str(cfg.training_device))
        startup = format_startup_summary(
            spec=spec,
            cfg=cfg,
            overshoot=overshoot,
            plan=plan,
            paths=paths,
            tensorboard_log_dir=layout.tensorboard_log_dir,
        )
        print(startup, flush=True)
        logger.info("rl.cloud_final_runner: %s", startup.replace("\n", " | "))

        rte = getattr(args, "run_test_eval", None)
        want_te = bool(spec.auto_run_test_eval) if rte is None else bool(rte)
        print(
            f"[TEST EVAL] run after training: "
            f"{'YES' if want_te else 'NO (skip)'}\n",
            flush=True,
        )

        diagnostics.set_phase(PHASE_MODEL_CREATION)
        resume_path = resolve_checkpoint_to_load(cfg, paths=paths)
        if resume_path is not None:
            print(
                f"[RESUME] Resuming from checkpoint: {resume_path}",
                flush=True,
            )
            trainer = PPOTrainer.load(
                resume_path,
                cfg,
                vec_env,
                tensorboard_log_dir=layout.tensorboard_log_dir,
                verbose=int(args.verbose),
            )
        else:
            trainer = PPOTrainer(
                cfg,
                vec_env,
                tensorboard_log_dir=layout.tensorboard_log_dir,
                verbose=int(args.verbose),
            )
            trainer.build_model(apply_initial_bias=True)

        try:
            device_probe_data["model_device"] = str(trainer.model.device)
        except Exception:
            pass

        probe_line = (
            f"[DEVICE] config.training_device={cfg.training_device} "
            f"torch.cuda_available={device_probe_data.get('torch_cuda_available')} "
            f"cuda_count={device_probe_data.get('torch_cuda_device_count')}"
        )
        if device_probe_data.get("torch_cuda_device_name_0"):
            probe_line += f" cuda0={device_probe_data.get('torch_cuda_device_name_0')}"
        if device_probe_data.get("model_device"):
            probe_line += f" model.device={device_probe_data.get('model_device')}"
        print(probe_line, flush=True)
        cw = cuda_cpu_mismatch_warning_dict(device_probe_data)
        if cw:
            device_probe_data.update(cw)
            print(cw["cuda_cpu_mismatch_warning"], flush=True)

        already_trained = int(getattr(trainer.model, "num_timesteps", 0))
        remaining = remaining_timesteps_for_resume(
            cfg,
            already_trained=already_trained,
            requested_total=int(overshoot.effective_total_timesteps),
        )
        if remaining <= 0:
            print(
                f"[RESUME] target {overshoot.effective_total_timesteps:,} "
                f"already reached at {already_trained:,}. Exiting cleanly "
                "without further training.",
                flush=True,
            )
            completed_total = int(already_trained)
            training_status_out = "COMPLETE"
        else:
            diagnostics.set_phase(PHASE_TRAINING)
            diagnostics.training_wall_start = time.perf_counter()
            callback_list = build_training_callbacks(
                cfg,
                paths=paths,
                total_timesteps=int(overshoot.effective_total_timesteps),
                run_start_time=start_time,
                include_numerical_emergency_stop=bool(
                    cfg.emergency_stop.enabled
                ),
                diagnostics=diagnostics,
            )

            tb_log_name = cfg.experiment_name or spec.run_mode
            trainer.model.learn(
                total_timesteps=int(remaining),
                callback=callback_list,
                tb_log_name=str(tb_log_name),
                reset_num_timesteps=(resume_path is None),
            )
            diagnostics.training_wall_end = time.perf_counter()
            completed_total = int(getattr(trainer.model, "num_timesteps", 0))
            training_status_out = "COMPLETE"

        diagnostics.set_phase(PHASE_FINAL_MODEL_SAVE)
        # Save final + latest models.
        final_target = paths.checkpoint_dir / "final_model.zip"
        trainer.save(final_target.with_suffix(""))
        if final_target.is_file():
            final_model_path = final_target
        else:
            appended = final_target.with_suffix(".zip")
            final_model_path = (
                appended if appended.is_file() else final_target
            )
        latest_target = paths.latest_model_path
        trainer.save(latest_target.with_suffix(""))
        if latest_target.is_file():
            latest_model_path = latest_target
        else:
            appended = latest_target.with_suffix(".zip")
            latest_model_path = (
                appended if appended.is_file() else latest_target
            )

        if (
            spec.final_model_step_basename
            and final_model_path
            and Path(final_model_path).is_file()
        ):
            extra_p = paths.checkpoint_dir / str(spec.final_model_step_basename)
            try:
                shutil.copy2(Path(final_model_path), extra_p)
                print(
                    f"[CKPT] Copied final model to {extra_p.name}",
                    flush=True,
                )
            except Exception as copy_exc:
                logger.warning(
                    "rl.cloud_final_runner: could not copy final model to %s: %s",
                    extra_p,
                    copy_exc,
                    exc_info=True,
                )

        emergency_triggered, emergency_reason = _emergency_callback_state(
            callback_list
        )

    except KeyboardInterrupt:
        end_iso = datetime.now(timezone.utc).isoformat()
        elapsed = time.time() - start_time
        failure_phase = diagnostics.phase
        completed_total = int(
            getattr(trainer.model, "num_timesteps", 0) if trainer else 0
        )
        diagnostics.note_timesteps(completed_total)
        failure_message = "interrupted by user (KeyboardInterrupt)"
        failure_at_step = completed_total
        tb_text = traceback.format_exc()
        try:
            tb_path = write_failure_traceback_file(
                paths.experiment_root,
                f"{tb_text}\nphase={failure_phase}\n",
            )
            traceback_file_written = str(tb_path)
        except Exception:
            traceback_file_written = None
        print(
            format_run_failed_banner(
                spec=spec,
                run_mode=cfg.run_mode,
                failed_at_timestep=failure_at_step,
                elapsed_seconds=elapsed,
                error_message=failure_message,
                error_type="KeyboardInterrupt",
                current_phase=failure_phase,
                traceback_path=Path(traceback_file_written)
                if traceback_file_written
                else None,
            ),
            flush=True,
        )
        exit_code = 130
    except Exception as exc:  # pragma: no cover - propagated to user
        end_iso = datetime.now(timezone.utc).isoformat()
        elapsed = time.time() - start_time
        failure_phase = diagnostics.phase
        completed_total = int(
            getattr(trainer.model, "num_timesteps", 0) if trainer else 0
        )
        diagnostics.note_timesteps(completed_total)
        failure_message = f"{type(exc).__name__}: {exc}"
        failure_at_step = completed_total
        tb_text = traceback.format_exc()
        try:
            tb_path = write_failure_traceback_file(
                paths.experiment_root,
                f"{tb_text}\nphase={failure_phase}\n",
            )
            traceback_file_written = str(tb_path)
        except Exception:
            traceback_file_written = None
        print(
            format_run_failed_banner(
                spec=spec,
                run_mode=cfg.run_mode,
                failed_at_timestep=failure_at_step,
                elapsed_seconds=elapsed,
                error_message=failure_message,
                error_type=type(exc).__name__,
                current_phase=failure_phase,
                traceback_path=Path(traceback_file_written)
                if traceback_file_written
                else default_failure_traceback_path(paths.experiment_root),
            ),
            flush=True,
        )
        traceback.print_exc()
        exit_code = 1
    finally:
        if vec_env is not None:
            try:
                glucose_range_summary = aggregate_glucose_range_stats_from_vec_env(
                    vec_env
                )
            except Exception:
                glucose_range_summary = {}
        _close_vec_env_quietly(vec_env)

    if end_iso is None:
        end_iso = datetime.now(timezone.utc).isoformat()
    elapsed_seconds = time.time() - start_time

    print(format_glucose_range_summary_banner(glucose_range_summary), flush=True)

    best_model_path, best_validation_score = _read_best_validation_metadata(
        paths
    )
    last_validation_score, last_validation_timestep = (
        _read_last_validation_from_history(paths)
    )

    rte_flag_pre = getattr(args, "run_test_eval", None)
    requested_post_training_eval = (
        bool(spec.auto_run_test_eval)
        if rte_flag_pre is None
        else bool(rte_flag_pre)
    )

    if exit_code == 0:
        want_test_eval = requested_post_training_eval
        try:
            diagnostics.set_phase(PHASE_FINAL_TEST_EVALUATION)
            t_te0 = time.perf_counter()
            te_result = run_post_training_test_evaluation(
                spec=spec,
                cfg=cfg,
                paths=paths,
                args=args,
                run_test_eval=want_test_eval,
                device_override=getattr(args, "device", None),
            )
            te_result["evaluation_wall_seconds"] = float(
                time.perf_counter() - t_te0
            )
            te_result_holder = dict(te_result)
            test_eval_status_out = str(
                te_result_holder.get("evaluation_status") or "UNKNOWN"
            )
            pdf_status_out = str(
                te_result_holder.get("pdf_report_status") or "UNKNOWN"
            )
            metadata_report_status_out = str(
                te_result_holder.get("metadata_report_status") or "UNKNOWN"
            )
            if te_result_holder.get("evaluation_status") == "PASS":
                diagnostics.set_phase(PHASE_PDF_REPORT_GENERATION)
        except Exception as exc:
            test_eval_status_out = "FAILED"
            pdf_status_out = "FAILED"
            metadata_report_status_out = "FAILED"
            tb_post = traceback.format_exc()
            try:
                report_stage_traceback_path = write_failure_traceback_file(
                    paths.experiment_root,
                    f"{tb_post}\nphase={PHASE_FINAL_TEST_EVALUATION}\n",
                )
            except Exception:
                report_stage_traceback_path = default_failure_traceback_path(
                    paths.experiment_root
                )
                try:
                    report_stage_traceback_path.write_text(
                        tb_post, encoding="utf-8"
                    )
                except OSError:
                    pass
            te_result_holder = {
                "evaluation_status": "FAILED",
                "pdf_report_status": "FAILED",
                "metadata_report_status": "FAILED",
                "pdf_report_error": f"{type(exc).__name__}: {exc}",
            }
            logger.error(
                "rl.cloud_final_runner: post-training evaluation failed: %s",
                exc,
                exc_info=True,
            )
        try:
            if (
                trainer is not None
                and getattr(trainer.model, "logger", None) is not None
            ):
                trainer.model.logger.dump(int(completed_total))
        except Exception:
            logger.warning(
                "rl.cloud_final_runner: final SB3 logger flush (dump) failed",
                exc_info=True,
            )
    diag_timing = diagnostics.to_summary_dict(
        total_elapsed_seconds=float(elapsed_seconds),
        completed_timesteps=int(completed_total),
    )

    summary_traceback_disp = traceback_file_written or (
        str(report_stage_traceback_path)
        if report_stage_traceback_path is not None
        else None
    )

    run_summary = build_run_summary(
        spec=spec,
        cfg=cfg,
        paths=paths,
        overshoot=overshoot,
        plan=plan,
        completed_total=int(completed_total),
        elapsed_seconds=float(elapsed_seconds),
        start_iso=start_iso,
        end_iso=end_iso,
        final_model_path=final_model_path,
        latest_model_path=latest_model_path,
        best_model_path=best_model_path,
        best_validation_score=best_validation_score,
        tensorboard_log_dir=layout.tensorboard_log_dir,
        emergency_triggered=bool(emergency_triggered),
        emergency_reason=emergency_reason,
        failed=(exit_code not in (0,)),
        failure_message=failure_message,
        failure_at_step=failure_at_step,
        diagnostics_summary=diag_timing,
        device_probe=device_probe_data,
        training_status=training_status_out,
        test_eval_status=test_eval_status_out,
        pdf_status=pdf_status_out,
        failure_phase=failure_phase,
        actual_vec_env_class=actual_vec_class,
        fallback_to_dummy_vec_env=fallback_dummy,
        traceback_path=summary_traceback_disp,
        validation_n_episodes_effective=(
            int(cfg.validation.n_episodes)
            if isinstance(cfg.validation.n_episodes, int)
            else None
        ),
        glucose_range_summary=glucose_range_summary,
        test_eval_checkpoint_type=te_result_holder.get("checkpoint_type"),
        test_eval_checkpoint_path=(
            str(te_result_holder["checkpoint_path"])
            if te_result_holder.get("checkpoint_path")
            else None
        ),
        last_validation_score=last_validation_score,
        last_validation_timestep=last_validation_timestep,
        pdf_report_saved_path=(
            str(te_result_holder["pdf_path"])
            if te_result_holder.get("pdf_path")
            else None
        ),
        report_generation_error=te_result_holder.get("pdf_report_error"),
        metadata_report_status=metadata_report_status_out,
        metadata_report_error=te_result_holder.get("metadata_report_error"),
    )

    run_summary_save_ok = True
    try:
        save_run_summary(run_summary, paths.experiment_root)
    except Exception as save_exc:
        run_summary_save_ok = False
        logger.exception(
            "rl.cloud_final_runner: failed to write run_summary.json",
        )
        tb_save = traceback.format_exc()
        try:
            report_stage_traceback_path = write_failure_traceback_file(
                paths.experiment_root,
                f"{tb_save}\nphase=run summary write\n",
            )
        except Exception:
            report_stage_traceback_path = default_failure_traceback_path(
                paths.experiment_root
            )
            try:
                report_stage_traceback_path.write_text(tb_save, encoding="utf-8")
            except OSError:
                pass

    need_report_recovery_banner = (
        exit_code == 0
        and str(training_status_out) == "COMPLETE"
        and bool(requested_post_training_eval)
        and (
            not run_summary_save_ok
            or str(test_eval_status_out) != "PASS"
            or str(pdf_status_out) not in ("PASS", "SKIPPED")
        )
    )
    if need_report_recovery_banner:
        detail_parts: List[str] = []
        if not run_summary_save_ok:
            detail_parts.append("run_summary.json save failed")
        if str(test_eval_status_out) != "PASS":
            detail_parts.append(
                f"test_eval_status={test_eval_status_out!r}"
            )
        if str(pdf_status_out) not in ("PASS", "SKIPPED"):
            detail_parts.append(f"pdf_status={pdf_status_out!r}")
        print(
            format_training_completed_report_failed_banner(
                experiment_root=paths.experiment_root,
                final_model_path=final_model_path,
                traceback_path=report_stage_traceback_path,
                detail="; ".join(detail_parts) if detail_parts else None,
            ),
            flush=True,
        )

    process_exit_code = int(exit_code)
    if exit_code == 0 and need_report_recovery_banner:
        process_exit_code = 1

    banner_pdf: Optional[Path] = None
    if exit_code == 0 and te_result_holder.get("pdf_path"):
        banner_pdf = Path(str(te_result_holder["pdf_path"]))

    if exit_code == 0:
        te_ck = str(te_result_holder.get("checkpoint_type") or "none")
        te_path_disp = (
            str(te_result_holder["checkpoint_path"])
            if te_result_holder.get("checkpoint_path")
            else "n/a"
        )
        pdf_rpt_disp = str(
            te_result_holder.get("pdf_report_status") or pdf_status_out
        )
        pdf_path_disp = (
            str(te_result_holder["pdf_path"])
            if te_result_holder.get("pdf_path")
            else "n/a"
        )
        rpt_err_disp = te_result_holder.get("pdf_report_error")
        rpt_err_disp = str(rpt_err_disp) if rpt_err_disp else "n/a"
        meta_rpt_disp = str(
            te_result_holder.get("metadata_report_status")
            or metadata_report_status_out
        )
        meta_err_disp = te_result_holder.get("metadata_report_error")
        meta_err_disp = str(meta_err_disp) if meta_err_disp else "n/a"
        extra_summary = [
            "Run completion summary:",
            f"  Training completed: {'YES' if training_status_out == 'COMPLETE' else 'NO'}",
            f"  Latest checkpoint exists: {'YES' if latest_model_path and latest_model_path.is_file() else 'NO'}",
            f"  Final model exists: {'YES' if final_model_path and final_model_path.is_file() else 'NO'}",
            f"  Best validation checkpoint exists: {'YES' if best_model_path and best_model_path.is_file() else 'NO'}",
            f"  Test evaluation checkpoint used: {te_ck}",
            f"  Test evaluation checkpoint path: {te_path_disp}",
            f"  Final test evaluation: {test_eval_status_out}",
            f"  Metadata / plots / markdown: {meta_rpt_disp}",
            f"  Metadata/report prep error: {meta_err_disp}",
            f"  PDF/report generation: {pdf_rpt_disp}",
            f"  PDF report path: {pdf_path_disp}",
            f"  Report generation error: {rpt_err_disp}",
        ]
        te_wall = te_result_holder.get("evaluation_wall_seconds")
        if te_wall is not None:
            extra_summary.append(
                "  Post-training evaluation + report wall time: "
                f"{_format_elapsed(float(te_wall))}"
            )
        tr_approx = (diag_timing or {}).get("training_elapsed_seconds_approx")
        if tr_approx is not None:
            extra_summary.append(
                "  Approx. training wall time (excl. checkpoint/validation): "
                f"{_format_elapsed(float(tr_approx))}"
            )
        print(
            format_run_complete_banner(
                spec=spec,
                cfg=cfg,
                overshoot=overshoot,
                completed_total=int(completed_total),
                elapsed_seconds=float(elapsed_seconds),
                plan=plan,
                paths=paths,
                tensorboard_log_dir=layout.tensorboard_log_dir,
                final_model_path=final_model_path,
                latest_model_path=latest_model_path,
                best_model_path=best_model_path,
                best_validation_score=best_validation_score,
                test_eval_status=test_eval_status_out,
                test_eval_pdf_path=banner_pdf,
                extra_completion_summary=extra_summary,
            ),
            flush=True,
        )

    if emergency_triggered and process_exit_code == 0:
        return 2
    return int(process_exit_code)
