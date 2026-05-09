"""Step 14: shared runner for the final cloud PPO training scripts.

The Step-14 cloud-final scripts (:mod:`scripts.train_ppo_cloud_1m` and
:mod:`scripts.train_ppo_cloud_5m`) both drive a long ``SubprocVecEnv``
PPO run on cloud-style hardware. They differ only in:

- ``run_mode`` (``cloud_final_1m`` vs ``cloud_final_5m``);
- requested total timesteps (``1_000_000`` vs ``5_000_000``);
- ``best_validation_model.zip`` update policy:

  * 1M: never update (diagnostic / training-only run);
  * 5M: update only after ``min_best_checkpoint_timestep = 2_000_000``;

- numerical NaN/Inf emergency-stop callback (off for 1M, on for 5M).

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
import json
import logging
import math
import os
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.rl.callbacks import (
    CheckpointPaths,
    build_training_callbacks,
    remaining_timesteps_for_resume,
    resolve_checkpoint_paths,
    resolve_checkpoint_to_load,
)
from src.rl.ppo_config import (
    PPOConfig,
    ROLLOUT_TOTAL_BATCH_SIZE,
    create_experiment_layout,
    resolve_effective_total_timesteps,
    save_ppo_config_snapshot,
    validate_ppo_config,
)
from src.rl.ppo_trainer import PPOTrainer
from src.rl.vec_env import build_cloud_subproc_vec_env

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
    "resolve_cloud_final_config",
    "run_cloud_final_training",
]

logger = logging.getLogger(__name__)

CLOUD_FINAL_CHECKPOINT_FREQ_STEPS: int = 250_000
"""Periodic-checkpoint cadence in env timesteps for both 1M and 5M runs."""

CLOUD_FINAL_VALIDATION_FREQ_STEPS: int = 250_000
"""Validation cadence in env timesteps for both 1M and 5M runs."""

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
    # Post-training read-only test-set evaluation (Step 15 + 16).
    auto_run_test_eval: bool = True
    test_eval_model_source: str = "final"  # "final" or "best_validation"
    test_eval_allow_fallback_to_final: bool = True
    """When ``test_eval_model_source`` is ``best_validation``, allow falling
    back to ``final_model.zip`` if the best checkpoint is missing.
    """
    test_eval_output_subdir: str = "final_evaluation"

    def __post_init__(self) -> None:
        if self.requested_total_timesteps <= 0:
            raise ValueError(
                "requested_total_timesteps must be positive; got "
                f"{self.requested_total_timesteps}."
            )
        if self.run_mode not in ("cloud_final_1m", "cloud_final_5m"):
            raise ValueError(
                "CloudFinalRunSpec.run_mode must be one of "
                "('cloud_final_1m', 'cloud_final_5m'); got "
                f"{self.run_mode!r}."
            )
        if self.test_eval_model_source not in ("final", "best_validation"):
            raise ValueError(
                "test_eval_model_source must be 'final' or 'best_validation'; "
                f"got {self.test_eval_model_source!r}."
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
    """Argparse parser shared by the two Step-14 cloud-final scripts."""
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
            "For 5M-style runs that request best_validation_model.zip: do NOT "
            "fall back to final_model.zip if the best-validation checkpoint is "
            "missing."
        ),
    )
    return parser


# -----------------------------------------------------------------------------
# Config resolution
# -----------------------------------------------------------------------------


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

    cfg.total_timesteps = int(spec.requested_total_timesteps)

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

    cfg.__post_init__()
    # Re-assert the 1M invariant after __post_init__ has set the
    # validation flag for cloud_final_1m: even if the spec disagreed, the
    # 1M run mode wins. (Belt-and-braces; the run-mode default already
    # does this.)
    if spec.run_mode == "cloud_final_1m":
        cfg.validation.best_checkpoint_updates_enabled = False
    validate_ppo_config(cfg)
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
    return "\n".join(lines)


def format_run_failed_banner(
    *,
    spec: CloudFinalRunSpec,
    run_mode: str,
    failed_at_timestep: Optional[int],
    elapsed_seconds: float,
    error_message: str,
) -> str:
    return "\n".join(
        [
            "[RUN FAILED]",
            f"Script: {spec.script_name}",
            f"Run mode: {run_mode}",
            "Failed at timestep: "
            f"{failed_at_timestep if failed_at_timestep is not None else 'unknown'}",
            f"Elapsed time before failure: "
            f"{_format_elapsed(float(elapsed_seconds))}",
            f"Error: {error_message}",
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
    """Return the on-disk best checkpoint path and its score (if any).

    For the 1M run this typically returns ``(None, None)`` because the
    callback never writes ``best_validation_metadata.json``. For the 5M
    run it returns the most recently saved entry once a validation pass
    after ``min_best_checkpoint_timestep`` has improved the score.
    """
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
        "vec_env_type": "SubprocVecEnv",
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
        "failed": bool(failed),
        "failure_message": failure_message,
        "failure_at_timestep": failure_at_step,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return payload


def save_run_summary(payload: Dict[str, Any], experiment_root: Path) -> Path:
    """Write ``run_summary.json`` to the experiment root."""
    return _atomic_write_json(
        Path(experiment_root) / "run_summary.json", payload
    )


def resolve_post_training_test_eval_model(
    paths: CheckpointPaths,
    *,
    model_source: str,
    allow_fallback_to_final: bool,
) -> Tuple[Path, str, List[str]]:
    """Pick the checkpoint to load for the post-training test evaluation.

    Returns ``(path, resolved_source_label, warning_lines)``.
    """
    final_z = paths.checkpoint_dir / "final_model.zip"
    latest_z = paths.checkpoint_dir / "latest_model.zip"
    best_z = paths.best_model_path
    warnings: List[str] = []

    if model_source == "final":
        if final_z.is_file():
            return final_z, "final", warnings
        if latest_z.is_file():
            msg = (
                "[TEST EVAL] Using latest_model.zip because final_model.zip "
                "was not found. This should be reported clearly in the results."
            )
            print(msg, flush=True)
            logger.warning("%s", msg)
            warnings.append(msg)
            return latest_z, "latest", warnings
        raise FileNotFoundError(
            "Post-training test evaluation requested a final checkpoint but "
            f"neither {final_z} nor {latest_z} exists."
        )

    if model_source == "best_validation":
        if best_z.is_file():
            return best_z, "best_validation", warnings
        if allow_fallback_to_final and final_z.is_file():
            msg = (
                "[FINAL EVAL WARNING] Using final_model.zip because "
                "best_validation_model.zip was not found.\n"
                "This should be reported clearly in the final results."
            )
            print(msg, flush=True)
            logger.warning("%s", msg.replace("\n", " | "))
            warnings.append(msg)
            return final_z, "final", warnings
        raise FileNotFoundError(
            "Post-training test evaluation requested "
            f"{best_z} but it is missing, and fallback to {final_z} is "
            f"{'disabled' if not allow_fallback_to_final else 'impossible (file missing)' }."
        )

    raise ValueError(f"unsupported model_source: {model_source!r}")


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
    }
    if not run_test_eval:
        return out

    allow_fb = bool(spec.test_eval_allow_fallback_to_final) and not bool(
        getattr(args, "no_test_eval_fallback_to_final", False)
    )
    try:
        model_path, model_source, warns = resolve_post_training_test_eval_model(
            paths,
            model_source=str(spec.test_eval_model_source),
            allow_fallback_to_final=allow_fb,
        )
        out["warnings"] = list(warns)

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

        best_score, _best_path_unused = _read_best_validation_metadata(paths)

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
            best_validation_score=best_score,
            validation_checkpoint_timestep=None,
            extra={
                "experiment_dir": str(paths.experiment_root),
                "post_training_test_eval": True,
                "run_mode": cfg.run_mode,
                "script": spec.script_name,
                "elapsed_seconds": float(timing.elapsed_seconds),
                "elapsed_hhmmss": timing.elapsed_hhmmss,
            },
        )
        save_evaluation_metadata(meta, out_paths.metadata_json)

        plot_result = generate_all_plots(
            per_step_rows=[r.to_row() for r in all_step],
            per_episode_rows=all_ep,
            plots_dir=out_paths.plots_dir,
        )
        aggregate_payload = {
            "controllers": {DEFAULT_PPO_LABEL: ppo_agg, DEFAULT_BASELINE_LABEL: base_agg},
            "ppo_minus_baseline": deltas,
        }
        generate_markdown_summary(
            metadata=meta,
            aggregate_payload=aggregate_payload,
            per_episode_rows=all_ep,
            plot_result=plot_result,
            output_path=out_paths.summary_md,
        )
        run_label = (
            "1M cloud-final"
            if spec.run_mode == "cloud_final_1m"
            else "5M cloud-final"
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
        pdf_path = generate_pdf_report(
            metadata=meta,
            aggregate_payload=aggregate_payload,
            per_episode_rows=all_ep,
            plot_result=plot_result,
            pairing_summary=pairing_summary,
            output_path=out_paths.pdf_report,
            artefact_paths=artefact_paths,
        )
        out["status"] = "COMPLETE"
        out["pdf_path"] = pdf_path
        out["output_dir"] = eval_root
    except Exception as exc:
        out["status"] = "FAILED"
        out["error"] = str(exc)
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
        requested_total_timesteps=int(spec.requested_total_timesteps),
        rollout_total_batch_size=int(spec.rollout_total_batch_size),
    )
    cfg.sb3_total_timesteps_target = int(overshoot.effective_total_timesteps)

    layout = create_experiment_layout(
        cfg.paths, experiment_name=cfg.experiment_name
    )
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()
    save_ppo_config_snapshot(cfg, paths.config_snapshot_path)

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
    callback_list: Any = None
    exit_code: int = 0

    try:
        vec_env, plan = build_cloud_subproc_vec_env(
            cfg,
            split="train",
            log_dir=paths.experiment_root / "logs",
            use_monitor=True,
        )
        if type(vec_env).__name__ != "SubprocVecEnv":
            raise RuntimeError(
                "Cloud-final runs require SubprocVecEnv; the cloud builder "
                f"returned {type(vec_env).__name__}. Refusing to silently "
                "fall back to DummyVecEnv."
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

        # Resolve resume target (may be None for fresh runs).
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
        else:
            callback_list = build_training_callbacks(
                cfg,
                paths=paths,
                total_timesteps=int(overshoot.effective_total_timesteps),
                run_start_time=start_time,
                include_numerical_emergency_stop=bool(
                    cfg.emergency_stop.enabled
                ),
            )

            tb_log_name = cfg.experiment_name or spec.run_mode
            trainer.model.learn(
                total_timesteps=int(remaining),
                callback=callback_list,
                tb_log_name=str(tb_log_name),
                reset_num_timesteps=(resume_path is None),
            )
            completed_total = int(getattr(trainer.model, "num_timesteps", 0))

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

        emergency_triggered, emergency_reason = _emergency_callback_state(
            callback_list
        )

    except KeyboardInterrupt:
        end_iso = datetime.now(timezone.utc).isoformat()
        elapsed = time.time() - start_time
        completed_total = int(
            getattr(trainer.model, "num_timesteps", 0) if trainer else 0
        )
        failure_message = "interrupted by user (KeyboardInterrupt)"
        failure_at_step = completed_total
        print(
            format_run_failed_banner(
                spec=spec,
                run_mode=cfg.run_mode,
                failed_at_timestep=failure_at_step,
                elapsed_seconds=elapsed,
                error_message=failure_message,
            ),
            flush=True,
        )
        exit_code = 130
    except Exception as exc:  # pragma: no cover - propagated to user
        end_iso = datetime.now(timezone.utc).isoformat()
        elapsed = time.time() - start_time
        completed_total = int(
            getattr(trainer.model, "num_timesteps", 0) if trainer else 0
        )
        failure_message = f"{type(exc).__name__}: {exc}"
        failure_at_step = completed_total
        print(
            format_run_failed_banner(
                spec=spec,
                run_mode=cfg.run_mode,
                failed_at_timestep=failure_at_step,
                elapsed_seconds=elapsed,
                error_message=failure_message,
            ),
            flush=True,
        )
        traceback.print_exc()
        exit_code = 1
    finally:
        _close_vec_env_quietly(vec_env)

    if end_iso is None:
        end_iso = datetime.now(timezone.utc).isoformat()
    elapsed_seconds = time.time() - start_time

    best_model_path, best_validation_score = _read_best_validation_metadata(
        paths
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
    )
    save_run_summary(run_summary, paths.experiment_root)

    test_eval_status: Optional[str] = None
    test_eval_pdf_path: Optional[Path] = None
    if exit_code == 0:
        rte_flag = getattr(args, "run_test_eval", None)
        want_test_eval = (
            bool(spec.auto_run_test_eval) if rte_flag is None else bool(rte_flag)
        )
        te_result = run_post_training_test_evaluation(
            spec=spec,
            cfg=cfg,
            paths=paths,
            args=args,
            run_test_eval=want_test_eval,
            device_override=getattr(args, "device", None),
        )
        test_eval_status = str(te_result.get("status") or "UNKNOWN")
        pdf_p = te_result.get("pdf_path")
        if pdf_p:
            test_eval_pdf_path = Path(pdf_p)

    if exit_code == 0:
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
                test_eval_status=test_eval_status,
                test_eval_pdf_path=test_eval_pdf_path,
            ),
            flush=True,
        )

    if emergency_triggered and exit_code == 0:
        return 2
    return int(exit_code)
