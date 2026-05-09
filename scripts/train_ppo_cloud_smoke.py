"""Step 13: cloud 100,000-timestep PPO smoke run on SubprocVecEnv.

Purpose
-------
Drive the full PPO training loop on cloud-style hardware (Colab, Cloud
Workstation, ...) so we can confirm Steps 0 - 11 still hook into the
SB3 ``learn`` loop when the rollouts are gathered by *separate
worker processes*:

- Step 7 / 8 : :class:`stable_baselines3.common.vec_env.SubprocVecEnv`
  with adaptive ``n_envs`` selected from the available vCPUs and
  ``n_envs * n_steps == 24,576``.
- Step 9     : checkpointing + resume.
- Step 10    : validation + best-validation-checkpoint selection.
- Step 11    : numerical NaN/Inf emergency stop.

Run as::

    python scripts/train_ppo_cloud_smoke.py
    python -m scripts.train_ppo_cloud_smoke --resume-latest
    python -m scripts.train_ppo_cloud_smoke --n-envs 8

Important: SubprocVecEnv pickles each worker thunk into a child
process, so this entrypoint must live behind ``if __name__ ==
"__main__":`` (or ``main()`` invoked from one). Do **not** launch the
final SubprocVecEnv training directly from arbitrary notebook cells.

This script is **not** part of pytest -- the 100K rollout takes
minutes-to-hours, not milliseconds.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure the repo root is on sys.path when invoked as a plain script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rl.callbacks import (  # noqa: E402  (import after sys.path mutation)
    aggregate_glucose_range_stats_from_vec_env,
    build_training_callbacks,
    format_glucose_range_summary_banner,
    resolve_checkpoint_paths,
    resolve_checkpoint_to_load,
)
from src.rl.ppo_config import (  # noqa: E402
    PPOConfig,
    ceil_timesteps_to_rollout_multiple,
    create_experiment_layout,
    print_resolved_ppo_training_hyperparameters,
    save_ppo_config_snapshot,
    validate_ppo_config,
)
from src.rl.ppo_trainer import PPOTrainer  # noqa: E402
from src.rl.smoke_runner import (  # noqa: E402
    SmokeTiming,
    build_run_summary,
    ensure_tensorboard_for_sb3,
    format_run_complete_banner,
    format_run_failed_banner,
    format_smoke_verification_banner,
    save_run_summary,
    save_smoke_verification_summary,
    verify_smoke_run_outputs,
)
from src.rl.vec_env import (  # noqa: E402
    build_cloud_subproc_vec_env,
)

CLOUD_SMOKE_TOTAL_TIMESTEPS: int = 100_000
"""Cloud SubprocVecEnv smoke run target."""

SMOKE_CHECKPOINT_FREQ_STEPS: int = 20_000
SMOKE_VALIDATION_FREQ_STEPS: int = 20_000
SMOKE_VALIDATION_N_EPISODES: int = 10

logger = logging.getLogger("scripts.train_ppo_cloud_smoke")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cloud PPO smoke run (100,000 timesteps, SubprocVecEnv). "
            "Drives the full SB3 training loop end-to-end on cloud-style "
            "hardware for Step 13."
        )
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional experiment subdirectory name (else timestamped).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override PPOConfig random seed.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=CLOUD_SMOKE_TOTAL_TIMESTEPS,
        help=(
            "Override total training timesteps "
            f"(default: {CLOUD_SMOKE_TOTAL_TIMESTEPS})."
        ),
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=None,
        help=(
            "Override SubprocVecEnv n_envs (must divide 24,576). When "
            "omitted, the cloud builder auto-selects from "
            "PPOCloudVecEnvConfig.cloud_n_env_candidates based on the "
            "available vCPUs."
        ),
    )
    parser.add_argument(
        "--subproc-start-method",
        choices=("forkserver", "spawn", "fork"),
        default=None,
        help=(
            "Override multiprocessing start method "
            "(default: PPOCloudVecEnvConfig.subproc_start_method = 'forkserver')."
        ),
    )
    parser.add_argument(
        "--allow-cloud-dummy-fallback",
        action="store_true",
        default=False,
        help=(
            "Permit a (loud, opt-in) fallback to DummyVecEnv if "
            "SubprocVecEnv construction fails. Strongly discouraged for "
            "real cloud smoke runs; only useful for debugging."
        ),
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=SMOKE_CHECKPOINT_FREQ_STEPS,
        help=(
            "Override checkpoint frequency (env timesteps); "
            f"default {SMOKE_CHECKPOINT_FREQ_STEPS}."
        ),
    )
    parser.add_argument(
        "--validation-freq",
        type=int,
        default=SMOKE_VALIDATION_FREQ_STEPS,
        help=(
            "Override validation frequency (env timesteps); "
            f"default {SMOKE_VALIDATION_FREQ_STEPS}."
        ),
    )
    parser.add_argument(
        "--validation-episodes",
        type=int,
        default=SMOKE_VALIDATION_N_EPISODES,
        help=(
            "Number of validation episodes per validation pass; "
            f"default {SMOKE_VALIDATION_N_EPISODES}."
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
        "--reset-num-timesteps-on-resume",
        action="store_true",
        default=False,
        help=(
            "When resuming, ask SB3 PPO to reset its internal num_timesteps "
            "(off by default)."
        ),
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
    parser.add_argument(
        "--show-glucose-range-warnings",
        action="store_true",
        default=False,
        dest="show_glucose_range_warnings",
        help="Log soft glucose 40–400 mg/dL band warnings each step (noisy).",
    )
    return parser


# -----------------------------------------------------------------------------
# Config resolution
# -----------------------------------------------------------------------------


def _resolve_cloud_smoke_config(args: argparse.Namespace) -> PPOConfig:
    cfg = PPOConfig(run_mode="cloud_smoke")
    if args.experiment_name is not None:
        cfg.experiment_name = str(args.experiment_name)
    else:
        cfg.experiment_name = (
            f"cloud_smoke_{time.strftime('%Y%m%d_%H%M%S')}"
        )
    if args.seed is not None:
        cfg.seed_override = int(args.seed)
    cfg.total_timesteps = int(args.total_timesteps)
    cfg.checkpoint.checkpoint_freq_steps = int(args.checkpoint_freq)
    cfg.validation.validation_freq_steps = int(args.validation_freq)
    cfg.validation.n_episodes = int(args.validation_episodes)

    if args.n_envs is not None:
        cfg.n_envs_override = int(args.n_envs)
    if args.subproc_start_method is not None:
        cfg.cloud_vec_env.subproc_start_method = str(args.subproc_start_method)
    if args.allow_cloud_dummy_fallback:
        cfg.cloud_vec_env.allow_cloud_dummy_fallback = True

    if args.resume_path is not None:
        cfg.resume_checkpoint_path = Path(args.resume_path)
    if args.resume_latest:
        cfg.resume.from_latest = True
    if args.resume_best:
        cfg.resume.from_best = True
    if args.reset_num_timesteps_on_resume:
        cfg.resume.reset_num_timesteps_on_resume = True

    if args.no_action_logging:
        cfg.logging.log_actions = False
    if getattr(args, "show_glucose_range_warnings", False):
        cfg.logging.suppress_glucose_range_warnings = False

    cfg.__post_init__()
    validate_ppo_config(cfg)
    return cfg


# -----------------------------------------------------------------------------
# Per-rank first-pair indices (deterministic-assignment verification)
# -----------------------------------------------------------------------------


def _resolve_first_pair_indices(
    config: PPOConfig, *, split: str, n_envs: int
) -> Optional[List[int]]:
    try:
        from src.rl.env_factory import load_patient_day_pairs

        pairs = load_patient_day_pairs(config, split)
    except Exception:  # pragma: no cover - dataset missing path
        logger.warning(
            "scripts.train_ppo_cloud_smoke: could not pre-load patient/day "
            "pairs to compute first_pair_indices.",
            exc_info=True,
        )
        return None
    total = max(1, len(pairs))
    return [int(rank % total) for rank in range(int(n_envs))]


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    ensure_tensorboard_for_sb3()

    cfg = _resolve_cloud_smoke_config(args)
    requested_total_timesteps = int(cfg.total_timesteps or CLOUD_SMOKE_TOTAL_TIMESTEPS)
    layout = create_experiment_layout(
        cfg.paths, experiment_name=cfg.experiment_name
    )
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()

    timing = SmokeTiming()
    failure_message: Optional[str] = None
    failure_at_step: Optional[int] = None
    completed_total = 0
    vec_env: Any = None
    plan: Any = None
    actual_vec_env_type: str = "SubprocVecEnv"
    fallback_to_dummy: Optional[bool] = None
    trainer: Optional[PPOTrainer] = None
    callback_list: Optional[Any] = None
    glucose_range_summary: Dict[str, int] = {}

    print(
        f"[CLOUD SMOKE] experiment_dir={paths.experiment_root} "
        f"requested_total_timesteps={requested_total_timesteps:,}",
        flush=True,
    )

    try:
        vec_env, plan = build_cloud_subproc_vec_env(
            cfg,
            split="train",
            log_dir=paths.experiment_root / "logs",
            use_monitor=True,
        )
        # The vec-env builder may pick n_envs from vCPUs without mutating the
        # config; PPO's n_steps must match that choice or SB3 uses the wrong
        # per-update stride (see local_n_steps fallback in ppo_trainer).
        cfg.n_envs_override = int(plan.n_envs)
        rollout_batch = int(plan.n_envs) * int(plan.n_steps)
        if rollout_batch != int(cfg.hyperparams.rollout_total_batch_size):
            raise ValueError(
                f"cloud plan rollout {rollout_batch} != "
                f"hyperparams.rollout_total_batch_size="
                f"{cfg.hyperparams.rollout_total_batch_size}"
            )
        learn_target = ceil_timesteps_to_rollout_multiple(
            requested_total_timesteps, rollout_batch_size=rollout_batch
        )
        cfg.sb3_total_timesteps_target = int(learn_target)
        cfg.__post_init__()
        validate_ppo_config(cfg)
        save_ppo_config_snapshot(cfg, paths.config_snapshot_path)

        print_resolved_ppo_training_hyperparameters(cfg)

        print(
            "[CLOUD SMOKE] "
            f"requested_total_timesteps={requested_total_timesteps:,} "
            "actual_total_timesteps_after_rollout_rounding="
            f"{learn_target:,} (rollout_batch={rollout_batch:,})",
            flush=True,
        )

        actual_vec_env_type = type(vec_env).__name__
        if actual_vec_env_type == "DummyVecEnv":
            # Loud warning is already emitted by build_cloud_subproc_vec_env;
            # mirror the warning in the run summary so reviewers know.
            fallback_to_dummy = True
            print(
                "[CLOUD SMOKE] WARNING: SubprocVecEnv failed and we fell "
                "back to DummyVecEnv. This is NOT a real parallel cloud "
                "smoke run.",
                flush=True,
            )
        else:
            fallback_to_dummy = False

        print(
            f"[CLOUD SMOKE] vec_env={actual_vec_env_type} "
            f"available_vcpus={plan.available_cpus} "
            f"usable_workers={plan.usable_workers} "
            f"n_envs={plan.n_envs} n_steps={plan.n_steps}",
            flush=True,
        )

        resume_path = resolve_checkpoint_to_load(cfg, paths=paths)
        if resume_path is not None:
            print(
                f"[CLOUD SMOKE] Resuming from checkpoint: {resume_path}",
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

        callback_list = build_training_callbacks(
            cfg,
            paths=paths,
            total_timesteps=int(learn_target),
            run_start_time=timing.start_time,
        )

        trainer.learn(
            total_timesteps=int(learn_target),
            callback=callback_list,
        )
        completed_total = int(getattr(trainer.model, "num_timesteps", 0))
        trainer.save(paths.latest_model_path.with_suffix(""))

    except KeyboardInterrupt:
        timing.stop()
        completed_total = int(
            getattr(trainer.model, "num_timesteps", 0) if trainer else 0
        )
        failure_message = "interrupted by user (KeyboardInterrupt)"
        failure_at_step = completed_total
        print(
            format_run_failed_banner(
                run_mode=cfg.run_mode,
                failed_at_timestep=failure_at_step,
                elapsed_hhmmss=timing.elapsed_hhmmss,
                error_message=failure_message,
            ),
            flush=True,
        )
        return 130
    except Exception as exc:  # pragma: no cover - propagated to user
        timing.stop()
        completed_total = int(
            getattr(trainer.model, "num_timesteps", 0) if trainer else 0
        )
        failure_message = f"{type(exc).__name__}: {exc}"
        failure_at_step = completed_total
        print(
            format_run_failed_banner(
                run_mode=cfg.run_mode,
                failed_at_timestep=failure_at_step,
                elapsed_hhmmss=timing.elapsed_hhmmss,
                error_message=failure_message,
            ),
            flush=True,
        )
        traceback.print_exc()
        return 1
    finally:
        if vec_env is not None:
            try:
                glucose_range_summary = aggregate_glucose_range_stats_from_vec_env(
                    vec_env
                )
            except Exception:
                glucose_range_summary = {}
            try:
                vec_env.close()
            except Exception:  # pragma: no cover - defensive
                logger.warning(
                    "scripts.train_ppo_cloud_smoke: error closing vec_env",
                    exc_info=True,
                )

    timing.stop()

    print(format_glucose_range_summary_banner(glucose_range_summary), flush=True)

    emergency_triggered = False
    emergency_reason: Optional[Dict[str, Any]] = None
    if callback_list is not None:
        for cb in getattr(callback_list, "callbacks", []) or []:
            if cb.__class__.__name__ == "NumericalEmergencyStopCallback":
                if bool(getattr(cb, "triggered", False)):
                    emergency_triggered = True
                    emergency_reason = {
                        "field": getattr(cb, "trigger_field", None),
                        "value_type": getattr(cb, "trigger_value_type", None),
                        "checkpoint_path": str(
                            getattr(cb, "emergency_checkpoint_path", None)
                        ),
                        "metadata_path": str(
                            getattr(cb, "emergency_metadata_path", None)
                        ),
                    }

    best_score: Optional[float] = None
    best_model_path: Optional[Path] = (
        paths.best_model_path if paths.best_model_path.is_file() else None
    )
    if paths.best_metadata_path.is_file():
        try:
            import json as _json

            best_metadata = _json.loads(
                paths.best_metadata_path.read_text(encoding="utf-8")
            )
            best_score = best_metadata.get("best_validation_score_so_far")
            if best_score is None:
                best_score = best_metadata.get("validation_score")
        except Exception:  # pragma: no cover - defensive
            best_score = None

    n_envs = int(plan.n_envs) if plan is not None else 0
    n_steps = int(plan.n_steps) if plan is not None else 0
    obs_shape = (n_envs, int(cfg.observation.stacked_obs_dim)) if n_envs else None
    first_pair_indices = (
        _resolve_first_pair_indices(cfg, split="train", n_envs=n_envs)
        if n_envs
        else None
    )

    smoke_summary_path = (
        paths.experiment_root / "smoke_verification_summary.json"
    )
    run_extra: Dict[str, Any] = {}
    if plan is not None:
        run_extra["subproc_start_method"] = str(plan.subproc_start_method)
        run_extra["candidates"] = list(plan.candidates)
        run_extra["manual_n_envs_override"] = bool(plan.manual_override)
    if trainer is not None:
        run_extra["ppo_kl_early_stop_warning_count"] = int(
            getattr(
                trainer.model,
                "_insulin_kl_early_stop_warnings_total",
                0,
            )
            or 0
        )

    run_summary = build_run_summary(
        cfg,
        paths=paths,
        vec_env_type=str(actual_vec_env_type),
        n_envs=n_envs,
        n_steps=n_steps,
        rollout_total_batch_size=int(
            cfg.hyperparams.rollout_total_batch_size
        ),
        total_timesteps_requested=int(requested_total_timesteps),
        total_timesteps_after_rollout_rounding=int(learn_target),
        total_timesteps_completed=int(completed_total),
        timing=timing,
        latest_checkpoint_path=(
            paths.latest_model_path
            if paths.latest_model_path.is_file()
            else None
        ),
        best_validation_checkpoint_path=best_model_path,
        best_validation_score=best_score,
        emergency_stop_triggered=bool(emergency_triggered),
        emergency_stop_reason=emergency_reason,
        fallback_to_dummy_vec_env=fallback_to_dummy,
        smoke_verification_summary_path=smoke_summary_path,
        available_vcpus=(int(plan.available_cpus) if plan else None),
        usable_workers=(int(plan.usable_workers) if plan else None),
        extra=(run_extra if run_extra else None),
        glucose_range_summary=glucose_range_summary,
    )
    save_run_summary(run_summary, paths.experiment_root)

    print(
        format_run_complete_banner(
            run_mode=cfg.run_mode,
            total_timesteps=int(completed_total),
            elapsed_hhmmss=timing.elapsed_hhmmss,
            steps_per_second=timing.steps_per_second(int(completed_total)),
            latest_checkpoint_path=(
                paths.latest_model_path
                if paths.latest_model_path.is_file()
                else None
            ),
            best_validation_checkpoint_path=best_model_path,
            best_validation_score=best_score,
            available_vcpus=(int(plan.available_cpus) if plan else None),
            usable_workers=(int(plan.usable_workers) if plan else None),
            n_envs=n_envs,
            n_steps=n_steps,
        ),
        flush=True,
    )

    smoke_summary = verify_smoke_run_outputs(
        cfg,
        run_summary=run_summary,
        paths=paths,
        log_dir=paths.experiment_root / "logs",
        split="train",
        expected_n_envs=n_envs,
        expected_n_steps=n_steps,
        expected_total_timesteps=int(learn_target),
        completed_total_timesteps=int(completed_total),
        expected_vec_env_type="SubprocVecEnv",
        actual_vec_env_type=str(actual_vec_env_type),
        observed_obs_shape=obs_shape,
        first_pair_indices=first_pair_indices,
        timing=timing,
    )
    save_smoke_verification_summary(smoke_summary, paths.experiment_root)
    print(
        format_smoke_verification_banner(
            smoke_summary,
            run_mode=cfg.run_mode,
            total_timesteps=int(completed_total),
            elapsed_hhmmss=timing.elapsed_hhmmss,
            available_vcpus=(int(plan.available_cpus) if plan else None),
            n_envs=n_envs,
            n_steps=n_steps,
        ),
        flush=True,
    )

    if emergency_triggered:
        return 2
    if not bool(smoke_summary.get("overall_passed")):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
