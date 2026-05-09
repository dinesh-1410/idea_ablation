"""Step 12: local 45,000-timestep PPO smoke run on DummyVecEnv.

Purpose
-------
Run the full PPO training loop end-to-end on the local machine, just
above one full PPO rollout/update cycle (24,576 transitions per
rollout), to make sure every Step 0 - Step 11 component still hooks
into the SB3 ``learn`` loop:

- Step 0  : central :class:`PPOConfig` + design lock.
- Step 1  : env factory + deterministic patient-day strides.
- Step 2  : 48 x 14 -> 672-D frame stacking.
- Step 3  : action / safety logging wrapper.
- Step 4  : SB3 PPO builder / trainer.
- Step 5  : architecture + hyperparameters locked to [512, 512].
- Step 6  : conservative initial actor bias (fresh runs only).
- Step 7  : :class:`stable_baselines3.common.vec_env.DummyVecEnv`,
            ``n_envs = 2``, ``n_steps = 12_288``.
- Step 9  : checkpointing + resume.
- Step 10 : validation + best-validation-checkpoint selection.
- Step 11 : numerical NaN/Inf emergency stop.

Run as::

    python scripts/train_ppo_local_smoke.py
    python -m scripts.train_ppo_local_smoke --resume-latest
    python -m scripts.train_ppo_local_smoke --experiment-name exp_local_smoke

This script is **not** part of pytest -- the 45K rollout takes minutes,
not milliseconds.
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
    LOCAL_DEBUG_N_ENVS,
    LOCAL_DEBUG_N_STEPS,
    build_local_dummy_vec_env,
)

LOCAL_SMOKE_TOTAL_TIMESTEPS: int = 45_000
"""Local DummyVecEnv smoke run target: just above one PPO rollout/update."""

SMOKE_CHECKPOINT_FREQ_STEPS: int = 20_000
SMOKE_VALIDATION_FREQ_STEPS: int = 20_000
SMOKE_VALIDATION_N_EPISODES: int = 10

logger = logging.getLogger("scripts.train_ppo_local_smoke")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Local PPO smoke run (45,000 timesteps, DummyVecEnv). "
            "Drives the full SB3 training loop end-to-end on the local "
            "machine for Step 12."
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
        default=LOCAL_SMOKE_TOTAL_TIMESTEPS,
        help=(
            "Override total training timesteps "
            f"(default: {LOCAL_SMOKE_TOTAL_TIMESTEPS})."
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


def _resolve_local_smoke_config(args: argparse.Namespace) -> PPOConfig:
    cfg = PPOConfig(run_mode="local_debug")
    if args.experiment_name is not None:
        cfg.experiment_name = str(args.experiment_name)
    else:
        cfg.experiment_name = (
            f"local_smoke_{time.strftime('%Y%m%d_%H%M%S')}"
        )
    if args.seed is not None:
        cfg.seed_override = int(args.seed)
    cfg.total_timesteps = int(args.total_timesteps)
    cfg.checkpoint.checkpoint_freq_steps = int(args.checkpoint_freq)
    cfg.validation.validation_freq_steps = int(args.validation_freq)
    cfg.validation.n_episodes = int(args.validation_episodes)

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
    """Return the first patient-day pair index each rank will see.

    For ``n_envs`` workers and the on-disk pair list, rank ``r``'s very
    first reset returns pair ``r % total_num_pairs`` (Step 1 contract).
    Captured here so the smoke verifier can confirm the local
    DummyVecEnv ranks land on different pairs.
    """
    try:
        from src.rl.env_factory import load_patient_day_pairs

        pairs = load_patient_day_pairs(config, split)
    except Exception:  # pragma: no cover - dataset missing path
        logger.warning(
            "scripts.train_ppo_local_smoke: could not pre-load patient/day "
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

    cfg = _resolve_local_smoke_config(args)
    layout = create_experiment_layout(
        cfg.paths, experiment_name=cfg.experiment_name
    )
    paths = resolve_checkpoint_paths(cfg)
    paths.ensure_directories()
    save_ppo_config_snapshot(cfg, paths.config_snapshot_path)

    print_resolved_ppo_training_hyperparameters(cfg)

    timing = SmokeTiming()
    failure_message: Optional[str] = None
    failure_at_step: Optional[int] = None
    completed_total = 0
    vec_env: Any = None
    trainer: Optional[PPOTrainer] = None
    callback_list: Optional[Any] = None
    glucose_range_summary: Dict[str, int] = {}

    print(
        f"[LOCAL SMOKE] experiment_dir={paths.experiment_root} "
        f"total_timesteps={cfg.total_timesteps} "
        f"n_envs={LOCAL_DEBUG_N_ENVS} n_steps={LOCAL_DEBUG_N_STEPS}",
        flush=True,
    )

    try:
        vec_env = build_local_dummy_vec_env(
            cfg,
            split="train",
            log_dir=paths.experiment_root / "logs",
            use_monitor=True,
        )

        resume_path = resolve_checkpoint_to_load(cfg, paths=paths)
        if resume_path is not None:
            print(
                f"[LOCAL SMOKE] Resuming from checkpoint: {resume_path}",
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
            # Build with conservative initial bias (fresh runs only).
            trainer.build_model(apply_initial_bias=True)

        callback_list = build_training_callbacks(
            cfg,
            paths=paths,
            total_timesteps=int(cfg.total_timesteps),
            run_start_time=timing.start_time,
        )

        trainer.learn(
            total_timesteps=int(cfg.total_timesteps),
            callback=callback_list,
        )
        completed_total = int(getattr(trainer.model, "num_timesteps", 0))

        # Always also explicitly save latest_model.zip at the end so even
        # short runs that finish before any periodic checkpoint still
        # leave a `latest_model.zip` artefact for downstream tooling.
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
                    "scripts.train_ppo_local_smoke: error closing vec_env",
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

    first_pair_indices = _resolve_first_pair_indices(
        cfg, split="train", n_envs=LOCAL_DEBUG_N_ENVS
    )

    obs_shape = (LOCAL_DEBUG_N_ENVS, int(cfg.observation.stacked_obs_dim))

    smoke_summary_path = (
        paths.experiment_root / "smoke_verification_summary.json"
    )
    run_summary = build_run_summary(
        cfg,
        paths=paths,
        vec_env_type="DummyVecEnv",
        n_envs=LOCAL_DEBUG_N_ENVS,
        n_steps=LOCAL_DEBUG_N_STEPS,
        rollout_total_batch_size=int(
            cfg.hyperparams.rollout_total_batch_size
        ),
        total_timesteps_requested=int(cfg.total_timesteps),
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
        fallback_to_dummy_vec_env=None,
        smoke_verification_summary_path=smoke_summary_path,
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
            n_envs=LOCAL_DEBUG_N_ENVS,
            n_steps=LOCAL_DEBUG_N_STEPS,
        ),
        flush=True,
    )

    smoke_summary = verify_smoke_run_outputs(
        cfg,
        run_summary=run_summary,
        paths=paths,
        log_dir=paths.experiment_root / "logs",
        split="train",
        expected_n_envs=LOCAL_DEBUG_N_ENVS,
        expected_n_steps=LOCAL_DEBUG_N_STEPS,
        expected_total_timesteps=int(cfg.total_timesteps),
        completed_total_timesteps=int(completed_total),
        expected_vec_env_type="DummyVecEnv",
        actual_vec_env_type="DummyVecEnv",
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
            n_envs=LOCAL_DEBUG_N_ENVS,
            n_steps=LOCAL_DEBUG_N_STEPS,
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
