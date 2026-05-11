"""Steps 9, 10, and 11: SB3 callbacks for checkpointing, validation, progress,
and numerical (NaN / Inf) emergency stopping.

This module wires four custom Stable-Baselines3 callbacks into the
training loop:

- :class:`ProgressUpdateCallback` -- concise milestone updates to stdout
  and to ``logs/progress.log``. Cadence is computed by
  :func:`src.rl.ppo_config.progress_interval_steps_for_total`.
- :class:`PeriodicCheckpointCallback` -- saves
  ``checkpoints/latest_model.zip`` and
  ``checkpoints/checkpoint_step_<NNN>.zip`` plus a
  ``resume_metadata.json`` snapshot. Retains the last
  :attr:`PPOCheckpointConfig.keep_last_n_checkpoints` numbered files;
  ``latest_model.zip`` and ``best_validation_model.zip`` are *never*
  deleted.
- :class:`ValidationCallback` -- runs deterministic validation rollouts
  on the validation split, writes per-run JSON+CSV plus an appended row
  to ``validation/validation_history.csv``, and saves a new
  ``checkpoints/best_validation_model.zip`` when the composite
  :func:`src.rl.ppo_config.compute_validation_score` improves **and**
  ``model.num_timesteps`` is at least
  ``PPOConfig.effective_min_best_checkpoint_timestep()`` (warm-up gate).
- :class:`NumericalEmergencyStopCallback` (Step 11) -- aborts training
  only when **NaN or Inf** appears in observations / actions / rewards /
  ``info["glucose"]`` / ``info["iob"]`` / model parameters. Validation
  metrics never trigger this; bad TIR / TBR / failure rates are logged
  for checkpoint selection only.

Validation metrics are used **only** for checkpoint selection and
reporting -- there is no validation-metric-based stopping anywhere in
this module.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from src.rl.cloud_diagnostics import (
    PHASE_CHECKPOINTING,
    PHASE_TENSORBOARD_LOGGING,
    PHASE_TRAINING,
    PHASE_VALIDATION,
)
from src.rl.ppo_config import (
    PPOConfig,
    compute_validation_score,
    create_experiment_layout,
    progress_interval_steps_for_total,
    save_ppo_config_snapshot,
)
from src.rl.validation import (
    DEFAULT_AGGREGATE_KEYS,
    DEFAULT_PER_EPISODE_FIELDS,
    aggregate_validation_metrics,
    run_validation_episode,
)


def _ppo_model_save_pickling_safe(model: Any, path: Union[str, Path]) -> None:
    """``model.save`` while temporarily dropping custom PPO ``train`` wrappers."""
    from src.rl.ppo_trainer import swap_ppo_train_for_stable_pickling

    with swap_ppo_train_for_stable_pickling(model):
        model.save(str(path), exclude=["train"])


__all__ = [
    "CheckpointPaths",
    "NumericalEmergencyStopCallback",
    "PeriodicCheckpointCallback",
    "ProgressUpdateCallback",
    "HundredKTimestepProgressCallback",
    "aggregate_glucose_range_stats_from_vec_env",
    "format_glucose_range_summary_banner",
    "TimestepTargetCallback",
    "ValidationCallback",
    "ValidationOutcome",
    "build_training_callbacks",
    "build_validation_env_factory",
    "format_checkpoint_milestone_filename",
    "format_checkpoint_step_filename",
    "format_emergency_checkpoint_filename",
    "format_emergency_metadata_filename",
    "is_finite_array",
    "prune_numbered_checkpoints",
    "remaining_timesteps_for_resume",
    "resolve_checkpoint_to_load",
    "resolve_checkpoint_paths",
    "scan_value_for_naninf",
    "write_emergency_metadata",
    "write_resume_metadata",
    "write_validation_history_row",
    "write_validation_run_artifacts",
]

logger = logging.getLogger(__name__)


def aggregate_glucose_range_stats_from_vec_env(vec_env: Any) -> Dict[str, int]:
    """Sum ``get_glucose_range_stats()`` across all workers in a VecEnv."""
    keys = (
        "glucose_below_40_count",
        "glucose_above_400_count",
        "glucose_range_warning_suppressed_count",
    )
    empty: Dict[str, int] = {k: 0 for k in keys}
    if vec_env is None:
        return dict(empty)
    stats_list: List[Any]
    try:
        stats_list = vec_env.env_method("get_glucose_range_stats")
    except Exception:
        stats_list = []
        try:
            for e in getattr(vec_env, "envs", []) or []:
                u = getattr(e, "unwrapped", e)
                fn = getattr(u, "get_glucose_range_stats", None)
                if callable(fn):
                    stats_list.append(fn())
        except Exception:
            return dict(empty)
    out = dict(empty)
    for part in stats_list:
        if not isinstance(part, dict):
            continue
        for k in keys:
            out[k] += int(part.get(k, 0))
    return out


def format_glucose_range_summary_banner(stats: Mapping[str, Any]) -> str:
    """One short end-of-run summary for soft glucose band activity."""
    sup = int(stats.get("glucose_range_warning_suppressed_count", 0))
    lo = int(stats.get("glucose_below_40_count", 0))
    hi = int(stats.get("glucose_above_400_count", 0))
    return (
        "[GLUCOSE RANGE SUMMARY]\n"
        f"Suppressed glucose-range warnings: {sup}\n"
        f"Glucose <40 count: {lo}\n"
        f"Glucose >400 count: {hi}"
    )


# -----------------------------------------------------------------------------
# Lazy SB3 imports so the rest of the module is importable without SB3.
# -----------------------------------------------------------------------------


def _import_base_callback() -> Any:
    try:
        return import_module(
            "stable_baselines3.common.callbacks"
        ).BaseCallback
    except ImportError as exc:  # pragma: no cover - guarded
        raise ImportError(
            "stable-baselines3 is required for src.rl.callbacks. "
            "Install with `pip install stable-baselines3`."
        ) from exc


def _import_callback_list() -> Any:
    try:
        return import_module(
            "stable_baselines3.common.callbacks"
        ).CallbackList
    except ImportError as exc:  # pragma: no cover - guarded
        raise ImportError(
            "stable-baselines3 is required for CallbackList."
        ) from exc


def _make_timestep_target_callback_class() -> Any:
    """Hard stop / overshoot guard for cloud-final aligned totals."""
    BaseCallback = _import_base_callback()

    class TimestepTargetCallback(BaseCallback):  # type: ignore[misc]
        def __init__(
            self,
            effective_total: int,
            rollout_batch_size: int,
            diagnostics: Optional[Any] = None,
            verbose: int = 0,
        ) -> None:
            super().__init__(verbose=int(verbose))
            self._effective_total = int(effective_total)
            self._rollout_batch = int(rollout_batch_size)
            self._diagnostics = diagnostics

        def _on_step(self) -> bool:
            steps = int(self.model.num_timesteps)
            if self._diagnostics is not None:
                self._diagnostics.note_timesteps(steps)
                self._diagnostics.set_phase(PHASE_TRAINING)
            if steps > self._effective_total + self._rollout_batch:
                raise RuntimeError(
                    "Timestep overshoot exceeded one rollout batch: "
                    f"num_timesteps={steps:,} > effective_total="
                    f"{self._effective_total:,} + rollout_batch="
                    f"{self._rollout_batch:,}."
                )
            if steps >= self._effective_total:
                print(
                    "[STOP] Reached effective timestep target "
                    f"({self._effective_total:,}).",
                    flush=True,
                )
                return False
            return True

    return TimestepTargetCallback


@dataclass
class CheckpointPaths:
    """Resolved per-experiment paths used by Step 9 + Step 10 callbacks."""

    experiment_root: Path
    checkpoint_dir: Path
    validation_dir: Path
    logs_dir: Path
    config_snapshots_dir: Path
    latest_model_path: Path
    best_model_path: Path
    best_metadata_path: Path
    resume_metadata_path: Path
    progress_log_path: Path
    checkpoint_log_path: Path
    validation_history_path: Path
    config_snapshot_path: Path

    def ensure_directories(self) -> None:
        for p in (
            self.experiment_root,
            self.checkpoint_dir,
            self.validation_dir,
            self.logs_dir,
            self.config_snapshots_dir,
        ):
            Path(p).mkdir(parents=True, exist_ok=True)


def resolve_checkpoint_paths(config: PPOConfig) -> CheckpointPaths:
    """Build the per-experiment directory layout used by these callbacks."""
    layout = create_experiment_layout(
        config.paths,
        experiment_name=config.experiment_name,
    )
    logs_dir = layout.experiment_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return CheckpointPaths(
        experiment_root=layout.experiment_root,
        checkpoint_dir=layout.checkpoint_dir,
        validation_dir=layout.validation_output_dir,
        logs_dir=logs_dir,
        config_snapshots_dir=layout.config_snapshots_dir,
        latest_model_path=layout.checkpoint_dir / config.checkpoint.latest_filename,
        best_model_path=layout.checkpoint_dir / config.checkpoint.best_filename,
        best_metadata_path=(
            layout.checkpoint_dir / config.checkpoint.best_metadata_filename
        ),
        resume_metadata_path=(
            layout.checkpoint_dir / config.checkpoint.resume_metadata_filename
        ),
        progress_log_path=logs_dir / config.checkpoint.progress_log_filename,
        checkpoint_log_path=logs_dir / config.checkpoint.checkpoint_log_filename,
        validation_history_path=(
            layout.validation_output_dir / config.validation.history_filename
        ),
        config_snapshot_path=layout.default_config_snapshot_path,
    )


def format_checkpoint_step_filename(num_timesteps: int) -> str:
    """Return ``checkpoint_step_<num_timesteps:09d>.zip`` (Step 9 retention key)."""
    if int(num_timesteps) < 0:
        raise ValueError(
            f"num_timesteps must be >= 0, got {num_timesteps}."
        )
    return f"checkpoint_step_{int(num_timesteps):09d}.zip"


def format_checkpoint_milestone_filename(
    milestone_timestep: int, *, width: int = 7
) -> str:
    """Return ``checkpoint_step_<milestone:0{width}d>.zip`` for round-milestone names.

    Cloud-final 1.5M runs use this so periodic checkpoints read as e.g.
    ``checkpoint_step_0250000.zip`` when the first crossing of 250k occurs
    mid-rollout.
    """
    if int(milestone_timestep) < 0:
        raise ValueError(
            f"milestone_timestep must be >= 0, got {milestone_timestep}."
        )
    w = int(width)
    if w <= 0:
        raise ValueError(f"width must be positive, got {width}.")
    return f"checkpoint_step_{int(milestone_timestep):0{w}d}.zip"


def prune_numbered_checkpoints(
    checkpoint_dir: Union[str, Path], *, keep_last_n: int
) -> List[Path]:
    """Delete all but the last ``keep_last_n`` numbered checkpoints.

    Returns the list of files that were deleted. Never touches
    ``latest_model.zip`` or ``best_validation_model.zip``.
    """
    cdir = Path(checkpoint_dir)
    if not cdir.is_dir():
        return []
    numbered = sorted(cdir.glob("checkpoint_step_*.zip"))
    if int(keep_last_n) <= 0:
        # Defensive: don't accidentally wipe everything.
        return []
    if len(numbered) <= int(keep_last_n):
        return []
    to_delete = numbered[: -int(keep_last_n)]
    deleted: List[Path] = []
    for path in to_delete:
        try:
            path.unlink()
            deleted.append(path)
        except OSError:  # pragma: no cover - defensive
            logger.warning(
                "rl.callbacks: failed to delete old checkpoint %s",
                path,
                exc_info=True,
            )
    return deleted


def _atomic_write_json(path: Union[str, Path], payload: Mapping[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    return out


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return _json_safe(value.tolist())
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.integer):
            return int(value)
    except ImportError:  # pragma: no cover - numpy is a hard dep
        pass
    return str(value)


# -----------------------------------------------------------------------------
# Resume helpers
# -----------------------------------------------------------------------------


def resolve_checkpoint_to_load(
    config: PPOConfig,
    *,
    paths: Optional[CheckpointPaths] = None,
) -> Optional[Path]:
    """Resolve the checkpoint to load, in priority order.

    Order: explicit path > best > latest. Returns ``None`` if no resume
    flag is set; raises :class:`FileNotFoundError` when a flag is set but
    the resolved file is missing.
    """
    cp = paths if paths is not None else resolve_checkpoint_paths(config)

    explicit = config.resume.explicit_path
    if explicit is None and config.resume_checkpoint_path is not None:
        explicit = Path(config.resume_checkpoint_path)
    if explicit is not None:
        candidate = Path(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(
                f"resume.explicit_path={candidate} does not exist."
            )
        return candidate

    if bool(config.resume.from_best):
        if not cp.best_model_path.is_file():
            raise FileNotFoundError(
                f"resume_from_best requested but {cp.best_model_path} is "
                "missing. Run training long enough for at least one "
                "validation pass to produce a best model."
            )
        return cp.best_model_path

    if bool(config.resume.from_latest):
        if not cp.latest_model_path.is_file():
            raise FileNotFoundError(
                f"resume_from_latest requested but {cp.latest_model_path} is "
                "missing."
            )
        return cp.latest_model_path

    return None


def remaining_timesteps_for_resume(
    config: PPOConfig,
    *,
    already_trained: int,
    requested_total: Optional[int] = None,
) -> int:
    """Return how many *more* timesteps to train.

    ``config.total_timesteps`` is treated as the **final target** for the
    whole run, not "extra steps after resume". Pass ``requested_total``
    explicitly to override the resolved target for one call.
    """
    if int(already_trained) < 0:
        raise ValueError(
            f"already_trained must be >= 0, got {already_trained}."
        )
    target = (
        int(requested_total)
        if requested_total is not None
        else (
            int(config.sb3_total_timesteps_target)
            if config.sb3_total_timesteps_target is not None
            else (
                int(config.total_timesteps)
                if config.total_timesteps is not None
                else (
                    int(config.effective_total_timesteps())
                    if config.effective_total_timesteps() is not None
                    else 0
                )
            )
        )
    )
    if target <= 0:
        raise ValueError(
            "Could not resolve a positive total_timesteps target for resume; "
            "set PPOConfig.total_timesteps explicitly."
        )
    remaining = target - int(already_trained)
    return max(0, int(remaining))


def write_resume_metadata(
    config: PPOConfig,
    *,
    paths: CheckpointPaths,
    num_timesteps: int,
    checkpoint_path: Union[str, Path],
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write the ``resume_metadata.json`` snapshot."""
    payload: Dict[str, Any] = {
        "num_timesteps": int(num_timesteps),
        "checkpoint_path": str(checkpoint_path),
        "experiment_name": config.experiment_name,
        "run_mode": config.run_mode,
        "n_envs": config.effective_n_envs(),
        "n_steps": config.effective_n_steps(),
        "total_timesteps_target": (
            int(config.sb3_total_timesteps_target)
            if config.sb3_total_timesteps_target is not None
            else (
                int(config.total_timesteps)
                if config.total_timesteps is not None
                else config.effective_total_timesteps()
            )
        ),
        "seed": config._effective_seed(),
        "ppo_hyperparameters": {
            "learning_rate": float(config.hyperparams.learning_rate),
            "gamma": float(config.hyperparams.gamma),
            "gae_lambda": float(config.hyperparams.gae_lambda),
            "clip_range": float(config.hyperparams.clip_range),
            "ent_coef": float(config.hyperparams.ent_coef),
            "vf_coef": float(config.hyperparams.vf_coef),
            "max_grad_norm": float(config.hyperparams.max_grad_norm),
            "target_kl": float(config.hyperparams.target_kl),
            "batch_size": int(config.hyperparams.batch_size),
            "n_epochs": int(config.hyperparams.n_epochs),
            "rollout_total_batch_size": int(
                config.hyperparams.rollout_total_batch_size
            ),
        },
        "frame_stack_length": int(config.observation.frame_stack_length),
        "stacked_obs_dim": int(config.observation.stacked_obs_dim),
        "action_dim": int(config.action.action_dim),
        "action_bounds": {
            "basal_multiplier_low": float(config.action.basal_multiplier_low),
            "basal_multiplier_high": float(config.action.basal_multiplier_high),
            "micro_bolus_low": float(config.action.micro_bolus_low),
            "micro_bolus_high": float(config.action.micro_bolus_high),
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_snapshot_path": str(paths.config_snapshot_path),
    }
    if extra:
        payload["extra"] = _json_safe(dict(extra))
    return _atomic_write_json(paths.resume_metadata_path, payload)


# -----------------------------------------------------------------------------
# Progress helpers
# -----------------------------------------------------------------------------


def _format_elapsed(seconds: float) -> str:
    if not (seconds >= 0 and seconds == seconds):  # NaN-safe
        return "00:00:00"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _append_progress_line(path: Optional[Path], line: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line.rstrip("\n") + "\n")


def _emit_progress(
    *,
    line: str,
    log_to_console: bool,
    log_path: Optional[Path],
) -> None:
    if log_to_console:
        print(line, flush=True)
    logger.info("rl.callbacks: %s", line)
    if log_path is not None:
        _append_progress_line(log_path, line)


# -----------------------------------------------------------------------------
# Validation history / artifact writers
# -----------------------------------------------------------------------------


_VALIDATION_HISTORY_FIELDS: Sequence[str] = (
    "num_timesteps",
    "timestamp_utc",
    "validation_score",
    "best_checkpoint_updates_enabled",
    "min_best_checkpoint_timestep",
    "eligible_for_best_checkpoint",
    "is_best_validation_model",
    "best_validation_score_so_far",
    "best_validation_model_path",
    "best_update_skipped_reason",
    *DEFAULT_AGGREGATE_KEYS,
)


def write_validation_history_row(
    history_path: Union[str, Path],
    row: Mapping[str, Any],
    *,
    fields: Sequence[str] = _VALIDATION_HISTORY_FIELDS,
) -> Path:
    """Append one row to ``validation_history.csv`` (writes header on first call)."""
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=list(fields), extrasaction="ignore"
        )
        if new_file:
            writer.writeheader()
        # Coerce non-primitive values for clean CSV output.
        clean_row: Dict[str, Any] = {}
        for k in fields:
            val = row.get(k)
            if val is None:
                clean_row[k] = ""
                continue
            if isinstance(val, bool):
                clean_row[k] = int(val)
            elif isinstance(val, (int, float, str)):
                clean_row[k] = val
            else:
                clean_row[k] = str(val)
        writer.writerow(clean_row)
    return path


def write_validation_run_artifacts(
    *,
    validation_dir: Union[str, Path],
    num_timesteps: int,
    rows: Sequence[Mapping[str, Any]],
    aggregate: Mapping[str, Any],
    score: float,
    score_mode: str,
    is_best: bool,
    best_score: Optional[float],
    json_template: str,
    csv_template: str,
    per_episode_fields: Sequence[str] = DEFAULT_PER_EPISODE_FIELDS,
    min_best_checkpoint_timestep: int = 0,
    eligible_for_best_checkpoint: bool = True,
    is_best_validation_model: Optional[bool] = None,
    best_validation_model_path: str = "",
    best_checkpoint_updates_enabled: bool = True,
    best_update_skipped_reason: str = "",
) -> Dict[str, Path]:
    """Write per-run JSON (rows + aggregate) and CSV (per-episode rows)."""
    vdir = Path(validation_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    json_path = vdir / json_template.format(steps=int(num_timesteps))
    csv_path = vdir / csv_template.format(steps=int(num_timesteps))

    ib = (
        bool(is_best_validation_model)
        if is_best_validation_model is not None
        else bool(is_best)
    )
    payload = {
        "num_timesteps": int(num_timesteps),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "validation_score": _json_safe(score),
        "score_mode": str(score_mode),
        "is_best": bool(ib),
        "is_best_validation_model": bool(ib),
        "best_checkpoint_updates_enabled": bool(
            best_checkpoint_updates_enabled
        ),
        "min_best_checkpoint_timestep": int(min_best_checkpoint_timestep),
        "eligible_for_best_checkpoint": bool(eligible_for_best_checkpoint),
        "best_update_skipped_reason": str(best_update_skipped_reason),
        "best_validation_score_so_far": _json_safe(best_score),
        "best_validation_model_path": str(best_validation_model_path),
        "n_episodes": int(len(rows)),
        "aggregate": _json_safe(dict(aggregate)),
        "episodes": [_json_safe(dict(r)) for r in rows],
    }
    _atomic_write_json(json_path, payload)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=list(per_episode_fields), extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            clean = {}
            for key in per_episode_fields:
                val = row.get(key)
                if val is None:
                    clean[key] = ""
                elif isinstance(val, bool):
                    clean[key] = int(val)
                elif isinstance(val, (int, float, str)):
                    clean[key] = val
                else:
                    clean[key] = str(val)
            writer.writerow(clean)

    return {"json": json_path, "csv": csv_path}


# -----------------------------------------------------------------------------
# Validation env factory builder (default uses env_factory.make_env)
# -----------------------------------------------------------------------------


def build_validation_env_factory(
    config: PPOConfig,
    *,
    log_dir: Optional[Union[str, Path]] = None,
    use_action_logging: Optional[bool] = None,
    use_frame_stack: bool = True,
) -> Callable[[], Any]:
    """Return a thunk that builds one deterministic single validation env.

    Uses split=``config.validation.split`` (default ``"validation"``),
    ``rank=0``, ``n_envs=1``. Frame stacking is on by default so the env
    emits the 672-D observation PPO expects. Action logging is disabled
    unless explicitly enabled via ``config.validation.action_logging`` or
    the keyword argument.
    """
    from src.rl.env_factory import make_env

    use_logging = (
        bool(config.validation.action_logging)
        if use_action_logging is None
        else bool(use_action_logging)
    )
    log_dir_path = Path(log_dir) if log_dir is not None else None
    base_seed = int(config._effective_seed())

    def _factory() -> Any:
        thunk = make_env(
            config,
            split=str(config.validation.split),
            rank=0,
            n_envs=1,
            seed=base_seed,
            use_frame_stack=use_frame_stack,
            use_action_logging=use_logging,
            log_dir=log_dir_path,
        )
        return thunk()

    return _factory


# -----------------------------------------------------------------------------
# Validation callback core (loop + best-model selection)
# -----------------------------------------------------------------------------


@dataclass
class ValidationOutcome:
    num_timesteps: int
    score: float
    is_best: bool
    best_score: Optional[float]
    best_model_path: Optional[Path]
    aggregate: Mapping[str, Any]
    rows: Sequence[Mapping[str, Any]]
    json_path: Optional[Path] = None
    csv_path: Optional[Path] = None
    eligible_for_best_checkpoint: bool = True
    is_best_validation_model: bool = False
    best_checkpoint_updates_enabled: bool = True
    best_update_skipped_reason: str = ""


def _resolve_validation_episode_count(
    config: PPOConfig,
) -> Optional[int]:
    """Return ``int`` for a fixed count or ``None`` for "all validation pairs"."""
    n = config.validation.n_episodes
    if n is None:
        return None
    if isinstance(n, str):
        if n.lower() in ("all", "all_validation_pairs"):
            return None
        try:
            return max(1, int(n))
        except ValueError:
            return None
    if isinstance(n, int):
        return max(1, int(n))
    return None


def _count_validation_pairs(config: PPOConfig) -> int:
    from src.rl.env_factory import load_patient_day_pairs

    pairs = load_patient_day_pairs(config, str(config.validation.split))
    return len(pairs)


def _run_validation_rollout_with_episodes(
    env_factory: Callable[[], Any],
    model: Any,
    *,
    n_episodes: int,
    deterministic: bool = True,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run ``n_episodes`` validation episodes on a single env (advancing strides).

    Reuses one env across episodes so the per-rank
    :class:`PatientDayAssigner` advances 0, 1, 2, ... over the validation
    split deterministically.
    """
    env = env_factory()
    rows: List[Dict[str, Any]] = []
    try:
        for ep in range(int(n_episodes)):
            metrics = run_validation_episode(
                env,
                model,
                deterministic=deterministic,
                episode_index=ep,
            )
            rows.append(metrics.to_row())
    finally:
        try:
            env.close()
        except Exception:  # pragma: no cover - defensive
            logger.warning(
                "rl.callbacks: error while closing validation env",
                exc_info=True,
            )
    return rows, aggregate_validation_metrics(rows)


# -----------------------------------------------------------------------------
# Callback classes
# -----------------------------------------------------------------------------


def _make_numerical_emergency_callback_class() -> Any:
    BaseCallback = _import_base_callback()

    class NumericalEmergencyStopCallback(BaseCallback):  # type: ignore[misc]
        """Step 11: stop training only on NaN / Inf numerical failures.

        Validation metrics are *never* used here. Bad TIR, TBR, failure
        rates, or shield intervention rates only feed checkpoint
        selection; they do not abort the run.

        On any of the following non-finite events the callback saves an
        emergency checkpoint, writes an emergency metadata JSON, prints
        a loud message, appends to ``logs/progress.log``, and returns
        ``False`` to stop SB3:

        - NaN / Inf in ``rewards`` (``self.locals['rewards']``).
        - NaN / Inf in ``actions`` (``self.locals['actions']``).
        - NaN / Inf in ``new_obs`` / ``observations``
          (``self.locals['new_obs']`` or ``self.locals['observations']``).
        - NaN / Inf in any ``info[key]`` for
          ``key in (glucose, glucose_mgdl, iob, iob_u, raw_action,
          safe_action, delivered_action, reward,
          raw_basal_multiplier, raw_micro_bolus, safe_basal_multiplier,
          safe_micro_bolus, scheduled_basal_u_per_h, insulin_u_per_h,
          total_insulin_u_this_step)``.
        - ``info["solver_failed"] is True`` -- treated as a numerical
          solver crash, not a clinical metric.
        - NaN / Inf in any model parameter (every
          ``emergency_model_param_check_freq_steps`` env timesteps,
          when :attr:`PPOEmergencyStopConfig.emergency_check_model_params`).
        """

        def __init__(
            self,
            config: PPOConfig,
            paths: CheckpointPaths,
            *,
            run_start_time: Optional[float] = None,
            progress_callback: Optional[Any] = None,
            verbose: int = 0,
        ) -> None:
            super().__init__(verbose=int(verbose))
            self._config = config
            self._paths = paths
            self._stop_on_nan = bool(config.emergency_stop.stop_on_nan)
            self._stop_on_inf = bool(config.emergency_stop.stop_on_inf)
            self._save_emergency_checkpoint = bool(
                config.emergency_stop.emergency_checkpoint_enabled
            )
            self._check_model_params = bool(
                config.emergency_stop.emergency_check_model_params
            )
            self._param_check_freq = max(
                1,
                int(
                    config.emergency_stop.emergency_model_param_check_freq_steps
                ),
            )
            self._next_param_check_step = self._param_check_freq
            self._run_start_time = run_start_time
            self._progress_callback = progress_callback
            self._triggered: bool = False
            self._trigger_reason: Optional[str] = None
            self._trigger_field: Optional[str] = None
            self._trigger_value_type: Optional[str] = None
            self._emergency_checkpoint_path: Optional[Path] = None
            self._emergency_metadata_path: Optional[Path] = None

        # ---- public state ------------------------------------------------

        @property
        def triggered(self) -> bool:
            return bool(self._triggered)

        @property
        def trigger_field(self) -> Optional[str]:
            return self._trigger_field

        @property
        def trigger_value_type(self) -> Optional[str]:
            return self._trigger_value_type

        @property
        def emergency_checkpoint_path(self) -> Optional[Path]:
            return self._emergency_checkpoint_path

        @property
        def emergency_metadata_path(self) -> Optional[Path]:
            return self._emergency_metadata_path

        # ---- training hooks ---------------------------------------------

        def _on_training_start(self) -> None:
            self._paths.ensure_directories()
            if self._run_start_time is None:
                self._run_start_time = time.time()

        def _on_step(self) -> bool:
            if not bool(self._config.emergency_stop.enabled):
                return True
            if not (self._stop_on_nan or self._stop_on_inf):
                return True

            locals_dict = self.locals or {}

            reason = self._scan_locals(locals_dict)
            if reason is None:
                reason = self._scan_infos(locals_dict.get("infos"))
            if reason is None and self._check_model_params:
                steps = int(self.model.num_timesteps)
                if steps >= self._next_param_check_step:
                    reason = self._scan_model_params()
                    while self._next_param_check_step <= steps:
                        self._next_param_check_step += self._param_check_freq

            if reason is None:
                return True

            field_name, value_type, env_rank, info_for_meta = reason
            self._trigger(
                field_name=field_name,
                value_type=value_type,
                env_rank=env_rank,
                info_for_meta=info_for_meta,
            )
            return False

        # ---- detection helpers ------------------------------------------

        def _scan_locals(
            self, locals_dict: Mapping[str, Any]
        ) -> Optional[
            Tuple[str, str, Optional[int], Optional[Mapping[str, Any]]]
        ]:
            for key in ("rewards", "actions", "new_obs", "observations"):
                if key not in locals_dict:
                    continue
                val = locals_dict.get(key)
                tag = scan_value_for_naninf(
                    val,
                    stop_on_nan=self._stop_on_nan,
                    stop_on_inf=self._stop_on_inf,
                )
                if tag is not None:
                    rank = self._first_naninf_rank(val)
                    return (key, tag, rank, None)
            return None

        def _scan_infos(
            self, infos: Any
        ) -> Optional[
            Tuple[str, str, Optional[int], Optional[Mapping[str, Any]]]
        ]:
            if infos is None:
                return None
            try:
                infos_iter = list(infos)
            except TypeError:
                return None
            for rank, info in enumerate(infos_iter):
                if not isinstance(info, Mapping):
                    continue
                if bool(info.get("solver_failed")):
                    return (
                        "info.solver_failed",
                        "solver_failure",
                        rank,
                        dict(info),
                    )
                for info_field in _EMERGENCY_INFO_FIELDS_TO_SCAN:
                    if info_field not in info:
                        continue
                    tag = scan_value_for_naninf(
                        info[info_field],
                        stop_on_nan=self._stop_on_nan,
                        stop_on_inf=self._stop_on_inf,
                    )
                    if tag is not None:
                        return (
                            f"info.{info_field}",
                            tag,
                            rank,
                            dict(info),
                        )
            return None

        def _scan_model_params(
            self,
        ) -> Optional[
            Tuple[str, str, Optional[int], Optional[Mapping[str, Any]]]
        ]:
            try:
                import torch
            except ImportError:  # pragma: no cover - torch is a hard dep
                return None
            policy = getattr(self.model, "policy", None)
            if policy is None:
                return None
            try:
                named = list(policy.named_parameters())
            except Exception:  # pragma: no cover - defensive
                return None
            for name, param in named:
                try:
                    finite = bool(torch.isfinite(param).all().item())
                except Exception:  # pragma: no cover - defensive
                    finite = True
                if not finite:
                    nan_present = False
                    inf_present = False
                    try:
                        nan_present = bool(torch.isnan(param).any().item())
                        inf_present = bool(torch.isinf(param).any().item())
                    except Exception:  # pragma: no cover - defensive
                        pass
                    if self._stop_on_nan and nan_present:
                        return (f"model.{name}", "NaN", None, None)
                    if self._stop_on_inf and inf_present:
                        return (f"model.{name}", "Inf", None, None)
            # Also scan losses if SB3 logger has them.
            try:
                logger_obj = getattr(self.model, "logger", None)
                values = getattr(logger_obj, "name_to_value", None)
                if isinstance(values, Mapping):
                    for key, val in values.items():
                        if not isinstance(key, str):
                            continue
                        if "loss" not in key.lower():
                            continue
                        tag = scan_value_for_naninf(
                            val,
                            stop_on_nan=self._stop_on_nan,
                            stop_on_inf=self._stop_on_inf,
                        )
                        if tag is not None:
                            return (f"loss.{key}", tag, None, None)
            except Exception:  # pragma: no cover - defensive
                pass
            return None

        def _first_naninf_rank(self, value: Any) -> Optional[int]:
            try:
                import numpy as np

                arr = np.asarray(value)
                if arr.ndim == 0:
                    return None
                # Reduce to per-rank flat finite check.
                bad = ~np.isfinite(
                    arr.astype(np.float64, copy=False)
                ).reshape(arr.shape[0], -1).all(axis=1)
                idx = np.argmax(bad)
                if not bool(bad[idx]):
                    return None
                return int(idx)
            except Exception:  # pragma: no cover - defensive
                return None

        # ---- trigger -----------------------------------------------------

        def _trigger(
            self,
            *,
            field_name: str,
            value_type: str,
            env_rank: Optional[int],
            info_for_meta: Optional[Mapping[str, Any]],
        ) -> None:
            self._triggered = True
            self._trigger_field = field_name
            self._trigger_value_type = value_type
            num_timesteps = int(getattr(self.model, "num_timesteps", 0))
            elapsed = (
                time.time() - self._run_start_time
                if self._run_start_time is not None
                else None
            )

            patient_id = day_id = pair_id = None
            episode_index = timestep_within_episode = None
            if info_for_meta is not None:
                patient_id = info_for_meta.get("patient_id")
                day_id = info_for_meta.get("day_id")
                pair_id = info_for_meta.get("pair_id")
                ep_idx = info_for_meta.get("episode_index")
                episode_index = (
                    int(ep_idx) if isinstance(ep_idx, (int, float)) else None
                )
                t_within = info_for_meta.get("timestep")
                timestep_within_episode = (
                    int(t_within)
                    if isinstance(t_within, (int, float))
                    else None
                )

            ckpt_path = self._save_emergency_checkpoint_now(num_timesteps)
            self._emergency_checkpoint_path = ckpt_path
            try:
                metadata_path = self._write_emergency_metadata_now(
                    num_timesteps=num_timesteps,
                    detected_field=field_name,
                    detected_value_type=value_type,
                    env_rank=env_rank,
                    patient_id=patient_id,
                    day_id=day_id,
                    pair_id=pair_id,
                    episode_index=episode_index,
                    timestep_within_episode=timestep_within_episode,
                    emergency_checkpoint_path=ckpt_path,
                    elapsed_seconds=elapsed,
                )
                self._emergency_metadata_path = metadata_path
            except Exception:  # pragma: no cover - defensive
                logger.warning(
                    "rl.callbacks: failed to write emergency metadata",
                    exc_info=True,
                )

            self._announce(
                field_name=field_name,
                value_type=value_type,
                env_rank=env_rank,
                num_timesteps=num_timesteps,
                emergency_checkpoint_path=ckpt_path,
            )

        def _save_emergency_checkpoint_now(
            self, num_timesteps: int
        ) -> Optional[Path]:
            if not self._save_emergency_checkpoint:
                return None
            template = str(
                self._config.emergency_stop.emergency_filename_template
            )
            filename = format_emergency_checkpoint_filename(
                num_timesteps, template=template
            )
            target = self._paths.checkpoint_dir / filename
            try:
                _ppo_model_save_pickling_safe(self.model, target.with_suffix(""))
                if not target.is_file():
                    appended = target.with_suffix(".zip")
                    if appended.is_file():
                        target = appended
                return target
            except Exception:  # pragma: no cover - defensive
                logger.error(
                    "rl.callbacks: failed to save emergency checkpoint at %s; "
                    "stopping training anyway.",
                    target,
                    exc_info=True,
                )
                print(
                    f"[EMERGENCY STOP] Failed to save emergency checkpoint "
                    f"at {target}. Stopping anyway.",
                    flush=True,
                )
                return None

        def _write_emergency_metadata_now(
            self,
            *,
            num_timesteps: int,
            detected_field: str,
            detected_value_type: str,
            env_rank: Optional[int],
            patient_id: Optional[Any],
            day_id: Optional[Any],
            pair_id: Optional[Any],
            episode_index: Optional[int],
            timestep_within_episode: Optional[int],
            emergency_checkpoint_path: Optional[Path],
            elapsed_seconds: Optional[float],
        ) -> Path:
            template = str(
                self._config.emergency_stop.emergency_metadata_template
            )
            filename = format_emergency_metadata_filename(
                num_timesteps, template=template
            )
            metadata_path = self._paths.checkpoint_dir / filename
            return write_emergency_metadata(
                metadata_path=metadata_path,
                config=self._config,
                num_timesteps=num_timesteps,
                detected_field=detected_field,
                detected_value_type=detected_value_type,
                env_rank=env_rank,
                patient_id=patient_id,
                day_id=day_id,
                pair_id=pair_id,
                episode_index=episode_index,
                timestep_within_episode=timestep_within_episode,
                latest_checkpoint_path=self._paths.latest_model_path,
                emergency_checkpoint_path=emergency_checkpoint_path,
                elapsed_seconds=elapsed_seconds,
            )

        def _announce(
            self,
            *,
            field_name: str,
            value_type: str,
            env_rank: Optional[int],
            num_timesteps: int,
            emergency_checkpoint_path: Optional[Path],
        ) -> None:
            rank_str = (
                f" from env rank {env_rank}"
                if env_rank is not None
                else ""
            )
            ckpt_str = (
                f"\nEmergency checkpoint saved to: {emergency_checkpoint_path}"
                if emergency_checkpoint_path is not None
                else "\nEmergency checkpoint NOT saved (see log)."
            )
            line = (
                "[EMERGENCY STOP]\n"
                f"Numerical failure detected at timestep {num_timesteps:,}.\n"
                f"Reason: {value_type} detected in {field_name}{rank_str}."
                f"{ckpt_str}"
            )
            print(line, flush=True)
            logger.error("rl.callbacks: %s", line.replace("\n", " | "))
            log_path = (
                self._paths.progress_log_path
                if bool(self._config.progress.log_to_file)
                else None
            )
            if log_path is not None:
                try:
                    _append_progress_line(log_path, line)
                except Exception:  # pragma: no cover - defensive
                    pass

    return NumericalEmergencyStopCallback


def _make_progress_callback_class() -> Any:
    BaseCallback = _import_base_callback()

    class ProgressUpdateCallback(BaseCallback):  # type: ignore[misc]
        """Step 9: milestone-only progress updates to stdout + log file."""

        def __init__(
            self,
            config: PPOConfig,
            paths: CheckpointPaths,
            *,
            total_timesteps: int,
            verbose: int = 0,
        ) -> None:
            super().__init__(verbose=int(verbose))
            self._config = config
            self._paths = paths
            self._total_timesteps = int(total_timesteps)
            self._interval = int(
                config.resolve_progress_interval(int(total_timesteps))
            )
            self._next_step = self._interval
            self._start_time: Optional[float] = None
            self._log_to_console = bool(config.progress.log_to_console)
            self._log_path = (
                paths.progress_log_path
                if bool(config.progress.log_to_file)
                else None
            )
            self._last_validation_score: Optional[float] = None
            self._best_validation_score: Optional[float] = None
            self._latest_checkpoint_path: Optional[Path] = None

        # External hooks the other callbacks use to thread state through.
        def note_checkpoint_saved(self, checkpoint_path: Path) -> None:
            self._latest_checkpoint_path = Path(checkpoint_path)

        def note_validation_finished(
            self,
            *,
            validation_score: float,
            best_score: Optional[float],
        ) -> None:
            self._last_validation_score = float(validation_score)
            if best_score is not None:
                self._best_validation_score = float(best_score)

        def _on_training_start(self) -> None:
            self._start_time = time.time()
            n_envs = self._config.effective_n_envs()
            n_steps = self._config.effective_n_steps()
            line = (
                f"[TRAIN] Starting run: target={self._total_timesteps:,} steps | "
                f"run_mode={self._config.run_mode} | "
                f"n_envs={n_envs} | n_steps={n_steps} | "
                f"interval={self._interval:,}"
            )
            _emit_progress(
                line=line,
                log_to_console=self._log_to_console,
                log_path=self._log_path,
            )

        def _on_step(self) -> bool:
            if not bool(self._config.progress.enabled):
                return True
            if not bool(
                getattr(self._config.progress, "verbose_interval_progress", False)
            ):
                return True
            steps = int(self.model.num_timesteps)
            if steps < self._next_step:
                return True
            elapsed = (
                (time.time() - self._start_time)
                if self._start_time is not None
                else 0.0
            )
            speed = (steps / elapsed) if elapsed > 0 else float("nan")
            pct = (
                100.0 * steps / self._total_timesteps
                if self._total_timesteps > 0
                else 0.0
            )
            n_envs = self._config.effective_n_envs()
            n_steps = self._config.effective_n_steps()
            extras: List[str] = []
            if self._latest_checkpoint_path is not None:
                extras.append(f"latest_ckpt={self._latest_checkpoint_path.name}")
            if self._last_validation_score is not None:
                extras.append(
                    f"val_score={self._last_validation_score:.3f}"
                )
            if self._best_validation_score is not None:
                extras.append(
                    f"best_val_score={self._best_validation_score:.3f}"
                )
            line = (
                f"[TRAIN] {steps:,} / {self._total_timesteps:,} steps "
                f"({pct:0.1f}%) | elapsed {_format_elapsed(elapsed)} | "
                f"{speed:.1f} steps/s | n_envs={n_envs} | n_steps={n_steps}"
            )
            if extras:
                line += " | " + " | ".join(extras)
            _emit_progress(
                line=line,
                log_to_console=self._log_to_console,
                log_path=self._log_path,
            )
            while self._next_step <= steps:
                self._next_step += self._interval
            return True

        def _on_training_end(self) -> None:
            steps = int(getattr(self.model, "num_timesteps", 0))
            elapsed = (
                (time.time() - self._start_time)
                if self._start_time is not None
                else 0.0
            )
            line = (
                f"[TRAIN] Finished: {steps:,} steps in "
                f"{_format_elapsed(elapsed)}."
            )
            _emit_progress(
                line=line,
                log_to_console=self._log_to_console,
                log_path=self._log_path,
            )

    return ProgressUpdateCallback


def _make_hundred_k_progress_callback_class() -> Any:
    BaseCallback = _import_base_callback()

    class HundredKTimestepProgressCallback(BaseCallback):  # type: ignore[misc]
        """Print ``[PROGRESS] Completed …`` at each crossed 100k ``num_timesteps``."""

        _MILESTONE: int = 100_000

        def __init__(
            self,
            config: PPOConfig,
            paths: CheckpointPaths,
            *,
            total_timesteps: int,
            verbose: int = 0,
        ) -> None:
            super().__init__(verbose=int(verbose))
            self._config = config
            self._paths = paths
            self._total_timesteps = int(total_timesteps)
            self._last_printed_milestone: int = 0
            self._start_time: Optional[float] = None
            self._log_to_console = bool(config.progress.log_to_console)
            self._log_path = (
                paths.progress_log_path
                if bool(config.progress.log_to_file)
                else None
            )

        def _on_training_start(self) -> None:
            self._start_time = time.time()

        def _on_step(self) -> bool:
            if not bool(
                getattr(self._config.progress, "hundred_k_progress_enabled", True)
            ):
                return True
            steps = int(self.model.num_timesteps)
            m = int(self._MILESTONE)
            highest = (steps // m) * m
            if highest <= self._last_printed_milestone or highest <= 0:
                return True
            elapsed = (
                (time.time() - self._start_time)
                if self._start_time is not None
                else 0.0
            )
            speed = (steps / elapsed) if elapsed > 0 else float("nan")
            n_envs = self._config.effective_n_envs()
            n_steps = self._config.effective_n_steps()
            line = (
                f"[PROGRESS] Completed {highest:,} timesteps | "
                f"elapsed {_format_elapsed(elapsed)} | "
                f"speed {speed:.0f} steps/s | n_envs={n_envs} | "
                f"n_steps={n_steps}"
            )
            _emit_progress(
                line=line,
                log_to_console=self._log_to_console,
                log_path=self._log_path,
            )
            self._last_printed_milestone = highest
            return True

    return HundredKTimestepProgressCallback


def _make_checkpoint_callback_class() -> Any:
    BaseCallback = _import_base_callback()

    class PeriodicCheckpointCallback(BaseCallback):  # type: ignore[misc]
        """Step 9: latest + numbered SB3 checkpoints with retention."""

        def __init__(
            self,
            config: PPOConfig,
            paths: CheckpointPaths,
            *,
            progress_callback: Optional[Any] = None,
            diagnostics: Optional[Any] = None,
            verbose: int = 0,
        ) -> None:
            super().__init__(verbose=int(verbose))
            self._config = config
            self._paths = paths
            self._freq = int(config.checkpoint.checkpoint_freq_steps)
            ms = getattr(
                config.checkpoint, "milestone_checkpoint_steps", None
            )
            if ms:
                self._ckpt_milestones: Optional[Tuple[int, ...]] = tuple(
                    sorted(int(x) for x in ms)
                )
                self._ckpt_mi = 0
            else:
                self._ckpt_milestones = None
                self._ckpt_mi = 0
            self._next_checkpoint_step = self._freq
            self._progress_callback = progress_callback
            self._diagnostics = diagnostics

        def _on_training_start(self) -> None:
            self._paths.ensure_directories()
            try:
                save_ppo_config_snapshot(
                    self._config, self._paths.config_snapshot_path
                )
            except Exception:  # pragma: no cover - defensive
                logger.warning(
                    "rl.callbacks: failed to save config snapshot at %s",
                    self._paths.config_snapshot_path,
                    exc_info=True,
                )

        def _on_step(self) -> bool:
            if not bool(self._config.checkpoint.enabled):
                return True
            steps = int(self.model.num_timesteps)
            if self._ckpt_milestones is not None:
                while (
                    self._ckpt_mi < len(self._ckpt_milestones)
                    and steps >= self._ckpt_milestones[self._ckpt_mi]
                ):
                    mlab = int(self._ckpt_milestones[self._ckpt_mi])
                    self._ckpt_mi += 1
                    self._save_now(steps, milestone_label=mlab)
                return True
            if steps < self._next_checkpoint_step:
                return True
            self._save_now(steps)
            while self._next_checkpoint_step <= steps:
                self._next_checkpoint_step += self._freq
            return True

        def _save_now(
            self,
            num_timesteps: int,
            *,
            milestone_label: Optional[int] = None,
        ) -> None:
            if self._diagnostics is not None:
                self._diagnostics.set_phase(PHASE_CHECKPOINTING)
            t0 = time.perf_counter()
            try:
                self._save_now_inner(num_timesteps, milestone_label=milestone_label)
            except Exception:
                logger.error(
                    "rl.callbacks: checkpoint save failed at %s timesteps",
                    num_timesteps,
                    exc_info=True,
                )
                raise
            finally:
                dt = time.perf_counter() - t0
                if self._diagnostics is not None:
                    self._diagnostics.add_checkpoint_time(dt)
                label_note = (
                    f"milestone={milestone_label}"
                    if milestone_label is not None
                    else f"steps={num_timesteps}"
                )
                timer_line = (
                    f"[TIMER] checkpoint ({label_note}) took {dt:.3f}s"
                )
                log_path = (
                    self._paths.progress_log_path
                    if bool(self._config.progress.log_to_file)
                    else None
                )
                _emit_progress(
                    line=timer_line,
                    log_to_console=bool(self._config.progress.log_to_console),
                    log_path=log_path,
                )

        def _save_now_inner(
            self,
            num_timesteps: int,
            *,
            milestone_label: Optional[int] = None,
        ) -> None:
            saved_paths: List[Path] = []
            if bool(self._config.checkpoint.save_latest_checkpoint):
                latest = self._paths.latest_model_path
                _ppo_model_save_pickling_safe(self.model, latest.with_suffix(""))
                if not latest.is_file():
                    # SB3 appends '.zip' if the path has no suffix.
                    appended = latest.with_suffix(".zip")
                    if appended.is_file():
                        latest = appended
                saved_paths.append(latest)
                self._log_checkpoint(latest, num_timesteps, "latest")
                if self._progress_callback is not None:
                    try:
                        self._progress_callback.note_checkpoint_saved(latest)
                    except Exception:  # pragma: no cover - defensive
                        pass
            if bool(self._config.checkpoint.save_numbered_checkpoints):
                if milestone_label is not None:
                    fname = format_checkpoint_milestone_filename(
                        int(milestone_label)
                    )
                else:
                    fname = format_checkpoint_step_filename(num_timesteps)
                numbered = self._paths.checkpoint_dir / fname
                _ppo_model_save_pickling_safe(self.model, numbered.with_suffix(""))
                if not numbered.is_file():
                    appended = numbered.with_suffix(".zip")
                    if appended.is_file():
                        numbered = appended
                saved_paths.append(numbered)
                self._log_checkpoint(numbered, num_timesteps, "numbered")

            try:
                write_resume_metadata(
                    self._config,
                    paths=self._paths,
                    num_timesteps=num_timesteps,
                    checkpoint_path=(
                        saved_paths[0] if saved_paths else self._paths.latest_model_path
                    ),
                )
            except Exception:  # pragma: no cover - defensive
                logger.warning(
                    "rl.callbacks: failed to write resume metadata",
                    exc_info=True,
                )

            if (
                bool(self._config.checkpoint.save_numbered_checkpoints)
                and int(self._config.checkpoint.keep_last_n_checkpoints) > 0
            ):
                deleted = prune_numbered_checkpoints(
                    self._paths.checkpoint_dir,
                    keep_last_n=int(
                        self._config.checkpoint.keep_last_n_checkpoints
                    ),
                )
                if deleted:
                    logger.info(
                        "rl.callbacks: pruned %d old checkpoints (%s)",
                        len(deleted),
                        ", ".join(p.name for p in deleted),
                    )

        def _log_checkpoint(
            self, path: Path, num_timesteps: int, kind: str
        ) -> None:
            line = (
                f"[CKPT] Saved {kind} checkpoint at {num_timesteps:,} steps: "
                f"{path}"
            )
            log_path = (
                self._paths.progress_log_path
                if bool(self._config.progress.log_to_file)
                else None
            )
            _emit_progress(
                line=line,
                log_to_console=bool(self._config.progress.log_to_console),
                log_path=log_path,
            )
            self._append_checkpoint_log_row(path, num_timesteps, kind)

        def _append_checkpoint_log_row(
            self, path: Path, num_timesteps: int, kind: str
        ) -> None:
            log_path = self._paths.checkpoint_log_path
            log_path.parent.mkdir(parents=True, exist_ok=True)
            new_file = not log_path.exists()
            try:
                with log_path.open("a", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    if new_file:
                        writer.writerow(
                            ("num_timesteps", "kind", "path", "timestamp_utc")
                        )
                    writer.writerow(
                        (
                            int(num_timesteps),
                            kind,
                            str(path),
                            datetime.now(timezone.utc).isoformat(),
                        )
                    )
            except OSError:  # pragma: no cover - defensive
                logger.warning(
                    "rl.callbacks: failed to append checkpoint log row",
                    exc_info=True,
                )

    return PeriodicCheckpointCallback


def _make_validation_callback_class() -> Any:
    BaseCallback = _import_base_callback()

    class ValidationCallback(BaseCallback):  # type: ignore[misc]
        """Step 10: deterministic validation + best-model selection."""

        def __init__(
            self,
            config: PPOConfig,
            paths: CheckpointPaths,
            *,
            env_factory: Optional[Callable[[], Any]] = None,
            n_episodes_override: Optional[int] = None,
            progress_callback: Optional[Any] = None,
            diagnostics: Optional[Any] = None,
            strict_tensorboard_validation: bool = False,
            verbose: int = 0,
        ) -> None:
            super().__init__(verbose=int(verbose))
            self._config = config
            self._paths = paths
            self._env_factory = env_factory
            self._freq = int(config.validation.validation_freq_steps)
            vms = getattr(
                config.validation, "milestone_validation_steps", None
            )
            if vms:
                self._val_milestones: Optional[Tuple[int, ...]] = tuple(
                    sorted(int(x) for x in vms)
                )
                self._val_mi = 0
            else:
                self._val_milestones = None
                self._val_mi = 0
                self._next_validation_step = self._freq
            self._best_score: Optional[float] = None
            self._n_episodes_override = (
                int(n_episodes_override)
                if n_episodes_override is not None
                else None
            )
            self._progress_callback = progress_callback
            self._diagnostics = diagnostics
            self._strict_tensorboard_validation = bool(
                strict_tensorboard_validation
            )

        @property
        def best_score(self) -> Optional[float]:
            return self._best_score

        def _on_training_start(self) -> None:
            self._paths.ensure_directories()

        def _resolve_n_episodes(self, *, at_timesteps: int) -> int:
            del at_timesteps  # episode budget is warmup-independent (see VAL_CONFIG logs).
            if self._n_episodes_override is not None:
                return int(self._n_episodes_override)
            cfg_n = _resolve_validation_episode_count(self._config)
            if cfg_n is not None:
                return int(cfg_n)
            tv = self._config.validation.training_validation_episodes
            if tv is not None:
                return max(1, int(tv))
            try:
                return _count_validation_pairs(self._config)
            except Exception:
                logger.warning(
                    "rl.callbacks: could not auto-count validation pairs; "
                    "defaulting to 10 episodes.",
                    exc_info=True,
                )
                return 10

        def _timing_emit_validation(self, line: str) -> None:
            log_path = (
                self._paths.progress_log_path
                if bool(self._config.progress.log_to_file)
                else None
            )
            _emit_progress(
                line=line,
                log_to_console=bool(self._config.progress.log_to_console),
                log_path=log_path,
            )

        def _validation_pair_count_maybe(self) -> Optional[int]:
            try:
                return int(_count_validation_pairs(self._config))
            except Exception:
                logger.warning(
                    "rl.callbacks: could not count validation patient-day pairs "
                    "for VAL_CONFIG",
                    exc_info=True,
                )
                return None

        def _on_step(self) -> bool:
            if not bool(self._config.validation.enabled):
                return True
            steps = int(self.model.num_timesteps)
            if self._val_milestones is not None:
                if (
                    self._val_mi < len(self._val_milestones)
                    and steps >= self._val_milestones[self._val_mi]
                ):
                    while (
                        self._val_mi < len(self._val_milestones)
                        and steps >= self._val_milestones[self._val_mi]
                    ):
                        self._val_mi += 1
                    try:
                        self.run_once(num_timesteps=steps)
                    except Exception:
                        logger.error(
                            "rl.callbacks: validation failed at %s timesteps",
                            steps,
                            exc_info=True,
                        )
                        raise
                return True
            if steps < self._next_validation_step:
                return True
            try:
                self.run_once(num_timesteps=steps)
            except Exception:
                logger.error(
                    "rl.callbacks: validation failed at %s timesteps",
                    steps,
                    exc_info=True,
                )
                raise
            while self._next_validation_step <= steps:
                self._next_validation_step += self._freq
            return True

        def run_once(self, *, num_timesteps: int) -> ValidationOutcome:
            if self._diagnostics is not None:
                self._diagnostics.set_phase(PHASE_VALIDATION)
            total_val_t0 = time.perf_counter()
            log_path = (
                self._paths.progress_log_path
                if bool(self._config.progress.log_to_file)
                else None
            )

            n_episodes = self._resolve_n_episodes(at_timesteps=num_timesteps)
            total_pairs = self._validation_pair_count_maybe()
            tp_str = (
                str(int(total_pairs))
                if total_pairs is not None
                else "unknown"
            )
            full_val = (
                "YES"
                if total_pairs is not None
                and int(n_episodes) >= int(total_pairs)
                else "NO"
            )
            self._timing_emit_validation(
                f"[VAL_CONFIG] timestep={int(num_timesteps):,} "
                f"n_eval_episodes={int(n_episodes)} "
                f"validation_split={self._config.validation.split} "
                f"total_pairs={tp_str} using_full_validation={full_val}"
            )
            self._timing_emit_validation(
                f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                f"validation_start episodes={int(n_episodes)}"
            )
            self._announce_start(num_timesteps, n_episodes)

            self._timing_emit_validation(
                f"[VAL_TIMING] timestep={int(num_timesteps):,} rollout_start"
            )
            t_roll0 = time.perf_counter()
            factory = self._env_factory or build_validation_env_factory(
                self._config
            )
            try:
                rows, aggregate = _run_validation_rollout_with_episodes(
                    factory,
                    self.model,
                    n_episodes=n_episodes,
                    deterministic=bool(
                        self._config.validation.deterministic_policy
                    ),
                )
            except Exception:
                logger.error(
                    "rl.callbacks: validation rollout crashed at %s steps "
                    "(partial CSV/JSON may be missing for this milestone).",
                    num_timesteps,
                    exc_info=True,
                )
                raise
            t_roll1 = time.perf_counter()
            self._timing_emit_validation(
                f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                f"rollout_done seconds={t_roll1 - t_roll0:.3f}"
            )

            self._timing_emit_validation(
                f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                "metric_compute_start"
            )
            t_mc0 = time.perf_counter()
            score = float(
                compute_validation_score(
                    aggregate, weights=self._config.validation
                )
            )
            t_mc1 = time.perf_counter()
            self._timing_emit_validation(
                f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                f"metric_compute_done seconds={t_mc1 - t_mc0:.3f}"
            )

            min_eligible = int(
                self._config.effective_min_best_checkpoint_timestep()
            )
            best_updates_enabled = bool(
                self._config.validation.best_checkpoint_updates_enabled
            )
            ts_reached_warmup = int(num_timesteps) >= min_eligible
            eligible = bool(best_updates_enabled and ts_reached_warmup)
            if not best_updates_enabled:
                best_update_skipped_reason = (
                    "best_validation_model updates disabled for this run"
                )
            elif not ts_reached_warmup:
                best_update_skipped_reason = (
                    "before min_best_checkpoint_timestep"
                )
            else:
                best_update_skipped_reason = ""

            improved = False
            best_path: Optional[Path] = None
            t_b0 = time.perf_counter()
            self._timing_emit_validation(
                f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                f"best_checkpoint_check_start eligible="
                f"{'YES' if eligible else 'NO'}"
            )
            if not best_updates_enabled:
                pass
            elif not ts_reached_warmup:
                self._timing_emit_validation(
                    f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                    "best_checkpoint_skipped reason=warmup_not_reached "
                    f"min_best_checkpoint_timestep={min_eligible:,}"
                )
            elif eligible:
                prior_best = self._best_score
                improved = self._update_best_if_improved(score)
                if not improved:
                    best_s = (
                        f"{float(prior_best):.6f}"
                        if prior_best is not None
                        else "n/a"
                    )
                    self._timing_emit_validation(
                        f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                        "best_checkpoint_skipped reason=score_not_improved "
                        f"current={score:.6f} best={best_s}"
                    )
                if improved:
                    bp = self._paths.best_model_path
                    self._timing_emit_validation(
                        f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                        f"best_checkpoint_save_start path={bp}"
                    )
                    t_sz0 = time.perf_counter()
                    best_written = self._write_best_model_checkpoint()
                    t_sz1 = time.perf_counter()
                    self._timing_emit_validation(
                        f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                        f"best_checkpoint_save_done seconds={t_sz1 - t_sz0:.3f}"
                    )
                    mp = self._paths.best_metadata_path
                    self._timing_emit_validation(
                        f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                        f"best_metadata_save_start path={mp}"
                    )
                    t_md0 = time.perf_counter()
                    self._write_best_checkpoint_metadata(
                        num_timesteps=num_timesteps,
                        score=score,
                        aggregate=aggregate,
                        best_path=best_written,
                    )
                    t_md1 = time.perf_counter()
                    self._timing_emit_validation(
                        f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                        f"best_metadata_save_done seconds={t_md1 - t_md0:.3f}"
                    )
                    best_path = best_written

            t_b1 = time.perf_counter()
            self._timing_emit_validation(
                f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                f"best_checkpoint_check_done seconds={t_b1 - t_b0:.3f}"
            )

            is_best_validation_model = bool(eligible and improved)

            current_best_on_disk = (
                str(self._paths.best_model_path)
                if self._paths.best_model_path.is_file()
                else ""
            )
            saved_this_round = str(best_path) if best_path is not None else ""
            best_path_for_artifacts = saved_this_round or current_best_on_disk

            artifacts = write_validation_run_artifacts(
                validation_dir=self._paths.validation_dir,
                num_timesteps=int(num_timesteps),
                rows=rows,
                aggregate=aggregate,
                score=score,
                score_mode=str(self._config.validation.score_mode),
                is_best=is_best_validation_model,
                best_score=self._best_score,
                json_template=self._config.validation.per_run_json_template,
                csv_template=self._config.validation.per_run_csv_template,
                min_best_checkpoint_timestep=min_eligible,
                eligible_for_best_checkpoint=eligible,
                is_best_validation_model=is_best_validation_model,
                best_validation_model_path=best_path_for_artifacts,
                best_checkpoint_updates_enabled=best_updates_enabled,
                best_update_skipped_reason=best_update_skipped_reason,
            )

            history_row: Dict[str, Any] = {
                "num_timesteps": int(num_timesteps),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "validation_score": float(score),
                "best_checkpoint_updates_enabled": int(best_updates_enabled),
                "min_best_checkpoint_timestep": min_eligible,
                "eligible_for_best_checkpoint": int(eligible),
                "is_best_validation_model": int(is_best_validation_model),
                "best_validation_score_so_far": (
                    float(self._best_score)
                    if self._best_score is not None
                    else ""
                ),
                "best_validation_model_path": best_path_for_artifacts,
                "best_update_skipped_reason": best_update_skipped_reason,
            }
            for key in DEFAULT_AGGREGATE_KEYS:
                history_row[key] = aggregate.get(key)
            write_validation_history_row(
                self._paths.validation_history_path, history_row
            )

            outcome = ValidationOutcome(
                num_timesteps=int(num_timesteps),
                score=score,
                is_best=is_best_validation_model,
                best_score=self._best_score,
                best_model_path=best_path,
                aggregate=aggregate,
                rows=rows,
                json_path=artifacts.get("json"),
                csv_path=artifacts.get("csv"),
                eligible_for_best_checkpoint=bool(eligible),
                is_best_validation_model=is_best_validation_model,
                best_checkpoint_updates_enabled=best_updates_enabled,
                best_update_skipped_reason=best_update_skipped_reason,
            )
            t_tb = time.perf_counter()
            if self._diagnostics is not None:
                self._diagnostics.set_phase(PHASE_TENSORBOARD_LOGGING)
            self._record_validation_to_tensorboard(
                num_timesteps=int(num_timesteps),
                aggregate=aggregate,
                score=float(score),
                eligible_for_best_checkpoint=bool(eligible),
                is_best_validation_model=bool(is_best_validation_model),
                best_checkpoint_updates_enabled=bool(best_updates_enabled),
                min_best_checkpoint_timestep=int(min_eligible),
            )
            tb_dt = time.perf_counter() - t_tb
            if self._diagnostics is not None:
                self._diagnostics.add_tensorboard_time(tb_dt)
            tb_line = (
                f"[TIMER] TensorBoard validation scalars at {num_timesteps:,} "
                f"took {tb_dt:.3f}s"
            )
            _emit_progress(
                line=tb_line,
                log_to_console=bool(self._config.progress.log_to_console),
                log_path=log_path,
            )
            self._announce_finish(outcome, n_episodes)
            val_dt_total = time.perf_counter() - total_val_t0
            if self._diagnostics is not None:
                self._diagnostics.add_validation_time(val_dt_total)
            self._timing_emit_validation(
                f"[VAL_TIMING] timestep={int(num_timesteps):,} "
                f"validation_total_done seconds={val_dt_total:.3f}"
            )
            return outcome

        def _record_validation_to_tensorboard(
            self,
            *,
            num_timesteps: int,
            aggregate: Mapping[str, Any],
            score: float,
            eligible_for_best_checkpoint: bool,
            is_best_validation_model: bool,
            best_checkpoint_updates_enabled: bool,
            min_best_checkpoint_timestep: int,
        ) -> None:
            """Push validation scalars onto the SB3 logger so TensorBoard
            picks them up.

            SB3's logger is created lazily after the first ``learn`` call
            (it can be ``None`` outside of a real training loop, e.g. in
            unit tests). When unavailable, this method is a no-op.
            """
            sb3_logger = getattr(self, "logger", None)
            if sb3_logger is None or not hasattr(sb3_logger, "record"):
                return
            try:
                sb3_logger.record("validation/score", float(score))
                sb3_logger.record(
                    "validation/eligible_for_best_checkpoint",
                    int(bool(eligible_for_best_checkpoint)),
                )
                sb3_logger.record(
                    "validation/is_best",
                    int(bool(is_best_validation_model)),
                )
                sb3_logger.record(
                    "validation/best_checkpoint_updates_enabled",
                    int(bool(best_checkpoint_updates_enabled)),
                )
                sb3_logger.record(
                    "validation/min_best_checkpoint_timestep",
                    int(min_best_checkpoint_timestep),
                )
                for tb_key, agg_key in (
                    ("validation/mean_TIR_70_180", "mean_TIR_70_180"),
                    ("validation/mean_TIR_70_250", "mean_TIR_70_250"),
                    ("validation/mean_TBR_70", "mean_TBR_70"),
                    ("validation/mean_TBR_54", "mean_TBR_54"),
                    ("validation/mean_TAR_180", "mean_TAR_180"),
                    ("validation/mean_TAR_250", "mean_TAR_250"),
                    ("validation/mean_glucose", "mean_glucose"),
                    ("validation/mean_glucose_cv", "mean_glucose_cv"),
                    ("validation/mean_episode_reward", "mean_episode_reward"),
                    ("validation/failure_rate", "failure_rate"),
                    ("validation/failure_rate_percent", "failure_rate_percent"),
                    ("validation/mean_total_insulin", "mean_total_insulin"),
                    (
                        "validation/mean_shield_intervention_rate",
                        "mean_shield_intervention_rate",
                    ),
                    (
                        "validation/reward_glucose_risk_total",
                        "mean_glucose_risk_penalty_total",
                    ),
                    (
                        "validation/reward_hypo_penalty_total",
                        "mean_hypo_threshold_penalty_total",
                    ),
                    (
                        "validation/reward_severe_hypo_penalty_total",
                        "mean_severe_hypo_penalty_total",
                    ),
                    (
                        "validation/reward_hyper_180_penalty_total",
                        "mean_hyperglycemia_180_penalty_total",
                    ),
                    (
                        "validation/reward_hyper_250_penalty_total",
                        "mean_hyperglycemia_250_penalty_total",
                    ),
                    (
                        "validation/reward_insulin_penalty_total",
                        "mean_insulin_excess_penalty_total",
                    ),
                    (
                        "validation/reward_action_change_penalty_total",
                        "mean_action_change_penalty_total",
                    ),
                    (
                        "validation/reward_iob_penalty_total",
                        "mean_iob_penalty_total",
                    ),
                    (
                        "validation/reward_terminal_penalty_total",
                        "mean_terminal_penalty_total",
                    ),
                ):
                    raw = aggregate.get(agg_key)
                    if raw is None:
                        continue
                    try:
                        val = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(val):
                        continue
                    sb3_logger.record(tb_key, val)
            except Exception as exc:  # pragma: no cover - defensive (logger quirks)
                if self._strict_tensorboard_validation:
                    raise RuntimeError(
                        "TensorBoard validation scalar logging failed "
                        f"(num_timesteps={num_timesteps})."
                    ) from exc
                logger.warning(
                    "rl.callbacks: failed to push validation scalars to "
                    "TensorBoard; continuing.",
                    exc_info=True,
                )

        def _update_best_if_improved(self, score: float) -> bool:
            mode = str(self._config.validation.score_mode).lower()
            if self._best_score is None:
                self._best_score = float(score)
                return True
            if mode == "min":
                if float(score) < float(self._best_score):
                    self._best_score = float(score)
                    return True
                return False
            # default 'max'
            if float(score) > float(self._best_score):
                self._best_score = float(score)
                return True
            return False

        def _write_best_model_checkpoint(self) -> Path:
            if str(self._config.run_mode) in (
                "cloud_final_1m",
                "cloud_final_1_5m",
            ):
                raise RuntimeError(
                    "best_validation_model.zip must not be written in "
                    f"{self._config.run_mode} (best checkpoint updates are disabled)."
                )
            best = self._paths.best_model_path
            _ppo_model_save_pickling_safe(self.model, best.with_suffix(""))
            if not best.is_file():
                appended = best.with_suffix(".zip")
                if appended.is_file():
                    best = appended
            return best

        def _write_best_checkpoint_metadata(
            self,
            *,
            num_timesteps: int,
            score: float,
            aggregate: Mapping[str, Any],
            best_path: Path,
        ) -> None:
            metadata = {
                "timestep": int(num_timesteps),
                "num_timesteps": int(num_timesteps),
                "validation_score": float(score),
                "min_best_checkpoint_timestep": int(
                    self._config.effective_min_best_checkpoint_timestep()
                ),
                "eligible_for_best_checkpoint": True,
                "best_validation_score_so_far": float(score),
                "model_path": str(best_path),
                "aggregate_metrics": _json_safe(dict(aggregate)),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "config_snapshot_path": str(self._paths.config_snapshot_path),
                "validation_history_path": str(
                    self._paths.validation_history_path
                ),
            }
            try:
                _atomic_write_json(self._paths.best_metadata_path, metadata)
            except OSError:  # pragma: no cover - defensive
                logger.warning(
                    "rl.callbacks: failed to write best_validation_metadata",
                    exc_info=True,
                )

        def _announce_start(
            self, num_timesteps: int, n_episodes: int
        ) -> None:
            line = (
                f"[VAL] Started validation at {num_timesteps:,} steps on "
                f"{n_episodes} episodes."
            )
            self._emit(line)

        def _announce_finish(
            self, outcome: ValidationOutcome, n_episodes: int
        ) -> None:
            agg = outcome.aggregate
            tir = agg.get("mean_TIR_70_180")
            tbr70 = agg.get("mean_TBR_70")
            tbr54 = agg.get("mean_TBR_54")
            tar250 = agg.get("mean_TAR_250")
            failures = agg.get("failure_rate")
            fail_pct = agg.get("failure_rate_percent")
            fail_count = agg.get("failure_count")
            term_hist = agg.get("termination_reason_counts") or {}

            def _fmt_pct(v: Any) -> str:
                try:
                    return f"{float(v):.1f}%"
                except (TypeError, ValueError):
                    return "n/a"

            def _fmt_rate(v: Any) -> str:
                try:
                    return f"{float(v) * 100.0:.1f}%"
                except (TypeError, ValueError):
                    return "n/a"

            def _fmt_fail_line() -> str:
                try:
                    c = int(fail_count) if fail_count is not None else int(
                        round(float(failures) * int(n_episodes))
                    )
                except (TypeError, ValueError):
                    c = -1
                try:
                    fp = float(fail_pct)
                except (TypeError, ValueError):
                    fp = float("nan")
                if math.isfinite(fp) and c >= 0:
                    return f"{c}/{n_episodes} episodes ({fp:.1f}%)"
                return _fmt_rate(failures)

            line = (
                f"[VAL] Finished at timestep {outcome.num_timesteps:,}: "
                f"score={outcome.score:.3f} | "
                f"TIR70-180={_fmt_pct(tir)} | TBR<70={_fmt_pct(tbr70)} | "
                f"TBR<54={_fmt_pct(tbr54)} | TAR>250={_fmt_pct(tar250)} | "
                f"failures={_fmt_fail_line()}"
            )
            self._emit(line)
            if term_hist:
                self._emit(
                    f"[VAL] episode_end_summary counts: {_json_safe(term_hist)}"
                )

            min_eligible = int(
                self._config.effective_min_best_checkpoint_timestep()
            )
            if not outcome.best_checkpoint_updates_enabled:
                self._emit(
                    "[VAL] Best-model update disabled for this "
                    f"{self._config.run_mode} run."
                )
            elif not outcome.eligible_for_best_checkpoint:
                self._emit(
                    f"[VAL] Not eligible for best-checkpoint selection until "
                    f"{min_eligible:,} steps."
                )
            elif outcome.is_best_validation_model and (
                outcome.best_model_path is not None
            ):
                self._emit(
                    f"[BEST] New eligible best validation model saved: "
                    f"{outcome.best_model_path}"
                )
            else:
                old_best = (
                    f"{self._best_score:.3f}"
                    if self._best_score is not None
                    else "n/a"
                )
                self._emit(
                    f"[VAL] No new best model. Current score="
                    f"{outcome.score:.3f}, best eligible score={old_best}."
                )

            if self._progress_callback is not None:
                try:
                    self._progress_callback.note_validation_finished(
                        validation_score=float(outcome.score),
                        best_score=self._best_score,
                    )
                except Exception:  # pragma: no cover - defensive
                    pass

        def _emit(self, line: str) -> None:
            log_path = (
                self._paths.progress_log_path
                if bool(self._config.progress.log_to_file)
                else None
            )
            _emit_progress(
                line=line,
                log_to_console=bool(self._config.progress.log_to_console),
                log_path=log_path,
            )

    return ValidationCallback


# -----------------------------------------------------------------------------
# Step 11: numerical (NaN / Inf) emergency-stop helpers
# -----------------------------------------------------------------------------


def format_emergency_checkpoint_filename(
    num_timesteps: int,
    *,
    template: str = "emergency_naninf_step_{steps:09d}.zip",
) -> str:
    """Return ``emergency_naninf_step_<NNN>.zip`` for the emergency model save."""
    if int(num_timesteps) < 0:
        raise ValueError(
            f"num_timesteps must be >= 0, got {num_timesteps}."
        )
    return template.format(steps=int(num_timesteps))


def format_emergency_metadata_filename(
    num_timesteps: int,
    *,
    template: str = "emergency_naninf_step_{steps:09d}.json",
) -> str:
    """Return ``emergency_naninf_step_<NNN>.json`` for the emergency metadata."""
    if int(num_timesteps) < 0:
        raise ValueError(
            f"num_timesteps must be >= 0, got {num_timesteps}."
        )
    return template.format(steps=int(num_timesteps))


def is_finite_array(value: Any) -> bool:
    """Return ``True`` iff every element of ``value`` is finite (no NaN / Inf).

    Accepts ``None`` (returns ``True`` -- "nothing to check"), Python
    scalars, ``numpy`` arrays, and arbitrary objects coercible to a
    float array. Defensive: any conversion error is treated as "not
    something we can prove is finite", and we return ``True`` so the
    callback does not abort on weirdly-shaped objects we don't
    recognise.
    """
    if value is None:
        return True
    try:
        import numpy as np

        if isinstance(value, (bool, str)):
            return True
        if isinstance(value, (int, float)):
            return bool(np.isfinite(float(value)))
        arr = np.asarray(value)
        if arr.dtype == object or not np.issubdtype(arr.dtype, np.number):
            return True
        return bool(np.isfinite(arr).all())
    except Exception:  # pragma: no cover - defensive
        return True


def scan_value_for_naninf(
    value: Any,
    *,
    stop_on_nan: bool = True,
    stop_on_inf: bool = True,
) -> Optional[str]:
    """Return ``"NaN"``, ``"Inf"``, or ``None`` for ``value``.

    The returned tag drives the human-readable reason in the emergency
    metadata. ``None`` is returned when the value contains no
    non-finite entry (or when both NaN and Inf detection are disabled).
    """
    if value is None:
        return None
    try:
        import numpy as np

        if isinstance(value, (bool, str)):
            return None
        if isinstance(value, (int, float)):
            arr = np.asarray([float(value)], dtype=np.float64)
        else:
            arr = np.asarray(value)
            if arr.dtype == object or not np.issubdtype(arr.dtype, np.number):
                return None
            arr = arr.astype(np.float64, copy=False)
        if stop_on_nan and bool(np.isnan(arr).any()):
            return "NaN"
        if stop_on_inf and bool(np.isinf(arr).any()):
            return "Inf"
        return None
    except Exception:  # pragma: no cover - defensive
        return None


_EMERGENCY_INFO_FIELDS_TO_SCAN: Tuple[str, ...] = (
    "glucose",
    "glucose_mgdl",
    "iob",
    "iob_u",
    "raw_action",
    "safe_action",
    "delivered_action",
    "reward",
    "raw_basal_multiplier",
    "raw_micro_bolus",
    "safe_basal_multiplier",
    "safe_micro_bolus",
    "scheduled_basal_u_per_h",
    "insulin_u_per_h",
    "total_insulin_u_this_step",
)


def write_emergency_metadata(
    *,
    metadata_path: Union[str, Path],
    config: PPOConfig,
    num_timesteps: int,
    detected_field: str,
    detected_value_type: str,
    env_rank: Optional[int] = None,
    patient_id: Optional[Any] = None,
    day_id: Optional[Any] = None,
    pair_id: Optional[Any] = None,
    episode_index: Optional[int] = None,
    timestep_within_episode: Optional[int] = None,
    latest_checkpoint_path: Optional[Union[str, Path]] = None,
    emergency_checkpoint_path: Optional[Union[str, Path]] = None,
    elapsed_seconds: Optional[float] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write the ``emergency_naninf_step_<NNN>.json`` metadata file.

    Always writes a JSON file (atomic move on ``os.replace``); never
    raises into the calling callback. Failures here are logged but
    suppressed so the original NaN/Inf reason is not masked by an
    unrelated I/O error.
    """
    payload: Dict[str, Any] = {
        "num_timesteps": int(num_timesteps),
        "run_mode": str(config.run_mode),
        "experiment_name": config.experiment_name,
        "split": str(config.observation.split_train),
        "n_envs": config.effective_n_envs(),
        "n_steps": config.effective_n_steps(),
        "detected_field": str(detected_field),
        "detected_value_type": str(detected_value_type),
        "env_rank": (None if env_rank is None else int(env_rank)),
        "patient_id": _json_safe(patient_id),
        "day_id": _json_safe(day_id),
        "pair_id": _json_safe(pair_id),
        "episode_index": (
            None if episode_index is None else int(episode_index)
        ),
        "timestep_within_episode": (
            None
            if timestep_within_episode is None
            else int(timestep_within_episode)
        ),
        "latest_checkpoint_path": (
            None
            if latest_checkpoint_path is None
            else str(latest_checkpoint_path)
        ),
        "emergency_checkpoint_path": (
            None
            if emergency_checkpoint_path is None
            else str(emergency_checkpoint_path)
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": (
            None if elapsed_seconds is None else float(elapsed_seconds)
        ),
        "stop_on_nan": bool(config.emergency_stop.stop_on_nan),
        "stop_on_inf": bool(config.emergency_stop.stop_on_inf),
        "emergency_check_model_params": bool(
            config.emergency_stop.emergency_check_model_params
        ),
    }
    if extra:
        payload["extra"] = _json_safe(dict(extra))
    return _atomic_write_json(metadata_path, payload)


# Build the lazy proxies as module-level callables so users can import the
# names directly without paying the SB3 import cost up front.


def ProgressUpdateCallback(*args: Any, **kwargs: Any) -> Any:
    """Lazy constructor for the SB3 progress callback (Step 9)."""
    cls = _make_progress_callback_class()
    return cls(*args, **kwargs)


def HundredKTimestepProgressCallback(*args: Any, **kwargs: Any) -> Any:
    cls = _make_hundred_k_progress_callback_class()
    return cls(*args, **kwargs)


def TimestepTargetCallback(*args: Any, **kwargs: Any) -> Any:
    """Hard-stop when SB3 timesteps reach the rollout-rounded total."""
    cls = _make_timestep_target_callback_class()
    return cls(*args, **kwargs)


def PeriodicCheckpointCallback(*args: Any, **kwargs: Any) -> Any:
    """Lazy constructor for the SB3 periodic checkpoint callback (Step 9)."""
    cls = _make_checkpoint_callback_class()
    return cls(*args, **kwargs)


def ValidationCallback(*args: Any, **kwargs: Any) -> Any:
    """Lazy constructor for the SB3 validation callback (Step 10)."""
    cls = _make_validation_callback_class()
    return cls(*args, **kwargs)


def NumericalEmergencyStopCallback(*args: Any, **kwargs: Any) -> Any:
    """Lazy constructor for the SB3 NaN/Inf emergency-stop callback (Step 11)."""
    cls = _make_numerical_emergency_callback_class()
    return cls(*args, **kwargs)


# -----------------------------------------------------------------------------
# Composition helper
# -----------------------------------------------------------------------------


def build_training_callbacks(
    config: PPOConfig,
    *,
    paths: Optional[CheckpointPaths] = None,
    total_timesteps: Optional[int] = None,
    validation_env_factory: Optional[Callable[[], Any]] = None,
    run_start_time: Optional[float] = None,
    include_numerical_emergency_stop: Optional[bool] = None,
    extra_callbacks: Optional[Sequence[Any]] = None,
    diagnostics: Optional[Any] = None,
    strict_tensorboard_validation: Optional[bool] = None,
    effective_total_for_guard: Optional[int] = None,
    rollout_batch_for_guard: Optional[int] = None,
) -> Any:
    """Compose Steps 9 + 10 + 11 callbacks into a SB3 ``CallbackList``.

    Parameters
    ----------
    config
        Validated :class:`PPOConfig`.
    paths
        Optional pre-resolved :class:`CheckpointPaths`. Computed via
        :func:`resolve_checkpoint_paths` when omitted.
    total_timesteps
        Final timestep target used by the progress callback for cadence
        and percent-complete formatting. Falls back to
        ``config.total_timesteps`` then ``config.effective_total_timesteps()``.
    validation_env_factory
        Optional thunk returning a single Gymnasium validation env.
        Defaults to :func:`build_validation_env_factory`.
    run_start_time
        Optional ``time.time()`` from the runner. Forwarded to the
        :class:`NumericalEmergencyStopCallback` so the emergency
        metadata records ``elapsed_seconds`` from the same wall-clock
        baseline as ``run_summary.json``.
    include_numerical_emergency_stop
        Override the Step 11 callback inclusion. ``None`` (default)
        respects ``config.emergency_stop.enabled``.
    extra_callbacks
        Optional additional SB3 callbacks appended *after* the
        Steps 9 / 10 / 11 callbacks.
    """
    CallbackList = _import_callback_list()

    cp = paths if paths is not None else resolve_checkpoint_paths(config)
    cp.ensure_directories()

    target = (
        int(total_timesteps)
        if total_timesteps is not None
        else (
            int(config.total_timesteps)
            if config.total_timesteps is not None
            else int(config.effective_total_timesteps() or 0)
        )
    )
    if target <= 0:
        # The progress callback only formats percent-complete; if the
        # caller really doesn't know the target, fall back to the short-run
        # interval default so we still print *something* sensible.
        target = max(
            1,
            int(config.progress.short_run_threshold),
        )

    strict_tb = bool(strict_tensorboard_validation) if (
        strict_tensorboard_validation is not None
    ) else (diagnostics is not None)

    eff_guard = effective_total_for_guard
    if eff_guard is None and diagnostics is not None:
        eff_guard = int(getattr(diagnostics, "effective_total_timesteps", 0) or 0)
    roll_guard = (
        int(rollout_batch_for_guard)
        if rollout_batch_for_guard is not None
        else int(config.hyperparams.rollout_total_batch_size)
    )

    callbacks: List[Any] = []
    progress_cb: Optional[Any] = None
    if bool(config.progress.enabled):
        progress_cb = ProgressUpdateCallback(
            config,
            cp,
            total_timesteps=target,
        )
        callbacks.append(progress_cb)

    if bool(getattr(config.progress, "hundred_k_progress_enabled", True)):
        callbacks.append(
            HundredKTimestepProgressCallback(
                config,
                cp,
                total_timesteps=target,
            )
        )

    if bool(config.checkpoint.enabled):
        callbacks.append(
            PeriodicCheckpointCallback(
                config,
                cp,
                progress_callback=progress_cb,
                diagnostics=diagnostics,
            )
        )

    if bool(config.validation.enabled):
        callbacks.append(
            ValidationCallback(
                config,
                cp,
                env_factory=validation_env_factory,
                progress_callback=progress_cb,
                diagnostics=diagnostics,
                strict_tensorboard_validation=strict_tb,
            )
        )

    if include_numerical_emergency_stop is None:
        include_emergency = bool(config.emergency_stop.enabled)
    else:
        include_emergency = bool(include_numerical_emergency_stop)
    if include_emergency:
        callbacks.append(
            NumericalEmergencyStopCallback(
                config,
                cp,
                run_start_time=run_start_time,
                progress_callback=progress_cb,
            )
        )

    if extra_callbacks:
        callbacks.extend(list(extra_callbacks))

    if eff_guard is not None and int(eff_guard) > 0:
        callbacks.append(
            TimestepTargetCallback(
                int(eff_guard),
                int(roll_guard),
                diagnostics=diagnostics,
            )
        )

    return CallbackList(callbacks)
