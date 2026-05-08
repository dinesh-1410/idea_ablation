"""Steps 9 & 10: SB3 callbacks for checkpointing, validation, and progress.

This module wires three custom Stable-Baselines3 callbacks into the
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
  :func:`src.rl.ppo_config.compute_validation_score` improves.

Validation metrics are used **only** for checkpoint selection and
reporting -- there is no emergency stop on validation metrics in this
step.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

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

__all__ = [
    "CheckpointPaths",
    "PeriodicCheckpointCallback",
    "ProgressUpdateCallback",
    "ValidationCallback",
    "ValidationOutcome",
    "build_training_callbacks",
    "build_validation_env_factory",
    "format_checkpoint_step_filename",
    "prune_numbered_checkpoints",
    "remaining_timesteps_for_resume",
    "resolve_checkpoint_to_load",
    "write_resume_metadata",
    "write_validation_history_row",
    "write_validation_run_artifacts",
]

logger = logging.getLogger(__name__)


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


# -----------------------------------------------------------------------------
# Filesystem helpers
# -----------------------------------------------------------------------------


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
            int(config.total_timesteps)
            if config.total_timesteps is not None
            else (
                int(config.effective_total_timesteps())
                if config.effective_total_timesteps() is not None
                else 0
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
            int(config.total_timesteps)
            if config.total_timesteps is not None
            else config.effective_total_timesteps()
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
            "target_kl": (
                None if config.hyperparams.target_kl is None
                else float(config.hyperparams.target_kl)
            ),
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
    "is_best",
    "best_validation_score_so_far",
    "best_model_path",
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
) -> Dict[str, Path]:
    """Write per-run JSON (rows + aggregate) and CSV (per-episode rows)."""
    vdir = Path(validation_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    json_path = vdir / json_template.format(steps=int(num_timesteps))
    csv_path = vdir / csv_template.format(steps=int(num_timesteps))

    payload = {
        "num_timesteps": int(num_timesteps),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "validation_score": _json_safe(score),
        "score_mode": str(score_mode),
        "is_best": bool(is_best),
        "best_validation_score_so_far": _json_safe(best_score),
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
            verbose: int = 0,
        ) -> None:
            super().__init__(verbose=int(verbose))
            self._config = config
            self._paths = paths
            self._freq = int(config.checkpoint.checkpoint_freq_steps)
            self._next_checkpoint_step = self._freq
            self._progress_callback = progress_callback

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
            if steps < self._next_checkpoint_step:
                return True
            self._save_now(steps)
            while self._next_checkpoint_step <= steps:
                self._next_checkpoint_step += self._freq
            return True

        def _save_now(self, num_timesteps: int) -> None:
            saved_paths: List[Path] = []
            if bool(self._config.checkpoint.save_latest_checkpoint):
                latest = self._paths.latest_model_path
                self.model.save(str(latest.with_suffix("")))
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
                fname = format_checkpoint_step_filename(num_timesteps)
                numbered = self._paths.checkpoint_dir / fname
                self.model.save(str(numbered.with_suffix("")))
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
            verbose: int = 0,
        ) -> None:
            super().__init__(verbose=int(verbose))
            self._config = config
            self._paths = paths
            self._env_factory = env_factory
            self._freq = int(config.validation.validation_freq_steps)
            self._next_validation_step = self._freq
            self._best_score: Optional[float] = None
            self._n_episodes_override = (
                int(n_episodes_override)
                if n_episodes_override is not None
                else None
            )
            self._progress_callback = progress_callback

        @property
        def best_score(self) -> Optional[float]:
            return self._best_score

        def _on_training_start(self) -> None:
            self._paths.ensure_directories()

        def _resolve_n_episodes(self) -> int:
            if self._n_episodes_override is not None:
                return int(self._n_episodes_override)
            cfg_n = _resolve_validation_episode_count(self._config)
            if cfg_n is not None:
                return int(cfg_n)
            try:
                return _count_validation_pairs(self._config)
            except Exception:
                logger.warning(
                    "rl.callbacks: could not auto-count validation pairs; "
                    "defaulting to 10 episodes.",
                    exc_info=True,
                )
                return 10

        def _on_step(self) -> bool:
            if not bool(self._config.validation.enabled):
                return True
            steps = int(self.model.num_timesteps)
            if steps < self._next_validation_step:
                return True
            self.run_once(num_timesteps=steps)
            while self._next_validation_step <= steps:
                self._next_validation_step += self._freq
            return True

        def run_once(self, *, num_timesteps: int) -> ValidationOutcome:
            n_episodes = self._resolve_n_episodes()
            self._announce_start(num_timesteps, n_episodes)

            factory = self._env_factory or build_validation_env_factory(
                self._config
            )
            rows, aggregate = _run_validation_rollout_with_episodes(
                factory,
                self.model,
                n_episodes=n_episodes,
                deterministic=bool(
                    self._config.validation.deterministic_policy
                ),
            )
            score = float(
                compute_validation_score(
                    aggregate, weights=self._config.validation
                )
            )
            is_best = self._update_best_if_improved(score)
            best_path: Optional[Path] = None
            if is_best:
                best_path = self._save_best_model(
                    num_timesteps=num_timesteps,
                    score=score,
                    aggregate=aggregate,
                )

            artifacts = write_validation_run_artifacts(
                validation_dir=self._paths.validation_dir,
                num_timesteps=int(num_timesteps),
                rows=rows,
                aggregate=aggregate,
                score=score,
                score_mode=str(self._config.validation.score_mode),
                is_best=is_best,
                best_score=self._best_score,
                json_template=self._config.validation.per_run_json_template,
                csv_template=self._config.validation.per_run_csv_template,
            )

            history_row: Dict[str, Any] = {
                "num_timesteps": int(num_timesteps),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "validation_score": float(score),
                "is_best": int(is_best),
                "best_validation_score_so_far": (
                    float(self._best_score)
                    if self._best_score is not None
                    else ""
                ),
                "best_model_path": (
                    str(best_path) if best_path is not None else ""
                ),
            }
            for key in DEFAULT_AGGREGATE_KEYS:
                history_row[key] = aggregate.get(key)
            write_validation_history_row(
                self._paths.validation_history_path, history_row
            )

            outcome = ValidationOutcome(
                num_timesteps=int(num_timesteps),
                score=score,
                is_best=is_best,
                best_score=self._best_score,
                best_model_path=best_path,
                aggregate=aggregate,
                rows=rows,
                json_path=artifacts.get("json"),
                csv_path=artifacts.get("csv"),
            )
            self._announce_finish(outcome, n_episodes)
            return outcome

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

        def _save_best_model(
            self,
            *,
            num_timesteps: int,
            score: float,
            aggregate: Mapping[str, Any],
        ) -> Path:
            best = self._paths.best_model_path
            self.model.save(str(best.with_suffix("")))
            if not best.is_file():
                appended = best.with_suffix(".zip")
                if appended.is_file():
                    best = appended
            metadata = {
                "num_timesteps": int(num_timesteps),
                "validation_score": float(score),
                "best_validation_score_so_far": float(score),
                "model_path": str(best),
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
            return best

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

            line = (
                f"[VAL] Finished: score={outcome.score:.3f} | "
                f"TIR70-180={_fmt_pct(tir)} | TBR<70={_fmt_pct(tbr70)} | "
                f"TBR<54={_fmt_pct(tbr54)} | TAR>250={_fmt_pct(tar250)} | "
                f"failures={_fmt_rate(failures)}"
            )
            self._emit(line)

            if outcome.is_best and outcome.best_model_path is not None:
                best_line = (
                    f"[BEST] New best validation model saved at "
                    f"{outcome.num_timesteps:,} steps: "
                    f"{outcome.best_model_path}"
                )
                self._emit(best_line)
            else:
                # No new best.
                old_best = (
                    f"{self._best_score:.3f}"
                    if self._best_score is not None
                    else "n/a"
                )
                self._emit(
                    f"[VAL] No new best model. Current score="
                    f"{outcome.score:.3f}, best score so far={old_best}."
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


# Build the lazy proxies as module-level callables so users can import the
# names directly without paying the SB3 import cost up front.


def ProgressUpdateCallback(*args: Any, **kwargs: Any) -> Any:
    """Lazy constructor for the SB3 progress callback (Step 9)."""
    cls = _make_progress_callback_class()
    return cls(*args, **kwargs)


def PeriodicCheckpointCallback(*args: Any, **kwargs: Any) -> Any:
    """Lazy constructor for the SB3 periodic checkpoint callback (Step 9)."""
    cls = _make_checkpoint_callback_class()
    return cls(*args, **kwargs)


def ValidationCallback(*args: Any, **kwargs: Any) -> Any:
    """Lazy constructor for the SB3 validation callback (Step 10)."""
    cls = _make_validation_callback_class()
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
    extra_callbacks: Optional[Sequence[Any]] = None,
) -> Any:
    """Compose Step 9 + Step 10 callbacks into a SB3 ``CallbackList``.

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
    extra_callbacks
        Optional additional SB3 callbacks (e.g. emergency-stop in a later
        step) appended *after* the Step 9/10 callbacks.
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

    callbacks: List[Any] = []
    progress_cb: Optional[Any] = None
    if bool(config.progress.enabled):
        progress_cb = ProgressUpdateCallback(
            config,
            cp,
            total_timesteps=target,
        )
        callbacks.append(progress_cb)

    if bool(config.checkpoint.enabled):
        callbacks.append(
            PeriodicCheckpointCallback(
                config,
                cp,
                progress_callback=progress_cb,
            )
        )

    if bool(config.validation.enabled):
        callbacks.append(
            ValidationCallback(
                config,
                cp,
                env_factory=validation_env_factory,
                progress_callback=progress_cb,
            )
        )

    if extra_callbacks:
        callbacks.extend(list(extra_callbacks))

    return CallbackList(callbacks)
