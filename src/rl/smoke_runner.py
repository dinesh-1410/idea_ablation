"""Steps 12 & 13: shared smoke-run helpers (timing, verification, summary).

This module is **runner glue** used by:

- :mod:`scripts.train_ppo_local_smoke` (Step 12, 45,000 timesteps,
  ``DummyVecEnv``).
- :mod:`scripts.train_ppo_cloud_smoke` (Step 13, 100,000 timesteps,
  ``SubprocVecEnv``).

The helpers are intentionally **not** used inside pytest. Smoke runs are
real PPO training and they should never run in the unit test suite.

Public surface
--------------
- :class:`SmokeTiming` -- thin timing record (start / end / elapsed).
- :func:`format_elapsed_hhmmss` -- consistent ``HH:MM:SS`` formatter.
- :func:`build_run_summary` -- final ``run_summary.json`` payload.
- :func:`save_run_summary` -- atomic ``run_summary.json`` writer.
- :func:`verify_smoke_run_outputs` -- post-smoke verification, returns a
  ``smoke_verification_summary.json`` payload **and** writes it to the
  experiment directory.
- :func:`format_run_complete_banner`,
  :func:`format_run_failed_banner`,
  :func:`format_smoke_verification_banner` -- printable end-of-run
  banners used by the local + cloud scripts.
- :func:`ensure_tensorboard_for_sb3` -- fail-fast import check for smoke scripts.

The verification helper is split into per-component checks (vec-env
shape, checkpointing, validation, action logging, frame-stack obs
shape, deterministic patient/day assignment, numerical health, and
timing) so the individual results can be reported in the final banner
even when one component failed.
"""
from __future__ import annotations

import csv
import importlib
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from src.rl.callbacks import (
    CheckpointPaths,
    resolve_checkpoint_paths,
)
from src.rl.ppo_config import PPOConfig, create_experiment_layout

__all__ = [
    "ComponentCheck",
    "SmokeTiming",
    "build_run_summary",
    "ensure_tensorboard_for_sb3",
    "format_elapsed_hhmmss",
    "format_run_complete_banner",
    "format_run_failed_banner",
    "format_smoke_verification_banner",
    "save_run_summary",
    "save_smoke_verification_summary",
    "verify_smoke_run_outputs",
]

logger = logging.getLogger(__name__)


def ensure_tensorboard_for_sb3() -> None:
    """Fail fast if Stable-Baselines3 cannot open a TensorBoard log.

    Smoke scripts are not run under pytest, so :mod:`tests.conftest` does not
    run.  SB3 raises a terse ``ImportError`` when ``tensorboard_log`` is set
    but ``tensorboard`` (or PyTorch's ``torch.utils.tensorboard`` bridge) is
    missing; this helper exits with code 2 (matching ``tests.conftest``) and an
    interpreter-specific install hint.
    """
    try:
        importlib.import_module("tensorboard")
    except ImportError as exc:
        print(
            "The `tensorboard` package is required for PPO smoke runs (listed "
            "in requirements.txt). SB3 is configured with tensorboard_log; "
            "install TensorBoard in the same Python you use to launch this "
            "script.\n\n"
            f"  Current interpreter:\n    {sys.executable}\n\n"
            "  Install:\n"
            f'    "{sys.executable}" -m pip install tensorboard\n'
            "  or:\n"
            f'    "{sys.executable}" -m pip install -r requirements.txt\n',
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    try:
        importlib.import_module("torch.utils.tensorboard")
    except ImportError as exc:
        print(
            "PyTorch could not load `torch.utils.tensorboard` (needed when "
            "SB3 logs to TensorBoard). Ensure `tensorboard` is installed and "
            "matches your PyTorch version.\n\n"
            f"  Current interpreter:\n    {sys.executable}\n",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc


# -----------------------------------------------------------------------------
# Timing
# -----------------------------------------------------------------------------


@dataclass
class SmokeTiming:
    """Wall-clock book-keeping for a single smoke run."""

    start_time: float = field(default_factory=time.time)
    start_iso: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    end_time: Optional[float] = None
    end_iso: Optional[str] = None

    def stop(self) -> None:
        self.end_time = time.time()
        self.end_iso = datetime.now(timezone.utc).isoformat()

    @property
    def elapsed_seconds(self) -> float:
        if self.end_time is None:
            return float(time.time() - self.start_time)
        return float(self.end_time - self.start_time)

    @property
    def elapsed_hhmmss(self) -> str:
        return format_elapsed_hhmmss(self.elapsed_seconds)

    def steps_per_second(self, total_timesteps: int) -> float:
        s = self.elapsed_seconds
        if s <= 0:
            return float("nan")
        return float(total_timesteps) / float(s)


def format_elapsed_hhmmss(seconds: float) -> str:
    """Return ``HH:MM:SS`` for a non-negative second count (NaN-safe)."""
    if not (seconds == seconds) or seconds < 0:
        return "00:00:00"
    seconds_int = int(seconds)
    h, rem = divmod(seconds_int, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# -----------------------------------------------------------------------------
# JSON helpers (kept here so smoke scripts don't import private callbacks API)
# -----------------------------------------------------------------------------


def _atomic_write_json(
    path: Union[str, Path], payload: Mapping[str, Any], *, indent: int = 2
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=indent), encoding="utf-8")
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
    return str(value)


# -----------------------------------------------------------------------------
# Run summary
# -----------------------------------------------------------------------------


def build_run_summary(
    config: PPOConfig,
    *,
    paths: CheckpointPaths,
    vec_env_type: str,
    n_envs: int,
    n_steps: int,
    rollout_total_batch_size: int,
    total_timesteps_requested: int,
    total_timesteps_completed: int,
    total_timesteps_after_rollout_rounding: Optional[int] = None,
    timing: SmokeTiming,
    latest_checkpoint_path: Optional[Path] = None,
    best_validation_checkpoint_path: Optional[Path] = None,
    best_validation_score: Optional[float] = None,
    emergency_stop_triggered: bool = False,
    emergency_stop_reason: Optional[Mapping[str, Any]] = None,
    fallback_to_dummy_vec_env: Optional[bool] = None,
    smoke_verification_summary_path: Optional[Path] = None,
    available_vcpus: Optional[int] = None,
    usable_workers: Optional[int] = None,
    extra: Optional[Mapping[str, Any]] = None,
    glucose_range_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the canonical ``run_summary.json`` payload for a smoke run."""
    payload: Dict[str, Any] = {
        "run_mode": str(config.run_mode),
        "experiment_name": config.experiment_name,
        "experiment_dir": str(paths.experiment_root),
        "checkpoint_dir": str(paths.checkpoint_dir),
        "validation_dir": str(paths.validation_dir),
        "total_timesteps_requested": int(total_timesteps_requested),
        "total_timesteps_completed": int(total_timesteps_completed),
        "total_timesteps_after_rollout_rounding": (
            None
            if total_timesteps_after_rollout_rounding is None
            else int(total_timesteps_after_rollout_rounding)
        ),
        "vec_env_type": str(vec_env_type),
        "n_envs": int(n_envs),
        "n_steps": int(n_steps),
        "rollout_total_batch_size": int(rollout_total_batch_size),
        "seed": int(config._effective_seed()),
        "device": str(config.training_device),
        "latest_checkpoint_path": (
            None if latest_checkpoint_path is None else str(latest_checkpoint_path)
        ),
        "best_validation_checkpoint_path": (
            None
            if best_validation_checkpoint_path is None
            else str(best_validation_checkpoint_path)
        ),
        "best_validation_score": (
            None
            if best_validation_score is None
            else float(best_validation_score)
        ),
        "run_start_time": float(timing.start_time),
        "run_start_iso": timing.start_iso,
        "run_end_time": (
            None if timing.end_time is None else float(timing.end_time)
        ),
        "run_end_iso": timing.end_iso,
        "elapsed_seconds": float(timing.elapsed_seconds),
        "elapsed_hhmmss": timing.elapsed_hhmmss,
        "steps_per_second": (
            timing.steps_per_second(int(total_timesteps_completed))
            if total_timesteps_completed > 0
            else None
        ),
        "emergency_stop_triggered": bool(emergency_stop_triggered),
        "emergency_stop_reason": (
            None
            if emergency_stop_reason is None
            else _json_safe(dict(emergency_stop_reason))
        ),
        "fallback_to_dummy_vec_env": (
            None
            if fallback_to_dummy_vec_env is None
            else bool(fallback_to_dummy_vec_env)
        ),
        "smoke_verification_summary_path": (
            None
            if smoke_verification_summary_path is None
            else str(smoke_verification_summary_path)
        ),
        "available_vcpus": (
            None if available_vcpus is None else int(available_vcpus)
        ),
        "usable_workers": (
            None if usable_workers is None else int(usable_workers)
        ),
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
    if extra:
        payload["extra"] = _json_safe(dict(extra))
    return payload


def save_run_summary(
    payload: Mapping[str, Any], experiment_root: Union[str, Path]
) -> Path:
    """Write ``<experiment_root>/run_summary.json`` atomically."""
    return _atomic_write_json(
        Path(experiment_root) / "run_summary.json", payload
    )


# -----------------------------------------------------------------------------
# Component check
# -----------------------------------------------------------------------------


@dataclass
class ComponentCheck:
    """Result of one verification component."""

    name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "details": _json_safe(dict(self.details)),
            "errors": list(self.errors),
        }


def _ok(name: str, **details: Any) -> ComponentCheck:
    return ComponentCheck(name=name, passed=True, details=dict(details))


def _fail(name: str, error: str, **details: Any) -> ComponentCheck:
    return ComponentCheck(
        name=name,
        passed=False,
        details=dict(details),
        errors=[error],
    )


# -----------------------------------------------------------------------------
# Verification helpers
# -----------------------------------------------------------------------------


def _check_training_timesteps(
    *,
    expected_total: int,
    completed_total: int,
    n_envs: int,
    n_steps: int,
) -> ComponentCheck:
    rollout = int(n_envs) * int(n_steps)
    # SB3 always finishes a full rollout, so completed_total may exceed
    # expected_total by up to one rollout.
    upper = int(expected_total) + max(rollout, 1)
    lower = int(expected_total)
    if not (lower <= int(completed_total) <= upper):
        return _fail(
            "training_timesteps",
            f"completed_total={completed_total} not in "
            f"[{lower}, {upper}] for expected={expected_total} "
            f"with n_envs*n_steps={rollout}.",
            expected_total=int(expected_total),
            completed_total=int(completed_total),
            rollout_size=rollout,
        )
    return _ok(
        "training_timesteps",
        expected_total=int(expected_total),
        completed_total=int(completed_total),
        rollout_size=rollout,
    )


def _check_vectorization(
    *,
    expected_vec_env_type: str,
    actual_vec_env_type: str,
    expected_n_envs: Optional[int],
    actual_n_envs: int,
    expected_n_steps: Optional[int],
    actual_n_steps: int,
    expected_rollout_total: int,
) -> ComponentCheck:
    errors: List[str] = []
    if str(expected_vec_env_type) != str(actual_vec_env_type):
        errors.append(
            f"vec_env_type {actual_vec_env_type!r} != expected "
            f"{expected_vec_env_type!r}"
        )
    if expected_n_envs is not None and int(actual_n_envs) != int(
        expected_n_envs
    ):
        errors.append(
            f"n_envs={actual_n_envs} != expected {expected_n_envs}"
        )
    if expected_n_steps is not None and int(actual_n_steps) != int(
        expected_n_steps
    ):
        errors.append(
            f"n_steps={actual_n_steps} != expected {expected_n_steps}"
        )
    if int(actual_n_envs) * int(actual_n_steps) != int(expected_rollout_total):
        errors.append(
            f"n_envs * n_steps = {actual_n_envs * actual_n_steps} "
            f"!= expected rollout total {expected_rollout_total}"
        )
    details = {
        "expected_vec_env_type": str(expected_vec_env_type),
        "actual_vec_env_type": str(actual_vec_env_type),
        "expected_n_envs": expected_n_envs,
        "actual_n_envs": int(actual_n_envs),
        "expected_n_steps": expected_n_steps,
        "actual_n_steps": int(actual_n_steps),
        "expected_rollout_total": int(expected_rollout_total),
    }
    if errors:
        return ComponentCheck(
            name="vectorization",
            passed=False,
            details=details,
            errors=errors,
        )
    return _ok("vectorization", **details)


def _read_validation_history_rows(
    paths: CheckpointPaths,
) -> List[Dict[str, str]]:
    history_path = paths.validation_history_path
    if not history_path.is_file():
        return []
    with history_path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _require_best_validation_checkpoint_after_warmup(
    config: PPOConfig,
    *,
    completed_total_timesteps: int,
    history_rows: Sequence[Mapping[str, str]],
) -> bool:
    """True when an eligible validation was due and should have produced a best zip."""
    if not bool(config.validation.enabled):
        return False
    min_ts = int(config.effective_min_best_checkpoint_timestep())
    if int(completed_total_timesteps) < min_ts:
        return False
    for row in history_rows:
        try:
            ts = int(float(row.get("num_timesteps") or 0))
        except (TypeError, ValueError):
            continue
        if ts >= min_ts:
            return True
    return False


def _check_checkpointing(
    paths: CheckpointPaths, *, require_best_validation_checkpoint: bool
) -> ComponentCheck:
    errors: List[str] = []
    if not paths.latest_model_path.is_file():
        errors.append(
            f"latest_model.zip missing at {paths.latest_model_path}"
        )
    numbered = sorted(paths.checkpoint_dir.glob("checkpoint_step_*.zip"))
    if not numbered:
        errors.append(
            "no checkpoint_step_*.zip files found in "
            f"{paths.checkpoint_dir}"
        )
    if not paths.resume_metadata_path.is_file():
        errors.append(
            f"resume_metadata.json missing at {paths.resume_metadata_path}"
        )
    if require_best_validation_checkpoint and not paths.best_model_path.is_file():
        errors.append(
            "after min_best_checkpoint_timestep, validation succeeded but "
            "best_validation_model.zip missing "
            f"at {paths.best_model_path}"
        )
    if require_best_validation_checkpoint and not paths.best_metadata_path.is_file():
        errors.append(
            "after min_best_checkpoint_timestep, validation succeeded but "
            "best_validation_metadata.json missing "
            f"at {paths.best_metadata_path}"
        )
    details: Dict[str, Any] = {
        "latest_model_path": str(paths.latest_model_path),
        "numbered_checkpoints": [str(p) for p in numbered],
        "best_model_path": str(paths.best_model_path),
        "resume_metadata_path": str(paths.resume_metadata_path),
        "require_best_validation_checkpoint": bool(
            require_best_validation_checkpoint
        ),
    }
    if errors:
        return ComponentCheck(
            name="checkpointing",
            passed=False,
            details=details,
            errors=errors,
        )
    return _ok("checkpointing", **details)


def _check_validation(
    paths: CheckpointPaths,
    *,
    config: Optional[PPOConfig] = None,
    completed_total_timesteps: Optional[int] = None,
) -> ComponentCheck:
    errors: List[str] = []
    history_path = paths.validation_history_path
    history_rows: List[Dict[str, Any]] = []
    if not history_path.is_file():
        errors.append(f"validation_history.csv missing at {history_path}")
    else:
        with history_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                history_rows.append(dict(row))
        if not history_rows:
            errors.append(
                f"validation_history.csv has no rows at {history_path}"
            )

    per_run_jsons = sorted(paths.validation_dir.glob("validation_step_*.json"))
    per_run_csvs = sorted(paths.validation_dir.glob("validation_step_*.csv"))
    if not per_run_jsons:
        errors.append(
            "no validation_step_*.json files found in "
            f"{paths.validation_dir}"
        )
    best_score: Optional[float] = None
    if history_rows:
        last_row = history_rows[-1]
        score_str = last_row.get("validation_score") or last_row.get(
            "best_validation_score_so_far"
        )
        if score_str:
            try:
                best_score = float(score_str)
            except (TypeError, ValueError):
                best_score = None

    details: Dict[str, Any] = {
        "history_path": str(history_path),
        "n_validation_runs": len(history_rows),
        "per_run_json_files": [str(p) for p in per_run_jsons],
        "per_run_csv_files": [str(p) for p in per_run_csvs],
        "last_validation_score": best_score,
    }
    if config is not None and completed_total_timesteps is not None:
        require_best = _require_best_validation_checkpoint_after_warmup(
            config,
            completed_total_timesteps=int(completed_total_timesteps),
            history_rows=history_rows,
        )
        details["require_best_validation_checkpoint"] = bool(require_best)
        details["min_best_checkpoint_timestep"] = int(
            config.effective_min_best_checkpoint_timestep()
        )
    if errors:
        return ComponentCheck(
            name="validation",
            passed=False,
            details=details,
            errors=errors,
        )
    return _ok("validation", **details)


def _check_action_logging(
    *,
    log_dir: Path,
    action_log_subdir: str,
    split: str,
    expected_n_envs: int,
) -> ComponentCheck:
    expected_columns = (
        "raw_basal_multiplier",
        "raw_micro_bolus",
        "safe_basal_multiplier",
        "safe_micro_bolus",
        "shield_intervened",
        "patient_id",
        "day_id",
    )
    glucose_columns = ("glucose", "glucose_mgdl")
    iob_columns = ("iob", "iob_u")
    timestep_columns = ("timestep", "episode_step", "global_step_within_env")

    action_dir = Path(log_dir) / action_log_subdir
    errors: List[str] = []
    files_seen: List[str] = []
    columns_per_file: Dict[str, List[str]] = {}
    for rank in range(int(expected_n_envs)):
        fname = f"actions_{split}_rank{rank:03d}.csv"
        fpath = action_dir / fname
        if not fpath.is_file():
            errors.append(f"missing per-rank action log {fpath}")
            continue
        files_seen.append(str(fpath))
        with fpath.open("r", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                errors.append(f"empty per-rank action log {fpath}")
                continue
        columns_per_file[fname] = list(header)
        for col in expected_columns:
            if col not in header:
                errors.append(
                    f"action log {fname} missing required column {col!r}"
                )
        if not any(col in header for col in glucose_columns):
            errors.append(
                f"action log {fname} missing a glucose column "
                f"(any of {glucose_columns})"
            )
        if not any(col in header for col in iob_columns):
            errors.append(
                f"action log {fname} missing an IOB column "
                f"(any of {iob_columns})"
            )
        if not any(col in header for col in timestep_columns):
            errors.append(
                f"action log {fname} missing a timestep column "
                f"(any of {timestep_columns})"
            )
    details: Dict[str, Any] = {
        "action_log_dir": str(action_dir),
        "action_log_files": files_seen,
        "columns_per_file": columns_per_file,
        "expected_n_envs": int(expected_n_envs),
    }
    if errors:
        return ComponentCheck(
            name="action_logging",
            passed=False,
            details=details,
            errors=errors,
        )
    return _ok("action_logging", **details)


def _check_frame_stacking(
    config: PPOConfig, *, observed_obs_shape: Optional[Sequence[int]]
) -> ComponentCheck:
    expected_dim = int(config.observation.stacked_obs_dim)
    if observed_obs_shape is None:
        return _fail(
            "frame_stacking",
            "no observation shape was reported by the runner.",
            expected_dim=expected_dim,
        )
    shape = tuple(int(x) for x in observed_obs_shape)
    if not shape:
        return _fail(
            "frame_stacking",
            f"observation shape is empty; expected last dim {expected_dim}.",
            expected_dim=expected_dim,
            observed_shape=shape,
        )
    if shape[-1] != expected_dim:
        return _fail(
            "frame_stacking",
            f"observation last-dim {shape[-1]} != expected {expected_dim}.",
            expected_dim=expected_dim,
            observed_shape=shape,
        )
    return _ok(
        "frame_stacking",
        expected_dim=expected_dim,
        observed_shape=shape,
    )


def _check_deterministic_assignment(
    *, first_pair_indices: Optional[Sequence[int]]
) -> ComponentCheck:
    if first_pair_indices is None:
        return _ok(
            "deterministic_patient_day_assignment",
            note="no per-rank first-pair indices supplied; skipping.",
        )
    indices = list(int(i) for i in first_pair_indices)
    if len(indices) != len(set(indices)):
        return _fail(
            "deterministic_patient_day_assignment",
            f"two ranks share the same first patient/day pair index: "
            f"{indices}",
            first_pair_indices=indices,
        )
    return _ok(
        "deterministic_patient_day_assignment",
        first_pair_indices=indices,
    )


def _check_numerical_health(
    *,
    emergency_stop_triggered: bool,
    emergency_stop_reason: Optional[Mapping[str, Any]],
) -> ComponentCheck:
    if emergency_stop_triggered:
        return _fail(
            "numerical_health",
            "numerical NaN/Inf emergency stop was triggered during this run.",
            reason=_json_safe(dict(emergency_stop_reason or {})),
        )
    return _ok("numerical_health", reason=None)


def _check_timing(timing: SmokeTiming) -> ComponentCheck:
    errors: List[str] = []
    if timing.start_time is None or not math.isfinite(float(timing.start_time)):
        errors.append("run_start_time missing or non-finite")
    if timing.end_time is None or not math.isfinite(float(timing.end_time)):
        errors.append("run_end_time missing or non-finite")
    if timing.elapsed_seconds <= 0.0:
        errors.append(
            f"elapsed_seconds must be > 0; got {timing.elapsed_seconds}"
        )
    details = {
        "run_start_time": timing.start_time,
        "run_start_iso": timing.start_iso,
        "run_end_time": timing.end_time,
        "run_end_iso": timing.end_iso,
        "elapsed_seconds": timing.elapsed_seconds,
        "elapsed_hhmmss": timing.elapsed_hhmmss,
    }
    if errors:
        return ComponentCheck(
            name="timing",
            passed=False,
            details=details,
            errors=errors,
        )
    return _ok("timing", **details)


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _extract_sb3_actor_diagnostics(model: Any) -> Dict[str, Any]:
    """Best-effort PPO actor head stats (SB3 ``ActorCriticPolicy``)."""
    out: Dict[str, Any] = {"initial_target_action_documented": [0.8, 0.0]}
    try:
        import torch
    except ImportError:
        out["error"] = "torch_import_failed"
        return out
    pol = getattr(model, "policy", None)
    if pol is None:
        out["error"] = "missing_model.policy"
        return out
    try:
        an = getattr(pol, "action_net", None)
        if an is not None and getattr(an, "weight", None) is not None:
            out["action_net_weight_norm"] = float(
                torch.norm(an.weight.detach()).item()
            )
        else:
            out["action_net_weight_norm"] = None
        if an is not None and getattr(an, "bias", None) is not None:
            out["action_net_bias"] = [
                float(x)
                for x in an.bias.detach().cpu().flatten().tolist()
            ]
        else:
            out["action_net_bias"] = None
    except Exception as exc:  # pragma: no cover - defensive
        out["action_net_error"] = f"{type(exc).__name__}: {exc}"
    try:
        ls = getattr(pol, "log_std", None)
        if ls is not None:
            out["log_std"] = [
                float(x) for x in ls.detach().cpu().flatten().tolist()
            ]
        else:
            out["log_std"] = None
    except Exception as exc:  # pragma: no cover - defensive
        out["log_std_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _extract_tensorboard_sb3_training_summary(tb_root: Path) -> Dict[str, Any]:
    """Load last scalar values for common SB3 PPO training tags (if present)."""
    summary: Dict[str, Any] = {"tensorboard_log_root": str(tb_root)}
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        summary["error"] = "tensorboard_import_failed"
        return summary
    if not tb_root.is_dir():
        summary["error"] = "not_a_directory"
        return summary
    event_files = sorted(
        tb_root.rglob("events.out.tfevents.*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not event_files:
        summary["error"] = "no_event_files_under_root"
        return summary
    acc_path = event_files[0].parent
    ea = EventAccumulator(str(acc_path))
    try:
        ea.Reload()
    except Exception as exc:  # pragma: no cover - defensive
        summary["error"] = f"EventAccumulator_Reload:{type(exc).__name__}:{exc}"
        return summary
    scalar_tags = ea.Tags().get("scalars", [])
    needles = (
        "approx_kl",
        "clip_fraction",
        "entropy_loss",
        "policy_gradient_loss",
        "value_loss",
        "explained_variance",
    )
    matched: List[str] = []
    for tag in scalar_tags:
        tl = tag.lower()
        if any(n in tl for n in needles):
            matched.append(tag)
        elif tl.endswith("/std") or tl.split("/")[-1] == "std":
            matched.append(tag)
    matched = sorted(set(matched))
    per_tag: Dict[str, Any] = {}
    pg_values: List[float] = []
    for tag in matched:
        try:
            events = ea.Scalars(tag)
        except Exception:
            continue
        if not events:
            continue
        per_tag[tag] = {
            "last_step": int(events[-1].step),
            "last_value": float(events[-1].value),
            "first_step": int(events[0].step),
            "first_value": float(events[0].value),
            "n_events": int(len(events)),
        }
        if "policy_gradient_loss" in tag.lower():
            pg_values.extend(float(e.value) for e in events)
    summary["event_accumulator_dir"] = str(acc_path)
    summary["scalar_tags_matched"] = list(per_tag.keys())
    summary["scalars"] = per_tag
    if not pg_values:
        summary["policy_gradient_loss_missing"] = True
        summary["policy_gradient_loss_always_near_zero"] = None
    elif all(abs(v) < 1e-15 for v in pg_values):
        summary["policy_gradient_loss_missing"] = False
        summary["policy_gradient_loss_always_near_zero"] = True
    else:
        summary["policy_gradient_loss_missing"] = False
        summary["policy_gradient_loss_always_near_zero"] = False
    return summary


def _validation_episode_diagnostic_record(
    row: Mapping[str, Any],
) -> Dict[str, Any]:
    """Pick fields requested for smoke-run / validation logging."""
    n = int(row.get("episode_length") or 0)
    total_r = float(row.get("total_reward") or 0.0)
    rps = float(total_r) / float(n) if n > 0 else float("nan")
    return {
        "episode_total_reward": total_r,
        "episode_length": n,
        "reward_per_step": rps,
        "terminated": row.get("terminated"),
        "truncated": row.get("truncated"),
        "termination_reason": row.get("termination_reason"),
        "episode_end_summary": row.get("episode_end_summary"),
        "last_failure_reason": row.get("last_failure_reason"),
        "solver_failure": row.get("solver_failure"),
        "terminal_penalty_applied": row.get("terminal_penalty_applied"),
        "terminal_penalty_total": row.get("terminal_penalty_total"),
        "glucose_risk_penalty_total": row.get("glucose_risk_penalty_total"),
        "glucose_only_reward_total": row.get("glucose_only_reward_total"),
        "hypo_threshold_penalty_total": row.get("hypo_threshold_penalty_total"),
        "severe_hypo_penalty_total": row.get("severe_hypo_penalty_total"),
        "hyperglycemia_penalty_total": row.get("hyperglycemia_penalty_total"),
        "hyperglycemia_180_penalty_total": row.get(
            "hyperglycemia_180_penalty_total"
        ),
        "hyperglycemia_250_penalty_total": row.get(
            "hyperglycemia_250_penalty_total"
        ),
        "insulin_excess_penalty_total": row.get("insulin_excess_penalty_total"),
        "action_change_penalty_total": row.get("action_change_penalty_total"),
        "iob_penalty_total": row.get("iob_penalty_total"),
        "total_daily_insulin": row.get("total_daily_insulin"),
        "basal_insulin_episode_u": row.get("basal_insulin_episode_u"),
        "micro_bolus_insulin_episode_u": row.get("micro_bolus_insulin_episode_u"),
        "min_glucose": row.get("min_glucose"),
        "max_glucose": row.get("max_glucose"),
        "mean_glucose": row.get("mean_glucose"),
        "time_below_70_percent": row.get("time_below_70_percent"),
        "time_below_54_percent": row.get("time_below_54_percent"),
        "time_above_250_percent": row.get("time_above_250_percent"),
    }


def _ternary_yy_no(val: Optional[bool]) -> str:
    if val is True:
        return "YES"
    if val is False:
        return "NO"
    return "UNKNOWN"


def _collect_reward_diagnostics_for_smoke(
    config: PPOConfig,
    cp: CheckpointPaths,
    *,
    log_dir: Path,
    train_split: str,
    n_train_envs: int,
) -> Dict[str, Any]:
    """Post-smoke validation rerolls + conservative baseline + Monitor parse."""
    from stable_baselines3 import PPO

    from src.rl.callbacks import build_validation_env_factory
    from src.rl.ppo_config import compute_validation_score
    from src.rl.validation import (
        ActionStepCollector,
        FixedActionValidationModel,
        aggregate_action_step_collector,
        aggregate_validation_metrics,
        parse_training_monitor_episodes,
        run_validation_episode,
    )

    raw_n = config.validation.n_episodes
    if raw_n is None:
        n_episodes = 10
    elif isinstance(raw_n, str):
        try:
            n_episodes = max(1, int(raw_n))
        except ValueError:
            n_episodes = 10
    else:
        n_episodes = max(1, int(raw_n))

    out: Dict[str, Any] = {
        "validation_split": str(config.validation.split),
        "n_validation_episodes": int(n_episodes),
        "conservative_baseline_action": [0.8, 0.0],
    }

    layout = create_experiment_layout(
        config.paths, experiment_name=config.experiment_name
    )
    out["sb3_training_tensorboard_summary"] = _extract_tensorboard_sb3_training_summary(
        layout.tensorboard_log_dir
    )

    monitor_eps = parse_training_monitor_episodes(
        log_dir, split=str(train_split), n_envs=int(n_train_envs)
    )
    out["training_monitor_episodes"] = monitor_eps
    for ep in monitor_eps:
        logger.info(
            "[SMOKE reward_diag][train_monitor rank=%s idx=%s] %s",
            ep.get("env_rank"),
            ep.get("episode_index"),
            json.dumps(ep, default=str),
        )

    posthoc_dir = cp.experiment_root / "logs" / "smoke_posthoc_validation"
    posthoc_dir.mkdir(parents=True, exist_ok=True)
    val_factory = build_validation_env_factory(
        config, log_dir=posthoc_dir, use_action_logging=False
    )

    print(
        "[BASELINE POST-HOC] Using fixed action [0.8, 0.0].",
        flush=True,
    )

    rows_conservative: List[Dict[str, Any]] = []
    env_c = val_factory()
    try:
        conservative = FixedActionValidationModel([0.8, 0.0])
        for ep in range(n_episodes):
            metrics = run_validation_episode(env_c, conservative, episode_index=ep)
            row = metrics.to_row()
            rows_conservative.append(row)
            logger.info(
                "[SMOKE reward_diag][conservative_validation ep=%s] %s",
                ep,
                json.dumps(
                    _validation_episode_diagnostic_record(row), default=str
                ),
            )
    finally:
        env_c.close()

    agg_c = aggregate_validation_metrics(rows_conservative)
    score_c = float(compute_validation_score(agg_c))
    out["conservative_baseline_score"] = float(score_c)
    logger.info(
        "[SMOKE] conservative posthoc validation summary: failure_count=%s "
        "failure_rate_percent=%s termination_reason_counts=%s "
        "last_failure_reason_counts=%s",
        agg_c.get("failure_count"),
        agg_c.get("failure_rate_percent"),
        agg_c.get("termination_reason_counts"),
        agg_c.get("last_failure_reason_counts"),
    )

    best_meta = _read_json_if_exists(cp.best_metadata_path)
    out["best_validation_checkpoint_metadata"] = best_meta
    meta_ts: Optional[int] = None
    meta_val_score: Optional[float] = None
    if best_meta:
        try:
            meta_ts = int(best_meta.get("num_timesteps"))
        except (TypeError, ValueError):
            meta_ts = None
        vs = best_meta.get("validation_score")
        try:
            meta_val_score = float(vs) if vs is not None else None
        except (TypeError, ValueError):
            meta_val_score = None
    else:
        logger.warning(
            "smoke_runner: missing or invalid best_validation_metadata.json at %s",
            cp.best_metadata_path,
        )
        print(
            f"[PPO POST-HOC] WARNING: missing checkpoint metadata at "
            f"{cp.best_metadata_path}",
            flush=True,
        )

    rows_ppo: List[Dict[str, Any]] = []
    agg_p: Dict[str, Any] = {}
    score_p: Optional[float] = None
    ppo_err: Optional[str] = None
    action_collector = ActionStepCollector()
    model_for_actor: Any = None

    best_path = cp.best_model_path
    latest_path = cp.latest_model_path

    if best_path.is_file():
        out["ppo_posthoc_best_checkpoint_path"] = str(best_path.resolve())
        print(
            "[PPO POST-HOC] Using model.predict(..., deterministic=True) "
            "for PPO actions.",
            flush=True,
        )
        env_p = val_factory()
        try:
            model = PPO.load(str(best_path), env=env_p)
            if not isinstance(model, PPO):
                ppo_err = f"expected stable_baselines3.PPO, got {type(model)}"
            else:
                nt_loaded = getattr(model, "num_timesteps", None)
                out["ppo_posthoc_loaded_num_timesteps"] = (
                    int(nt_loaded) if nt_loaded is not None else None
                )
                if meta_ts is not None:
                    print(
                        f"[PPO POST-HOC] Loaded best validation checkpoint "
                        f"from timestep {meta_ts}.",
                        flush=True,
                    )
                else:
                    print(
                        "[PPO POST-HOC] Loaded best validation checkpoint "
                        "(training timestep from metadata unavailable).",
                        flush=True,
                    )
                model_for_actor = model
                for ep in range(n_episodes):
                    metrics = run_validation_episode(
                        env_p,
                        model,
                        episode_index=ep,
                        action_collector=action_collector,
                    )
                    row = metrics.to_row()
                    rows_ppo.append(row)
                    logger.info(
                        "[SMOKE reward_diag][ppo_validation ep=%s] %s",
                        ep,
                        json.dumps(
                            _validation_episode_diagnostic_record(row),
                            default=str,
                        ),
                    )
                if rows_ppo:
                    agg_p = aggregate_validation_metrics(rows_ppo)
                    score_p = float(compute_validation_score(agg_p))
                    logger.info(
                        "[SMOKE] PPO posthoc validation summary: "
                        "failure_count=%s failure_rate_percent=%s "
                        "termination_reason_counts=%s "
                        "last_failure_reason_counts=%s",
                        agg_p.get("failure_count"),
                        agg_p.get("failure_rate_percent"),
                        agg_p.get("termination_reason_counts"),
                        agg_p.get("last_failure_reason_counts"),
                    )
        except Exception as exc:
            ppo_err = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "smoke_runner: PPO post-hoc validation failed: %s", ppo_err
            )
        finally:
            env_p.close()
    else:
        ppo_err = f"best model missing at {best_path}"

    out["best_checkpoint_posthoc_score"] = score_p
    action_diag = aggregate_action_step_collector(action_collector)
    out["ppo_action_diagnostics"] = action_diag
    frac_near = action_diag.get(
        "fraction_actions_exactly_baseline_or_near_baseline"
    )
    mdb = action_diag.get("mean_abs_basal_delta_from_baseline")
    mdbol = action_diag.get("mean_abs_bolus_delta_from_baseline")
    pfrac = (
        float(frac_near) * 100.0
        if frac_near is not None and math.isfinite(float(frac_near))
        else float("nan")
    )
    print(
        "[PPO ACTION DIAGNOSTICS]\n"
        f"Mean PPO action: basal={action_diag.get('ppo_mean_raw_basal')}, "
        f"bolus={action_diag.get('ppo_mean_raw_micro_bolus')}\n"
        "Mean abs delta from baseline: "
        f"basal={mdb}, bolus={mdbol}\n"
        f"Near-baseline action fraction: {pfrac:.4f}%",
        flush=True,
    )

    rows_latest: List[Dict[str, Any]] = []
    agg_latest: Dict[str, Any] = {}
    score_latest: Optional[float] = None
    latest_err: Optional[str] = None
    if latest_path.is_file():
        if (
            best_path.is_file()
            and latest_path.resolve() == best_path.resolve()
        ):
            rows_latest = list(rows_ppo)
            agg_latest = dict(agg_p) if agg_p else {}
            score_latest = score_p
        else:
            env_l = val_factory()
            try:
                m_l = PPO.load(str(latest_path), env=env_l)
                if not isinstance(m_l, PPO):
                    latest_err = f"expected PPO, got {type(m_l)}"
                else:
                    model_for_actor = m_l
                    for ep in range(n_episodes):
                        m = run_validation_episode(env_l, m_l, episode_index=ep)
                        rows_latest.append(m.to_row())
                    if rows_latest:
                        agg_latest = aggregate_validation_metrics(rows_latest)
                        score_latest = float(
                            compute_validation_score(agg_latest)
                        )
            except Exception as exc:
                latest_err = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "smoke_runner: latest-checkpoint post-hoc failed: %s",
                    latest_err,
                )
            finally:
                env_l.close()
    else:
        latest_err = f"latest model missing at {latest_path}"

    out["validation_episodes_ppo_latest_checkpoint"] = rows_latest
    out["aggregate_ppo_latest_checkpoint"] = agg_latest
    out["latest_checkpoint_posthoc_score"] = score_latest
    if latest_err is not None:
        out["latest_checkpoint_posthoc_error"] = latest_err

    if model_for_actor is not None:
        ad = _extract_sb3_actor_diagnostics(model_for_actor)
        out["actor_diagnostics"] = ad
        wn = ad.get("action_net_weight_norm")
        print(
            "[ACTOR DIAGNOSTICS]\n"
            f"action_net_bias = {ad.get('action_net_bias')}\n"
            f"action_net_weight_norm = {wn}\n"
            f"log_std = {ad.get('log_std')}\n"
            f"initial target action (documented) = "
            f"{ad.get('initial_target_action_documented')}",
            flush=True,
        )

    out["validation_episodes_conservative_baseline"] = rows_conservative
    out["validation_episodes_ppo_best_checkpoint"] = rows_ppo
    out["aggregate_conservative_baseline"] = agg_c
    out["aggregate_ppo_best_checkpoint"] = agg_p
    out["conservative_baseline_validation_score"] = score_c
    out["ppo_validation_score_posthoc"] = score_p
    if ppo_err is not None:
        out["ppo_posthoc_error"] = ppo_err

    def _clinical_trio(
        agg: Mapping[str, Any],
    ) -> Dict[str, Optional[float]]:
        def _f(key: str) -> Optional[float]:
            v = agg.get(key)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return None
            return fv if math.isfinite(fv) else None

        return {
            "TIR_70_180_mean_pct": _f("mean_TIR_70_180"),
            "TBR_below_70_mean_pct": _f("mean_TBR_70"),
            "TAR_above_180_mean_pct": _f("mean_TAR_180"),
        }

    trio_p = _clinical_trio(agg_p)
    trio_c = _clinical_trio(agg_c)
    mean_r_p = agg_p.get("mean_episode_reward")
    mean_r_c = agg_c.get("mean_episode_reward")
    delta_mean_r: Optional[float] = None
    if (
        mean_r_p is not None
        and mean_r_c is not None
        and ppo_err is None
        and math.isfinite(float(mean_r_p))
        and math.isfinite(float(mean_r_c))
    ):
        delta_mean_r = float(mean_r_p) - float(mean_r_c)

    delta_score: Optional[float] = None
    if score_p is not None and math.isfinite(score_p) and ppo_err is None:
        delta_score = float(score_p) - float(score_c)

    out["ppo_vs_conservative_baseline"] = {
        "baseline_action": [0.8, 0.0],
        "n_episodes": int(n_episodes),
        "ppo_validation_score": score_p,
        "conservative_baseline_validation_score": score_c,
        "validation_score_delta_ppo_minus_baseline": delta_score,
        "ppo_mean_episode_reward": mean_r_p,
        "conservative_mean_episode_reward": mean_r_c,
        "mean_episode_reward_delta_ppo_minus_baseline": delta_mean_r,
        "ppo_TIR_TBR_TAR_mean_pct": trio_p,
        "conservative_TIR_TBR_TAR_mean_pct": trio_c,
    }

    ppo_differs_from_baseline: Optional[bool] = None
    if ppo_err is None and frac_near is not None and math.isfinite(
        float(frac_near)
    ):
        fd = 0.0
        if mdb is not None and math.isfinite(float(mdb)):
            fd = max(fd, float(mdb))
        if mdbol is not None and math.isfinite(float(mdbol)):
            fd = max(fd, float(mdbol))
        ppo_differs_from_baseline = float(frac_near) < 1.0 - 1e-9 or fd > 1e-5

    ckpt_differ: Optional[bool] = None
    if (
        score_p is not None
        and score_latest is not None
        and math.isfinite(float(score_p))
        and math.isfinite(float(score_latest))
        and latest_err is None
        and ppo_err is None
    ):
        ckpt_differ = abs(float(score_p) - float(score_latest)) > 1e-6

    actor_changed: Optional[bool] = None
    ad = out.get("actor_diagnostics")
    if isinstance(ad, Mapping):
        bias = ad.get("action_net_bias")
        wn_a = ad.get("action_net_weight_norm")
        if (
            isinstance(bias, list)
            and len(bias) >= 2
            and wn_a is not None
            and isinstance(wn_a, (int, float))
            and math.isfinite(float(wn_a))
        ):
            b_match = (
                abs(float(bias[0]) - 0.8) < 1e-5
                and abs(float(bias[1]) - 0.0) < 1e-5
            )
            actor_changed = not (b_match and float(wn_a) < 1e-12)

    out["ppo_learning_check"] = {
        "PPO_differs_from_conservative_baseline": ppo_differs_from_baseline,
        "latest_checkpoint_differs_from_best_checkpoint": ckpt_differ,
        "actor_parameters_changed_from_initialization_heuristic": actor_changed,
        "best_validation_metadata_num_timesteps": meta_ts,
        "best_validation_metadata_validation_score": meta_val_score,
    }

    print(
        "[PPO LEARNING CHECK]\n"
        "PPO differs from conservative baseline: "
        f"{_ternary_yy_no(ppo_differs_from_baseline)}\n"
        "Latest checkpoint differs from best checkpoint: "
        f"{_ternary_yy_no(ckpt_differ)}\n"
        "Actor parameters changed from initialization: "
        f"{_ternary_yy_no(actor_changed)}",
        flush=True,
    )
    warn_idle = (
        ppo_differs_from_baseline is False
        and ppo_err is None
        and frac_near is not None
        and float(frac_near) >= 1.0 - 1e-9
    )
    if warn_idle:
        print(
            "[PPO LEARNING WARNING]\n"
            "The PPO policy is still effectively identical to the conservative "
            "baseline. This may be acceptable for a very short smoke run, but "
            "if it persists after cloud_smoke or longer training, investigate "
            "actor updates, action scaling, and post-hoc evaluation action "
            "source.",
            flush=True,
        )

    return out


# -----------------------------------------------------------------------------
# Public verification entrypoint
# -----------------------------------------------------------------------------


def verify_smoke_run_outputs(
    config: PPOConfig,
    *,
    run_summary: Mapping[str, Any],
    paths: Optional[CheckpointPaths] = None,
    log_dir: Optional[Path] = None,
    split: str = "train",
    expected_n_envs: Optional[int] = None,
    expected_n_steps: Optional[int] = None,
    expected_total_timesteps: Optional[int] = None,
    completed_total_timesteps: Optional[int] = None,
    expected_vec_env_type: Optional[str] = None,
    actual_vec_env_type: Optional[str] = None,
    observed_obs_shape: Optional[Sequence[int]] = None,
    first_pair_indices: Optional[Sequence[int]] = None,
    timing: Optional[SmokeTiming] = None,
) -> Dict[str, Any]:
    """Run all post-smoke verification checks and return a summary dict.

    The summary is also written to
    ``<experiment_root>/smoke_verification_summary.json`` via
    :func:`save_smoke_verification_summary`.

    Parameters mirror the kwargs already known to the smoke runner; we
    accept them explicitly so this helper can be unit-tested without
    actually running PPO.
    """
    cp = paths if paths is not None else resolve_checkpoint_paths(config)
    cp.ensure_directories()

    rollout_total = int(config.hyperparams.rollout_total_batch_size)
    n_envs = int(
        expected_n_envs
        if expected_n_envs is not None
        else (run_summary.get("n_envs") or config.effective_n_envs() or 0)
    )
    n_steps = int(
        expected_n_steps
        if expected_n_steps is not None
        else (run_summary.get("n_steps") or config.effective_n_steps() or 0)
    )
    actual_vec = (
        str(actual_vec_env_type)
        if actual_vec_env_type is not None
        else str(run_summary.get("vec_env_type") or "")
    )
    expected_vec = (
        str(expected_vec_env_type)
        if expected_vec_env_type is not None
        else str(config.resolved_run_mode().vec_env_type)
    )
    expected_total = int(
        expected_total_timesteps
        if expected_total_timesteps is not None
        else (
            run_summary.get("total_timesteps_requested")
            or run_summary.get("total_timesteps_completed")
            or 0
        )
    )
    completed_total = int(
        completed_total_timesteps
        if completed_total_timesteps is not None
        else (run_summary.get("total_timesteps_completed") or 0)
    )

    if timing is None:
        timing = SmokeTiming(
            start_time=float(run_summary.get("run_start_time") or 0.0),
            start_iso=str(run_summary.get("run_start_iso") or ""),
            end_time=float(run_summary.get("run_end_time") or 0.0),
            end_iso=str(run_summary.get("run_end_iso") or ""),
        )

    log_dir_path = (
        Path(log_dir)
        if log_dir is not None
        else cp.experiment_root / "logs"
    )

    history_rows_early = _read_validation_history_rows(cp)
    require_best = _require_best_validation_checkpoint_after_warmup(
        config,
        completed_total_timesteps=int(completed_total),
        history_rows=history_rows_early,
    )

    components: List[ComponentCheck] = [
        _check_training_timesteps(
            expected_total=expected_total,
            completed_total=completed_total,
            n_envs=n_envs,
            n_steps=n_steps,
        ),
        _check_vectorization(
            expected_vec_env_type=expected_vec,
            actual_vec_env_type=actual_vec,
            expected_n_envs=expected_n_envs,
            actual_n_envs=n_envs,
            expected_n_steps=expected_n_steps,
            actual_n_steps=n_steps,
            expected_rollout_total=rollout_total,
        ),
        _check_checkpointing(
            cp,
            require_best_validation_checkpoint=require_best,
        ),
        _check_validation(
            cp,
            config=config,
            completed_total_timesteps=int(completed_total),
        ),
        _check_action_logging(
            log_dir=log_dir_path,
            action_log_subdir=str(config.logging.action_log_subdir),
            split=str(split),
            expected_n_envs=int(n_envs),
        ),
        _check_frame_stacking(
            config, observed_obs_shape=observed_obs_shape
        ),
        _check_deterministic_assignment(
            first_pair_indices=first_pair_indices
        ),
        _check_numerical_health(
            emergency_stop_triggered=bool(
                run_summary.get("emergency_stop_triggered")
            ),
            emergency_stop_reason=run_summary.get("emergency_stop_reason"),
        ),
        _check_timing(timing),
    ]

    summary: Dict[str, Any] = {
        "run_mode": str(config.run_mode),
        "experiment_dir": str(cp.experiment_root),
        "checkpoint_dir": str(cp.checkpoint_dir),
        "validation_dir": str(cp.validation_dir),
        "n_envs": int(n_envs),
        "n_steps": int(n_steps),
        "expected_total_timesteps": int(expected_total),
        "completed_total_timesteps": int(completed_total),
        "vec_env_type": str(actual_vec),
        "components": [c.to_dict() for c in components],
        "overall_passed": bool(all(c.passed for c in components)),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "require_best_validation_checkpoint": bool(require_best),
        "min_best_checkpoint_timestep": int(
            config.effective_min_best_checkpoint_timestep()
        ),
    }
    try:
        summary["reward_diagnostics"] = _collect_reward_diagnostics_for_smoke(
            config,
            cp,
            log_dir=log_dir_path,
            train_split=str(split),
            n_train_envs=int(n_envs),
        )
        rd_ok = summary.get("reward_diagnostics")
        if isinstance(rd_ok, Mapping):
            plc = rd_ok.get("ppo_learning_check")
            if isinstance(plc, Mapping):
                summary["ppo_learning_check"] = plc
    except Exception as exc:  # pragma: no cover - exercised via smoke scripts
        logger.warning(
            "smoke_runner: reward-diagnostics block failed",
            exc_info=True,
        )
        summary["reward_diagnostics"] = {
            "error": f"{type(exc).__name__}: {exc}",
        }
    return summary


def save_smoke_verification_summary(
    summary: Mapping[str, Any], experiment_root: Union[str, Path]
) -> Path:
    """Write ``<experiment_root>/smoke_verification_summary.json`` atomically."""
    return _atomic_write_json(
        Path(experiment_root) / "smoke_verification_summary.json", summary
    )


# -----------------------------------------------------------------------------
# Banner formatters
# -----------------------------------------------------------------------------


def format_run_complete_banner(
    *,
    run_mode: str,
    total_timesteps: int,
    elapsed_hhmmss: str,
    steps_per_second: Optional[float],
    latest_checkpoint_path: Optional[Path],
    best_validation_checkpoint_path: Optional[Path],
    best_validation_score: Optional[float],
    available_vcpus: Optional[int] = None,
    usable_workers: Optional[int] = None,
    n_envs: Optional[int] = None,
    n_steps: Optional[int] = None,
) -> str:
    speed = (
        f"{steps_per_second:.1f}"
        if steps_per_second is not None and math.isfinite(float(steps_per_second))
        else "n/a"
    )
    best_score_str = (
        f"{best_validation_score:.3f}"
        if best_validation_score is not None
        and math.isfinite(float(best_validation_score))
        else "n/a"
    )
    lines = [
        "[RUN COMPLETE]",
        f"Run mode: {run_mode}",
        f"Total timesteps: {int(total_timesteps):,}",
    ]
    if available_vcpus is not None:
        lines.append(f"Available vCPUs: {int(available_vcpus)}")
    if usable_workers is not None:
        lines.append(f"Usable workers: {int(usable_workers)}")
    if n_envs is not None:
        lines.append(f"n_envs: {int(n_envs)}")
    if n_steps is not None:
        lines.append(f"n_steps: {int(n_steps)}")
    lines.extend(
        [
            f"Elapsed time: {elapsed_hhmmss}",
            f"Average speed: {speed} steps/sec",
            f"Latest checkpoint: {latest_checkpoint_path}",
            f"Best validation checkpoint: {best_validation_checkpoint_path}",
            f"Best validation score: {best_score_str}",
        ]
    )
    return "\n".join(lines)


def format_run_failed_banner(
    *,
    run_mode: str,
    failed_at_timestep: Optional[int],
    elapsed_hhmmss: str,
    error_message: str,
) -> str:
    return "\n".join(
        [
            "[RUN FAILED]",
            f"Run mode: {run_mode}",
            f"Failed at timestep: {failed_at_timestep if failed_at_timestep is not None else 'unknown'}",
            f"Elapsed time before failure: {elapsed_hhmmss}",
            f"Error: {error_message}",
        ]
    )


def _component_status(
    components: Sequence[Mapping[str, Any]], name: str
) -> str:
    for c in components:
        if str(c.get("name")) == name:
            return "PASS" if bool(c.get("passed")) else "FAIL"
    return "SKIP"


def format_smoke_verification_banner(
    summary: Mapping[str, Any],
    *,
    run_mode: str,
    total_timesteps: int,
    elapsed_hhmmss: str,
    available_vcpus: Optional[int] = None,
    n_envs: Optional[int] = None,
    n_steps: Optional[int] = None,
) -> str:
    components = list(summary.get("components") or [])
    overall = "PASS" if bool(summary.get("overall_passed")) else "FAIL"
    lines = [
        "[SMOKE TEST COMPLETE]",
        f"Run mode: {run_mode}",
        f"Timesteps: {int(total_timesteps):,}",
        f"Elapsed time: {elapsed_hhmmss}",
    ]
    if available_vcpus is not None:
        lines.append(f"Available vCPUs: {int(available_vcpus)}")
    if n_envs is not None:
        lines.append(f"n_envs: {int(n_envs)}")
    if n_steps is not None:
        lines.append(f"n_steps: {int(n_steps)}")
    lines.extend(
        [
            f"Vectorization: {_component_status(components, 'vectorization')}",
            f"Checkpointing: {_component_status(components, 'checkpointing')}",
            f"Validation: {_component_status(components, 'validation')}",
            f"Action logging: {_component_status(components, 'action_logging')}",
            f"Frame stacking: {_component_status(components, 'frame_stacking')}",
            f"Numerical health: {_component_status(components, 'numerical_health')}",
            f"Overall status: {overall}",
        ]
    )
    if overall != "PASS":
        lines.append(
            "[SMOKE TEST WARNING] Some components failed verification. "
            "Check smoke_verification_summary.json."
        )
    cmp_block = (summary.get("reward_diagnostics") or {}).get(
        "ppo_vs_conservative_baseline"
    )
    if isinstance(cmp_block, Mapping):
        lines.append("---")
        lines.append(
            "[PPO vs conservative baseline [0.8, 0.0] on validation split]"
        )
        lines.append(
            f"  PPO val score (post-hoc): {cmp_block.get('ppo_validation_score')}"
        )
        lines.append(
            "  Conservative val score: "
            f"{cmp_block.get('conservative_baseline_validation_score')}"
        )
        lines.append(
            "  Score delta (PPO - baseline): "
            f"{cmp_block.get('validation_score_delta_ppo_minus_baseline')}"
        )
        lines.append(
            f"  PPO mean episode reward: {cmp_block.get('ppo_mean_episode_reward')}"
        )
        lines.append(
            "  Baseline mean episode reward: "
            f"{cmp_block.get('conservative_mean_episode_reward')}"
        )
        lines.append(
            "  Mean ep reward delta (PPO - baseline): "
            f"{cmp_block.get('mean_episode_reward_delta_ppo_minus_baseline')}"
        )
        lines.append(
            f"  PPO TIR/TBR/TAR %: {cmp_block.get('ppo_TIR_TBR_TAR_mean_pct')}"
        )
        lines.append(
            "  Baseline TIR/TBR/TAR %: "
            f"{cmp_block.get('conservative_TIR_TBR_TAR_mean_pct')}"
        )
    rd = summary.get("reward_diagnostics")
    if isinstance(rd, Mapping):
        bscore = rd.get("best_checkpoint_posthoc_score")
        lscore = rd.get("latest_checkpoint_posthoc_score")
        cscore = rd.get("conservative_baseline_score")
        lines.append("---")
        lines.append("[POST-HOC CHECKPOINT SCORES]")
        lines.append(f"  Conservative baseline: {cscore}")
        lines.append(f"  Best checkpoint (post-hoc): {bscore}")
        lines.append(f"  Latest checkpoint (post-hoc): {lscore}")
        tb = rd.get("sb3_training_tensorboard_summary")
        if isinstance(tb, Mapping) and tb.get("scalars"):
            lines.append("---")
            lines.append("[SB3 TRAINING SCALARS] (TensorBoard tail)")
            for tag, payload in sorted(tb.get("scalars", {}).items()):
                if isinstance(payload, Mapping):
                    lines.append(
                        f"  {tag}: last={payload.get('last_value')} "
                        f"(step {payload.get('last_step')})"
                    )
            if tb.get("policy_gradient_loss_always_near_zero") is True:
                lines.append(
                    "  Note: policy_gradient_loss series all ~0 — verify "
                    "optimizer/loss wiring."
                )
            if tb.get("policy_gradient_loss_missing"):
                lines.append(
                    "  Note: policy_gradient_loss tag not found in TensorBoard."
                )
        plc = summary.get("ppo_learning_check")
        if isinstance(plc, Mapping):
            lines.append("---")
            lines.append("[PPO LEARNING CHECK]")
            lines.append(
                "  PPO differs from conservative baseline: "
                f"{_ternary_yy_no(plc.get('PPO_differs_from_conservative_baseline'))}"
            )
            lines.append(
                "  Latest checkpoint differs from best checkpoint: "
                f"{_ternary_yy_no(plc.get('latest_checkpoint_differs_from_best_checkpoint'))}"
            )
            lines.append(
                "  Actor parameters changed from initialization: "
                f"{_ternary_yy_no(plc.get('actor_parameters_changed_from_initialization_heuristic'))}"
            )
    return "\n".join(lines)
