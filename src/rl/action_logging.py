"""Step 3: action/safety logging wrapper for the PPO controller.

Read-only Gymnasium wrapper. It records, per env step:

- raw action requested by PPO,
- safe / delivered action (read from the underlying env's info dict),
- whether the safety shield intervened and which reasons,
- glucose, IOB, reward, terminated/truncated,
- patient/day metadata threaded by Step 1.

Wrapper order (as specified by the project plan):

    HovorkaGymEnv
    -> PatientDayHovorkaEnv      (Step 1: deterministic patient/day; info enriched)
    -> ActionSafetyLoggingWrapper (this module)
    -> FlatFrameStackWrapper      (Step 2: 48 x 14 stacked obs)

The wrapper does NOT modify actions, observations, rewards, terminated/truncated,
or apply the safety shield -- that stays in the base env. It only records.

Files (one per env rank, to avoid SubprocVecEnv write conflicts):

- ``actions_<split>_rank<NNN>.csv``
- ``episode_summary_<split>_rank<NNN>.csv``  (optional, per ``log_episode_summaries``)

CSV format is the default for easy inspection; JSONL is also supported via
``PPOLoggingConfig.action_log_format``.
"""
from __future__ import annotations

import csv
import json
import logging
import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover - guarded so import errors are loud
    raise ImportError(
        "gymnasium is required by src.rl.action_logging. "
        "Install via `pip install gymnasium`."
    ) from exc

from src.rl.ppo_config import PPOConfig

__all__ = [
    "ActionSafetyLoggingWrapper",
    "DEFAULT_ACTION_LOG_FIELDS",
    "DEFAULT_EPISODE_SUMMARY_FIELDS",
    "wrap_with_action_logging",
]

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Field schemas
# -----------------------------------------------------------------------------

DEFAULT_ACTION_LOG_FIELDS: Tuple[str, ...] = (
    "global_step_within_env",
    "episode_index",
    "episode_step",
    "split",
    "env_rank",
    "n_envs",
    "patient_id",
    "day_id",
    "pair_id",
    "raw_basal_multiplier",
    "raw_micro_bolus",
    "safe_basal_multiplier",
    "safe_micro_bolus",
    "shield_intervened",
    "shield_reasons",
    "glucose_mgdl",
    "iob_u",
    "reward",
    "terminated",
    "truncated",
    "scheduled_basal_u_per_h",
    "insulin_u_per_h",
    "total_insulin_u_this_step",
    "latest_meal_carbs_g",
    "time_since_latest_meal_min",
    "solver_success",
    "failure_reason",
)
"""Column order for the per-step action/safety log CSV / JSONL."""

DEFAULT_EPISODE_SUMMARY_FIELDS: Tuple[str, ...] = (
    "split",
    "env_rank",
    "episode_index",
    "patient_id",
    "day_id",
    "pair_id",
    "episode_length",
    "total_reward",
    "mean_glucose_mgdl",
    "min_glucose_mgdl",
    "max_glucose_mgdl",
    "total_insulin_u",
    "shield_intervention_count",
    "terminated",
    "truncated",
    "termination_reason",
)


# -----------------------------------------------------------------------------
# Shield-info adapter
# -----------------------------------------------------------------------------


_SAFE_BASAL_KEYS = (
    "delivered_basal_multiplier",
    "safe_basal_multiplier",
    "shielded_basal_multiplier",
    "final_basal_multiplier",
)
_SAFE_BOLUS_KEYS = (
    "delivered_micro_bolus_u",
    "safe_micro_bolus",
    "safe_micro_bolus_u",
    "shielded_micro_bolus",
    "shielded_micro_bolus_u",
    "final_micro_bolus_u",
    "delivered_micro_bolus",
)
_RAW_BASAL_KEYS = (
    "raw_basal_multiplier",
    "raw_action_basal_multiplier",
)
_RAW_BOLUS_KEYS = (
    "raw_micro_bolus_u",
    "raw_micro_bolus",
    "raw_action_micro_bolus_u",
)
_GLUCOSE_KEYS = (
    "glucose_mgdl",
    "observed_glucose_mgdl",
    "current_glucose",
    "glucose",
    "blood_glucose_mgdl",
    "bg",
    "cgm",
)
_IOB_KEYS = (
    "iob_u",
    "iob",
    "insulin_on_board",
    "current_iob_u",
)


def _first_finite_from_keys(
    info: Mapping[str, Any], keys: Tuple[str, ...]
) -> Optional[float]:
    for k in keys:
        if k not in info:
            continue
        val = info[k]
        if isinstance(val, dict):
            # IOB can be a dict; prefer the scalar 'iob' field.
            inner = val.get("iob", None)
            if inner is None:
                continue
            try:
                fv = float(inner)
            except (TypeError, ValueError):
                continue
        else:
            try:
                fv = float(val)
            except (TypeError, ValueError):
                continue
        if math.isfinite(fv):
            return fv
    return None


def _resolve_shield_block(info: Mapping[str, Any]) -> Mapping[str, Any]:
    """Pull out the most informative shield/decision dict in ``info``."""
    if isinstance(info.get("safety_shield"), Mapping):
        return info["safety_shield"]
    if isinstance(info.get("shield_decision"), Mapping):
        return info["shield_decision"]
    return {}


def _resolve_shield_intervened(
    info: Mapping[str, Any], shield_block: Mapping[str, Any]
) -> Optional[bool]:
    for src in (shield_block, info):
        for key in (
            "shield_intervened",
            "safety_intervention",
            "safety_applied",
            "intervened",
            "cap_hit",
        ):
            if key in src:
                try:
                    return bool(src[key])
                except (TypeError, ValueError):
                    continue
    return None


def _resolve_shield_reasons(
    info: Mapping[str, Any], shield_block: Mapping[str, Any]
) -> List[str]:
    for src in (shield_block, info):
        for key in (
            "shield_reasons",
            "safety_reasons",
            "intervention_reasons",
            "intervention_reason",
            "reasons",
        ):
            if key in src:
                val = src[key]
                if isinstance(val, str):
                    return [val]
                try:
                    return [str(x) for x in val]
                except TypeError:
                    return [str(val)]
    return []


def _coerce_safe_action(
    info: Mapping[str, Any], shield_block: Mapping[str, Any]
) -> Tuple[Optional[float], Optional[float]]:
    safe_basal = _first_finite_from_keys(info, _SAFE_BASAL_KEYS)
    safe_bolus = _first_finite_from_keys(info, _SAFE_BOLUS_KEYS)
    if safe_basal is None or safe_bolus is None:
        for src_key in ("shielded_action", "safe_action", "delivered_action"):
            arr = shield_block.get(src_key)
            if arr is None:
                continue
            try:
                safe_arr = np.asarray(arr, dtype=np.float64).reshape(-1)
            except Exception:  # pragma: no cover - defensive
                continue
            if safe_arr.size >= 2:
                if safe_basal is None and math.isfinite(float(safe_arr[0])):
                    safe_basal = float(safe_arr[0])
                if safe_bolus is None and math.isfinite(float(safe_arr[1])):
                    safe_bolus = float(safe_arr[1])
                break
    return safe_basal, safe_bolus


# -----------------------------------------------------------------------------
# JSON / CSV encoding
# -----------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(x) for x in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_safe(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float, str)):
        return value
    return str(value)


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return f if math.isfinite(f) else ""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else ""
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return json.dumps(_json_safe(value), separators=(",", ":"))
    return value


# -----------------------------------------------------------------------------
# Buffered writer
# -----------------------------------------------------------------------------


class _BufferedRowWriter:
    """Append-only writer for CSV or JSONL, with row-count flush threshold."""

    def __init__(
        self,
        path: Path,
        fields: Tuple[str, ...],
        *,
        fmt: str = "csv",
        flush_every_n_rows: int = 250,
    ) -> None:
        if fmt not in ("csv", "jsonl"):
            raise ValueError(
                f"action_log_format must be 'csv' or 'jsonl', got {fmt!r}"
            )
        self._path = Path(path)
        self._fields = tuple(fields)
        self._fmt = fmt
        self._flush_every: int = max(1, int(flush_every_n_rows))
        self._buffer: Deque[Dict[str, Any]] = deque()
        self._closed: bool = False
        self._wrote_header: bool = self._path.is_file() and self._path.stat().st_size > 0

        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self._path.open("a", encoding="utf-8", newline="")

        if self._fmt == "csv" and not self._wrote_header:
            writer = csv.writer(self._fh)
            writer.writerow(self._fields)
            self._fh.flush()
            self._wrote_header = True

    @property
    def path(self) -> Path:
        return self._path

    def append(self, row: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError(f"Writer for {self._path} is already closed")
        self._buffer.append(dict(row))
        if len(self._buffer) >= self._flush_every:
            self.flush()

    def flush(self) -> None:
        if self._closed or not self._buffer:
            return
        if self._fmt == "csv":
            writer = csv.writer(self._fh)
            for row in self._buffer:
                writer.writerow([_csv_cell(row.get(f)) for f in self._fields])
        else:  # jsonl
            for row in self._buffer:
                self._fh.write(json.dumps(_json_safe(dict(row))) + "\n")
        self._fh.flush()
        self._buffer.clear()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.flush()
        finally:
            try:
                self._fh.close()
            except Exception:  # pragma: no cover - defensive close
                logger.debug("Failed to close action log %s", self._path, exc_info=True)
            self._closed = True


# -----------------------------------------------------------------------------
# Wrapper
# -----------------------------------------------------------------------------


class ActionSafetyLoggingWrapper(gym.Wrapper):
    """Record raw/safe actions, shield flags, glucose, IOB, and metadata.

    Pure passthrough on every API surface that affects training:
    actions, observations, rewards, terminated/truncated, and the underlying
    info dict are forwarded unchanged. This wrapper only **adds** lightweight
    file-based logs.
    """

    def __init__(
        self,
        env: gym.Env,
        config: PPOConfig,
        split: str,
        env_rank: int = 0,
        log_dir: Optional[Union[str, Path]] = None,
        *,
        log_early_steps: Optional[int] = None,
        action_log_filename: Optional[str] = None,
        episode_summary_filename: Optional[str] = None,
        enable_logging: Optional[bool] = None,
    ) -> None:
        super().__init__(env)
        self._config = config
        self._split = str(split)
        self._env_rank = int(env_rank)

        log_cfg = config.logging
        self._enable_logging: bool = (
            bool(log_cfg.log_actions) if enable_logging is None else bool(enable_logging)
        )
        self._log_early_only: bool = bool(log_cfg.log_early_actions)
        self._log_early_steps: int = (
            int(log_cfg.early_action_log_steps)
            if log_early_steps is None
            else int(log_early_steps)
        )
        if self._log_early_steps < 0:
            raise ValueError(
                f"early_action_log_steps must be >= 0, got {self._log_early_steps}"
            )
        self._log_episode_summaries: bool = bool(log_cfg.log_episode_summaries)
        self._action_log_format: str = str(log_cfg.action_log_format).lower()
        self._flush_every_n_rows: int = int(log_cfg.flush_every_n_rows)

        self._log_dir: Optional[Path] = (
            Path(log_dir) / log_cfg.action_log_subdir if log_dir is not None else None
        )

        self._action_writer: Optional[_BufferedRowWriter] = None
        self._summary_writer: Optional[_BufferedRowWriter] = None

        if self._enable_logging and self._log_dir is not None:
            ext = "jsonl" if self._action_log_format == "jsonl" else "csv"
            action_name = (
                action_log_filename
                or f"actions_{self._split}_rank{self._env_rank:03d}.{ext}"
            )
            self._action_writer = _BufferedRowWriter(
                self._log_dir / action_name,
                DEFAULT_ACTION_LOG_FIELDS,
                fmt=self._action_log_format,
                flush_every_n_rows=self._flush_every_n_rows,
            )
            if self._log_episode_summaries:
                summary_name = (
                    episode_summary_filename
                    or f"episode_summary_{self._split}_rank{self._env_rank:03d}.{ext}"
                )
                self._summary_writer = _BufferedRowWriter(
                    self._log_dir / summary_name,
                    DEFAULT_EPISODE_SUMMARY_FIELDS,
                    fmt=self._action_log_format,
                    flush_every_n_rows=max(1, self._flush_every_n_rows // 5),
                )

        # Counters / per-episode buffers
        self._global_step: int = 0
        self._episode_index: int = -1
        self._episode_step: int = 0
        self._episode_total_reward: float = 0.0
        self._episode_glucose_sum: float = 0.0
        self._episode_glucose_count: int = 0
        self._episode_glucose_min: Optional[float] = None
        self._episode_glucose_max: Optional[float] = None
        self._episode_total_insulin_u: float = 0.0
        self._episode_shield_intervention_count: int = 0
        self._episode_terminated: bool = False
        self._episode_truncated: bool = False
        self._episode_termination_reason: Optional[str] = None
        self._current_patient_id: Optional[str] = None
        self._current_day_id: Optional[str] = None
        self._current_pair_id: Optional[str] = None

    # ---- properties --------------------------------------------------------

    @property
    def env_rank(self) -> int:
        return self._env_rank

    @property
    def split(self) -> str:
        return self._split

    @property
    def action_log_path(self) -> Optional[Path]:
        return self._action_writer.path if self._action_writer is not None else None

    @property
    def episode_summary_log_path(self) -> Optional[Path]:
        return (
            self._summary_writer.path if self._summary_writer is not None else None
        )

    @property
    def is_logging_enabled(self) -> bool:
        return self._enable_logging and self._action_writer is not None

    @property
    def global_step(self) -> int:
        return self._global_step

    # ---- internal helpers --------------------------------------------------

    def _within_early_window(self) -> bool:
        if not self._log_early_only:
            return True
        return self._global_step < self._log_early_steps

    def _reset_episode_aggregates(self, info: Mapping[str, Any]) -> None:
        self._episode_step = 0
        self._episode_total_reward = 0.0
        self._episode_glucose_sum = 0.0
        self._episode_glucose_count = 0
        self._episode_glucose_min = None
        self._episode_glucose_max = None
        self._episode_total_insulin_u = 0.0
        self._episode_shield_intervention_count = 0
        self._episode_terminated = False
        self._episode_truncated = False
        self._episode_termination_reason = None
        self._current_patient_id = info.get("patient_id")
        self._current_day_id = info.get("day_id")
        self._current_pair_id = info.get("pair_id")

    def _accumulate_episode(
        self,
        *,
        glucose: Optional[float],
        reward: float,
        total_insulin: Optional[float],
        shield_intervened: Optional[bool],
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any],
    ) -> None:
        if glucose is not None and math.isfinite(glucose):
            self._episode_glucose_sum += glucose
            self._episode_glucose_count += 1
            if (
                self._episode_glucose_min is None
                or glucose < self._episode_glucose_min
            ):
                self._episode_glucose_min = glucose
            if (
                self._episode_glucose_max is None
                or glucose > self._episode_glucose_max
            ):
                self._episode_glucose_max = glucose
        if total_insulin is not None and math.isfinite(total_insulin):
            self._episode_total_insulin_u += float(total_insulin)
        if shield_intervened:
            self._episode_shield_intervention_count += 1
        try:
            self._episode_total_reward += float(reward)
        except (TypeError, ValueError):
            pass
        self._episode_step += 1
        self._episode_terminated = bool(terminated)
        self._episode_truncated = bool(truncated)
        if terminated or truncated:
            self._episode_termination_reason = info.get(
                "failure_reason"
            ) or info.get("termination_reason")

    def _flush_episode_summary(self) -> None:
        if self._summary_writer is None:
            return
        if self._episode_index < 0:
            return
        if self._episode_step == 0 and not (
            self._episode_terminated or self._episode_truncated
        ):
            return
        mean_g = (
            self._episode_glucose_sum / self._episode_glucose_count
            if self._episode_glucose_count > 0
            else None
        )
        row: Dict[str, Any] = {
            "split": self._split,
            "env_rank": self._env_rank,
            "episode_index": self._episode_index,
            "patient_id": self._current_patient_id,
            "day_id": self._current_day_id,
            "pair_id": self._current_pair_id,
            "episode_length": self._episode_step,
            "total_reward": self._episode_total_reward,
            "mean_glucose_mgdl": mean_g,
            "min_glucose_mgdl": self._episode_glucose_min,
            "max_glucose_mgdl": self._episode_glucose_max,
            "total_insulin_u": self._episode_total_insulin_u,
            "shield_intervention_count": self._episode_shield_intervention_count,
            "terminated": self._episode_terminated,
            "truncated": self._episode_truncated,
            "termination_reason": self._episode_termination_reason,
        }
        self._summary_writer.append(row)

    # ---- Gymnasium API -----------------------------------------------------

    def reset(  # type: ignore[override]
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        # Flush the previous episode's summary BEFORE we lose its aggregates.
        if self._episode_index >= 0:
            self._flush_episode_summary()

        obs, info = self.env.reset(seed=seed, options=options)
        self._episode_index += 1
        self._reset_episode_aggregates(info or {})
        return obs, info

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        raw_basal: Optional[float] = (
            float(action_arr[0]) if action_arr.size >= 1 else None
        )
        raw_bolus: Optional[float] = (
            float(action_arr[1]) if action_arr.size >= 2 else None
        )

        obs, reward, terminated, truncated, info = self.env.step(action)
        info_map: Mapping[str, Any] = info or {}

        shield_block = _resolve_shield_block(info_map)
        safe_basal, safe_bolus = _coerce_safe_action(info_map, shield_block)
        # Fall back to ``raw_*`` fields the base env may already store for the
        # raw action (e.g. ``raw_basal_multiplier``) -- prefer the wrapper's
        # incoming action because it is the *uncoerced* PPO output.
        if raw_basal is None:
            raw_basal = _first_finite_from_keys(info_map, _RAW_BASAL_KEYS)
        if raw_bolus is None:
            raw_bolus = _first_finite_from_keys(info_map, _RAW_BOLUS_KEYS)

        shield_intervened = _resolve_shield_intervened(info_map, shield_block)
        shield_reasons = _resolve_shield_reasons(info_map, shield_block)

        glucose_val = _first_finite_from_keys(info_map, _GLUCOSE_KEYS)
        iob_val = _first_finite_from_keys(info_map, _IOB_KEYS)
        total_insulin_val = _first_finite_from_keys(
            info_map, ("total_insulin_u_this_step",)
        )

        self._accumulate_episode(
            glucose=glucose_val,
            reward=float(reward) if reward is not None else 0.0,
            total_insulin=total_insulin_val,
            shield_intervened=shield_intervened,
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=info_map,
        )

        if (
            self._enable_logging
            and self._action_writer is not None
            and self._within_early_window()
        ):
            row: Dict[str, Any] = {
                "global_step_within_env": self._global_step,
                "episode_index": self._episode_index,
                "episode_step": self._episode_step,
                "split": self._split,
                "env_rank": self._env_rank,
                "n_envs": info_map.get("n_envs"),
                "patient_id": info_map.get("patient_id", self._current_patient_id),
                "day_id": info_map.get("day_id", self._current_day_id),
                "pair_id": info_map.get("pair_id", self._current_pair_id),
                "raw_basal_multiplier": raw_basal,
                "raw_micro_bolus": raw_bolus,
                "safe_basal_multiplier": safe_basal,
                "safe_micro_bolus": safe_bolus,
                "shield_intervened": shield_intervened,
                "shield_reasons": shield_reasons,
                "glucose_mgdl": glucose_val,
                "iob_u": iob_val,
                "reward": float(reward) if reward is not None else None,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "scheduled_basal_u_per_h": info_map.get(
                    "scheduled_basal_u_per_h"
                ),
                "insulin_u_per_h": info_map.get("insulin_u_per_h"),
                "total_insulin_u_this_step": total_insulin_val,
                "latest_meal_carbs_g": info_map.get("latest_meal_carbs_g"),
                "time_since_latest_meal_min": info_map.get(
                    "time_since_latest_meal_min"
                ),
                "solver_success": info_map.get("solver_success"),
                "failure_reason": info_map.get("failure_reason"),
            }
            self._action_writer.append(row)

        self._global_step += 1
        return obs, reward, terminated, truncated, info

    def close(self) -> None:  # type: ignore[override]
        # Make sure the final episode (if any) is flushed even when no further
        # ``reset`` is called.
        try:
            if self._episode_index >= 0:
                self._flush_episode_summary()
            if self._action_writer is not None:
                self._action_writer.close()
            if self._summary_writer is not None:
                self._summary_writer.close()
        finally:
            try:
                self.env.close()
            except Exception:  # pragma: no cover - defensive
                logger.debug(
                    "ActionSafetyLoggingWrapper: underlying env.close() raised",
                    exc_info=True,
                )

    # Convenience for tests: explicit flush without closing.
    def flush(self) -> None:
        if self._action_writer is not None:
            self._action_writer.flush()
        if self._summary_writer is not None:
            self._summary_writer.flush()


# -----------------------------------------------------------------------------
# Factory helper
# -----------------------------------------------------------------------------


def wrap_with_action_logging(
    env: gym.Env,
    config: PPOConfig,
    *,
    split: str,
    env_rank: int = 0,
    log_dir: Optional[Union[str, Path]] = None,
    log_early_steps: Optional[int] = None,
    enable_logging: Optional[bool] = None,
) -> ActionSafetyLoggingWrapper:
    """Construct :class:`ActionSafetyLoggingWrapper` from ``config`` defaults."""
    return ActionSafetyLoggingWrapper(
        env,
        config=config,
        split=split,
        env_rank=env_rank,
        log_dir=log_dir,
        log_early_steps=log_early_steps,
        enable_logging=enable_logging,
    )
