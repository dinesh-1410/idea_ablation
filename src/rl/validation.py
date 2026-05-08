"""Step 10: clinical validation rollout + metric aggregation helpers.

This module implements deterministic rollouts on the validation split and
turns them into the clinical / safety summary used by
:class:`src.rl.callbacks.ValidationCallback` for best-checkpoint
selection. It deliberately performs **no training** and does not modify
the policy.

What lives here
---------------
- :class:`EpisodeMetrics` -- per-episode dataclass.
- :func:`run_validation_episode` -- run one Gymnasium episode with
  ``model.predict(deterministic=True)`` and accumulate metrics.
- :func:`aggregate_validation_metrics` -- mean / failure-rate aggregate
  used by the score helper.
- :func:`run_validation_rollout` -- iterate over the validation split,
  return ``(per_episode_rows, aggregate_metrics)``.

Validation metrics are **only** used for checkpoint selection and
reporting. There is no emergency-stop on validation metrics here -- that
is a separate later step.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.rl.action_logging import (  # type: ignore[attr-defined]
    _first_finite_from_keys,
    _GLUCOSE_KEYS,
    _IOB_KEYS,
    _RAW_BASAL_KEYS,
    _RAW_BOLUS_KEYS,
    _SAFE_BASAL_KEYS,
    _SAFE_BOLUS_KEYS,
    _resolve_shield_block,
    _resolve_shield_intervened,
    _resolve_shield_reasons,
)

logger = logging.getLogger(__name__)


__all__ = [
    "EpisodeMetrics",
    "aggregate_validation_metrics",
    "run_validation_episode",
    "run_validation_rollout",
    "DEFAULT_AGGREGATE_KEYS",
    "DEFAULT_PER_EPISODE_FIELDS",
]


DEFAULT_PER_EPISODE_FIELDS: Tuple[str, ...] = (
    "split",
    "patient_id",
    "day_id",
    "pair_id",
    "episode_index",
    "episode_length",
    "total_reward",
    "mean_reward",
    "mean_glucose",
    "min_glucose",
    "max_glucose",
    "glucose_cv",
    "time_in_range_70_180_percent",
    "time_in_range_70_250_percent",
    "time_below_70_percent",
    "time_below_54_percent",
    "time_above_180_percent",
    "time_above_250_percent",
    "severe_hypo_count",
    "total_daily_insulin",
    "shield_intervention_count",
    "shield_intervention_rate",
    "solver_failure",
    "termination_reason",
    "terminated",
    "truncated",
)


DEFAULT_AGGREGATE_KEYS: Tuple[str, ...] = (
    "mean_TIR_70_180",
    "mean_TIR_70_250",
    "mean_TBR_70",
    "mean_TBR_54",
    "mean_TAR_180",
    "mean_TAR_250",
    "mean_glucose",
    "mean_glucose_cv",
    "mean_total_insulin",
    "mean_shield_intervention_rate",
    "failure_rate",
    "mean_episode_reward",
    "n_episodes",
)


@dataclass
class EpisodeMetrics:
    """Per-episode validation summary (1 row in ``validation_step_*.csv``)."""

    split: Optional[str] = None
    patient_id: Optional[str] = None
    day_id: Optional[str] = None
    pair_id: Optional[str] = None
    episode_index: int = 0
    episode_length: int = 0
    total_reward: float = 0.0
    glucose_samples: List[float] = field(default_factory=list)
    insulin_samples: List[float] = field(default_factory=list)
    shield_intervention_count: int = 0
    severe_hypo_count: int = 0
    solver_failure: bool = False
    terminated: bool = False
    truncated: bool = False
    termination_reason: Optional[str] = None

    def add_step(
        self,
        *,
        reward: float,
        info: Mapping[str, Any],
        terminated: bool,
        truncated: bool,
    ) -> None:
        self.episode_length += 1
        try:
            self.total_reward += float(reward)
        except (TypeError, ValueError):
            pass
        glucose = _first_finite_from_keys(info, _GLUCOSE_KEYS)
        if glucose is not None:
            self.glucose_samples.append(float(glucose))
            if float(glucose) < 54.0:
                self.severe_hypo_count += 1
        insulin = info.get("total_insulin_u_this_step")
        try:
            insulin_val = float(insulin) if insulin is not None else None
        except (TypeError, ValueError):
            insulin_val = None
        if insulin_val is not None and math.isfinite(insulin_val):
            self.insulin_samples.append(insulin_val)
        shield_block = _resolve_shield_block(info)
        if _resolve_shield_intervened(info, shield_block):
            self.shield_intervention_count += 1
        if "solver_success" in info:
            try:
                if not bool(info["solver_success"]):
                    self.solver_failure = True
            except Exception:  # pragma: no cover - defensive
                pass
        if "failure_reason" in info and info["failure_reason"]:
            self.solver_failure = True
        if "termination_reason" in info and info["termination_reason"]:
            self.termination_reason = str(info["termination_reason"])
        if terminated:
            self.terminated = True
        if truncated:
            self.truncated = True

    def to_row(self) -> Dict[str, Any]:
        glucose = np.asarray(self.glucose_samples, dtype=np.float64)
        if glucose.size > 0:
            mean_g = float(np.mean(glucose))
            std_g = float(np.std(glucose))
            min_g = float(np.min(glucose))
            max_g = float(np.max(glucose))
            cv = (std_g / mean_g * 100.0) if mean_g > 0 else float("nan")
            tir_70_180 = float(
                100.0 * np.mean((glucose >= 70.0) & (glucose <= 180.0))
            )
            tir_70_250 = float(
                100.0 * np.mean((glucose >= 70.0) & (glucose <= 250.0))
            )
            tbr_70 = float(100.0 * np.mean(glucose < 70.0))
            tbr_54 = float(100.0 * np.mean(glucose < 54.0))
            tar_180 = float(100.0 * np.mean(glucose > 180.0))
            tar_250 = float(100.0 * np.mean(glucose > 250.0))
        else:
            mean_g = min_g = max_g = cv = float("nan")
            tir_70_180 = tir_70_250 = tbr_70 = tbr_54 = tar_180 = tar_250 = (
                float("nan")
            )

        total_insulin = (
            float(np.sum(self.insulin_samples))
            if self.insulin_samples
            else float("nan")
        )
        shield_rate = (
            float(self.shield_intervention_count) / float(self.episode_length)
            if self.episode_length > 0
            else 0.0
        )
        mean_reward = (
            float(self.total_reward) / float(self.episode_length)
            if self.episode_length > 0
            else float("nan")
        )

        return {
            "split": self.split,
            "patient_id": self.patient_id,
            "day_id": self.day_id,
            "pair_id": self.pair_id,
            "episode_index": int(self.episode_index),
            "episode_length": int(self.episode_length),
            "total_reward": float(self.total_reward),
            "mean_reward": mean_reward,
            "mean_glucose": mean_g,
            "min_glucose": min_g,
            "max_glucose": max_g,
            "glucose_cv": cv,
            "time_in_range_70_180_percent": tir_70_180,
            "time_in_range_70_250_percent": tir_70_250,
            "time_below_70_percent": tbr_70,
            "time_below_54_percent": tbr_54,
            "time_above_180_percent": tar_180,
            "time_above_250_percent": tar_250,
            "severe_hypo_count": int(self.severe_hypo_count),
            "total_daily_insulin": total_insulin,
            "shield_intervention_count": int(self.shield_intervention_count),
            "shield_intervention_rate": shield_rate,
            "solver_failure": bool(self.solver_failure),
            "termination_reason": self.termination_reason,
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
        }


def _resolve_pair_metadata_from_info(info: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("split", "patient_id", "day_id", "pair_id"):
        if key in info and info[key] is not None:
            out[key] = info[key]
    return out


def run_validation_episode(
    env: Any,
    model: Any,
    *,
    deterministic: bool = True,
    episode_index: int = 0,
    max_steps: Optional[int] = None,
) -> EpisodeMetrics:
    """Run **one** deterministic validation episode on a Gymnasium env."""
    metrics = EpisodeMetrics(episode_index=int(episode_index))
    obs, info = env.reset()
    pair_meta = _resolve_pair_metadata_from_info(info)
    metrics.split = pair_meta.get("split")
    metrics.patient_id = pair_meta.get("patient_id")
    metrics.day_id = pair_meta.get("day_id")
    metrics.pair_id = pair_meta.get("pair_id")

    step_count = 0
    while True:
        action, _ = model.predict(obs, deterministic=bool(deterministic))
        obs, reward, terminated, truncated, info = env.step(action)
        metrics.add_step(
            reward=reward,
            info=info,
            terminated=bool(terminated),
            truncated=bool(truncated),
        )
        step_count += 1
        if terminated or truncated:
            break
        if max_steps is not None and step_count >= int(max_steps):
            metrics.truncated = True
            break
    return metrics


def aggregate_validation_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-episode rows into the cross-episode summary dict.

    Missing or non-finite per-episode values are dropped before averaging
    so a single failed episode does not poison the aggregate.
    """

    def _column(key: str) -> List[float]:
        out: List[float] = []
        for row in rows:
            val = row.get(key)
            try:
                fv = float(val) if val is not None else float("nan")
            except (TypeError, ValueError):
                fv = float("nan")
            if math.isfinite(fv):
                out.append(fv)
        return out

    n = len(rows)

    def _mean(key: str) -> float:
        col = _column(key)
        return float(np.mean(col)) if col else float("nan")

    failure_count = 0
    for row in rows:
        if bool(row.get("solver_failure")):
            failure_count += 1

    out: Dict[str, Any] = {
        "n_episodes": int(n),
        "mean_TIR_70_180": _mean("time_in_range_70_180_percent"),
        "mean_TIR_70_250": _mean("time_in_range_70_250_percent"),
        "mean_TBR_70": _mean("time_below_70_percent"),
        "mean_TBR_54": _mean("time_below_54_percent"),
        "mean_TAR_180": _mean("time_above_180_percent"),
        "mean_TAR_250": _mean("time_above_250_percent"),
        "mean_glucose": _mean("mean_glucose"),
        "mean_glucose_cv": _mean("glucose_cv"),
        "mean_total_insulin": _mean("total_daily_insulin"),
        "mean_shield_intervention_rate": _mean("shield_intervention_rate"),
        "mean_episode_reward": _mean("total_reward"),
        "failure_rate": (float(failure_count) / float(n) if n > 0 else 0.0),
    }
    return out


def run_validation_rollout(
    env_factory: Any,
    model: Any,
    *,
    n_episodes: Optional[int] = None,
    deterministic: bool = True,
    max_steps_per_episode: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Iterate the validation split via ``env_factory()`` and return rows + agg.

    The factory is expected to return a freshly-built single Gymnasium env
    on each call (typical pattern: thunk produced by
    :func:`src.rl.env_factory.make_env`). One env is reused across all
    episodes here -- the per-rank :class:`PatientDayAssigner` advances
    deterministically with each ``reset``.

    Pass ``n_episodes=None`` to iterate "one episode per validation
    patient-day pair" -- the caller is expected to pass that count in
    explicitly via :func:`src.rl.callbacks.ValidationCallback.run_once`.
    """
    env = env_factory()
    rows: List[Dict[str, Any]] = []
    try:
        episodes_to_run = (
            int(n_episodes) if n_episodes is not None else 1
        )
        for ep in range(int(episodes_to_run)):
            metrics = run_validation_episode(
                env,
                model,
                deterministic=deterministic,
                episode_index=ep,
                max_steps=max_steps_per_episode,
            )
            rows.append(metrics.to_row())
    finally:
        try:
            env.close()
        except Exception:  # pragma: no cover - defensive
            logger.warning(
                "rl.validation: error while closing validation env",
                exc_info=True,
            )

    aggregate = aggregate_validation_metrics(rows)
    return rows, aggregate
