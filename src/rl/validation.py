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
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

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
    "ActionStepCollector",
    "DEFAULT_AGGREGATE_KEYS",
    "DEFAULT_PER_EPISODE_FIELDS",
    "EpisodeMetrics",
    "FixedActionValidationModel",
    "aggregate_action_step_collector",
    "aggregate_validation_metrics",
    "parse_training_monitor_episodes",
    "run_validation_episode",
    "run_validation_rollout",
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
    "reward_per_step",
    "terminal_penalty_applied",
    "glucose_only_reward_total",
    "hypo_threshold_penalty_total",
    "severe_hypo_penalty_total",
    "hyperglycemia_penalty_total",
    "insulin_excess_penalty_total",
    "action_change_penalty_total",
    "iob_penalty_total",
    "terminal_penalty_total",
    "last_failure_reason",
    "episode_end_summary",
    "basal_insulin_episode_u",
    "micro_bolus_insulin_episode_u",
    "glucose_risk_penalty_total",
    "hyperglycemia_180_penalty_total",
    "hyperglycemia_250_penalty_total",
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
    "mean_basal_insulin_u",
    "mean_micro_bolus_insulin_u",
    "mean_shield_intervention_rate",
    "failure_count",
    "failure_rate",
    "failure_rate_percent",
    "mean_episode_reward",
    "mean_terminal_penalty_total",
    "mean_glucose_risk_penalty_total",
    "mean_hypo_threshold_penalty_total",
    "mean_severe_hypo_penalty_total",
    "mean_hyperglycemia_180_penalty_total",
    "mean_hyperglycemia_250_penalty_total",
    "mean_insulin_excess_penalty_total",
    "mean_action_change_penalty_total",
    "mean_iob_penalty_total",
    "termination_reason_counts",
    "last_failure_reason_counts",
    "n_episodes",
)


def _extract_reward_breakdown(info: Mapping[str, Any]) -> Dict[str, float]:
    raw: Any = info.get("reward_breakdown")
    if raw is None:
        ri = info.get("reward_info")
        if isinstance(ri, Mapping):
            raw = ri.get("reward_breakdown")
    if not isinstance(raw, Mapping):
        return {}
    out: Dict[str, float] = {}
    for key in (
        "glucose_risk_penalty_cost",
        "glucose_only_reward",
        "hypo_threshold_penalty_cost",
        "severe_hypo_penalty_cost",
        "hyperglycemia_180_penalty_cost",
        "hyperglycemia_250_penalty_cost",
        "hyperglycemia_penalty_cost_total",
        "insulin_excess_penalty_cost",
        "action_change_penalty_cost",
        "iob_penalty_cost",
        "terminal_penalty",
    ):
        v = raw.get(key)
        try:
            fv = float(v) if v is not None else 0.0
        except (TypeError, ValueError):
            fv = 0.0
        if not math.isfinite(fv):
            fv = 0.0
        out[key] = fv
    return out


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
    basal_insulin_samples: List[float] = field(default_factory=list)
    micro_bolus_samples: List[float] = field(default_factory=list)
    shield_intervention_count: int = 0
    severe_hypo_count: int = 0
    solver_failure: bool = False
    terminated: bool = False
    truncated: bool = False
    termination_reason: Optional[str] = None
    glucose_only_reward_total: float = 0.0
    hypo_threshold_penalty_total: float = 0.0
    severe_hypo_penalty_total: float = 0.0
    hyperglycemia_penalty_total: float = 0.0
    insulin_excess_penalty_total: float = 0.0
    action_change_penalty_total: float = 0.0
    iob_penalty_total: float = 0.0
    terminal_penalty_total: float = 0.0
    terminal_penalty_applied: bool = False
    last_failure_reason: Optional[str] = None
    glucose_risk_penalty_total: float = 0.0
    hyperglycemia_180_penalty_total: float = 0.0
    hyperglycemia_250_penalty_total: float = 0.0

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
        basal_u = info.get("basal_units_this_step")
        try:
            basal_val = float(basal_u) if basal_u is not None else None
        except (TypeError, ValueError):
            basal_val = None
        if basal_val is not None and math.isfinite(basal_val):
            self.basal_insulin_samples.append(basal_val)
        bolus_u = info.get("delivered_micro_bolus_u")
        try:
            bolus_val = float(bolus_u) if bolus_u is not None else None
        except (TypeError, ValueError):
            bolus_val = None
        if bolus_val is not None and math.isfinite(bolus_val):
            self.micro_bolus_samples.append(bolus_val)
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
            self.last_failure_reason = str(info["failure_reason"])
        if "termination_reason" in info and info["termination_reason"]:
            self.termination_reason = str(info["termination_reason"])
        if terminated:
            self.terminated = True
        if truncated:
            self.truncated = True
        bd = _extract_reward_breakdown(info)
        if bd:
            self.glucose_risk_penalty_total += float(
                bd.get("glucose_risk_penalty_cost", 0.0)
            )
            self.glucose_only_reward_total += float(
                bd.get("glucose_only_reward", 0.0)
            )
            self.hypo_threshold_penalty_total += float(
                bd.get("hypo_threshold_penalty_cost", 0.0)
            )
            self.severe_hypo_penalty_total += float(
                bd.get("severe_hypo_penalty_cost", 0.0)
            )
            self.hyperglycemia_180_penalty_total += float(
                bd.get("hyperglycemia_180_penalty_cost", 0.0)
            )
            self.hyperglycemia_250_penalty_total += float(
                bd.get("hyperglycemia_250_penalty_cost", 0.0)
            )
            self.hyperglycemia_penalty_total += float(
                bd.get("hyperglycemia_penalty_cost_total", 0.0)
            )
            self.insulin_excess_penalty_total += float(
                bd.get("insulin_excess_penalty_cost", 0.0)
            )
            self.action_change_penalty_total += float(
                bd.get("action_change_penalty_cost", 0.0)
            )
            self.iob_penalty_total += float(bd.get("iob_penalty_cost", 0.0))
            tp = float(bd.get("terminal_penalty", 0.0))
            self.terminal_penalty_total += tp
            if tp > 0.0:
                self.terminal_penalty_applied = True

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

        basal_total = (
            float(np.sum(self.basal_insulin_samples))
            if self.basal_insulin_samples
            else float("nan")
        )
        bolus_total = (
            float(np.sum(self.micro_bolus_samples))
            if self.micro_bolus_samples
            else float("nan")
        )
        if self.truncated and not self.terminated:
            end_summary = "time_limit_truncation"
        elif self.terminated:
            end_summary = (
                self.last_failure_reason
                or (
                    str(self.termination_reason)
                    if self.termination_reason
                    else "terminated"
                )
            )
        else:
            end_summary = "unknown"

        return {
            "split": self.split,
            "patient_id": self.patient_id,
            "day_id": self.day_id,
            "pair_id": self.pair_id,
            "episode_index": int(self.episode_index),
            "episode_length": int(self.episode_length),
            "total_reward": float(self.total_reward),
            "mean_reward": mean_reward,
            "reward_per_step": mean_reward,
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
            "basal_insulin_episode_u": basal_total,
            "micro_bolus_insulin_episode_u": bolus_total,
            "shield_intervention_count": int(self.shield_intervention_count),
            "shield_intervention_rate": shield_rate,
            "solver_failure": bool(self.solver_failure),
            "termination_reason": self.termination_reason,
            "last_failure_reason": self.last_failure_reason,
            "episode_end_summary": end_summary,
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "terminal_penalty_applied": bool(
                self.terminal_penalty_applied or self.terminal_penalty_total > 0.0
            ),
            "glucose_only_reward_total": float(self.glucose_only_reward_total),
            "hypo_threshold_penalty_total": float(
                self.hypo_threshold_penalty_total
            ),
            "severe_hypo_penalty_total": float(self.severe_hypo_penalty_total),
            "hyperglycemia_penalty_total": float(
                self.hyperglycemia_penalty_total
            ),
            "insulin_excess_penalty_total": float(
                self.insulin_excess_penalty_total
            ),
            "action_change_penalty_total": float(
                self.action_change_penalty_total
            ),
            "iob_penalty_total": float(self.iob_penalty_total),
            "terminal_penalty_total": float(self.terminal_penalty_total),
            "glucose_risk_penalty_total": float(self.glucose_risk_penalty_total),
            "hyperglycemia_180_penalty_total": float(
                self.hyperglycemia_180_penalty_total
            ),
            "hyperglycemia_250_penalty_total": float(
                self.hyperglycemia_250_penalty_total
            ),
        }


def _resolve_pair_metadata_from_info(info: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("split", "patient_id", "day_id", "pair_id"):
        if key in info and info[key] is not None:
            out[key] = info[key]
    return out


@dataclass
class ActionStepCollector:
    """Append paired raw / delivered action scalars from env ``info`` each step."""

    raw_basal: List[float] = field(default_factory=list)
    raw_bolus: List[float] = field(default_factory=list)
    safe_basal: List[float] = field(default_factory=list)
    safe_bolus: List[float] = field(default_factory=list)

    def add_step(self, info: Mapping[str, Any]) -> None:
        rb = _first_finite_from_keys(info, _RAW_BASAL_KEYS)
        rbo = _first_finite_from_keys(info, _RAW_BOLUS_KEYS)
        if rb is not None and rbo is not None:
            self.raw_basal.append(float(rb))
            self.raw_bolus.append(float(rbo))
        sb = _first_finite_from_keys(info, _SAFE_BASAL_KEYS)
        sbo = _first_finite_from_keys(info, _SAFE_BOLUS_KEYS)
        if sb is not None and sbo is not None:
            self.safe_basal.append(float(sb))
            self.safe_bolus.append(float(sbo))


def aggregate_action_step_collector(
    collector: ActionStepCollector,
    *,
    baseline_basal: float = 0.8,
    baseline_bolus: float = 0.0,
    basal_near_tol: float = 1e-4,
    bolus_near_tol: float = 1e-4,
    key_prefix: str = "ppo",
) -> Dict[str, Any]:
    """Turn collected steps into mean/std/min/max and delta-vs-baseline stats."""

    def _stats(arr: np.ndarray, name_basal: str, name_bolus: str) -> Dict[str, Any]:
        if arr.size == 0:
            nan = float("nan")
            return {
                f"{key_prefix}_mean_{name_basal}": nan,
                f"{key_prefix}_std_{name_basal}": nan,
                f"{key_prefix}_min_{name_basal}": nan,
                f"{key_prefix}_max_{name_basal}": nan,
                f"{key_prefix}_mean_{name_bolus}": nan,
                f"{key_prefix}_std_{name_bolus}": nan,
                f"{key_prefix}_min_{name_bolus}": nan,
                f"{key_prefix}_max_{name_bolus}": nan,
            }
        basal = arr[:, 0]
        bolus = arr[:, 1]
        return {
            f"{key_prefix}_mean_{name_basal}": float(np.mean(basal)),
            f"{key_prefix}_std_{name_basal}": float(np.std(basal)),
            f"{key_prefix}_min_{name_basal}": float(np.min(basal)),
            f"{key_prefix}_max_{name_basal}": float(np.max(basal)),
            f"{key_prefix}_mean_{name_bolus}": float(np.mean(bolus)),
            f"{key_prefix}_std_{name_bolus}": float(np.std(bolus)),
            f"{key_prefix}_min_{name_bolus}": float(np.min(bolus)),
            f"{key_prefix}_max_{name_bolus}": float(np.max(bolus)),
        }

    raw = np.stack(
        [np.asarray(collector.raw_basal), np.asarray(collector.raw_bolus)],
        axis=1,
    ) if collector.raw_basal else np.empty((0, 2), dtype=np.float64)
    safe = (
        np.stack(
            [np.asarray(collector.safe_basal), np.asarray(collector.safe_bolus)],
            axis=1,
        )
        if collector.safe_basal
        else np.empty((0, 2), dtype=np.float64)
    )

    out: Dict[str, Any] = {
        "n_raw_action_steps": int(raw.shape[0]),
        "n_safe_action_steps": int(safe.shape[0]),
    }
    out.update(_stats(raw, "raw_basal", "raw_micro_bolus"))
    out.update(
        _stats(
            safe,
            "safe_basal",
            "safe_micro_bolus",
        )
    )

    if raw.shape[0] > 0:
        d0 = np.abs(raw[:, 0] - float(baseline_basal))
        d1 = np.abs(raw[:, 1] - float(baseline_bolus))
        out["mean_abs_basal_delta_from_baseline"] = float(np.mean(d0))
        out["mean_abs_bolus_delta_from_baseline"] = float(np.mean(d1))
        near = np.logical_and(
            d0 < float(basal_near_tol),
            d1 < float(bolus_near_tol),
        )
        out["fraction_actions_exactly_baseline_or_near_baseline"] = float(
            np.mean(near.astype(np.float64))
        )
    else:
        out["mean_abs_basal_delta_from_baseline"] = float("nan")
        out["mean_abs_bolus_delta_from_baseline"] = float("nan")
        out["fraction_actions_exactly_baseline_or_near_baseline"] = float("nan")

    if safe.shape[0] > 0:
        s0 = np.abs(safe[:, 0] - float(baseline_basal))
        s1 = np.abs(safe[:, 1] - float(baseline_bolus))
        out["mean_abs_safe_basal_delta_from_baseline"] = float(np.mean(s0))
        out["mean_abs_safe_bolus_delta_from_baseline"] = float(np.mean(s1))
    else:
        out["mean_abs_safe_basal_delta_from_baseline"] = float("nan")
        out["mean_abs_safe_bolus_delta_from_baseline"] = float("nan")

    return out


def run_validation_episode(
    env: Any,
    model: Any,
    *,
    deterministic: bool = True,
    episode_index: int = 0,
    max_steps: Optional[int] = None,
    action_collector: Optional[ActionStepCollector] = None,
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
        if action_collector is not None:
            action_collector.add_step(info)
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

    Insulin: ``mean_total_insulin`` averages ``total_daily_insulin``, the sum
    of per-step ``total_insulin_u_this_step`` (= basal units delivered in
    the step + ``delivered_micro_bolus_u``).  ``mean_basal_insulin_u`` /
    ``mean_micro_bolus_insulin_u`` average the same sums from
    ``basal_units_this_step`` and ``delivered_micro_bolus_u`` respectively.

    Episode failure accounting: ``failure_rate`` is the fraction of rows
    with ``solver_failure=True`` (any step had ``solver_success`` false or a
    truthy ``failure_reason``, including clinical reward terminations).
    ``time_limit_truncation`` alone does not set ``failure_reason``; see
    ``episode_end_summary`` / ``termination_reason_counts`` per run.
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

    frac = float(failure_count) / float(n) if n > 0 else 0.0
    term_counts: Counter[str] = Counter()
    fail_counts: Counter[str] = Counter()
    for row in rows:
        es = row.get("episode_end_summary")
        term_counts[str(es) if es else "(missing)"] += 1
        lf = row.get("last_failure_reason")
        fail_counts[str(lf) if lf else "(none)"] += 1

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
        "mean_basal_insulin_u": _mean("basal_insulin_episode_u"),
        "mean_micro_bolus_insulin_u": _mean("micro_bolus_insulin_episode_u"),
        "mean_shield_intervention_rate": _mean("shield_intervention_rate"),
        "failure_count": int(failure_count),
        "failure_rate": frac,
        "failure_rate_percent": float(frac * 100.0),
        "mean_episode_reward": _mean("total_reward"),
        "mean_terminal_penalty_total": _mean("terminal_penalty_total"),
        "mean_glucose_risk_penalty_total": _mean("glucose_risk_penalty_total"),
        "mean_hypo_threshold_penalty_total": _mean("hypo_threshold_penalty_total"),
        "mean_severe_hypo_penalty_total": _mean("severe_hypo_penalty_total"),
        "mean_hyperglycemia_180_penalty_total": _mean(
            "hyperglycemia_180_penalty_total"
        ),
        "mean_hyperglycemia_250_penalty_total": _mean(
            "hyperglycemia_250_penalty_total"
        ),
        "mean_insulin_excess_penalty_total": _mean("insulin_excess_penalty_total"),
        "mean_action_change_penalty_total": _mean("action_change_penalty_total"),
        "mean_iob_penalty_total": _mean("iob_penalty_total"),
        "termination_reason_counts": dict(term_counts),
        "last_failure_reason_counts": dict(fail_counts),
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


class FixedActionValidationModel:
    """SB3 ``predict``-compatible policy that always returns one action vector."""

    def __init__(self, action: Sequence[float]) -> None:
        self._action = np.asarray(list(action), dtype=np.float32)

    def predict(
        self, observation: Any, deterministic: bool = True
    ) -> Tuple[np.ndarray, Any]:
        del observation, deterministic
        return self._action.copy(), None


def parse_training_monitor_episodes(
    log_dir: Union[str, Path], *, split: str, n_envs: int
) -> List[Dict[str, Any]]:
    """Load completed-episode rows from SB3 ``Monitor`` CSVs (per rank).

    Monitor files use the naming convention
    ``monitor_<split>_rankNNN.monitor.csv`` (see :mod:`src.rl.vec_env`).
    Per-step reward decomposition is **not** stored in these files; emitted
    rows set component fields to ``null`` and include an explanatory note.
    """
    base = Path(log_dir)
    summaries: List[Dict[str, Any]] = []
    for rank in range(int(n_envs)):
        path = base / f"monitor_{split}_rank{rank:03d}.monitor.csv"
        if not path.is_file():
            continue
        lines = [
            ln.strip()
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        header_idx: Optional[int] = None
        headers: Optional[List[str]] = None
        for i, line in enumerate(lines):
            if line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                header_idx = i
                headers = parts
                break
        if header_idx is None or headers is None:
            continue
        colmap = {h.lower(): j for j, h in enumerate(headers)}

        def _idx(*candidates: str) -> Optional[int]:
            for name in candidates:
                key = name.lower()
                if key in colmap:
                    return colmap[key]
            return None

        ir = _idx("r", "reward")
        ilen = _idx("l", "length")
        if ir is None or ilen is None:
            ir, ilen = 0, 1
        ep_serial = 0
        for line in lines[header_idx + 1 :]:
            if line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) <= max(ir, ilen):
                continue
            try:
                r_v = float(parts[ir])
                l_v = float(parts[ilen])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(r_v) or not math.isfinite(l_v) or l_v <= 0:
                continue
            ll = int(l_v)
            summaries.append(
                {
                    "split": str(split),
                    "env_rank": int(rank),
                    "episode_index": ep_serial,
                    "episode_total_reward": r_v,
                    "episode_length": ll,
                    "reward_per_step": float(r_v) / float(ll),
                    "terminated": None,
                    "truncated": None,
                    "termination_reason": None,
                    "terminal_penalty_applied": None,
                    "glucose_only_reward_total": None,
                    "hypo_threshold_penalty_total": None,
                    "severe_hypo_penalty_total": None,
                    "hyperglycemia_penalty_total": None,
                    "insulin_excess_penalty_total": None,
                    "action_change_penalty_total": None,
                    "iob_penalty_total": None,
                    "terminal_penalty_total": None,
                    "min_glucose": None,
                    "max_glucose": None,
                    "mean_glucose": None,
                    "time_below_70_percent": None,
                    "time_below_54_percent": None,
                    "time_above_250_percent": None,
                    "note": (
                        "Monitor CSV does not include glucose traces or "
                        "reward_breakdown; see validation rows for full diagnostics."
                    ),
                }
            )
            ep_serial += 1
    return summaries
