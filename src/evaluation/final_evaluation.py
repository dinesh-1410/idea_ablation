"""Step 15: final test-set evaluation library.

This module is *training-free*. It provides the helpers used by
``scripts/evaluate_ppo_test_100.py`` to evaluate the selected PPO
controller (and a fixed conservative baseline ``[0.8, 0.0]``) on the
deterministic test split, plus a rich set of per-step / per-episode /
aggregate artefacts.

Public surface
--------------
- :data:`DEFAULT_N_TEST_EPISODES` -- the spec'd 100 test patient-days.
- :data:`PER_STEP_FIELDS` / :data:`PER_EPISODE_FIELDS` -- canonical CSV
  schemas (used by the plotting / report module too).
- :func:`compute_glycemic_metrics` -- TIR / TBR / TAR / mean / CV / std
  on a 1-D glucose array.
- :func:`check_partition_consistency` -- TBR<70 + TIR70-180 + TAR>180 ≈
  100 (and the analogous 70-250 partition); annotates a row with
  ``partition_70_180_sum``, ``partition_70_250_sum``, and
  ``metric_partition_warning``.
- :class:`PerStepRecord`, :func:`run_per_step_episode` -- run one
  Gymnasium episode and emit the per-step rows + a per-episode summary
  dict that already includes partition checks and abnormal-failure
  bookkeeping.
- :func:`run_final_evaluation` -- evaluate one controller on N
  deterministic test patient-days through a *single* env (so the
  deterministic patient-day assigner advances 0, 1, 2, ...).
- :func:`compute_aggregate_metrics` -- per-controller aggregate from
  per-episode rows.
- :func:`compute_aggregate_deltas` -- PPO-minus-baseline deltas.
- :func:`save_per_step_csv`, :func:`save_per_episode_csv`,
  :func:`save_aggregate_json`, :func:`save_aggregate_csv`,
  :func:`save_evaluation_metadata`.

This module is intentionally not part of pytest's expensive end-to-end
flow. The accompanying ``tests/test_final_evaluation.py`` covers the
pure-function pieces only.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from src.rl.ppo_config import PPOConfig

from src.rl.action_logging import (  # type: ignore[attr-defined]
    _GLUCOSE_KEYS,
    _IOB_KEYS,
    _RAW_BASAL_KEYS,
    _RAW_BOLUS_KEYS,
    _SAFE_BASAL_KEYS,
    _SAFE_BOLUS_KEYS,
    _first_finite_from_keys,
    _resolve_shield_block,
    _resolve_shield_intervened,
    _resolve_shield_reasons,
)

__all__ = [
    "DEFAULT_BASELINE_ACTION",
    "DEFAULT_BASELINE_LABEL",
    "DEFAULT_PPO_LABEL",
    "DEFAULT_N_TEST_EPISODES",
    "EVAL_NOMINAL_EPISODE_LENGTH_STEPS",
    "PARTITION_TOLERANCE_PERCENT",
    "PER_EPISODE_FIELDS",
    "PER_STEP_FIELDS",
    "EvaluationOutputPaths",
    "EvaluationTiming",
    "PerStepRecord",
    "build_evaluation_metadata",
    "check_partition_consistency",
    "compute_aggregate_deltas",
    "compute_aggregate_metrics",
    "compute_glycemic_metrics",
    "compute_per_episode_metrics",
    "FINAL_TEST_PAIRS_FILENAME",
    "PAIRED_EPISODE_DELTA_FIELDS",
    "build_final_test_100_pairs",
    "ensure_test_split_has_enough_pairs",
    "format_final_summary_banner",
    "merge_paired_per_episode_deltas",
    "save_final_test_100_pairs_json",
    "validate_final_test_100_pairs",
    "resolve_evaluation_output_paths",
    "run_final_evaluation",
    "run_per_step_episode",
    "save_aggregate_csv",
    "save_aggregate_json",
    "save_evaluation_metadata",
    "save_per_episode_csv",
    "save_per_step_csv",
]

logger = logging.getLogger(__name__)

DEFAULT_N_TEST_EPISODES: int = 100
"""Default number of deterministic test patient-days for the final eval."""

EVAL_NOMINAL_EPISODE_LENGTH_STEPS: int = 288
"""24 h x 60 min / 5 min step = 288 steps in a nominal completed day."""

PARTITION_TOLERANCE_PERCENT: float = 0.5
"""Allowed deviation from 100 for the TIR/TBR/TAR partitions."""

DEFAULT_BASELINE_ACTION: Tuple[float, float] = (0.8, 0.0)
"""Conservative baseline action (basal multiplier, micro-bolus U / 5-min)."""

DEFAULT_PPO_LABEL: str = "ppo"
DEFAULT_BASELINE_LABEL: str = "conservative_baseline_0p8_0p0"


# -----------------------------------------------------------------------------
# Glycemic metrics on a glucose array (pure-function, no env access)
# -----------------------------------------------------------------------------


def _safe_arr(values: Iterable[float]) -> np.ndarray:
    """Return a 1-D float64 array dropping NaN / Inf entries."""
    arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
    finite = np.isfinite(arr)
    return arr[finite]


def compute_glycemic_metrics(glucose_mgdl: Iterable[float]) -> Dict[str, float]:
    """Compute the standard CGM-summary metrics on a glucose trajectory.

    All percentages are 0-100 (the spec uses percentage points throughout).
    Empty / all-non-finite trajectories return ``NaN`` for all metrics so
    the caller can decide how to handle missing data.
    """
    glucose = _safe_arr(glucose_mgdl)
    if glucose.size == 0:
        nan = float("nan")
        return {
            "n_glucose_samples": 0,
            "mean_glucose": nan,
            "median_glucose": nan,
            "min_glucose": nan,
            "max_glucose": nan,
            "glucose_std": nan,
            "glucose_cv": nan,
            "TIR_70_180_pct": nan,
            "TIR_70_250_pct": nan,
            "TBR_below_70_pct": nan,
            "TBR_below_54_pct": nan,
            "TAR_above_180_pct": nan,
            "TAR_above_250_pct": nan,
        }
    mean_g = float(np.mean(glucose))
    std_g = float(np.std(glucose))
    cv_g = (std_g / mean_g * 100.0) if mean_g > 0.0 else float("nan")
    return {
        "n_glucose_samples": int(glucose.size),
        "mean_glucose": mean_g,
        "median_glucose": float(np.median(glucose)),
        "min_glucose": float(np.min(glucose)),
        "max_glucose": float(np.max(glucose)),
        "glucose_std": std_g,
        "glucose_cv": cv_g,
        "TIR_70_180_pct": float(
            100.0 * np.mean((glucose >= 70.0) & (glucose <= 180.0))
        ),
        "TIR_70_250_pct": float(
            100.0 * np.mean((glucose >= 70.0) & (glucose <= 250.0))
        ),
        "TBR_below_70_pct": float(100.0 * np.mean(glucose < 70.0)),
        "TBR_below_54_pct": float(100.0 * np.mean(glucose < 54.0)),
        "TAR_above_180_pct": float(100.0 * np.mean(glucose > 180.0)),
        "TAR_above_250_pct": float(100.0 * np.mean(glucose > 250.0)),
    }


def check_partition_consistency(
    metrics: Mapping[str, Any],
    *,
    tolerance_percent: float = PARTITION_TOLERANCE_PERCENT,
) -> Dict[str, Any]:
    """Return a dict with partition sums and a warning flag.

    Per-glucose-sample categorisation:

    - ``TBR_below_70 + TIR_70_180 + TAR_above_180`` should ≈ 100.
    - ``TBR_below_70 + TIR_70_250 + TAR_above_250`` should ≈ 100.

    Nested zones (TBR<54 ⊂ TBR<70, TAR>250 ⊂ TAR>180) are *not* expected
    to sum to 100 and are deliberately not checked here.
    """

    def _f(key: str) -> float:
        try:
            v = float(metrics.get(key, float("nan")))
        except (TypeError, ValueError):
            return float("nan")
        return v

    tbr_70 = _f("TBR_below_70_pct")
    tir_70_180 = _f("TIR_70_180_pct")
    tar_180 = _f("TAR_above_180_pct")
    tir_70_250 = _f("TIR_70_250_pct")
    tar_250 = _f("TAR_above_250_pct")

    sum_180 = tbr_70 + tir_70_180 + tar_180
    sum_250 = tbr_70 + tir_70_250 + tar_250
    tol = float(tolerance_percent)
    warn_180 = (
        not math.isfinite(sum_180) or abs(sum_180 - 100.0) > tol
    )
    warn_250 = (
        not math.isfinite(sum_250) or abs(sum_250 - 100.0) > tol
    )
    warning_msg = ""
    if warn_180 or warn_250:
        parts: List[str] = []
        if warn_180:
            parts.append(
                f"TBR<70+TIR70-180+TAR>180={sum_180:.3f} (tol ±{tol})"
            )
        if warn_250:
            parts.append(
                f"TBR<70+TIR70-250+TAR>250={sum_250:.3f} (tol ±{tol})"
            )
        warning_msg = " | ".join(parts)
    return {
        "partition_70_180_sum": sum_180,
        "partition_70_250_sum": sum_250,
        "metric_partition_warning": warning_msg,
    }


# -----------------------------------------------------------------------------
# Per-step / per-episode capture
# -----------------------------------------------------------------------------


PER_STEP_FIELDS: Tuple[str, ...] = (
    "controller",
    "episode_index",
    "patient_id",
    "day_id",
    "pair_id",
    "step",
    "time_min",
    "glucose",
    "iob",
    "raw_basal_multiplier",
    "raw_micro_bolus",
    "safe_basal_multiplier",
    "safe_micro_bolus",
    "shield_intervened",
    "shield_flags_or_reason",
    "reward",
    "cumulative_reward",
    "meal_carbs",
    "time_since_meal",
    "scheduled_basal_u_per_h",
    "basal_insulin_delivered",
    "bolus_insulin_delivered",
    "total_insulin_delivered_so_far",
    "terminated",
    "truncated",
    "termination_reason",
    "reward_glucose_risk",
    "reward_hypo_penalty",
    "reward_severe_hypo_penalty",
    "reward_hyper_180_penalty",
    "reward_hyper_250_penalty",
    "reward_insulin_penalty",
    "reward_action_change_penalty",
    "reward_iob_penalty",
    "reward_terminal_penalty",
)

PER_EPISODE_FIELDS: Tuple[str, ...] = (
    "controller",
    "episode_index",
    "patient_id",
    "day_id",
    "pair_id",
    "episode_length",
    "completed_day",
    "abnormal_failure",
    "termination_reason",
    "total_reward",
    "reward_per_step",
    "mean_glucose",
    "median_glucose",
    "min_glucose",
    "max_glucose",
    "glucose_std",
    "glucose_cv",
    "TIR_70_180_pct",
    "TIR_70_250_pct",
    "TBR_below_70_pct",
    "TBR_below_54_pct",
    "TAR_above_180_pct",
    "TAR_above_250_pct",
    "severe_hypo_event_count",
    "hypo_event_count",
    "hyper_250_event_count",
    "total_daily_insulin",
    "basal_total",
    "bolus_total",
    "mean_raw_basal_multiplier",
    "mean_safe_basal_multiplier",
    "mean_raw_micro_bolus",
    "mean_safe_micro_bolus",
    "shield_intervention_count",
    "shield_intervention_rate",
    "terminal_penalty_applied",
    "terminal_penalty_total",
    "glucose_risk_total",
    "hypo_penalty_total",
    "severe_hypo_penalty_total",
    "hyper_180_penalty_total",
    "hyper_250_penalty_total",
    "insulin_penalty_total",
    "action_change_penalty_total",
    "iob_penalty_total",
    "partition_70_180_sum",
    "partition_70_250_sum",
    "metric_partition_warning",
    # PPO minus baseline for the same patient-day episode (paired rows)
    "delta_total_reward",
    "delta_TIR_70_180_pct",
    "delta_TAR_above_250_pct",
    "delta_abnormal_failure",
    "delta_total_daily_insulin",
)

FINAL_TEST_PAIRS_FILENAME: str = "final_test_100_pairs.json"
"""On-disk name for the deterministic 50 patients x 2 days pair list."""

PAIRED_EPISODE_DELTA_FIELDS: Tuple[str, ...] = (
    "delta_total_reward",
    "delta_TIR_70_180_pct",
    "delta_TAR_above_250_pct",
    "delta_abnormal_failure",
    "delta_total_daily_insulin",
)


def _read_path_json_list(path: Path, kind: str) -> List[Dict[str, Any]]:
    """Load a JSON list of objects from ``path`` (same contract as env_factory)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{kind} file not found at {path}. "
            "Ensure the generated dataset includes the test split artefacts."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(
            f"{kind} JSON at {path} must be a list of records, got "
            f"{type(payload).__name__}"
        )
    return list(payload)


def build_final_test_100_pairs(config: PPOConfig) -> List[Dict[str, Any]]:
    """Build exactly 100 test patient-day pairs from stored-order datasets.

    Uses the first 50 patient ids from ``config.paths.test_patients_path`` and
    the first 100 ``day_id`` values from
    ``config.paths.test_meal_day_schedule_path``. For patient index ``i`` in
    ``0..49`` the two days are ``day_ids[2*i]`` and ``day_ids[2*i+1]`` (both must
    be distinct).

    Each output row contains ``patient_id``, ``day_id``, ``eval_episode_index``
    (0..99), and ``patient_repeat_index`` (0 for the first day, 1 for the second).
    """
    patients_path = Path(config.paths.test_patients_path)
    meal_days_path = Path(config.paths.test_meal_day_schedule_path)
    patient_records = _read_path_json_list(patients_path, kind="test patients")
    meal_day_records = _read_path_json_list(meal_days_path, kind="test meal-days")
    if len(patient_records) < 50:
        raise ValueError(
            f"need at least 50 test patients at {patients_path}; got "
            f"{len(patient_records)}"
        )
    if len(meal_day_records) < 100:
        raise ValueError(
            f"need at least 100 test meal-day schedules at {meal_days_path}; "
            f"got {len(meal_day_records)}"
        )
    out: List[Dict[str, Any]] = []
    ep = 0
    for i in range(50):
        pr = patient_records[i]
        if "patient_id" not in pr:
            raise ValueError(
                f"test patient record {i} in {patients_path} missing patient_id"
            )
        pid = pr["patient_id"]
        d0 = meal_day_records[2 * i]
        d1 = meal_day_records[2 * i + 1]
        for col, day_rec, rep_idx in (
            (2 * i, d0, 0),
            (2 * i + 1, d1, 1),
        ):
            if "day_id" not in day_rec:
                raise ValueError(
                    f"meal-day record {col} in {meal_days_path} missing day_id"
                )
            day_id = day_rec["day_id"]
            out.append(
                {
                    "eval_episode_index": ep,
                    "patient_id": pid,
                    "day_id": day_id,
                    "patient_repeat_index": rep_idx,
                    # Align with on-disk pair entries used by PatientDayAssigner.
                    "pair_id": f"{pid}:{day_id}",
                }
            )
            ep += 1
    assert len(out) == 100
    return out


def validate_final_test_100_pairs(pairs: Sequence[Mapping[str, Any]]) -> None:
    """Raise ``ValueError`` if the 100-pair list violates the Step-15 protocol."""
    if len(pairs) != 100:
        raise ValueError(f"expected 100 pair rows, got {len(pairs)}")
    by_patient: Dict[Any, List[str]] = {}
    for row in pairs:
        pid = row.get("patient_id")
        did = row.get("day_id")
        if pid is None or pid == "" or did is None or did == "":
            raise ValueError(f"missing patient_id or day_id in row {row!r}")
        by_patient.setdefault(pid, []).append(str(did))
    if len(by_patient) != 50:
        raise ValueError(
            f"expected 50 unique patients, got {len(by_patient)} "
            f"(patients={sorted(by_patient)!r})"
        )
    for pid, days in by_patient.items():
        if len(days) != 2:
            raise ValueError(
                f"patient {pid!r} must appear exactly twice; got {len(days)}"
            )
        if days[0] == days[1]:
            raise ValueError(
                f"patient {pid!r} must have two distinct days; got {days!r}"
            )


def save_final_test_100_pairs_json(
    pairs: Sequence[Mapping[str, Any]], path: Union[str, Path]
) -> Path:
    """Write ``final_test_100_pairs.json`` under the evaluation output directory."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(
        json.dumps([dict(p) for p in pairs], indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(tmp, out)
    return out


def merge_paired_per_episode_deltas(
    ppo_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Attach ``delta_*`` columns (PPO minus baseline) to aligned per-episode rows."""
    if len(ppo_rows) != len(baseline_rows):
        raise ValueError(
            "PPO and baseline episode counts must match for paired deltas: "
            f"{len(ppo_rows)} vs {len(baseline_rows)}"
        )

    def _to_float(key: str, row: Mapping[str, Any]) -> float:
        v = row.get(key)
        if v is None or v == "":
            return float("nan")
        return float(v)

    ppo_out: List[Dict[str, Any]] = []
    base_out: List[Dict[str, Any]] = []
    for pr, br in zip(ppo_rows, baseline_rows):
        ppo = dict(pr)
        base = dict(br)
        ppo["delta_total_reward"] = _to_float("total_reward", pr) - _to_float(
            "total_reward", br
        )
        ppo["delta_TIR_70_180_pct"] = _to_float("TIR_70_180_pct", pr) - _to_float(
            "TIR_70_180_pct", br
        )
        ppo["delta_TAR_above_250_pct"] = _to_float("TAR_above_250_pct", pr) - _to_float(
            "TAR_above_250_pct", br
        )
        ppo["delta_abnormal_failure"] = float(
            int(bool(pr.get("abnormal_failure")))
            - int(bool(br.get("abnormal_failure")))
        )
        ppo["delta_total_daily_insulin"] = _to_float(
            "total_daily_insulin", pr
        ) - _to_float("total_daily_insulin", br)
        for k in PAIRED_EPISODE_DELTA_FIELDS:
            base[k] = ""
        ppo_out.append(ppo)
        base_out.append(base)
    return ppo_out, base_out


@dataclass
class PerStepRecord:
    """One per-step row produced by :func:`run_per_step_episode`."""

    controller: str
    episode_index: int
    patient_id: Optional[str]
    day_id: Optional[str]
    pair_id: Optional[str]
    step: int
    time_min: float
    glucose: Optional[float]
    iob: Optional[float]
    raw_basal_multiplier: Optional[float]
    raw_micro_bolus: Optional[float]
    safe_basal_multiplier: Optional[float]
    safe_micro_bolus: Optional[float]
    shield_intervened: Optional[bool]
    shield_flags_or_reason: str
    reward: float
    cumulative_reward: float
    meal_carbs: Optional[float]
    time_since_meal: Optional[float]
    scheduled_basal_u_per_h: Optional[float]
    basal_insulin_delivered: Optional[float]
    bolus_insulin_delivered: Optional[float]
    total_insulin_delivered_so_far: float
    terminated: bool
    truncated: bool
    termination_reason: Optional[str]
    reward_glucose_risk: Optional[float] = None
    reward_hypo_penalty: Optional[float] = None
    reward_severe_hypo_penalty: Optional[float] = None
    reward_hyper_180_penalty: Optional[float] = None
    reward_hyper_250_penalty: Optional[float] = None
    reward_insulin_penalty: Optional[float] = None
    reward_action_change_penalty: Optional[float] = None
    reward_iob_penalty: Optional[float] = None
    reward_terminal_penalty: Optional[float] = None

    def to_row(self) -> Dict[str, Any]:
        return asdict(self)


# Reward-breakdown key mapping (env info -> per-step CSV column).
_REWARD_BREAKDOWN_TO_PER_STEP_FIELD: Dict[str, str] = {
    "glucose_risk_penalty_cost": "reward_glucose_risk",
    "hypo_threshold_penalty_cost": "reward_hypo_penalty",
    "severe_hypo_penalty_cost": "reward_severe_hypo_penalty",
    "hyperglycemia_180_penalty_cost": "reward_hyper_180_penalty",
    "hyperglycemia_250_penalty_cost": "reward_hyper_250_penalty",
    "insulin_excess_penalty_cost": "reward_insulin_penalty",
    "action_change_penalty_cost": "reward_action_change_penalty",
    "iob_penalty_cost": "reward_iob_penalty",
    "terminal_penalty": "reward_terminal_penalty",
}


def _coerce_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return fv


def _extract_reward_breakdown(info: Mapping[str, Any]) -> Dict[str, float]:
    raw: Any = info.get("reward_breakdown")
    if raw is None:
        ri = info.get("reward_info")
        if isinstance(ri, Mapping):
            raw = ri.get("reward_breakdown")
    if not isinstance(raw, Mapping):
        return {}
    out: Dict[str, float] = {}
    for key in _REWARD_BREAKDOWN_TO_PER_STEP_FIELD:
        v = _coerce_float(raw.get(key))
        if v is None:
            continue
        out[key] = v
    return out


def _shield_flags_string(info: Mapping[str, Any]) -> str:
    block = _resolve_shield_block(info)
    reasons = _resolve_shield_reasons(info, block)
    if reasons:
        return json.dumps(reasons, sort_keys=True)
    if isinstance(block, Mapping) and block:
        try:
            return json.dumps(_jsonify_for_csv(block), sort_keys=True)
        except (TypeError, ValueError):
            return ""
    return ""


def _jsonify_for_csv(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, np.ndarray):
        return [_jsonify_for_csv(x) for x in value.tolist()]
    if isinstance(value, np.floating):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _jsonify_for_csv(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonify_for_csv(x) for x in value]
    if isinstance(value, Path):
        return str(value)
    try:
        return str(value)
    except Exception:  # pragma: no cover - defensive
        return None


def _resolve_episode_metadata(info: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("split", "patient_id", "day_id", "pair_id"):
        val = info.get(key)
        if val is not None:
            out[key] = val
    return out


def run_per_step_episode(
    env: Any,
    model: Any,
    *,
    controller: str,
    episode_index: int,
    deterministic: bool = True,
    max_steps: Optional[int] = None,
    control_interval_minutes: float = 5.0,
) -> Tuple[List[PerStepRecord], Dict[str, Any]]:
    """Run one Gymnasium episode and return per-step rows + per-episode summary.

    The model must implement ``predict(obs, deterministic=...) -> (action, _)``
    (matching SB3's ``BaseAlgorithm.predict``); this is what
    :class:`stable_baselines3.PPO` and the test-only
    :class:`src.rl.validation.FixedActionValidationModel` both expose.
    """
    obs, info = env.reset()
    meta = _resolve_episode_metadata(info)
    patient_id = meta.get("patient_id")
    day_id = meta.get("day_id")
    pair_id = meta.get("pair_id")

    rows: List[PerStepRecord] = []
    cumulative_reward = 0.0
    cumulative_total_insulin = 0.0

    raw_basal_samples: List[float] = []
    raw_bolus_samples: List[float] = []
    safe_basal_samples: List[float] = []
    safe_bolus_samples: List[float] = []
    glucose_samples: List[float] = []
    insulin_step_samples: List[float] = []
    basal_step_samples: List[float] = []
    bolus_step_samples: List[float] = []

    severe_hypo_steps = 0
    hypo_steps = 0
    hyper_250_steps = 0
    shield_intervention_count = 0

    reward_breakdown_totals: Dict[str, float] = {
        "glucose_risk_penalty_cost": 0.0,
        "hypo_threshold_penalty_cost": 0.0,
        "severe_hypo_penalty_cost": 0.0,
        "hyperglycemia_180_penalty_cost": 0.0,
        "hyperglycemia_250_penalty_cost": 0.0,
        "insulin_excess_penalty_cost": 0.0,
        "action_change_penalty_cost": 0.0,
        "iob_penalty_cost": 0.0,
        "terminal_penalty": 0.0,
    }
    terminal_penalty_applied = False

    last_termination_reason: Optional[str] = None
    last_failure_reason: Optional[str] = None
    solver_failure: bool = False
    terminated_flag = False
    truncated_flag = False

    step = 0
    while True:
        action, _ = model.predict(obs, deterministic=bool(deterministic))
        obs, reward, terminated, truncated, info = env.step(action)
        step += 1

        try:
            reward_f = float(reward)
        except (TypeError, ValueError):
            reward_f = 0.0
        cumulative_reward += reward_f

        glucose = _first_finite_from_keys(info, _GLUCOSE_KEYS)
        if glucose is not None:
            glucose_samples.append(float(glucose))
            if glucose < 54.0:
                severe_hypo_steps += 1
            if glucose < 70.0:
                hypo_steps += 1
            if glucose > 250.0:
                hyper_250_steps += 1

        iob = _first_finite_from_keys(info, _IOB_KEYS)

        raw_basal = _first_finite_from_keys(info, _RAW_BASAL_KEYS)
        raw_bolus = _first_finite_from_keys(info, _RAW_BOLUS_KEYS)
        safe_basal = _first_finite_from_keys(info, _SAFE_BASAL_KEYS)
        safe_bolus = _first_finite_from_keys(info, _SAFE_BOLUS_KEYS)
        if raw_basal is not None:
            raw_basal_samples.append(float(raw_basal))
        if raw_bolus is not None:
            raw_bolus_samples.append(float(raw_bolus))
        if safe_basal is not None:
            safe_basal_samples.append(float(safe_basal))
        if safe_bolus is not None:
            safe_bolus_samples.append(float(safe_bolus))

        shield_block = _resolve_shield_block(info)
        intervened = _resolve_shield_intervened(info, shield_block)
        if bool(intervened):
            shield_intervention_count += 1
        flags_str = _shield_flags_string(info)

        meal_carbs = _coerce_float(info.get("latest_meal_carbs_g"))
        time_since_meal = _coerce_float(info.get("time_since_latest_meal_min"))
        sched_basal_u_per_h = _coerce_float(
            info.get("scheduled_basal_u_per_h")
        )

        basal_step = _coerce_float(info.get("basal_units_this_step"))
        bolus_step = _coerce_float(info.get("delivered_micro_bolus_u"))
        if bolus_step is None:
            bolus_step = _coerce_float(info.get("delivered_micro_bolus"))
        total_insulin_step = _coerce_float(info.get("total_insulin_u_this_step"))

        if basal_step is not None:
            basal_step_samples.append(float(basal_step))
        if bolus_step is not None:
            bolus_step_samples.append(float(bolus_step))
        if total_insulin_step is not None:
            insulin_step_samples.append(float(total_insulin_step))
            cumulative_total_insulin += float(total_insulin_step)

        bd = _extract_reward_breakdown(info)
        for key, v in bd.items():
            reward_breakdown_totals[key] = reward_breakdown_totals.get(key, 0.0) + float(v)
        if bd.get("terminal_penalty", 0.0) > 0.0:
            terminal_penalty_applied = True

        term_reason = info.get("termination_reason")
        if term_reason:
            last_termination_reason = str(term_reason)
        fail_reason = info.get("failure_reason")
        if fail_reason:
            last_failure_reason = str(fail_reason)
            solver_failure = True
        if "solver_success" in info:
            try:
                if not bool(info["solver_success"]):
                    solver_failure = True
            except Exception:  # pragma: no cover - defensive
                pass

        if bool(terminated):
            terminated_flag = True
        if bool(truncated):
            truncated_flag = True

        record = PerStepRecord(
            controller=str(controller),
            episode_index=int(episode_index),
            patient_id=patient_id if patient_id is None else str(patient_id),
            day_id=day_id if day_id is None else str(day_id),
            pair_id=pair_id if pair_id is None else str(pair_id),
            step=int(step),
            time_min=float((step - 1) * float(control_interval_minutes)),
            glucose=glucose,
            iob=iob,
            raw_basal_multiplier=raw_basal,
            raw_micro_bolus=raw_bolus,
            safe_basal_multiplier=safe_basal,
            safe_micro_bolus=safe_bolus,
            shield_intervened=(
                None if intervened is None else bool(intervened)
            ),
            shield_flags_or_reason=str(flags_str),
            reward=float(reward_f),
            cumulative_reward=float(cumulative_reward),
            meal_carbs=meal_carbs,
            time_since_meal=time_since_meal,
            scheduled_basal_u_per_h=sched_basal_u_per_h,
            basal_insulin_delivered=basal_step,
            bolus_insulin_delivered=bolus_step,
            total_insulin_delivered_so_far=float(cumulative_total_insulin),
            terminated=bool(terminated),
            truncated=bool(truncated),
            termination_reason=last_termination_reason,
        )
        for bd_key, csv_field in _REWARD_BREAKDOWN_TO_PER_STEP_FIELD.items():
            if bd_key in bd:
                setattr(record, csv_field, float(bd[bd_key]))
        rows.append(record)

        if terminated_flag or truncated_flag:
            break
        if max_steps is not None and step >= int(max_steps):
            truncated_flag = True
            break

    completed_day = bool(truncated_flag and not terminated_flag and not solver_failure)
    abnormal_failure = bool(terminated_flag or solver_failure)

    glycemic = compute_glycemic_metrics(glucose_samples)
    partition = check_partition_consistency(glycemic)

    episode_length = int(step)
    reward_per_step = (
        float(cumulative_reward) / float(episode_length)
        if episode_length > 0
        else float("nan")
    )

    def _mean_or_nan(values: Sequence[float]) -> float:
        if not values:
            return float("nan")
        arr = _safe_arr(values)
        return float(np.mean(arr)) if arr.size > 0 else float("nan")

    def _sum_or_nan(values: Sequence[float]) -> float:
        if not values:
            return float("nan")
        arr = _safe_arr(values)
        return float(np.sum(arr)) if arr.size > 0 else float("nan")

    if last_failure_reason:
        termination_reason = last_failure_reason
    elif last_termination_reason:
        termination_reason = last_termination_reason
    elif truncated_flag and not terminated_flag:
        termination_reason = "completed_day"
    else:
        termination_reason = "unknown"

    per_episode: Dict[str, Any] = {
        "controller": str(controller),
        "episode_index": int(episode_index),
        "patient_id": patient_id,
        "day_id": day_id,
        "pair_id": pair_id,
        "episode_length": int(episode_length),
        "completed_day": bool(completed_day),
        "abnormal_failure": bool(abnormal_failure),
        "termination_reason": str(termination_reason),
        "total_reward": float(cumulative_reward),
        "reward_per_step": reward_per_step,
        "mean_glucose": glycemic["mean_glucose"],
        "median_glucose": glycemic["median_glucose"],
        "min_glucose": glycemic["min_glucose"],
        "max_glucose": glycemic["max_glucose"],
        "glucose_std": glycemic["glucose_std"],
        "glucose_cv": glycemic["glucose_cv"],
        "TIR_70_180_pct": glycemic["TIR_70_180_pct"],
        "TIR_70_250_pct": glycemic["TIR_70_250_pct"],
        "TBR_below_70_pct": glycemic["TBR_below_70_pct"],
        "TBR_below_54_pct": glycemic["TBR_below_54_pct"],
        "TAR_above_180_pct": glycemic["TAR_above_180_pct"],
        "TAR_above_250_pct": glycemic["TAR_above_250_pct"],
        "severe_hypo_event_count": int(severe_hypo_steps),
        "hypo_event_count": int(hypo_steps),
        "hyper_250_event_count": int(hyper_250_steps),
        "total_daily_insulin": _sum_or_nan(insulin_step_samples),
        "basal_total": _sum_or_nan(basal_step_samples),
        "bolus_total": _sum_or_nan(bolus_step_samples),
        "mean_raw_basal_multiplier": _mean_or_nan(raw_basal_samples),
        "mean_safe_basal_multiplier": _mean_or_nan(safe_basal_samples),
        "mean_raw_micro_bolus": _mean_or_nan(raw_bolus_samples),
        "mean_safe_micro_bolus": _mean_or_nan(safe_bolus_samples),
        "shield_intervention_count": int(shield_intervention_count),
        "shield_intervention_rate": (
            float(shield_intervention_count) / float(episode_length)
            if episode_length > 0
            else 0.0
        ),
        "terminal_penalty_applied": bool(terminal_penalty_applied),
        "terminal_penalty_total": float(reward_breakdown_totals.get("terminal_penalty", 0.0)),
        "glucose_risk_total": float(reward_breakdown_totals.get("glucose_risk_penalty_cost", 0.0)),
        "hypo_penalty_total": float(reward_breakdown_totals.get("hypo_threshold_penalty_cost", 0.0)),
        "severe_hypo_penalty_total": float(reward_breakdown_totals.get("severe_hypo_penalty_cost", 0.0)),
        "hyper_180_penalty_total": float(reward_breakdown_totals.get("hyperglycemia_180_penalty_cost", 0.0)),
        "hyper_250_penalty_total": float(reward_breakdown_totals.get("hyperglycemia_250_penalty_cost", 0.0)),
        "insulin_penalty_total": float(reward_breakdown_totals.get("insulin_excess_penalty_cost", 0.0)),
        "action_change_penalty_total": float(reward_breakdown_totals.get("action_change_penalty_cost", 0.0)),
        "iob_penalty_total": float(reward_breakdown_totals.get("iob_penalty_cost", 0.0)),
    }
    per_episode.update(partition)
    return rows, per_episode


def compute_per_episode_metrics(
    per_step_rows: Sequence[Mapping[str, Any]],
    *,
    controller: str,
    episode_index: int,
) -> Dict[str, Any]:
    """Re-derive a per-episode summary from already-saved per-step rows.

    Used by :mod:`scripts.generate_final_evaluation_report` so a stale
    ``per_step_test_rollouts.csv`` can be reprocessed without rerunning
    the simulator.
    """
    glucose_samples = [
        _coerce_float(r.get("glucose")) for r in per_step_rows
    ]
    glucose_samples_clean = [g for g in glucose_samples if g is not None]
    insulin_step_samples = [
        _coerce_float(r.get("basal_insulin_delivered")) for r in per_step_rows
    ]
    bolus_step_samples = [
        _coerce_float(r.get("bolus_insulin_delivered")) for r in per_step_rows
    ]
    rewards = [
        _coerce_float(r.get("reward")) or 0.0 for r in per_step_rows
    ]
    raw_basal = [
        _coerce_float(r.get("raw_basal_multiplier")) for r in per_step_rows
    ]
    safe_basal = [
        _coerce_float(r.get("safe_basal_multiplier")) for r in per_step_rows
    ]
    raw_bolus = [
        _coerce_float(r.get("raw_micro_bolus")) for r in per_step_rows
    ]
    safe_bolus = [
        _coerce_float(r.get("safe_micro_bolus")) for r in per_step_rows
    ]
    shields = [
        bool(r.get("shield_intervened"))
        for r in per_step_rows
        if r.get("shield_intervened") not in (None, "")
    ]

    glycemic = compute_glycemic_metrics(glucose_samples_clean)
    partition = check_partition_consistency(glycemic)

    episode_length = int(len(per_step_rows))
    total_reward = float(sum(rewards))
    last = per_step_rows[-1] if per_step_rows else {}
    terminated = bool(last.get("terminated"))
    truncated = bool(last.get("truncated"))
    termination_reason = (
        last.get("termination_reason") or ("completed_day" if truncated and not terminated else "unknown")
    )

    def _filter_finite(values: Sequence[Optional[float]]) -> List[float]:
        return [v for v in values if v is not None]

    severe_hypo = sum(1 for g in glucose_samples_clean if g < 54.0)
    hypo = sum(1 for g in glucose_samples_clean if g < 70.0)
    hyper250 = sum(1 for g in glucose_samples_clean if g > 250.0)

    bf = _filter_finite(insulin_step_samples)
    bo = _filter_finite(bolus_step_samples)
    insulin_steps = [a + b for a, b in zip(bf, bo)] if bf and bo else (bf or bo)

    return {
        "controller": str(controller),
        "episode_index": int(episode_index),
        "patient_id": last.get("patient_id"),
        "day_id": last.get("day_id"),
        "pair_id": last.get("pair_id"),
        "episode_length": episode_length,
        "completed_day": bool(truncated and not terminated),
        "abnormal_failure": bool(terminated),
        "termination_reason": str(termination_reason),
        "total_reward": total_reward,
        "reward_per_step": (
            total_reward / episode_length if episode_length > 0 else float("nan")
        ),
        **{k: glycemic[k] for k in (
            "mean_glucose", "median_glucose", "min_glucose", "max_glucose",
            "glucose_std", "glucose_cv",
            "TIR_70_180_pct", "TIR_70_250_pct", "TBR_below_70_pct",
            "TBR_below_54_pct", "TAR_above_180_pct", "TAR_above_250_pct",
        )},
        "severe_hypo_event_count": int(severe_hypo),
        "hypo_event_count": int(hypo),
        "hyper_250_event_count": int(hyper250),
        "total_daily_insulin": float(sum(insulin_steps)) if insulin_steps else float("nan"),
        "basal_total": float(sum(bf)) if bf else float("nan"),
        "bolus_total": float(sum(bo)) if bo else float("nan"),
        "mean_raw_basal_multiplier": (
            float(np.mean(_filter_finite(raw_basal)))
            if _filter_finite(raw_basal) else float("nan")
        ),
        "mean_safe_basal_multiplier": (
            float(np.mean(_filter_finite(safe_basal)))
            if _filter_finite(safe_basal) else float("nan")
        ),
        "mean_raw_micro_bolus": (
            float(np.mean(_filter_finite(raw_bolus)))
            if _filter_finite(raw_bolus) else float("nan")
        ),
        "mean_safe_micro_bolus": (
            float(np.mean(_filter_finite(safe_bolus)))
            if _filter_finite(safe_bolus) else float("nan")
        ),
        "shield_intervention_count": int(sum(shields)),
        "shield_intervention_rate": (
            float(sum(shields)) / float(episode_length)
            if episode_length > 0
            else 0.0
        ),
        **partition,
    }


# -----------------------------------------------------------------------------
# Aggregate metrics
# -----------------------------------------------------------------------------


def _column_finite(rows: Sequence[Mapping[str, Any]], key: str) -> List[float]:
    out: List[float] = []
    for r in rows:
        v = _coerce_float(r.get(key))
        if v is not None:
            out.append(v)
    return out


def _safe_mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _safe_std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return float("nan")
    return float(np.std(values, ddof=0))


def _safe_median(values: Sequence[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def compute_aggregate_metrics(
    per_episode_rows: Sequence[Mapping[str, Any]],
    *,
    controller: str,
) -> Dict[str, Any]:
    """Aggregate fields for one controller (PPO or baseline)."""
    n_episodes = int(len(per_episode_rows))
    completed = sum(1 for r in per_episode_rows if bool(r.get("completed_day")))
    failed = sum(1 for r in per_episode_rows if bool(r.get("abnormal_failure")))
    failure_rate = (failed / n_episodes) if n_episodes > 0 else 0.0

    # Aggregate columns.
    rew_values = _column_finite(per_episode_rows, "total_reward")
    rps_values = _column_finite(per_episode_rows, "reward_per_step")
    tir = _column_finite(per_episode_rows, "TIR_70_180_pct")
    tir_250 = _column_finite(per_episode_rows, "TIR_70_250_pct")
    tbr_70 = _column_finite(per_episode_rows, "TBR_below_70_pct")
    tbr_54 = _column_finite(per_episode_rows, "TBR_below_54_pct")
    tar_180 = _column_finite(per_episode_rows, "TAR_above_180_pct")
    tar_250 = _column_finite(per_episode_rows, "TAR_above_250_pct")
    mean_glucose = _column_finite(per_episode_rows, "mean_glucose")
    glucose_cv = _column_finite(per_episode_rows, "glucose_cv")
    tdi = _column_finite(per_episode_rows, "total_daily_insulin")
    basal = _column_finite(per_episode_rows, "basal_total")
    bolus = _column_finite(per_episode_rows, "bolus_total")
    shield_rate = _column_finite(per_episode_rows, "shield_intervention_rate")
    shield_count = _column_finite(per_episode_rows, "shield_intervention_count")
    min_glucose = _column_finite(per_episode_rows, "min_glucose")
    max_glucose = _column_finite(per_episode_rows, "max_glucose")
    severe_events = _column_finite(per_episode_rows, "severe_hypo_event_count")
    hypo_events = _column_finite(per_episode_rows, "hypo_event_count")
    hyper250_events = _column_finite(per_episode_rows, "hyper_250_event_count")

    aggregate_glycemic = compute_glycemic_metrics(
        # Pseudo glycemic check on the per-episode mean array; used only
        # to populate aggregate-level partition sums for a sanity check.
        # (Glucose-sample-level partition consistency is checked per
        # episode; here we just check that the *mean-of-percentages*
        # roughly partitions to 100 too.)
        []
    )
    del aggregate_glycemic  # unused, partitions checked below

    aggregate: Dict[str, Any] = {
        "controller": str(controller),
        "n_episodes": n_episodes,
        "completed_day_count": int(completed),
        "abnormal_failure_count": int(failed),
        "failure_rate": float(failure_rate),
        "failure_rate_percent": float(failure_rate * 100.0),
        "mean_episode_reward": _safe_mean(rew_values),
        "std_episode_reward": _safe_std(rew_values),
        "median_episode_reward": _safe_median(rew_values),
        "mean_reward_per_step": _safe_mean(rps_values),
        "mean_TIR_70_180": _safe_mean(tir),
        "std_TIR_70_180": _safe_std(tir),
        "median_TIR_70_180": _safe_median(tir),
        "mean_TIR_70_250": _safe_mean(tir_250),
        "std_TIR_70_250": _safe_std(tir_250),
        "median_TIR_70_250": _safe_median(tir_250),
        "mean_TBR_below_70": _safe_mean(tbr_70),
        "mean_TBR_below_54": _safe_mean(tbr_54),
        "mean_TAR_above_180": _safe_mean(tar_180),
        "mean_TAR_above_250": _safe_mean(tar_250),
        "mean_glucose": _safe_mean(mean_glucose),
        "std_glucose_across_episodes": _safe_std(mean_glucose),
        "mean_glucose_cv": _safe_mean(glucose_cv),
        "mean_total_daily_insulin": _safe_mean(tdi),
        "mean_basal_total": _safe_mean(basal),
        "mean_bolus_total": _safe_mean(bolus),
        "mean_shield_intervention_rate": _safe_mean(shield_rate),
        "total_shield_interventions": int(sum(shield_count)),
        "total_hypo_events": int(sum(hypo_events)),
        "total_severe_hypo_events": int(sum(severe_events)),
        "total_hyper_250_events": int(sum(hyper250_events)),
        "mean_min_glucose": _safe_mean(min_glucose),
        "mean_max_glucose": _safe_mean(max_glucose),
    }
    # Aggregate-level partition sanity check on the mean-of-percentages.
    # (The mean of percentages is NOT mathematically the percentage of the
    # union, but the partition relationship still holds in expectation, so
    # a deviation > tolerance is a useful smoke flag.)
    agg_metrics_for_partition = {
        "TBR_below_70_pct": aggregate["mean_TBR_below_70"],
        "TIR_70_180_pct": aggregate["mean_TIR_70_180"],
        "TAR_above_180_pct": aggregate["mean_TAR_above_180"],
        "TIR_70_250_pct": aggregate["mean_TIR_70_250"],
        "TAR_above_250_pct": aggregate["mean_TAR_above_250"],
    }
    aggregate.update(check_partition_consistency(agg_metrics_for_partition))
    return aggregate


def compute_aggregate_deltas(
    ppo_aggregate: Mapping[str, Any],
    baseline_aggregate: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return ``ppo - baseline`` deltas for the headline aggregate fields."""

    def _delta(key: str) -> float:
        a = _coerce_float(ppo_aggregate.get(key))
        b = _coerce_float(baseline_aggregate.get(key))
        if a is None or b is None:
            return float("nan")
        return float(a) - float(b)

    return {
        "delta_mean_episode_reward": _delta("mean_episode_reward"),
        "delta_mean_TIR_70_180": _delta("mean_TIR_70_180"),
        "delta_mean_TIR_70_250": _delta("mean_TIR_70_250"),
        "delta_mean_TBR_below_70": _delta("mean_TBR_below_70"),
        "delta_mean_TBR_below_54": _delta("mean_TBR_below_54"),
        "delta_mean_TAR_above_180": _delta("mean_TAR_above_180"),
        "delta_mean_TAR_above_250": _delta("mean_TAR_above_250"),
        "delta_mean_glucose": _delta("mean_glucose"),
        "delta_failure_rate_percent": _delta("failure_rate_percent"),
        "delta_mean_total_daily_insulin": _delta("mean_total_daily_insulin"),
        "delta_mean_shield_intervention_rate": _delta(
            "mean_shield_intervention_rate"
        ),
    }


# -----------------------------------------------------------------------------
# Test-split sanity check
# -----------------------------------------------------------------------------


def ensure_test_split_has_enough_pairs(
    pairs: Sequence[Mapping[str, Any]], n_test_episodes: int
) -> None:
    """Raise a clear error if the test split has fewer pairs than requested.

    Final evaluation must NEVER silently wrap around the patient-day
    pair list. If the dataset has fewer pairs than ``n_test_episodes``
    the operator must regenerate the dataset.
    """
    have = int(len(pairs))
    need = int(n_test_episodes)
    if have < need:
        raise ValueError(
            "test split has only "
            f"{have} patient-day pairs, but the final evaluation "
            f"requires {need}. Final evaluation refuses to silently "
            "wrap around the test pair list. Regenerate the dataset "
            "(see src/data/generate_datasets.py) so the test split "
            "contains at least {need} unique pairs.".format(need=need)
        )


# -----------------------------------------------------------------------------
# Driver: run N episodes for one controller
# -----------------------------------------------------------------------------


def run_final_evaluation(
    *,
    controller: str,
    model: Any,
    env_factory: Callable[[], Any],
    n_episodes: int,
    deterministic: bool = True,
    max_steps_per_episode: Optional[int] = None,
    control_interval_minutes: float = 5.0,
) -> Tuple[List[PerStepRecord], List[Dict[str, Any]]]:
    """Run ``n_episodes`` deterministic episodes with one fresh env.

    Reusing one env across all episodes is intentional: the
    :class:`src.rl.env_factory.PatientDayAssigner` advances the pair
    index once per ``reset()`` call, so the first ``n_episodes`` resets
    walk patient-day pairs ``0, 1, 2, ..., n_episodes - 1`` in stored
    order.
    """
    env = env_factory()
    all_step_rows: List[PerStepRecord] = []
    per_episode_rows: List[Dict[str, Any]] = []
    try:
        for ep in range(int(n_episodes)):
            step_rows, ep_metrics = run_per_step_episode(
                env,
                model,
                controller=str(controller),
                episode_index=ep,
                deterministic=deterministic,
                max_steps=max_steps_per_episode,
                control_interval_minutes=control_interval_minutes,
            )
            all_step_rows.extend(step_rows)
            per_episode_rows.append(ep_metrics)
    finally:
        try:
            env.close()
        except Exception:  # pragma: no cover - defensive
            logger.warning(
                "evaluation.final_evaluation: error closing test env",
                exc_info=True,
            )
    return all_step_rows, per_episode_rows


# -----------------------------------------------------------------------------
# Output paths
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationOutputPaths:
    """Resolved final-evaluation artefact paths under ``output_dir``."""

    output_dir: Path
    per_step_csv: Path
    per_episode_csv: Path
    aggregate_json: Path
    aggregate_csv: Path
    metadata_json: Path
    summary_md: Path
    plots_dir: Path
    pairs_json: Path
    pdf_report: Path

    def ensure_directories(self) -> None:
        for d in (self.output_dir, self.plots_dir):
            d.mkdir(parents=True, exist_ok=True)


def resolve_evaluation_output_paths(
    output_dir: Union[str, Path],
) -> EvaluationOutputPaths:
    """Return canonical output paths for ``output_dir``."""
    base = Path(output_dir)
    return EvaluationOutputPaths(
        output_dir=base,
        per_step_csv=base / "per_step_test_rollouts.csv",
        per_episode_csv=base / "per_episode_metrics.csv",
        aggregate_json=base / "aggregate_metrics.json",
        aggregate_csv=base / "aggregate_metrics.csv",
        metadata_json=base / "evaluation_metadata.json",
        summary_md=base / "final_evaluation_summary.md",
        plots_dir=base / "plots",
        pairs_json=base / FINAL_TEST_PAIRS_FILENAME,
        pdf_report=base / "final_evaluation_report.pdf",
    )


# -----------------------------------------------------------------------------
# CSV / JSON writers
# -----------------------------------------------------------------------------


def _csv_safe(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return "" if not math.isfinite(f) else f
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return json.dumps(_jsonify_for_csv(value), default=str)
    if isinstance(value, (list, tuple, dict, set)):
        return json.dumps(_jsonify_for_csv(value), sort_keys=True, default=str)
    if isinstance(value, float):
        return "" if not math.isfinite(value) else value
    if isinstance(value, Path):
        return str(value)
    return value


def save_per_step_csv(
    rows: Sequence[Union[PerStepRecord, Mapping[str, Any]]],
    path: Union[str, Path],
    *,
    fields: Sequence[str] = PER_STEP_FIELDS,
) -> Path:
    """Write per-step rollout records to ``path`` as CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            payload = row.to_row() if isinstance(row, PerStepRecord) else dict(row)
            writer.writerow({k: _csv_safe(payload.get(k)) for k in fields})
    return out


def save_per_episode_csv(
    rows: Sequence[Mapping[str, Any]],
    path: Union[str, Path],
    *,
    fields: Sequence[str] = PER_EPISODE_FIELDS,
) -> Path:
    """Write per-episode metrics to ``path`` as CSV (one row per controller-episode)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_safe(row.get(k)) for k in fields})
    return out


def _atomic_write_json(path: Union[str, Path], payload: Mapping[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(
        json.dumps(_jsonify_for_csv(dict(payload)), indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(tmp, out)
    return out


def save_aggregate_json(
    *,
    ppo_aggregate: Mapping[str, Any],
    baseline_aggregate: Optional[Mapping[str, Any]],
    deltas: Optional[Mapping[str, Any]],
    path: Union[str, Path],
    extra_aggregates: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Path:
    """Write a multi-controller ``aggregate_metrics.json``."""
    payload: Dict[str, Any] = {
        "controllers": {
            str(ppo_aggregate.get("controller") or DEFAULT_PPO_LABEL): dict(
                ppo_aggregate
            ),
        }
    }
    if baseline_aggregate is not None:
        payload["controllers"][
            str(baseline_aggregate.get("controller") or DEFAULT_BASELINE_LABEL)
        ] = dict(baseline_aggregate)
    if extra_aggregates:
        for name, agg in extra_aggregates.items():
            payload["controllers"][str(name)] = dict(agg)
    if deltas is not None:
        payload["ppo_minus_baseline"] = dict(deltas)
    payload["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
    return _atomic_write_json(path, payload)


def save_aggregate_csv(
    *,
    aggregates: Sequence[Mapping[str, Any]],
    path: Union[str, Path],
) -> Path:
    """Write a single CSV with one row per controller and a uniform schema."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    seen = set()
    for agg in aggregates:
        for k in agg.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for agg in aggregates:
            writer.writerow({k: _csv_safe(agg.get(k)) for k in keys})
    return out


# -----------------------------------------------------------------------------
# Metadata
# -----------------------------------------------------------------------------


def _resolve_git_commit() -> Optional[str]:
    try:
        import subprocess  # local import to avoid hard dep when unused

        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:  # pragma: no cover - defensive
        return None
    return None


def _require_metadata_path_kwarg(name: str, value: Union[str, Path]) -> str:
    """Paths for evaluation metadata must be str or pathlib.Path."""
    if isinstance(value, Path):
        return str(value.expanduser())
    if isinstance(value, str):
        return str(Path(value))
    raise TypeError(
        f"{name} must be str or pathlib.Path, got {type(value)!r}: {value!r}"
    )


def _coerce_optional_metadata_int(name: str, value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, Path):
        raise TypeError(
            f"{name} must be int-compatible or None, got pathlib.Path "
            f"(likely a misplaced checkpoint path argument): {value!r}"
        )
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{name} must be int-convertible or None, got {type(value)!r}: "
            f"{value!r}"
        ) from exc


def _coerce_optional_best_validation_score(
    value: Optional[Any],
) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, Path):
        raise TypeError(
            "best_validation_score must be numeric or None; got pathlib.Path "
            f"{value!r} — check callers for positional/keyword mismatches "
            "(do not pass a checkpoint path here)."
        )
    if isinstance(value, bool):
        raise TypeError(
            f"best_validation_score must be numeric or None, got bool: {value!r}"
        )
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    raise TypeError(
        "best_validation_score must be numeric or None, got "
        f"{type(value)!r}: {value!r}"
    )


def build_evaluation_metadata(
    *,
    model_path: Union[str, Path],
    model_source: str,
    test_split_path: Union[str, Path],
    n_test_episodes: int,
    evaluation_seed: int,
    output_dir: Union[str, Path],
    base_obs_dim: int = 14,
    frame_stack_length: int = 48,
    stacked_obs_dim: int = 672,
    action_bounds: Optional[Mapping[str, float]] = None,
    safety_shield_enabled: bool = True,
    deterministic_policy: bool = True,
    best_validation_score: Optional[Any] = None,
    validation_checkpoint_timestep: Optional[Any] = None,
    best_validation_checkpoint_path: Optional[Union[str, Path]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the metadata dict written to ``evaluation_metadata.json``."""
    mp = _require_metadata_path_kwarg("model_path", model_path)
    tsp = _require_metadata_path_kwarg("test_split_path", test_split_path)
    od = _require_metadata_path_kwarg("output_dir", output_dir)
    bvp = (
        None
        if best_validation_checkpoint_path is None
        else _require_metadata_path_kwarg(
            "best_validation_checkpoint_path", best_validation_checkpoint_path
        )
    )
    score_out = _coerce_optional_best_validation_score(best_validation_score)
    ts_out = _coerce_optional_metadata_int(
        "validation_checkpoint_timestep", validation_checkpoint_timestep
    )
    payload: Dict[str, Any] = {
        "model_path": mp,
        "model_source": str(model_source),
        "validation_checkpoint_timestep": ts_out,
        "best_validation_score": score_out,
        "best_validation_checkpoint_path": bvp,
        "test_evaluation_checkpoint_used": str(model_source),
        "test_evaluation_checkpoint_path": mp,
        "test_split_path": tsp,
        "n_test_episodes": int(n_test_episodes),
        "deterministic_policy": bool(deterministic_policy),
        "evaluation_seed": int(evaluation_seed),
        "frame_stack_length": int(frame_stack_length),
        "base_obs_dim": int(base_obs_dim),
        "stacked_obs_dim": int(stacked_obs_dim),
        "action_bounds": dict(action_bounds) if action_bounds is not None else None,
        "safety_shield_enabled": bool(safety_shield_enabled),
        "output_dir": od,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": _resolve_git_commit(),
    }
    if extra:
        payload["extra"] = dict(extra)
    return payload


def save_evaluation_metadata(
    payload: Mapping[str, Any], path: Union[str, Path]
) -> Path:
    return _atomic_write_json(path, payload)


# -----------------------------------------------------------------------------
# Timing + final banner
# -----------------------------------------------------------------------------


@dataclass
class EvaluationTiming:
    """Wall-clock book-keeping for the final evaluation."""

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
        total = max(0, int(self.elapsed_seconds))
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def episodes_per_second(self, n_episodes: int) -> float:
        s = self.elapsed_seconds
        if s <= 0:
            return float("nan")
        return float(n_episodes) / float(s)

    def steps_per_second(self, total_steps: int) -> float:
        s = self.elapsed_seconds
        if s <= 0:
            return float("nan")
        return float(total_steps) / float(s)


def _fmt_pct(value: Any) -> str:
    v = _coerce_float(value)
    return "n/a" if v is None else f"{v:.2f}%"


def _fmt_value(value: Any, *, decimals: int = 2) -> str:
    v = _coerce_float(value)
    return "n/a" if v is None else f"{v:.{decimals}f}"


def format_final_summary_banner(
    *,
    model_path: Union[str, Path],
    n_test_episodes: int,
    elapsed_hhmmss: str,
    ppo_aggregate: Mapping[str, Any],
    baseline_aggregate: Optional[Mapping[str, Any]],
    deltas: Optional[Mapping[str, Any]],
    output_dir: Union[str, Path],
    pdf_report_path: Optional[Union[str, Path]] = None,
) -> str:
    lines = [
        "[FINAL EVALUATION COMPLETE]",
        f"Model: {model_path}",
        f"Test episodes: {int(n_test_episodes)}",
        f"Elapsed time: {elapsed_hhmmss}",
        f"PPO mean TIR 70-180: {_fmt_pct(ppo_aggregate.get('mean_TIR_70_180'))}",
        f"PPO mean TIR 70-250: {_fmt_pct(ppo_aggregate.get('mean_TIR_70_250'))}",
        f"PPO TBR <70: {_fmt_pct(ppo_aggregate.get('mean_TBR_below_70'))}",
        f"PPO TBR <54: {_fmt_pct(ppo_aggregate.get('mean_TBR_below_54'))}",
        f"PPO TAR >250: {_fmt_pct(ppo_aggregate.get('mean_TAR_above_250'))}",
        f"PPO failure rate: {_fmt_pct(ppo_aggregate.get('failure_rate_percent'))}",
        "PPO mean episode reward: "
        f"{_fmt_value(ppo_aggregate.get('mean_episode_reward'))}",
    ]
    if baseline_aggregate is not None:
        lines.extend(
            [
                "Baseline mean TIR 70-180: "
                f"{_fmt_pct(baseline_aggregate.get('mean_TIR_70_180'))}",
                "Baseline mean episode reward: "
                f"{_fmt_value(baseline_aggregate.get('mean_episode_reward'))}",
            ]
        )
    if deltas is not None:
        lines.extend(
            [
                "Delta TIR 70-180: "
                f"{_fmt_value(deltas.get('delta_mean_TIR_70_180'))}",
                "Delta reward: "
                f"{_fmt_value(deltas.get('delta_mean_episode_reward'))}",
            ]
        )
    lines.append(f"Outputs saved to: {output_dir}")
    if pdf_report_path is not None:
        lines.append(f"PDF report: {pdf_report_path}")
    return "\n".join(lines)
