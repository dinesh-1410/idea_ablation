"""Steps 15 + 16: lightweight tests for the final-evaluation pipeline.

These tests do **NOT** load real PPO models, do **NOT** run any real
Hovorka rollouts, and do **NOT** run 100 test episodes. They only
exercise the pure-function pieces:

1. :func:`compute_glycemic_metrics` on synthetic glucose arrays.
2. :func:`check_partition_consistency` (TBR<70 + TIR70-180 + TAR>180 ≈ 100,
   nested zones excluded).
3. :func:`compute_aggregate_metrics` /
   :func:`compute_aggregate_deltas` on tiny dummy per-episode rows.
4. ``ensure_test_split_has_enough_pairs`` raises when there are too few pairs.
5. :func:`run_per_step_episode` end-to-end on a Gymnasium dummy env.
6. CSV / JSON writers (per-step, per-episode, aggregate, metadata).
7. Plot generation with tiny dummy data (matplotlib Agg backend).
8. Markdown report generation with tiny dummy data.
9. Standalone report regenerator on saved artefacts.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces

from src.rl.ppo_config import PPOConfig

from src.evaluation.final_evaluation import (
    DEFAULT_BASELINE_LABEL,
    DEFAULT_PPO_LABEL,
    FINAL_TEST_PAIRS_FILENAME,
    PARTITION_TOLERANCE_PERCENT,
    PER_EPISODE_FIELDS,
    PER_STEP_FIELDS,
    build_evaluation_metadata,
    build_final_test_100_pairs,
    check_partition_consistency,
    compute_aggregate_deltas,
    compute_aggregate_metrics,
    compute_glycemic_metrics,
    ensure_test_split_has_enough_pairs,
    merge_paired_per_episode_deltas,
    resolve_evaluation_output_paths,
    run_per_step_episode,
    save_aggregate_csv,
    save_aggregate_json,
    save_evaluation_metadata,
    save_final_test_100_pairs_json,
    save_per_episode_csv,
    save_per_step_csv,
    validate_final_test_100_pairs,
)
from src.evaluation.final_report import (
    PLOT_FILENAMES,
    PDF_REPORT_FILENAME,
    generate_all_plots,
    generate_markdown_summary,
    generate_pdf_report,
    load_aggregate_json,
    load_evaluation_metadata,
    load_per_episode_csv,
    load_per_step_csv,
)


# -----------------------------------------------------------------------------
# Test 1: compute_glycemic_metrics on synthetic glucose arrays
# -----------------------------------------------------------------------------


def test_glycemic_metrics_all_in_range() -> None:
    glucose = [80.0, 100.0, 120.0, 140.0, 170.0]
    m = compute_glycemic_metrics(glucose)
    assert m["TIR_70_180_pct"] == pytest.approx(100.0)
    assert m["TIR_70_250_pct"] == pytest.approx(100.0)
    assert m["TBR_below_70_pct"] == pytest.approx(0.0)
    assert m["TBR_below_54_pct"] == pytest.approx(0.0)
    assert m["TAR_above_180_pct"] == pytest.approx(0.0)
    assert m["TAR_above_250_pct"] == pytest.approx(0.0)
    assert m["mean_glucose"] == pytest.approx(122.0)
    assert m["min_glucose"] == pytest.approx(80.0)
    assert m["max_glucose"] == pytest.approx(170.0)
    assert m["n_glucose_samples"] == 5


def test_glycemic_metrics_mixed_zones() -> None:
    # 1 hypo (60), 2 in range (100, 150), 1 hyper >180 (200), 1 hyper >250 (260).
    glucose = [60.0, 100.0, 150.0, 200.0, 260.0]
    m = compute_glycemic_metrics(glucose)
    assert m["TBR_below_70_pct"] == pytest.approx(20.0)
    assert m["TBR_below_54_pct"] == pytest.approx(0.0)
    assert m["TIR_70_180_pct"] == pytest.approx(40.0)
    assert m["TIR_70_250_pct"] == pytest.approx(60.0)  # 100,150,200 in 70-250
    assert m["TAR_above_180_pct"] == pytest.approx(40.0)  # 200, 260
    assert m["TAR_above_250_pct"] == pytest.approx(20.0)  # 260


def test_glycemic_metrics_severe_hypo() -> None:
    glucose = [40.0, 50.0, 60.0, 110.0]
    m = compute_glycemic_metrics(glucose)
    assert m["TBR_below_70_pct"] == pytest.approx(75.0)
    assert m["TBR_below_54_pct"] == pytest.approx(50.0)


def test_glycemic_metrics_empty_returns_nan() -> None:
    m = compute_glycemic_metrics([])
    assert m["n_glucose_samples"] == 0
    assert math.isnan(m["mean_glucose"])
    assert math.isnan(m["TIR_70_180_pct"])


def test_glycemic_metrics_drops_nonfinite() -> None:
    glucose = [100.0, float("nan"), float("inf"), 150.0]
    m = compute_glycemic_metrics(glucose)
    assert m["n_glucose_samples"] == 2
    assert m["TIR_70_180_pct"] == pytest.approx(100.0)


# -----------------------------------------------------------------------------
# Test 2: partition consistency
# -----------------------------------------------------------------------------


def test_partition_consistency_clean_partition() -> None:
    metrics = {
        "TBR_below_70_pct": 5.0,
        "TIR_70_180_pct": 75.0,
        "TAR_above_180_pct": 20.0,
        "TIR_70_250_pct": 92.0,
        "TAR_above_250_pct": 3.0,
    }
    out = check_partition_consistency(metrics)
    assert out["partition_70_180_sum"] == pytest.approx(100.0)
    assert out["partition_70_250_sum"] == pytest.approx(100.0)
    assert out["metric_partition_warning"] == ""


def test_partition_consistency_within_tolerance() -> None:
    metrics = {
        "TBR_below_70_pct": 5.0,
        "TIR_70_180_pct": 75.0 + PARTITION_TOLERANCE_PERCENT * 0.5,
        "TAR_above_180_pct": 20.0,
        "TIR_70_250_pct": 92.0,
        "TAR_above_250_pct": 3.0,
    }
    out = check_partition_consistency(metrics)
    assert out["metric_partition_warning"] == ""


def test_partition_consistency_outside_tolerance_flags_warning() -> None:
    metrics = {
        "TBR_below_70_pct": 5.0,
        "TIR_70_180_pct": 60.0,
        "TAR_above_180_pct": 20.0,
        # 5 + 60 + 20 = 85 != 100 -> warning expected.
        "TIR_70_250_pct": 92.0,
        "TAR_above_250_pct": 3.0,
    }
    out = check_partition_consistency(metrics)
    assert out["partition_70_180_sum"] == pytest.approx(85.0)
    assert "TBR<70+TIR70-180+TAR>180" in out["metric_partition_warning"]


def test_partition_consistency_does_not_check_nested_zones() -> None:
    # Nested zones (TBR<54 ⊂ TBR<70, TAR>250 ⊂ TAR>180) are deliberately
    # NOT in the partition. A raw set of all 6 metrics summing > 100 is fine.
    metrics = {
        "TBR_below_70_pct": 10.0,
        "TBR_below_54_pct": 5.0,
        "TIR_70_180_pct": 70.0,
        "TIR_70_250_pct": 85.0,
        "TAR_above_180_pct": 20.0,
        "TAR_above_250_pct": 5.0,
    }
    out = check_partition_consistency(metrics)
    assert out["partition_70_180_sum"] == pytest.approx(100.0)
    assert out["partition_70_250_sum"] == pytest.approx(100.0)
    assert out["metric_partition_warning"] == ""


# -----------------------------------------------------------------------------
# Test 3: aggregate metrics on tiny dummy per-episode rows
# -----------------------------------------------------------------------------


def _ppo_episode_row(
    *,
    episode_index: int,
    tir: float = 80.0,
    tbr_70: float = 5.0,
    tbr_54: float = 1.0,
    tar_180: float = 15.0,
    tar_250: float = 2.0,
    tir_250: float = 95.0,
    total_reward: float = 100.0,
    abnormal_failure: bool = False,
    completed_day: bool = True,
    severe_hypo: int = 0,
    hypo: int = 1,
    hyper250: int = 0,
    tdi: float = 30.0,
    basal: float = 24.0,
    bolus: float = 6.0,
    shield_count: int = 2,
    shield_rate: float = 0.007,
    mean_glucose: float = 130.0,
) -> Dict[str, Any]:
    return {
        "controller": DEFAULT_PPO_LABEL,
        "episode_index": episode_index,
        "patient_id": f"p{episode_index}",
        "day_id": f"d{episode_index}",
        "pair_id": f"pair_{episode_index}",
        "episode_length": 288,
        "completed_day": completed_day,
        "abnormal_failure": abnormal_failure,
        "termination_reason": "completed_day" if completed_day else "severe_hypo",
        "total_reward": total_reward,
        "reward_per_step": total_reward / 288.0,
        "mean_glucose": mean_glucose,
        "median_glucose": mean_glucose,
        "min_glucose": 70.0,
        "max_glucose": 200.0,
        "glucose_std": 20.0,
        "glucose_cv": (20.0 / mean_glucose) * 100.0,
        "TIR_70_180_pct": tir,
        "TIR_70_250_pct": tir_250,
        "TBR_below_70_pct": tbr_70,
        "TBR_below_54_pct": tbr_54,
        "TAR_above_180_pct": tar_180,
        "TAR_above_250_pct": tar_250,
        "severe_hypo_event_count": severe_hypo,
        "hypo_event_count": hypo,
        "hyper_250_event_count": hyper250,
        "total_daily_insulin": tdi,
        "basal_total": basal,
        "bolus_total": bolus,
        "mean_raw_basal_multiplier": 0.85,
        "mean_safe_basal_multiplier": 0.85,
        "mean_raw_micro_bolus": 0.02,
        "mean_safe_micro_bolus": 0.02,
        "shield_intervention_count": shield_count,
        "shield_intervention_rate": shield_rate,
        "terminal_penalty_applied": False,
        "terminal_penalty_total": 0.0,
        "glucose_risk_total": 1.0,
        "hypo_penalty_total": 0.0,
        "severe_hypo_penalty_total": 0.0,
        "hyper_180_penalty_total": 0.0,
        "hyper_250_penalty_total": 0.0,
        "insulin_penalty_total": 0.5,
        "action_change_penalty_total": 0.1,
        "iob_penalty_total": 0.0,
        "partition_70_180_sum": tbr_70 + tir + tar_180,
        "partition_70_250_sum": tbr_70 + tir_250 + tar_250,
        "metric_partition_warning": "",
    }


def test_compute_aggregate_metrics_basic() -> None:
    rows = [
        _ppo_episode_row(episode_index=0, tir=80.0, total_reward=100.0),
        _ppo_episode_row(episode_index=1, tir=85.0, total_reward=110.0),
        _ppo_episode_row(
            episode_index=2,
            tir=70.0,
            total_reward=-50.0,
            abnormal_failure=True,
            completed_day=False,
        ),
    ]
    agg = compute_aggregate_metrics(rows, controller=DEFAULT_PPO_LABEL)
    assert agg["controller"] == DEFAULT_PPO_LABEL
    assert agg["n_episodes"] == 3
    assert agg["completed_day_count"] == 2
    assert agg["abnormal_failure_count"] == 1
    assert agg["failure_rate"] == pytest.approx(1.0 / 3.0)
    assert agg["failure_rate_percent"] == pytest.approx(100.0 / 3.0)
    assert agg["mean_TIR_70_180"] == pytest.approx((80 + 85 + 70) / 3.0)
    assert agg["mean_episode_reward"] == pytest.approx((100 + 110 - 50) / 3.0)
    assert agg["median_TIR_70_180"] == pytest.approx(80.0)


def test_compute_aggregate_deltas_signs_match() -> None:
    rows_ppo = [
        _ppo_episode_row(episode_index=0, tir=80.0),
        _ppo_episode_row(episode_index=1, tir=82.0),
    ]
    rows_baseline = []
    for r in rows_ppo:
        b = dict(r)
        b["controller"] = DEFAULT_BASELINE_LABEL
        b["TIR_70_180_pct"] = 60.0
        b["TIR_70_250_pct"] = 75.0
        b["TBR_below_70_pct"] = 10.0
        b["mean_episode_reward"] = -50.0
        b["total_reward"] = -50.0
        rows_baseline.append(b)
    ppo_agg = compute_aggregate_metrics(rows_ppo, controller=DEFAULT_PPO_LABEL)
    base_agg = compute_aggregate_metrics(
        rows_baseline, controller=DEFAULT_BASELINE_LABEL
    )
    deltas = compute_aggregate_deltas(ppo_agg, base_agg)
    assert deltas["delta_mean_TIR_70_180"] > 0  # PPO better
    assert deltas["delta_mean_TBR_below_70"] < 0  # PPO has fewer hypos
    assert deltas["delta_mean_episode_reward"] > 0  # PPO higher reward


def test_compute_aggregate_metrics_empty_rows_safe() -> None:
    agg = compute_aggregate_metrics([], controller=DEFAULT_PPO_LABEL)
    assert agg["n_episodes"] == 0
    assert agg["failure_rate"] == 0.0
    assert math.isnan(agg["mean_TIR_70_180"])


# -----------------------------------------------------------------------------
# Test 4: split-pair count guard
# -----------------------------------------------------------------------------


def test_ensure_test_split_has_enough_pairs_passes_when_enough() -> None:
    pairs = [{"patient_id": str(i), "day_id": str(i)} for i in range(120)]
    ensure_test_split_has_enough_pairs(pairs, 100)


def test_ensure_test_split_has_enough_pairs_raises_when_fewer() -> None:
    pairs = [{"patient_id": str(i), "day_id": str(i)} for i in range(50)]
    with pytest.raises(ValueError, match="50 patient-day pairs"):
        ensure_test_split_has_enough_pairs(pairs, 100)


# -----------------------------------------------------------------------------
# Test 5: run_per_step_episode + tiny dummy env
# -----------------------------------------------------------------------------


class _DummyTestEnv(gym.Env):
    """Synthetic 5-step env with realistic info dict shape.

    Returns a deterministic glucose pattern depending on
    ``self._episode_index`` so the test can verify per-episode metrics.
    """

    metadata = {"render_modes": []}

    def __init__(self, *, glucose_pattern: List[float]) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(672,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.5, 0.20], dtype=np.float32),
            dtype=np.float32,
        )
        self._pattern = list(glucose_pattern)
        self._step_count = 0
        self._episode_index = -1

    def reset(  # type: ignore[override]
        self, *, seed: int | None = None, options: Any = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._episode_index += 1
        self._step_count = 0
        return (
            np.zeros(672, dtype=np.float32),
            {
                "split": "test",
                "patient_id": f"p{self._episode_index}",
                "day_id": f"d{self._episode_index}",
                "pair_id": f"pair_{self._episode_index}",
            },
        )

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        i = self._step_count
        self._step_count += 1
        glucose = float(self._pattern[i])
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        rb = float(a[0]) if a.size > 0 else 0.8
        rbol = float(a[1]) if a.size > 1 else 0.0
        terminated = self._step_count >= len(self._pattern)
        info: Dict[str, Any] = {
            "glucose_mgdl": glucose,
            "iob_u": 1.0 + 0.1 * i,
            "raw_basal_multiplier": rb,
            "raw_micro_bolus_u": rbol,
            "delivered_basal_multiplier": rb,
            "delivered_micro_bolus_u": rbol,
            "basal_units_this_step": 0.05,
            "total_insulin_u_this_step": 0.05 + rbol,
            "shield_intervened": False,
            "solver_success": True,
            "latest_meal_carbs_g": 0.0,
            "time_since_latest_meal_min": 0.0,
            "scheduled_basal_u_per_h": 0.384,
            "reward_breakdown": {
                "glucose_risk_penalty_cost": 0.01,
                "glucose_only_reward": 1.0 if 70 <= glucose <= 180 else -1.0,
                "hypo_threshold_penalty_cost": (
                    max(0.0, 70.0 - glucose) / 70.0
                ),
                "severe_hypo_penalty_cost": (
                    max(0.0, 54.0 - glucose) / 54.0
                ),
                "hyperglycemia_180_penalty_cost": (
                    max(0.0, glucose - 180.0) / 180.0
                ),
                "hyperglycemia_250_penalty_cost": (
                    max(0.0, glucose - 250.0) / 250.0
                ),
                "insulin_excess_penalty_cost": 0.005,
                "action_change_penalty_cost": 0.001,
                "iob_penalty_cost": 0.0,
                "terminal_penalty": 0.0,
            },
        }
        reward = 1.0 if 70.0 <= glucose <= 180.0 else -1.0
        return (
            np.zeros(672, dtype=np.float32),
            float(reward),
            bool(terminated),
            False,
            info,
        )


class _DummyModel:
    """Always emit ``[0.8, 0.0]``."""

    def predict(self, obs: Any, deterministic: bool = True):  # noqa: D401
        return np.array([0.8, 0.0], dtype=np.float32), None


def test_run_per_step_episode_emits_expected_rows() -> None:
    pattern = [110.0, 130.0, 200.0, 60.0, 50.0]  # mixed zones
    env = _DummyTestEnv(glucose_pattern=pattern)
    rows, ep = run_per_step_episode(
        env, _DummyModel(),
        controller=DEFAULT_PPO_LABEL,
        episode_index=7,
        deterministic=True,
        control_interval_minutes=5.0,
    )
    assert len(rows) == 5
    assert rows[0].step == 1
    assert rows[0].time_min == pytest.approx(0.0)
    assert rows[1].time_min == pytest.approx(5.0)
    assert rows[-1].time_min == pytest.approx(20.0)
    assert rows[-1].terminated is True
    assert ep["episode_length"] == 5
    assert ep["episode_index"] == 7
    # Glucose: 110, 130, 200, 60, 50
    # TIR70-180: indices 0,1 -> 40%
    assert ep["TIR_70_180_pct"] == pytest.approx(40.0)
    # TBR<70: 60, 50 -> 40%
    assert ep["TBR_below_70_pct"] == pytest.approx(40.0)
    # TBR<54: just 50 -> 20%
    assert ep["TBR_below_54_pct"] == pytest.approx(20.0)
    # TAR>180: just 200 -> 20%
    assert ep["TAR_above_180_pct"] == pytest.approx(20.0)
    # severe hypo events = 1, hypo events = 2
    assert ep["severe_hypo_event_count"] == 1
    assert ep["hypo_event_count"] == 2
    # Episode terminated normally; that's an MDP terminal state in our
    # dummy env, so abnormal_failure is True (no truncation).
    assert ep["completed_day"] is False
    assert ep["abnormal_failure"] is True
    # Reward breakdown totals.
    assert ep["glucose_risk_total"] > 0
    # Partition consistency: TBR(40)+TIR70-180(40)+TAR>180(20) = 100.
    assert ep["partition_70_180_sum"] == pytest.approx(100.0)
    assert ep["metric_partition_warning"] == ""


def test_run_per_step_episode_truncated_by_max_steps() -> None:
    pattern = [110.0, 120.0, 130.0, 140.0, 150.0]
    env = _DummyTestEnv(glucose_pattern=pattern)
    rows, ep = run_per_step_episode(
        env, _DummyModel(),
        controller=DEFAULT_PPO_LABEL,
        episode_index=0,
        max_steps=3,
    )
    assert len(rows) == 3
    assert ep["episode_length"] == 3
    assert ep["completed_day"] is True
    assert ep["abnormal_failure"] is False
    assert ep["termination_reason"] == "completed_day"


# -----------------------------------------------------------------------------
# Test 6: CSV / JSON writers
# -----------------------------------------------------------------------------


def test_save_per_step_csv_roundtrip(tmp_path: Path) -> None:
    pattern = [120.0, 130.0]
    env = _DummyTestEnv(glucose_pattern=pattern)
    rows, _ = run_per_step_episode(
        env, _DummyModel(), controller=DEFAULT_PPO_LABEL, episode_index=0
    )
    out = save_per_step_csv(rows, tmp_path / "per_step.csv")
    assert out.is_file()
    with out.open("r", encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
    assert len(reader) == 2
    assert reader[0]["controller"] == DEFAULT_PPO_LABEL
    assert reader[0]["step"] == "1"
    assert set(PER_STEP_FIELDS).issubset(set(reader[0].keys()))


def test_save_per_episode_csv_writes_canonical_fields(tmp_path: Path) -> None:
    rows = [_ppo_episode_row(episode_index=i) for i in range(3)]
    out = save_per_episode_csv(rows, tmp_path / "per_episode.csv")
    assert out.is_file()
    with out.open("r", encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
    assert len(reader) == 3
    for r in reader:
        for f in PER_EPISODE_FIELDS:
            assert f in r


def test_save_aggregate_json_includes_controllers_and_deltas(
    tmp_path: Path,
) -> None:
    ppo_rows = [_ppo_episode_row(episode_index=i, tir=80.0) for i in range(3)]
    base_rows = []
    for r in ppo_rows:
        b = dict(r)
        b["controller"] = DEFAULT_BASELINE_LABEL
        b["TIR_70_180_pct"] = 60.0
        base_rows.append(b)
    ppo_agg = compute_aggregate_metrics(ppo_rows, controller=DEFAULT_PPO_LABEL)
    base_agg = compute_aggregate_metrics(
        base_rows, controller=DEFAULT_BASELINE_LABEL
    )
    deltas = compute_aggregate_deltas(ppo_agg, base_agg)
    out = save_aggregate_json(
        ppo_aggregate=ppo_agg,
        baseline_aggregate=base_agg,
        deltas=deltas,
        path=tmp_path / "aggregate.json",
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert DEFAULT_PPO_LABEL in payload["controllers"]
    assert DEFAULT_BASELINE_LABEL in payload["controllers"]
    assert "ppo_minus_baseline" in payload
    assert payload["ppo_minus_baseline"]["delta_mean_TIR_70_180"] == pytest.approx(
        20.0
    )


def test_save_aggregate_csv_has_one_row_per_controller(tmp_path: Path) -> None:
    ppo_rows = [_ppo_episode_row(episode_index=i) for i in range(3)]
    ppo_agg = compute_aggregate_metrics(ppo_rows, controller=DEFAULT_PPO_LABEL)
    base_rows = []
    for r in ppo_rows:
        b = dict(r)
        b["controller"] = DEFAULT_BASELINE_LABEL
        base_rows.append(b)
    base_agg = compute_aggregate_metrics(
        base_rows, controller=DEFAULT_BASELINE_LABEL
    )
    out = save_aggregate_csv(
        aggregates=[ppo_agg, base_agg],
        path=tmp_path / "aggregate.csv",
    )
    with out.open("r", encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
    assert len(reader) == 2
    assert {r["controller"] for r in reader} == {
        DEFAULT_PPO_LABEL,
        DEFAULT_BASELINE_LABEL,
    }


def test_save_evaluation_metadata_writes_required_fields(tmp_path: Path) -> None:
    payload = build_evaluation_metadata(
        model_path=tmp_path / "best_validation_model.zip",
        model_source="best_validation",
        test_split_path=tmp_path / "test_pairs.json",
        n_test_episodes=100,
        evaluation_seed=42,
        output_dir=tmp_path,
        action_bounds={
            "basal_multiplier_low": 0.0,
            "basal_multiplier_high": 1.5,
            "micro_bolus_low": 0.0,
            "micro_bolus_high": 0.20,
        },
    )
    out = save_evaluation_metadata(payload, tmp_path / "metadata.json")
    parsed = json.loads(out.read_text(encoding="utf-8"))
    for key in (
        "model_path",
        "model_source",
        "test_split_path",
        "n_test_episodes",
        "deterministic_policy",
        "evaluation_seed",
        "frame_stack_length",
        "base_obs_dim",
        "stacked_obs_dim",
        "action_bounds",
        "safety_shield_enabled",
        "generated_at_utc",
    ):
        assert key in parsed
    assert parsed["n_test_episodes"] == 100
    assert parsed["frame_stack_length"] == 48
    assert parsed["stacked_obs_dim"] == 672
    assert parsed["safety_shield_enabled"] is True
    assert parsed["test_evaluation_checkpoint_used"] == "best_validation"


def test_build_evaluation_metadata_best_validation_score_and_checkpoint_fields(
    tmp_path: Path,
) -> None:
    md0 = build_evaluation_metadata(
        model_path=tmp_path / "m.zip",
        model_source="final",
        test_split_path=tmp_path / "p.json",
        n_test_episodes=1,
        evaluation_seed=1,
        output_dir=tmp_path,
        best_validation_score=None,
        best_validation_checkpoint_path=Path("some/model.zip"),
    )
    assert md0["best_validation_score"] is None
    assert Path(md0["best_validation_checkpoint_path"]).name == "model.zip"
    assert md0["test_evaluation_checkpoint_used"] == "final"
    assert Path(md0["test_evaluation_checkpoint_path"]) == tmp_path / "m.zip"

    md1 = build_evaluation_metadata(
        model_path=tmp_path / "m.zip",
        model_source="best_validation",
        test_split_path=tmp_path / "p.json",
        n_test_episodes=1,
        evaluation_seed=1,
        output_dir=tmp_path,
        best_validation_score=57.535,
        best_validation_checkpoint_path=Path("chk/best_validation_model.zip"),
    )
    assert md1["best_validation_score"] == pytest.approx(57.535)

    md_np = build_evaluation_metadata(
        model_path=tmp_path / "m.zip",
        model_source="latest",
        test_split_path=tmp_path / "p.json",
        n_test_episodes=1,
        evaluation_seed=1,
        output_dir=tmp_path,
        best_validation_score=np.float32(12.5),
    )
    assert md_np["best_validation_score"] == pytest.approx(12.5)

    with pytest.raises(TypeError, match="best_validation_score"):
        build_evaluation_metadata(
            model_path=tmp_path / "m.zip",
            model_source="final",
            test_split_path=tmp_path / "p.json",
            n_test_episodes=1,
            evaluation_seed=1,
            output_dir=tmp_path,
            best_validation_score=Path("wrong.zip"),
        )


def test_build_evaluation_metadata_rejects_posixpath_as_validation_timestep(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="validation_checkpoint_timestep"):
        build_evaluation_metadata(
            model_path=tmp_path / "m.zip",
            model_source="final",
            test_split_path=tmp_path / "p.json",
            n_test_episodes=1,
            evaluation_seed=1,
            output_dir=tmp_path,
            validation_checkpoint_timestep=Path("bad.zip"),
        )


# -----------------------------------------------------------------------------
# Test 7: plot generation with tiny dummy data
# -----------------------------------------------------------------------------


def _tiny_per_step_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ctrl in (DEFAULT_PPO_LABEL, DEFAULT_BASELINE_LABEL):
        for ep in range(2):
            for step in range(1, 4):
                rows.append(
                    {
                        "controller": ctrl,
                        "episode_index": ep,
                        "patient_id": f"p{ep}",
                        "day_id": f"d{ep}",
                        "step": step,
                        "time_min": (step - 1) * 5.0,
                        "glucose": 100.0 + 10.0 * step,
                        "iob": 1.0,
                        "raw_basal_multiplier": 0.8,
                        "raw_micro_bolus": 0.0,
                        "safe_basal_multiplier": 0.8,
                        "safe_micro_bolus": 0.0,
                        "shield_intervened": False,
                        "shield_flags_or_reason": "",
                        "reward": 1.0,
                        "cumulative_reward": float(step),
                        "meal_carbs": 0.0,
                        "time_since_meal": 0.0,
                        "scheduled_basal_u_per_h": 0.384,
                        "basal_insulin_delivered": 0.05,
                        "bolus_insulin_delivered": 0.0,
                        "total_insulin_delivered_so_far": 0.05 * step,
                        "terminated": step == 3,
                        "truncated": False,
                        "termination_reason": "",
                    }
                )
    return rows


def test_generate_all_plots_with_tiny_dummy_data(tmp_path: Path) -> None:
    per_step_rows = _tiny_per_step_rows()
    per_episode_rows = []
    for ctrl in (DEFAULT_PPO_LABEL, DEFAULT_BASELINE_LABEL):
        for ep in range(2):
            row = _ppo_episode_row(
                episode_index=ep,
                tir=80.0 if ctrl == DEFAULT_PPO_LABEL else 60.0,
                total_reward=100.0 if ctrl == DEFAULT_PPO_LABEL else 50.0,
            )
            row["controller"] = ctrl
            per_episode_rows.append(row)
    plots_dir = tmp_path / "plots"
    result = generate_all_plots(
        per_step_rows=per_step_rows,
        per_episode_rows=per_episode_rows,
        plots_dir=plots_dir,
    )
    assert result.plots_dir == plots_dir
    # At least the headline TIR / TBR-TAR / distribution plots should
    # save successfully.
    expected_keys = {
        "tir_comparison",
        "tbr_tar_comparison",
        "episode_reward_distribution",
        "mean_glucose_distribution",
        "insulin_total_distribution",
        "shield_intervention_distribution",
        "ppo_vs_baseline_scatter_TIR",
        "ppo_vs_baseline_scatter_reward",
    }
    saved_keys = set(result.saved.keys())
    missing = expected_keys - saved_keys - set(result.skipped.keys())
    assert not missing, (
        f"Plots not handled (neither saved nor skipped): {missing}"
    )
    # Every saved plot should be a real file under plots_dir.
    for key, path in result.saved.items():
        assert Path(path).is_file(), f"plot file missing: {key} -> {path}"
        assert Path(path).parent == plots_dir


def test_generate_all_plots_skips_when_columns_missing(tmp_path: Path) -> None:
    # Per-episode rows missing TIR/total_reward: each plot helper should
    # gracefully record a skipped reason rather than raising.
    per_step_rows = []
    per_episode_rows = [
        {
            "controller": DEFAULT_PPO_LABEL,
            "episode_index": 0,
            # Deliberately omit TIR_70_180_pct, total_reward, etc.
        }
    ]
    plots_dir = tmp_path / "plots"
    result = generate_all_plots(
        per_step_rows=per_step_rows,
        per_episode_rows=per_episode_rows,
        plots_dir=plots_dir,
    )
    # Glucose-trace plot must skip cleanly (no per-step rows).
    assert "glucose_traces" in result.skipped
    # PPO-vs-baseline scatter requires both controllers.
    assert "ppo_vs_baseline_scatter_TIR" in result.skipped


# -----------------------------------------------------------------------------
# Test 8: markdown report from tiny dummy data
# -----------------------------------------------------------------------------


def test_generate_markdown_summary_writes_expected_sections(
    tmp_path: Path,
) -> None:
    ppo_rows = [_ppo_episode_row(episode_index=i, tir=80.0) for i in range(3)]
    base_rows = []
    for r in ppo_rows:
        b = dict(r)
        b["controller"] = DEFAULT_BASELINE_LABEL
        b["TIR_70_180_pct"] = 60.0
        base_rows.append(b)
    ppo_agg = compute_aggregate_metrics(ppo_rows, controller=DEFAULT_PPO_LABEL)
    base_agg = compute_aggregate_metrics(
        base_rows, controller=DEFAULT_BASELINE_LABEL
    )
    deltas = compute_aggregate_deltas(ppo_agg, base_agg)
    metadata = build_evaluation_metadata(
        model_path=tmp_path / "best_validation_model.zip",
        model_source="best_validation",
        test_split_path=tmp_path / "test_pairs.json",
        n_test_episodes=100,
        evaluation_seed=42,
        output_dir=tmp_path,
        action_bounds={
            "basal_multiplier_low": 0.0,
            "basal_multiplier_high": 1.5,
            "micro_bolus_low": 0.0,
            "micro_bolus_high": 0.20,
        },
    )
    aggregate_payload = {
        "controllers": {
            DEFAULT_PPO_LABEL: ppo_agg,
            DEFAULT_BASELINE_LABEL: base_agg,
        },
        "ppo_minus_baseline": deltas,
    }
    out_md = generate_markdown_summary(
        metadata=metadata,
        aggregate_payload=aggregate_payload,
        per_episode_rows=[*ppo_rows, *base_rows],
        plot_result=None,
        output_path=tmp_path / "final_evaluation_summary.md",
    )
    text = out_md.read_text(encoding="utf-8")
    # Title.
    assert text.splitlines()[0].startswith("# Final Test-Set Evaluation")
    # Section headings.
    assert "## Model evaluated" in text
    assert "## Evaluation protocol" in text
    assert "## Aggregate results" in text
    assert "## PPO minus baseline deltas" in text
    assert "## Safety summary" in text
    assert "## Interpretation note" in text
    # Concrete data we expect to surface.
    assert DEFAULT_PPO_LABEL in text
    assert DEFAULT_BASELINE_LABEL in text


# -----------------------------------------------------------------------------
# Test 9: standalone report regenerator paths layout
# -----------------------------------------------------------------------------


def test_resolve_evaluation_output_paths_layout(tmp_path: Path) -> None:
    paths = resolve_evaluation_output_paths(tmp_path)
    assert paths.output_dir == tmp_path
    assert paths.per_step_csv == tmp_path / "per_step_test_rollouts.csv"
    assert paths.per_episode_csv == tmp_path / "per_episode_metrics.csv"
    assert paths.aggregate_json == tmp_path / "aggregate_metrics.json"
    assert paths.aggregate_csv == tmp_path / "aggregate_metrics.csv"
    assert paths.metadata_json == tmp_path / "evaluation_metadata.json"
    assert paths.summary_md == tmp_path / "final_evaluation_summary.md"
    assert paths.plots_dir == tmp_path / "plots"
    assert paths.pairs_json == tmp_path / "final_test_100_pairs.json"
    assert paths.pdf_report == tmp_path / "final_evaluation_report.pdf"


def test_load_csv_and_json_round_trip(tmp_path: Path) -> None:
    rows = [_ppo_episode_row(episode_index=i) for i in range(2)]
    save_per_episode_csv(rows, tmp_path / "per_episode_metrics.csv")
    loaded = load_per_episode_csv(tmp_path / "per_episode_metrics.csv")
    assert len(loaded) == 2
    assert loaded[0]["controller"] == DEFAULT_PPO_LABEL

    payload = build_evaluation_metadata(
        model_path="some/model.zip",
        model_source="best_validation",
        test_split_path="test_pairs.json",
        n_test_episodes=100,
        evaluation_seed=42,
        output_dir=tmp_path,
    )
    save_evaluation_metadata(payload, tmp_path / "evaluation_metadata.json")
    md = load_evaluation_metadata(tmp_path / "evaluation_metadata.json")
    assert md["n_test_episodes"] == 100

    # Aggregate JSON.
    ppo_rows = rows
    ppo_agg = compute_aggregate_metrics(ppo_rows, controller=DEFAULT_PPO_LABEL)
    save_aggregate_json(
        ppo_aggregate=ppo_agg,
        baseline_aggregate=None,
        deltas=None,
        path=tmp_path / "aggregate_metrics.json",
    )
    agg_payload = load_aggregate_json(tmp_path / "aggregate_metrics.json")
    assert DEFAULT_PPO_LABEL in agg_payload["controllers"]


def test_plot_filenames_contract_is_stable() -> None:
    # The report regenerator script and any external dashboards rely on
    # this set of plot filenames. If the user wants new filenames, this
    # test forces an explicit update.
    expected = {
        "glucose_traces",
        "tir_comparison",
        "tbr_tar_comparison",
        "episode_reward_distribution",
        "mean_glucose_distribution",
        "insulin_total_distribution",
        "shield_intervention_distribution",
        "ppo_vs_baseline_scatter_TIR",
        "ppo_vs_baseline_scatter_reward",
    }
    assert set(PLOT_FILENAMES.keys()) == expected
    for name in PLOT_FILENAMES.values():
        assert name.endswith(".png")


# -----------------------------------------------------------------------------
# Step 14-16: 100-pair builder, paired deltas, PDF
# -----------------------------------------------------------------------------


def test_final_test_pairs_filename_constant() -> None:
    assert FINAL_TEST_PAIRS_FILENAME == "final_test_100_pairs.json"
    assert PDF_REPORT_FILENAME == "final_evaluation_report.pdf"


def test_build_and_validate_final_test_100_pairs(tmp_path: Path) -> None:
    patients_f = tmp_path / "patients.json"
    days_f = tmp_path / "days.json"
    patients = [{"patient_id": f"P{i:02d}"} for i in range(50)]
    days = [{"day_id": f"D{i:03d}"} for i in range(100)]
    patients_f.write_text(json.dumps(patients), encoding="utf-8")
    days_f.write_text(json.dumps(days), encoding="utf-8")

    cfg = PPOConfig()
    cfg.paths.test_patients_path = str(patients_f)
    cfg.paths.test_meal_day_schedule_path = str(days_f)
    cfg.__post_init__()

    pairs = build_final_test_100_pairs(cfg)
    assert len(pairs) == 100
    validate_final_test_100_pairs(pairs)
    assert pairs[0]["patient_id"] == "P00"
    assert pairs[0]["day_id"] == "D000"
    assert pairs[1]["patient_id"] == "P00"
    assert pairs[1]["day_id"] == "D001"
    assert pairs[2]["patient_id"] == "P01"
    assert pairs[2]["day_id"] == "D002"

    out = save_final_test_100_pairs_json(pairs, tmp_path / FINAL_TEST_PAIRS_FILENAME)
    assert out.is_file()


def test_validate_final_test_100_pairs_rejects_bad_shapes_and_dup_days() -> None:
    with pytest.raises(ValueError, match="100 pair rows"):
        validate_final_test_100_pairs([])

    dup_days: List[Dict[str, Any]] = []
    for i in range(50):
        pid = f"P{i:02d}"
        dup_days.append({"patient_id": pid, "day_id": "SAME"})
        dup_days.append({"patient_id": pid, "day_id": "SAME"})
    with pytest.raises(ValueError, match="distinct"):
        validate_final_test_100_pairs(dup_days)

    bad2 = [{"patient_id": "A", "day_id": "1"}] * 100
    with pytest.raises(ValueError, match="50 unique"):
        validate_final_test_100_pairs(bad2)


def test_merge_paired_per_episode_deltas_signs() -> None:
    ppo = [
        {
            "controller": DEFAULT_PPO_LABEL,
            "episode_index": 0,
            "total_reward": 10.0,
            "TIR_70_180_pct": 80.0,
            "TAR_above_250_pct": 1.0,
            "abnormal_failure": True,
            "total_daily_insulin": 50.0,
        }
    ]
    base = [
        {
            "controller": DEFAULT_BASELINE_LABEL,
            "episode_index": 0,
            "total_reward": 4.0,
            "TIR_70_180_pct": 70.0,
            "TAR_above_250_pct": 3.0,
            "abnormal_failure": False,
            "total_daily_insulin": 48.0,
        }
    ]
    ppo2, base2 = merge_paired_per_episode_deltas(ppo, base)
    assert ppo2[0]["delta_total_reward"] == pytest.approx(6.0)
    assert ppo2[0]["delta_TIR_70_180_pct"] == pytest.approx(10.0)
    assert ppo2[0]["delta_TAR_above_250_pct"] == pytest.approx(-2.0)
    assert ppo2[0]["delta_abnormal_failure"] == pytest.approx(1.0)
    assert ppo2[0]["delta_total_daily_insulin"] == pytest.approx(2.0)
    assert base2[0]["delta_total_reward"] == ""


def test_generate_pdf_report_smoke(tmp_path: Path) -> None:
    md = build_evaluation_metadata(
        model_path="x.zip",
        model_source="final",
        test_split_path="pairs.json",
        n_test_episodes=100,
        evaluation_seed=1,
        output_dir=tmp_path,
    )
    ppo_agg = {
        "controller": DEFAULT_PPO_LABEL,
        "mean_TIR_70_180": 80.0,
        "mean_TAR_above_250": 1.0,
        "mean_TBR_below_70": 2.0,
        "mean_TBR_below_54": 0.5,
        "mean_episode_reward": -1.2,
        "mean_total_daily_insulin": 44.0,
        "mean_glucose": 150.0,
        "failure_rate_percent": 0.0,
        "mean_shield_intervention_rate": 0.01,
        "total_severe_hypo_events": 0,
        "total_hypo_events": 1,
        "abnormal_failure_count": 0,
        "total_hyper_250_events": 2,
        "total_shield_interventions": 3,
    }
    base_agg = {**ppo_agg, "controller": DEFAULT_BASELINE_LABEL, "mean_TIR_70_180": 75.0}
    agg_payload = {
        "controllers": {
            DEFAULT_PPO_LABEL: ppo_agg,
            DEFAULT_BASELINE_LABEL: base_agg,
        },
        "ppo_minus_baseline": compute_aggregate_deltas(ppo_agg, base_agg),
    }
    per_episode_rows = [
        {
            "controller": DEFAULT_PPO_LABEL,
            "episode_index": 0,
            "termination_reason": "time",
        }
    ]
    pairing_summary = {
        "n_unique_patients": 50,
        "n_pairs": 100,
        "pairs_json_path": str(tmp_path / "p.json"),
        "run_type_label": "pytest",
    }
    out = generate_pdf_report(
        metadata=md,
        aggregate_payload=agg_payload,
        per_episode_rows=per_episode_rows,
        plot_result=None,
        pairing_summary=pairing_summary,
        output_path=tmp_path / PDF_REPORT_FILENAME,
        artefact_paths={"aggregate_json": "agg.json"},
    )
    assert out.is_file()
    assert out.suffix == ".pdf"
    assert out.stat().st_size > 0
