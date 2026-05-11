"""Lightweight tests for :mod:`src.evaluation.diagnostic_report`."""
from __future__ import annotations

from pathlib import Path

from src.evaluation.diagnostic_report import (
    _glucose_band,
    _meal_phase_label,
    compute_zone_metrics_np,
    generate_diagnostic_evaluation_report,
)
from src.evaluation.final_evaluation import (
    DEFAULT_BASELINE_LABEL,
    DEFAULT_PPO_LABEL,
    compute_aggregate_metrics,
)


def test_glucose_band_bins() -> None:
    assert _glucose_band(40.0) == "<54"
    assert _glucose_band(65.0) == "54–70"
    assert _glucose_band(120.0) == "100–140"
    assert _glucose_band(260.0) == ">250"


def test_meal_phase_monotonic_breakfast() -> None:
    b, l, d = 500.0, 800.0, 1150.0
    assert _meal_phase_label(100.0, b, l, d) == "overnight"
    assert _meal_phase_label(400.0, b, l, d) == "pre-breakfast"
    assert _meal_phase_label(520.0, b, l, d) == "breakfast window"


def test_compute_zone_metrics_np() -> None:
    import numpy as np

    g = np.array([60.0, 100.0, 200.0, 260.0])
    m = compute_zone_metrics_np(g)
    assert m["TBR_below_70_pct"] == 25.0
    assert m["TIR_70_180_pct"] == 25.0


def test_generate_diagnostic_minimal(tmp_path: Path) -> None:
    per_episode = []
    for ctrl, tir in (
        (DEFAULT_PPO_LABEL, 72.0),
        (DEFAULT_BASELINE_LABEL, 60.0),
    ):
        for ep in range(3):
            per_episode.append(
                {
                    "controller": ctrl,
                    "episode_index": ep,
                    "patient_id": f"p{ep}",
                    "day_id": f"d{ep}",
                    "total_reward": -10.0 if ctrl == DEFAULT_PPO_LABEL else -20.0,
                    "TIR_70_180_pct": tir,
                    "TIR_70_250_pct": 85.0,
                    "TBR_below_70_pct": 5.0,
                    "TBR_below_54_pct": 1.0,
                    "TAR_above_180_pct": 10.0,
                    "TAR_above_250_pct": 2.0,
                    "mean_glucose": 140.0,
                    "median_glucose": 138.0,
                    "min_glucose": 70.0,
                    "max_glucose": 220.0,
                    "glucose_cv": 20.0,
                    "reward_per_step": -0.1,
                    "total_daily_insulin": 40.0,
                    "completed_day": True,
                    "abnormal_failure": False,
                }
            )
    per_step = []
    for ctrl in (DEFAULT_PPO_LABEL, DEFAULT_BASELINE_LABEL):
        for ep in range(3):
            for step in range(1, 5):
                per_step.append(
                    {
                        "controller": ctrl,
                        "episode_index": ep,
                        "patient_id": f"p{ep}",
                        "day_id": f"d{ep}",
                        "step": step,
                        "time_min": float(step - 1) * 5.0,
                        "glucose": 100.0 + float(step),
                        "iob": 0.5,
                        "raw_basal_multiplier": 0.8,
                        "raw_micro_bolus": 0.0,
                        "safe_basal_multiplier": 0.8,
                        "safe_micro_bolus": 0.0,
                        "reward": -0.01,
                        "meal_carbs": 0.0,
                        "basal_insulin_delivered": 0.02,
                        "bolus_insulin_delivered": 0.0,
                        "total_insulin_u_this_step": 0.02,
                        "reward_glucose_risk": 0.001,
                    }
                )
    ppo_rows = [r for r in per_episode if r["controller"] == DEFAULT_PPO_LABEL]
    ppo_agg = compute_aggregate_metrics(ppo_rows, controller=DEFAULT_PPO_LABEL)
    base_rows = [r for r in per_episode if r["controller"] == DEFAULT_BASELINE_LABEL]
    base_agg = compute_aggregate_metrics(
        base_rows, controller=DEFAULT_BASELINE_LABEL
    )
    payload = {
        "controllers": {
            DEFAULT_PPO_LABEL: ppo_agg,
            DEFAULT_BASELINE_LABEL: base_agg,
        }
    }
    meta = {"model_path": "unit_test.zip", "model_source": "test"}
    res = generate_diagnostic_evaluation_report(
        output_dir=tmp_path,
        per_step_rows=per_step,
        per_episode_rows=per_episode,
        aggregate_payload=payload,
        metadata=meta,
        patients_json_path=None,
        meal_days_json_path=None,
    )
    assert res.html_path.is_file()
    assert (tmp_path / "diagnostic_aggregate_metrics.csv").is_file()
