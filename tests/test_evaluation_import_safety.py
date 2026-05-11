"""Smoke-import tests for evaluation / reporting modules used after training."""

from __future__ import annotations

from pathlib import Path

import importlib
import json


def test_diagnostic_report_imports() -> None:
    mod = importlib.import_module("src.evaluation.diagnostic_report")
    assert hasattr(mod, "generate_diagnostic_evaluation_report")


def test_final_report_imports() -> None:
    mod = importlib.import_module("src.evaluation.final_report")
    assert hasattr(mod, "generate_pdf_report")


def test_training_completed_report_failed_banner_contains_recovery_hint(
    tmp_path: Path,
) -> None:
    from src.rl.cloud_final_runner import (
        format_training_completed_report_failed_banner,
    )

    text = format_training_completed_report_failed_banner(
        experiment_root=tmp_path,
        final_model_path=None,
    )
    assert "TRAINING COMPLETED, REPORT GENERATION FAILED" in text
    assert "recover_cloud_final_test_evaluation.py" in text


def test_cloud_final_runner_imports() -> None:
    mod = importlib.import_module("src.rl.cloud_final_runner")
    assert hasattr(mod, "format_training_completed_report_failed_banner")
    assert hasattr(mod, "save_run_summary")


def test_atomic_write_json_writes_file(tmp_path: Path) -> None:
    from src.rl.cloud_final_runner import _atomic_write_json

    out = tmp_path / "t.json"
    _atomic_write_json(out, {"ok": True})
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf-8")) == {"ok": True}
