"""Lightweight tests for cloud diagnostics helpers (no training)."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.rl.cloud_diagnostics import (
    CloudRunDiagnostics,
    cuda_cpu_mismatch_warning_dict,
    default_failure_traceback_path,
    write_failure_traceback_file,
)
from src.rl.cloud_final_runner import main_cloud_script, CloudFinalRunSpec
from src.rl.ppo_config import ROLLOUT_TOTAL_BATCH_SIZE, resolve_effective_total_timesteps


def test_effective_timesteps_1m_spec():
    assert (
        resolve_effective_total_timesteps(
            1_000_000, rollout_total_batch_size=ROLLOUT_TOTAL_BATCH_SIZE
        )
        == 1_007_616
    )


def test_effective_timesteps_3m_spec():
    assert (
        resolve_effective_total_timesteps(
            3_000_000, rollout_total_batch_size=ROLLOUT_TOTAL_BATCH_SIZE
        )
        == 3_022_848
    )


def test_effective_timesteps_5m_rounding():
    assert (
        resolve_effective_total_timesteps(
            5_000_000, rollout_total_batch_size=ROLLOUT_TOTAL_BATCH_SIZE
        )
        == 5_013_504
    )


def test_cuda_mismatch_dict_empty_when_no_cuda():
    probe = {"torch_cuda_available": False, "config_device": "cpu"}
    assert cuda_cpu_mismatch_warning_dict(probe) == {}


def test_failure_traceback_path_and_atomic_write(tmp_path: Path):
    p = default_failure_traceback_path(tmp_path / "exp")
    assert p == tmp_path / "exp" / "logs" / "run_failure_traceback.txt"
    written = write_failure_traceback_file(tmp_path / "exp", "tb\n")
    assert written.read_text(encoding="utf-8") == "tb\n"


def test_diagnostics_summary_keys():
    d = CloudRunDiagnostics(phase="training")
    d.effective_total_timesteps = 1_007_616
    d.rollout_total_batch_size = 24_576
    summary = d.to_summary_dict(total_elapsed_seconds=100.0, completed_timesteps=500_000)
    assert "effective_steps_per_second_including_callbacks" in summary
    assert "training_steps_per_second_excluding_validation" in summary


def test_main_cloud_script_returns_int_on_bad_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Invalid CLI should propagate as exit code, not crash ``main_cloud_script``."""
    spec = CloudFinalRunSpec(
        script_name="x.py",
        run_mode="cloud_final_1m",
        requested_total_timesteps=1000,
        best_checkpoint_updates_enabled=False,
        min_best_checkpoint_timestep=None,
        include_numerical_emergency_stop=False,
        default_experiment_name_prefix="t",
    )
    monkeypatch.chdir(tmp_path)
    # Unknown flag → argparse exit
    code = main_cloud_script(spec, argv=["--not-a-real-flag-xyz"], repo_root=tmp_path)
    assert code != 0
