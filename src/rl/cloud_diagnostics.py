"""Shared diagnostics for Step-14 cloud-final training (1M/5M).

Tracks current phase, wall-clock time buckets, and formats failure metadata.
Not used in the hot PPO stepping path except via lightweight callback hooks.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

# Phases printed in logs and run_summary.json
PHASE_STARTUP = "startup"
PHASE_CONFIG_RESOLUTION = "config_resolution"
PHASE_ENV_CONSTRUCTION = "env_construction"
PHASE_MODEL_CREATION = "model_creation"
PHASE_TRAINING = "training"
PHASE_CHECKPOINTING = "checkpointing"
PHASE_VALIDATION = "validation"
PHASE_TENSORBOARD_LOGGING = "tensorboard_logging"
PHASE_FINAL_MODEL_SAVE = "final_model_save"
PHASE_FINAL_TEST_EVALUATION = "final_test_evaluation"
PHASE_PDF_REPORT_GENERATION = "pdf_report_generation"
PHASE_CLEANUP = "cleanup"


@dataclass
class CloudRunDiagnostics:
    """Mutable holder threaded through cloud_final_runner and SB3 callbacks."""

    phase: str = PHASE_STARTUP
    effective_total_timesteps: int = 0
    rollout_total_batch_size: int = 24576
    last_known_timesteps: int = 0
    # Wall-clock seconds accumulated inside callback hooks (approximate).
    checkpoint_seconds_total: float = 0.0
    validation_seconds_total: float = 0.0
    tensorboard_validation_seconds_total: float = 0.0
    # Set by runner around model.learn()
    training_wall_start: Optional[float] = None
    training_wall_end: Optional[float] = None

    def set_phase(self, phase: str) -> None:
        self.phase = str(phase)

    def note_timesteps(self, n: int) -> None:
        self.last_known_timesteps = int(n)

    def add_checkpoint_time(self, seconds: float) -> None:
        self.checkpoint_seconds_total += float(max(0.0, seconds))

    def add_validation_time(self, seconds: float) -> None:
        self.validation_seconds_total += float(max(0.0, seconds))

    def add_tensorboard_time(self, seconds: float) -> None:
        self.tensorboard_validation_seconds_total += float(max(0.0, seconds))

    def to_summary_dict(
        self,
        *,
        total_elapsed_seconds: float,
        completed_timesteps: int,
    ) -> Dict[str, Any]:
        others = (
            self.checkpoint_seconds_total
            + self.validation_seconds_total
            + self.tensorboard_validation_seconds_total
        )
        training_elapsed = max(0.0, float(total_elapsed_seconds) - others)
        eff_sps = (
            float(completed_timesteps) / float(total_elapsed_seconds)
            if total_elapsed_seconds > 0
            else None
        )
        train_sps = (
            float(completed_timesteps) / training_elapsed
            if training_elapsed > 0
            else None
        )
        return {
            "current_phase": self.phase,
            "checkpoint_elapsed_seconds_total": self.checkpoint_seconds_total,
            "validation_elapsed_seconds_total": self.validation_seconds_total,
            "tensorboard_elapsed_seconds_total": self.tensorboard_validation_seconds_total,
            "training_elapsed_seconds_approx": training_elapsed,
            "effective_steps_per_second_including_callbacks": eff_sps,
            "training_steps_per_second_excluding_validation": train_sps,
        }


def default_failure_traceback_path(experiment_root: Path) -> Path:
    return Path(experiment_root) / "logs" / "run_failure_traceback.txt"


def write_failure_traceback_file(
    experiment_root: Path,
    text: str,
    *,
    path: Optional[Path] = None,
) -> Path:
    """Atomically write traceback text under ``logs/``."""
    out = path if path is not None else default_failure_traceback_path(experiment_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out)
    return out


def collect_torch_device_probe(config_device: str) -> Dict[str, Any]:
    """Return CUDA/PyTorch probe for run_summary / startup banners."""
    out: Dict[str, Any] = {
        "config_device": str(config_device),
        "torch_cuda_available": False,
        "torch_cuda_device_count": 0,
        "torch_cuda_device_name_0": None,
    }
    try:
        import torch

        out["torch_cuda_available"] = bool(torch.cuda.is_available())
        out["torch_cuda_device_count"] = int(torch.cuda.device_count())
        if out["torch_cuda_device_count"] > 0:
            out["torch_cuda_device_name_0"] = str(torch.cuda.get_device_name(0))
    except Exception as exc:  # pragma: no cover - torch optional in dev
        out["torch_import_error"] = str(exc)
    return out


def cuda_cpu_mismatch_warning(probe: Dict[str, Any]) -> Optional[str]:
    """Return a warning line if CUDA is available but config requests CPU."""
    if not bool(probe.get("torch_cuda_available")):
        return None
    dev = str(probe.get("config_device") or "").lower()
    if dev == "cpu" or dev == "":
        return (
            "[WARN] CUDA is available but PPOConfig.training_device is "
            f"{probe.get('config_device')!r}; PPO policy may run on CPU."
        )
    return None


def cuda_cpu_mismatch_warning_dict(probe: Dict[str, Any]) -> Dict[str, Any]:
    """Merge-friendly dict for run_summary; empty if no mismatch."""
    msg = cuda_cpu_mismatch_warning(probe)
    if msg is None:
        return {}
    return {"cuda_cpu_mismatch_warning": msg}
