"""Re-run final test evaluation + PDF/HTML diagnostic reports without training.

Use when a cloud-final run finished training and saved checkpoints but failed
during post-training evaluation or report generation (e.g. missing imports).

This script only invokes :mod:`scripts.evaluate_ppo_test_100` as a subprocess
(read-only on checkpoints).

Example (Colab / Linux)::

    python scripts/recover_cloud_final_test_evaluation.py \\
        --experiment-dir /content/IDeA/outputs/ppo_experiments/cloud_final_1_5m_YYYYMMDD_HHMMSS

Default checkpoint search order under ``checkpoints/``:

1. ``final_model_step_1523712.zip`` (1.5M clean endpoint)
2. ``final_model.zip``
3. ``latest_model.zip``

Override with ``--model-path`` or ``--checkpoint-name``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EVAL_SCRIPT = _REPO_ROOT / "scripts" / "evaluate_ppo_test_100.py"


def _resolve_checkpoint(
    experiment_dir: Path,
    *,
    model_path: Optional[Path],
    checkpoint_name: Optional[str],
) -> Path:
    ck = Path(experiment_dir) / "checkpoints"
    if model_path is not None:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(f"--model-path does not exist: {p}")
        return p.resolve()
    if checkpoint_name is not None:
        p = ck / str(checkpoint_name)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p.resolve()
    for name in (
        "final_model_step_1523712.zip",
        "final_model.zip",
        "latest_model.zip",
    ):
        p = ck / name
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError(
        f"No checkpoint found under {ck}. Pass --model-path or --checkpoint-name."
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluation-only recovery: 100 test patient-days, PPO vs "
            "conservative baseline, full PDF + diagnostic HTML report. "
            "Does not train and does not modify checkpoints."
        )
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
        help="Step-14 experiment root (contains checkpoints/).",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="final_evaluation_1_5m",
        help=(
            "Subdirectory of experiment-dir for evaluation artefacts "
            "(default: final_evaluation_1_5m; use final_evaluation_3m for 3M runs)."
        ),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Explicit path to a PPO .zip (overrides checkpoint search).",
    )
    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default=None,
        help="Basename under checkpoints/, e.g. final_model_step_1523712.zip",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override passed through to evaluate_ppo_test_100.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    exp = Path(args.experiment_dir).resolve()
    if not exp.is_dir():
        raise SystemExit(f"experiment-dir is not a directory: {exp}")

    model = _resolve_checkpoint(
        exp,
        model_path=args.model_path,
        checkpoint_name=args.checkpoint_name,
    )
    out_dir = (exp / str(args.output_subdir)).resolve()

    cmd = [
        sys.executable,
        str(_EVAL_SCRIPT.resolve()),
        "--experiment-dir",
        str(exp),
        "--model-path",
        str(model),
        "--output-dir",
        str(out_dir),
        "--n-test-episodes",
        "100",
    ]
    if args.device is not None:
        cmd.extend(["--device", str(args.device)])

    print(
        "[RECOVER] Running evaluation-only pipeline (no training):\n"
        f"  experiment_dir={exp}\n"
        f"  model={model}\n"
        f"  output_dir={out_dir}\n"
        f"  command={' '.join(cmd)}\n",
        flush=True,
    )
    return int(subprocess.call(cmd))


if __name__ == "__main__":
    sys.exit(main())
