"""Step 16: regenerate plots + markdown report from saved evaluation artefacts.

This script does **not** run any rollouts. It re-reads the CSV / JSON
files written by ``scripts/evaluate_ppo_test_100.py`` and rebuilds:

- ``plots/*.png`` from ``per_step_test_rollouts.csv`` and
  ``per_episode_metrics.csv``;
- ``final_evaluation_summary.md`` from ``evaluation_metadata.json`` and
  ``aggregate_metrics.json``.

If ``aggregate_metrics.json`` is missing, the aggregate is recomputed
from ``per_episode_metrics.csv``.

Run as::

    python scripts/generate_final_evaluation_report.py \\
        --evaluation-dir final_evaluation/

Default behaviour: regenerate both plots and the markdown summary.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.final_evaluation import (  # noqa: E402
    DEFAULT_BASELINE_LABEL,
    DEFAULT_PPO_LABEL,
    compute_aggregate_deltas,
    compute_aggregate_metrics,
    resolve_evaluation_output_paths,
    save_aggregate_csv,
    save_aggregate_json,
)
from src.evaluation.diagnostic_report import (  # noqa: E402
    generate_diagnostic_evaluation_report,
)
from src.evaluation.final_report import (  # noqa: E402
    generate_all_plots,
    generate_markdown_summary,
    generate_pdf_report,
    load_aggregate_json,
    load_evaluation_metadata,
    load_per_episode_csv,
    load_per_step_csv,
)
from src.rl.ppo_config import default_ppo_config  # noqa: E402

logger = logging.getLogger("scripts.generate_final_evaluation_report")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate plots and the markdown summary from the artefacts "
            "saved by scripts/evaluate_ppo_test_100.py."
        )
    )
    parser.add_argument(
        "--evaluation-dir",
        type=str,
        required=True,
        help=(
            "Path to the saved final_evaluation directory containing "
            "per_step_test_rollouts.csv, per_episode_metrics.csv, "
            "aggregate_metrics.json, and evaluation_metadata.json."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        default=False,
        help="Skip plot regeneration (markdown only).",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        default=False,
        help="Skip markdown regeneration (plots only).",
    )
    parser.add_argument(
        "--no-diagnostic-report",
        action="store_true",
        default=False,
        help="Skip diagnostic HTML + supplementary CSV/PNG regeneration.",
    )
    parser.add_argument(
        "--recompute-aggregate",
        action="store_true",
        default=False,
        help=(
            "Recompute aggregate_metrics.json / .csv from "
            "per_episode_metrics.csv (overwrites existing)."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
    )
    return parser


def _maybe_recompute_aggregates(
    *,
    paths: Any,
    per_episode_rows: Sequence[Mapping[str, Any]],
    force_recompute: bool,
) -> Dict[str, Any]:
    """Load or recompute the aggregate payload."""
    if (not force_recompute) and paths.aggregate_json.is_file():
        try:
            return load_aggregate_json(paths.aggregate_json)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "could not parse %s (%s); recomputing aggregates.",
                paths.aggregate_json,
                exc,
            )
    by_controller: Dict[str, List[Mapping[str, Any]]] = {}
    for r in per_episode_rows:
        ctrl = str(r.get("controller") or "")
        by_controller.setdefault(ctrl, []).append(r)
    if not by_controller:
        raise ValueError(
            "per_episode_metrics.csv contains no rows; cannot regenerate "
            "aggregates."
        )
    aggregates_out: Dict[str, Dict[str, Any]] = {}
    for ctrl, rows in by_controller.items():
        aggregates_out[ctrl] = compute_aggregate_metrics(
            rows, controller=ctrl
        )

    ppo_agg = aggregates_out.get(DEFAULT_PPO_LABEL)
    base_agg = aggregates_out.get(DEFAULT_BASELINE_LABEL)
    deltas: Optional[Dict[str, Any]] = None
    if ppo_agg is not None and base_agg is not None:
        deltas = compute_aggregate_deltas(ppo_agg, base_agg)

    extra_agg: Dict[str, Dict[str, Any]] = {
        ctrl: agg
        for ctrl, agg in aggregates_out.items()
        if ctrl not in (DEFAULT_PPO_LABEL, DEFAULT_BASELINE_LABEL)
    }

    if ppo_agg is not None:
        save_aggregate_json(
            ppo_aggregate=ppo_agg,
            baseline_aggregate=base_agg,
            deltas=deltas,
            path=paths.aggregate_json,
            extra_aggregates=extra_agg if extra_agg else None,
        )
    save_aggregate_csv(
        aggregates=list(aggregates_out.values()),
        path=paths.aggregate_csv,
    )
    return load_aggregate_json(paths.aggregate_json)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    eval_dir = Path(args.evaluation_dir)
    if not eval_dir.is_dir():
        raise NotADirectoryError(
            f"--evaluation-dir does not exist or is not a directory: {eval_dir}"
        )
    paths = resolve_evaluation_output_paths(eval_dir)

    per_step_rows = load_per_step_csv(paths.per_step_csv)
    per_episode_rows = load_per_episode_csv(paths.per_episode_csv)
    metadata = (
        load_evaluation_metadata(paths.metadata_json)
        if paths.metadata_json.is_file()
        else {
            "model_path": "(unknown -- evaluation_metadata.json missing)",
            "model_source": "(unknown)",
        }
    )

    aggregate_payload = _maybe_recompute_aggregates(
        paths=paths,
        per_episode_rows=per_episode_rows,
        force_recompute=bool(args.recompute_aggregate),
    )

    plot_result = None
    if not args.no_plots:
        plot_result = generate_all_plots(
            per_step_rows=per_step_rows,
            per_episode_rows=per_episode_rows,
            plots_dir=paths.plots_dir,
        )
        print(
            f"[REPORT] plots saved: {len(plot_result.saved)}, "
            f"skipped: {len(plot_result.skipped)} -> {paths.plots_dir}",
            flush=True,
        )

    if not args.no_diagnostic_report:
        cfg = default_ppo_config()
        print("[REPORT] diagnostic evaluation artefacts ...", flush=True)
        diag = generate_diagnostic_evaluation_report(
            output_dir=paths.output_dir,
            per_step_rows=per_step_rows,
            per_episode_rows=per_episode_rows,
            aggregate_payload=aggregate_payload,
            metadata=metadata,
            patients_json_path=Path(cfg.paths.test_patients_path),
            meal_days_json_path=Path(cfg.paths.test_meal_day_schedule_path),
        )
        print(f"[REPORT] diagnostic HTML: {diag.html_path}", flush=True)
        for w in diag.warnings[:20]:
            logger.warning("diagnostic: %s", w)

    if not args.no_report:
        out = generate_markdown_summary(
            metadata=metadata,
            aggregate_payload=aggregate_payload,
            per_episode_rows=per_episode_rows,
            plot_result=plot_result,
            output_path=paths.summary_md,
            per_step_rows=per_step_rows,
            patients_json_path=Path(cfg.paths.test_patients_path),
            meal_days_json_path=Path(cfg.paths.test_meal_day_schedule_path),
        )
        print(f"[REPORT] markdown summary: {out}", flush=True)

        pairing_summary = {
            "n_unique_patients": 50,
            "n_pairs": 100,
            "pairs_json_path": (
                str(paths.pairs_json)
                if paths.pairs_json.is_file()
                else "(final_test_100_pairs.json not found)"
            ),
            "run_type_label": "regenerated from disk",
        }
        artefact_paths = {
            "per_step_csv": str(paths.per_step_csv),
            "per_episode_csv": str(paths.per_episode_csv),
            "aggregate_json": str(paths.aggregate_json),
            "aggregate_csv": str(paths.aggregate_csv),
            "metadata_json": str(paths.metadata_json),
            "summary_md": str(paths.summary_md),
            "pairs_json": str(paths.pairs_json),
            "plots_dir": str(paths.plots_dir),
        }
        pdf_out = generate_pdf_report(
            metadata=metadata,
            aggregate_payload=aggregate_payload,
            per_episode_rows=per_episode_rows,
            plot_result=plot_result,
            pairing_summary=pairing_summary,
            output_path=paths.pdf_report,
            artefact_paths=artefact_paths,
            per_step_rows=per_step_rows,
            patients_json_path=Path(cfg.paths.test_patients_path),
            meal_days_json_path=Path(cfg.paths.test_meal_day_schedule_path),
        )
        print(f"[REPORT] PDF report: {pdf_out}", flush=True)

    print(
        f"[REPORT COMPLETE] outputs in {paths.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
