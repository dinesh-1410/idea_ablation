"""Step 16: final-evaluation report generation (plots + markdown).

This module is the *report layer* that turns the artefacts written by
:mod:`src.evaluation.final_evaluation` into:

- a folder of matplotlib plots (PNG), and
- a concise ``final_evaluation_summary.md`` markdown report.

It is deliberately decoupled from the simulator -- it operates on the
already-saved per-step / per-episode / aggregate dicts, so the
companion ``scripts/generate_final_evaluation_report.py`` can
regenerate plots / the markdown report from disk without rerunning the
test rollouts.

Plot robustness
---------------
Every plot helper catches missing-column / empty-data cases and:

- prints a warning,
- records a warning in the returned :class:`PlotGenerationResult`,
- continues generating other plots.

This matches the spec: a single missing optional plot must not cause
the final evaluation to fail.
"""
from __future__ import annotations

import csv
import html
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import matplotlib

# Headless backend; the report runs on Colab / cloud workstations without
# a display attached.
matplotlib.use("Agg", force=False)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.final_evaluation import (
    DEFAULT_BASELINE_LABEL,
    DEFAULT_PPO_LABEL,
    PARTITION_TOLERANCE_PERCENT,
    compute_aggregate_deltas,
    compute_aggregate_metrics,
)

__all__ = [
    "PDF_REPORT_FILENAME",
    "PlotGenerationResult",
    "PLOT_FILENAMES",
    "generate_all_plots",
    "generate_markdown_summary",
    "generate_pdf_report",
    "load_per_step_csv",
    "load_per_episode_csv",
    "load_aggregate_json",
    "load_evaluation_metadata",
]

logger = logging.getLogger(__name__)

PDF_REPORT_FILENAME: str = "final_evaluation_report.pdf"
"""Headline human-readable PDF artefact alongside ``PLOT_FILENAMES``."""

PLOT_FILENAMES: Dict[str, str] = {
    "glucose_traces": "glucose_traces_representative_episodes.png",
    "tir_comparison": "tir_comparison.png",
    "tbr_tar_comparison": "tbr_tar_comparison.png",
    "episode_reward_distribution": "episode_reward_distribution.png",
    "mean_glucose_distribution": "mean_glucose_distribution.png",
    "insulin_total_distribution": "insulin_total_distribution.png",
    "shield_intervention_distribution": "shield_intervention_distribution.png",
    "ppo_vs_baseline_scatter_TIR": "ppo_vs_baseline_scatter_TIR.png",
    "ppo_vs_baseline_scatter_reward": "ppo_vs_baseline_scatter_reward.png",
}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _coerce_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return fv


def _coerce_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _coerce_bool(val: Any) -> bool:
    if val is None or val == "":
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "y")
    return bool(val)


def _filter_finite(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for v in values:
        f = _coerce_float(v)
        if f is not None:
            out.append(f)
    return out


def _split_by_controller(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Mapping[str, Any]]]:
    out: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        key = str(r.get("controller") or "")
        out.setdefault(key, []).append(r)
    return out


# -----------------------------------------------------------------------------
# I/O helpers (so the standalone report script can read CSV/JSON only)
# -----------------------------------------------------------------------------


def load_per_step_csv(path: Union[str, Path]) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"per-step CSV not found at {p}")
    with p.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_per_episode_csv(path: Union[str, Path]) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"per-episode CSV not found at {p}")
    with p.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_aggregate_json(path: Union[str, Path]) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"aggregate metrics JSON not found at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_evaluation_metadata(path: Union[str, Path]) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"evaluation metadata JSON not found at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


# -----------------------------------------------------------------------------
# Plot generation result
# -----------------------------------------------------------------------------


@dataclass
class PlotGenerationResult:
    """Result of :func:`generate_all_plots`."""

    plots_dir: Path
    saved: Dict[str, Path] = field(default_factory=dict)
    skipped: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def record_saved(self, key: str, path: Path) -> None:
        self.saved[key] = Path(path)

    def record_skipped(self, key: str, reason: str) -> None:
        self.skipped[key] = str(reason)
        self.warnings.append(f"[plot:{key}] skipped: {reason}")
        logger.warning("final_report: skipped plot %s: %s", key, reason)


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------


def _safe_savefig(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _hist_panel(
    ax: Any,
    *,
    values_by_controller: Dict[str, List[float]],
    title: str,
    xlabel: str,
    ylabel: str = "Episode count",
    bins: int = 20,
) -> None:
    cmap = {DEFAULT_PPO_LABEL: "#1f77b4", DEFAULT_BASELINE_LABEL: "#d62728"}
    for label, values in values_by_controller.items():
        if not values:
            continue
        ax.hist(
            values,
            bins=int(bins),
            alpha=0.6,
            label=str(label),
            color=cmap.get(label),
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)


def _representative_episode_indices(
    episode_rows: Sequence[Mapping[str, Any]],
    *,
    n_each: int = 1,
) -> Dict[str, List[int]]:
    """Return ``{best, median, worst}`` episode indices by TIR_70_180_pct.

    Uses NaN-aware ranking so failed episodes (TIR=NaN) are dropped from
    candidates (they are not useful as "representative" trajectories).
    """
    candidates: List[Tuple[int, float]] = []
    for r in episode_rows:
        idx = _coerce_int(r.get("episode_index"))
        tir = _coerce_float(r.get("TIR_70_180_pct"))
        if idx is None or tir is None:
            continue
        candidates.append((int(idx), float(tir)))
    if not candidates:
        return {"best": [], "median": [], "worst": []}
    candidates.sort(key=lambda x: x[1])
    n = len(candidates)
    return {
        "worst": [candidates[i][0] for i in range(min(n_each, n))],
        "best": [candidates[-(i + 1)][0] for i in range(min(n_each, n))],
        "median": [candidates[n // 2][0]] if n_each >= 1 else [],
    }


def _glucose_trace_for_episode(
    per_step_rows: Sequence[Mapping[str, Any]],
    *,
    controller: str,
    episode_index: int,
) -> Tuple[List[float], List[float], Optional[str], Optional[str]]:
    times: List[float] = []
    values: List[float] = []
    patient_id: Optional[str] = None
    day_id: Optional[str] = None
    for r in per_step_rows:
        if str(r.get("controller")) != controller:
            continue
        if _coerce_int(r.get("episode_index")) != episode_index:
            continue
        t = _coerce_float(r.get("time_min"))
        g = _coerce_float(r.get("glucose"))
        if t is None or g is None:
            continue
        times.append(float(t) / 60.0)  # convert minutes to hours
        values.append(float(g))
        if patient_id is None and r.get("patient_id"):
            patient_id = str(r.get("patient_id"))
        if day_id is None and r.get("day_id"):
            day_id = str(r.get("day_id"))
    return times, values, patient_id, day_id


# -----------------------------------------------------------------------------
# Individual plots
# -----------------------------------------------------------------------------


def _plot_glucose_traces(
    *,
    per_step_rows: Sequence[Mapping[str, Any]],
    per_episode_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    result: PlotGenerationResult,
) -> None:
    by_controller = _split_by_controller(per_episode_rows)
    ppo_rows = by_controller.get(DEFAULT_PPO_LABEL, [])
    baseline_rows = by_controller.get(DEFAULT_BASELINE_LABEL, [])
    if not ppo_rows:
        result.record_skipped(
            "glucose_traces",
            f"no episodes labelled '{DEFAULT_PPO_LABEL}' in per_episode_rows.",
        )
        return
    reps = _representative_episode_indices(ppo_rows, n_each=1)
    if not any(reps.values()):
        result.record_skipped(
            "glucose_traces",
            "no per-episode TIR_70_180_pct values available to pick "
            "representative episodes.",
        )
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    panels = [
        ("best", "Best PPO TIR"),
        ("median", "Median PPO TIR"),
        ("worst", "Worst PPO TIR"),
    ]
    plotted_any = False
    for ax, (key, label) in zip(axes, panels):
        idx_list = reps.get(key) or []
        if not idx_list:
            ax.set_title(f"{label}: missing")
            ax.grid(True, alpha=0.3)
            continue
        ep_idx = int(idx_list[0])
        ppo_t, ppo_g, pid, did = _glucose_trace_for_episode(
            per_step_rows,
            controller=DEFAULT_PPO_LABEL,
            episode_index=ep_idx,
        )
        if ppo_t and ppo_g:
            ax.plot(ppo_t, ppo_g, color="#1f77b4", lw=1.5, label="PPO")
            plotted_any = True
        if baseline_rows:
            base_t, base_g, _, _ = _glucose_trace_for_episode(
                per_step_rows,
                controller=DEFAULT_BASELINE_LABEL,
                episode_index=ep_idx,
            )
            if base_t and base_g:
                ax.plot(
                    base_t,
                    base_g,
                    color="#d62728",
                    lw=1.0,
                    alpha=0.8,
                    label="Baseline [0.8, 0.0]",
                )
        for thr, color in ((70.0, "#888"), (180.0, "#888"), (250.0, "#bbb")):
            ax.axhline(thr, color=color, ls="--", lw=0.8)
        title_extra = (
            f" ({pid}/{did})" if pid and did else ""
        )
        ax.set_title(f"{label} — episode {ep_idx}{title_extra}")
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Glucose (mg/dL)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    if not plotted_any:
        plt.close(fig)
        result.record_skipped(
            "glucose_traces",
            "PPO per-step glucose traces are empty for representative episodes.",
        )
        return
    fig.suptitle("Representative PPO test-day glucose trajectories", y=1.02)
    _safe_savefig(fig, output_path)
    result.record_saved("glucose_traces", output_path)


def _plot_tir_comparison(
    *,
    per_episode_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    result: PlotGenerationResult,
) -> None:
    by_controller = _split_by_controller(per_episode_rows)
    if not by_controller:
        result.record_skipped(
            "tir_comparison", "per_episode_rows is empty."
        )
        return
    metrics = ("TIR_70_180_pct", "TIR_70_250_pct")
    labels = ("TIR 70–180", "TIR 70–250")
    series: Dict[str, List[float]] = {}
    for ctrl, rows in by_controller.items():
        means = []
        for m in metrics:
            vals = _filter_finite(r.get(m) for r in rows)
            means.append(float(np.mean(vals)) if vals else float("nan"))
        series[ctrl] = means
    if not series:
        result.record_skipped(
            "tir_comparison", "no controllers found for TIR comparison."
        )
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.35
    x = np.arange(len(labels))
    for i, (ctrl, means) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width,
            label=str(ctrl),
        )
        for xi, mi in zip(x + offset, means):
            if math.isfinite(float(mi)):
                ax.text(
                    xi, mi + 0.5, f"{mi:.2f}",
                    ha="center", va="bottom", fontsize=8,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean (%)")
    ax.set_title("Mean Time-In-Range across the 100 test patient-days")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="best")
    _safe_savefig(fig, output_path)
    result.record_saved("tir_comparison", output_path)


def _plot_tbr_tar_comparison(
    *,
    per_episode_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    result: PlotGenerationResult,
) -> None:
    by_controller = _split_by_controller(per_episode_rows)
    metrics = (
        "TBR_below_70_pct",
        "TBR_below_54_pct",
        "TAR_above_180_pct",
        "TAR_above_250_pct",
    )
    labels = ("TBR <70", "TBR <54", "TAR >180", "TAR >250")
    series: Dict[str, List[float]] = {}
    for ctrl, rows in by_controller.items():
        means = []
        for m in metrics:
            vals = _filter_finite(r.get(m) for r in rows)
            means.append(float(np.mean(vals)) if vals else float("nan"))
        series[ctrl] = means
    if not series:
        result.record_skipped(
            "tbr_tar_comparison", "per_episode_rows is empty."
        )
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.35
    x = np.arange(len(labels))
    for i, (ctrl, means) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2.0) * width
        ax.bar(x + offset, means, width, label=str(ctrl))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean (%)")
    ax.set_title("Mean Time-Below / Time-Above-Range")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="best")
    _safe_savefig(fig, output_path)
    result.record_saved("tbr_tar_comparison", output_path)


def _plot_distribution(
    *,
    per_episode_rows: Sequence[Mapping[str, Any]],
    metric_key: str,
    title: str,
    xlabel: str,
    output_path: Path,
    result_key: str,
    result: PlotGenerationResult,
    bins: int = 20,
) -> None:
    by_controller = _split_by_controller(per_episode_rows)
    values_by_controller: Dict[str, List[float]] = {}
    for ctrl, rows in by_controller.items():
        values_by_controller[ctrl] = _filter_finite(
            r.get(metric_key) for r in rows
        )
    if not any(values_by_controller.values()):
        result.record_skipped(
            result_key,
            f"no finite values for column {metric_key!r}.",
        )
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _hist_panel(
        ax,
        values_by_controller=values_by_controller,
        title=title,
        xlabel=xlabel,
        bins=bins,
    )
    _safe_savefig(fig, output_path)
    result.record_saved(result_key, output_path)


def _plot_paired_scatter(
    *,
    per_episode_rows: Sequence[Mapping[str, Any]],
    metric_key: str,
    title: str,
    axis_label: str,
    output_path: Path,
    result_key: str,
    result: PlotGenerationResult,
) -> None:
    by_controller = _split_by_controller(per_episode_rows)
    ppo_rows = by_controller.get(DEFAULT_PPO_LABEL, [])
    base_rows = by_controller.get(DEFAULT_BASELINE_LABEL, [])
    if not ppo_rows or not base_rows:
        result.record_skipped(
            result_key,
            f"need both '{DEFAULT_PPO_LABEL}' and '{DEFAULT_BASELINE_LABEL}' "
            "controllers in per_episode_rows.",
        )
        return
    ppo_by_idx = {
        _coerce_int(r.get("episode_index")): _coerce_float(r.get(metric_key))
        for r in ppo_rows
    }
    base_by_idx = {
        _coerce_int(r.get("episode_index")): _coerce_float(r.get(metric_key))
        for r in base_rows
    }
    xs: List[float] = []
    ys: List[float] = []
    for idx, ppo_v in ppo_by_idx.items():
        if idx is None or ppo_v is None:
            continue
        base_v = base_by_idx.get(idx)
        if base_v is None:
            continue
        xs.append(float(base_v))
        ys.append(float(ppo_v))
    if not xs:
        result.record_skipped(
            result_key,
            f"no paired finite values for column {metric_key!r}.",
        )
        return
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(xs, ys, s=22, alpha=0.7, color="#1f77b4")
    lo = min(min(xs), min(ys))
    hi = max(max(xs), max(ys))
    pad = (hi - lo) * 0.05 if hi > lo else 1.0
    ref = np.array([lo - pad, hi + pad])
    ax.plot(ref, ref, color="#888", ls="--", lw=1.0, label="y = x")
    ax.set_xlabel(f"Baseline {axis_label}")
    ax.set_ylabel(f"PPO {axis_label}")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _safe_savefig(fig, output_path)
    result.record_saved(result_key, output_path)


# -----------------------------------------------------------------------------
# Public plot driver
# -----------------------------------------------------------------------------


def generate_all_plots(
    *,
    per_step_rows: Sequence[Mapping[str, Any]],
    per_episode_rows: Sequence[Mapping[str, Any]],
    plots_dir: Union[str, Path],
) -> PlotGenerationResult:
    """Generate every plot named in :data:`PLOT_FILENAMES`.

    Robust to missing per-step / per-episode columns: each plot helper
    catches its own failure modes and records a warning rather than
    raising, so a partial set of plots is preferable to aborting the
    whole report.
    """
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = PlotGenerationResult(plots_dir=out_dir)

    plot_calls: List[Tuple[str, callable]] = [  # type: ignore[type-arg]
        (
            "glucose_traces",
            lambda: _plot_glucose_traces(
                per_step_rows=per_step_rows,
                per_episode_rows=per_episode_rows,
                output_path=out_dir / PLOT_FILENAMES["glucose_traces"],
                result=result,
            ),
        ),
        (
            "tir_comparison",
            lambda: _plot_tir_comparison(
                per_episode_rows=per_episode_rows,
                output_path=out_dir / PLOT_FILENAMES["tir_comparison"],
                result=result,
            ),
        ),
        (
            "tbr_tar_comparison",
            lambda: _plot_tbr_tar_comparison(
                per_episode_rows=per_episode_rows,
                output_path=out_dir / PLOT_FILENAMES["tbr_tar_comparison"],
                result=result,
            ),
        ),
        (
            "episode_reward_distribution",
            lambda: _plot_distribution(
                per_episode_rows=per_episode_rows,
                metric_key="total_reward",
                title="Episode reward distribution",
                xlabel="Episode total reward",
                output_path=out_dir
                / PLOT_FILENAMES["episode_reward_distribution"],
                result_key="episode_reward_distribution",
                result=result,
            ),
        ),
        (
            "mean_glucose_distribution",
            lambda: _plot_distribution(
                per_episode_rows=per_episode_rows,
                metric_key="mean_glucose",
                title="Mean glucose per episode",
                xlabel="Mean glucose (mg/dL)",
                output_path=out_dir
                / PLOT_FILENAMES["mean_glucose_distribution"],
                result_key="mean_glucose_distribution",
                result=result,
            ),
        ),
        (
            "insulin_total_distribution",
            lambda: _plot_distribution(
                per_episode_rows=per_episode_rows,
                metric_key="total_daily_insulin",
                title="Total daily insulin per episode",
                xlabel="Total daily insulin (U)",
                output_path=out_dir
                / PLOT_FILENAMES["insulin_total_distribution"],
                result_key="insulin_total_distribution",
                result=result,
            ),
        ),
        (
            "shield_intervention_distribution",
            lambda: _plot_distribution(
                per_episode_rows=per_episode_rows,
                metric_key="shield_intervention_rate",
                title="Shield intervention rate per episode",
                xlabel="Fraction of steps with shield intervention",
                output_path=out_dir
                / PLOT_FILENAMES["shield_intervention_distribution"],
                result_key="shield_intervention_distribution",
                result=result,
            ),
        ),
        (
            "ppo_vs_baseline_scatter_TIR",
            lambda: _plot_paired_scatter(
                per_episode_rows=per_episode_rows,
                metric_key="TIR_70_180_pct",
                title="PPO vs baseline TIR 70–180 (per patient-day)",
                axis_label="TIR 70–180 (%)",
                output_path=out_dir
                / PLOT_FILENAMES["ppo_vs_baseline_scatter_TIR"],
                result_key="ppo_vs_baseline_scatter_TIR",
                result=result,
            ),
        ),
        (
            "ppo_vs_baseline_scatter_reward",
            lambda: _plot_paired_scatter(
                per_episode_rows=per_episode_rows,
                metric_key="total_reward",
                title="PPO vs baseline episode reward (per patient-day)",
                axis_label="Episode reward",
                output_path=out_dir
                / PLOT_FILENAMES["ppo_vs_baseline_scatter_reward"],
                result_key="ppo_vs_baseline_scatter_reward",
                result=result,
            ),
        ),
    ]
    for key, fn in plot_calls:
        try:
            fn()
        except Exception as exc:  # pragma: no cover - defensive
            result.record_skipped(key, f"{type(exc).__name__}: {exc}")
            logger.exception("final_report: plot %s failed", key)
    return result


# -----------------------------------------------------------------------------
# Markdown report
# -----------------------------------------------------------------------------


def _fmt_pct(value: Any, *, decimals: int = 2) -> str:
    v = _coerce_float(value)
    return "n/a" if v is None else f"{v:.{decimals}f}%"


def _fmt(value: Any, *, decimals: int = 2) -> str:
    v = _coerce_float(value)
    return "n/a" if v is None else f"{v:.{decimals}f}"


def _md_table(
    rows: Sequence[Sequence[Any]], *, header: Sequence[str]
) -> str:
    lines: List[str] = []
    lines.append("| " + " | ".join(str(h) for h in header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in rows:
        lines.append(
            "| " + " | ".join(str(c) if c is not None else "" for c in row) + " |"
        )
    return "\n".join(lines)


def _aggregate_lookup(
    aggregate_payload: Mapping[str, Any], controller: str
) -> Mapping[str, Any]:
    controllers = aggregate_payload.get("controllers")
    if isinstance(controllers, Mapping):
        agg = controllers.get(controller)
        if isinstance(agg, Mapping):
            return agg
    return {}


def generate_markdown_summary(
    *,
    metadata: Mapping[str, Any],
    aggregate_payload: Mapping[str, Any],
    per_episode_rows: Sequence[Mapping[str, Any]],
    plot_result: Optional[PlotGenerationResult],
    output_path: Union[str, Path],
    ppo_label: str = DEFAULT_PPO_LABEL,
    baseline_label: str = DEFAULT_BASELINE_LABEL,
    per_step_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    patients_json_path: Optional[Path] = None,
    meal_days_json_path: Optional[Path] = None,
) -> Path:
    """Render ``final_evaluation_summary.md`` from already-computed data."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ppo_agg = _aggregate_lookup(aggregate_payload, ppo_label)
    base_agg = _aggregate_lookup(aggregate_payload, baseline_label)
    deltas = aggregate_payload.get("ppo_minus_baseline") or {}
    if not deltas and ppo_agg and base_agg:
        deltas = compute_aggregate_deltas(ppo_agg, base_agg)

    lines: List[str] = []
    lines.append(
        "# Final Test-Set Evaluation of Safety-Shielded Frame-Stacked PPO Insulin Controller"
    )
    lines.append("")

    # Section B: model details.
    lines.append("## Model evaluated")
    lines.append("")
    lines.append(f"- model path: `{metadata.get('model_path')}`")
    lines.append(f"- checkpoint source: `{metadata.get('model_source')}`")
    val_score = metadata.get("best_validation_score")
    val_ts = metadata.get("validation_checkpoint_timestep")
    lines.append(
        "- validation score (if available): "
        f"{'n/a' if val_score is None else f'{float(val_score):.4f}'}"
    )
    lines.append(
        "- validation checkpoint timestep (if available): "
        f"{'n/a' if val_ts is None else f'{int(val_ts):,}'}"
    )
    lines.append(f"- generated at (UTC): `{metadata.get('generated_at_utc')}`")
    git = metadata.get("git_commit_hash")
    if git:
        lines.append(f"- git commit hash: `{git}`")
    lines.append("")

    # Section C: protocol.
    lines.append("## Evaluation protocol")
    lines.append("")
    lines.append("- test split only (no train / validation rollouts)")
    n_test = metadata.get("n_test_episodes")
    lines.append(
        f"- {n_test if n_test is not None else 'n/a'} deterministic test patient-days"
    )
    lines.append(
        "- deterministic PPO actions: "
        f"{bool(metadata.get('deterministic_policy', True))}"
    )
    lines.append(
        f"- safety shield enabled: {bool(metadata.get('safety_shield_enabled', True))}"
    )
    lines.append(f"- frame stack: {metadata.get('frame_stack_length')}")
    lines.append(f"- observation dimension: {metadata.get('stacked_obs_dim')}")
    bounds = metadata.get("action_bounds") or {}
    lines.append(
        "- action space:"
    )
    lines.append(
        "  - basal multiplier "
        f"[{bounds.get('basal_multiplier_low', 0.0):.2f}, "
        f"{bounds.get('basal_multiplier_high', 1.5):.2f}]"
    )
    lines.append(
        "  - micro-bolus [0.0, "
        f"{bounds.get('micro_bolus_high', 0.20):.2f}] U / 5 min"
    )
    lines.append(
        f"- conservative baseline action: [0.8, 0.0]"
    )
    lines.append("")

    # Section D: aggregate results table.
    lines.append("## Aggregate results")
    lines.append("")
    headline_rows: List[List[Any]] = [
        ["Mean episode reward", _fmt(ppo_agg.get("mean_episode_reward")), _fmt(base_agg.get("mean_episode_reward"))],
        ["TIR 70–180 (%)", _fmt_pct(ppo_agg.get("mean_TIR_70_180")), _fmt_pct(base_agg.get("mean_TIR_70_180"))],
        ["TIR 70–250 (%)", _fmt_pct(ppo_agg.get("mean_TIR_70_250")), _fmt_pct(base_agg.get("mean_TIR_70_250"))],
        ["TBR <70 (%)", _fmt_pct(ppo_agg.get("mean_TBR_below_70")), _fmt_pct(base_agg.get("mean_TBR_below_70"))],
        ["TBR <54 (%)", _fmt_pct(ppo_agg.get("mean_TBR_below_54")), _fmt_pct(base_agg.get("mean_TBR_below_54"))],
        ["TAR >180 (%)", _fmt_pct(ppo_agg.get("mean_TAR_above_180")), _fmt_pct(base_agg.get("mean_TAR_above_180"))],
        ["TAR >250 (%)", _fmt_pct(ppo_agg.get("mean_TAR_above_250")), _fmt_pct(base_agg.get("mean_TAR_above_250"))],
        ["Mean glucose (mg/dL)", _fmt(ppo_agg.get("mean_glucose"), decimals=1), _fmt(base_agg.get("mean_glucose"), decimals=1)],
        ["Glucose CV (%)", _fmt_pct(ppo_agg.get("mean_glucose_cv")), _fmt_pct(base_agg.get("mean_glucose_cv"))],
        ["Total daily insulin (U)", _fmt(ppo_agg.get("mean_total_daily_insulin")), _fmt(base_agg.get("mean_total_daily_insulin"))],
        ["Shield intervention rate", _fmt(ppo_agg.get("mean_shield_intervention_rate"), decimals=4), _fmt(base_agg.get("mean_shield_intervention_rate"), decimals=4)],
        ["Failure rate (%)", _fmt_pct(ppo_agg.get("failure_rate_percent")), _fmt_pct(base_agg.get("failure_rate_percent"))],
    ]
    lines.append(_md_table(
        headline_rows,
        header=("Metric", f"PPO ({ppo_label})", f"Baseline ({baseline_label})"),
    ))
    lines.append("")

    # Section E: PPO minus baseline deltas.
    lines.append("## PPO minus baseline deltas")
    lines.append("")
    delta_rows: List[List[Any]] = [
        ["Δ TIR 70–180 (%)", _fmt(deltas.get("delta_mean_TIR_70_180"))],
        ["Δ TIR 70–250 (%)", _fmt(deltas.get("delta_mean_TIR_70_250"))],
        ["Δ TBR <70 (%)", _fmt(deltas.get("delta_mean_TBR_below_70"))],
        ["Δ TBR <54 (%)", _fmt(deltas.get("delta_mean_TBR_below_54"))],
        ["Δ TAR >180 (%)", _fmt(deltas.get("delta_mean_TAR_above_180"))],
        ["Δ TAR >250 (%)", _fmt(deltas.get("delta_mean_TAR_above_250"))],
        ["Δ mean glucose (mg/dL)", _fmt(deltas.get("delta_mean_glucose"), decimals=1)],
        ["Δ failure rate (%)", _fmt(deltas.get("delta_failure_rate_percent"))],
        ["Δ total daily insulin (U)", _fmt(deltas.get("delta_mean_total_daily_insulin"))],
        ["Δ shield intervention rate", _fmt(deltas.get("delta_mean_shield_intervention_rate"), decimals=4)],
        ["Δ mean episode reward", _fmt(deltas.get("delta_mean_episode_reward"))],
    ]
    lines.append(_md_table(delta_rows, header=("Metric", "PPO − Baseline")))
    lines.append("")

    # Section F: safety summary.
    lines.append("## Safety summary")
    lines.append("")
    safety_rows: List[List[Any]] = [
        ["Severe hypo episodes (TBR<54 step-count, sum)", str(int(ppo_agg.get("total_severe_hypo_events", 0))), str(int(base_agg.get("total_severe_hypo_events", 0)))],
        ["Hypo episodes (TBR<70 step-count, sum)", str(int(ppo_agg.get("total_hypo_events", 0))), str(int(base_agg.get("total_hypo_events", 0)))],
        ["Hyper >250 episodes (step-count, sum)", str(int(ppo_agg.get("total_hyper_250_events", 0))), str(int(base_agg.get("total_hyper_250_events", 0)))],
        ["Total shield interventions", str(int(ppo_agg.get("total_shield_interventions", 0))), str(int(base_agg.get("total_shield_interventions", 0)))],
        ["Mean shield intervention rate", _fmt(ppo_agg.get("mean_shield_intervention_rate"), decimals=4), _fmt(base_agg.get("mean_shield_intervention_rate"), decimals=4)],
        ["Abnormal failure count", str(int(ppo_agg.get("abnormal_failure_count", 0))), str(int(base_agg.get("abnormal_failure_count", 0)))],
    ]
    lines.append(_md_table(
        safety_rows,
        header=("Safety metric", f"PPO ({ppo_label})", f"Baseline ({baseline_label})"),
    ))
    termination_counts = _termination_reason_counts(per_episode_rows)
    if termination_counts:
        lines.append("")
        lines.append("Termination reasons across all episodes:")
        lines.append("")
        rows = []
        for ctrl, counts in sorted(termination_counts.items()):
            for reason, count in sorted(
                counts.items(), key=lambda x: -x[1]
            ):
                rows.append([ctrl, reason, str(int(count))])
        lines.append(
            _md_table(rows, header=("Controller", "Reason", "Count"))
        )
    lines.append("")

    if per_step_rows is not None:
        from src.evaluation.diagnostic_report import (
            append_diagnostic_sections_to_markdown,
            build_diagnostic_tabular_bundle,
        )

        diag_bundle = build_diagnostic_tabular_bundle(
            per_step_rows=per_step_rows,
            per_episode_rows=per_episode_rows,
            aggregate_payload=aggregate_payload,
            ppo_label=ppo_label,
            baseline_label=baseline_label,
            patients_json_path=patients_json_path,
            meal_days_json_path=meal_days_json_path,
        )
        append_diagnostic_sections_to_markdown(
            lines,
            md_table=_md_table,
            bundle=diag_bundle,
        )
        for w in diag_bundle.warnings[:25]:
            logger.warning("diagnostic (markdown embed): %s", w)

    # Section G: interpretation note.
    lines.append("## Interpretation note")
    lines.append("")
    lines.append(
        "The PPO controller was evaluated only after model selection on the "
        "validation set. The test set was not used for training or "
        "checkpoint selection. Aggregate results above describe in-silico "
        "Hovorka virtual-patient performance under a fixed safety shield "
        "and are not a clinical claim."
    )
    lines.append("")

    # Plot inventory.
    if plot_result is not None or per_step_rows is not None:
        lines.append("## Plot inventory")
        lines.append("")
        if plot_result is not None and plot_result.saved:
            lines.append("Saved plots:")
            lines.append("")
            for key, path in sorted(plot_result.saved.items()):
                rel = Path(path).name
                lines.append(f"- `{key}`: ![{key}](plots/{rel})")
            lines.append("")
        if plot_result is not None and plot_result.skipped:
            lines.append("Skipped plots:")
            lines.append("")
            for key, reason in sorted(plot_result.skipped.items()):
                lines.append(f"- `{key}`: {reason}")
            lines.append("")
        if per_step_rows is not None:
            diag_dir = out.parent / "plots"
            if diag_dir.is_dir():
                diag_pngs = sorted(diag_dir.glob("diag_*.png"))
                if diag_pngs:
                    lines.append("Diagnostic figures (`diag_*.png`):")
                    lines.append("")
                    for pth in diag_pngs:
                        lines.append(
                            f"- `{pth.name}`: ![{pth.stem}](plots/{pth.name})"
                        )
                    lines.append("")

    lines.append(
        "Generated at "
        f"{datetime.now(timezone.utc).isoformat()} (UTC).\n"
    )

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _termination_reason_counts(
    per_episode_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for r in per_episode_rows:
        ctrl = str(r.get("controller") or "")
        reason = str(r.get("termination_reason") or "(unknown)")
        out.setdefault(ctrl, {})
        out[ctrl][reason] = out[ctrl].get(reason, 0) + 1
    return out


# -----------------------------------------------------------------------------
# PDF report (ReportLab)
# -----------------------------------------------------------------------------


def _pdf_fmt_pct(val: Any, *, nan: str = "n/a") -> str:
    v = _coerce_float(val)
    if v is None:
        return nan
    return f"{v:.2f}%"


def _pdf_fmt_float(val: Any, decimals: int = 2, *, nan: str = "n/a") -> str:
    v = _coerce_float(val)
    if v is None:
        return nan
    return f"{v:.{decimals}f}"


def _document_usable_content_size_pt(doc: Any, pagesize_tuple: Tuple[float, float]) -> Tuple[float, float]:
    """Return (width_pt, height_pt) for the Platypus frame (usable area)."""
    pw, ph = pagesize_tuple
    lm = float(getattr(doc, "leftMargin", 72.0))
    rm = float(getattr(doc, "rightMargin", 72.0))
    tm = float(getattr(doc, "topMargin", 72.0))
    bm = float(getattr(doc, "bottomMargin", 72.0))
    return float(pw - lm - rm), float(ph - tm - bm)


def _image_pixel_dimensions(path: Union[str, Path]) -> Optional[Tuple[int, int]]:
    """Read PNG/other raster size; return ``None`` if unavailable."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        from PIL import Image as PILImage  # type: ignore[import-untyped]

        with PILImage.open(p) as im:
            w, h = im.size
            if int(w) <= 0 or int(h) <= 0:
                return None
            return int(w), int(h)
    except Exception:
        return None


def _fit_image_draw_size_pt(
    pix_w: int,
    pix_h: int,
    max_w_pt: float,
    max_h_pt: float,
) -> Tuple[float, float]:
    """Scale (preserving aspect) so both dimensions fit within max (points)."""
    if pix_w <= 0 or pix_h <= 0:
        return float(max_w_pt), float(max_h_pt)
    ar = float(pix_h) / float(pix_w)
    disp_w = float(max_w_pt)
    disp_h = disp_w * ar
    if disp_h > float(max_h_pt):
        disp_h = float(max_h_pt)
        disp_w = disp_h / ar
    return float(disp_w), float(disp_h)


def _append_scaled_plot_to_pdf_story(
    *,
    story: List[Any],
    plot_key: str,
    image_path: Path,
    max_w_pt: float,
    max_h_pt: float,
    styles: Any,
    Image: Any,
    Paragraph: Any,
    Spacer: Any,
) -> None:
    """Append a ReportLab ``Image`` scaled to the frame, or a warning paragraph."""
    pth = Path(image_path)
    esc_path = str(pth).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    pixels = _image_pixel_dimensions(pth)
    if pixels is None:
        story.append(
            Paragraph(
                "[WARNING] Plot could not be inserted into PDF because the image "
                f"could not be read or has invalid dimensions. Image saved separately at: "
                f"<i>{esc_path}</i>",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 8))
        return
    pw, ph = pixels
    disp_w, disp_h = _fit_image_draw_size_pt(pw, ph, max_w_pt, max_h_pt)
    try:
        img = Image(str(pth), width=disp_w, height=disp_h)
        setattr(img, "hAlign", "CENTER")
        story.append(img)
        story.append(Spacer(1, 12))
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(
            "final_report.generate_pdf_report: skipping plot %r at %s: %s",
            plot_key,
            pth,
            exc,
            exc_info=True,
        )
        safe_exc = (
            str(exc).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        story.append(
            Paragraph(
                "[WARNING] Plot could not be inserted into PDF "
                "(layout or decoder error). "
                f"Image saved separately at: <i>{esc_path}</i><br/><i>{safe_exc}</i>",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 12))


def generate_pdf_report(
    *,
    metadata: Mapping[str, Any],
    aggregate_payload: Mapping[str, Any],
    per_episode_rows: Sequence[Mapping[str, Any]],
    plot_result: Optional[PlotGenerationResult],
    pairing_summary: Mapping[str, Any],
    output_path: Union[str, Path],
    ppo_label: str = DEFAULT_PPO_LABEL,
    baseline_label: str = DEFAULT_BASELINE_LABEL,
    artefact_paths: Optional[Mapping[str, Any]] = None,
    per_step_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    patients_json_path: Optional[Path] = None,
    meal_days_json_path: Optional[Path] = None,
) -> Path:
    """Render ``final_evaluation_report.pdf`` using ReportLab (Helvetica)."""
    from reportlab.lib import colors  # type: ignore[import-untyped]
    from reportlab.lib.pagesizes import letter  # type: ignore[import-untyped]
    from reportlab.lib.styles import getSampleStyleSheet  # type: ignore[import-untyped]
    from reportlab.lib.units import inch  # type: ignore[import-untyped]
    from reportlab.platypus import (  # type: ignore[import-untyped]
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story: List[Any] = []
    doc = SimpleDocTemplate(
        str(out),
        pagesize=letter,
        title="Final test-set evaluation report",
    )
    _pagesize = getattr(doc, "pagesize", letter)
    _frame_w_pt, _frame_h_pt = _document_usable_content_size_pt(doc, _pagesize)
    max_plot_w_pt = float(_frame_w_pt)
    max_plot_h_pt = float(_frame_h_pt) * 0.45

    def add_section(title: str, body_builder: Any) -> None:
        try:
            body_builder()
        except Exception as exc:  # pragma: no cover - robustness per spec
            logger.warning(
                "final_report.generate_pdf_report: section %r failed: %s",
                title,
                exc,
                exc_info=True,
            )
            story.append(Paragraph(f"<b>{title}</b> (section failed)", styles["Heading2"]))
            story.append(
                Paragraph(str(exc), styles["Normal"])
            )
            story.append(PageBreak())

    def body_title_page() -> None:
        meta_extra = metadata.get("extra") or {}
        run_type = str(pairing_summary.get("run_type_label") or meta_extra.get("run_type_label") or "N/A")
        model_path = str(metadata.get("model_path") or "")
        model_src = str(metadata.get("model_source") or "")
        gen_at = str(metadata.get("generated_at_utc") or "")
        lines = [
            "<para align=center><font size=18><b>Final test-set evaluation</b></font></para>",
            "<para align=center><font size=12>Safety-shielded frame-stacked PPO insulin controller</font></para>",
            Spacer(1, 0.35 * inch),
            f"<b>Run type:</b> {run_type}",
            f"<b>Model path:</b> {model_path}",
            f"<b>Checkpoint source:</b> {model_src}",
            f"<b>Generated (UTC):</b> {gen_at}",
            Spacer(1, 0.2 * inch),
            "<b>Test design:</b> 50 unique patients × 2 randomized test days = 100 patient-days.",
        ]
        for line in lines:
            if isinstance(line, Spacer):
                story.append(line)
            else:
                story.append(Paragraph(line, styles["Normal"]))
        story.append(PageBreak())

    def body_protocol() -> None:
        story.append(Paragraph("Evaluation protocol", styles["Heading1"]))
        bullets = [
            "Held-out test split only (no training or validation rollouts).",
            "Deterministic policy evaluation with the learned PPO checkpoint.",
            "Safety shield enabled; conservative baseline action [0.8, 0.0] for comparison.",
            "100 deterministic patient-day episodes; PPO and baseline share the exact same pair ordering.",
        ]
        for b in bullets:
            story.append(Paragraph(f"• {b}", styles["Normal"]))
            story.append(Spacer(1, 6))
        story.append(PageBreak())

    ppo_agg = _aggregate_lookup(aggregate_payload, ppo_label)
    base_agg = _aggregate_lookup(aggregate_payload, baseline_label)
    deltas = aggregate_payload.get("ppo_minus_baseline") or {}
    if not deltas and ppo_agg and base_agg:
        deltas = compute_aggregate_deltas(ppo_agg, base_agg)

    def narrow_table(title: str, rows: List[List[str]]) -> None:
        story.append(Paragraph(title, styles["Heading2"]))
        if not rows:
            story.append(Paragraph("(no rows)", styles["Normal"]))
            return
        tbl = Table(rows, hAlign="LEFT")
        tbl.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 10))

    def _diagnostic_table_column_groups(n_cols: int) -> List[List[int]]:
        """Split wide tables into chunks that fit portrait width; repeat first two columns."""
        max_first = 8
        max_cont = 6
        if n_cols <= max_first:
            return [list(range(n_cols))]
        groups: List[List[int]] = [list(range(max_first))]
        pos = max_first
        while pos < n_cols:
            take = min(max_cont, n_cols - pos)
            if n_cols >= 2:
                groups.append([0, 1] + list(range(pos, pos + take)))
            else:
                groups.append(list(range(pos, pos + take)))
            pos += take
        return groups

    def diagnostic_pdf_table(section_title: str, rows: List[List[str]]) -> None:
        """Wide diagnostic tables: wrap text and split across sub-tables so nothing is clipped."""
        story.append(Paragraph(section_title, styles["Heading2"]))
        if not rows:
            story.append(Paragraph("(no rows)", styles["Normal"]))
            return
        ncols = len(rows[0])
        avail = float(_frame_w_pt) * 0.97
        col_groups = _diagnostic_table_column_groups(ncols)
        for gi, idxs in enumerate(col_groups):
            if gi > 0:
                story.append(
                    Paragraph(
                        f"<i>{html.escape(section_title)} (continued)</i>",
                        styles["Normal"],
                    )
                )
                story.append(Spacer(1, 4))
            n_sub = len(idxs)
            fs = 7 if n_sub <= 8 else (6 if n_sub <= 10 else 5)
            if n_sub == 2:
                col_widths = [avail * 0.22, avail * 0.74]
            else:
                col_w = avail / float(n_sub) if n_sub else avail
                col_widths = [col_w] * n_sub
            flow_data: List[List[Any]] = []
            for ri, row in enumerate(rows):
                if len(row) != ncols:
                    continue
                pr_cells: List[Any] = []
                for j in idxs:
                    raw = "" if row[j] is None else str(row[j])
                    safe = (
                        raw.replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;")
                    )
                    if ri == 0:
                        pr_cells.append(
                            Paragraph(
                                f"<b><font size='{fs}'>{safe}</font></b>",
                                styles["Normal"],
                            )
                        )
                    else:
                        pr_cells.append(
                            Paragraph(f"<font size='{fs}'>{safe}</font>", styles["Normal"])
                        )
                flow_data.append(pr_cells)
            tbl = Table(
                flow_data,
                colWidths=col_widths,
                hAlign="LEFT",
                repeatRows=1,
            )
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 1.5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 1.5),
                        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                    ]
                )
            )
            story.append(tbl)
            story.append(Spacer(1, 10))

    def body_aggregate() -> None:
        story.append(Paragraph("Aggregate results", styles["Heading1"]))
        if ppo_agg and base_agg:
            glyc = [
                ["Metric", f"PPO ({ppo_label})", f"Baseline ({baseline_label})"],
                [
                    "TIR 70–180 (%)",
                    _pdf_fmt_pct(ppo_agg.get("mean_TIR_70_180")),
                    _pdf_fmt_pct(base_agg.get("mean_TIR_70_180")),
                ],
                [
                    "TIR 70–250 (%)",
                    _pdf_fmt_pct(ppo_agg.get("mean_TIR_70_250")),
                    _pdf_fmt_pct(base_agg.get("mean_TIR_70_250")),
                ],
                [
                    "Mean glucose (mg/dL)",
                    _pdf_fmt_float(ppo_agg.get("mean_glucose"), 1),
                    _pdf_fmt_float(base_agg.get("mean_glucose"), 1),
                ],
            ]
            safety = [
                ["Metric", f"PPO ({ppo_label})", f"Baseline ({baseline_label})"],
                [
                    "TBR &lt;70 (%)",
                    _pdf_fmt_pct(ppo_agg.get("mean_TBR_below_70")),
                    _pdf_fmt_pct(base_agg.get("mean_TBR_below_70")),
                ],
                [
                    "TBR &lt;54 (%)",
                    _pdf_fmt_pct(ppo_agg.get("mean_TBR_below_54")),
                    _pdf_fmt_pct(base_agg.get("mean_TBR_below_54")),
                ],
                [
                    "TAR &gt;250 (%)",
                    _pdf_fmt_pct(ppo_agg.get("mean_TAR_above_250")),
                    _pdf_fmt_pct(base_agg.get("mean_TAR_above_250")),
                ],
                ["Failure rate (%)", _pdf_fmt_pct(ppo_agg.get("failure_rate_percent")), _pdf_fmt_pct(base_agg.get("failure_rate_percent"))],
            ]
            insulin = [
                ["Metric", f"PPO ({ppo_label})", f"Baseline ({baseline_label})"],
                [
                    "Mean total daily insulin (U)",
                    _pdf_fmt_float(ppo_agg.get("mean_total_daily_insulin"), 2),
                    _pdf_fmt_float(base_agg.get("mean_total_daily_insulin"), 2),
                ],
                [
                    "Mean shield intervention rate",
                    _pdf_fmt_float(ppo_agg.get("mean_shield_intervention_rate"), 4),
                    _pdf_fmt_float(base_agg.get("mean_shield_intervention_rate"), 4),
                ],
            ]
            rew = [
                ["Metric", f"PPO ({ppo_label})", f"Baseline ({baseline_label})"],
                [
                    "Mean episode reward",
                    _pdf_fmt_float(ppo_agg.get("mean_episode_reward"), 2),
                    _pdf_fmt_float(base_agg.get("mean_episode_reward"), 2),
                ],
            ]
            narrow_table("Glycemic summary", glyc)
            narrow_table("Safety / glycemic extremes", safety)
            narrow_table("Insulin / shielding", insulin)
            narrow_table("Reward", rew)
        story.append(PageBreak())

    def body_deltas() -> None:
        story.append(Paragraph("PPO minus baseline (aggregate deltas)", styles["Heading1"]))
        rows = [
            ["Metric", "Δ (PPO − Baseline)"],
            ["Δ TIR 70–180 (pts)", _pdf_fmt_float(deltas.get("delta_mean_TIR_70_180"), 2)],
            ["Δ TAR &gt;250 (pts)", _pdf_fmt_float(deltas.get("delta_mean_TAR_above_250"), 2)],
            ["Δ mean glucose (mg/dL)", _pdf_fmt_float(deltas.get("delta_mean_glucose"), 1)],
            ["Δ failure rate (pts)", _pdf_fmt_float(deltas.get("delta_failure_rate_percent"), 2)],
            ["Δ mean total daily insulin", _pdf_fmt_float(deltas.get("delta_mean_total_daily_insulin"), 2)],
            ["Δ mean episode reward", _pdf_fmt_float(deltas.get("delta_mean_episode_reward"), 2)],
        ]
        tbl = Table(rows, hAlign="LEFT", colWidths=[3.2 * inch, 2.0 * inch])
        tbl.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        story.append(tbl)
        story.append(PageBreak())

    def body_safety_summary() -> None:
        story.append(Paragraph("Safety summary", styles["Heading1"]))
        if ppo_agg and base_agg:
            srows = [
                ["Metric", f"PPO ({ppo_label})", f"Baseline ({baseline_label})"],
                [
                    "Severe hypo events (sum)",
                    str(int(ppo_agg.get("total_severe_hypo_events", 0))),
                    str(int(base_agg.get("total_severe_hypo_events", 0))),
                ],
                [
                    "Hypo events (sum)",
                    str(int(ppo_agg.get("total_hypo_events", 0))),
                    str(int(base_agg.get("total_hypo_events", 0))),
                ],
                [
                    "Abnormal failure count",
                    str(int(ppo_agg.get("abnormal_failure_count", 0))),
                    str(int(base_agg.get("abnormal_failure_count", 0))),
                ],
            ]
            tbl = Table(srows, hAlign="LEFT")
            tbl.setStyle(
                TableStyle(
                    [
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ]
                )
            )
            story.append(tbl)
        tc = _termination_reason_counts(per_episode_rows)
        if tc:
            story.append(Spacer(1, 10))
            story.append(Paragraph("Termination reason counts", styles["Heading2"]))
            for ctrl, counts in sorted(tc.items()):
                story.append(Paragraph(f"<b>{ctrl}</b>", styles["Normal"]))
                for reason, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                    story.append(Paragraph(f"  • {reason}: {cnt}", styles["Normal"]))
        story.append(PageBreak())

    diag_bundle: Optional[Any] = None
    if per_step_rows is not None:
        from src.evaluation.diagnostic_report import (
            build_diagnostic_tabular_bundle,
            iter_diagnostic_pdf_tables,
        )

        diag_bundle = build_diagnostic_tabular_bundle(
            per_step_rows=per_step_rows,
            per_episode_rows=per_episode_rows,
            aggregate_payload=aggregate_payload,
            ppo_label=ppo_label,
            baseline_label=baseline_label,
            patients_json_path=patients_json_path,
            meal_days_json_path=meal_days_json_path,
        )
        for w in diag_bundle.warnings[:25]:
            logger.warning("diagnostic (pdf embed): %s", w)

    def body_diagnostic_extended() -> None:
        if diag_bundle is None:
            return

        story.append(
            Paragraph("Extended diagnostic statistics", styles["Heading1"])
        )
        story.append(
            Paragraph(
                "Tables mirror supplementary diagnostic CSVs (reward decomposition, "
                "episode categories, glucose-band and phase-stratified behaviour, "
                "subgroups). Penalty-style reward components are costs (larger is worse).",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 8))
        for title, rows in iter_diagnostic_pdf_tables(diag_bundle):
            diagnostic_pdf_table(title, rows)
        story.append(PageBreak())

        from reportlab.platypus import Image as RLImage  # type: ignore[import-untyped]

        plots_d = out.parent / "plots"
        if plots_d.is_dir():
            diag_figs = sorted(plots_d.glob("diag_*.png"))
            if diag_figs:
                story.append(Paragraph("Diagnostic figures", styles["Heading1"]))
                for idx, pth in enumerate(diag_figs):
                    if idx > 0:
                        story.append(PageBreak())
                    story.append(
                        Paragraph(pth.name, styles["Heading2"])
                    )
                    _append_scaled_plot_to_pdf_story(
                        story=story,
                        plot_key=pth.name,
                        image_path=pth,
                        max_w_pt=max_plot_w_pt,
                        max_h_pt=max_plot_h_pt,
                        styles=styles,
                        Image=RLImage,
                        Paragraph=Paragraph,
                        Spacer=Spacer,
                    )
        story.append(PageBreak())

    def body_pairing() -> None:
        story.append(Paragraph("Patient-day pairing summary", styles["Heading1"]))
        pj = str(pairing_summary.get("pairs_json_path") or "")
        story.append(
            Paragraph(
                f"<b>Unique patients:</b> {pairing_summary.get('n_unique_patients', 50)}",
                styles["Normal"],
            )
        )
        story.append(
            Paragraph(
                f"<b>Total patient-days:</b> {pairing_summary.get('n_pairs', 100)}",
                styles["Normal"],
            )
        )
        story.append(
            Paragraph(
                f"<b>Pair list file:</b> {pj}",
                styles["Normal"],
            )
        )
        story.append(PageBreak())

    def body_plots() -> None:
        from reportlab.platypus import Image as RLImage  # type: ignore[import-untyped]

        story.append(Paragraph("Figures", styles["Heading1"]))
        if plot_result and plot_result.saved:
            sorted_items = sorted(plot_result.saved.items())
            for plot_idx, (key, pth_raw) in enumerate(sorted_items):
                if plot_idx > 0:
                    story.append(PageBreak())
                pth = Path(pth_raw)
                story.append(Paragraph(f"<b>{key}</b>", styles["Heading2"]))
                _append_scaled_plot_to_pdf_story(
                    story=story,
                    plot_key=key,
                    image_path=pth,
                    max_w_pt=max_plot_w_pt,
                    max_h_pt=max_plot_h_pt,
                    styles=styles,
                    Image=RLImage,
                    Paragraph=Paragraph,
                    Spacer=Spacer,
                )
        if plot_result and plot_result.skipped:
            for key, reason in sorted(plot_result.skipped.items()):
                story.append(
                    Paragraph(
                        f"Plot <b>{key}</b> missing or skipped: {reason}",
                        styles["Normal"],
                    )
                )
        story.append(PageBreak())

    def body_interpretation() -> None:
        story.append(Paragraph("Interpretation note", styles["Heading1"]))
        story.append(
            Paragraph(
                "These results are in-silico only (Hovorka virtual patients) under a fixed "
                "safety shield. They do not constitute clinical evidence. The test split was "
                "not used for training or checkpoint selection beyond the stated protocol.",
                styles["Normal"],
            )
        )
        story.append(PageBreak())

    def body_footer_paths() -> None:
        story.append(Paragraph("Saved artefact paths", styles["Heading1"]))
        if artefact_paths:
            for k in sorted(artefact_paths.keys()):
                story.append(
                    Paragraph(
                        f"<b>{k}</b>: {artefact_paths[k]}",
                        styles["Normal"],
                    )
                )
        else:
            od = str(metadata.get("output_dir") or "")
            story.append(Paragraph(f"Output directory: {od}", styles["Normal"]))

    add_section("title", body_title_page)
    add_section("protocol", body_protocol)
    add_section("aggregate", body_aggregate)
    add_section("deltas", body_deltas)
    add_section("safety", body_safety_summary)
    add_section("diagnostic_extended", body_diagnostic_extended)
    add_section("pairing", body_pairing)
    add_section("plots", body_plots)
    add_section("interpretation", body_interpretation)
    add_section("footer", body_footer_paths)

    try:
        doc.build(story)
    except Exception as exc:
        logger.warning(
            "final_report.generate_pdf_report: doc.build failed: %s",
            exc,
            exc_info=True,
        )
        raise
    return out
