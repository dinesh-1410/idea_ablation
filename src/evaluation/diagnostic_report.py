"""Rich diagnostic report for final PPO vs baseline test evaluation.

Builds an HTML report, supplementary CSV tables, and matplotlib PNG figures
from ``per_step_test_rollouts.csv`` / ``per_episode_metrics.csv`` style data.

Designed to fail gracefully when optional columns or metadata files are
missing: tables show ``not logged`` / ``not available`` and warnings are
collected for the HTML header.
"""
from __future__ import annotations

import csv
import html
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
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
    Set,
    Tuple,
    Union,
)

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.final_evaluation import (
    DEFAULT_BASELINE_LABEL,
    DEFAULT_PPO_LABEL,
)
from src.evaluation.final_report import (
    _coerce_float,
    _coerce_int,
    _filter_finite,
    _split_by_controller,
)

logger = logging.getLogger(__name__)

DIAGNOSTIC_HTML_FILENAME = "diagnostic_evaluation_report.html"

CSV_EXPANDED_AGGREGATE = "diagnostic_aggregate_metrics.csv"
CSV_REWARD_COMPONENTS = "diagnostic_reward_components.csv"
CSV_CATEGORY_REWARD = "diagnostic_category_reward_summary.csv"
CSV_INSULIN_ACTION = "diagnostic_insulin_action_summary.csv"
CSV_GLUCOSE_BANDS = "diagnostic_glucose_band_actions.csv"
CSV_MEAL_PHASE = "diagnostic_meal_phase_summary.csv"
CSV_SUBGROUPS = "diagnostic_subgroup_summary.csv"

GLUCOSE_BAND_LABELS: Tuple[str, ...] = (
    "<54",
    "54–70",
    "70–100",
    "100–140",
    "140–180",
    "180–250",
    ">250",
)

BASAL_MAX = 1.5
MICRO_BOLUS_MAX = 0.20
BASAL_NEAR_MAX = 1.45
MICRO_NEAR_MAX = 0.18

# (report label, per-step CSV column names summed per episode, empty if N/A)
_REWARD_DECOMP_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Glucose risk component", ("reward_glucose_risk",)),
    ("Hypo penalty (<70)", ("reward_hypo_penalty",)),
    ("Severe hypo penalty (<54)", ("reward_severe_hypo_penalty",)),
    ("Hyperglycemia >180 penalty", ("reward_hyper_180_penalty",)),
    ("Hyperglycemia >250 penalty", ("reward_hyper_250_penalty",)),
    ("Insulin magnitude penalty", ("reward_insulin_penalty",)),
    ("Insulin smoothness / change penalty", ("reward_action_change_penalty",)),
    ("Terminal / failure penalty", ("reward_terminal_penalty",)),
)


@dataclass
class DiagnosticResult:
    html_path: Path
    warnings: List[str] = field(default_factory=list)
    csv_paths: Dict[str, Path] = field(default_factory=dict)
    plot_paths: Dict[str, Path] = field(default_factory=dict)


@dataclass
class DiagnosticTabularBundle:
    """Pre-computed diagnostic tables shared by HTML, Markdown, and PDF."""

    warnings: List[str]
    controllers_ordered: List[str]
    comp_rew: Tuple[str, ...]
    ppo_label: str
    baseline_label: str
    ppo_agg: Mapping[str, Any]
    base_agg: Mapping[str, Any]
    has_base: bool
    by_ps_ep: Dict[str, List[Mapping[str, Any]]]
    meal_index: Dict[str, Any]
    exp_rows: List[Dict[str, Any]]
    rew_rows: List[Dict[str, Any]]
    cat_rows: List[Dict[str, Any]]
    ins_rows: List[Dict[str, Any]]
    band_rows: List[Dict[str, Any]]
    phase_rows: List[Dict[str, Any]]
    sub_rows: List[Dict[str, Any]]


def build_diagnostic_tabular_bundle(
    *,
    per_step_rows: Sequence[Mapping[str, Any]],
    per_episode_rows: Sequence[Mapping[str, Any]],
    aggregate_payload: Mapping[str, Any],
    ppo_label: str = DEFAULT_PPO_LABEL,
    baseline_label: str = DEFAULT_BASELINE_LABEL,
    patients_json_path: Optional[Path] = None,
    meal_days_json_path: Optional[Path] = None,
) -> DiagnosticTabularBundle:
    """Compute diagnostic tables and subgroup lists (no I/O)."""
    warns: List[str] = []
    ctrls_obj = aggregate_payload.get("controllers")
    ctrls_payload: Mapping[str, Any] = (
        ctrls_obj if isinstance(ctrls_obj, Mapping) else {}
    )
    controllers_ordered: List[str] = []
    if ppo_label in ctrls_payload:
        controllers_ordered.append(ppo_label)
    if baseline_label in ctrls_payload:
        controllers_ordered.append(baseline_label)
    for k in sorted(ctrls_payload.keys()):
        if k not in controllers_ordered:
            controllers_ordered.append(k)

    ppo_agg = ctrls_payload.get(ppo_label, {})
    base_agg = ctrls_payload.get(baseline_label, {})

    meal_records, me_err = _load_json_list(
        Path(meal_days_json_path) if meal_days_json_path else None
    )
    if me_err:
        warns.append(f"Meal-day JSON: {me_err}")
    meal_index: Dict[str, Any] = {
        str(m["day_id"]): m for m in meal_records if m.get("day_id")
    }

    by_ps_ep = _split_by_controller(list(per_episode_rows))

    exp_rows: List[Dict[str, Any]] = []
    for c in controllers_ordered:
        for row in _expanded_metrics_for_episodes(by_ps_ep.get(c, [])):
            exp_rows.append({"controller": c, **row})

    comp_rew = tuple(
        x for x in (ppo_label, baseline_label) if x in by_ps_ep
    )
    if not comp_rew:
        comp_rew = tuple(controllers_ordered)
    rew_rows, rwarn = _reward_decomposition_table(
        per_step_rows, per_episode_rows, comp_rew
    )
    warns.extend(rwarn)

    cat_rows = _category_table(
        list(per_episode_rows), ppo_label, baseline_label
    )

    ins_rows = [
        s
        for c in controllers_ordered
        for s in [_insulin_action_summary(per_step_rows, c)]
        if s
    ]

    annotated = _annotate_rows_glucose_band_phase(per_step_rows, meal_index)
    band_rows = _glucose_band_aggregate(annotated)
    phase_rows = _meal_phase_aggregate(annotated)

    sub_rows, swarn = _subgroup_rows(
        per_episode_rows,
        per_step_rows,
        ppo_label=ppo_label,
        baseline_label=baseline_label,
        patients_path=patients_json_path,
        meals_path=Path(meal_days_json_path)
        if meal_days_json_path
        else None,
    )
    warns.extend(swarn)

    has_base = baseline_label in ctrls_payload
    return DiagnosticTabularBundle(
        warnings=warns,
        controllers_ordered=controllers_ordered,
        comp_rew=comp_rew,
        ppo_label=ppo_label,
        baseline_label=baseline_label,
        ppo_agg=ppo_agg,
        base_agg=base_agg,
        has_base=has_base,
        by_ps_ep=dict(by_ps_ep),
        meal_index=meal_index,
        exp_rows=exp_rows,
        rew_rows=rew_rows,
        cat_rows=cat_rows,
        ins_rows=ins_rows,
        band_rows=band_rows,
        phase_rows=phase_rows,
        sub_rows=sub_rows,
    )


def _md_dict_keys_order(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    if not rows:
        return []
    keys: List[str] = []
    seen: Set[str] = set()
    preferred = (
        "category",
        "subgroup",
        "component",
        "controller",
        "glucose_band",
        "meal_phase",
    )
    for p in preferred:
        if p in rows[0]:
            keys.append(p)
            seen.add(p)
    for r in rows:
        for k in r:
            if k not in seen:
                keys.append(k)
                seen.add(k)
    return keys


def _fmt_md_scalar(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        return f"{v:.6g}"
    return str(v)


def append_diagnostic_sections_to_markdown(
    lines: List[str],
    *,
    md_table: Callable[..., str],
    bundle: DiagnosticTabularBundle,
) -> None:
    """Append extended diagnostic sections (tables) to a Markdown report."""
    lines.append("## Extended diagnostic statistics")
    lines.append("")
    lines.append(
        "The following tables mirror the diagnostic evaluation CSVs "
        f"(`{CSV_EXPANDED_AGGREGATE}`, `{CSV_REWARD_COMPONENTS}`, etc.). "
        "Reward decomposition uses per-step logged components summed per episode "
        "(penalty costs: larger is worse)."
    )
    lines.append("")

    def _fmt_pct_cell(v: Any) -> str:
        x = _coerce_float(v)
        return f"{x:.2f}%" if x is not None else "n/a"

    def _fmt_g(v: Any) -> str:
        x = _coerce_float(v)
        return f"{x:.1f}" if x is not None else "n/a"

    b = bundle
    exec_body: List[Sequence[Any]] = []
    if b.has_base:
        exec_body = [
            (
                "TIR 70–180",
                _fmt_pct_cell(b.ppo_agg.get("mean_TIR_70_180")),
                _fmt_pct_cell(b.base_agg.get("mean_TIR_70_180")),
            ),
            (
                "TIR 70–250",
                _fmt_pct_cell(b.ppo_agg.get("mean_TIR_70_250")),
                _fmt_pct_cell(b.base_agg.get("mean_TIR_70_250")),
            ),
            (
                "TBR <70",
                _fmt_pct_cell(b.ppo_agg.get("mean_TBR_below_70")),
                _fmt_pct_cell(b.base_agg.get("mean_TBR_below_70")),
            ),
            (
                "TBR <54",
                _fmt_pct_cell(b.ppo_agg.get("mean_TBR_below_54")),
                _fmt_pct_cell(b.base_agg.get("mean_TBR_below_54")),
            ),
            (
                "TAR >180",
                _fmt_pct_cell(b.ppo_agg.get("mean_TAR_above_180")),
                _fmt_pct_cell(b.base_agg.get("mean_TAR_above_180")),
            ),
            (
                "TAR >250",
                _fmt_pct_cell(b.ppo_agg.get("mean_TAR_above_250")),
                _fmt_pct_cell(b.base_agg.get("mean_TAR_above_250")),
            ),
            (
                "Mean glucose (mg/dL)",
                _fmt_g(b.ppo_agg.get("mean_glucose")),
                _fmt_g(b.base_agg.get("mean_glucose")),
            ),
            (
                "Mean episode reward",
                str(b.ppo_agg.get("mean_episode_reward", "n/a")),
                str(b.base_agg.get("mean_episode_reward", "n/a")),
            ),
            (
                "Total daily insulin (U)",
                str(b.ppo_agg.get("mean_total_daily_insulin", "n/a")),
                str(b.base_agg.get("mean_total_daily_insulin", "n/a")),
            ),
            (
                "Failure rate",
                _fmt_pct_cell(b.ppo_agg.get("failure_rate_percent")),
                _fmt_pct_cell(b.base_agg.get("failure_rate_percent")),
            ),
        ]
    else:
        exec_body = [
            ("TIR 70–180", _fmt_pct_cell(b.ppo_agg.get("mean_TIR_70_180")), ""),
            (
                "Mean episode reward",
                str(b.ppo_agg.get("mean_episode_reward", "n/a")),
                "",
            ),
        ]

    lines.append("### Executive summary (diagnostic)")
    lines.append("")
    header_exec = ("Metric", b.ppo_label, b.baseline_label if b.has_base else "")
    lines.append(md_table(exec_body, header=header_exec))
    lines.append("")
    interp = (
        _exec_summary_text(b.ppo_agg, b.base_agg)
        if b.has_base
        else "Baseline controller not available for comparison."
    )
    lines.append(f"*Automated interpretation.* {interp}")
    lines.append("")

    lines.append("### Expanded aggregate metrics (per controller)")
    lines.append("")
    for c in b.controllers_ordered:
        sub = [r for r in b.exp_rows if str(r.get("controller")) == c]
        if not sub:
            continue
        erows = [
            [
                r.get("metric"),
                _fmt_md_scalar(r.get("mean")),
                _fmt_md_scalar(r.get("std")),
                _fmt_md_scalar(r.get("median")),
                _fmt_md_scalar(r.get("iqr")),
                _fmt_md_scalar(r.get("min")),
                _fmt_md_scalar(r.get("max")),
            ]
            for r in sub
        ]
        lines.append(f"**{c}**")
        lines.append("")
        lines.append(
            md_table(
                erows,
                header=(
                    "Metric",
                    "Mean",
                    "SD",
                    "Median",
                    "IQR",
                    "Min",
                    "Max",
                ),
            )
        )
        lines.append("")

    def _cell_mean_sd(r: Mapping[str, Any], c: str) -> str:
        m = r.get(f"{c}_mean")
        s = r.get(f"{c}_std")
        if isinstance(m, str):
            return m
        if isinstance(m, (int, float)) and isinstance(s, (int, float)):
            if math.isfinite(float(m)) and math.isfinite(float(s)):
                return _fmt_mean_pm_std(float(m), float(s))
            if math.isfinite(float(m)):
                return f"{float(m):.4f}"
        return "not available"

    rew_body: List[List[Any]] = []
    for r in b.rew_rows:
        row: List[Any] = [r["component"]]
        for c in b.comp_rew:
            row.append(_cell_mean_sd(r, c))
        row.append(str(r.get("difference", "")))
        rew_body.append(row)

    lines.append("### Reward decomposition (mean ± SD over episodes)")
    lines.append("")
    h_rew = ["Component"] + [f"{c} (mean ± SD)" for c in b.comp_rew] + [
        "Difference",
    ]
    lines.append(md_table(rew_body, header=h_rew))
    lines.append("")

    if b.cat_rows:
        ck = _md_dict_keys_order(b.cat_rows)
        cbody = [
            [_fmt_md_scalar(r.get(k)) for k in ck] for r in b.cat_rows
        ]
        lines.append("### Reward by episode category")
        lines.append("")
        lines.append(md_table(cbody, header=ck))
        lines.append("")

    if b.ins_rows:
        ik = _md_dict_keys_order(b.ins_rows)
        ibody = [[_fmt_md_scalar(r.get(k)) for k in ik] for r in b.ins_rows]
        lines.append("### Insulin / action summary")
        lines.append("")
        lines.append(md_table(ibody, header=ik))
        lines.append("")

    if b.band_rows:
        bk = _md_dict_keys_order(b.band_rows)
        bbody = [[_fmt_md_scalar(r.get(k)) for k in bk] for r in b.band_rows]
        lines.append("### Glucose-band conditional behaviour")
        lines.append("")
        lines.append(md_table(bbody, header=bk))
        lines.append("")

    if b.phase_rows:
        pk = _md_dict_keys_order(b.phase_rows)
        pbody = [[_fmt_md_scalar(r.get(k)) for k in pk] for r in b.phase_rows]
        lines.append("### Meal / time-phase behaviour")
        lines.append("")
        lines.append(md_table(pbody, header=pk))
        lines.append("")

    if b.sub_rows:
        sk = _md_dict_keys_order(b.sub_rows)
        sbody = [[_fmt_md_scalar(r.get(k)) for k in sk] for r in b.sub_rows]
        lines.append("### Patient / day subgroup analysis")
        lines.append("")
        lines.append(md_table(sbody, header=sk))
        lines.append("")

    if b.warnings:
        lines.append("### Diagnostic data warnings")
        lines.append("")
        for w in b.warnings:
            lines.append(f"- {w}")
        lines.append("")


def _pdf_plain_cell(v: Any) -> str:
    if v is None:
        return ""
    s = _fmt_md_scalar(v)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def iter_diagnostic_pdf_tables(
    bundle: DiagnosticTabularBundle,
) -> List[Tuple[str, List[List[str]]]]:
    """Return ``(section_title, table_rows_with_header)`` for PDF embedding."""
    out: List[Tuple[str, List[List[str]]]] = []
    b = bundle

    def _fmt_pct_cell(v: Any) -> str:
        x = _coerce_float(v)
        return f"{x:.2f}%" if x is not None else "n/a"

    def _fmt_g(v: Any) -> str:
        x = _coerce_float(v)
        return f"{x:.1f}" if x is not None else "n/a"

    exec_body: List[List[str]] = []
    if b.has_base:
        rows_raw = [
            (
                "TIR 70–180",
                _fmt_pct_cell(b.ppo_agg.get("mean_TIR_70_180")),
                _fmt_pct_cell(b.base_agg.get("mean_TIR_70_180")),
            ),
            (
                "Mean glucose (mg/dL)",
                _fmt_g(b.ppo_agg.get("mean_glucose")),
                _fmt_g(b.base_agg.get("mean_glucose")),
            ),
            (
                "Mean episode reward",
                str(b.ppo_agg.get("mean_episode_reward", "n/a")),
                str(b.base_agg.get("mean_episode_reward", "n/a")),
            ),
        ]
        exec_body = [[str(a), str(x), str(y)] for a, x, y in rows_raw]
    else:
        exec_body = [
            [
                "TIR 70–180",
                _pdf_plain_cell(_fmt_pct_cell(b.ppo_agg.get("mean_TIR_70_180"))),
                "",
            ],
        ]
    h = ["Metric", _pdf_plain_cell(b.ppo_label)]
    if b.has_base:
        h.append(_pdf_plain_cell(b.baseline_label))
    while len(h) < 3:
        h.append("")
    out.append(
        (
            "Diagnostic executive summary",
            [h] + exec_body,
        )
    )

    interp = (
        _exec_summary_text(b.ppo_agg, b.base_agg)
        if b.has_base
        else "Baseline controller not available for comparison."
    )
    out.append(
        (
            "Automated interpretation",
            [["Text", _pdf_plain_cell(interp)]],
        )
    )

    def _cell_mean_sd(r: Mapping[str, Any], c: str) -> str:
        m = r.get(f"{c}_mean")
        s = r.get(f"{c}_std")
        if isinstance(m, str):
            return _pdf_plain_cell(m)
        if isinstance(m, (int, float)) and isinstance(s, (int, float)):
            if math.isfinite(float(m)) and math.isfinite(float(s)):
                return _pdf_plain_cell(
                    _fmt_mean_pm_std(float(m), float(s))
                )
            if math.isfinite(float(m)):
                return _pdf_plain_cell(f"{float(m):.4f}")
        return "not available"

    rew_h = ["Component"] + [
        _pdf_plain_cell(f"{c} (mean ± SD)") for c in b.comp_rew
    ] + ["Difference"]
    rew_rows_pdf: List[List[str]] = []
    for r in b.rew_rows:
        row = [_pdf_plain_cell(r["component"])]
        for c in b.comp_rew:
            row.append(_cell_mean_sd(r, c))
        row.append(_pdf_plain_cell(r.get("difference", "")))
        rew_rows_pdf.append(row)
    out.append(("Reward decomposition", [rew_h] + rew_rows_pdf))

    for title, rows, key_fn in (
        ("Expanded metrics — " + b.ppo_label, b.exp_rows, lambda r: str(r.get("controller")) == b.ppo_label),
        ("Expanded metrics — " + b.baseline_label, b.exp_rows, lambda r: str(r.get("controller")) == b.baseline_label),
    ):
        sub = [r for r in rows if key_fn(r)]
        if not sub:
            continue
        hdr = [
            "Metric",
            "Mean",
            "SD",
            "Median",
            "IQR",
            "Min",
            "Max",
        ]
        body = [
            [
                _pdf_plain_cell(r.get("metric")),
                _pdf_plain_cell(r.get("mean")),
                _pdf_plain_cell(r.get("std")),
                _pdf_plain_cell(r.get("median")),
                _pdf_plain_cell(r.get("iqr")),
                _pdf_plain_cell(r.get("min")),
                _pdf_plain_cell(r.get("max")),
            ]
            for r in sub
        ]
        out.append((title, [hdr] + body))

    if b.cat_rows:
        ck = _md_dict_keys_order(b.cat_rows)
        out.append(
            (
                "Episode category summary",
                [
                    [_pdf_plain_cell(k) for k in ck],
                ]
                + [
                    [_pdf_plain_cell(r.get(k)) for k in ck]
                    for r in b.cat_rows
                ],
            )
        )

    if b.ins_rows:
        ik = _md_dict_keys_order(b.ins_rows)
        out.append(
            (
                "Insulin / action summary",
                [
                    [_pdf_plain_cell(k) for k in ik],
                ]
                + [
                    [_pdf_plain_cell(r.get(k)) for k in ik]
                    for r in b.ins_rows
                ],
            )
        )

    if b.band_rows:
        bk = _md_dict_keys_order(b.band_rows)
        out.append(
            (
                "Glucose-band behaviour",
                [
                    [_pdf_plain_cell(k) for k in bk],
                ]
                + [
                    [_pdf_plain_cell(r.get(k)) for k in bk]
                    for r in b.band_rows
                ],
            )
        )

    if b.phase_rows:
        pk = _md_dict_keys_order(b.phase_rows)
        out.append(
            (
                "Meal / time-phase behaviour",
                [
                    [_pdf_plain_cell(k) for k in pk],
                ]
                + [
                    [_pdf_plain_cell(r.get(k)) for k in pk]
                    for r in b.phase_rows
                ],
            )
        )

    if b.sub_rows:
        sk = _md_dict_keys_order(b.sub_rows)
        out.append(
            (
                "Subgroup analysis",
                [
                    [_pdf_plain_cell(k) for k in sk],
                ]
                + [
                    [_pdf_plain_cell(r.get(k)) for k in sk]
                    for r in b.sub_rows
                ],
            )
        )

    if b.warnings:
        out.append(
            (
                "Diagnostic warnings",
                [["Warning"]]
                + [[_pdf_plain_cell(w)] for w in b.warnings],
            )
        )

    return out


def _finite_vals(xs: Iterable[Any]) -> List[float]:
    return _filter_finite(xs)


def _mean_std(xs: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray([x for x in xs if math.isfinite(x)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def _five_number(xs: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray([x for x in xs if math.isfinite(x)], dtype=np.float64)
    if arr.size == 0:
        nan = float("nan")
        return {
            "mean": nan,
            "std": nan,
            "median": nan,
            "iqr": nan,
            "min": nan,
            "max": nan,
        }
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "median": float(med),
        "iqr": float(q3 - q1),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _fmt_mean_pm_std(m: float, s: float, *, nd: int = 3) -> str:
    if not math.isfinite(m):
        return "not available"
    if not math.isfinite(s):
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def _glucose_band(g: Optional[float]) -> str:
    if g is None or not math.isfinite(g):
        return "not available"
    if g < 54:
        return "<54"
    if g < 70:
        return "54–70"
    if g < 100:
        return "70–100"
    if g < 140:
        return "100–140"
    if g < 180:
        return "140–180"
    if g < 250:
        return "180–250"
    return ">250"


def _meal_times_for_day(
    day_id: Optional[str], meal_index: Mapping[str, Mapping[str, Any]]
) -> Optional[Tuple[float, float, float]]:
    if not day_id or day_id not in meal_index:
        return None
    rec = meal_index[day_id]
    meals = rec.get("meals") or []
    bt = lt = dt = None
    for m in meals:
        name = str(m.get("meal_name", "")).lower()
        t = _coerce_float(m.get("time_min"))
        if t is None:
            continue
        if "breakfast" in name:
            bt = float(t)
        elif "lunch" in name:
            lt = float(t)
        elif "dinner" in name:
            dt = float(t)
    if bt is None or lt is None or dt is None:
        return None
    return float(bt), float(lt), float(dt)


def _meal_phase_label(t: float, b: float, l: float, d: float) -> str:
    """Exclusive phase labels covering a single simulated day (minutes)."""
    if t < b - 120.0:
        return "overnight"
    if t < b:
        return "pre-breakfast"
    if t < b + 45.0:
        return "breakfast window"
    if t < b + 105.0:
        return "0–1h post-breakfast"
    if t < b + 165.0:
        return "1–2h post-breakfast"
    if t < b + 285.0:
        return "2–4h post-breakfast"
    if t < l - 120.0:
        return "pre-lunch"
    if t < l + 45.0:
        return "lunch window"
    if t < l + 105.0:
        return "0–1h post-lunch"
    if t < l + 165.0:
        return "1–2h post-lunch"
    if t < l + 285.0:
        return "2–4h post-lunch"
    if t < d - 120.0:
        return "pre-dinner"
    if t < d + 45.0:
        return "dinner window"
    if t < d + 105.0:
        return "0–1h post-dinner"
    if t < d + 165.0:
        return "1–2h post-dinner"
    if t < d + 285.0:
        return "2–4h post-dinner"
    return "late evening / post-dinner"


def _load_json_list(path: Optional[Path]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if path is None:
        return [], "path not provided"
    p = Path(path)
    if not p.is_file():
        return [], f"file not found: {p}"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return [], f"could not read JSON {p}: {exc}"
    if not isinstance(data, list):
        return [], f"expected list in {p}"
    return [x for x in data if isinstance(x, dict)], None


def _step_insulin_u(row: Mapping[str, Any]) -> Optional[float]:
    b = _coerce_float(row.get("basal_insulin_delivered"))
    o = _coerce_float(row.get("bolus_insulin_delivered"))
    tot = _coerce_float(row.get("total_insulin_u_this_step"))
    if b is not None and o is not None:
        return float(b + o)
    return tot


def _delivered_basal_step(row: Mapping[str, Any]) -> Optional[float]:
    v = _coerce_float(row.get("safe_basal_multiplier"))
    if v is None:
        v = _coerce_float(row.get("raw_basal_multiplier"))
    return v


def _delivered_micro_step(row: Mapping[str, Any]) -> Optional[float]:
    v = _coerce_float(row.get("safe_micro_bolus"))
    if v is None:
        v = _coerce_float(row.get("raw_micro_bolus"))
    return v


def _expanded_metrics_for_episodes(
    rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    csv_map = (
        ("Mean episode reward", "total_reward"),
        ("TIR 70–180 (%)", "TIR_70_180_pct"),
        ("TIR 70–250 (%)", "TIR_70_250_pct"),
        ("TBR <70 (%)", "TBR_below_70_pct"),
        ("TBR <54 (%)", "TBR_below_54_pct"),
        ("TAR >180 (%)", "TAR_above_180_pct"),
        ("TAR >250 (%)", "TAR_above_250_pct"),
        ("Mean glucose (mg/dL)", "mean_glucose"),
        ("Median glucose (mg/dL)", "median_glucose"),
        ("Min glucose (mg/dL)", "min_glucose"),
        ("Max glucose (mg/dL)", "max_glucose"),
        ("Glucose CV (%)", "glucose_cv"),
        ("Failure rate (fraction)", None),
        ("Mean reward per step", "reward_per_step"),
        ("Total daily insulin (U)", "total_daily_insulin"),
    )
    out_rows: List[Dict[str, Any]] = []
    for label, col in csv_map:
        if col is None:
            xs = [
                1.0 if bool(r.get("abnormal_failure")) else 0.0 for r in rows
            ]
        else:
            xs = _finite_vals(r.get(col) for r in rows)
        out_rows.append({"metric": label, **_five_number(xs)})
    return out_rows


def _episode_component_totals(
    per_step: Sequence[Mapping[str, Any]],
    columns: Tuple[str, ...],
) -> float:
    s = 0.0
    any_logged = False
    for r in per_step:
        for c in columns:
            v = _coerce_float(r.get(c))
            if v is not None:
                s += float(v)
                any_logged = True
    return s if any_logged else float("nan")


def _group_steps_by_episode_ctrl(
    per_step_rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[str, int], List[Mapping[str, Any]]]:
    out: Dict[Tuple[str, int], List[Mapping[str, Any]]] = defaultdict(list)
    for r in per_step_rows:
        ctrl = str(r.get("controller") or "")
        ep = _coerce_int(r.get("episode_index"))
        if ep is None:
            continue
        out[(ctrl, ep)].append(r)
    for k in out:
        out[k].sort(key=lambda x: int(x.get("step") or 0))
    return dict(out)


def _reward_decomposition_table(
    per_step_rows: Sequence[Mapping[str, Any]],
    per_episode_rows: Sequence[Mapping[str, Any]],
    controllers: Sequence[str],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    grouped = _group_steps_by_episode_ctrl(per_step_rows)
    by_ctrl_eps: Dict[str, Dict[int, List[Mapping[str, Any]]]] = defaultdict(dict)
    for (ctrl, ep), lst in grouped.items():
        by_ctrl_eps[ctrl][ep] = lst

    rows_out: List[Dict[str, Any]] = []

    erow: Dict[str, Any] = {"component": "Total episode reward (RL return)"}
    for ctrl in controllers:
        ep_rows = [r for r in per_episode_rows if str(r.get("controller")) == ctrl]
        xs = _finite_vals(r.get("total_reward") for r in ep_rows)
        m, s = _mean_std(xs)
        erow[f"{ctrl}_mean"] = m
        erow[f"{ctrl}_std"] = s
    if len(controllers) >= 2:
        m0 = erow.get(f"{controllers[0]}_mean")
        m1 = erow.get(f"{controllers[1]}_mean")
        if (
            isinstance(m0, float)
            and isinstance(m1, float)
            and math.isfinite(m0)
            and math.isfinite(m1)
        ):
            erow["difference"] = float(m0) - float(m1)
        else:
            erow["difference"] = float("nan")
    rows_out.append(erow)

    for label, cols in _REWARD_DECOMP_SPECS:
        row: Dict[str, Any] = {"component": label}
        logged_any = False
        ms: List[float] = []
        for ctrl in controllers:
            vals: List[float] = []
            for r in per_episode_rows:
                if str(r.get("controller")) != ctrl:
                    continue
                ep = _coerce_int(r.get("episode_index"))
                if ep is None:
                    continue
                steps = by_ctrl_eps.get(ctrl, {}).get(ep, [])
                tot = _episode_component_totals(steps, cols)
                if math.isfinite(tot):
                    vals.append(tot)
            if vals:
                logged_any = True
                m, s = _mean_std(vals)
                row[f"{ctrl}_mean"] = m
                row[f"{ctrl}_std"] = s
                ms.append(float(m))
            else:
                row[f"{ctrl}_mean"] = float("nan")
                row[f"{ctrl}_std"] = float("nan")
                ms.append(float("nan"))
        if not logged_any:
            warnings.append(
                f"Reward component {label!r} not present in per-step CSV."
            )
            for ctrl in controllers:
                row[f"{ctrl}_mean"] = "not logged"
                row[f"{ctrl}_std"] = "not logged"
            row["difference"] = "not logged"
        elif len(ms) >= 2 and math.isfinite(ms[0]) and math.isfinite(ms[1]):
            row["difference"] = float(ms[0]) - float(ms[1])
        else:
            row["difference"] = float("nan")
        rows_out.append(row)
    return rows_out, warnings


MEAL_PHASE_ORDER: Tuple[str, ...] = (
    "overnight",
    "pre-breakfast",
    "breakfast window",
    "0–1h post-breakfast",
    "1–2h post-breakfast",
    "2–4h post-breakfast",
    "pre-lunch",
    "lunch window",
    "0–1h post-lunch",
    "1–2h post-lunch",
    "2–4h post-lunch",
    "pre-dinner",
    "dinner window",
    "0–1h post-dinner",
    "1–2h post-dinner",
    "2–4h post-dinner",
    "late evening / post-dinner",
)


def _ppo_category_indices(
    ppo_episodes: Sequence[Mapping[str, Any]], category: str
) -> Set[int]:
    out: Set[int] = set()
    for r in ppo_episodes:
        idx = _coerce_int(r.get("episode_index"))
        if idx is None:
            continue
        if category == "all_episodes":
            out.add(idx)
        elif category == "successful_episodes":
            if bool(r.get("completed_day")) and not bool(r.get("abnormal_failure")):
                out.add(idx)
        elif category == "failed_episodes":
            if bool(r.get("abnormal_failure")):
                out.add(idx)
        elif category == "any_glucose_lt_70":
            g = _coerce_float(r.get("min_glucose"))
            if g is not None and g < 70.0:
                out.add(idx)
        elif category == "any_glucose_lt_54":
            g = _coerce_float(r.get("min_glucose"))
            if g is not None and g < 54.0:
                out.add(idx)
        elif category == "tar_gt250_gt_10pct":
            v = _coerce_float(r.get("TAR_above_250_pct"))
            if v is not None and v > 10.0:
                out.add(idx)
        elif category == "tir_70_180_gt_70pct":
            v = _coerce_float(r.get("TIR_70_180_pct"))
            if v is not None and v > 70.0:
                out.add(idx)
        elif category == "tir_70_180_lt_50pct":
            v = _coerce_float(r.get("TIR_70_180_pct"))
            if v is not None and v < 50.0:
                out.add(idx)
    return out


def _summarize_episode_subset(
    rows: Sequence[Mapping[str, Any]], indices: Set[int]
) -> Dict[str, Any]:
    sub = [r for r in rows if _coerce_int(r.get("episode_index")) in indices]
    if not sub:
        return {"n_episodes": 0}
    n = len(sub)
    mrew = _finite_vals(r.get("total_reward") for r in sub)
    fr = sum(1.0 for r in sub if bool(r.get("abnormal_failure"))) / max(n, 1)
    return {
        "n_episodes": int(n),
        "mean_reward": _mean_std(mrew)[0],
        "mean_TIR_70_180": _mean_std(
            _finite_vals(r.get("TIR_70_180_pct") for r in sub)
        )[0],
        "mean_TIR_70_250": _mean_std(
            _finite_vals(r.get("TIR_70_250_pct") for r in sub)
        )[0],
        "mean_TBR_below_70": _mean_std(
            _finite_vals(r.get("TBR_below_70_pct") for r in sub)
        )[0],
        "mean_TBR_below_54": _mean_std(
            _finite_vals(r.get("TBR_below_54_pct") for r in sub)
        )[0],
        "mean_TAR_above_180": _mean_std(
            _finite_vals(r.get("TAR_above_180_pct") for r in sub)
        )[0],
        "mean_TAR_above_250": _mean_std(
            _finite_vals(r.get("TAR_above_250_pct") for r in sub)
        )[0],
        "mean_glucose": _mean_std(
            _finite_vals(r.get("mean_glucose") for r in sub)
        )[0],
        "mean_total_daily_insulin": _mean_std(
            _finite_vals(r.get("total_daily_insulin") for r in sub)
        )[0],
        "failure_rate": float(fr),
    }


def _category_table(
    per_episode_rows: Sequence[Mapping[str, Any]],
    ppo_label: str,
    baseline_label: str,
) -> List[Dict[str, Any]]:
    by_c = _split_by_controller(per_episode_rows)
    ppo_eps = by_c.get(ppo_label, [])
    base_eps = by_c.get(baseline_label, [])
    cats = (
        ("all_episodes", "All episodes"),
        ("successful_episodes", "Successful episodes only"),
        ("failed_episodes", "Failed episodes only"),
        ("any_glucose_lt_70", "Episodes with any glucose <70"),
        ("any_glucose_lt_54", "Episodes with any glucose <54"),
        ("tar_gt250_gt_10pct", "Episodes with TAR >250% > 10%"),
        ("tir_70_180_gt_70pct", "Episodes with TIR 70–180 > 70%"),
        ("tir_70_180_lt_50pct", "Episodes with TIR 70–180 < 50%"),
    )
    out: List[Dict[str, Any]] = []
    for key, title in cats:
        idx = _ppo_category_indices(ppo_eps, key)
        pr = _summarize_episode_subset(ppo_eps, idx)
        br = _summarize_episode_subset(base_eps, idx)
        row = {"category": title, "category_key": key}
        for prefix, d in (("ppo", pr), ("baseline", br)):
            if d.get("n_episodes", 0) == 0:
                row[f"{prefix}_n"] = 0
                continue
            row[f"{prefix}_n"] = d["n_episodes"]
            row[f"{prefix}_mean_reward"] = d.get("mean_reward")
            row[f"{prefix}_TIR70_180"] = d.get("mean_TIR_70_180")
            row[f"{prefix}_TIR70_250"] = d.get("mean_TIR_70_250")
            row[f"{prefix}_TBR70"] = d.get("mean_TBR_below_70")
            row[f"{prefix}_TBR54"] = d.get("mean_TBR_below_54")
            row[f"{prefix}_TAR180"] = d.get("mean_TAR_above_180")
            row[f"{prefix}_TAR250"] = d.get("mean_TAR_above_250")
            row[f"{prefix}_mean_g"] = d.get("mean_glucose")
            row[f"{prefix}_tdi"] = d.get("mean_total_daily_insulin")
            row[f"{prefix}_failrate"] = d.get("failure_rate")
        out.append(row)
    return out


def _insulin_action_summary(
    per_step_rows: Sequence[Mapping[str, Any]], controller: str
) -> Dict[str, Any]:
    rows = [r for r in per_step_rows if str(r.get("controller")) == controller]
    if not rows:
        return {}
    basal = _finite_vals(
        (_coerce_float(r.get("safe_basal_multiplier")) for r in rows)
    )
    if not basal:
        basal = _finite_vals(
            (_coerce_float(r.get("raw_basal_multiplier")) for r in rows)
        )
    micro = _finite_vals(
        (_coerce_float(r.get("safe_micro_bolus")) for r in rows)
    )
    if not micro:
        micro = _finite_vals(
            (_coerce_float(r.get("raw_micro_bolus")) for r in rows)
        )
    n = len(rows)
    bs = np.asarray(basal) if basal else np.array([])
    ms = np.asarray(micro) if micro else np.array([])

    def pct(cond: np.ndarray) -> float:
        if cond.size == 0:
            return float("nan")
        return float(100.0 * float(np.mean(cond)))

    basal_u_day: List[float] = []
    bolus_u_day: List[float] = []
    grouped = _group_steps_by_episode_ctrl(per_step_rows)
    for (ctrl, _ep), steps in grouped.items():
        if ctrl != controller:
            continue
        bu = sum(
            float(_coerce_float(s.get("basal_insulin_delivered")) or 0.0)
            for s in steps
        )
        mou = sum(
            float(_coerce_float(s.get("bolus_insulin_delivered")) or 0.0)
            for s in steps
        )
        basal_u_day.append(bu)
        bolus_u_day.append(mou)
    mean_basal_u = float(np.mean(basal_u_day)) if basal_u_day else float("nan")
    mean_bolus_u = float(np.mean(bolus_u_day)) if bolus_u_day else float("nan")
    tot = (
        mean_basal_u + mean_bolus_u
        if math.isfinite(mean_basal_u) and math.isfinite(mean_bolus_u)
        else float("nan")
    )
    frac_b = (
        mean_basal_u / tot
        if math.isfinite(tot) and tot > 0 and math.isfinite(mean_basal_u)
        else float("nan")
    )
    frac_m = (
        mean_bolus_u / tot
        if math.isfinite(tot) and tot > 0 and math.isfinite(mean_bolus_u)
        else float("nan")
    )

    return {
        "controller": controller,
        "n_steps": int(n),
        "basal_mean": float(np.mean(bs)) if bs.size else float("nan"),
        "basal_median": float(np.median(bs)) if bs.size else float("nan"),
        "basal_std": float(np.std(bs, ddof=0)) if bs.size > 1 else float("nan"),
        "basal_min": float(np.min(bs)) if bs.size else float("nan"),
        "basal_max": float(np.max(bs)) if bs.size else float("nan"),
        "pct_basal_eq0": pct(bs == 0.0) if bs.size else float("nan"),
        "pct_basal_lt0p5": pct(bs < 0.5) if bs.size else float("nan"),
        "pct_basal_gt1": pct(bs > 1.0) if bs.size else float("nan"),
        "pct_basal_gt1p2": pct(bs > 1.2) if bs.size else float("nan"),
        "pct_basal_near_max": pct(bs >= BASAL_NEAR_MAX) if bs.size else float("nan"),
        "micro_mean": float(np.mean(ms)) if ms.size else float("nan"),
        "micro_median": float(np.median(ms)) if ms.size else float("nan"),
        "micro_std": float(np.std(ms, ddof=0)) if ms.size > 1 else float("nan"),
        "micro_min": float(np.min(ms)) if ms.size else float("nan"),
        "micro_max": float(np.max(ms)) if ms.size else float("nan"),
        "micro_total_U_per_day_mean": mean_bolus_u,
        "pct_micro_eq0": pct(ms == 0.0) if ms.size else float("nan"),
        "pct_micro_gt0": pct(ms > 0.0) if ms.size else float("nan"),
        "pct_micro_gt0p05": pct(ms > 0.05) if ms.size else float("nan"),
        "pct_micro_gt0p10": pct(ms > 0.10) if ms.size else float("nan"),
        "pct_micro_near_max": pct(ms >= MICRO_NEAR_MAX) if ms.size else float("nan"),
        "total_basal_U_per_day_mean": mean_basal_u,
        "total_micro_U_per_day_mean": mean_bolus_u,
        "total_insulin_U_per_day_mean": tot,
        "basal_fraction_of_total": frac_b,
        "micro_fraction_of_total": frac_m,
    }


def _annotate_rows_glucose_band_phase(
    per_step_rows: Sequence[Mapping[str, Any]],
    meal_index: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in per_step_rows:
        d = dict(r)
        g = _coerce_float(r.get("glucose"))
        d["glucose_band"] = _glucose_band(g)
        day = r.get("day_id")
        t = _coerce_float(r.get("time_min")) or 0.0
        mt = _meal_times_for_day(str(day) if day else None, meal_index)
        if mt:
            d["meal_phase"] = _meal_phase_label(t, mt[0], mt[1], mt[2])
        else:
            d["meal_phase"] = "not available"
        out.append(d)
    return out


def _glucose_band_aggregate(
    annotated: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    controllers = sorted({str(r.get("controller")) for r in annotated})
    for ctrl in controllers:
        for band in GLUCOSE_BAND_LABELS:
            slice_r = [
                r
                for r in annotated
                if str(r.get("controller")) == ctrl
                and r.get("glucose_band") == band
            ]
            if not slice_r:
                continue
            glu = _finite_vals(r.get("glucose") for r in slice_r)
            bas = _finite_vals(_delivered_basal_step(r) for r in slice_r)
            mic = _finite_vals(_delivered_micro_step(r) for r in slice_r)
            rew = _finite_vals(r.get("reward") for r in slice_r)
            ins = [
                _step_insulin_u(r)
                for r in slice_r
                if _step_insulin_u(r) is not None
            ]
            out.append(
                {
                    "controller": ctrl,
                    "glucose_band": band,
                    "n_steps": len(slice_r),
                    "mean_glucose": _mean_std(glu)[0],
                    "mean_basal": _mean_std(bas)[0] if bas else float("nan"),
                    "median_basal": float(np.median(bas)) if bas else float("nan"),
                    "mean_micro_bolus": _mean_std(mic)[0] if mic else float("nan"),
                    "median_micro_bolus": float(np.median(mic)) if mic else float("nan"),
                    "total_insulin_band_U": float(sum(ins)) if ins else float("nan"),
                    "mean_step_reward": _mean_std(rew)[0] if rew else float("nan"),
                }
            )
    return out


def _meal_phase_aggregate(
    annotated: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    controllers = sorted({str(r.get("controller")) for r in annotated})
    for ctrl in controllers:
        for phase in MEAL_PHASE_ORDER:
            slice_r = [
                r
                for r in annotated
                if str(r.get("controller")) == ctrl and r.get("meal_phase") == phase
            ]
            if not slice_r:
                continue
            glu = _finite_vals(r.get("glucose") for r in slice_r)
            bas = _finite_vals(_delivered_basal_step(r) for r in slice_r)
            mic = _finite_vals(_delivered_micro_step(r) for r in slice_r)
            rew = _finite_vals(r.get("reward") for r in slice_r)
            ins = [
                float(x)
                for x in (_step_insulin_u(r) for r in slice_r)
                if x is not None
            ]
            gly = compute_zone_metrics_np(np.asarray(glu)) if glu else {}
            out.append(
                {
                    "controller": ctrl,
                    "meal_phase": phase,
                    "n_steps": len(slice_r),
                    "mean_glucose": _mean_std(glu)[0],
                    "TIR_70_180_pct": gly.get("TIR_70_180_pct", float("nan")),
                    "TBR_below_70_pct": gly.get("TBR_below_70_pct", float("nan")),
                    "TAR_above_180_pct": gly.get("TAR_above_180_pct", float("nan")),
                    "TAR_above_250_pct": gly.get("TAR_above_250_pct", float("nan")),
                    "mean_basal": _mean_std(bas)[0] if bas else float("nan"),
                    "mean_micro_bolus": _mean_std(mic)[0] if mic else float("nan"),
                    "total_insulin_phase_U": float(sum(ins)) if ins else float("nan"),
                    "mean_step_reward": _mean_std(rew)[0] if rew else float("nan"),
                }
            )
    return out


def compute_zone_metrics_np(glucose: np.ndarray) -> Dict[str, float]:
    """Step-level TIR/TBR/TAR for an array of glucose samples."""
    if glucose.size == 0:
        nan = float("nan")
        return {
            "TIR_70_180_pct": nan,
            "TBR_below_70_pct": nan,
            "TAR_above_180_pct": nan,
            "TAR_above_250_pct": nan,
        }
    return {
        "TIR_70_180_pct": float(
            100.0 * np.mean((glucose >= 70.0) & (glucose <= 180.0))
        ),
        "TBR_below_70_pct": float(100.0 * np.mean(glucose < 70.0)),
        "TAR_above_180_pct": float(100.0 * np.mean(glucose > 180.0)),
        "TAR_above_250_pct": float(100.0 * np.mean(glucose > 250.0)),
    }


def _patient_meta_maps(
    patients: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    warns: List[str] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for p in patients:
        pid = p.get("patient_id")
        if not pid:
            continue
        sp = p.get("sampled_population_values") or {}
        pp = p.get("patient_params") or {}
        by_id[str(pid)] = {
            "SIE": _coerce_float(sp.get("SIE")),
            "TmaxG": _coerce_float(pp.get("TmaxG")),
        }
    return by_id, warns


def _meal_day_meta(meals: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for d in meals:
        did = d.get("day_id")
        if not did:
            continue
        ml = d.get("meals") or []
        carb_sum = sum(float(m.get("carbs_g") or 0) for m in ml)
        times = [
            float(m["time_min"])
            for m in ml
            if _coerce_float(m.get("time_min")) is not None
        ]
        out[str(did)] = {
            "total_carbs_g": carb_sum,
            "mean_meal_time_min": float(np.mean(times)) if times else float("nan"),
        }
    return out


def _median_or_nan(vals: List[float]) -> float:
    fv = [v for v in vals if v is not None and math.isfinite(v)]
    if not fv:
        return float("nan")
    return float(np.median(fv))


def _subgroup_rows(
    per_episode_rows: Sequence[Mapping[str, Any]],
    per_step_rows: Sequence[Mapping[str, Any]],
    *,
    ppo_label: str,
    baseline_label: str,
    patients_path: Optional[Path],
    meals_path: Optional[Path],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    patients, pw = _load_json_list(patients_path)
    if pw:
        warnings.append(f"patient metadata: {pw}")
    meals, mw = _load_json_list(meals_path)
    if mw:
        warnings.append(f"meal metadata: {mw}")
    patient_map, _ = _patient_meta_maps(patients)
    meal_meta = _meal_day_meta(meals)

    scheduled_by_ep: Dict[Tuple[str, int], float ] = {}
    grouped = _group_steps_by_episode_ctrl(per_step_rows)
    for (ctrl, ep), steps in grouped.items():
        for s in steps:
            sch = _coerce_float(s.get("scheduled_basal_u_per_h"))
            if sch is not None:
                scheduled_by_ep[(ctrl, ep)] = float(sch)
                break

    sie_vals = [v["SIE"] for v in patient_map.values() if v.get("SIE") is not None]
    tmax_vals = [v["TmaxG"] for v in patient_map.values() if v.get("TmaxG") is not None]
    carb_vals = [v["total_carbs_g"] for v in meal_meta.values() if math.isfinite(v["total_carbs_g"])]
    time_vals = [
        v["mean_meal_time_min"]
        for v in meal_meta.values()
        if math.isfinite(v["mean_meal_time_min"])
    ]
    sie_mid = _median_or_nan([float(x) for x in sie_vals if x is not None])
    tmax_mid = _median_or_nan([float(x) for x in tmax_vals if x is not None])
    carb_mid = _median_or_nan([float(x) for x in carb_vals])
    time_mid = _median_or_nan([float(x) for x in time_vals])

    def want_subgroup(name: str) -> Optional[Callable[[str, str], bool]]:
        if name == "insulin_sensitive_patients":
            if not math.isfinite(sie_mid):
                return None
            return lambda pid, _: (
                patient_map.get(pid, {}).get("SIE") is not None
                and float(patient_map[pid]["SIE"]) >= sie_mid
            )
        if name == "insulin_resistant_patients":
            if not math.isfinite(sie_mid):
                return None
            return lambda pid, _: (
                patient_map.get(pid, {}).get("SIE") is not None
                and float(patient_map[pid]["SIE"]) < sie_mid
            )
        if name == "fast_meal_absorption_patients":
            if not math.isfinite(tmax_mid):
                return None
            return lambda pid, _: (
                patient_map.get(pid, {}).get("TmaxG") is not None
                and float(patient_map[pid]["TmaxG"]) <= tmax_mid
            )
        if name == "slow_meal_absorption_patients":
            if not math.isfinite(tmax_mid):
                return None
            return lambda pid, _: (
                patient_map.get(pid, {}).get("TmaxG") is not None
                and float(patient_map[pid]["TmaxG"]) > tmax_mid
            )
        if name == "high_basal_requirement_patients":
            return None
        if name == "low_basal_requirement_patients":
            return None
        if name == "high_carb_days":
            if not math.isfinite(carb_mid):
                return None
            return lambda _, did: meal_meta.get(str(did), {}).get(
                "total_carbs_g", -1
            ) >= carb_mid
        if name == "low_carb_days":
            if not math.isfinite(carb_mid):
                return None
            return lambda _, did: meal_meta.get(str(did), {}).get(
                "total_carbs_g", 1e9
            ) < carb_mid
        if name == "early_meal_days":
            if not math.isfinite(time_mid):
                return None
            return lambda _, did: meal_meta.get(str(did), {}).get(
                "mean_meal_time_min", 1e9
            ) < time_mid
        if name == "late_meal_days":
            if not math.isfinite(time_mid):
                return None
            return lambda _, did: meal_meta.get(str(did), {}).get(
                "mean_meal_time_min", -1
            ) >= time_mid
        return None

    # Simplify high/low basal: use per-episode scheduled basal vs median of episodes
    bas_by_ep_ppo: Dict[int, float] = {}
    for (c, ep), v in scheduled_by_ep.items():
        if c == ppo_label and math.isfinite(v):
            bas_by_ep_ppo[ep] = float(v)
    bas_median_eps = _median_or_nan(list(bas_by_ep_ppo.values()))

    def _fix_basal_high(pid: str, did: str) -> bool:
        for r in per_episode_rows:
            if (
                str(r.get("controller")) == ppo_label
                and str(r.get("patient_id")) == pid
                and str(r.get("day_id")) == did
            ):
                ei = _coerce_int(r.get("episode_index"))
                if ei is None:
                    return False
                v = bas_by_ep_ppo.get(ei)
                return (
                    v is not None
                    and math.isfinite(v)
                    and math.isfinite(bas_median_eps)
                    and v >= bas_median_eps
                )
        return False

    def _fix_basal_low(pid: str, did: str) -> bool:
        for r in per_episode_rows:
            if (
                str(r.get("controller")) == ppo_label
                and str(r.get("patient_id")) == pid
                and str(r.get("day_id")) == did
            ):
                ei = _coerce_int(r.get("episode_index"))
                if ei is None:
                    return False
                v = bas_by_ep_ppo.get(ei)
                return (
                    v is not None
                    and math.isfinite(v)
                    and math.isfinite(bas_median_eps)
                    and v < bas_median_eps
                )
        return False

    subgroup_defs: List[Tuple[str, Callable[[str, str], bool]]] = []
    for label, key in (
        ("insulin_sensitive_patients", "insulin_sensitive_patients"),
        ("insulin_resistant_patients", "insulin_resistant_patients"),
        ("fast_meal_absorption_patients", "fast_meal_absorption_patients"),
        ("slow_meal_absorption_patients", "slow_meal_absorption_patients"),
        ("high_basal_requirement_patients", "high_basal_requirement_patients"),
        ("low_basal_requirement_patients", "low_basal_requirement_patients"),
        ("high_carb_days", "high_carb_days"),
        ("low_carb_days", "low_carb_days"),
        ("early_meal_days", "early_meal_days"),
        ("late_meal_days", "late_meal_days"),
    ):
        fn = want_subgroup(key)
        if fn is None:
            if key in (
                "high_basal_requirement_patients",
                "low_basal_requirement_patients",
            ):
                if not math.isfinite(bas_median_eps) or not bas_by_ep_ppo:
                    warnings.append(
                        f"Skipping subgroup {label}: scheduled_basal_u_per_h "
                        "not available in per-step data (re-run evaluation)."
                    )
                    continue
                if key == "high_basal_requirement_patients":
                    subgroup_defs.append((label, _fix_basal_high))
                else:
                    subgroup_defs.append((label, _fix_basal_low))
                continue
            warnings.append(
                f"Skipping subgroup {label}: insufficient metadata in "
                f"patient/meal JSON files."
            )
            continue
        subgroup_defs.append((label, fn))

    rows_out: List[Dict[str, Any]] = []
    for sg_name, pred in subgroup_defs:
        idxs: Set[int] = set()
        for r in per_episode_rows:
            if str(r.get("controller")) != ppo_label:
                continue
            pid = str(r.get("patient_id") or "")
            did = str(r.get("day_id") or "")
            ei = _coerce_int(r.get("episode_index"))
            if ei is None:
                continue
            try:
                ok = pred(pid, did)
            except Exception:
                ok = False
            if ok:
                idxs.add(ei)
        pr = _summarize_episode_subset(
            [r for r in per_episode_rows if str(r.get("controller")) == ppo_label],
            idxs,
        )
        br = _summarize_episode_subset(
            [r for r in per_episode_rows if str(r.get("controller")) == baseline_label],
            idxs,
        )
        rows_out.append(
            {
                "subgroup": sg_name,
                "n_episodes": pr.get("n_episodes", 0),
                "ppo_mean_reward": pr.get("mean_reward"),
                "ppo_TIR70_180": pr.get("mean_TIR_70_180"),
                "ppo_TIR70_250": pr.get("mean_TIR_70_250"),
                "ppo_TBR70": pr.get("mean_TBR_below_70"),
                "ppo_TBR54": pr.get("mean_TBR_below_54"),
                "ppo_TAR180": pr.get("mean_TAR_above_180"),
                "ppo_TAR250": pr.get("mean_TAR_above_250"),
                "ppo_mean_g": pr.get("mean_glucose"),
                "ppo_tdi": pr.get("mean_total_daily_insulin"),
                "ppo_fail": pr.get("failure_rate"),
                "baseline_mean_reward": br.get("mean_reward"),
                "baseline_TIR70_180": br.get("mean_TIR_70_180"),
                "baseline_TIR70_250": br.get("mean_TIR_70_250"),
                "baseline_TBR70": br.get("mean_TBR_below_70"),
                "baseline_TBR54": br.get("mean_TBR_below_54"),
                "baseline_TAR180": br.get("mean_TAR_above_180"),
                "baseline_TAR250": br.get("mean_TAR_above_250"),
                "baseline_mean_g": br.get("mean_glucose"),
                "baseline_tdi": br.get("mean_total_daily_insulin"),
                "baseline_fail": br.get("failure_rate"),
            }
        )
    return rows_out, warnings


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    headers = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow({h: r.get(h, "") for h in headers})
    return path


def _exec_summary_text(
    ppo_agg: Mapping[str, Any],
    base_agg: Mapping[str, Any],
) -> str:
    parts: List[str] = []
    tir_d = (_coerce_float(ppo_agg.get("mean_TIR_70_180")) or 0) - (
        _coerce_float(base_agg.get("mean_TIR_70_180")) or 0
    )
    tar_d = (_coerce_float(ppo_agg.get("mean_TAR_above_180")) or 0) - (
        _coerce_float(base_agg.get("mean_TAR_above_180")) or 0
    )
    tbr_d = (_coerce_float(ppo_agg.get("mean_TBR_below_70")) or 0) - (
        _coerce_float(base_agg.get("mean_TBR_below_70")) or 0
    )
    ins_d = (_coerce_float(ppo_agg.get("mean_total_daily_insulin")) or 0) - (
        _coerce_float(base_agg.get("mean_total_daily_insulin")) or 0
    )
    if tir_d > 1.0:
        parts.append("PPO increased TIR 70–180 meaningfully versus baseline.")
    elif tir_d < -1.0:
        parts.append("PPO reduced TIR 70–180 relative to baseline.")
    else:
        parts.append("PPO achieved similar TIR 70–180 to baseline.")
    if tar_d < -1.0:
        parts.append("Hyperglycemia exposure (TAR >180) was lower with PPO.")
    elif tar_d > 1.0:
        parts.append("Hyperglycemia exposure (TAR >180) was higher with PPO.")
    if tbr_d < -0.5:
        parts.append("Time below 70 mg/dL was reduced under PPO.")
    elif tbr_d > 0.5:
        parts.append("Time below 70 mg/dL increased under PPO.")
    if abs(ins_d) > 1.0:
        parts.append(
            "Total daily insulin was "
            f"{'higher' if ins_d > 0 else 'lower'} with PPO "
            f" (mean Δ ≈ {ins_d:.2f} U/day)."
        )
    else:
        parts.append("Total daily insulin was broadly similar between arms.")
    return " ".join(parts)


def _plot_hist_multi(
    path: Path,
    *,
    by_ctrl: Dict[str, List[float]],
    title: str,
    xlabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for i, (lab, vals) in enumerate(sorted(by_ctrl.items())):
        if not vals:
            continue
        ax.hist(
            vals,
            bins=20,
            alpha=0.55,
            label=str(lab),
            color=colors[i % len(colors)],
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_conditional_bar(
    path: Path,
    *,
    labels: Sequence[str],
    series: Dict[str, List[float]],
    title: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(labels))
    width = 0.8 / max(len(series), 1)
    for i, (lab, ys) in enumerate(sorted(series.items())):
        offset = (i - (len(series) - 1) / 2.0) * width
        ax.bar(x + offset, ys, width, label=str(lab))
    ax.set_xticks(x)
    ax.set_xticklabels(list(labels), rotation=25, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_mean_curve(
    path: Path,
    *,
    per_step: Sequence[Mapping[str, Any]],
    field: str,
    title: str,
    ylabel: str,
    conv_to_hours: bool = True,
) -> None:
    by_cs: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in per_step:
        c = str(r.get("controller"))
        st = _coerce_int(r.get("step"))
        v = _coerce_float(r.get(field))
        if st is None or v is None:
            continue
        by_cs[c][st].append(float(v))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for ctrl in sorted(by_cs):
        sts = sorted(by_cs[ctrl])
        xs = [(s - 1) * (5.0 / 60.0) for s in sts] if conv_to_hours else sts
        ys = [float(np.mean(by_cs[ctrl][s])) for s in sts]
        if ys:
            ax.plot(xs, ys, lw=1.4, label=ctrl)
    ax.set_title(title)
    ax.set_xlabel("Time (h)" if conv_to_hours else "Step")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_trajectory_episode(
    path: Path,
    *,
    per_step: Sequence[Mapping[str, Any]],
    episode_index: int,
    controllers: Sequence[str],
    meal_times_min: Optional[Sequence[float]],
    title_suffix: str,
) -> None:
    fig, axes = plt.subplots(
        5,
        1,
        figsize=(11, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0, 1.0, 1.0, 1.0]},
    )
    ax_g, ax_mc, ax_iob, ax_bas, ax_mic = axes
    for ctrl in controllers:
        pts = [
            r
            for r in per_step
            if str(r.get("controller")) == ctrl
            and _coerce_int(r.get("episode_index")) == episode_index
        ]
        pts.sort(key=lambda r: int(r.get("step") or 0))
        t = [
            (float(_coerce_float(r.get("time_min")) or 0.0)) / 60.0 for r in pts
        ]
        tg: List[float] = []
        tt_g: List[float] = []
        for ti, r in zip(t, pts):
            gi = _coerce_float(r.get("glucose"))
            if gi is not None and math.isfinite(gi):
                tt_g.append(ti)
                tg.append(float(gi))
        if tt_g:
            ax_g.plot(tt_g, tg, lw=1.2, label=ctrl)
        mc = [_coerce_float(r.get("meal_carbs")) for r in pts]
        if t and mc and len(t) == len(mc):
            ax_mc.step(
                t,
                [float(m or 0.0) for m in mc],
                where="post",
                lw=1.0,
                label=f"{ctrl} announced carbs (g)",
            )
        iobs = [_coerce_float(r.get("iob")) for r in pts]
        if t and iobs and len(t) == len(iobs) and all(
            x is not None for x in iobs
        ):
            ax_iob.plot(t, [float(x) for x in iobs], lw=1.0, label=f"{ctrl} IOB")
        tins = [_coerce_float(r.get("total_insulin_u_this_step")) for r in pts]
        if t and tins and len(t) == len(tins) and any(
            x is not None for x in tins
        ):
            ax_iob.plot(
                t,
                [float(x or 0.0) for x in tins],
                ls="--",
                lw=0.9,
                alpha=0.8,
                label=f"{ctrl} insulin/step (U)",
            )
        bas = [float(_delivered_basal_step(r) or 0.0) for r in pts]
        mic = [float(_delivered_micro_step(r) or 0.0) for r in pts]
        if t and bas and len(t) == len(bas):
            ax_bas.plot(t, bas, lw=1.0, label=ctrl)
        if t and mic and len(t) == len(mic):
            ax_mic.plot(t, mic, lw=1.0, label=ctrl)
    for thr in (54, 70, 180, 250):
        ax_g.axhline(thr, color="#999", ls="--", lw=0.8)
    if meal_times_min:
        for mt in meal_times_min:
            x = float(mt) / 60.0
            for ax in axes:
                ax.axvline(x, color="#cccc33", ls=":", lw=1.0)
    rx = [
        r
        for r in per_step
        if str(r.get("controller")) == controllers[0]
        and _coerce_int(r.get("episode_index")) == episode_index
    ]
    tr = sum(float(_coerce_float(r.get("reward")) or 0.0) for r in rx)
    ax_g.set_ylabel("Glucose (mg/dL)")
    ax_g.set_title(
        f"Episode {episode_index} — {title_suffix} "
        f"({controllers[0]} cumulative reward ≈ {tr:.3f})"
    )
    ax_g.legend(loc="upper right", fontsize=7)
    ax_mc.set_ylabel("Meal carbs (g)")
    ax_mc.legend(loc="upper right", fontsize=6)
    ax_iob.set_ylabel("IOB / insulin U")
    ax_iob.legend(loc="upper right", fontsize=6)
    ax_bas.set_ylabel("Basal mult.")
    ax_bas.legend(loc="upper right", fontsize=6)
    ax_mic.set_ylabel("Micro-bolus (U)")
    ax_mic.set_xlabel("Time (h)")
    ax_mic.legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _pick_representative_episodes(
    ppo_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Optional[int]]:
    def argext(key: str, *, biggest: bool) -> Optional[int]:
        cand: List[Tuple[int, float]] = []
        for r in ppo_rows:
            idx = _coerce_int(r.get("episode_index"))
            v = _coerce_float(r.get(key))
            if idx is None or v is None:
                continue
            cand.append((idx, float(v)))
        if not cand:
            return None
        cand.sort(key=lambda x: x[1], reverse=biggest)
        return cand[0][0]

    tirs = [
        (_coerce_int(r.get("episode_index")), _coerce_float(r.get("TIR_70_180_pct")))
        for r in ppo_rows
    ]
    tirs_f = [(i, float(v)) for i, v in tirs if i is not None and v is not None]
    high = argext("TIR_70_180_pct", biggest=True)
    hypo = argext("TBR_below_70_pct", biggest=True)
    hyper = argext("TAR_above_250_pct", biggest=True)
    failed = next(
        (
            _coerce_int(r.get("episode_index"))
            for r in ppo_rows
            if bool(r.get("abnormal_failure"))
        ),
        None,
    )
    median_ep = None
    if tirs_f:
        tirs_f.sort(key=lambda x: x[1])
        median_ep = tirs_f[len(tirs_f) // 2][0]
    return {
        "high_tir": high,
        "median_tir": median_ep,
        "hypo_heavy": hypo,
        "hyper_heavy": hyper,
        "failed": failed,
    }


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_lines: List[str] = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(c))}</td>" for c in row)
        body_lines.append(f"<tr>{cells}</tr>")
    return (
        "<table border='1' cellpadding='4' cellspacing='0'>"
        f"<thead><tr>{head}</tr></thead><tbody>"
        + "".join(body_lines)
        + "</tbody></table>"
    )


def _plot_mean_insulin_delivered(
    path: Path,
    *,
    per_step: Sequence[Mapping[str, Any]],
    title: str,
) -> None:
    by_cs: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in per_step:
        c = str(r.get("controller"))
        st = _coerce_int(r.get("step"))
        u = _step_insulin_u(r)
        if st is None or u is None:
            continue
        by_cs[c][st].append(float(u))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for ctrl in sorted(by_cs):
        sts = sorted(by_cs[ctrl])
        xs = [(s - 1) * (5.0 / 60.0) for s in sts]
        ys = [float(np.mean(by_cs[ctrl][s])) for s in sts]
        if ys:
            ax.plot(xs, ys, lw=1.4, label=ctrl)
    ax.set_title(title)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Mean insulin / 5-min step (U)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def generate_diagnostic_evaluation_report(
    *,
    output_dir: Union[str, Path],
    per_step_rows: Sequence[Mapping[str, Any]],
    per_episode_rows: Sequence[Mapping[str, Any]],
    aggregate_payload: Mapping[str, Any],
    metadata: Mapping[str, Any],
    ppo_label: str = DEFAULT_PPO_LABEL,
    baseline_label: str = DEFAULT_BASELINE_LABEL,
    patients_json_path: Optional[Path] = None,
    meal_days_json_path: Optional[Path] = None,
) -> DiagnosticResult:
    """Write HTML + CSVs + diagnostic PNG plots under ``output_dir``."""
    out_dir = Path(output_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_diagnostic_tabular_bundle(
        per_step_rows=per_step_rows,
        per_episode_rows=per_episode_rows,
        aggregate_payload=aggregate_payload,
        ppo_label=ppo_label,
        baseline_label=baseline_label,
        patients_json_path=patients_json_path,
        meal_days_json_path=meal_days_json_path,
    )
    warns = bundle.warnings
    controllers_ordered = bundle.controllers_ordered
    ppo_agg = bundle.ppo_agg
    base_agg = bundle.base_agg
    meal_index = bundle.meal_index
    by_ps_ep = bundle.by_ps_ep
    exp_rows = bundle.exp_rows
    comp_rew = bundle.comp_rew
    rew_rows = bundle.rew_rows
    cat_rows = bundle.cat_rows
    ins_rows = bundle.ins_rows
    band_rows = bundle.band_rows
    phase_rows = bundle.phase_rows
    sub_rows = bundle.sub_rows

    csv_paths: Dict[str, Path] = {
        "expanded_aggregate": _write_csv(
            out_dir / CSV_EXPANDED_AGGREGATE, exp_rows
        )
    }
    csv_rew_out: List[Dict[str, Any]] = []
    for r in rew_rows:
        d: Dict[str, Any] = {"component": r["component"]}
        for c in comp_rew:
            d[f"{c}_mean"] = r.get(f"{c}_mean", "")
            d[f"{c}_std"] = r.get(f"{c}_std", "")
        d["difference"] = r.get("difference", "")
        csv_rew_out.append(d)
    csv_paths["reward_components"] = _write_csv(
        out_dir / CSV_REWARD_COMPONENTS, csv_rew_out
    )
    csv_paths["category_reward"] = _write_csv(
        out_dir / CSV_CATEGORY_REWARD, cat_rows
    )
    csv_paths["insulin_action"] = _write_csv(
        out_dir / CSV_INSULIN_ACTION, ins_rows
    )
    csv_paths["glucose_bands"] = _write_csv(
        out_dir / CSV_GLUCOSE_BANDS, band_rows
    )
    csv_paths["meal_phases"] = _write_csv(
        out_dir / CSV_MEAL_PHASE, phase_rows
    )
    csv_paths["subgroups"] = _write_csv(out_dir / CSV_SUBGROUPS, sub_rows)

    plot_paths: Dict[str, Path] = {}

    def safe_plot(name: str, fn: Any) -> None:
        try:
            fn()
            pth = plots_dir / name
            if pth.is_file():
                plot_paths[name] = pth
        except Exception as exc:
            warns.append(f"plot {name}: {type(exc).__name__}: {exc}")

    def hist_metric(key: str, title: str, xlab: str, fn: str) -> None:
        data = {
            c: _filter_finite(r.get(key) for r in by_ps_ep.get(c, []))
            for c in controllers_ordered
        }

        def _go() -> None:
            _plot_hist_multi(
                plots_dir / fn, by_ctrl=data, title=title, xlabel=xlab
            )

        safe_plot(fn, _go)

    hist_metric(
        "total_reward",
        "Episode total reward",
        "Reward",
        "diag_dist_episode_reward.png",
    )
    hist_metric(
        "TIR_70_180_pct",
        "TIR 70–180 distribution",
        "%",
        "diag_dist_tir_70_180.png",
    )
    hist_metric(
        "TIR_70_250_pct",
        "TIR 70–250 distribution",
        "%",
        "diag_dist_tir_70_250.png",
    )
    hist_metric(
        "TBR_below_70_pct",
        "TBR <70 distribution",
        "%",
        "diag_dist_tbr_below_70.png",
    )
    hist_metric(
        "TAR_above_250_pct",
        "TAR >250 distribution",
        "%",
        "diag_dist_tar_above_250.png",
    )
    hist_metric(
        "mean_glucose",
        "Mean glucose per episode",
        "mg/dL",
        "diag_dist_mean_glucose.png",
    )
    hist_metric(
        "total_daily_insulin",
        "Total daily insulin",
        "U",
        "diag_dist_total_insulin.png",
    )

    def step_hist(resolver: Any, title: str, xlab: str, fn: str) -> None:
        data: Dict[str, List[float]] = {c: [] for c in controllers_ordered}
        for r in per_step_rows:
            c = str(r.get("controller"))
            if c not in data:
                continue
            v = resolver(r)
            if v is not None and math.isfinite(float(v)):
                data[c].append(float(v))

        def _go() -> None:
            _plot_hist_multi(
                plots_dir / fn, by_ctrl=data, title=title, xlabel=xlab
            )

        safe_plot(fn, _go)

    step_hist(
        _delivered_basal_step,
        "Basal multiplier (pooled steps)",
        "Multiplier",
        "diag_dist_basal_multiplier.png",
    )
    step_hist(
        _delivered_micro_step,
        "Micro-bolus (pooled steps)",
        "U",
        "diag_dist_micro_bolus.png",
    )

    def _band_bar(fn: str, field: str, ylab: str) -> None:
        series = {c: [] for c in controllers_ordered}
        for b in GLUCOSE_BAND_LABELS:
            for c in controllers_ordered:
                hit = next(
                    (
                        r
                        for r in band_rows
                        if r.get("glucose_band") == b
                        and r.get("controller") == c
                    ),
                    None,
                )
                v = _coerce_float(hit.get(field)) if hit else None
                series[c].append(float(v) if v is not None else float("nan"))

        def _go() -> None:
            _plot_conditional_bar(
                plots_dir / fn,
                labels=GLUCOSE_BAND_LABELS,
                series=series,
                title="Mean "
                + ylab
                + " by glucose band (mg/dL at step onset)",
                ylabel=ylab,
            )

        safe_plot(fn, _go)

    _band_bar(
        "diag_band_mean_basal.png", "mean_basal", "Basal multiplier"
    )
    _band_bar(
        "diag_band_mean_micro.png",
        "mean_micro_bolus",
        "Micro-bolus (U)",
    )

    phase_nonempty = [p for p in MEAL_PHASE_ORDER if any(
        r.get("meal_phase") == p for r in phase_rows
    )]

    def _phase_bar(fn: str, field: str, ylab: str) -> None:
        series = {c: [] for c in controllers_ordered}
        for ph in phase_nonempty:
            for c in controllers_ordered:
                hit = next(
                    (
                        r
                        for r in phase_rows
                        if r.get("meal_phase") == ph
                        and r.get("controller") == c
                    ),
                    None,
                )
                v = _coerce_float(hit.get(field)) if hit else None
                series[c].append(float(v) if v is not None else float("nan"))

        def _go() -> None:
            _plot_conditional_bar(
                plots_dir / fn,
                labels=phase_nonempty,
                series=series,
                title="Mean "
                + ylab
                + " by meal / time phase",
                ylabel=ylab,
            )

        safe_plot(fn, _go)

    _phase_bar(
        "diag_phase_mean_basal.png", "mean_basal", "Basal multiplier"
    )
    _phase_bar(
        "diag_phase_mean_micro.png", "mean_micro_bolus", "Micro-bolus (U)"
    )

    safe_plot(
        "diag_mean_glucose_curve.png",
        lambda: _plot_mean_curve(
            plots_dir / "diag_mean_glucose_curve.png",
            per_step=list(per_step_rows),
            field="glucose",
            title="Mean glucose vs time of day (test-set average)",
            ylabel="Glucose (mg/dL)",
        ),
    )
    safe_plot(
        "diag_mean_insulin_curve.png",
        lambda: _plot_mean_insulin_delivered(
            plots_dir / "diag_mean_insulin_curve.png",
            per_step=list(per_step_rows),
            title="Mean delivered insulin per 5-min step",
        ),
    )

    ppo_eps_list = by_ps_ep.get(ppo_label, [])
    reps = _pick_representative_episodes(ppo_eps_list)
    traj_specs = (
        ("high_tir", reps["high_tir"], "high-performing (PPO TIR)"),
        ("median_tir", reps["median_tir"], "median-performing (PPO TIR)"),
        ("hypo", reps["hypo_heavy"], "hypo-heavy (max TBR <70)"),
        ("hyper", reps["hyper_heavy"], "hyper-heavy (max TAR >250)"),
        ("failed", reps["failed"], "failed (if any)"),
    )
    for key, ep_idx, caption in traj_specs:
        if ep_idx is None:
            continue
        day_rec = next(
            (
                r
                for r in ppo_eps_list
                if _coerce_int(r.get("episode_index")) == int(ep_idx)
            ),
            None,
        )
        did = str(day_rec.get("day_id")) if day_rec and day_rec.get("day_id") else ""
        mtup = _meal_times_for_day(did, meal_index) if did else None
        meal_lines = [mtup[0], mtup[1], mtup[2]] if mtup else None
        fn = f"diag_traj_ep{ep_idx}_{key}.png"

        def _go(
            epi: int = int(ep_idx),
            cap: str = caption,
            ml: Optional[Sequence[float]] = meal_lines,
            fname: str = fn,
        ) -> None:
            _plot_trajectory_episode(
                plots_dir / fname,
                per_step=per_step_rows,
                episode_index=epi,
                controllers=[
                    x for x in (ppo_label, baseline_label) if x in by_ps_ep
                ],
                meal_times_min=ml,
                title_suffix=cap,
            )

        safe_plot(fn, lambda g=_go: g())

    def _fmt_pct_cell(v: Any) -> str:
        x = _coerce_float(v)
        return f"{x:.2f}%" if x is not None else "n/a"

    def _fmt_g(v: Any) -> str:
        x = _coerce_float(v)
        return f"{x:.1f}" if x is not None else "n/a"

    exec_body: List[Sequence[Any]] = []
    has_base = bundle.has_base
    if has_base:
        exec_body = [
            ("TIR 70–180", _fmt_pct_cell(ppo_agg.get("mean_TIR_70_180")), _fmt_pct_cell(base_agg.get("mean_TIR_70_180"))),
            ("TIR 70–250", _fmt_pct_cell(ppo_agg.get("mean_TIR_70_250")), _fmt_pct_cell(base_agg.get("mean_TIR_70_250"))),
            ("TBR <70", _fmt_pct_cell(ppo_agg.get("mean_TBR_below_70")), _fmt_pct_cell(base_agg.get("mean_TBR_below_70"))),
            ("TBR <54", _fmt_pct_cell(ppo_agg.get("mean_TBR_below_54")), _fmt_pct_cell(base_agg.get("mean_TBR_below_54"))),
            ("TAR >180", _fmt_pct_cell(ppo_agg.get("mean_TAR_above_180")), _fmt_pct_cell(base_agg.get("mean_TAR_above_180"))),
            ("TAR >250", _fmt_pct_cell(ppo_agg.get("mean_TAR_above_250")), _fmt_pct_cell(base_agg.get("mean_TAR_above_250"))),
            ("Mean glucose (mg/dL)", _fmt_g(ppo_agg.get("mean_glucose")), _fmt_g(base_agg.get("mean_glucose"))),
            (
                "Mean episode reward",
                f"{ppo_agg.get('mean_episode_reward', 'n/a')}",
                f"{base_agg.get('mean_episode_reward', 'n/a')}",
            ),
            (
                "Total daily insulin (U)",
                f"{ppo_agg.get('mean_total_daily_insulin', 'n/a')}",
                f"{base_agg.get('mean_total_daily_insulin', 'n/a')}",
            ),
            (
                "Failure rate",
                _fmt_pct_cell(ppo_agg.get("failure_rate_percent")),
                _fmt_pct_cell(base_agg.get("failure_rate_percent")),
            ),
        ]
    else:
        exec_body = [
            ("TIR 70–180", _fmt_pct_cell(ppo_agg.get("mean_TIR_70_180")), ""),
            ("Mean episode reward", str(ppo_agg.get("mean_episode_reward", "n/a")), ""),
        ]

    exec_tbl = _html_table(
        ("Metric", ppo_label, baseline_label if has_base else ""),
        exec_body,
    )
    interp = (
        _exec_summary_text(ppo_agg, base_agg)
        if has_base
        else "Baseline controller not available for comparison."
    )

    def _cell_mean_sd(r: Mapping[str, Any], c: str) -> str:
        m = r.get(f"{c}_mean")
        s = r.get(f"{c}_std")
        if isinstance(m, str):
            return m
        if isinstance(m, (int, float)) and isinstance(s, (int, float)):
            if math.isfinite(float(m)) and math.isfinite(float(s)):
                return _fmt_mean_pm_std(float(m), float(s))
            if math.isfinite(float(m)):
                return f"{float(m):.4f}"
        return "not available"

    rew_body: List[Tuple[Any, ...]] = []
    for r in rew_rows:
        row: List[Any] = [r["component"]]
        for c in comp_rew:
            row.append(_cell_mean_sd(r, c))
        row.append(str(r.get("difference", "")))
        rew_body.append(tuple(row))

    rew_tbl_html = _html_table(
        ("Component",)
        + tuple(f"{c} (mean ± SD)" for c in comp_rew)
        + ("Difference",),
        rew_body,
    )

    warn_html = (
        "<h3>Warnings</h3><ul>"
        + "".join(f"<li>{html.escape(w)}</li>" for w in warns)
        + "</ul>"
        if warns
        else ""
    )
    imgs = sorted(plot_paths.values(), key=lambda p: p.name)
    img_sec = "".join(
        f'<figure style="margin:1em 0"><img src="plots/{html.escape(p.name)}" '
        f'alt="{html.escape(p.name)}" style="max-width:100%" />'
        f'<figcaption style="font-size:0.9em">{html.escape(p.name)}</figcaption></figure>'
        for p in imgs
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Diagnostic evaluation report</title>
<style>
body {{ font-family: Georgia, serif; margin: 2em; max-width: 1200px; }}
h1,h2,h3 {{ font-family: Helvetica, Arial, sans-serif; }}
caption {{ caption-side:bottom; font-size:0.9em; margin-top:0.5em; }}
</style></head><body>
<h1>Diagnostic test-set evaluation report</h1>
<p><strong>Model:</strong> {html.escape(str(metadata.get("model_path", "")))}<br/>
<strong>Output directory:</strong> {html.escape(str(out_dir))}</p>
{warn_html}
<h2>1. Executive summary</h2>
{exec_tbl}
<p><em>Automated interpretation.</em> {html.escape(interp)}</p>
<h2>2. Expanded aggregate metrics (CSV: {html.escape(CSV_EXPANDED_AGGREGATE)})</h2>
<p>Distributions include mean, SD, median, IQR, min, and max per controller. See CSV for full tables.</p>
<h2>3. Reward decomposition</h2>
<p>Episode sums of per-step penalty <em>costs</em> (larger is worse for penalty components). See {html.escape(CSV_REWARD_COMPONENTS)}.</p>
{rew_tbl_html}
<h2>4. Reward by episode category</h2>
<p>Categories are defined from PPO trajectories; the same episode indices are used for the baseline arm. File: {html.escape(CSV_CATEGORY_REWARD)}.</p>
<h2>5. Insulin / action summary</h2>
<p>{html.escape(CSV_INSULIN_ACTION)}</p>
<h2>6. Glucose-band conditional behaviour</h2>
<p>{html.escape(CSV_GLUCOSE_BANDS)}</p>
<h2>7. Meal / time-phase behaviour</h2>
<p>{html.escape(CSV_MEAL_PHASE)}</p>
<h2>8. Patient / day subgroup analysis</h2>
<p>{html.escape(CSV_SUBGROUPS)}</p>
<h2>9. Figures</h2>
{img_sec}
<p style="margin-top:2em;color:#555;font-size:0.9em">Generated for thesis-style review. Shield-specific diagnostics are intentionally omitted.</p>
</body></html>"""
    html_path = out_dir / DIAGNOSTIC_HTML_FILENAME
    html_path.write_text(html_doc, encoding="utf-8")

    return DiagnosticResult(
        html_path=html_path,
        warnings=warns,
        csv_paths=csv_paths,
        plot_paths=plot_paths,
    )


__all__ = [
    "CSV_CATEGORY_REWARD",
    "CSV_EXPANDED_AGGREGATE",
    "CSV_GLUCOSE_BANDS",
    "CSV_INSULIN_ACTION",
    "CSV_MEAL_PHASE",
    "CSV_REWARD_COMPONENTS",
    "CSV_SUBGROUPS",
    "DIAGNOSTIC_HTML_FILENAME",
    "DiagnosticResult",
    "DiagnosticTabularBundle",
    "append_diagnostic_sections_to_markdown",
    "build_diagnostic_tabular_bundle",
    "compute_zone_metrics_np",
    "generate_diagnostic_evaluation_report",
    "iter_diagnostic_pdf_tables",
]
