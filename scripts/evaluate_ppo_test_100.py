"""Step 15 + 16: final test-set evaluation on 100 patient-days.

Evaluate the selected trained PPO checkpoint on the deterministic test
split (default: the first 100 stored patient-day pairs), evaluate the
fixed conservative baseline ``[0.8, 0.0]`` on the **same** patient-days,
and write per-step / per-episode / aggregate artefacts plus a markdown
report and matplotlib plots.

Run as::

    python scripts/evaluate_ppo_test_100.py
    python -m scripts.evaluate_ppo_test_100 --model-path path/to/best_validation_model.zip
    python -m scripts.evaluate_ppo_test_100 --use-latest --no-plots

Important: this script never trains the PPO model and never updates any
checkpoint on disk (``best_validation_model.zip``, ``latest_model.zip``,
``final_model.zip`` are all read-only here).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

# Allow ``python scripts/evaluate_ppo_test_100.py`` invocation.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.final_evaluation import (  # noqa: E402  (import after sys.path mutation)
    DEFAULT_BASELINE_ACTION,
    DEFAULT_BASELINE_LABEL,
    DEFAULT_N_TEST_EPISODES,
    DEFAULT_PPO_LABEL,
    EVAL_NOMINAL_EPISODE_LENGTH_STEPS,
    EvaluationOutputPaths,
    EvaluationTiming,
    PAIRED_EPISODE_DELTA_FIELDS,
    build_evaluation_metadata,
    build_final_test_100_pairs,
    compute_aggregate_deltas,
    compute_aggregate_metrics,
    ensure_test_split_has_enough_pairs,
    format_final_summary_banner,
    merge_paired_per_episode_deltas,
    resolve_evaluation_output_paths,
    run_final_evaluation,
    save_aggregate_csv,
    save_aggregate_json,
    save_evaluation_metadata,
    save_final_test_100_pairs_json,
    save_per_episode_csv,
    save_per_step_csv,
    validate_final_test_100_pairs,
)
from src.evaluation.diagnostic_report import (  # noqa: E402
    generate_diagnostic_evaluation_report,
)
from src.evaluation.final_report import (  # noqa: E402
    generate_all_plots,
    generate_markdown_summary,
    generate_pdf_report,
)
from src.rl.env_factory import (  # noqa: E402
    make_env,
)
from src.rl.ppo_config import (  # noqa: E402
    PPOConfig,
    default_ppo_config,
)
from src.rl.validation import FixedActionValidationModel  # noqa: E402

logger = logging.getLogger("scripts.evaluate_ppo_test_100")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


_DEFAULT_OUTPUT_DIR_NAME = "final_evaluation"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Final test-set evaluation: PPO checkpoint vs conservative "
            "baseline [0.8, 0.0] on 100 deterministic test patient-days. "
            "Read-only with respect to trained checkpoints."
        )
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help=(
            "Explicit path to the SB3 PPO model .zip to evaluate. When "
            "omitted, --experiment-dir + --use-latest / --use-final / the "
            "default best_validation_model.zip is used."
        ),
    )
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=None,
        help=(
            "Optional path to a Step-14 experiment directory (e.g. the "
            "5M cloud-final run). When set without --model-path, the "
            "default model is "
            "<experiment-dir>/checkpoints/best_validation_model.zip "
            "(or latest/final via --use-latest / --use-final)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Where to save final-evaluation artefacts. Defaults to "
            f"<experiment-dir>/{_DEFAULT_OUTPUT_DIR_NAME} when "
            "--experiment-dir is given, otherwise "
            f"./{_DEFAULT_OUTPUT_DIR_NAME}."
        ),
    )
    parser.add_argument(
        "--n-test-episodes",
        type=int,
        default=DEFAULT_N_TEST_EPISODES,
        help=(
            "Number of test patient-days to evaluate. Default = "
            f"{DEFAULT_N_TEST_EPISODES}."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override evaluation seed (defaults to PPOConfig.global_seed).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override PPO load device (e.g. 'cpu' or 'cuda').",
    )
    src_group = parser.add_mutually_exclusive_group()
    src_group.add_argument(
        "--use-latest",
        action="store_true",
        default=False,
        help=(
            "Use <experiment-dir>/checkpoints/latest_model.zip instead of "
            "best_validation_model.zip. Triggers a [FINAL EVAL WARNING]."
        ),
    )
    src_group.add_argument(
        "--use-final",
        action="store_true",
        default=False,
        help=(
            "Use <experiment-dir>/checkpoints/final_model.zip instead of "
            "best_validation_model.zip. Triggers a [FINAL EVAL WARNING]."
        ),
    )
    parser.add_argument(
        "--disable-baseline",
        action="store_true",
        default=False,
        help=(
            "Skip the conservative-baseline [0.8, 0.0] evaluation. "
            "Default is to evaluate the baseline on the same patient-days."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        default=False,
        help="Skip plot generation. The markdown report still references plots.",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        default=False,
        help="Skip markdown summary generation.",
    )
    parser.add_argument(
        "--no-diagnostic-report",
        action="store_true",
        default=False,
        help=(
            "Skip the extended diagnostic HTML report, extra CSV summaries, "
            "and diagnostic PNG plots (does not affect legacy markdown/PDF)."
        ),
    )
    parser.add_argument(
        "--compare-models",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Optional list of additional .zip checkpoints to evaluate. "
            "Each appears as its own controller in aggregates and CSVs."
        ),
    )
    parser.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=EVAL_NOMINAL_EPISODE_LENGTH_STEPS,
        help=(
            "Hard upper bound on per-episode step count (defaults to "
            f"{EVAL_NOMINAL_EPISODE_LENGTH_STEPS} = 24h x 60min / 5min). "
            "The env's own truncation usually fires first; this is a safety "
            "net for environments without a strict time limit."
        ),
    )
    parser.add_argument(
        "--no-action-logging",
        action="store_true",
        default=False,
        help=(
            "Disable the action/safety-logging wrapper for the evaluation "
            "env. Default is OFF: the per-step CSV produced by this script "
            "already records every action / shield / glucose field, so the "
            "wrapper would only duplicate output."
        ),
    )
    parser.add_argument(
        "--enable-action-logging",
        action="store_true",
        default=False,
        help=(
            "Force-enable the action/safety logging wrapper. Logs are "
            "written to <output-dir>/logs."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging for the evaluation script.",
    )
    return parser


# -----------------------------------------------------------------------------
# Model selection
# -----------------------------------------------------------------------------


def _resolve_model_path_and_source(
    args: argparse.Namespace,
) -> tuple[Path, str]:
    """Return ``(model_path, source_label)``.

    ``source_label`` is one of:

    - ``"best_validation"`` -- the spec'd default;
    - ``"latest"`` -- ``--use-latest`` flag;
    - ``"final"`` -- ``--use-final`` flag;
    - ``"manual"`` -- explicit ``--model-path``.
    """
    if args.model_path:
        path = Path(args.model_path)
        return path, "manual"

    if args.experiment_dir is None:
        raise FileNotFoundError(
            "Could not resolve PPO model path. Provide --model-path "
            "<file.zip> or --experiment-dir <experiment_root> so the "
            "default best_validation_model.zip can be located."
        )

    exp = Path(args.experiment_dir)
    ckpt_dir = exp / "checkpoints"
    if args.use_latest:
        return ckpt_dir / "latest_model.zip", "latest"
    if args.use_final:
        return ckpt_dir / "final_model.zip", "final"
    return ckpt_dir / "best_validation_model.zip", "best_validation"


def _print_non_best_model_warning(source_label: str) -> None:
    if source_label in ("latest", "final"):
        msg = (
            "[FINAL EVAL WARNING]\n"
            f"Using {source_label}/final model instead of best validation "
            "checkpoint.\nThis should be reported clearly in the final "
            "results."
        )
        print(msg, flush=True)
        logger.warning(
            "scripts.evaluate_ppo_test_100: %s",
            msg.replace("\n", " | "),
        )


def _read_best_validation_metadata(
    experiment_dir: Optional[str],
) -> tuple[Optional[float], Optional[int]]:
    """Return ``(best_validation_score, validation_checkpoint_timestep)``.

    Reads ``checkpoints/best_validation_metadata.json`` if present.
    """
    if not experiment_dir:
        return None, None
    meta_path = Path(experiment_dir) / "checkpoints" / "best_validation_metadata.json"
    if not meta_path.is_file():
        return None, None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    score = payload.get("best_validation_score_so_far") or payload.get("validation_score")
    ts = payload.get("num_timesteps") or payload.get("timestep")
    try:
        score_f = float(score) if score is not None else None
    except (TypeError, ValueError):
        score_f = None
    try:
        ts_i = int(ts) if ts is not None else None
    except (TypeError, ValueError):
        ts_i = None
    return score_f, ts_i


# -----------------------------------------------------------------------------
# Env / model construction
# -----------------------------------------------------------------------------


def _build_test_env_factory(
    config: PPOConfig,
    *,
    args: argparse.Namespace,
    log_dir: Optional[Path],
    pair_list_override: Optional[Sequence[Mapping[str, Any]]] = None,
):
    """Return a thunk that builds one frame-stacked test env."""
    if args.no_action_logging:
        use_action_logging = False
    elif args.enable_action_logging:
        use_action_logging = True
    else:
        # Default: keep the per-rank action-log files OFF; the per-step
        # CSV produced by this script already captures every action /
        # shield / glucose field.
        use_action_logging = False

    return make_env(
        config,
        split=str(config.observation.split_test or "test"),
        rank=0,
        n_envs=1,
        seed=int(config._effective_seed()),
        use_frame_stack=True,
        use_action_logging=use_action_logging,
        log_dir=log_dir if use_action_logging else None,
        pair_list_override=pair_list_override,
    )


def _validate_env_spaces(env: Any, expected_obs_dim: int) -> Dict[str, Any]:
    obs_space = getattr(env, "observation_space", None)
    act_space = getattr(env, "action_space", None)
    if obs_space is None or act_space is None:
        raise ValueError(
            "Test env is missing observation_space / action_space."
        )
    obs_shape = tuple(obs_space.shape or ())
    if obs_shape != (int(expected_obs_dim),):
        raise ValueError(
            f"Test env observation shape {obs_shape} != expected "
            f"({expected_obs_dim},). Make sure frame stacking is enabled."
        )
    act_shape = tuple(act_space.shape or ())
    if act_shape != (2,):
        raise ValueError(
            f"Test env action shape {act_shape} != expected (2,)."
        )
    import numpy as np

    low = np.asarray(act_space.low, dtype=np.float64).reshape(-1).tolist()
    high = np.asarray(act_space.high, dtype=np.float64).reshape(-1).tolist()
    return {
        "basal_multiplier_low": float(low[0]),
        "basal_multiplier_high": float(high[0]),
        "micro_bolus_low": float(low[1]),
        "micro_bolus_high": float(high[1]),
    }


def _load_ppo_model(model_path: Path, *, device: Optional[str]) -> Any:
    """Load an SB3 PPO model from disk (no env attached -- predict-only)."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"PPO model checkpoint does not exist at {model_path}."
        )
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:  # pragma: no cover - guarded
        raise ImportError(
            "stable-baselines3 is required to load the PPO checkpoint."
        ) from exc
    kwargs: Dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = str(device)
    try:
        return PPO.load(str(model_path), **kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load PPO checkpoint from {model_path}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if int(args.n_test_episodes) != 100:
        raise ValueError(
            "Final evaluation uses exactly 100 patient-days "
            "(50 patients × 2 test days). "
            f"Refusing n_test_episodes={args.n_test_episodes}."
        )

    # Resolve config + model path.
    config = default_ppo_config()
    if args.seed is not None:
        config.seed_override = int(args.seed)
        config.__post_init__()

    model_path, model_source = _resolve_model_path_and_source(args)
    _print_non_best_model_warning(model_source)

    # Resolve output directory.
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.experiment_dir:
        output_dir = Path(args.experiment_dir) / _DEFAULT_OUTPUT_DIR_NAME
    else:
        output_dir = Path.cwd() / _DEFAULT_OUTPUT_DIR_NAME
    paths = resolve_evaluation_output_paths(output_dir)
    paths.ensure_directories()

    # Deterministic 50 × 2 patient-day list (saved for audit / PDF).
    test_pair_path = config.paths.test_patient_day_pairs_path
    test_pairs = build_final_test_100_pairs(config)
    validate_final_test_100_pairs(test_pairs)
    ensure_test_split_has_enough_pairs(test_pairs, int(args.n_test_episodes))
    save_final_test_100_pairs_json(test_pairs, paths.pairs_json)

    print(
        "[FINAL EVAL] starting test-set evaluation",
        flush=True,
    )
    print(f"  model: {model_path} (source={model_source})", flush=True)
    print(f"  output: {paths.output_dir}", flush=True)
    print(
        f"  n_test_episodes: {int(args.n_test_episodes)} (test pair file: "
        f"{test_pair_path})",
        flush=True,
    )

    # Build test env factory + load model.
    log_dir_for_action_logging = paths.output_dir / "logs"
    env_factory = _build_test_env_factory(
        config,
        args=args,
        log_dir=log_dir_for_action_logging,
        pair_list_override=test_pairs,
    )

    # Build one env up-front purely to validate spaces and capture bounds
    # before paying the time cost of running the PPO eval. This env is
    # *closed* and a fresh env is built for each controller's run so the
    # PatientDayAssigner walks pair indices 0, 1, ..., n-1 from scratch.
    probe_env = env_factory()
    try:
        action_bounds = _validate_env_spaces(
            probe_env, expected_obs_dim=int(config.observation.stacked_obs_dim)
        )
    finally:
        try:
            probe_env.close()
        except Exception:  # pragma: no cover - defensive
            pass

    timing = EvaluationTiming()

    try:
        ppo_model = _load_ppo_model(Path(model_path), device=args.device)
        # Run PPO evaluation.
        print("[FINAL EVAL] running PPO test rollouts ...", flush=True)
        ppo_step_records, ppo_per_episode = run_final_evaluation(
            controller=DEFAULT_PPO_LABEL,
            model=ppo_model,
            env_factory=env_factory,
            n_episodes=int(args.n_test_episodes),
            deterministic=True,
            max_steps_per_episode=int(args.max_steps_per_episode),
        )

        # Run baseline.
        baseline_step_records: List[Any] = []
        baseline_per_episode: List[Dict[str, Any]] = []
        if not args.disable_baseline:
            print(
                "[FINAL EVAL] running conservative baseline "
                f"{tuple(DEFAULT_BASELINE_ACTION)} test rollouts ...",
                flush=True,
            )
            baseline_step_records, baseline_per_episode = run_final_evaluation(
                controller=DEFAULT_BASELINE_LABEL,
                model=FixedActionValidationModel(list(DEFAULT_BASELINE_ACTION)),
                env_factory=env_factory,
                n_episodes=int(args.n_test_episodes),
                deterministic=True,
                max_steps_per_episode=int(args.max_steps_per_episode),
            )

        # Optional --compare-models entries.
        extra_per_episode: Dict[str, List[Dict[str, Any]]] = {}
        extra_step_records_all: List[Any] = []
        if args.compare_models:
            for extra_path in args.compare_models:
                extra_label = f"ppo_extra_{Path(extra_path).stem}"
                print(
                    "[FINAL EVAL] running extra PPO checkpoint "
                    f"{extra_label}: {extra_path}",
                    flush=True,
                )
                try:
                    extra_model = _load_ppo_model(
                        Path(extra_path), device=args.device
                    )
                except (FileNotFoundError, RuntimeError) as exc:
                    msg = (
                        f"[FINAL EVAL WARNING] Could not load extra model "
                        f"{extra_path}: {exc}. Skipping."
                    )
                    print(msg, flush=True)
                    logger.warning("%s", msg)
                    continue
                ext_steps, ext_eps = run_final_evaluation(
                    controller=extra_label,
                    model=extra_model,
                    env_factory=env_factory,
                    n_episodes=int(args.n_test_episodes),
                    deterministic=True,
                    max_steps_per_episode=int(args.max_steps_per_episode),
                )
                extra_per_episode[extra_label] = ext_eps
                extra_step_records_all.extend(ext_steps)

    except Exception as exc:  # pragma: no cover - exercised by the runner
        timing.stop()
        print(
            "[FINAL EVAL FAILED]\n"
            f"Error: {type(exc).__name__}: {exc}\n"
            f"Elapsed: {timing.elapsed_hhmmss}",
            flush=True,
        )
        traceback.print_exc()
        return 1

    timing.stop()

    # Paired deltas: same 100 patient-days for PPO and baseline.
    if not args.disable_baseline and baseline_per_episode:
        ppo_per_episode, baseline_per_episode = merge_paired_per_episode_deltas(
            ppo_per_episode, baseline_per_episode
        )
    else:
        for row in ppo_per_episode:
            for k in PAIRED_EPISODE_DELTA_FIELDS:
                row[k] = ""
    for rows in extra_per_episode.values():
        for row in rows:
            for k in PAIRED_EPISODE_DELTA_FIELDS:
                row.setdefault(k, "")

    # Save per-step CSV (PPO + baseline + any extras).
    all_step_records = (
        list(ppo_step_records)
        + list(baseline_step_records)
        + list(extra_step_records_all)
    )
    save_per_step_csv(all_step_records, paths.per_step_csv)
    print(f"[FINAL EVAL] per-step CSV: {paths.per_step_csv}", flush=True)

    # Save per-episode CSV.
    all_per_episode = (
        list(ppo_per_episode)
        + list(baseline_per_episode)
        + [r for rows in extra_per_episode.values() for r in rows]
    )
    save_per_episode_csv(all_per_episode, paths.per_episode_csv)
    print(
        f"[FINAL EVAL] per-episode CSV: {paths.per_episode_csv}",
        flush=True,
    )

    # Compute aggregates.
    ppo_aggregate = compute_aggregate_metrics(
        ppo_per_episode, controller=DEFAULT_PPO_LABEL
    )
    baseline_aggregate: Optional[Dict[str, Any]] = None
    deltas: Optional[Dict[str, Any]] = None
    if baseline_per_episode:
        baseline_aggregate = compute_aggregate_metrics(
            baseline_per_episode, controller=DEFAULT_BASELINE_LABEL
        )
        deltas = compute_aggregate_deltas(ppo_aggregate, baseline_aggregate)

    extra_aggregates: Dict[str, Dict[str, Any]] = {}
    for label, rows in extra_per_episode.items():
        extra_aggregates[label] = compute_aggregate_metrics(
            rows, controller=label
        )

    save_aggregate_json(
        ppo_aggregate=ppo_aggregate,
        baseline_aggregate=baseline_aggregate,
        deltas=deltas,
        path=paths.aggregate_json,
        extra_aggregates=extra_aggregates if extra_aggregates else None,
    )
    save_aggregate_csv(
        aggregates=[
            ppo_aggregate,
            *([baseline_aggregate] if baseline_aggregate else []),
            *list(extra_aggregates.values()),
        ],
        path=paths.aggregate_csv,
    )
    print(
        f"[FINAL EVAL] aggregate JSON: {paths.aggregate_json}",
        flush=True,
    )
    print(
        f"[FINAL EVAL] aggregate CSV: {paths.aggregate_csv}",
        flush=True,
    )

    # Save metadata.
    val_score, val_ts = _read_best_validation_metadata(args.experiment_dir)
    metadata = build_evaluation_metadata(
        model_path=model_path,
        model_source=model_source,
        test_split_path=test_pair_path,
        n_test_episodes=int(args.n_test_episodes),
        evaluation_seed=int(config._effective_seed()),
        output_dir=paths.output_dir,
        base_obs_dim=int(config.observation.base_obs_dim),
        frame_stack_length=int(config.observation.frame_stack_length),
        stacked_obs_dim=int(config.observation.stacked_obs_dim),
        action_bounds=action_bounds,
        safety_shield_enabled=True,
        deterministic_policy=True,
        best_validation_score=val_score,
        validation_checkpoint_timestep=val_ts,
        extra={
            "experiment_dir": (
                str(args.experiment_dir) if args.experiment_dir else None
            ),
            "final_test_pairs_json": str(paths.pairs_json),
            "elapsed_seconds": float(timing.elapsed_seconds),
            "elapsed_hhmmss": timing.elapsed_hhmmss,
            "episodes_per_second": timing.episodes_per_second(
                int(args.n_test_episodes)
            ),
            "steps_per_second": timing.steps_per_second(len(all_step_records)),
            "controllers_evaluated": [DEFAULT_PPO_LABEL]
            + ([DEFAULT_BASELINE_LABEL] if baseline_per_episode else [])
            + list(extra_per_episode.keys()),
        },
    )
    save_evaluation_metadata(metadata, paths.metadata_json)
    print(f"[FINAL EVAL] metadata JSON: {paths.metadata_json}", flush=True)

    aggregate_payload: Dict[str, Any] = {
        "controllers": {
            DEFAULT_PPO_LABEL: ppo_aggregate,
        },
    }
    if baseline_aggregate is not None:
        aggregate_payload["controllers"][
            DEFAULT_BASELINE_LABEL
        ] = baseline_aggregate
    for label, agg in extra_aggregates.items():
        aggregate_payload["controllers"][label] = agg
    if deltas is not None:
        aggregate_payload["ppo_minus_baseline"] = deltas

    # Plots.
    plot_result = None
    if not args.no_plots:
        plot_result = generate_all_plots(
            per_step_rows=[r.to_row() for r in all_step_records],
            per_episode_rows=all_per_episode,
            plots_dir=paths.plots_dir,
        )
        print(
            f"[FINAL EVAL] plots saved: {len(plot_result.saved)}, "
            f"skipped: {len(plot_result.skipped)} -> {paths.plots_dir}",
            flush=True,
        )

    if not args.no_diagnostic_report:
        print(
            "[FINAL EVAL] generating diagnostic HTML + CSV tables ...",
            flush=True,
        )
        diag = generate_diagnostic_evaluation_report(
            output_dir=paths.output_dir,
            per_step_rows=[r.to_row() for r in all_step_records],
            per_episode_rows=all_per_episode,
            aggregate_payload=aggregate_payload,
            metadata=metadata,
            patients_json_path=Path(config.paths.test_patients_path),
            meal_days_json_path=Path(config.paths.test_meal_day_schedule_path),
        )
        print(f"[FINAL EVAL] diagnostic report: {diag.html_path}", flush=True)
        for w in diag.warnings[:25]:
            logger.warning("diagnostic: %s", w)

    # Markdown + PDF reports.
    pdf_out: Optional[Path] = None
    if not args.no_report:
        generate_markdown_summary(
            metadata=metadata,
            aggregate_payload=aggregate_payload,
            per_episode_rows=all_per_episode,
            plot_result=plot_result,
            output_path=paths.summary_md,
            per_step_rows=[r.to_row() for r in all_step_records],
            patients_json_path=Path(config.paths.test_patients_path),
            meal_days_json_path=Path(config.paths.test_meal_day_schedule_path),
        )
        print(f"[FINAL EVAL] markdown summary: {paths.summary_md}", flush=True)

        pairing_summary = {
            "n_unique_patients": 50,
            "n_pairs": 100,
            "pairs_json_path": str(paths.pairs_json),
            "run_type_label": "standalone CLI evaluation",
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
            per_episode_rows=all_per_episode,
            plot_result=plot_result,
            pairing_summary=pairing_summary,
            output_path=paths.pdf_report,
            artefact_paths=artefact_paths,
            per_step_rows=[r.to_row() for r in all_step_records],
            patients_json_path=Path(config.paths.test_patients_path),
            meal_days_json_path=Path(config.paths.test_meal_day_schedule_path),
        )
        print(f"[FINAL EVAL] PDF report: {pdf_out}", flush=True)

    print(
        format_final_summary_banner(
            model_path=model_path,
            n_test_episodes=int(args.n_test_episodes),
            elapsed_hhmmss=timing.elapsed_hhmmss,
            ppo_aggregate=ppo_aggregate,
            baseline_aggregate=baseline_aggregate,
            deltas=deltas,
            output_dir=paths.output_dir,
            pdf_report_path=pdf_out,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
