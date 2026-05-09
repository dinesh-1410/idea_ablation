"""Step 1: Hovorka RL environment factory + deterministic patient-day assignment.

Public surface
--------------
- :func:`make_env` -- SB3-compatible thunk factory, ``make_env(config, split, rank,
  n_envs, seed=None) -> Callable[[], gymnasium.Env]``.
- :class:`PatientDayAssigner` -- per-rank strided iterator over the pre-shuffled
  patient-day pair list.
- :func:`load_patient_day_pairs` -- load + validate the pairs JSON for a split.
- :class:`PatientDayHovorkaEnv` -- thin :class:`gymnasium.Wrapper` that swaps in the
  next patient/day at every reset and threads ``patient_id`` / ``day_id`` /
  ``env_rank`` / ``timestep`` / ``split`` into ``info``.

What this module does NOT do (kept for later steps):
    * frame stacking,
    * safety-logging wrapper,
    * SB3 model creation,
    * ``DummyVecEnv`` / ``SubprocVecEnv`` construction,
    * checkpointing,
    * validation/eval loops.

The base :class:`src.envs.hovorka_env.HovorkaGymEnv` still emits the canonical
14-D observation and 2-D continuous action; the wrapper only changes which
patient-day is loaded at each reset.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover - guarded so import errors are loud
    raise ImportError(
        "gymnasium is required by src.rl.env_factory. "
        "Install via `pip install gymnasium`."
    ) from exc

from src.data.loaders import (
    initial_glucose_mgdl_from_record,
    meal_schedule_from_record,
)
from src.envs.hovorka_env import (
    DEFAULT_BASAL_JSON_PATH,
    DEFAULT_BODY_WEIGHT_KG,
    DEFAULT_DT_MIN,
    DEFAULT_MAX_EPISODE_STEPS,
    HovorkaGymEnv,
)
from src.envs.parameters import HovorkaConstants, HovorkaPatientParams
from src.envs.rl_spec import OBSERVATION_DIM
from src.rl.action_logging import wrap_with_action_logging
from src.rl.frame_stack import wrap_with_frame_stack
from src.rl.ppo_config import PPOConfig, get_env_seed
from src.rl.rollout_diagnostics import RolloutActionDiagnosticWrapper

__all__ = [
    "PatientDayAssigner",
    "PatientDayHovorkaEnv",
    "VALID_FACTORY_SPLITS",
    "clear_env_factory_json_cache",
    "load_patient_day_pairs",
    "make_env",
]

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Split naming
# -----------------------------------------------------------------------------

VALID_FACTORY_SPLITS: Tuple[str, str, str] = ("train", "validation", "test")
"""Splits accepted by :func:`make_env`. ``"validation"`` maps to the on-disk
``val`` artefacts (see :class:`src.rl.ppo_config.PPOPathConfig`)."""


# (pair_path, patients_path, meal_days_path) extractor for each public split name.
_SPLIT_PATH_ATTRS: Dict[str, Tuple[str, str, str]] = {
    "train": (
        "train_patient_day_pairs_path",
        "train_patients_path",
        "train_meal_day_schedule_path",
    ),
    "validation": (
        "validation_patient_day_pairs_path",
        "validation_patients_path",
        "validation_meal_day_schedule_path",
    ),
    "test": (
        "test_patient_day_pairs_path",
        "test_patients_path",
        "test_meal_day_schedule_path",
    ),
}


def _resolve_split_paths(config: PPOConfig, split: str) -> Tuple[Path, Path, Path]:
    if split not in _SPLIT_PATH_ATTRS:
        raise ValueError(
            f"split must be one of {VALID_FACTORY_SPLITS}, got {split!r}"
        )
    pair_attr, patients_attr, meal_days_attr = _SPLIT_PATH_ATTRS[split]
    return (
        Path(getattr(config.paths, pair_attr)),
        Path(getattr(config.paths, patients_attr)),
        Path(getattr(config.paths, meal_days_attr)),
    )


# -----------------------------------------------------------------------------
# Dataset loading (cached per-process to avoid re-parsing for each env worker)
# -----------------------------------------------------------------------------


def _missing_artefact_error(path: Path, kind: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"{kind} file not found at {path}. "
        "Generate the dataset with `python -m src.data.generate_datasets "
        f"--output-dir {path.parent}` (see src/data/generate_datasets.py) "
        "and re-run."
    )


def clear_env_factory_json_cache() -> None:
    """Drop the LRU cache backing JSON reads (use in tests to avoid stale paths)."""

    _read_json_list.cache_clear()


@lru_cache(maxsize=16)
def _read_json_list(path_str: str, kind: str) -> Tuple[Dict[str, Any], ...]:
    path = Path(path_str)
    if not path.is_file():
        raise _missing_artefact_error(path, kind)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(
            f"{kind} JSON at {path} must be a list of records, got {type(payload).__name__}"
        )
    return tuple(payload)


def load_patient_day_pairs(config: PPOConfig, split: str) -> List[Dict[str, Any]]:
    """Load (and validate) the patient-day pair list for ``split``.

    Returned list preserves the on-disk order exactly (the dataset
    generator already shuffled it once with a fixed seed; no in-process
    re-shuffling is performed). Each entry minimally carries
    ``patient_id`` and ``day_id``.
    """
    pair_path, _, _ = _resolve_split_paths(config, split)
    records = _read_json_list(str(pair_path), kind="patient-day pair")
    if len(records) == 0:
        raise ValueError(
            f"patient-day pair file {pair_path} is empty; nothing to assign."
        )
    for i, rec in enumerate(records):
        if "patient_id" not in rec or "day_id" not in rec:
            raise ValueError(
                f"patient-day pair {i} in {pair_path} is missing required keys "
                f"(patient_id, day_id); got keys {sorted(rec.keys())}"
            )
    return list(records)


def _load_split_indices(
    config: PPOConfig, split: str
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return ``(pairs, patient_index, meal_day_index)`` for ``split``."""
    pair_path, patients_path, meal_days_path = _resolve_split_paths(config, split)

    pairs = load_patient_day_pairs(config, split)

    patient_records = _read_json_list(str(patients_path), kind="patients")
    patient_index: Dict[str, Dict[str, Any]] = {
        rec["patient_id"]: rec for rec in patient_records if "patient_id" in rec
    }
    if len(patient_index) != len(patient_records):
        raise ValueError(
            f"duplicate or missing patient_id in {patients_path}: "
            f"{len(patient_index)} unique vs {len(patient_records)} records"
        )

    meal_day_records = _read_json_list(str(meal_days_path), kind="meal-days")
    meal_day_index: Dict[str, Dict[str, Any]] = {
        rec["day_id"]: rec for rec in meal_day_records if "day_id" in rec
    }
    if len(meal_day_index) != len(meal_day_records):
        raise ValueError(
            f"duplicate or missing day_id in {meal_days_path}: "
            f"{len(meal_day_index)} unique vs {len(meal_day_records)} records"
        )

    return pairs, patient_index, meal_day_index


# -----------------------------------------------------------------------------
# Patient-record -> HovorkaPatientParams reconstruction
# -----------------------------------------------------------------------------


def _hovorka_patient_params_from_record(record: Mapping[str, Any]) -> HovorkaPatientParams:
    """Rehydrate :class:`HovorkaPatientParams` from a stored patient JSON record.

    Mirrors the dataclass shape produced by
    :func:`src.envs.parameters._build_patient_from_means` (see also
    :func:`src.data.generate_datasets._patient_params_to_jsonable`).
    """
    if "patient_params" not in record:
        raise ValueError(
            f"patient record {record.get('patient_id', '<unknown>')!r} is missing "
            "the 'patient_params' field"
        )
    params = record["patient_params"]
    constants_dict: Dict[str, Any] = dict(params.get("constants") or {})
    constants = HovorkaConstants(**constants_dict) if constants_dict else HovorkaConstants()
    return HovorkaPatientParams(
        VG=float(params["VG"]),
        VI=float(params["VI"]),
        ka1=float(params["ka1"]),
        ka2=float(params["ka2"]),
        ka3=float(params["ka3"]),
        kb1=float(params["kb1"]),
        kb2=float(params["kb2"]),
        kb3=float(params["kb3"]),
        ke=float(params["ke"]),
        k12=float(params["k12"]),
        F01=float(params["F01"]),
        EGP0=float(params["EGP0"]),
        TmaxG=float(params["TmaxG"]),
        TmaxI=float(params["TmaxI"]),
        AG=float(params["AG"]),
        constants=constants,
    )


# -----------------------------------------------------------------------------
# Deterministic patient-day assigner
# -----------------------------------------------------------------------------


@dataclass
class PatientDayAssigner:
    """Deterministic strided iterator over patient-day pairs for one env rank.

    For env rank ``r`` among ``n_envs``, the ``k``-th episode picks pair index
    ``(k * n_envs + r) % total_num_pairs`` of the loaded pair list.

    The assigner stores compact pair references only; full patient parameters
    and meal schedules are looked up by id in the env wrapper, not duplicated
    here.
    """

    pairs: List[Dict[str, Any]]
    rank: int
    n_envs: int
    _episode_index: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_envs <= 0:
            raise ValueError(f"n_envs must be positive, got {self.n_envs}")
        if not (0 <= self.rank < self.n_envs):
            raise ValueError(
                f"rank must satisfy 0 <= rank < n_envs={self.n_envs}, got {self.rank}"
            )
        if len(self.pairs) == 0:
            raise ValueError("PatientDayAssigner: pairs list is empty")

    @property
    def total_num_pairs(self) -> int:
        return len(self.pairs)

    def first_global_index(self) -> int:
        """Pair index that this rank's *first* reset will return."""
        return self.rank % self.total_num_pairs

    def peek_global_index(self) -> int:
        """Pair index that the *next* :meth:`next_pair` call will return."""
        return (
            self._episode_index * self.n_envs + self.rank
        ) % self.total_num_pairs

    def next_pair(self) -> Dict[str, Any]:
        """Advance one episode and return the assigned pair."""
        idx = self.peek_global_index()
        pair = self.pairs[idx]
        self._episode_index += 1
        return pair

    def reset_iteration(self) -> None:
        """Reset the per-rank episode counter (does not reshuffle pairs)."""
        self._episode_index = 0

    @property
    def episode_index(self) -> int:
        return self._episode_index


# -----------------------------------------------------------------------------
# Patient-day Gymnasium wrapper
# -----------------------------------------------------------------------------


class PatientDayHovorkaEnv(gym.Wrapper):
    """Wrap :class:`HovorkaGymEnv` so each ``reset`` swaps in the next patient/day.

    The wrapper:

    * pulls the next pair from a :class:`PatientDayAssigner`,
    * looks up the matching patient record (rehydrated to
      :class:`HovorkaPatientParams`) and the matching meal-day record
      (translated to a per-kg :class:`src.envs.meals.MealSchedule`),
    * reads ``initial_glucose_mgdl`` straight from the meal-day record
      (no 110 mg/dL fallback when the field is present in schema 1.2.0+),
    * forwards everything via the canonical
      ``HovorkaGymEnv.reset(options=...)`` channel,
    * threads ``patient_id``, ``day_id``, ``pair_id``, ``episode_index``,
      ``env_rank``, ``n_envs``, ``timestep`` and ``split`` into ``info``.

    The wrapper does **not** override ``observation_space`` or ``action_space``;
    those remain the base 14-D / 2-D specs of :class:`HovorkaGymEnv`.
    """

    def __init__(
        self,
        env: HovorkaGymEnv,
        assigner: PatientDayAssigner,
        patient_index: Mapping[str, Mapping[str, Any]],
        meal_day_index: Mapping[str, Mapping[str, Any]],
        *,
        body_weight_kg: float,
        split: str,
        env_rank: int,
        n_envs: int,
        env_seed: int,
    ) -> None:
        super().__init__(env)
        self._assigner = assigner
        self._patient_index = patient_index
        self._meal_day_index = meal_day_index
        self._body_weight_kg = float(body_weight_kg)
        self._split = str(split)
        self._env_rank = int(env_rank)
        self._n_envs = int(n_envs)
        self._env_seed = int(env_seed)
        self._timestep = 0
        self._reset_count = 0
        self._current_pair: Optional[Dict[str, Any]] = None

    @property
    def assigner(self) -> PatientDayAssigner:
        return self._assigner

    @property
    def env_rank(self) -> int:
        return self._env_rank

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def split(self) -> str:
        return self._split

    @property
    def current_pair(self) -> Optional[Dict[str, Any]]:
        return self._current_pair

    def _resolve_pair_records(
        self, pair: Mapping[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        patient_id = pair["patient_id"]
        day_id = pair["day_id"]
        if patient_id not in self._patient_index:
            raise KeyError(
                f"patient_id={patient_id!r} from pair {pair.get('pair_id')!r} not "
                f"found in patient index for split={self._split!r}"
            )
        if day_id not in self._meal_day_index:
            raise KeyError(
                f"day_id={day_id!r} from pair {pair.get('pair_id')!r} not found in "
                f"meal-day index for split={self._split!r}"
            )
        return (
            dict(self._patient_index[patient_id]),
            dict(self._meal_day_index[day_id]),
        )

    def _initial_glucose_mgdl(self, meal_day_record: Mapping[str, Any]) -> float:
        if "initial_glucose_mgdl" not in meal_day_record:
            raise ValueError(
                f"meal-day record {meal_day_record.get('day_id')!r} for split="
                f"{self._split!r} is missing 'initial_glucose_mgdl'; refusing to "
                "fall back to a hardcoded default. Regenerate the dataset with "
                "src/data/generate_datasets.py (schema >= 1.2.0)."
            )
        return float(initial_glucose_mgdl_from_record(meal_day_record))

    def reset(  # type: ignore[override]
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        pair = self._assigner.next_pair()
        patient_record, meal_day_record = self._resolve_pair_records(pair)

        patient_params = _hovorka_patient_params_from_record(patient_record)
        meal_schedule = meal_schedule_from_record(
            meal_day_record, body_weight_kg=self._body_weight_kg
        )
        initial_glucose_mgdl = self._initial_glucose_mgdl(meal_day_record)

        merged_options: Dict[str, Any] = dict(options or {})
        merged_options.setdefault("patient_params", patient_params)
        merged_options.setdefault("meal_schedule", meal_schedule)
        merged_options.setdefault("initial_glucose_mgdl", initial_glucose_mgdl)

        # Pass the per-rank deterministic seed only on the *first* reset so
        # subsequent resets do not keep re-seeding to the same RNG state.
        # External callers can still override via the explicit ``seed`` kwarg.
        if seed is not None:
            reset_seed: Optional[int] = int(seed)
        elif self._reset_count == 0:
            reset_seed = self._env_seed
        else:
            reset_seed = None

        obs, base_info = self.env.reset(seed=reset_seed, options=merged_options)
        self._timestep = 0
        self._current_pair = dict(pair)

        info = dict(base_info or {})
        info["patient_id"] = pair["patient_id"]
        info["day_id"] = pair["day_id"]
        if "pair_id" in pair:
            info["pair_id"] = pair["pair_id"]
        info["episode_index"] = self._reset_count
        info["env_rank"] = self._env_rank
        info["n_envs"] = self._n_envs
        info["timestep"] = self._timestep
        info["split"] = self._split

        self._reset_count += 1
        return obs, info

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, base_info = self.env.step(action)
        self._timestep += 1

        info = dict(base_info or {})
        if self._current_pair is not None:
            info.setdefault("patient_id", self._current_pair["patient_id"])
            info.setdefault("day_id", self._current_pair["day_id"])
            if "pair_id" in self._current_pair:
                info.setdefault("pair_id", self._current_pair["pair_id"])
        info["episode_index"] = max(self._reset_count - 1, 0)
        info["env_rank"] = self._env_rank
        info["n_envs"] = self._n_envs
        info["timestep"] = self._timestep
        info["split"] = self._split
        return obs, reward, terminated, truncated, info


# -----------------------------------------------------------------------------
# make_env factory
# -----------------------------------------------------------------------------


def _resolve_env_seed(config: PPOConfig, rank: int, override_seed: Optional[int]) -> int:
    if override_seed is not None:
        base_seed = int(override_seed)
    else:
        base_seed = int(config._effective_seed())
    stride = int(config.reproducibility.environment_seed_offset_per_rank)
    return get_env_seed(base_seed, rank, stride=stride)


def _build_base_hovorka_env(
    *,
    body_weight_kg: float,
    split: str,
    env_rank: int,
    n_envs: int,
    suppress_glucose_range_warnings: bool = False,
) -> HovorkaGymEnv:
    """Construct the underlying :class:`HovorkaGymEnv` (no patient/day yet).

    Patient parameters, meal schedule, and initial glucose are deliberately
    left at the defaults here -- they are overridden via ``reset(options=...)``
    by :class:`PatientDayHovorkaEnv` on every episode.
    """
    return HovorkaGymEnv(
        body_weight_kg=body_weight_kg,
        dt_min=DEFAULT_DT_MIN,
        max_episode_steps=DEFAULT_MAX_EPISODE_STEPS,
        basal_json_path=DEFAULT_BASAL_JSON_PATH,
        env_diagnostic_label=f"split={split} rank={env_rank} n_envs={n_envs}",
        suppress_glucose_range_warnings=suppress_glucose_range_warnings,
    )


def make_env(
    config: PPOConfig,
    split: str,
    rank: int,
    n_envs: int,
    seed: Optional[int] = None,
    *,
    body_weight_kg: float = DEFAULT_BODY_WEIGHT_KG,
    use_frame_stack: Optional[bool] = None,
    use_action_logging: Optional[bool] = None,
    log_dir: Optional[Union[str, Path]] = None,
    pair_list_override: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Callable[[], gym.Env]:
    """Return an SB3-compatible thunk that builds one Gymnasium env on call.

    Parameters
    ----------
    config
        Central :class:`src.rl.ppo_config.PPOConfig`. The factory uses
        ``config.paths`` for split-specific dataset locations,
        ``config.reproducibility`` for seed derivation, and
        ``config.observation`` for frame-stacking dims.
    split
        One of ``"train" / "validation" / "test"``.
    rank
        0-based index of this env among the vectorized workers.
    n_envs
        Total number of vectorized workers; must be > 0 and ``> rank``.
    seed
        Optional override base seed. If ``None``, ``config._effective_seed()``
        is used. The per-rank seed is then
        ``base_seed + rank * environment_seed_offset_per_rank``.
    body_weight_kg
        Body weight for clinical <-> per-kg unit conversions at the env
        boundary. Defaults to the project reference adult.
    use_frame_stack
        Optional override for ``config.observation.use_frame_stack``. When
        ``True`` the returned env emits the flat
        ``frame_stack_length * base_obs_dim`` (``672``) observation; when
        ``False`` the env returns the base 14-D observation (used by Step 1
        unit tests / direct env inspection).
    use_action_logging
        Optional override for ``config.logging.log_actions``. When ``True``
        an :class:`src.rl.action_logging.ActionSafetyLoggingWrapper` is
        inserted after :class:`RolloutActionDiagnosticWrapper` (still before
        frame stacking). ``log_dir`` must also be provided for files
        to be written; when ``log_dir`` is ``None`` the wrapper is skipped
        regardless of the flag.
    log_dir
        Experiment log directory; per-rank action / episode-summary CSVs
        land under ``log_dir / config.logging.action_log_subdir``.
    pair_list_override
        When set, skip loading the on-disk patient-day pair JSON for this
        split and instead feed these pairs to :class:`PatientDayAssigner` in
        stored order (intended for deterministic final eval with exactly 100
        curated pairs). Patient and meal-day JSON indices are still loaded so
        the wrapper can resolve ids to parameters/schedules.

    Wrapper order
    -------------
    ``HovorkaGymEnv -> PatientDayHovorkaEnv ->
    RolloutActionDiagnosticWrapper -> [ActionSafetyLoggingWrapper] ->
    [FlatFrameStackWrapper]``

    Returns
    -------
    Callable[[], gym.Env]
        A no-arg callable suitable for SB3's ``DummyVecEnv`` /
        ``SubprocVecEnv``.
    """
    if split not in VALID_FACTORY_SPLITS:
        raise ValueError(
            f"split must be one of {VALID_FACTORY_SPLITS}, got {split!r}"
        )
    if n_envs <= 0:
        raise ValueError(f"n_envs must be positive, got {n_envs}")
    if not (0 <= rank < n_envs):
        raise ValueError(
            f"rank must satisfy 0 <= rank < n_envs={n_envs}, got {rank}"
        )

    env_seed = _resolve_env_seed(config, rank, seed)
    captured_split = split
    captured_rank = int(rank)
    captured_n_envs = int(n_envs)
    captured_body_weight = float(body_weight_kg)
    captured_use_frame_stack = (
        bool(config.observation.use_frame_stack)
        if use_frame_stack is None
        else bool(use_frame_stack)
    )
    captured_use_action_logging = (
        bool(config.logging.log_actions)
        if use_action_logging is None
        else bool(use_action_logging)
    )
    captured_log_dir: Optional[Path] = Path(log_dir) if log_dir is not None else None
    captured_pair_override: Optional[List[Mapping[str, Any]]] = (
        [dict(p) for p in pair_list_override]
        if pair_list_override is not None
        else None
    )
    captured_suppress_gr: bool = bool(config.logging.suppress_glucose_range_warnings)

    def _init() -> gym.Env:
        if captured_pair_override is not None:
            _, patient_index, meal_day_index = _load_split_indices(
                config, captured_split
            )
            pairs: List[Dict[str, Any]] = [dict(p) for p in captured_pair_override]
        else:
            pairs, patient_index, meal_day_index = _load_split_indices(
                config, captured_split
            )

        assigner = PatientDayAssigner(
            pairs=list(pairs),
            rank=captured_rank,
            n_envs=captured_n_envs,
        )

        base_env = _build_base_hovorka_env(
            body_weight_kg=captured_body_weight,
            split=captured_split,
            env_rank=captured_rank,
            n_envs=captured_n_envs,
            suppress_glucose_range_warnings=captured_suppress_gr,
        )
        patient_day_env = PatientDayHovorkaEnv(
            base_env,
            assigner,
            patient_index=patient_index,
            meal_day_index=meal_day_index,
            body_weight_kg=captured_body_weight,
            split=captured_split,
            env_rank=captured_rank,
            n_envs=captured_n_envs,
            env_seed=env_seed,
        )

        env: gym.Env = RolloutActionDiagnosticWrapper(patient_day_env)
        # Order: base -> patient/day -> rollout diagnostics -> [action logging]
        # -> [frame stacking].  Diagnostics and logging sit inside frame stacking
        # so they observe the pre-stack info dict.
        if captured_use_action_logging and captured_log_dir is not None:
            env = wrap_with_action_logging(
                env,
                config,
                split=captured_split,
                env_rank=captured_rank,
                log_dir=captured_log_dir,
            )
        if captured_use_frame_stack:
            env = wrap_with_frame_stack(env, config)

        # Seed Gymnasium space samplers so any ``action_space.sample()`` /
        # ``observation_space.sample()`` callers are reproducible per rank.
        try:
            env.action_space.seed(env_seed)
            env.observation_space.seed(env_seed)
        except Exception:  # pragma: no cover - defensive; spaces should support seed()
            logger.debug(
                "Failed to seed action/observation_space on rank=%d (split=%s)",
                captured_rank,
                captured_split,
            )

        first_idx = assigner.first_global_index()
        first_pair = pairs[first_idx]
        logger.info(
            "rl.env_factory: created env "
            "split=%s rank=%d n_envs=%d seed=%d total_pairs=%d "
            "first_pair_index=%d first_patient_id=%s first_day_id=%s "
            "frame_stack=%s action_logging=%s log_dir=%s obs_shape=%s",
            captured_split,
            captured_rank,
            captured_n_envs,
            env_seed,
            assigner.total_num_pairs,
            first_idx,
            first_pair.get("patient_id"),
            first_pair.get("day_id"),
            captured_use_frame_stack,
            captured_use_action_logging and captured_log_dir is not None,
            captured_log_dir,
            tuple(env.observation_space.shape or ()),
        )
        return env

    return _init


# -----------------------------------------------------------------------------
# Lightweight non-training self-check
# -----------------------------------------------------------------------------


def _lightweight_self_check(config: Optional[PPOConfig] = None) -> Dict[str, Any]:
    """Tiny, non-training smoke check used during development.

    Verifies that
    - train/validation/test pair files load and are non-empty,
    - rank 0 and rank 1 receive different first patient-day pairs at
      ``n_envs=2``,
    - repeated resets on rank 0 advance the pair index deterministically
      (``(k * n_envs + 0) % total``),
    - the (still) base observation has shape ``(14,)``,
    - the action space has shape ``(2,)``.

    Performs at most three resets (no ``step`` calls). Returns a small
    summary dict for callers that want to assert on it.
    """
    from src.rl.ppo_config import default_ppo_config

    cfg = config if config is not None else default_ppo_config()
    summary: Dict[str, Any] = {"splits": {}}

    for split in VALID_FACTORY_SPLITS:
        pairs = load_patient_day_pairs(cfg, split)
        summary["splits"][split] = {"num_pairs": len(pairs)}

    env0 = make_env(cfg, split="train", rank=0, n_envs=2, use_frame_stack=False)()
    env1 = make_env(cfg, split="train", rank=1, n_envs=2, use_frame_stack=False)()
    try:
        obs0, info0 = env0.reset()
        obs1, info1 = env1.reset()
        if info0["pair_id"] == info1["pair_id"]:
            raise RuntimeError(
                "rank 0 and rank 1 unexpectedly received the same first pair: "
                f"{info0['pair_id']}"
            )
        obs2, info2 = env0.reset()
        # On rank 0, episode 1 expects pair index = (1 * 2 + 0) % total = 2.
        pairs = load_patient_day_pairs(cfg, "train")
        expected_pair_id = pairs[(1 * 2 + 0) % len(pairs)].get("pair_id")
        if expected_pair_id is not None and info2.get("pair_id") != expected_pair_id:
            raise RuntimeError(
                "rank 0 second reset should advance to pair_id="
                f"{expected_pair_id}, got {info2.get('pair_id')}"
            )

        if obs0.shape != (OBSERVATION_DIM,):
            raise RuntimeError(
                f"base observation shape != ({OBSERVATION_DIM},); got {obs0.shape}"
            )
        if env0.action_space.shape != (2,):
            raise RuntimeError(
                f"action_space.shape != (2,); got {env0.action_space.shape}"
            )

        summary["rank0_first_pair_id"] = info0.get("pair_id")
        summary["rank1_first_pair_id"] = info1.get("pair_id")
        summary["rank0_second_pair_id"] = info2.get("pair_id")
        summary["base_obs_shape"] = tuple(obs0.shape)
        summary["action_space_shape"] = tuple(env0.action_space.shape)
    finally:
        env0.close()
        env1.close()

    return summary
