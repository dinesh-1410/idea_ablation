"""Gymnasium-compatible environment wrapping the Hovorka simulator.

Action / observation spec
-------------------------
The agreed RL spec (constants in :mod:`src.envs.rl_spec`):

* **Action** is 2-D ``[basal_multiplier, micro_bolus_u]`` clipped to
  ``[0, BASAL_MULTIPLIER_MAX] x [0, MICRO_BOLUS_MAX_U]``. The basal
  multiplier scales the project nominal scheduled basal
  (~0.384 U/h equilibrium); the micro-bolus is a per-step bolus in U.
  The raw action is passed through an optional safety shield
  (:class:`src.safety.insulin_rl_safety_shield.InsulinRLSafetyShield` or
  legacy :class:`src.controllers.safety_shield.IOBSafetyShield`) before being
  delivered to the simulator. The simulator receives the *delivered*
  insulin, never the raw action.
* **Observation** is a flat 14-D float32 vector (see
  :data:`src.envs.rl_spec.OBSERVATION_FIELDS` for the exact order).
  Hidden Hovorka states (``Q1, Q2, S1, S2, I, x1, x2, x3, D1, D2``)
  are *not* exposed. Future meal information, patient ID, and CGM
  noise variables are also intentionally excluded.

Body weight enters the system only at this boundary layer (default
70 kg) for clinical <-> per-kg unit conversions. The simulator core
itself is body-weight agnostic.

This module:
    - Loads ``conservative_basal_u_per_kg_h`` and
      ``equilibrium_basal_u_per_kg_h`` from
      ``artifacts/nominal_basal.json`` and multiplies by
      ``body_weight_kg`` to recover clinical U/h. Falls back to
      documented values with a logging warning if the artifact is
      missing or malformed.
    - Does *not* personalise basal per patient -- per project decision.
    - Is import-light enough to be safely used in
      ``gym.vector.AsyncVectorEnv``: no global state, no shared file
      handles, deterministic seeding via ``np.random.default_rng``.

Disclaimer: academic simulation-only research code; not a medical
device.
"""
from __future__ import annotations

import json
import logging
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - environment without gym
    raise ImportError(
        "gymnasium is required for HovorkaGymEnv. "
        "Install it via `pip install gymnasium`."
    ) from exc

from src.envs.hovorka_model import (
    STATE_DIM,
    SolverConfig,
    glucose_mmol_l_from_state,
    plasma_insulin_mu_per_l_from_state,
    simulate_step,
)
from src.envs.cgm_sensor import IdentityObservationLayer, ObservationLayer
from src.envs.insulin import BolusEvent, make_insulin_input_fn
from src.envs.meals import MealEvent, MealSchedule
from src.envs.parameters import (
    HovorkaPatientParams,
    get_nominal_patient_params,
    get_population_parameter_table,
)
from src.envs.patient_profiles import (
    DEFAULT_FASTING_GLUCOSE_MGDL,
    build_fasting_state,
)
from src.envs.reward import compute_reward
from src.envs.rl_spec import (
    BASAL_MULTIPLIER_MAX,
    BASAL_MULTIPLIER_MIN,
    CONTROL_INTERVAL_MIN,
    DAY_LENGTH_MIN,
    GLUCOSE_DELTA_NORM_CLIP,
    GLUCOSE_DELTA_SCALE_MGDL,
    GLUCOSE_NORM_CLIP,
    GLUCOSE_SCALE_MGDL,
    GLUCOSE_TARGET_MGDL,
    INITIAL_POLICY_BASAL_MULTIPLIER,
    INITIAL_POLICY_MICRO_BOLUS_U,
    IOB_NORM_CLIP,
    MEAL_ACTIVE_WINDOW_MIN,
    MEAL_CARBS_NORM_CLIP,
    MEAL_CARBS_SCALE_G,
    MICRO_BOLUS_MAX_U,
    MICRO_BOLUS_MIN_U,
    OBSERVATION_DIM,
    OBSERVATION_FIELDS,
    SCHEDULED_BASAL_U_PER_HR,
)
from src.envs.safety import (
    CATASTROPHIC_HIGH_MGDL,
    CATASTROPHIC_LOW_MGDL,
    MAX_GLUCOSE_MGDL_WARNING,
    MIN_GLUCOSE_MGDL_WARNING,
    SafetyFlags,
    assess_step,
    sanitize_state,
)
from src.safety.iob import (
    HUMALOG_DIA_MIN,
    InsulinEvent,
    compute_total_iob,
    prune_expired_events,
    update_iob_events_from_basal,
)
from src.utils.units import (
    MMOL_PER_G_GLUCOSE,
    mmol_l_to_mgdl,
    u_per_h_to_mu_per_min,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_DT_MIN: float = CONTROL_INTERVAL_MIN
DEFAULT_MAX_EPISODE_STEPS: int = 288  # 24 h at 5 min

# Repo-root resolution so SubprocVecEnv workers agree regardless of process cwd.
_REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_BASAL_JSON_PATH: str = str(_REPO_ROOT / "artifacts" / "nominal_basal.json")
DEFAULT_BODY_WEIGHT_KG: float = 70.0
"""Reference adult body weight used at the env boundary to convert
between clinical (U/h, grams) and per-kg model units. Conventional
reference adult (ICRP-89-style); the simulator core itself is
body-weight agnostic."""

# Patient parameter z-score reference (mean / std of the actual
# lognormal-distributed values, taken directly from the population
# table -- see :mod:`src.envs.parameters`. NOT the underlying-normal
# moments). Used to build obs[9..13].
_PATIENT_PARAM_FIELDS: Tuple[str, str, str, str, str] = (
    "SIT", "SID", "SIE", "F01_mmol_per_kg_min", "EGP0_mmol_per_kg_min",
)


def _patient_param_z_reference() -> Tuple[Tuple[str, ...], np.ndarray, np.ndarray]:
    """Return ``(field_names, means, stds)`` for the five obs patient params."""
    table = get_population_parameter_table()
    means = np.array(
        [float(table[name].mean) for name in _PATIENT_PARAM_FIELDS],
        dtype=np.float64,
    )
    stds = np.array(
        [float(table[name].std) for name in _PATIENT_PARAM_FIELDS],
        dtype=np.float64,
    )
    if not np.all(stds > 0.0):
        raise RuntimeError(
            "Patient-parameter std must be positive for z-score "
            f"normalisation; got {dict(zip(_PATIENT_PARAM_FIELDS, stds))}"
        )
    return _PATIENT_PARAM_FIELDS, means, stds


# ---------------------------------------------------------------------------
# Basal loader
# ---------------------------------------------------------------------------

DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H: float = 0.384
"""Fallback equilibrium basal (U/h) for a 70 kg adult, used only when
``artifacts/nominal_basal.json`` is missing or unreadable. Sourced from
the calibrated value recorded in :doc:`/docs/dev_status.md`
(equilibrium_basal_u_per_kg_h ≈ 5.49e-3 → 0.3843 U/h at 70 kg)."""

CALIBRATED_CONSERVATIVE_BASAL_FACTOR: float = 0.8
"""Matches :func:`src.envs.basal_calibration.find_nominal_basal`
(conservative = factor × equilibrium per kg)."""

DEFAULT_FALLBACK_CONSERVATIVE_BASAL_U_PER_H: float = (
    DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H * CALIBRATED_CONSERVATIVE_BASAL_FACTOR
)
"""Fallback *conservative* basal (U/h) at 70 kg when JSON is missing. **Must**
stay in sync with :data:`DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H`; the
historical ``0.7`` U/h default was inconsistent and produced alternating
references vs the equilibrium / IOB path."""

# Back-compat name used by :mod:`src.envs.vector_env` and older scripts.
DEFAULT_FALLBACK_BASAL_U_PER_H: float = DEFAULT_FALLBACK_CONSERVATIVE_BASAL_U_PER_H


def resolve_nominal_basal_rates(
    json_path: str,
    body_weight_kg: float,
) -> Tuple[float, float, str, str]:
    """Load conservative + equilibrium basal (U/h) from one JSON read.

    If the file is missing or invalid, returns **paired** fallbacks:
    equilibrium = :data:`DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H`,
    conservative = ``0.8 × equilibrium`` — never mix JSON equilibrium with
    a mismatched hard-coded conservative (the old 0.7 U/h bug).

    If ``equilibrium_basal_u_per_kg_h`` is present but
    ``conservative_basal_u_per_kg_h`` is absent, conservative is
    ``0.8 × equilibrium`` in U/h (same rule as calibration output).

    Returns ``(conservative_u_per_h, equilibrium_u_per_h, cons_source,
    eq_source)`` where each source is ``"json"``, ``"fallback"``, or
    ``"derived_from_equilibrium_json"``.
    """
    bw = float(body_weight_kg)
    p = Path(json_path)
    if not p.is_file():
        eq = float(DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H)
        cons = float(DEFAULT_FALLBACK_CONSERVATIVE_BASAL_U_PER_H)
        logger.warning(
            "Nominal-basal artifact not found at %s; using paired fallbacks "
            "equilibrium=%.6f U/h, conservative=%.6f U/h (%.1f×equilibrium). "
            "Run scripts/calibrate_nominal_basal.py to generate the file.",
            json_path,
            eq,
            cons,
            CALIBRATED_CONSERVATIVE_BASAL_FACTOR,
        )
        return cons, eq, "fallback", "fallback"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"expected object at root, got {type(data).__name__}")
        eq_kg = float(data["equilibrium_basal_u_per_kg_h"])
        if not np.isfinite(eq_kg) or eq_kg < 0.0:
            raise ValueError(f"bad equilibrium basal per kg: {eq_kg}")
        eq = eq_kg * bw
        c_raw = data.get("conservative_basal_u_per_kg_h", None)
        if c_raw is None:
            cons = float(CALIBRATED_CONSERVATIVE_BASAL_FACTOR) * float(eq)
            c_src = "derived_from_equilibrium_json"
        else:
            c_kg = float(c_raw)
            if not np.isfinite(c_kg) or c_kg < 0.0:
                raise ValueError(f"bad conservative basal per kg: {c_kg}")
            cons = c_kg * bw
            c_src = "json"
        return cons, eq, c_src, "json"
    except Exception as exc:
        eq = float(DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H)
        cons = float(DEFAULT_FALLBACK_CONSERVATIVE_BASAL_U_PER_H)
        logger.warning(
            "Invalid nominal-basal JSON at %s (%s); using paired fallbacks "
            "equilibrium=%.6f U/h, conservative=%.6f U/h.",
            json_path,
            exc,
            eq,
            cons,
        )
        return cons, eq, "fallback", "fallback"


def _load_basal_field_u_per_h(
    json_path: str,
    body_weight_kg: float,
    field_name: str,
    fallback_u_per_h: float,
) -> Tuple[float, str]:
    """Shared implementation of the per-kg basal-field JSON loaders."""
    p = Path(json_path)
    if not p.is_file():
        logger.warning(
            "Nominal-basal artifact not found at %s; falling back to %.3f U/h. "
            "Run scripts/calibrate_nominal_basal.py to generate it.",
            json_path, fallback_u_per_h,
        )
        return float(fallback_u_per_h), "fallback"
    try:
        data = json.loads(p.read_text())
        v_per_kg = float(data[field_name])
        if not np.isfinite(v_per_kg) or v_per_kg < 0:
            raise ValueError(f"non-finite or negative per-kg basal: {v_per_kg}")
        v = v_per_kg * float(body_weight_kg)
        return v, "json"
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        logger.warning(
            "Invalid nominal-basal JSON at %s (%s); falling back to %.3f U/h.",
            json_path, exc, fallback_u_per_h,
        )
        return float(fallback_u_per_h), "fallback"


def load_conservative_basal_u_per_h(
    json_path: str = DEFAULT_BASAL_JSON_PATH,
    body_weight_kg: float = DEFAULT_BODY_WEIGHT_KG,
    fallback_u_per_h: float = DEFAULT_FALLBACK_CONSERVATIVE_BASAL_U_PER_H,
) -> Tuple[float, str]:
    """Load the conservative basal as a clinical U/h rate.

    Reads the per-kg field ``conservative_basal_u_per_kg_h`` from the
    calibration JSON and multiplies by ``body_weight_kg`` to recover a
    clinical pump rate (U/h).

    Returns ``(value_u_per_h, source)`` where ``source`` is either
    ``"json"`` or ``"fallback"``.
    """
    return _load_basal_field_u_per_h(
        json_path,
        body_weight_kg,
        "conservative_basal_u_per_kg_h",
        fallback_u_per_h,
    )


def load_equilibrium_basal_u_per_h(
    json_path: str = DEFAULT_BASAL_JSON_PATH,
    body_weight_kg: float = DEFAULT_BODY_WEIGHT_KG,
    fallback_u_per_h: float = DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H,
) -> Tuple[float, str]:
    """Load the simulator's drift-free fasting equilibrium basal (U/h).

    Reads the per-kg field ``equilibrium_basal_u_per_kg_h`` from the
    calibration JSON and multiplies by ``body_weight_kg`` to recover a
    clinical pump rate (U/h). This is the *single source of truth* for
    the OpenAPS-style "scheduled basal" reference used by the IOB
    calculator and the safety shield -- it must not be duplicated as an
    independent constant elsewhere.

    Returns ``(value_u_per_h, source)`` where ``source`` is either
    ``"json"`` or ``"fallback"``.
    """
    return _load_basal_field_u_per_h(
        json_path,
        body_weight_kg,
        "equilibrium_basal_u_per_kg_h",
        fallback_u_per_h,
    )


# ---------------------------------------------------------------------------
# Trace container
# ---------------------------------------------------------------------------

@dataclass
class HovorkaTrace:
    """Per-episode log of the env's clinical-side traces."""

    t_min: List[float] = field(default_factory=list)
    glucose_mgdl: List[float] = field(default_factory=list)
    insulin_u_per_h: List[float] = field(default_factory=list)
    latest_meal_dg_mmol_per_kg: List[float] = field(default_factory=list)
    plasma_insulin_mu_per_l: List[float] = field(default_factory=list)
    state: List[np.ndarray] = field(default_factory=list)

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "t_min": np.asarray(self.t_min),
            "glucose_mgdl": np.asarray(self.glucose_mgdl),
            "insulin_u_per_h": np.asarray(self.insulin_u_per_h),
            "latest_meal_dg_mmol_per_kg": np.asarray(self.latest_meal_dg_mmol_per_kg),
            "plasma_insulin_mu_per_l": np.asarray(self.plasma_insulin_mu_per_l),
            "state": np.asarray(self.state) if self.state else np.empty((0,)),
        }


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class HovorkaGymEnv(gym.Env):
    """A single-patient, single-rollout Hovorka environment.

    Parameters
    ----------
    patient_params
        Optional explicit patient parameters; defaults to
        ``get_nominal_patient_params()``.
    meal_schedule
        Optional ``MealSchedule``; defaults to no meals.
    conservative_basal_u_per_h
        Optional explicit **conservative** fasting basal (U/h). If None, the
        env loads ``basal_json_path`` via :func:`resolve_nominal_basal_rates`
        (paired conservative + equilibrium; fallbacks stay mutually consistent).
    env_diagnostic_label
        Optional short label (e.g. ``"split=train rank=3"``) included in the
        one-line resolved-basal log for multi-env debugging.
    basal_json_path
        Override for the JSON artifact path.
    dt_min
        Control interval (default 5 min).
    max_episode_steps
        Episode length cap; defaults to 288 (24 h at 5 min).
    initial_glucose_mgdl
        Fasting *true* plasma glucose (mg/dL) used to build the initial
        state. Default falls back to
        :data:`src.envs.patient_profiles.DEFAULT_FASTING_GLUCOSE_MGDL`
        (110 mg/dL). Per-episode callers (e.g. patient-day rollouts)
        should normally override this via
        ``reset(options={"initial_glucose_mgdl": ...})`` using the value
        stored on the meal-day record so the dataset, not the training
        loop, carries day-level glucose variability. This is *true*
        plasma glucose and is mapped into the model's mass state via
        ``Q1 = mgdl_to_mmol_l(G) * VG`` inside
        :func:`src.envs.patient_profiles.build_fasting_state`; it is not
        a CGM reading.
    reward
        Pure penalty cost from :mod:`src.envs.reward` using true simulator
        glucose and delivered actions (not CGM). Terminal clinical or
        numerical failure adds a shared penalty and ends the episode.
    solver_config
        Override the ``SolverConfig`` used by ``simulate_step``.
    debug_solver
        If True, ``simulate_step`` raises on solver failure instead of
        flagging the step.
    observation_layer
        Maps true simulator glucose (mg/dL) to the value shown to the
        policy and recorded as ``observed_glucose_mgdl`` in ``info``.
        Defaults to :class:`~src.envs.cgm_sensor.IdentityObservationLayer`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        patient_params: Optional[HovorkaPatientParams] = None,
        meal_schedule: Optional[MealSchedule] = None,
        conservative_basal_u_per_h: Optional[float] = None,
        basal_json_path: str = DEFAULT_BASAL_JSON_PATH,
        body_weight_kg: float = DEFAULT_BODY_WEIGHT_KG,
        dt_min: float = DEFAULT_DT_MIN,
        max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
        initial_glucose_mgdl: float = DEFAULT_FASTING_GLUCOSE_MGDL,
        solver_config: Optional[SolverConfig] = None,
        debug_solver: bool = False,
        observation_layer: Optional[ObservationLayer] = None,
        safety_shield: Optional[Any] = None,
        env_diagnostic_label: Optional[str] = None,
        suppress_glucose_range_warnings: bool = False,
    ) -> None:
        super().__init__()
        if not np.isfinite(body_weight_kg) or body_weight_kg <= 0.0:
            raise ValueError(
                f"body_weight_kg must be positive and finite, got {body_weight_kg}"
            )
        self._body_weight_kg = float(body_weight_kg)

        self._default_patient_params = (
            patient_params if patient_params is not None else get_nominal_patient_params()
        )
        self._default_meal_schedule = meal_schedule
        self._dt_min = float(dt_min)
        self._max_episode_steps = int(max_episode_steps)
        self._initial_glucose_mgdl = float(initial_glucose_mgdl)
        self._solver_config = solver_config if solver_config is not None else SolverConfig()
        self._debug_solver = bool(debug_solver)
        self._observation_layer: ObservationLayer = (
            observation_layer
            if observation_layer is not None
            else IdentityObservationLayer()
        )

        if conservative_basal_u_per_h is None:
            cons, eq, c_src, e_src = resolve_nominal_basal_rates(
                basal_json_path, self._body_weight_kg
            )
            self._conservative_basal_u_per_h = cons
            self._basal_source = c_src
            self._equilibrium_basal_u_per_h = eq
            self._equilibrium_basal_source = e_src
        else:
            self._conservative_basal_u_per_h = float(conservative_basal_u_per_h)
            self._basal_source = "explicit"
            equilibrium, eq_source = load_equilibrium_basal_u_per_h(
                basal_json_path,
                body_weight_kg=self._body_weight_kg,
            )
            self._equilibrium_basal_u_per_h = equilibrium
            self._equilibrium_basal_source = eq_source

        self._basal_json_path = basal_json_path

        # One clear line per env construction (SubprocVecEnv: one process
        # message per worker / rank label when provided).
        label = env_diagnostic_label or "env"
        logger.info(
            "hovorka_env [%s] nominal basals: equilibrium=%.6f U/h (%s), "
            "conservative=%.6f U/h (%s), scheduled_ref=equilibrium, json=%s",
            label,
            self._equilibrium_basal_u_per_h,
            self._equilibrium_basal_source,
            self._conservative_basal_u_per_h,
            self._basal_source,
            basal_json_path,
        )

        # Action: [basal_multiplier, micro_bolus_u]. Both clipped to
        # [low, high] before reaching the safety shield.
        self.action_space = spaces.Box(
            low=np.array(
                [BASAL_MULTIPLIER_MIN, MICRO_BOLUS_MIN_U], dtype=np.float32
            ),
            high=np.array(
                [BASAL_MULTIPLIER_MAX, MICRO_BOLUS_MAX_U], dtype=np.float32
            ),
            dtype=np.float32,
        )
        # Observation: flat 14-D float32 vector. Bounds left at +/-inf
        # because individual fields are clipped to their own ranges
        # inside ``_get_observation``; the loose Box bounds keep
        # downstream framework code (e.g. SB3) happy without
        # double-clipping.
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBSERVATION_DIM,),
            dtype=np.float32,
        )

        # Cached patient-parameter z-score reference (means/stds of
        # the actual lognormal distribution in parameters.py).
        (
            self._patient_param_field_names,
            self._patient_param_means,
            self._patient_param_stds,
        ) = _patient_param_z_reference()

        # Reward / termination bookkeeping (set in reset(); see
        # :mod:`src.envs.reward`).
        self.prev_basal_multiplier: float = float(
            INITIAL_POLICY_BASAL_MULTIPLIER
        )
        self.prev_micro_bolus_u: float = float(INITIAL_POLICY_MICRO_BOLUS_U)
        self.consecutive_below_54_steps: int = 0

        self._suppress_glucose_range_warnings: bool = bool(
            suppress_glucose_range_warnings
        )
        self._glucose_below_40_count: int = 0
        self._glucose_above_400_count: int = 0
        self._glucose_range_warning_suppressed_count: int = 0

        # Per-episode mutable state (set in reset())
        self._patient_params: HovorkaPatientParams = self._default_patient_params
        self._meal_schedule: Optional[MealSchedule] = self._default_meal_schedule
        self._state: np.ndarray = np.zeros(STATE_DIM, dtype=float)
        self._t_min: float = 0.0
        self._step_idx: int = 0
        self._last_insulin_u_per_h: float = 0.0
        self._trace: HovorkaTrace = HovorkaTrace()
        self._np_random: np.random.Generator = np.random.default_rng()

        # Previous-action / previous-glucose features used by the
        # observation. Populated in reset(); see the spec module for
        # initial values.
        self._previous_glucose_mgdl: Optional[float] = None
        self._previous_delivered_basal_multiplier: float = (
            INITIAL_POLICY_BASAL_MULTIPLIER
        )
        self._previous_delivered_micro_bolus_u: float = (
            INITIAL_POLICY_MICRO_BOLUS_U
        )
        # Scheduled basal = drift-free equilibrium (U/h): basal multiplier,
        # IOB deviation model, safety shield, and reward insulin excess all
        # reference this same value (see :meth:`step` and
        # :func:`src.envs.reward.compute_reward`).
        self._scheduled_basal_u_per_h: float = float(
            self._equilibrium_basal_u_per_h
        )

        # OpenAPS-style IOB event log; populated incrementally by step().
        # Stored in absolute episode time so the bookkeeping is robust
        # to a non-zero start time and to event pruning.
        self._iob_events: List[InsulinEvent] = []
        self._safety_shield: Optional[Any] = safety_shield
        self._last_shield_decision: Optional[Dict[str, Any]] = None
        # True plasma glucose (mg/dL) at end of prior steps; maxlen 6 = 30 min.
        self._recent_true_glucose_mgdl: deque[float] = deque(maxlen=6)
        # IOB normalisation reference for obs[2]. Re-uses the shield's
        # positive-IOB cap if available, falling back to the
        # documented project default. Updated whenever the shield is
        # (re)attached via :meth:`set_safety_shield`.
        self._iob_norm_reference_u: float = self._derive_iob_norm_reference_u()

    def get_glucose_range_stats(self) -> Dict[str, int]:
        """Cumulative soft-range (40--400 mg/dL) counters for the env lifetime.

        Used by training runners to aggregate SubprocVecEnv workers without
        per-step terminal spam when :attr:`suppress_glucose_range_warnings`
        is enabled.
        """
        return {
            "glucose_below_40_count": int(self._glucose_below_40_count),
            "glucose_above_400_count": int(self._glucose_above_400_count),
            "glucose_range_warning_suppressed_count": int(
                self._glucose_range_warning_suppressed_count
            ),
        }

    # ---- properties --------------------------------------------------------

    @property
    def conservative_basal_u_per_h(self) -> float:
        return self._conservative_basal_u_per_h

    @property
    def conservative_basal_u_per_kg_h(self) -> float:
        """Per-kg view of the conservative basal (U/(kg*h))."""
        return self._conservative_basal_u_per_h / self._body_weight_kg

    @property
    def equilibrium_basal_u_per_h(self) -> float:
        """Drift-free fasting equilibrium basal (U/h).

        This is the OpenAPS-style scheduled-basal reference used by the
        IOB calculator (:mod:`src.safety.iob`). Sourced from the same
        artefact as the conservative basal; *not* duplicated as a new
        constant.
        """
        return self._equilibrium_basal_u_per_h

    @property
    def equilibrium_basal_u_per_kg_h(self) -> float:
        """Per-kg view of the equilibrium basal (U/(kg*h))."""
        return self._equilibrium_basal_u_per_h / self._body_weight_kg

    @property
    def body_weight_kg(self) -> float:
        return self._body_weight_kg

    @property
    def basal_source(self) -> str:
        return self._basal_source

    @property
    def equilibrium_basal_source(self) -> str:
        return self._equilibrium_basal_source

    @property
    def patient_params(self) -> HovorkaPatientParams:
        return self._patient_params

    @property
    def iob_events(self) -> List[InsulinEvent]:
        """Read-only-by-convention copy of the active IOB event log."""
        return list(self._iob_events)

    def current_iob_summary(self) -> Dict[str, float]:
        """Return :func:`src.safety.iob.compute_total_iob` at the current time."""
        return compute_total_iob(self._iob_events, self._t_min)

    def set_safety_shield(self, shield: Optional[Any]) -> None:
        """Attach (or detach) a safety shield.

        When set, :meth:`step` applies the shield before integrating the ODE.

        * If the object defines ``apply(...)`` (e.g.
          :class:`~src.safety.insulin_rl_safety_shield.InsulinRLSafetyShield`),
          the env passes the **raw** agent action, pre-step true glucose, and
          current IOB.
        * Legacy :class:`~src.controllers.safety_shield.IOBSafetyShield`
          objects still use ``clip_action(...)`` after Gymnasium Box clipping.
        """
        self._safety_shield = shield
        self._iob_norm_reference_u = self._derive_iob_norm_reference_u()

    def _derive_iob_norm_reference_u(self) -> float:
        """Pick the IOB normalisation scale (single source of truth).

        Prefers the attached shield's ``max_positive_net_iob_u`` so we
        never duplicate the constant. Falls back to the IOB module's
        documented default (6 U) if no shield is attached.
        """
        from src.controllers.safety_shield import (
            DEFAULT_MAX_POSITIVE_NET_IOB_U,
        )

        shield = self._safety_shield
        if shield is not None:
            cfg = getattr(shield, "config", None)
            if cfg is not None and hasattr(cfg, "iob_max_u"):
                cap = getattr(cfg, "iob_max_u", None)
                if cap is not None and float(cap) > 0.0:
                    return float(cap)
            cap = getattr(shield, "max_positive_net_iob_u", None)
            if cap is not None and float(cap) > 0.0:
                return float(cap)
        return float(DEFAULT_MAX_POSITIVE_NET_IOB_U)

    def add_insulin_event(
        self,
        units: float,
        kind: str = "bolus",
        time_min: Optional[float] = None,
    ) -> None:
        """Inject a bolus / correction / meal-bolus event into the IOB log.

        Boluses are *not* delivered to the simulator pump by this
        method (the env action remains a basal multiplier); this
        bookkeeping hook is exposed so an outer controller stack can
        register clinically separate insulin doses for IOB accounting.
        """
        if not np.isfinite(units):
            raise ValueError(f"units must be finite, got {units!r}")
        ts = self._t_min if time_min is None else float(time_min)
        self._iob_events.append(
            InsulinEvent(
                time_min=float(ts),
                insulin_units=float(units),
                kind=str(kind),
            )
        )

    # ---- core API ----------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        else:
            self._np_random = np.random.default_rng()

        opts = options or {}
        patient_params = opts.get("patient_params", self._default_patient_params)
        meal_schedule = opts.get("meal_schedule", self._default_meal_schedule)
        initial_glucose_mgdl = float(opts.get("initial_glucose_mgdl", self._initial_glucose_mgdl))

        self._patient_params = patient_params
        self._meal_schedule = meal_schedule
        self._t_min = 0.0
        self._step_idx = 0
        # Placeholder previous-action features for obs[3,4] on the *first*
        # observation only (no step has run yet). These are NOT applied as
        # a pump command: ``step()`` always uses the agent's action.
        # INITIAL_POLICY_* matches :mod:`src.envs.rl_spec`.
        self._previous_delivered_basal_multiplier = float(
            INITIAL_POLICY_BASAL_MULTIPLIER
        )
        self._previous_delivered_micro_bolus_u = float(
            INITIAL_POLICY_MICRO_BOLUS_U
        )
        self.prev_basal_multiplier = float(INITIAL_POLICY_BASAL_MULTIPLIER)
        self.prev_micro_bolus_u = float(INITIAL_POLICY_MICRO_BOLUS_U)
        self.consecutive_below_54_steps = 0
        # Scheduled-basal reference used by both the action scaling and
        # the IOB shield. Use the calibrated equilibrium basal when
        # available so we don't duplicate the constant.
        self._scheduled_basal_u_per_h = float(self._equilibrium_basal_u_per_h)
        # Trace / diagnostic insulin rate at t=0 aligned with obs[3]
        # (previous basal multiplier); still not a substitute for the
        # first ``step()`` action.
        self._last_insulin_u_per_h = (
            self._previous_delivered_basal_multiplier
            * self._scheduled_basal_u_per_h
        )
        self._observation_layer.reset(seed=seed)
        self._iob_events = []
        self._recent_true_glucose_mgdl.clear()
        self._last_shield_decision = None
        if self._safety_shield is not None and hasattr(self._safety_shield, "reset"):
            self._safety_shield.reset()

        # Initialise fasting at the project basal so the starting state is
        # close to a steady-state for the basal-only case (avoids spurious
        # transients in early-episode reward). The simulator core is
        # per-kg, so we divide the clinical U/h basal by body weight.
        self._state = build_fasting_state(
            patient_params,
            glucose_mgdl=initial_glucose_mgdl,
            basal_u_per_kg_h=self._conservative_basal_u_per_h / self._body_weight_kg,
        )

        self._trace = HovorkaTrace()
        glucose_mgdl = self._current_glucose_mgdl()
        observed_glucose_mgdl = self._observation_layer.observe_glucose_mgdl(
            glucose_mgdl, t_min=self._t_min
        )
        # Reset glucose-delta reference: at t=0 the delta is defined
        # to be 0 (no previous step).
        # Plasma glucose after fasting init; ``G = Q1 / VG`` matches
        # ``initial_glucose_mgdl`` from ``build_fasting_state``. Used for
        # obs[0] (glucose_norm) and obs[1]=0 (delta vs same value).
        self._previous_glucose_mgdl = glucose_mgdl
        self._append_trace(
            glucose_mgdl=glucose_mgdl,
            insulin_u_per_h=self._last_insulin_u_per_h,
            latest_meal_dg_mmol_per_kg=self._latest_meal_dg_mmol_per_kg(self._t_min),
        )

        latest_meal_carbs_g, time_since_latest_meal_min = (
            self._get_latest_active_meal_info()
        )
        iob_summary = self.current_iob_summary()
        info = {
            "glucose_mgdl": glucose_mgdl,
            "observed_glucose_mgdl": observed_glucose_mgdl,
            "insulin_u_per_h": self._last_insulin_u_per_h,
            "latest_meal_dg_mmol_per_kg": self._latest_meal_dg_mmol_per_kg(self._t_min),
            "latest_meal_carbs_g": latest_meal_carbs_g,
            "time_since_latest_meal_min": time_since_latest_meal_min,
            "solver_success": True,
            "safety_flags": SafetyFlags().to_dict(),
            "state_raw": self._state.copy(),
            "basal_source": self._basal_source,
            "conservative_basal_u_per_h": self._conservative_basal_u_per_h,
            "equilibrium_basal_u_per_h": self._equilibrium_basal_u_per_h,
            "equilibrium_basal_source": self._equilibrium_basal_source,
            "scheduled_basal_u_per_h": self._scheduled_basal_u_per_h,
            "body_weight_kg": self._body_weight_kg,
            "iob": iob_summary,
            "iob_u": iob_summary["iob"],
            "previous_delivered_basal_multiplier": (
                self._previous_delivered_basal_multiplier
            ),
            "previous_delivered_micro_bolus_u": (
                self._previous_delivered_micro_bolus_u
            ),
        }
        return self._get_observation(observed_glucose_mgdl), info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        # ---- Raw agent action (may lie outside the Gym Box) ----------------
        action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if action_arr.size != 2:
            raise ValueError(
                f"Action must have shape (2,) [basal_multiplier, micro_bolus_u], "
                f"got {action_arr.shape}"
            )
        raw_basal_multiplier = float(action_arr[0])
        raw_micro_bolus_u = float(action_arr[1])

        glucose_pre = self._current_glucose_mgdl()
        iob_snapshot = self.current_iob_summary()
        iob_pre = float(iob_snapshot["iob"])
        recent_hist = list(self._recent_true_glucose_mgdl)

        info_safety_shield: Optional[Dict[str, Any]] = None

        if self._safety_shield is not None and hasattr(
            self._safety_shield, "apply"
        ):
            safe, shield_info = self._safety_shield.apply(
                np.array(
                    [raw_basal_multiplier, raw_micro_bolus_u],
                    dtype=np.float32,
                ),
                glucose_pre,
                iob_pre,
                scheduled_basal_u_per_h=self._scheduled_basal_u_per_h,
                dt_min=self._dt_min,
                recent_glucose_history=recent_hist,
                step_index=self._step_idx,
            )
            delivered_basal_multiplier = float(safe[0])
            delivered_micro_bolus_u = float(safe[1])
            insulin_u_per_h = (
                delivered_basal_multiplier * self._scheduled_basal_u_per_h
            )
            self._last_shield_decision = dict(shield_info)
            info_safety_shield = shield_info
        elif self._safety_shield is not None and hasattr(
            self._safety_shield, "clip_action"
        ):
            # Legacy OpenAPS-style IOB cap (post Box clip).
            m_box = float(
                np.clip(
                    raw_basal_multiplier,
                    float(self.action_space.low[0]),
                    float(self.action_space.high[0]),
                )
            )
            b_box = float(
                np.clip(
                    raw_micro_bolus_u,
                    float(self.action_space.low[1]),
                    float(self.action_space.high[1]),
                )
            )
            candidate_basal_u_per_h = max(
                m_box * self._scheduled_basal_u_per_h, 0.0
            )
            decision = self._safety_shield.clip_action(
                candidate_basal_u_per_h=candidate_basal_u_per_h,
                candidate_micro_bolus_u=b_box,
                current_time_min=self._t_min,
                dt_min=self._dt_min,
                events=self._iob_events,
            )
            insulin_u_per_h = float(decision.clipped_u_per_h)
            delivered_micro_bolus_u = float(decision.clipped_micro_bolus_u)
            delivered_basal_multiplier = (
                insulin_u_per_h / self._scheduled_basal_u_per_h
                if self._scheduled_basal_u_per_h > 0.0
                else 0.0
            )
            self._last_shield_decision = decision.to_dict()
            info_safety_shield = {
                "raw_action": np.array(
                    [raw_basal_multiplier, raw_micro_bolus_u],
                    dtype=np.float32,
                ),
                "shielded_action": np.array(
                    [delivered_basal_multiplier, delivered_micro_bolus_u],
                    dtype=np.float32,
                ),
                "shield_intervened": bool(decision.cap_hit),
                "shield_reasons": (
                    ["iob_ceiling_projection"] if decision.cap_hit else []
                ),
            }
        else:
            delivered_basal_multiplier = float(
                np.clip(
                    raw_basal_multiplier,
                    float(self.action_space.low[0]),
                    float(self.action_space.high[0]),
                )
            )
            delivered_micro_bolus_u = float(
                np.clip(
                    raw_micro_bolus_u,
                    float(self.action_space.low[1]),
                    float(self.action_space.high[1]),
                )
            )
            insulin_u_per_h = (
                delivered_basal_multiplier * self._scheduled_basal_u_per_h
            )
            self._last_shield_decision = None
        basal_units_this_step = insulin_u_per_h * (
            float(self._dt_min) / 60.0
        )
        total_insulin_u_this_step = (
            basal_units_this_step + delivered_micro_bolus_u
        )

        # Build per-step input closures. Time is shifted to start at 0
        # for solve_ivp; meal lookup uses a t-offset.
        t0 = self._t_min
        meal_schedule = self._meal_schedule
        body_weight_kg = self._body_weight_kg

        # Convert clinical U/h basal -> per-kg U/(kg*h) and any
        # micro-bolus -> per-kg U/kg for the simulator.
        basal_u_per_kg_h = insulin_u_per_h / body_weight_kg
        bolus_event = None
        if delivered_micro_bolus_u > 0.0:
            bolus_event = BolusEvent(
                time_min=0.0,
                bolus_u_per_kg=delivered_micro_bolus_u / body_weight_kg,
            )
        insulin_input_fn = make_insulin_input_fn(
            basal_u_per_kg_h=basal_u_per_kg_h,
            bolus=bolus_event,
        )

        def meal_event_fn(t_local: float):
            if meal_schedule is None:
                return None
            event = meal_schedule.latest_event_at(t0 + t_local)
            if event is None:
                return None
            # solve_ivp runs in local step time [0, dt], so shift meal time
            # into the same local frame before closed-form UG evaluation.
            return MealEvent(
                time_min=event.time_min - t0,
                DG_mmol_per_kg=event.DG_mmol_per_kg,
            )

        result = simulate_step(
            state=self._state,
            patient_params=self._patient_params,
            insulin_input_fn=insulin_input_fn,
            dt_min=self._dt_min,
            solver_config=self._solver_config,
            debug=self._debug_solver,
            meal_event_fn=meal_event_fn,
        )

        new_state = result.state
        if result.success:
            new_state = sanitize_state(new_state, raise_on_failure=False)

        self._state = new_state
        # Record the basal-deviation event for the just-completed
        # window *before* advancing the clock so its timestamp matches
        # the start of the window. Negative deviations are kept; exact
        # zero deviations are skipped.
        basal_event = update_iob_events_from_basal(
            actual_basal_u_per_hr=insulin_u_per_h,
            current_time_min=self._t_min,
            dt_min=self._dt_min,
            scheduled_basal_ref_u_per_hr=self._equilibrium_basal_u_per_h,
        )
        if basal_event is not None:
            self._iob_events.append(basal_event)
        if delivered_micro_bolus_u > 0.0:
            self._iob_events.append(
                InsulinEvent(
                    time_min=float(self._t_min),
                    insulin_units=float(delivered_micro_bolus_u),
                    kind="bolus",
                )
            )
        self._t_min += self._dt_min
        self._step_idx += 1
        self._last_insulin_u_per_h = insulin_u_per_h
        # Prune events that are now older than DIA so the log never
        # grows unboundedly across long episodes.
        self._iob_events = prune_expired_events(
            self._iob_events,
            current_time_min=self._t_min,
            dia_min=HUMALOG_DIA_MIN,
        )

        glucose_mgdl = self._current_glucose_mgdl()
        observed_glucose_mgdl = self._observation_layer.observe_glucose_mgdl(
            glucose_mgdl, t_min=self._t_min
        )
        if np.isfinite(glucose_mgdl):
            self._recent_true_glucose_mgdl.append(float(glucose_mgdl))

        flags = assess_step(
            new_state=new_state,
            glucose_mgdl=glucose_mgdl,
            solver_success=result.success,
            insulin_u_per_h=insulin_u_per_h,
            meal_carbs_g=(
                meal_schedule.total_DG_mmol_per_kg() * body_weight_kg
                if meal_schedule else 0.0
            ),
            log_glucose_out_of_band_warning=not self._suppress_glucose_range_warnings,
        )

        if np.isfinite(glucose_mgdl) and not flags.glucose_catastrophic:
            if glucose_mgdl < MIN_GLUCOSE_MGDL_WARNING:
                self._glucose_below_40_count += 1
            elif glucose_mgdl > MAX_GLUCOSE_MGDL_WARNING:
                self._glucose_above_400_count += 1
            if self._suppress_glucose_range_warnings and (
                not flags.glucose_in_warning_band
            ):
                self._glucose_range_warning_suppressed_count += 1

        solver_failed = (
            (not bool(result.success))
            or (not bool(np.all(np.isfinite(new_state))))
            or (not bool(flags.state_non_negative))
        )

        if np.isfinite(glucose_mgdl) and glucose_mgdl < 54.0:
            self.consecutive_below_54_steps += 1
        else:
            self.consecutive_below_54_steps = 0

        reward, reward_terminated, reward_info = compute_reward(
            glucose_mgdl=glucose_mgdl,
            basal_multiplier=float(delivered_basal_multiplier),
            micro_bolus_u=float(delivered_micro_bolus_u),
            prev_basal_multiplier=self.prev_basal_multiplier,
            prev_micro_bolus_u=self.prev_micro_bolus_u,
            consecutive_below_54_steps=self.consecutive_below_54_steps,
            solver_failed=solver_failed,
            scheduled_basal_u_per_h=self._scheduled_basal_u_per_h,
        )

        terminated = reward_terminated
        truncated = (not terminated) and (self._step_idx >= self._max_episode_steps)

        latest_meal_dg_mmol_per_kg = self._latest_meal_dg_mmol_per_kg(self._t_min)
        self._append_trace(
            glucose_mgdl=glucose_mgdl,
            insulin_u_per_h=insulin_u_per_h,
            latest_meal_dg_mmol_per_kg=latest_meal_dg_mmol_per_kg,
        )

        # ---- Update previous-action / previous-glucose features ------------
        # MUST come *after* the simulator step but *before* building the
        # next observation so obs[3,4] reflect the *delivered* (not raw)
        # action and obs[1] is the delta over the just-completed window.
        self._previous_delivered_basal_multiplier = float(
            delivered_basal_multiplier
        )
        self._previous_delivered_micro_bolus_u = float(delivered_micro_bolus_u)
        self.prev_basal_multiplier = float(delivered_basal_multiplier)
        self.prev_micro_bolus_u = float(delivered_micro_bolus_u)

        latest_meal_carbs_g, time_since_latest_meal_min = (
            self._get_latest_active_meal_info()
        )
        iob_summary = self.current_iob_summary()

        rb = reward_info.get("reward_breakdown")
        reward_components: Optional[Dict[str, Any]] = None
        if isinstance(rb, dict):
            rc: Dict[str, float] = {}
            for k, v in rb.items():
                try:
                    fv = float(v)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    rc[str(k)] = fv
            reward_components = rc or None

        info: Dict[str, Any] = {
            "glucose_mgdl": glucose_mgdl,
            "observed_glucose_mgdl": observed_glucose_mgdl,
            "insulin_u_per_h": insulin_u_per_h,
            "latest_meal_dg_mmol_per_kg": latest_meal_dg_mmol_per_kg,
            "raw_basal_multiplier": raw_basal_multiplier,
            "raw_micro_bolus_u": raw_micro_bolus_u,
            "delivered_basal_multiplier": float(delivered_basal_multiplier),
            "delivered_micro_bolus_u": float(delivered_micro_bolus_u),
            "basal_units_this_step": float(basal_units_this_step),
            "total_insulin_u_this_step": float(total_insulin_u_this_step),
            "iob_u": iob_summary["iob"],
            "latest_meal_carbs_g": latest_meal_carbs_g,
            "time_since_latest_meal_min": time_since_latest_meal_min,
            "scheduled_basal_u_per_h": self._scheduled_basal_u_per_h,
            "solver_success": bool(result.success),
            "solver_method": result.method_used,
            "solver_message": result.message,
            "safety_flags": flags.to_dict(),
            "state_raw": new_state.copy(),
            "t_min": self._t_min,
            "iob": iob_summary,
            "shield_decision": self._last_shield_decision,
            "reward_info": reward_info,
            "reward_breakdown": rb,
            "reward_components": reward_components,
            "failure_reason": reward_info.get("failure_reason"),
        }
        if terminated:
            info["termination_reason"] = str(
                reward_info.get("failure_reason") or "terminated"
            )
        elif truncated:
            info["termination_reason"] = "time_limit_truncation"
        if info_safety_shield is not None:
            info["safety_shield"] = info_safety_shield

        obs = self._get_observation(observed_glucose_mgdl)
        # Update previous glucose AFTER observation construction so the
        # delta in this observation compares post-step glucose against
        # pre-step glucose (i.e. delta over the just-completed window).
        self._previous_glucose_mgdl = glucose_mgdl
        return obs, reward, terminated, truncated, info

    def get_trace(self) -> Dict[str, np.ndarray]:
        """Return numpy arrays of the per-step clinical-side traces."""
        return self._trace.as_dict()

    # ---- helpers -----------------------------------------------------------

    def _current_glucose_mgdl(self) -> float:
        g_mmol_l = glucose_mmol_l_from_state(self._state, self._patient_params)
        if not np.isfinite(g_mmol_l):
            return float("nan")
        return float(mmol_l_to_mgdl(g_mmol_l))

    def _latest_meal_dg_mmol_per_kg(self, t_min: float) -> float:
        if self._meal_schedule is None:
            return 0.0
        event = self._meal_schedule.latest_event_at(t_min)
        if event is None:
            return 0.0
        return float(event.DG_mmol_per_kg)

    # ------------------------------------------------------------------
    # Observation builder
    #
    # Layout (see ``src.envs.rl_spec.OBSERVATION_FIELDS``):
    #
    #     0  glucose_norm
    #     1  glucose_delta_norm
    #     2  iob_norm
    #     3  prev_basal_multiplier_norm
    #     4  prev_micro_bolus_norm
    #     5  time_sin
    #     6  time_cos
    #     7  latest_meal_size_norm
    #     8  time_since_meal_norm
    #     9..13 patient_param_{SIT,SID,SIE,F01,EGP0}_norm
    #
    # Hidden Hovorka states (Q1, Q2, S1, S2, I, x1, x2, x3, D1, D2)
    # are intentionally NOT exposed; future meal info, patient ID, and
    # CGM-noise variables are also excluded by design.
    # ------------------------------------------------------------------
    def _get_observation(self, glucose_mgdl: float) -> np.ndarray:
        # 0. current glucose (true simulator plasma passed through the
        # observation layer). At reset this equals the requested
        # ``initial_glucose_mgdl`` after ``build_fasting_state`` (G=Q1/VG).
        if not np.isfinite(glucose_mgdl):
            # Out-of-range guard: clamp to a finite glucose so we never
            # produce a NaN obs even on near-catastrophic transients.
            glucose_mgdl_safe = CATASTROPHIC_LOW_MGDL * 0.5
        else:
            glucose_mgdl_safe = float(glucose_mgdl)
        glucose_norm = float(
            np.clip(
                (glucose_mgdl_safe - GLUCOSE_TARGET_MGDL) / GLUCOSE_SCALE_MGDL,
                GLUCOSE_NORM_CLIP[0],
                GLUCOSE_NORM_CLIP[1],
            )
        )

        # 1. glucose delta (vs. previous control step). At reset the
        # previous glucose equals the current glucose so the delta is 0.
        if self._previous_glucose_mgdl is None:
            glucose_delta_norm = 0.0
        else:
            glucose_delta_norm = float(
                np.clip(
                    (glucose_mgdl_safe - float(self._previous_glucose_mgdl))
                    / GLUCOSE_DELTA_SCALE_MGDL,
                    GLUCOSE_DELTA_NORM_CLIP[0],
                    GLUCOSE_DELTA_NORM_CLIP[1],
                )
            )

        # 2. IOB (positive net IOB only feeds the agent so a negative
        # event never confuses the controller; the shield still tracks
        # signed IOB internally).
        iob_summary = self.current_iob_summary()
        iob_max_u = self._iob_norm_reference_u
        iob_norm = float(
            np.clip(
                max(0.0, float(iob_summary["iob"])) / iob_max_u,
                IOB_NORM_CLIP[0],
                IOB_NORM_CLIP[1],
            )
        )

        # 3-4. previous *delivered* action (not the raw action).
        prev_basal_multiplier_norm = float(
            np.clip(
                float(self._previous_delivered_basal_multiplier)
                / BASAL_MULTIPLIER_MAX,
                0.0,
                1.0,
            )
        )
        prev_micro_bolus_norm = float(
            np.clip(
                float(self._previous_delivered_micro_bolus_u)
                / MICRO_BOLUS_MAX_U,
                0.0,
                1.0,
            )
        )

        # 5-6. time-of-day on a 24-hour cycle.
        phase = 2.0 * np.pi * (float(self._t_min) % DAY_LENGTH_MIN) / DAY_LENGTH_MIN
        time_sin = float(np.sin(phase))
        time_cos = float(np.cos(phase))

        # 7-8. latest *announced* meal info (carbs + time-since).
        latest_meal_carbs_g, time_since_latest_meal_min = (
            self._get_latest_active_meal_info()
        )
        latest_meal_size_norm = float(
            np.clip(
                float(latest_meal_carbs_g) / MEAL_CARBS_SCALE_G,
                MEAL_CARBS_NORM_CLIP[0],
                MEAL_CARBS_NORM_CLIP[1],
            )
        )
        time_since_meal_norm = float(
            min(float(time_since_latest_meal_min), MEAL_ACTIVE_WINDOW_MIN)
            / MEAL_ACTIVE_WINDOW_MIN
        )

        # 9-13. patient parameters as direct z-scores (means/stds are
        # of the *actual* lognormal-distributed values, not the
        # underlying-normal moments -- see parameters.py).
        params = self._patient_param_values()
        patient_norm = (
            (params - self._patient_param_means) / self._patient_param_stds
        ).astype(np.float32, copy=False)

        obs = np.array(
            [
                glucose_norm,
                glucose_delta_norm,
                iob_norm,
                prev_basal_multiplier_norm,
                prev_micro_bolus_norm,
                time_sin,
                time_cos,
                latest_meal_size_norm,
                time_since_meal_norm,
                float(patient_norm[0]),
                float(patient_norm[1]),
                float(patient_norm[2]),
                float(patient_norm[3]),
                float(patient_norm[4]),
            ],
            dtype=np.float32,
        )
        assert obs.shape == (OBSERVATION_DIM,), (
            f"observation shape mismatch: expected {(OBSERVATION_DIM,)}, got {obs.shape}"
        )
        assert obs.dtype == np.float32
        if not np.all(np.isfinite(obs)):
            raise RuntimeError(
                "Non-finite observation produced; this indicates a bug. "
                f"obs={obs.tolist()}, fields={OBSERVATION_FIELDS}"
            )
        return obs

    # Backwards-compatible alias used by the env's reset/step path. Not
    # exported in __all__; kept so any in-tree caller still works.
    def _build_observation(
        self,
        glucose_mgdl_observed: float,
        insulin_u_per_h: float,  # noqa: ARG002 -- kept for legacy signature
    ) -> np.ndarray:
        return self._get_observation(glucose_mgdl_observed)

    def _patient_param_values(self) -> np.ndarray:
        """Recover the five population parameters from
        :class:`HovorkaPatientParams`.

        ``HovorkaPatientParams`` stores ``kb1, kb2, kb3`` (derived from
        ``SIT, SID, SIE``) and the per-kg fluxes ``F01, EGP0`` directly.
        Inverting the kb_i = ka_i * SI_i relation gives the original
        sensitivities. This avoids tracking the sampled values
        separately from the simulator-facing struct.
        """
        p = self._patient_params
        SIT = p.kb1 / p.ka1
        SID = p.kb2 / p.ka2
        SIE = p.kb3 / p.ka3
        return np.array(
            [SIT, SID, SIE, p.F01, p.EGP0], dtype=np.float64
        )

    def _get_latest_active_meal_info(self) -> Tuple[float, float]:
        """Return ``(latest_meal_carbs_g, time_since_latest_meal_min)``.

        Active meal window is :data:`MEAL_ACTIVE_WINDOW_MIN` (4 h).

        * If no meal has occurred at-or-before ``self._t_min``, or the
          most recent one is older than the active window, returns
          ``(0.0, MEAL_ACTIVE_WINDOW_MIN)`` so the corresponding
          observation features become ``(0.0, 1.0)`` (i.e. "no
          announced meal active").
        * Otherwise returns the most-recent meal's clinical-side
          carbohydrate mass (g) and ``self._t_min - meal.time_min``.

        Future meals are deliberately ignored so the agent cannot peek
        at upcoming events.
        """
        if self._meal_schedule is None:
            return 0.0, float(MEAL_ACTIVE_WINDOW_MIN)
        event = self._meal_schedule.latest_event_at(self._t_min)
        if event is None:
            return 0.0, float(MEAL_ACTIVE_WINDOW_MIN)
        time_since_min = float(self._t_min) - float(event.time_min)
        if time_since_min < 0.0 or time_since_min > MEAL_ACTIVE_WINDOW_MIN:
            return 0.0, float(MEAL_ACTIVE_WINDOW_MIN)
        # Convert per-kg DG to clinical grams: DG (mmol/kg) * BW (kg) /
        # MMOL_PER_G_GLUCOSE -> g.
        carbs_g = (
            float(event.DG_mmol_per_kg)
            * float(self._body_weight_kg)
            / MMOL_PER_G_GLUCOSE
        )
        return float(max(0.0, carbs_g)), time_since_min

    def _append_trace(
        self,
        glucose_mgdl: float,
        insulin_u_per_h: float,
        latest_meal_dg_mmol_per_kg: float,
    ) -> None:
        self._trace.t_min.append(self._t_min)
        self._trace.glucose_mgdl.append(glucose_mgdl)
        self._trace.insulin_u_per_h.append(insulin_u_per_h)
        self._trace.latest_meal_dg_mmol_per_kg.append(latest_meal_dg_mmol_per_kg)
        self._trace.plasma_insulin_mu_per_l.append(
            plasma_insulin_mu_per_l_from_state(self._state)
        )
        self._trace.state.append(self._state.copy())

    def render(self) -> None:  # pragma: no cover - no rendering implemented
        return None

    def close(self) -> None:  # pragma: no cover - nothing to clean up
        return None
