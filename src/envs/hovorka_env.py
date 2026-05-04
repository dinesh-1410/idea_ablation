"""Gymnasium-compatible environment wrapping the Hovorka simulator.

The simulator core is body-weight normalised (per-kg). This env is
the *boundary* between clinical units (U/h, mg/dL) and the per-kg
model units. A single ``body_weight_kg`` attribute (default 70 kg, the
conventional reference adult) is used for insulin-rate conversions and
to keep clinical-side traces / info consistent with per-kg internals.

The action is interpreted as a *basal multiplier* in [0, 1.5] applied
to the project-level conservative nominal basal (U/h). Observations
are normalised glucose (mg/dL), normalised last basal (U/h), and a
sin/cos encoding of time of day. The reward is a clinically-motivated
placeholder; it is intentionally modular and can be swapped out from
outside the env (``reward_fn`` constructor argument) without touching
the env body.

This module:
    - Loads the project nominal *per-kg* basal from
      ``artifacts/nominal_basal.json`` (key
      ``conservative_basal_u_per_kg_h``) and multiplies by
      ``body_weight_kg`` to expose a clinical U/h. Falls back to a
      hard-coded conservative U/h value (0.7 U/h) with a logging
      warning if the artifact is missing or malformed.
    - Does *not* personalise basal per patient -- per project decision.
    - Is import-light enough to be safely used in
      ``gym.vector.AsyncVectorEnv``: no global state, no shared file
      handles, deterministic seeding via ``np.random.default_rng``.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from src.envs.meals import MealEvent, MealSchedule
from src.envs.parameters import HovorkaPatientParams, get_nominal_patient_params
from src.envs.patient_profiles import (
    DEFAULT_FASTING_GLUCOSE_MGDL,
    build_fasting_state,
)
from src.envs.safety import (
    CATASTROPHIC_HIGH_MGDL,
    CATASTROPHIC_LOW_MGDL,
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
from src.utils.units import mmol_l_to_mgdl, u_per_h_to_mu_per_min

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_DT_MIN: float = 5.0
DEFAULT_MAX_EPISODE_STEPS: int = 288  # 24 h at 5 min
DEFAULT_FALLBACK_BASAL_U_PER_H: float = 0.7
DEFAULT_BASAL_JSON_PATH: str = "artifacts/nominal_basal.json"
DEFAULT_BODY_WEIGHT_KG: float = 70.0
"""Reference adult body weight used at the env boundary to convert
between clinical (U/h, grams) and per-kg model units. Conventional
reference adult (ICRP-89-style); the simulator core itself is
body-weight agnostic."""

# Normalisation constants for observations.
OBS_GLUCOSE_NORM_MGDL: float = 200.0
OBS_INSULIN_NORM_U_PER_H: float = 3.0


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------

@dataclass
class RewardConfig:
    """Tunable parameters for ``default_reward_fn``."""

    target_low_mgdl: float = 70.0
    target_high_mgdl: float = 180.0
    severe_low_mgdl: float = 54.0
    range_penalty_per_mgdl: float = 0.01
    severe_low_bonus_penalty: float = 5.0
    insulin_penalty_per_u_per_h: float = 0.05
    catastrophic_penalty: float = 100.0


def default_reward_fn(
    glucose_mgdl: float,
    insulin_u_per_h: float,
    safety_flags: SafetyFlags,
    config: RewardConfig,
) -> float:
    """Clinically-motivated placeholder reward.

    Sign convention: rewards are non-positive. Time-in-range gives 0;
    everything else accumulates negative penalties.
    """
    if safety_flags.glucose_catastrophic or not safety_flags.solver_success:
        return -config.catastrophic_penalty

    reward = 0.0
    if glucose_mgdl < config.target_low_mgdl:
        reward -= config.range_penalty_per_mgdl * (config.target_low_mgdl - glucose_mgdl)
    elif glucose_mgdl > config.target_high_mgdl:
        reward -= config.range_penalty_per_mgdl * (glucose_mgdl - config.target_high_mgdl)

    if glucose_mgdl < config.severe_low_mgdl:
        reward -= config.severe_low_bonus_penalty * (config.severe_low_mgdl - glucose_mgdl)

    reward -= config.insulin_penalty_per_u_per_h * max(insulin_u_per_h, 0.0)

    return float(reward)


RewardFn = Callable[[float, float, SafetyFlags, RewardConfig], float]


# ---------------------------------------------------------------------------
# Basal loader
# ---------------------------------------------------------------------------

DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H: float = 0.384
"""Fallback equilibrium basal (U/h) for a 70 kg adult, used only when
``artifacts/nominal_basal.json`` is missing or unreadable. Sourced from
the calibrated value recorded in :doc:`/docs/dev_status.md`
(equilibrium_basal_u_per_kg_h ≈ 5.49e-3 → 0.3843 U/h at 70 kg)."""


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
    fallback_u_per_h: float = DEFAULT_FALLBACK_BASAL_U_PER_H,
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
        Optional explicit nominal basal (U/h). If None, the env reads
        ``artifacts/nominal_basal.json`` (or falls back to
        :data:`DEFAULT_FALLBACK_BASAL_U_PER_H`).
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
    reward_fn / reward_config
        Modular reward injection. Defaults to
        :func:`default_reward_fn` with :class:`RewardConfig`.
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
        reward_fn: Optional[RewardFn] = None,
        reward_config: Optional[RewardConfig] = None,
        solver_config: Optional[SolverConfig] = None,
        debug_solver: bool = False,
        observation_layer: Optional[ObservationLayer] = None,
        safety_shield: Optional[Any] = None,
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
        self._reward_fn = reward_fn if reward_fn is not None else default_reward_fn
        self._reward_config = reward_config if reward_config is not None else RewardConfig()
        self._observation_layer: ObservationLayer = (
            observation_layer
            if observation_layer is not None
            else IdentityObservationLayer()
        )

        if conservative_basal_u_per_h is None:
            basal, source = load_conservative_basal_u_per_h(
                basal_json_path,
                body_weight_kg=self._body_weight_kg,
            )
        else:
            basal, source = float(conservative_basal_u_per_h), "explicit"
        self._conservative_basal_u_per_h = basal
        self._basal_source = source
        self._basal_json_path = basal_json_path

        # Equilibrium (drift-free fasting) basal -- the OpenAPS-style
        # "scheduled basal" reference used by the IOB calculator and the
        # safety shield. Loaded from the same artefact as the
        # conservative basal so we don't duplicate the source of truth.
        equilibrium, eq_source = load_equilibrium_basal_u_per_h(
            basal_json_path,
            body_weight_kg=self._body_weight_kg,
        )
        self._equilibrium_basal_u_per_h = equilibrium
        self._equilibrium_basal_source = eq_source

        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.5], dtype=np.float32),
            shape=(1,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=np.array([-5.0, -5.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([5.0, 5.0, 1.0, 1.0], dtype=np.float32),
            shape=(4,),
            dtype=np.float32,
        )

        # Per-episode mutable state (set in reset())
        self._patient_params: HovorkaPatientParams = self._default_patient_params
        self._meal_schedule: Optional[MealSchedule] = self._default_meal_schedule
        self._state: np.ndarray = np.zeros(STATE_DIM, dtype=float)
        self._t_min: float = 0.0
        self._step_idx: int = 0
        self._last_insulin_u_per_h: float = 0.0
        self._trace: HovorkaTrace = HovorkaTrace()
        self._np_random: np.random.Generator = np.random.default_rng()

        # OpenAPS-style IOB event log; populated incrementally by step().
        # Stored in absolute episode time so the bookkeeping is robust
        # to a non-zero start time and to event pruning.
        self._iob_events: List[InsulinEvent] = []
        self._safety_shield: Optional[Any] = safety_shield
        self._last_shield_decision: Optional[Dict[str, Any]] = None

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
        """Attach (or detach with ``None``) an :class:`IOBSafetyShield`.

        When set, :meth:`step` calls ``shield.clip_basal(...)`` on every
        candidate insulin command before integrating the ODE. The
        clipped basal is what actually gets delivered.
        """
        self._safety_shield = shield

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
        self._last_insulin_u_per_h = self._conservative_basal_u_per_h
        self._observation_layer.reset(seed=seed)
        self._iob_events = []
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
        self._append_trace(
            glucose_mgdl=glucose_mgdl,
            insulin_u_per_h=self._last_insulin_u_per_h,
            latest_meal_dg_mmol_per_kg=self._latest_meal_dg_mmol_per_kg(self._t_min),
        )

        info = {
            "glucose_mgdl": glucose_mgdl,
            "observed_glucose_mgdl": observed_glucose_mgdl,
            "insulin_u_per_h": self._last_insulin_u_per_h,
            "latest_meal_dg_mmol_per_kg": self._latest_meal_dg_mmol_per_kg(self._t_min),
            "solver_success": True,
            "safety_flags": SafetyFlags().to_dict(),
            "state_raw": self._state.copy(),
            "basal_source": self._basal_source,
            "conservative_basal_u_per_h": self._conservative_basal_u_per_h,
            "equilibrium_basal_u_per_h": self._equilibrium_basal_u_per_h,
            "equilibrium_basal_source": self._equilibrium_basal_source,
            "body_weight_kg": self._body_weight_kg,
            "iob": self.current_iob_summary(),
        }
        return (
            self._build_observation(observed_glucose_mgdl, self._last_insulin_u_per_h),
            info,
        )

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_arr.size != 1:
            raise ValueError(
                f"Action must have shape (1,), got {action_arr.shape}"
            )
        action_clipped = float(np.clip(action_arr[0], 0.0, 1.5))
        candidate_u_per_h = max(
            self._conservative_basal_u_per_h * action_clipped, 0.0
        )

        # If a safety shield is attached, project IOB *before* the new
        # basal-deviation event is committed and clip the candidate
        # accordingly. The IOB calculator is independent of the
        # controller and only cares about the event log + current time.
        if self._safety_shield is not None:
            decision = self._safety_shield.clip_basal(
                candidate_u_per_h=candidate_u_per_h,
                current_time_min=self._t_min,
                dt_min=self._dt_min,
                events=self._iob_events,
            )
            insulin_u_per_h = float(decision.clipped_u_per_h)
            self._last_shield_decision = decision.to_dict()
        else:
            insulin_u_per_h = candidate_u_per_h
            self._last_shield_decision = None

        # Build per-step input closures. Time is shifted to start at 0
        # for solve_ivp; meal lookup uses a t-offset.
        t0 = self._t_min
        meal_schedule = self._meal_schedule
        body_weight_kg = self._body_weight_kg

        # Convert clinical U/h basal -> per-kg mU/(kg*min) for the ODE.
        # Basal-only at the env layer (no env-level boluses for now).
        insulin_mu_per_kg_min = (
            u_per_h_to_mu_per_min(insulin_u_per_h) / body_weight_kg
        )

        def insulin_input_fn(_t_local: float) -> float:
            return insulin_mu_per_kg_min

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

        flags = assess_step(
            new_state=new_state,
            glucose_mgdl=glucose_mgdl,
            solver_success=result.success,
            insulin_u_per_h=insulin_u_per_h,
            meal_carbs_g=(
                meal_schedule.total_DG_mmol_per_kg() * body_weight_kg
                if meal_schedule else 0.0
            ),
        )

        reward = self._reward_fn(glucose_mgdl, insulin_u_per_h, flags, self._reward_config)

        terminated = bool(flags.terminate)
        truncated = (not terminated) and (self._step_idx >= self._max_episode_steps)

        latest_meal_dg_mmol_per_kg = self._latest_meal_dg_mmol_per_kg(self._t_min)
        self._append_trace(
            glucose_mgdl=glucose_mgdl,
            insulin_u_per_h=insulin_u_per_h,
            latest_meal_dg_mmol_per_kg=latest_meal_dg_mmol_per_kg,
        )

        info: Dict[str, Any] = {
            "glucose_mgdl": glucose_mgdl,
            "observed_glucose_mgdl": observed_glucose_mgdl,
            "insulin_u_per_h": insulin_u_per_h,
            "latest_meal_dg_mmol_per_kg": latest_meal_dg_mmol_per_kg,
            "solver_success": bool(result.success),
            "solver_method": result.method_used,
            "solver_message": result.message,
            "safety_flags": flags.to_dict(),
            "state_raw": new_state.copy(),
            "t_min": self._t_min,
            "iob": self.current_iob_summary(),
            "shield_decision": self._last_shield_decision,
        }

        obs = self._build_observation(observed_glucose_mgdl, insulin_u_per_h)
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
    # TODO (provisional observation -- see docs/model_audit.md section 8a).
    #
    # The current observation vector is the bare minimum needed for env
    # debugging and non-recurrent baselines (rule-based, PID):
    #
    #     [glucose_norm, insulin_norm, time_sin, time_cos]   (4-d)
    #
    # The project plan calls for a recurrent SAC controller that needs
    # *recent CGM and insulin history* visible to the policy. Before SAC
    # training, replace this with one of:
    #
    #   (a) a gymnasium frame-stack wrapper that stacks the last K
    #       observations on top of the current 4-d vector (simplest), or
    #   (b) an explicit recurrent (LSTM / GRU) policy that consumes the
    #       4-d obs and maintains its own hidden state.
    #
    # Do NOT change the observation_space here until that decision is
    # made: the current shape is already vector-env compatible and is
    # what the existing tests assume.
    # ------------------------------------------------------------------
    def _build_observation(
        self,
        glucose_mgdl_observed: float,
        insulin_u_per_h: float,
    ) -> np.ndarray:
        # Clamp glucose to a sensible numerical range so observation stays
        # finite even on near-catastrophic values.
        g_clipped = np.clip(
            glucose_mgdl_observed
            if np.isfinite(glucose_mgdl_observed)
            else CATASTROPHIC_LOW_MGDL,
            CATASTROPHIC_LOW_MGDL * 0.5,
            CATASTROPHIC_HIGH_MGDL * 1.5,
        )
        glucose_norm = (g_clipped - 100.0) / OBS_GLUCOSE_NORM_MGDL
        insulin_norm = max(insulin_u_per_h, 0.0) / OBS_INSULIN_NORM_U_PER_H
        # Time-of-day encoded on a 24-hour cycle (1440 minutes).
        phase = 2.0 * np.pi * (self._t_min % 1440.0) / 1440.0
        time_sin = float(np.sin(phase))
        time_cos = float(np.cos(phase))
        return np.asarray(
            [glucose_norm, insulin_norm, time_sin, time_cos],
            dtype=np.float32,
        )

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
