"""Central RL specification constants for ``HovorkaGymEnv``.

Single source of truth for the agreed action / observation spaces of
the insulin-dosing RL environment. Other modules **must import from
here** rather than redefining magic numbers.

Key points (do not silently change without project sign-off):

* **Action** is 2-D: ``[basal_multiplier, micro_bolus_u]`` clipped to
  ``[0, BASAL_MULTIPLIER_MAX] x [0, MICRO_BOLUS_MAX_U]``.
* **Observation** is a flat 14-D float32 vector. Hidden Hovorka states
  (``Q1, Q2, S1, S2, I, x1, x2, x3, D1, D2``) are *not* exposed.
* CGM/noise modelling is **deferred**; the env still uses true
  simulator glucose. Patient ID, future meal info, and CGM-noise
  variables are intentionally absent from the observation.
* ``SCHEDULED_BASAL_U_PER_HR`` is the action-scaling reference for
  converting ``basal_multiplier`` to a clinical U/h pump rate. It is
  also the **default OpenAPS scheduled-basal reference** for the IOB
  module. The actual env loads the calibrated equilibrium basal
  (``equilibrium_basal_u_per_kg_h * body_weight_kg``) from
  ``artifacts/nominal_basal.json``; the constant here is the agreed
  display / fallback value. The two never get out of sync because the
  env passes its loaded ``equilibrium_basal_u_per_h`` straight into
  the IOB shield rather than re-defining a parallel constant.

The "INITIAL_POLICY_*" constants are *previous-action* features used
by the first observation after reset. They are **not** forced actions
applied at every step.

Disclaimer: academic simulation-only research code; not a medical
device.
"""
from __future__ import annotations

from typing import Tuple

# ---------------------------------------------------------------------------
# Action space bounds
# ---------------------------------------------------------------------------

BASAL_MULTIPLIER_MIN: float = 0.0
BASAL_MULTIPLIER_MAX: float = 1.5

MICRO_BOLUS_MIN_U: float = 0.0
MICRO_BOLUS_MAX_U: float = 0.20

# ---------------------------------------------------------------------------
# Insulin scaling
# ---------------------------------------------------------------------------

SCHEDULED_BASAL_U_PER_HR: float = 0.384
"""Agreed nominal scheduled-basal pump rate (U/h) used to scale the
``basal_multiplier`` action. Matches the simulator's drift-free fasting
equilibrium basal at 70 kg (see ``artifacts/nominal_basal.json`` /
:data:`src.envs.hovorka_env.DEFAULT_FALLBACK_EQUILIBRIUM_BASAL_U_PER_H`).
The env threads :meth:`~src.envs.hovorka_env.HovorkaGymEnv.equilibrium_basal_u_per_h`
into :func:`src.envs.reward.compute_reward`; this constant is only the
fallback when no per-env rate is supplied."""

CONTROL_INTERVAL_MIN: float = 5.0
"""Control interval (min). The env always advances by this in step()."""

# ---------------------------------------------------------------------------
# Initial policy bias (previous-action feature in first observation)
# ---------------------------------------------------------------------------

INITIAL_POLICY_BASAL_MULTIPLIER: float = 0.8
"""Previous-action value used in the first observation after reset.

NOT a forced action. The agent can output any valid action; the
environment only seeds ``previous_delivered_basal_multiplier`` at
reset. A future RL training script may also bias the policy's initial
output toward this value, but that is policy-side, not env-side."""

INITIAL_POLICY_MICRO_BOLUS_U: float = 0.0
"""Previous-action value used in the first observation after reset.

NOT a forced action. See :data:`INITIAL_POLICY_BASAL_MULTIPLIER`."""

# ---------------------------------------------------------------------------
# Glucose normalisation
# ---------------------------------------------------------------------------

GLUCOSE_TARGET_MGDL: float = 110.0
GLUCOSE_SCALE_MGDL: float = 100.0
GLUCOSE_DELTA_SCALE_MGDL: float = 50.0

GLUCOSE_NORM_CLIP: Tuple[float, float] = (-1.0, 3.0)
"""Clip range for the normalised glucose feature (obs[0])."""

GLUCOSE_DELTA_NORM_CLIP: Tuple[float, float] = (-1.0, 1.0)
"""Clip range for the normalised glucose-delta feature (obs[1])."""

# ---------------------------------------------------------------------------
# Meal-feature normalisation
# ---------------------------------------------------------------------------

MEAL_CARBS_SCALE_G: float = 100.0
MEAL_CARBS_NORM_CLIP: Tuple[float, float] = (0.0, 1.5)

MEAL_ACTIVE_WINDOW_MIN: float = 240.0
"""Active meal window (min). Meals older than this are treated as
inactive in the observation (see
:meth:`HovorkaGymEnv._get_latest_active_meal_info`)."""

# ---------------------------------------------------------------------------
# Time-of-day encoding
# ---------------------------------------------------------------------------

DAY_LENGTH_MIN: float = 1440.0

# ---------------------------------------------------------------------------
# IOB feature normalisation
# ---------------------------------------------------------------------------

IOB_NORM_CLIP: Tuple[float, float] = (0.0, 1.5)
"""Clip range for the normalised positive-IOB feature (obs[2])."""

# ---------------------------------------------------------------------------
# Observation layout
# ---------------------------------------------------------------------------

OBSERVATION_DIM: int = 14
"""Total dimension of the flat observation vector. See module docstring
for the exact layout."""

OBSERVATION_FIELDS: Tuple[str, ...] = (
    "glucose_norm",                  # 0
    "glucose_delta_norm",            # 1
    "iob_norm",                      # 2
    "prev_basal_multiplier_norm",    # 3
    "prev_micro_bolus_norm",         # 4
    "time_sin",                      # 5
    "time_cos",                      # 6
    "latest_meal_size_norm",         # 7
    "time_since_meal_norm",          # 8
    "patient_param_SIT_norm",        # 9
    "patient_param_SID_norm",        # 10
    "patient_param_SIE_norm",        # 11
    "patient_param_F01_norm",        # 12
    "patient_param_EGP0_norm",       # 13
)
assert len(OBSERVATION_FIELDS) == OBSERVATION_DIM


__all__ = [
    "BASAL_MULTIPLIER_MIN",
    "BASAL_MULTIPLIER_MAX",
    "MICRO_BOLUS_MIN_U",
    "MICRO_BOLUS_MAX_U",
    "SCHEDULED_BASAL_U_PER_HR",
    "CONTROL_INTERVAL_MIN",
    "INITIAL_POLICY_BASAL_MULTIPLIER",
    "INITIAL_POLICY_MICRO_BOLUS_U",
    "GLUCOSE_TARGET_MGDL",
    "GLUCOSE_SCALE_MGDL",
    "GLUCOSE_DELTA_SCALE_MGDL",
    "GLUCOSE_NORM_CLIP",
    "GLUCOSE_DELTA_NORM_CLIP",
    "MEAL_CARBS_SCALE_G",
    "MEAL_CARBS_NORM_CLIP",
    "MEAL_ACTIVE_WINDOW_MIN",
    "DAY_LENGTH_MIN",
    "IOB_NORM_CLIP",
    "OBSERVATION_DIM",
    "OBSERVATION_FIELDS",
]
