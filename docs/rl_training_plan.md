# RL training plan (primary controller)

## Algorithm choice

The primary RL controller is now a recurrent **on-policy PPO** controller implemented using **SB3-Contrib `RecurrentPPO`** with **`MlpLstmPolicy`**. The **LSTM** provides memory over delayed glucose-insulin dynamics, meal absorption, and insulin-on-board effects. The flat **14-dimensional** normalized observation from `src/envs/rl_spec.py` is fed directly to this policy (no custom GRU actor-critic stack).

Use **`sb3_contrib.RecurrentPPO`**, not `stable_baselines3.PPO`, because the environment is partially observable in practice and benefits from explicit recurrent state handling.

The previously planned **custom Recurrent SAC** implementation is **deprecated for the current deadline** because it requires substantially more custom replay-buffer and recurrent **off-policy** training infrastructure. Stub modules under `src/training/recurrent_sac.py` and `src/training/replay_buffer.py` are retained only as archived references, not part of the primary training route.

## Dataset vs on-policy data

Pre-generated assets remain a **scenario library**, not a replay-buffer dataset:

- Pre-generated virtual patients
- Pre-generated meal-day schedules
- Train / validation / test patient-day pair manifests
- Fixed random seeds and stored initial glucose values
- Fixed splits

**Recurrent PPO is on-policy:** fresh rollout trajectories are collected through the Gymnasium environment during training. There is **no** need to convert these files into an off-policy replay buffer for the primary controller.

## Reset-driven online rollouts

The pre-generated patient-day pairs are used as **reset scenarios** for online rollouts. At each environment `reset`, the environment loads a patient, meal-day schedule, and initial glucose value from the appropriate split (train / val / test). **RecurrentPPO** then collects rollout trajectories on-policy.

The **LSTM hidden state must be reset at episode boundaries** using the episode-start / done masks provided by SB3-Contrib recurrent rollouts (do not carry hidden state across unrelated episodes).

## Environment contract (unchanged)

- **Observation:** same **14-D** flat normalized vector (`OBSERVATION_FIELDS` in `rl_spec.py`).
- **Action:** same **2-D** continuous `Box`: basal multiplier in `[0.0, 1.5]`, micro-bolus in `[0.0, 0.20]` U per 5-minute step.
- **Safety:** raw policy actions still pass through **`InsulinRLSafetyShield`** (or the legacy IOB shield) before delivery; the shield remains core to the controller design.

## Dependencies

Training requires **`stable-baselines3`** and **`sb3-contrib`** (see `requirements.txt`). Hyperparameter tuning is **out of scope** until the training script is implemented.
