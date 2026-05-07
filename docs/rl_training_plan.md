# RL training plan (primary controller)

## Final controller framing

**Compute-constrained, safety-shielded, history-aware PPO insulin dosing controller using 48 stacked observation frames on a compact nonlinear Hovorka simulator.**

The novelty of this work is **not** the use of PPO alone, but **the combination of** a compact nonlinear Hovorka simulator, safety-shielded continuous insulin dosing, explicit 4-hour observation history through frame stacking, reproducible virtual patient evaluation, and compute-constrained controller design.

## Algorithm choice (current)

The **primary RL controller** is **Stable-Baselines3 PPO** (`stable_baselines3.PPO`) with a **standard feed-forward MLP policy**. **Temporal context is provided explicitly** by **concatenating the previous 48 normalized environment observations** into one flat input vector for the policy—not by an LSTM, GRU, or other recurrent core.

### Observation stacking

- **Base environment observation** (unchanged): **14-dimensional** normalized vector from `src/envs/rl_spec.py` (`OBSERVATION_FIELDS`), produced each control step by the Hovorka Gymnasium environment.
- **Frame stack size:** **48**.
- **Control interval:** **5 minutes** per step → **48 × 5 min = 240 min = 4 hours** of history.
- **Policy input size:** **48 × 14 = 672** scalar features (flattened history window).

The policy is **not recurrent**. It is **history-aware** because the input already contains **four hours** of recent normalized observations. At the start of an episode, how the stack is padded or initialised is an **implementation detail** to fix when training code is written.

### Previously considered (superseded for the main path)

An earlier plan emphasised **custom Recurrent SAC** with **GRU** actor–critic, **replay buffers**, **sequence sampling**, **burn-in**, **target critics**, and **entropy tuning**. That **off-policy recurrent** route required substantially more custom infrastructure and is **no longer the primary implementation path**. Stub modules under `src/training/recurrent_sac.py` and `src/training/replay_buffer.py` remain **archived references only**.

**Stable-Baselines3 PPO with explicit frame stacking** is the **deadline-aware simplification**: it lowers implementation risk while preserving temporal information through the 4-hour stacked window. The pivot **does not** change the Hovorka simulator, base observation definition, action space, reward, safety shield, or evaluation protocol.

**Replay buffers and recurrent sequence sampling are not required** for the primary controller because **PPO is on-policy** and history is handled by **frame stacking**, not by storing off-policy transition sequences for a recurrent critic.

## Why the pivot was made (short)

The earlier Recurrent SAC design could be more sample-efficient in theory but needed a large amount of custom machinery: recurrent replay buffers, sequence sampling, burn-in handling, custom GRU actor–critic stacks, target networks, entropy tuning, and careful off-policy recurrent training.

Given the final project deadline and the need for a **stable, defensible** controller, the project now uses **PPO with explicit 48-frame stacking**. This is a **compute-constrained and deadline-aware** simplification, **not** a change in the physiological simulator or safety design.

## Dataset vs on-policy data

Pre-generated assets remain a **scenario library**, not a reinforcement-learning replay dataset:

- Pre-generated virtual patients
- Pre-generated meal-day schedules
- Train / validation / test patient-day pair manifests
- Fixed random seeds and stored initial glucose values
- Fixed splits

**PPO is on-policy:** fresh rollout trajectories are collected through the Gymnasium environment during training. There is **no** need to convert these files into a **replay buffer** for the primary controller.

## Reset-driven online rollouts

The pre-generated patient-day pairs are used as **reset scenarios** for online rollouts. At each environment `reset`, the environment loads a patient, meal-day schedule, and initial glucose value from the appropriate split (train / val / test). **PPO** then collects rollout trajectories on-policy.

At **episode boundaries**, the **48-frame observation history** must be **re-initialised** (exact convention—**to be fixed when training code is written**). There is **no LSTM hidden state** to carry or reset.

## What remains unchanged

1. **Primary simulator:** Hovorka nonlinear glucose–insulin model.
2. **Environment:** Gymnasium-compatible Hovorka environment; **5-minute** timestep; **24-hour** episodes; pre-generated virtual patients and meal-day schedules; reproducible train/validation/test splits.
3. **Action space:** **2-D** continuous **Box** — basal multiplier in `[0.0, 1.5]`, micro-bolus in `[0.0, 0.20]` U per 5-minute step.
4. **Base observation space:** the existing **14** normalized features are unchanged; **PPO sees stacked copies** built around this vector (final policy input **672-D**).
5. **Safety:** existing **safety shield**; **raw PPO actions** pass through the shield before delivery; the **delivered safe action** drives the simulator.
6. **Reward:** existing asymmetric glucose risk, stronger hypoglycemia penalties, hyperglycemia thresholds, insulin/smoothness penalties, terminal/numerical failure penalties—**unchanged**.
7. **Evaluation:** existing clinical metrics and protocol (see `docs/evaluation_protocol.md`).
8. **CGM / noise modelling:** still **excluded** from the current implementation; **future work only** (identity observation layer).

## Optional future work (not the main implementation)

Recurrent or off-policy algorithms (e.g. optional ablations revisiting SAC or recurrent critics) are **not** part of the primary deliverable described here.

## Dependencies

Primary training is expected to use **`stable-baselines3`** (PPO). **`sb3-contrib`** is **not** required for the primary stacked-observation PPO path; it may still appear in `requirements.txt` for historical or auxiliary reasons—consult that file for the environment you run.

Hyperparameter tuning is **out of scope** until the training entrypoint is implemented.
