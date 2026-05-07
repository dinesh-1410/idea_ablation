# Insulin RL Controller

**Safety-Shielded Recurrent Reinforcement Learning for Insulin Dosing on a Compact
Nonlinear Glucose–Insulin (Hovorka) Model.**

Simulator glucose is passed through a modular **observation layer** (default: identity)
before the policy sees it. **CGM/noise modelling is intentionally deferred to future work**
—the default layer reports true plasma glucose unchanged; subclasses of
``ObservationLayer`` in `src/envs/cgm_sensor.py` can be added later without altering
the env–solver core. Safety and rewards use **true** simulator glucose.

This repository contains the research codebase for a Dual Degree Project that
investigates a compute-constrained insulin dosing controller trained on the
Hovorka glucose–insulin simulation model, with a focus on safety-shielded
**recurrent on-policy PPO** reinforcement learning (**SB3-Contrib
`RecurrentPPO`** with **`MlpLstmPolicy`** and an **LSTM** backbone—not
`stable_baselines3.PPO`).

## Control loop (simulation)

Hovorka simulator (true glucose) → observation layer (identity) → controller →
safety shield → insulin action → Hovorka simulator.

## Important Disclaimer

> This is **academic simulation-only research code**. It is **not** a medical
> device, **not** clinical software, and **not** intended for real insulin
> dosing or any patient-facing use. All experiments are run against an
> in-silico simulator. No part of this codebase should be used to make
> therapeutic decisions for any human or animal subject.

## Project Goals

The project compares three controllers on the same simulator and evaluation
protocol:

1. A simple **rule-based** baseline controller.
2. A **PID** baseline controller.
3. A **RecurrentPPO** (SB3-Contrib, **LSTM**) reinforcement learning controller,
   with a safety shield on every delivered action.

There is intentionally **no MPC controller** in this project.

## Compute Layout

- The Hovorka simulator, modular observation (deferred CGM) layer, meal generator, patient profiles,
  safety shield, baseline controller rollouts, and evaluation routines are
  designed to run on **CPU / vCPUs** using NumPy and SciPy.
- **RecurrentPPO** policy / value networks (PyTorch, via Stable-Baselines3 /
  SB3-Contrib) are intended to train on **GPU** when available; the Gymnasium
  environment and shield stay on **CPU**.
- The primary algorithm is **on-policy**: rollouts are collected fresh from the
  env during training. A **custom SAC replay buffer** is **not** required for
  the primary controller (legacy stubs exist under `src/training/` for an
  abandoned custom SAC direction—see `docs/rl_training_plan.md`).
- The `rollout/` package is structured so that CPU-parallel rollouts can be
  added later without changing controller or environment code.

## Directory Layout

```
insulin-rl-controller/
├── README.md              Project description and disclaimer (this file).
├── requirements.txt       Python dependency list.
├── .gitignore             Files and folders excluded from version control.
│
├── config/                YAML configuration files (patients, controllers,
│                          evaluation protocol, defaults).
│
├── src/                   Main Python package.
│   ├── envs/              Hovorka model, observation layer (deferred CGM), meals, insulin
│   │                      kinetics, patient profiles, gym-style env wrapper.
│   ├── data/              Reproducible dataset generation: virtual
│   │                      patients, randomized 24h meal-day schedules,
│   │                      and deterministic patient-day pair orders
│   │                      (see "Regenerate datasets" below).
│   ├── controllers/       Base controller interface, rule-based, PID, RL,
│   │                      and safety-shield logic.
│   ├── training/          Recurrent PPO training stubs, reward shaping,
│   │                      callbacks; archived SAC/replay-buffer stubs
│   │                      (not primary—see docs/rl_training_plan.md).
│   ├── evaluation/        Glycemic metrics, evaluation runner, patient
│   │                      profile suite, controller comparison.
│   ├── rollout/           Single-worker rollouts, parallel-rollout
│   │                      scaffolding, trajectory containers.
│   ├── utils/             Config loading, logging, plotting, seeding,
│   │                      unit conversions.
│   └── experiments/       Small smoke-test scripts for each component.
│
├── scripts/               Top-level entry-point scripts for running
│                          baselines, training, evaluation, and report
│                          figure generation. (`train_recurrent_sac.py` is a
│                          deprecated SAC-era stub; primary trainer will target
│                          SB3-Contrib RecurrentPPO — see docs/rl_training_plan.md.)
│
├── notebooks/             Jupyter notebooks for exploratory analysis,
│                          tuning, and final results presentation.
│
├── tests/                 Unit tests for model, sensor, shield, baseline
│                          controllers, metrics, and rollout logic.
│
├── outputs/               Generated artefacts (figures, logs, model
│                          checkpoints, rollouts, evaluation results).
│
└── docs/                  Notes on the model, observation / CGM roadmap, controllers,
                           safety shield, evaluation protocol, RL training plan,
                           and known limitations.
```

## Regenerate datasets

Pre-generated patients, meal-day schedules, train/val/test patient–day pair
files, seeds, and stored initial glucose values form a **scenario library**
for **online on-policy rollouts** (RecurrentPPO collects trajectories from the
env; these files are **not** converted into a replay-buffer dataset).
Regenerate datasets with either:

```
python -m src.data.generate_datasets --output-dir data/generated
python scripts/generate_datasets.py  --output-dir data/generated
```

Add `--overwrite` to replace existing files, `--quiet` to skip the
summary. Default sizes: 200 / 50 / 50 patients and 500 / 50 / 100 meal
days for train / val / test, giving 100 000 / 2 500 / 5 000 patient–day
pairs.

Why deterministic generation:

- Variable patient parameters (`SIT, SID, SIE, F01, EGP0`) are drawn
  from a lognormal distribution whose actual mean / std equal the
  values declared in `src/envs/parameters.py`, with rejection sampling
  inside `[max(mean - std, eps), mean + std]` (no clipping). Every
  other Hovorka parameter is a fixed constant (see
  `HovorkaConstants`).
- Each patient and meal-day uses a per-record child seed derived
  via `numpy.random.SeedSequence.spawn`, so a record's values do not
  depend on how many siblings are generated alongside it.
- The patient–day pair list for each split is the full Cartesian
  product of that split's patients and meal-days, shuffled once with
  a fixed seed. During RL training, **each env reset** should load the
  next (or scheduled) patient–day scenario from the appropriate split so
  RecurrentPPO sees diverse episodes **without** off-policy replay sampling.
- `data/generated/generation_config.json` records every seed, size,
  meal window, carb range, and grid increment used.
  `data/generated/generation_manifest.json` records SHA256 hashes of
  every generated file so reruns can be byte-compared.
- CGM/noise modelling is intentionally deferred to future work and is
  not part of dataset generation.

## RL design summary

The primary RL controller is **SB3-Contrib `RecurrentPPO`** with
**`MlpLstmPolicy`**: LSTM memory captures delayed dynamics while the env keeps
a **14-D** flat normalized observation and a **2-D** continuous action (basal
multiplier, micro-bolus). **Raw actions pass through the safety shield** before
delivery. Details: [`docs/rl_training_plan.md`](docs/rl_training_plan.md).

Custom **Recurrent SAC / GRU / twin critics / target networks / sequence replay
buffer** planning is **deprecated** for the current milestone (stubs retained,
not the primary route).

## Status

Repository is in initial scaffolding stage. Reproducible dataset
generation (`src/data/`) is implemented; **RecurrentPPO** training wiring is next.

