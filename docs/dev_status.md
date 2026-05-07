# insulin-rl-controller -- Development status

**Snapshot:** 2026-05-02
**Branch / commit:** uncommitted local changes on top of the initial scaffolding
**Stage:** Hovorka glucose-insulin simulator + Gymnasium env complete and verified.
RL training (**Stable-Baselines3 PPO** + **48-frame stacking**; trainer not landed) NOT started.

This file is a self-contained development log meant to be passed to an AI
assistant (e.g. ChatGPT) so it can pick up the project's current state
without re-reading the whole repo.

---

## 1. Project one-liner

Safety-shielded **history-aware PPO** (48-frame stacked observations, feed-forward policy) for insulin dosing on a
compact non-linear glucose-insulin (Hovorka 2004) simulator with a modular
observation boundary (identity for now; **CGM/noise modelling is intentionally
deferred to future work**),
targeted at a resource-limited primary-healthcare setting.
Simulation-only research code; not a medical device.

Three controllers will eventually be compared on the same simulator and
evaluation protocol: (1) rule-based, (2) PID, (3) **Stable-Baselines3 PPO**
(48-frame stacked **14-D** observations → **672-D** policy input) + safety shield. There is intentionally no MPC
controller. Compute layout: simulator + baselines on CPU/vCPU; neural PPO
training on GPU when available.

## 2. What's done as of this snapshot

Implemented end-to-end and verified by `pytest`:

- Hovorka 2004 10-state ODE core with adaptive SciPy LSODA integration.
- Parameter system separating fixed constants, sampled population
  parameters, and per-patient concrete params.
- Boundary unit conversions (mg/dL, grams, U/h externally;
  mmol, mU, min internally).
- Meal scheduling, bolus-as-finite-infusion insulin input, fasting initial
  state builder.
- Numerical safety / sanity checks (state finite, non-negative, glucose
  thresholds 40/400 warning, 30/600 catastrophic).
- Fasting basal-equilibrium calibration -> JSON artifact;
  `conservative_basal = 0.8 * equilibrium`.
- Gymnasium-compatible environment with modular reward, observation
  `[glucose_norm, insulin_norm, time_sin, time_cos]`,
  action `Box(0, 1.5, (1,))` (basal multiplier).
- Vector-env factory (`SyncVectorEnv` and `AsyncVectorEnv`) with per-env
  `SeedSequence.spawn` seeding, ready for 16-vCPU parallelism.
- Three runnable scripts that produce artifacts.
- Full equation documentation in `docs/hovorka_equations.md`.
- **Reproducible dataset generation** (`src/data/generate_datasets.py`,
  `src/data/loaders.py`, `scripts/generate_datasets.py`):
  lognormal-sampled virtual patients (5 sampleable rows: `SIT`, `SID`,
  `SIE`, `F01`, `EGP0`; rest are `HovorkaConstants`), randomized 24h
  meal-day schedules on the 5-min grid (breakfast **390–510**, lunch
  **750–870**, dinner **1140–1260** min since midnight; at least **4 h**
  between latest breakfast and earliest lunch), **and** deterministic patient-day pair
  orders, plus `generation_config.json` and a SHA256
  `generation_manifest.json`. Default sizes: train 200 / 500 / 100000,
  val 50 / 50 / 2500, test 50 / 100 / 5000. Future training MUST iterate
  `load_patient_day_pairs("train")` in order rather than sampling live.

NOT started yet (out of scope for this stage):

- RL training (**PPO** + 48-frame stacking; see `docs/rl_training_plan.md`) --
  `src/training/*` and `src/controllers/rl_controller.py` are still
  docstring-only stubs. **Previously considered** SAC/replay-buffer stubs are **archived**, not primary.
- PID and rule-based baseline controllers -- stubs.
- Safety shield internals -- stub.
- **CGM/noise observation modelling** (`src/envs/cgm_sensor.py`) --
  deferred; **identity** `ObservationLayer` only in the active loop.
- Glycemic-metrics evaluation pipeline (`src/evaluation/*`) -- stubs.

## 3. Environment

Installed today via `winget`:

- Python: **3.13.13** at
  `C:\Users\HKMESU\AppData\Local\Programs\Python\Python313\python.exe`
- venv at `.venv/`. Activate with `.\.venv\Scripts\Activate.ps1` (PowerShell)
  or use the absolute path `.\.venv\Scripts\python.exe`.

Installed Python packages (all from `requirements.txt`, latest versions
that resolved on Python 3.13 today):

| Package                | Version                                     |
| ---------------------- | ------------------------------------------- |
| numpy                  | 2.4.4                                       |
| scipy                  | 1.17.1                                      |
| pandas                 | 3.0.2                                       |
| matplotlib             | 3.10.9                                      |
| pyyaml                 | 6.0.3                                       |
| tqdm                   | 4.67.3                                      |
| torch                  | 2.11.0                                      |
| gymnasium              | 1.3.0                                       |
| cloudpickle (transit.) | 3.1.2 (needed by AsyncVectorEnv on Windows) |
| tensorboard            | 2.20.0                                      |
| pytest                 | 9.0.3                                       |
| jupyter, ipykernel     | latest                                      |

## 4. pytest results

Command:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Output:

```text
..............................                                           [100%]
30 passed, 1 warning in 4.97s
```

The single remaining warning is intentional and required by Task 2 spec
(parameters with `sampled=True` and `std=None` should warn but not fail):

```text
tests/test_hovorka_derivatives.py::test_population_table_warns_on_missing_std_but_does_not_fail
  UserWarning: Population parameters with sampled=True but std=None: ['TmaxG_min']
```

### Per-test breakdown (30 collected, 30 passed)

`tests/test_units.py` (6 tests):

- `test_glucose_round_trip`
- `test_glucose_constant_value`
- `test_carb_conversions`
- `test_insulin_amount_round_trip`
- `test_insulin_rate_round_trip`
- `test_insulin_rate_chain_round_trip`

`tests/test_hovorka_derivatives.py` (8 tests, including 4 parametrised seeds):

- `test_rhs_returns_correct_shape_and_finite`
- `test_rhs_at_strict_zero_state_finite`
- `test_rhs_no_absurdly_large_values`
- `test_rhs_finite_for_random_perturbed_state[0..3]`
- `test_population_table_warns_on_missing_std_but_does_not_fail` (intentional warning)

`tests/test_hovorka_smoke.py` (5 tests):

- `test_basal_only_24h` (24 h fasting at 0.5 U/h, glucose stays in 10-600 mg/dL)
- `test_meal_response` (60 g at t=60 min raises peak by >5 mg/dL)
- `test_bolus_response` (2 U raises S1, S2, plasma I)
- `test_insulin_input_basal_only_constant`
- `test_insulin_input_with_bolus_window`

`tests/test_basal_equilibrium.py` (4 tests):

- `test_find_nominal_basal_runs`
- `test_find_nominal_basal_within_bounds`
- `test_calibrate_and_save_writes_json`
- `test_save_calibration_json_round_trip`

`tests/test_episode_rollout.py` (7 tests):

- `test_gym_env_24h` (288 steps, truncated=True, terminated=False)
- `test_gym_env_obs_finite`
- `test_gym_env_meal_through_options`
- `test_make_hovorka_env_thunk_isolation`
- `test_vectorized_env_runs[False]` (SyncVectorEnv, 4 envs)
- `test_vectorized_env_runs[True]` (AsyncVectorEnv, 4 envs, real subprocesses on Windows)
- `test_vectorized_env_factory_can_make_16` (16 envs SyncVectorEnv)

## 5. Script outputs

### `scripts/calibrate_nominal_basal.py`

```text
equilibrium_basal     = 0.3843 U/h
conservative_basal    = 0.3074 U/h          (= 0.8 * 0.3843, exact per spec)
final_glucose_mgdl    = 110.0
last_6h_drift_mgdl    = -0.00
target_glucose_mgdl   = 110.0
duration_hours        = 24.0
```

Artifact: `artifacts/nominal_basal.json` (2649 B) -- contains the full
parameter table snapshot, constants, timestamp, and the values above.
This file is auto-loaded by `HovorkaGymEnv` and the smoke / rollout
scripts on subsequent runs.

### `scripts/run_nominal_smoke_tests.py`

Three plots saved:

- `artifacts/plots/basal_only.png` (24 h fasting at 0.3074 U/h)
- `artifacts/plots/meal.png` (60 g at t=60 min, 8 h)
- `artifacts/plots/bolus.png` (2 U at t=30 min, 6 h)

### `scripts/rollout_gym_env.py`

```text
basal source          = json (loaded from artifacts/nominal_basal.json)
basal                 = 0.3074 U/h
action policy         = constant 1.0 (action mult = 1.0 -> 0.3074 U/h)
steps                 = 288 (24 h)
final state           = truncated=True, terminated=False
cumulative reward     = -395.967
```

Artifact: `artifacts/plots/gym_rollout.png`.

The negative cumulative reward is expected: with a constant
basal-multiplier action of 1.0, the env runs essentially fasting at the
conservative basal, but post-meal glucose excursions accrue range
penalty (the reward is the modular placeholder, not yet a tuned RL
reward).

## 6. Acceptance criteria -- measured

| AC | What it checks                                          | Measured |
| -- | ------------------------------------------------------- | -------- |
| 1  | Hovorka RHS finite on nominal state                     | passed (5 tests, including 4 random perturbations) |
| 2  | 24 h basal-only no numerical failure                    | passed (`test_basal_only_24h`) |
| 3  | Meal raises glucose                                     | passed (`test_meal_response`, `test_gym_env_meal_through_options`) |
| 4  | Bolus raises S1/S2/I                                    | passed (`test_bolus_response`) |
| 5  | Unit conversions                                        | passed (6 tests) |
| 6  | Basal calibration finite + conservative = 0.8 * eq      | passed; 0.3074 = 0.8 * 0.3843 |
| 7  | Gym env can step >= 288 steps                           | passed (truncated=True, trace length 289) |
| 8  | 16-env vectorised factory works                         | passed (4 sync, 4 async, 16 sync) |
| 9  | RL-facing outputs in clinical units (mg/dL out)         | enforced by `HovorkaGymEnv._build_observation` + `info["glucose_mgdl"]`; verified by env tests |
| 10 | Internal model in mmol-based Hovorka units              | enforced by construction; ODE never sees clinical units |

## 7. File layout (what is where)

Implementation:

- `src/utils/units.py` -- mg/dL, g, U, U/h, U/min, mU, mU/min conversions.
- `src/utils/seeding.py` -- `derive_independent_seeds(base_seed, n)` via `SeedSequence.spawn`.
- `src/envs/parameters.py` -- `HovorkaConstants` (TmaxI, AG, glucose thresholds, sampled=False), `HovorkaPopulationParameter`, `HovorkaPatientParams`, `get_nominal_patient_params`, `get_population_parameter_table`, `sample_virtual_patient`. The simulator core is body-weight normalised: `VG`, `VI` are L/kg and `F01`, `EGP0` are mmol/(kg*min) (Hovorka 2004 Tab 2 stored as published, no pre-multiplication). Body weight is not a model parameter; it lives at the env layer.
- `src/envs/hovorka_model.py` -- simplified 8-state per-kg RHS with closed-form Hovorka meal absorption from the latest discrete meal event, `SolverConfig`, `simulate_step` (LSODA / BDF / RK45 fallback, `rtol=1e-6`, `atol=1e-8`, `max_step=1 min`), `glucose_mmol_l_from_state`, `plasma_insulin_mu_per_l_from_state`.
- `src/envs/meals.py` -- `MealEvent(time_min, DG_mmol_per_kg)` and `MealSchedule.latest_event_at` for discrete meal events (no delivery-window meal rates).
- `src/envs/insulin.py` -- `BolusEvent(bolus_u_per_kg, ...)` (default 1-min finite per-kg infusion), `make_insulin_input_fn(basal_u_per_kg_h, bolus=None)` emitting mU/(kg*min).
- `src/envs/patient_profiles.py` -- `build_fasting_state(params, glucose_mgdl, basal_u_per_kg_h)` initialising per-kg compartments at the basal-insulin steady state.
- `src/envs/safety.py` -- `sanitize_state`, `validate_inputs`, `assess_step` returning `SafetyFlags`. Thresholds: warn 40/400 mg/dL, catastrophic 30/600 mg/dL.
- `src/envs/hovorka_env.py` -- `HovorkaGymEnv(gym.Env)`. Owns `body_weight_kg` (default 70 kg) -- the only place body weight lives. Reads `conservative_basal_u_per_kg_h` from `artifacts/nominal_basal.json` and multiplies by `body_weight_kg` to expose a clinical U/h external API; falls back to 0.7 U/h with `logging.warning`. Action `Box(0, 1.5, (1,))` is a basal multiplier. Reward modular via `RewardFn` / `RewardConfig`.
- `src/envs/basal_calibration.py` -- `find_nominal_basal`, `save_calibration_json`, `calibrate_and_save`. Optimiser: `scipy.optimize.minimize_scalar` (bounded). Objective: `(G_final - target)^2 + 0.1 * (G_final - G_6h_before)^2 + 100 * sum_hypo (threshold - G)^2 + 1e9 * solver_failure`.
- `src/envs/vector_env.py` -- `make_hovorka_env(seed, ...)` thunk + `make_vectorized_hovorka_env(num_envs=16, async_env=True, base_seed=0, ...)`.

Documentation:

- `docs/hovorka_equations.md` -- full math + variable / unit / Python-name mapping, bolus and meal approximation notes.
- `docs/rl_training_plan.md` -- primary RL algorithm (**Stable-Baselines3 PPO**, 48-frame stacking).
- `docs/dev_status.md` -- this file.

Tests (all in `tests/`):

- `test_units.py`, `test_hovorka_derivatives.py` (replaces old `test_hovorka_model.py`), `test_hovorka_smoke.py`, `test_basal_equilibrium.py`, `test_episode_rollout.py`.

Scripts (all in `scripts/`):

- `calibrate_nominal_basal.py`, `run_nominal_smoke_tests.py` (replaces old `run_nominal_patient.py`), `rollout_gym_env.py`.

Generated artifacts (gitignored except `.gitkeep`):

- `artifacts/nominal_basal.json`
- `artifacts/plots/{basal_only,meal,bolus,gym_rollout}.png`

Untouched stubs (still docstring-only; will be filled in later stages):

- `src/controllers/{base_controller,pid_controller,rl_controller,rule_based_controller,safety_shield}.py`
- `src/training/{callbacks,rewards,train_rl}.py` (trainer stubs)
- `src/training/{recurrent_sac,replay_buffer}.py` (**archived** custom SAC / replay-buffer stubs—**previously considered**, not primary)
- `src/evaluation/*`, `src/rollout/*`, `src/experiments/*` (except observation-layer smoke script if present)
- **Implemented (not stub):** `src/envs/cgm_sensor.py` -- identity `ObservationLayer` boundary; CGM/noise deferred.
- Their corresponding test stubs (`test_metrics.py`, `test_pid_controller.py`, `test_rule_based_controller.py`, `test_safety_shield.py`). **`tests/test_cgm_sensor.py`** exercises the observation boundary.

## 8. Key design decisions locked in

These are non-negotiable until the user revisits the project plan:

- **State vector** `y = [Q1, Q2, S1, S2, I, x1, x2, x3]` (8-d, **body-weight normalised**: extensive states are per-kg, intensive `I` and `x_i` are not). Gut appearance uses closed-form `UG` from the latest discrete meal event.
- **Internal units** (model side): glucose mmol/kg & mmol/L (intensive), insulin mU/kg & mU/(kg*min) & mU/L (intensive), carbs mmol/kg, time min.
- **External units** (boundary): glucose mg/dL, carbs g, insulin U or U/h. Conversions live only in `src/utils/units.py`. Per-kg <-> clinical scaling lives in `HovorkaGymEnv.body_weight_kg` (default 70 kg) and the `BODY_WEIGHT_KG` constants in scripts / tests.
- **Body weight is not a model parameter**: it lives only at the env / boundary layer. The simulator core never multiplies by body weight at runtime.
- **TmaxI is a fixed constant**, never sampled. Lives in `HovorkaConstants(sampled=False)`.
- **One nominal per-kg basal across all patients**. Computed once on the nominal patient by `find_nominal_basal`, stored as `equilibrium_basal_u_per_kg_h` / `conservative_basal_u_per_kg_h` in `artifacts/nominal_basal.json`. `HovorkaGymEnv.reset()` does NOT re-estimate basal per patient.
- **Conservative basal = 0.8 x equilibrium basal** (project plan).
- **Bolus approximation**: 1-minute finite constant per-kg infusion (mU/(kg*min)) on top of basal. Documented in `insulin.py` and `docs/hovorka_equations.md`.
- **Meal approximation**: discrete meal events `DG_mmol_per_kg` with closed-form `UG = DG * AG * tau * exp(-tau/TmaxG) / TmaxG^2` using only the latest meal; `AG` and `TmaxG` come only from patient params.
- **Adaptive ODE solver**: `solve_ivp(method="LSODA", rtol=1e-6, atol=1e-8, max_step=1 min)`. Falls back to `BDF` then `RK45` if LSODA missing. Solver failure handling: debug-mode `RuntimeError`; env-mode `terminated=True` with `info["solver_success"]=False`.
- **Sanity checks built-in**: `sanitize_state` clips `|x| < 1e-8` to 0, raises if any state is below `-1e-6` or non-finite. Glucose thresholds: warn 40/400, terminate 30/600.
- **Vectorisation-ready** for 16 vCPUs via `gym.vector.AsyncVectorEnv`. No global mutable state in any module. Per-worker seeds via `numpy.random.SeedSequence.spawn`.

## 9. Calibrated nominal per-kg basal (for downstream use)

```text
equilibrium_basal_u_per_kg_h     = 0.005490   (= 0.3843 U/h at 70 kg)
conservative_basal_u_per_kg_h    = 0.004392   (= 0.3074 U/h at 70 kg)
target_glucose_mgdl              = 110.0
duration_hours                   = 24.0
```

Persisted in `artifacts/nominal_basal.json`. Re-run
`scripts/calibrate_nominal_basal.py` whenever the parameter table
changes. Clinical pump rates (U/h) are recovered at the env layer by
multiplying the per-kg basal by `HovorkaGymEnv.body_weight_kg` (default
70 kg).

## 10. How to reproduce locally

From the repo root in PowerShell:

```powershell
# One-time: install Python 3.13 if not already present
winget install --id Python.Python.3.13 --silent --accept-source-agreements --accept-package-agreements --scope user

# One-time: create venv + install deps
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

# Run tests + scripts
pytest -q
python scripts/calibrate_nominal_basal.py
python scripts/run_nominal_smoke_tests.py
python scripts/rollout_gym_env.py
```

All four commands are expected to exit 0. Pytest is expected to print
`43 passed`.

## 10b. Model audit and physiological validation pass

A dedicated audit-and-validation pass was run on top of the initial
build. Outcome:

- **Equation audit** completed and written up in
  [docs/model_audit.md](model_audit.md).
  Verdict: **PASS** for all 10 ODEs, F01_c / FR / EGP / UG, AG single
  application, carbs g->mmol single conversion, glucose mmol/L->mg/dL
  single conversion, internal insulin units, and body-weight scaling.
  Three documented WARNINGs (deliberate approximations): bolus modelled
  as a 1-min infusion, meal modelled as a 15-min piecewise rate, and
  the fasting initial state assumes insulin steady-state.

- **TmaxG warning resolved.** `HovorkaPopulationParameter` now carries
  `lower`, `upper`, and `sampling_mode` ("fixed" / "normal" /
  "uniform") fields. `TmaxG_min` switched to
  `sampling_mode="uniform"` over the engineering range
  `[20, 80] min`. `TmaxI` remains a constant in `HovorkaConstants`
  (`sampled=False`). The old `sampled=True / std=None` warning is
  gone, replaced by the stricter `has_valid_sampling_spec()` check
  (covered by `tests/test_hovorka_derivatives.py`).

- **Strengthened meal tests** added in
  [`tests/test_hovorka_physiology.py`](../tests/test_hovorka_physiology.py):
  - `test_meal_response_has_reasonable_shape` -- 8 separate
    assertions on a 60 g meal trace (solver success, finiteness, gut
    rise/decay, peak after meal, peak >= baseline + 20 mg/dL,
    no catastrophic glucose).
  - `test_larger_meal_causes_larger_peak_than_smaller_meal` -- 60 g
    peak must exceed 30 g peak by >= 5 mg/dL.

- **Strengthened bolus tests** added in the same file:
  - `test_bolus_lowers_glucose_relative_to_no_bolus` -- 2 U bolus must
    produce S1/S2/I rise plus glucose <= no-bolus for >= 90% of the
    trajectory and final glucose >= 3 mg/dL lower.
  - `test_larger_bolus_has_stronger_effect_than_smaller_bolus` -- 2 U
    must give >5% more insulin AUC and a deeper minimum than 1 U.

- **Conservative-basal safety test** added:
  - `test_conservative_basal_is_safe_but_under_equilibrium` runs a
    24 h fasting sim at the conservative basal and verifies no hypo,
    no catastrophic glucose, and final glucose >= target - 10 mg/dL.

- **Physiology sanity script** added at
  [`scripts/plot_physiology_sanity.py`](../scripts/plot_physiology_sanity.py).
  Generates five PNGs into `artifacts/plots/physiology/`:
  `basal_equilibrium_vs_conservative.png`,
  `meal_30g_vs_60g.png`, `bolus_0u_1u_2u.png`,
  `gut_compartments_after_meal.png`,
  `insulin_compartments_after_bolus.png`. Each scenario also prints a
  one-line summary (peak / min / final glucose) to stdout.

- **Calibration script** (`scripts/calibrate_nominal_basal.py`) now
  also prints final glucose at both equilibrium and conservative basal
  after a 24 h fasting sim, plus the `conservative / equilibrium`
  ratio. Latest run (nominal patient):

  | Quantity                                     | Value             |
  | -------------------------------------------- | ----------------- |
  | equilibrium basal                            | `0.3843 U/h`      |
  | conservative basal (0.8 x eq)                | `0.3074 U/h`      |
  | final glucose at equilibrium basal (24 h)    | `110.0 mg/dL`     |
  | final glucose at conservative basal (24 h)   | `187.9 mg/dL`     |

  This confirms the project's intentional under-basalisation: passive
  failure of the controller leaves glucose drifting up (recoverable),
  not crashing down (catastrophic).

- **Gym observation marked provisional.** A TODO block above
  `HovorkaGymEnv._build_observation` and a section in `model_audit.md`
  document that the current 4-d observation
  `[glucose_norm, insulin_norm, time_sin, time_cos]` is sufficient for
  env debugging but will need a **48-frame stack wrapper** for PPO when RL
  training begins (recurrent policy path **superseded**).

- **CGM realism explicitly *not* in-loop.** `model_audit.md`
  section 8b: **CGM/noise modelling is intentionally deferred to future work.**
  The env applies `IdentityObservationLayer` so policy-facing glucose equals
  true simulator glucose; safety and rewards use true glucose.

- **Latest pytest result:** `55 passed` after observation-layer wiring (local run).

- **Remaining stubs (next stages):**
  - Non-identity observation / CGM model (extend `src/envs/cgm_sensor.py` when literature stabilises)
  - Glycemic-metrics module (`src/evaluation/metrics.py`)
  - Rule-based controller (`src/controllers/rule_based_controller.py`)
  - PID controller (`src/controllers/pid_controller.py`)
  - Safety shield (`src/controllers/safety_shield.py`)
  - Primary RL: **Stable-Baselines3 PPO** + **48-frame stacking** (trainer not yet landed).
    *Archived / previously considered stubs:* `src/training/recurrent_sac.py`,
    `src/training/replay_buffer.py`, `src/training/train_rl.py` (custom SAC /
    off-policy replay — reference only).
  - Evaluation metrics + pipeline
    (`src/evaluation/run_evaluation.py`, `scripts/evaluate_all.py`)

## 11. What to ask the AI assistant next

Suggested next stages, in order of typical project flow:

1. Glycemic-metrics module (`src/evaluation/metrics.py`): time-in-range, time-below, LBGI/HBGI, mean / SD / CV, MAGE.
2. Rule-based controller (`src/controllers/rule_based_controller.py`) and PID baseline (`src/controllers/pid_controller.py`).
3. Safety shield (`src/controllers/safety_shield.py`): hard limits on insulin command given current glucose.
4. **PPO** training (`stable-baselines3`, 48-frame stacked observations; see
   `docs/rl_training_plan.md`). Legacy SAC stubs remain **archived** and are **not** primary.
5. End-to-end evaluation pipeline (`src/evaluation/run_evaluation.py`, `scripts/evaluate_all.py`).
6. **Future:** non-identity CGM / observation error in `src/envs/cgm_sensor.py` once a defensible model is chosen; extend `tests/test_cgm_sensor.py`.

The simulator is intentionally modular -- a new reward function or a new
controller drops in without touching `hovorka_model.py`.
