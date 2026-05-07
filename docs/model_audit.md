# Hovorka simulator -- model audit and validation

**Snapshot:** 2026-05-02
**Scope:** simulator core only (Hovorka 2004 ODE + adaptive solver + Gym
env + meal/insulin inputs + unit conversions + identity observation boundary).
RL training, non-identity observation / CGM modelling, and safety-shield
audited only for *non-claims*.

This document is the line-by-line audit of the simulator as implemented
in [src/envs/hovorka_model.py](../src/envs/hovorka_model.py),
[src/envs/parameters.py](../src/envs/parameters.py),
[src/envs/patient_profiles.py](../src/envs/patient_profiles.py),
[src/envs/insulin.py](../src/envs/insulin.py),
[src/envs/meals.py](../src/envs/meals.py),
[src/utils/units.py](../src/utils/units.py),
[src/envs/cgm_sensor.py](../src/envs/cgm_sensor.py),
[src/envs/hovorka_env.py](../src/envs/hovorka_env.py).

The reference document for the equations themselves is
[docs/hovorka_equations.md](hovorka_equations.md).

---

## 1. State vector mapping

The 10-element state vector is laid out as follows. All quantities in
*model-internal* units; clinical-unit conversion happens only at the
boundary (env / scripts).

| Index | Var  | Meaning                                                   | Unit          | `state[i]` index const |
| ----: | :--- | :-------------------------------------------------------- | :------------ | :--------------------- |
| 0     | Q1   | Accessible glucose mass                                   | mmol          | `IDX_Q1`               |
| 1     | Q2   | Non-accessible glucose mass                               | mmol          | `IDX_Q2`               |
| 2     | S1   | Subcutaneous insulin compartment 1                        | mU            | `IDX_S1`               |
| 3     | S2   | Subcutaneous insulin compartment 2                        | mU            | `IDX_S2`               |
| 4     | I    | Plasma insulin concentration                              | mU/L          | `IDX_I`                |
| 5     | x1   | Insulin action on glucose distribution / transport        | 1/min         | `IDX_X1`               |
| 6     | x2   | Insulin action on glucose disposal                        | 1/min         | `IDX_X2`               |
| 7     | x3   | Insulin action on endogenous glucose production           | dimensionless | `IDX_X3`               |
| 8     | D1   | Gut carbohydrate compartment 1                            | mmol          | `IDX_D1`               |
| 9     | D2   | Gut carbohydrate compartment 2                            | mmol          | `IDX_D2`               |

Defined in [src/envs/hovorka_model.py](../src/envs/hovorka_model.py)
lines 38-58 (`STATE_DIM`, `IDX_*`, `STATE_NAMES`).

## 2. Equation-by-equation audit

For each equation: math, code location, units of every term, and how
faithfully the equation is implemented (direct / approximated /
modified). See [docs/hovorka_equations.md](hovorka_equations.md) for
the canonical math.

### Eq. (F01_c)  Non-insulin-dependent glucose flux saturation

Math:

\[
F_{01,c}(G) = \begin{cases}
F_{01}                    & G \ge 4.5 \text{ mmol/L} \\
F_{01} \cdot G / 4.5      & G < 4.5 \text{ mmol/L}
\end{cases}
\]

Implementation:
[src/envs/hovorka_model.py:130-134](../src/envs/hovorka_model.py).
Threshold `4.5` lives in `HovorkaConstants.glucose_threshold_low_mmol_l`.

Units: `params.F01` is mmol/(kg*min) (Hovorka 2004 per-kg, stored
directly without body-weight scaling); `G_mmol_l` is mmol/L; ratio
`G/4.5` is dimensionless. Output `F01_c` is mmol/(kg*min). **Direct
implementation.**

### Eq. (FR)  Renal glucose clearance

Math:

\[
F_R(G) = \begin{cases}
0                                           & G < 9 \text{ mmol/L} \\
0.003 \cdot (G - 9) \cdot V_G               & G \ge 9 \text{ mmol/L}
\end{cases}
\]

Implementation:
[src/envs/hovorka_model.py:136-140](../src/envs/hovorka_model.py).
Both `9 mmol/L` and `0.003` live in `HovorkaConstants` so they're swappable.

Units: `(G - 9)` is mmol/L; `VG` is L/kg (per-kg); `0.003` has units
1/min. Result has units `(1/min) * (mmol/L) * (L/kg) = mmol/(kg*min)`.
**Direct.**

### Eq. (UG)  Gut glucose appearance

Math:

\[
U_G = A_G \cdot D_2 / T_{maxG}
\]

Implementation:
[src/envs/hovorka_model.py:142-144](../src/envs/hovorka_model.py).

Units: `D2` mmol/kg (per-kg); `TmaxG` min; `AG` dimensionless. Result
mmol/(kg*min). **Direct.**

### Eq. (1)  Glucose accessible compartment

Math:

\[
\frac{dQ_1}{dt} = -F_{01,c} - x_1 Q_1 + k_{12} Q_2 - F_R + EGP_0 (1 - x_3) + U_G
\]

Implementation:
[src/envs/hovorka_model.py:150-158](../src/envs/hovorka_model.py).

Term-by-term unit check (target mmol/(kg*min)):

| Term            | Code                 | Units                                                                         |
| --------------- | -------------------- | ----------------------------------------------------------------------------- |
| F01_c           | `F01_c`              | mmol/(kg*min)                                                                 |
| x1*Q1           | `x1 * Q1`            | (1/min) * (mmol/kg) = mmol/(kg*min)                                           |
| k12*Q2          | `params.k12 * Q2`    | (1/min) * (mmol/kg) = mmol/(kg*min)                                           |
| FR              | `FR`                 | mmol/(kg*min)                                                                 |
| EGP0*(1-x3)     | `params.EGP0*(1-x3)` | mmol/(kg*min) * dimensionless = mmol/(kg*min)                                 |
| UG              | `UG`                 | mmol/(kg*min)                                                                 |

All consistent. **Direct.**

### Eq. (2)  Glucose non-accessible compartment

Math: `dQ2/dt = x1*Q1 - (k12 + x2)*Q2`.

Implementation:
[src/envs/hovorka_model.py:160](../src/envs/hovorka_model.py).
Units: `mmol/(kg*min)`. **Direct.**

### Eq. (3) and (4)  Subcutaneous insulin S1, S2

Math:
- `dS1/dt = u(t) - S1/TmaxI`
- `dS2/dt = S1/TmaxI - S2/TmaxI`

Implementation:
[src/envs/hovorka_model.py:163-166](../src/envs/hovorka_model.py).

Units: `u(t)` is mU/(kg*min) (per-kg closure built in
[src/envs/insulin.py](../src/envs/insulin.py)); `S1` is mU/kg, so
`S1/TmaxI` is mU/(kg*min); both sides mU/(kg*min). **Direct.**

### Eq. (5)  Plasma insulin

Math: `dI/dt = S2/(TmaxI * VI) - ke * I`.

Implementation:
[src/envs/hovorka_model.py:168](../src/envs/hovorka_model.py).

Units: `S2` is mU/kg, `VI` is L/kg, so `S2/(TmaxI*VI)` =
(mU/kg) / (min * L/kg) = mU/(L*min) (the kg cancels, leaving an
intensive plasma insulin rate); `ke*I` = (1/min)*(mU/L) = mU/(L*min).
**Direct.**

### Eq. (6), (7), (8)  Insulin action x1, x2, x3

Math: `dxi/dt = -kai * xi + kbi * I` for i in {1, 2, 3}.

Implementation:
[src/envs/hovorka_model.py:171-176](../src/envs/hovorka_model.py).

Unit derivation for `kbi`:
- For x1 and x2 (both 1/min), `kbi*I` must be 1/min^2, so kbi has units
  `(1/min^2) / (mU/L) = L / (mU * min^2)`.
- For x3 (dimensionless), `kb3*I` must be 1/min, so kb3 has units
  `L / (mU * min)`.

In code, `kbi = kai * SIi` where `SIi` is the insulin sensitivity. Per
Hovorka 2004 these have different unit dimensions for the three
sensitivities. The standard published values are quoted in
`(mU * L / min)^-1` and the resulting `kbi` time-constants behave
correctly in simulation; the unit dimensionalities for x1/x2 vs x3
match the standard Hovorka formulation. **Direct (units consistent
with Hovorka 2004 convention).**

### Eq. (9), (10)  Gut absorption D1, D2

Math:
- `dD1/dt = m(t) - D1/TmaxG`
- `dD2/dt = D1/TmaxG - D2/TmaxG`

Implementation:
[src/envs/hovorka_model.py:179-183](../src/envs/hovorka_model.py).

Units: `m(t)` is mmol/(kg*min) (built at the env layer by dividing
`MealSchedule.get_rate_mmol_per_min` by `body_weight_kg`), `D` is
mmol/kg, so `D/TmaxG` is mmol/(kg*min). **Direct.**

## 3. Unit-consistency checklist

These are the unit boundaries most prone to silent double-conversion.
Each was traced from caller -> ODE.

### 3a. AG applied exactly once

`AG` (carbohydrate bioavailability, default 0.8) appears in:
- `HovorkaConstants.AG`
  ([src/envs/parameters.py:49](../src/envs/parameters.py)).
- Copied into `HovorkaPatientParams.AG`
  ([src/envs/parameters.py:209](../src/envs/parameters.py)) so the ODE
  can use it without dereferencing the constants block.
- Used **once** in `hovorka_rhs` as `UG = params.AG * D2 / TmaxG`
  ([src/envs/hovorka_model.py:144](../src/envs/hovorka_model.py)).

`AG` is **not** applied in
[src/envs/meals.py](../src/envs/meals.py) -- `get_rate_g_per_min` and
`get_rate_mmol_per_min` carry the *raw* carbohydrate ingested. Verified
in `MealSchedule.get_rate_mmol_per_min`
([src/envs/meals.py:97-104](../src/envs/meals.py)).

**Verdict: PASS.** AG is applied exactly once at the gut-output boundary.

### 3b. Carbs grams -> mmol exactly once, then divided by BW

Two-step conversion, applied exactly once each:

1. `carbs_g_to_mmol(...)` in
   [src/envs/meals.py:103](../src/envs/meals.py) (or in the env's
   inline meal-rate closure when the env handles meals directly):
   grams/min -> mmol/min.
2. The env divides the resulting mmol/min by `body_weight_kg` to
   obtain `m(t)` in mmol/(kg*min) for the per-kg ODE
   ([src/envs/hovorka_env.py](../src/envs/hovorka_env.py),
   `_run_steps` helpers in scripts/tests).

`MealEvent.carbs_g` and `MealSchedule.get_rate_g_per_min` always
carry raw clinical grams. No code path applies either conversion
twice.

**Verdict: PASS.**

### 3c. Glucose mmol/L -> mg/dL exactly once

Conversion occurs in:
- `HovorkaGymEnv._current_glucose_mgdl`
  ([src/envs/hovorka_env.py:367-371](../src/envs/hovorka_env.py)).
- `_simulate_fasting` in
  [src/envs/basal_calibration.py:114](../src/envs/basal_calibration.py).
- The smoke / rollout scripts.

Inside the ODE, glucose lives as `Q1` (mmol/kg) and
`G_mmol_l = Q1 / VG` (mmol/L) -- VG is L/kg so the kg cancels and the
result is intensive. The mmol/L -> mg/dL conversion is applied
**only** at the env / script boundary, never inside the RHS.

**Verdict: PASS.**

### 3d. Insulin units internally consistent (per-kg)

Boundary -> internal conversions are concentrated in
[src/envs/insulin.py](../src/envs/insulin.py); they are body-weight
agnostic and operate on per-kg quantities:

- Basal: `u_per_h_to_mu_per_min(basal_u_per_kg_h)` -> mU/(kg*min).
- Bolus event: `u_to_mu(bolus_u_per_kg) / duration_min` -> mU/(kg*min).

The Hovorka S1/S2 compartments are mU/kg; plasma I is mU/L (the kg
cancels through `S2 / (TmaxI * VI)` because `VI` is L/kg). The
closure returned by `make_insulin_input_fn` always emits mU/(kg*min),
which is what the RHS expects per the inline equation comment at
line 163. The env layer divides clinical U/h pump rates and U
boluses by `body_weight_kg` before constructing these closures.

**Verdict: PASS.**

### 3e. Body weight lives only at the env boundary

Body weight is *not* a parameter of the simulator core. The
population table holds the Hovorka 2004 per-kg values (`VG_L_per_kg`,
`VI_L_per_kg`, `F01_mmol_per_kg_min`, `EGP0_mmol_per_kg_min`)
unmodified. `_build_patient_from_means`
([src/envs/parameters.py](../src/envs/parameters.py)) just reads
those per-kg values straight off the table; `HovorkaPatientParams`
carries no body-weight field; `hovorka_rhs` never multiplies by body
weight.

Body weight enters the system only at the env / boundary layer
(`HovorkaGymEnv.body_weight_kg`, default 70 kg), where it is used to:

- divide clinical U/h pump rates into per-kg mU/(kg*min) before
  forwarding to the ODE;
- divide clinical mmol/min meal rates into per-kg mmol/(kg*min);
- multiply per-kg basal values from the calibration JSON
  (`conservative_basal_u_per_kg_h`) back to clinical U/h for
  external display.

**Verdict: PASS.**

## 4. Modelling approximations (deliberate)

The following are *not* faithful reproductions of an idealised Hovorka
description; they are deliberate engineering approximations,
documented here so future readers don't mistake them for bugs.

### 4a. Bolus as 1-min finite infusion (not Dirac)

A per-kg bolus dose `b` (in U/kg) is implemented as a constant
infusion of rate `u_to_mu(b) / 1.0 min` mU/(kg*min) over
`[t0, t0 + 1]`. This avoids event-handling in `solve_ivp` and keeps
the RHS continuous. Total mU/kg delivered equals `1000 * b`
(i.e. exactly the prescribed per-kg dose). The env divides a clinical
U bolus by `body_weight_kg` before constructing the `BolusEvent`.

Implementation: `BolusEvent.rate_mu_per_kg_min`
([src/envs/insulin.py:46-58](../src/envs/insulin.py)).

**Verdict: WARNING -- documented approximation.** Acceptable for a 5-min
control interval; would need refinement before claims about sub-minute
pump kinetics.

### 4b. Meal as 15-min piecewise-constant rate

A meal of `carbs_g` grams is delivered as a constant rate
`carbs_g / duration_min` for `duration_min` minutes (default 15).
Implementation: `MealEvent.rate_g_per_min`
([src/envs/meals.py:55-65](../src/envs/meals.py)). This is a smoother
boundary condition for the gut compartments than a Dirac and matches
common AID-simulator conventions.

**Verdict: WARNING -- documented approximation.** Acceptable for the
intended use.

### 4c. Initial state set at insulin steady state

`build_fasting_state(params, glucose_mgdl, basal_u_per_kg_h)`
initialises per-kg S1, S2, I and the insulin-action compartments at
their *exact* steady-state values for the given per-kg basal. Q1
reflects the requested fasting glucose (with `Q1 = G_mmol_l * VG`,
yielding mmol/kg), and Q2 is set to its quasi-steady-state value.
Implementation:
[src/envs/patient_profiles.py:53-104](../src/envs/patient_profiles.py).

**Verdict: WARNING -- assumption.** This avoids a spurious early-episode
transient at t=0 and is appropriate for fasting-start episodes; if you
ever want post-meal start states, you would need to seed D1, D2 / Q1
differently.

## 5. Parameter / sampling audit

### 5a. Constants vs sampled parameters

`HovorkaConstants` holds parameters that are deliberately fixed across
patients (`TmaxI=55 min`, `AG=0.8`, glucose thresholds, renal
coefficient). Body weight is not a model parameter -- it lives at
the env boundary instead, see section 3e.
`HovorkaPopulationParameter` holds means / SDs for sampled per-patient
parameters (per-kg).

After this audit pass, `HovorkaPopulationParameter` carries
`sampling_mode` ("normal" / "uniform" / "fixed") plus optional
`lower` / `upper`. `sample_virtual_patient` dispatches on `sampling_mode`:

- `normal` requires non-None `std`.
- `uniform` requires non-None `lower` and `upper`.
- `fixed` (or `sampled=False`) keeps the parameter at its `mean`.

This removes the "sampled=True / std=None" warning previously emitted
for `TmaxG_min`.

### 5b. TmaxG and TmaxI decisions (locked)

| Parameter   | Stored where                            | Sampled?                | Rationale |
| ----------- | --------------------------------------- | ----------------------- | --------- |
| `TmaxI_min` | `HovorkaConstants.TmaxI_min`            | **No** (`sampled=False`)| Project-level decision: subcutaneous absorption is held fixed across patients. Documented in the project plan. |
| `TmaxG_min` | `HovorkaPopulationParameter.TmaxG_min`  | **Yes**, `sampling_mode="uniform"`, `lower=20`, `upper=80` | Hovorka 2004 / Wilinska 2010 do not publish a clean SD. Wilinska's CV-based estimates suggest meal absorption time-to-max varies roughly 30-60 min in real patients; we widen this slightly to [20, 80] for conservative engineering coverage. |

### 5c. Population parameter table summary

The full table lives in
[src/envs/parameters.py:97-165](../src/envs/parameters.py).
Means follow Hovorka 2004 Table 2; SDs are the published
between-subject SDs. All except `TmaxG_min` are normally sampled.

## 6. Audit verdict

| Check                                                | Status      |
| ---------------------------------------------------- | ----------- |
| Eq. (1) Q1 derivative                                | PASS        |
| Eq. (2) Q2 derivative                                | PASS        |
| Eq. (3) S1 derivative                                | PASS        |
| Eq. (4) S2 derivative                                | PASS        |
| Eq. (5) plasma I derivative                          | PASS        |
| Eq. (6) x1 derivative                                | PASS        |
| Eq. (7) x2 derivative                                | PASS        |
| Eq. (8) x3 derivative                                | PASS        |
| Eq. (9) D1 derivative                                | PASS        |
| Eq. (10) D2 derivative                               | PASS        |
| F01_c low-glucose correction                         | PASS        |
| Renal clearance FR                                   | PASS        |
| EGP0 * (1 - x3) endogenous production                | PASS        |
| Meal appearance UG                                   | PASS        |
| AG applied exactly once                              | PASS        |
| Carbs grams -> mmol exactly once                     | PASS        |
| Glucose mmol/L -> mg/dL exactly once                 | PASS        |
| Insulin internal units consistent (mU, mU/min, mU/L) | PASS        |
| Body-weight scaling applied exactly once             | PASS        |
| Bolus modelled as 1-min finite infusion              | WARNING (documented approximation) |
| Meal modelled as 15-min piecewise rate               | WARNING (documented approximation) |
| Fasting initial state assumes insulin steady state   | WARNING (documented assumption)    |
| TmaxG sampling                                       | PASS (uniform on [20, 80] min)     |
| TmaxI fixed                                          | PASS (constant, never sampled)     |

**Overall verdict: PASS, with three documented WARNINGs that are
deliberate modelling choices (not bugs).**

## 7. Project-level decisions reaffirmed

These are non-negotiable for the rest of the project unless explicitly
revisited by the project lead:

- **One nominal basal across patients.** Computed from the nominal
  patient by `find_nominal_basal`; written to
  `artifacts/nominal_basal.json`. Latest run:
  `equilibrium = 0.3843 U/h`, `conservative = 0.3074 U/h`.
- **Conservative basal = 0.8 x equilibrium basal.** Project chooses
  *intentional under-basalization* for safety: with conservative basal
  and no controller corrections, fasting glucose drifts up rather than
  down, so a passive failure of the controller leaves the patient
  hyperglycemic (recoverable) rather than hypoglycemic
  (catastrophic). Conservative basal is verified by
  `tests/test_hovorka_physiology.py::test_conservative_basal_is_safe_but_under_equilibrium`.
- **No per-patient basal personalisation.**
- **TmaxI fixed.**
- **Boundary unit conventions:** glucose mg/dL, carbs g, insulin U/h
  externally; mmol, mU, min internally.

## 8. Provisional choices to revisit later

### 8a. Gym observation vector (locked shape)

The RL-facing observation is a **flat 14-dimensional** normalized vector
(documented field order in
[`src/envs/rl_spec.py::OBSERVATION_FIELDS`](../src/envs/rl_spec.py)),
constructed by
[`HovorkaGymEnv._build_observation`](../src/envs/hovorka_env.py).
The first glucose channels flow through
[`ObservationLayer.observe_glucose_mgdl`](../src/envs/cgm_sensor.py)
(default: identity on true plasma glucose).

**Primary RL controller (final pivot):** **Stable-Baselines3 PPO** with a
**feed-forward MLP** policy and **explicit 48-frame observation stacking**.
The env still emits a **14-D** base vector per step; the policy input is the
**flattened** stack (**48 × 14 = 672**), giving roughly **4 hours** of
history at **5-minute** steps. The policy is **not recurrent**; temporal
context comes from the stacked inputs.

A **previously considered** path used **custom Recurrent SAC + GRU** with
sequence replay and off-policy recurrent infrastructure; that direction is
**superseded** for the current milestone—see
[`docs/rl_training_plan.md`](rl_training_plan.md).

Do **not** silently shrink or reorder `HovorkaGymEnv.observation_space`
without updating `rl_spec.py`, trained agents, and tests together.

### 8b. CGM / observation-error modelling (deferred)

**CGM/noise modelling is intentionally deferred to future work.**
[src/envs/cgm_sensor.py](../src/envs/cgm_sensor.py) defines
`ObservationLayer` and `IdentityObservationLayer`: the controller’s
glucose observation equals true simulator glucose. No sensor lag, AR noise,
bias drift, dropout, or pressure effects run in the active loop. A future
subclass may sit between the ODE and `_build_observation` without changing
`HovorkaGymEnv`’s solver or safety logic (which continue to use true glucose).

## 9. Suggested next steps after this pass

1. Glycemic-metrics module (`src/evaluation/metrics.py`): TIR, TBR, LBGI/HBGI, MAGE, mean / SD / CV.
2. Rule-based and PID baseline controllers.
3. Safety shield (hard limits on insulin command given current glucose).
4. **PPO** training (**Stable-Baselines3**, **48-frame stacked** observations, feed-forward policy).
   *Previously considered / archived:* custom Recurrent SAC + GRU + replay buffer + sequence sampling (not the main path).
5. End-to-end evaluation pipeline.
