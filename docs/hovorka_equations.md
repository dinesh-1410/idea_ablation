# Hovorka 2004 equations used in this repo

This document tracks the equations implemented in `src/envs/hovorka_model.py`.
The current simulator uses a simplified gut model:

- meals are discrete events `(time_min, DG_mmol_per_kg)`,
- gut appearance `UG` uses the Hovorka closed-form expression,
- only the *latest* meal is used at each RHS call.

Reference: Hovorka R. *et al.* (2004), *Physiol. Meas.* 25, 905-920.

## State vector and units

The state is 8-dimensional:

| Index | Variable | Meaning | Unit |
| --- | --- | --- | --- |
| 0 | `Q1` | accessible glucose mass per kg | mmol/kg |
| 1 | `Q2` | non-accessible glucose mass per kg | mmol/kg |
| 2 | `S1` | subcutaneous insulin compartment 1 per kg | mU/kg |
| 3 | `S2` | subcutaneous insulin compartment 2 per kg | mU/kg |
| 4 | `I` | plasma insulin concentration | mU/L |
| 5 | `x1` | insulin action on glucose distribution | 1/min |
| 6 | `x2` | insulin action on glucose disposal | 1/min |
| 7 | `x3` | insulin action on endogenous glucose production | dimensionless |

`G = Q1 / VG` is plasma glucose concentration in mmol/L.

## Inputs

- `u(t)` (insulin infusion): mU/(kg*min), provided by `insulin_input_fn`.
- Meals are discrete events from `MealSchedule`:
  - `time_min`
  - `DG_mmol_per_kg`

`AG` and `TmaxG` are fixed model constants from patient parameters.

## Auxiliary terms

Low-glucose saturation term:

\[
F_{01,c}(G)=
\begin{cases}
F_{01}, & G \ge 4.5 \\
F_{01}\cdot G/4.5, & G < 4.5
\end{cases}
\]

Renal clearance:

\[
F_R(G)=
\begin{cases}
0, & G < 9 \\
0.003 \cdot (G-9)\cdot V_G, & G \ge 9
\end{cases}
\]

Closed-form gut appearance using only the latest meal with `meal_time <= t`:

\[
\tau = t - t_{\text{meal}}, \quad DG = DG_{\text{meal}}
\]
\[
U_G =
\begin{cases}
DG \cdot A_G \cdot \tau \cdot \exp(-\tau/T_{maxG}) / T_{maxG}^2, & \tau \ge 0 \\
0, & \tau < 0
\end{cases}
\]

If no prior meal exists, `UG = 0`.

## Differential equations

\[
\frac{dQ_1}{dt} = -F_{01,c} - x_1Q_1 + k_{12}Q_2 - F_R + U_G + EGP_0(1-x_3)
\]
\[
\frac{dQ_2}{dt} = x_1Q_1 - (k_{12}+x_2)Q_2
\]
\[
\frac{dS_1}{dt} = u(t) - S_1/T_{maxI}
\]
\[
\frac{dS_2}{dt} = S_1/T_{maxI} - S_2/T_{maxI}
\]
\[
\frac{dI}{dt} = S_2/(T_{maxI}V_I) - k_eI
\]
\[
\frac{dx_1}{dt} = -k_{a1}x_1 + k_{b1}I
\]
\[
\frac{dx_2}{dt} = -k_{a2}x_2 + k_{b2}I
\]
\[
\frac{dx_3}{dt} = -k_{a3}x_3 + k_{b3}I
\]

## Notes

- This simplified environment intentionally ignores older meals after a
  newer meal occurs; schedule design enforces large meal separation
  (>= 4 hours) so older tails are negligible for controller training.
  Generated meal-days in ``data/generated/`` sample breakfast in **390–510** min,
  lunch in **750–870** min, and dinner in **1140–1260** min since midnight
  (5-min grid), so the latest breakfast and earliest lunch are at least
  4 h apart.
- Body weight scaling is handled at the env boundary.
