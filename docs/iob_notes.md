# Insulin-on-Board (IOB) Notes

Working notes on the OpenAPS-style insulin-on-board calculator at
`src/safety/iob.py` and its integration into the safety shield at
`src/controllers/safety_shield.py`.

> **Disclaimer.** Academic simulation-only research code. Not a medical
> device, not clinical software, not intended for any patient-facing
> use.

## Curve

* The implementation follows the **OpenAPS rapid-acting exponential
  IOB curve** for Humalog-like insulin.
* **DIA** is fixed to **300 min** (5 h).
* **Peak** is fixed to **75 min**.
* The closed-form is parameterised by

  ```text
  tau = peak * (1 - peak / end) / (1 - 2 * peak / end)
  a   = 2 * tau / end
  S   = 1 / (1 - a + (1 + a) * exp(-end / tau))
  ```

  with `end = DIA`. Activity per minute is

  ```text
  activity(t) = (S / tau^2) * t * (1 - t / end) * exp(-t / tau)
  ```

  and remaining IOB fraction is

  ```text
  iob(t) = 1 - S * (1 - a) * (
    (t^2 / (tau * end * (1 - a)) - t / tau - 1) * exp(-t / tau) + 1
  )
  ```

  By construction `iob(0) = 1`, `iob(DIA) = 0`, and the activity
  integrates to 1 over `[0, DIA]`. The activity peak is exactly at
  `t = peak`. There is **no linear-decay fallback**.

## Net IOB convention (scheduled basal handling)

* IOB is computed **net of scheduled basal**.
* The **scheduled basal reference is the simulator's drift-free
  fasting equilibrium basal rate** -- i.e. the value calibrated by
  `scripts/calibrate_nominal_basal.py` and stored under
  `equilibrium_basal_u_per_kg_h` in `artifacts/nominal_basal.json`
  (≈ **0.38 U/h** at 70 kg).
* The IOB module *aliases* this value via
  `src.safety.iob.default_scheduled_basal_ref_u_per_h`, which calls
  `src.envs.hovorka_env.load_equilibrium_basal_u_per_h`. **It does not
  invent a new basal constant.** If the artefact is missing, the
  loader's documented fallback (~0.384 U/h at 70 kg) is used and a
  warning is logged.
* Scheduled basal **is not counted** as extra IOB. Only **deviations**
  from scheduled basal are converted into basal events via

  ```text
  net_basal_units = (actual_basal_u_per_h - scheduled_basal_ref_u_per_h)
                    * (dt_min / 60)
  ```
* If `actual_basal == scheduled_basal_ref` the event is exactly 0 U
  (skipped).
* If `actual_basal < scheduled_basal_ref` the event is **negative**.
  Negative events are **kept**, not skipped, and contribute negative
  IOB.
* **Negative IOB is allowed** and represents prior under-delivery
  relative to the equilibrium basal reference.

## Event representation

Insulin events use a flat dict shape (typed as `InsulinEvent`):

```python
{
    "time_min": float,                # absolute episode time
    "insulin_units": float,           # signed; basal events may be < 0
    "kind": "bolus" | "basal_deviation" | "meal_bolus" | "correction",
}
```

`compute_total_iob(events, current_time_min)` returns:

```python
{
    "iob": float,                 # signed net IOB (U)
    "positive_iob": float,        # max(0, iob)
    "activity": float,            # signed activity (U / min)
    "basal_iob": float,           # net basal-deviation IOB (U)
    "bolus_iob": float,           # bolus + correction + meal_bolus IOB (U)
    "active_event_count": int,
}
```

Events with age `< 0` (future) or `>= DIA` (expired) contribute zero.

## Safety-shield integration

* The shield (`IOBSafetyShield` in
  `src/controllers/safety_shield.py`) caps **only positive net IOB**
  using `DEFAULT_MAX_POSITIVE_NET_IOB_U = 6.0 U`.
* The candidate basal is committed at age 0, so `iob_fraction(0) = 1`
  makes the projection exactly linear and the clip is analytic:

  ```text
  projected_iob = pre_action_iob
                + (candidate_u_per_h - scheduled_basal_ref_u_per_h)
                  * (dt_min / 60)

  if max(0, projected_iob) > 6:
      candidate <- scheduled_basal_ref_u_per_h
                 + (6 - pre_action_iob) * 60 / dt_min
      candidate <- max(min_basal_u_per_h, candidate)
  ```
* **Negative net IOB is never clipped** -- the shield only refuses
  *additional* over-delivery once the cap is reached.

## Env wiring

`HovorkaGymEnv` (in `src/envs/hovorka_env.py`):

* Loads both `conservative_basal_u_per_kg_h` and
  `equilibrium_basal_u_per_kg_h` from the same JSON artefact.
  `equilibrium_basal_u_per_h` is exposed as a property and surfaces in
  `info["equilibrium_basal_u_per_h"]`.
* On every 5-minute control step:
  - removes expired events (`age >= DIA`),
  - adds the new basal-deviation event (skipping exact zero),
  - allows external bolus/correction injection via
    `env.add_insulin_event(...)`,
  - writes `info["iob"]` from
    `compute_total_iob(env.iob_events, env._t_min)`.
* Accepts an optional `safety_shield=...` constructor argument or
  `env.set_safety_shield(...)` setter; when present, the env applies
  the shield to every candidate basal *before* integrating the ODE,
  and records the decision under `info["shield_decision"]`.

## Debugging

Run `python scripts/plot_iob_curves.py` to plot the IOB and activity
curves over `[0, 300]` min and visually confirm:

* IOB fraction starts at 1 and smoothly decays to 0.
* Activity rises to a peak near 75 min and decays to 0 by 300 min.

## Tests

* `tests/test_iob.py` -- closed-form curve sanity, dose linearity,
  basal-deviation sign, negative IOB support, expiry.
* `tests/test_safety_shield.py` -- pass-through, clip-to-cap, env
  integration (`info["iob"]`, optional shield wiring, event pruning).
