# Safety Shield Notes

Working notes on the safety shield applied to every controller's output:
low-glucose suspend logic, maximum bolus / basal limits, insulin-on-board
caps, and rate-of-change clamps. Includes the rationale for each
threshold.

## Active rules

* **Positive-IOB cap.** OpenAPS-style net IOB is projected forward by
  the candidate basal-deviation event and clipped to keep
  `max(0, projected_iob) <= 6 U`. Implementation in
  `src/controllers/safety_shield.py` (class `IOBSafetyShield`) using
  the calculator at `src/safety/iob.py`. The scheduled-basal reference
  is the simulator's drift-free fasting equilibrium basal (~0.38 U/h
  at 70 kg) loaded from the existing
  `equilibrium_basal_u_per_kg_h` artefact -- it is not duplicated as
  a new constant. See [`docs/iob_notes.md`](iob_notes.md) for the full
  IOB curve, sign convention, and env wiring.

## Planned

* Low-glucose suspend (LGS).
* Maximum bolus / basal magnitude.
* Insulin-rate-of-change clamp.
* Catastrophic-glucose hard suspend.
