# Evaluation Protocol

Definition of the shared evaluation protocol applied to all three
controllers: patient suite, meal scenarios, env reproducibility seeds
(identity observation layer; **CGM/noise modelling intentionally deferred
to future work**),
episode length, number of episodes per condition, and the reported glycemic
metrics.

For the **RL controller** slot, evaluation assumes **Stable-Baselines3
PPO** with **48-frame stacked observations** (flattened **672-D** input
from the **14-D** base vector), **feed-forward** policy (not recurrent), and **raw PPO actions passing through the safety shield** before
delivery—the **delivered safe action** is what affects the simulator.

## Clinical and safety metrics (reported)

The following metrics remain in scope for all controllers, consistent with
the rest of the project documentation:

- Time in range **70–180** mg/dL (TIR)
- Time in range **70–250** mg/dL
- Time below **70** mg/dL
- Time below **54** mg/dL
- Time above **180** mg/dL
- Time above **250** mg/dL
- Mean glucose
- Coefficient of variation (CV)
- LBGI / HBGI
- Total daily insulin
- **Safety shield intervention** rate
- **Episode failure** rate

_Placeholder; additional procedural detail will be added once the evaluation suite is fixed._
