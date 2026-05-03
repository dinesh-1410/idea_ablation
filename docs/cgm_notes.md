# CGM / observation notes

**CGM/noise modelling is intentionally deferred to future work.**

The package entry point is `src/envs/cgm_sensor.py`:

- **`ObservationLayer`** — abstract boundary from simulator true plasma glucose (mg/dL)
  to the value used in the **policy observation vector** (and `info["observed_glucose_mgdl"]`).
- **`IdentityObservationLayer`** — pass-through: `observed_glucose = true_glucose`.

The **active simulation loop** does not apply sensor lag, AR noise, dropout, bias drift, or
pressure effects. Safety and reward use **true** simulator glucose (`info["glucose_mgdl"]`);
the controller’s normalised glucose channel uses the observation layer output (identical today).

Future subclasses can keep the same API and plug in between the Hovorka model and
`HovorkaGymEnv._build_observation`.
