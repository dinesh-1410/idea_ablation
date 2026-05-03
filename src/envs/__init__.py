"""Simulation environments and physiological sub-models.

This subpackage contains the Hovorka glucose-insulin ODE model, the
gym-style environment wrapper, the modular observation / deferred-CGM
boundary (`src/envs/cgm_sensor.py`), the meal generator, the
subcutaneous insulin kinetics module, and the patient profile definitions.

CGM/noise modelling is intentionally deferred to future work; the default
observation layer is the identity on true simulator glucose.
"""
