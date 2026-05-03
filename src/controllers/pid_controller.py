"""PID baseline controller.

This module will implement a discrete-time PID controller acting on the
env glucose observation relative to a glucose set-point (identity
observation layer for now; CGM/noise modelling deferred), with anti-windup,
output saturation, and configurable gains loaded from
`config/controller_pid.yaml`.
"""
