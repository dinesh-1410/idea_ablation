"""PID baseline controller.

This module will implement a discrete-time PID controller acting on the
CGM measurement relative to a glucose set-point, with anti-windup,
output saturation, and configurable gains loaded from
`config/controller_pid.yaml`.
"""
