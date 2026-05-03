"""Unit tests for the PID controller.

This module will hold tests covering: proportional / integral /
derivative term computations on synthetic error signals, anti-windup
behaviour at saturation, output clamping, and conformance to the
common controller interface (`reset` / `act`).
"""
