"""Rule-based baseline controller.

This module will implement a simple rule-based insulin dosing baseline:
constant basal rate plus threshold-driven adjustments around a target
glucose band, with low-glucose suspend logic. Used purely as a baseline
for comparison against PID and RL controllers.
"""
