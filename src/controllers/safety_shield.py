"""Safety shield for insulin dosing.

This module will implement a post-hoc safety filter applied to the
output of any controller. Planned features include: low-glucose suspend,
maximum bolus / basal rate limits, insulin-on-board (IOB) caps, and
rate-of-change clamps. The shield is the final layer between any
controller and the simulator's insulin pump input.
"""
