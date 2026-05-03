"""Evaluate all controllers on the shared evaluation suite.

This entry-point script will run the rule-based, PID, and trained
recurrent SAC controllers through the same evaluation protocol and
patient suite, and write a unified results bundle (per-controller
metrics and trajectories) to `outputs/results/`.
"""
