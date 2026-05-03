"""Glycemic outcome metrics.

This module will implement the standard in-silico evaluation metrics
computed from a glucose trajectory (policy observation; identity until
CGM modelling): time-in-range (70-180 mg/dL),
time-below-range, time-above-range, mean glucose, glucose variability
(SD, CV), LBGI / HBGI, and any safety event counts (hypo / severe hypo).
"""
