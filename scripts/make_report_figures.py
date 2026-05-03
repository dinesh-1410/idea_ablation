"""Generate the final report figures.

This entry-point script will consume the unified evaluation results
and produce the figures used in the project report: comparative
time-in-range plots, per-patient breakdowns, learning curves, example
trajectory overlays, and (when a non-identity observation layer exists)
CGM-vs-true-glucose comparisons. Outputs go
to `outputs/figures/`.
"""
