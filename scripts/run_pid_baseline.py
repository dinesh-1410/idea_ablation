"""Run the PID baseline controller across the evaluation suite.

This entry-point script will load the PID controller config, build
the evaluation patient suite, run rollouts under the safety shield,
compute glycemic metrics, and write per-episode trajectories and
aggregated results to `outputs/`.
"""
