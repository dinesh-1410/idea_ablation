"""Smoke test for the observation / deferred-CGM layer.

Runs :class:`IdentityObservationLayer` on a few values (no plotting).
CGM/noise modelling is intentionally deferred to future work.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.envs.cgm_sensor import IdentityObservationLayer  # noqa: E402


def main() -> None:
    layer = IdentityObservationLayer()
    for g in (90.0, 120.0, 180.0):
        y = layer.observe_glucose_mgdl(g, t_min=0.0)
        print(f"true={g:.1f} -> observed={y:.1f} (expect equal)")


if __name__ == "__main__":
    main()
