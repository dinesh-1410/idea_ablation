"""Quick visual sanity check for the OpenAPS Humalog IOB / activity curves.

Plots ``humalog_iob_fraction`` and ``humalog_activity_fraction_per_min``
over ``[0, DIA]`` for the project defaults (DIA=300 min, peak=75 min).
Use this to confirm the curve shape after any change to the IOB module:

    python scripts/plot_iob_curves.py             # show window
    python scripts/plot_iob_curves.py --out figures/iob_curves.png

Expected qualitative behaviour:

* IOB fraction starts at 1 and smoothly decays to 0 by 300 min.
* Activity rises to a peak near 75 min and then decays to 0 by 300 min.

Disclaimer: academic simulation-only research code; not a medical
device.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.safety.iob import (  # noqa: E402  (path setup above)
    HUMALOG_DIA_MIN,
    HUMALOG_PEAK_MIN,
    humalog_activity_fraction_per_min,
    humalog_iob_fraction,
)


def plot_iob_curves(out_path: Optional[Path] = None) -> None:
    import matplotlib.pyplot as plt

    ts = np.arange(0.0, HUMALOG_DIA_MIN + 1.0, 1.0)
    iob = np.array([humalog_iob_fraction(float(t)) for t in ts])
    activity = np.array(
        [humalog_activity_fraction_per_min(float(t)) for t in ts]
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True)
    axes[0].plot(ts, iob, color="tab:blue", linewidth=1.7)
    axes[0].set_ylabel("IOB fraction")
    axes[0].set_title(
        f"OpenAPS Humalog IOB curve (DIA={HUMALOG_DIA_MIN:.0f} min, "
        f"peak={HUMALOG_PEAK_MIN:.0f} min)"
    )
    axes[0].axhline(0.0, color="grey", linewidth=0.5)
    axes[0].axhline(1.0, color="grey", linewidth=0.5)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ts, activity, color="tab:red", linewidth=1.7)
    axes[1].axvline(HUMALOG_PEAK_MIN, color="black", linewidth=0.7, linestyle="--",
                    label=f"peak = {HUMALOG_PEAK_MIN:.0f} min")
    axes[1].set_ylabel("Activity fraction (1/min)")
    axes[1].set_xlabel("Minutes since dose")
    axes[1].set_xlim(0.0, HUMALOG_DIA_MIN)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"[plot_iob_curves] wrote {out_path}")
    else:
        plt.show()


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="If set, save the figure to this path instead of showing it.",
    )
    args = parser.parse_args(argv)
    plot_iob_curves(out_path=args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
