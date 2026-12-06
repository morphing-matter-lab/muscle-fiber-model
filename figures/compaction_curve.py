"""Compaction-curve figure ("uncertainty.pdf" in the paper): measured batch areas,
weighted power-law fit, and 95% prediction band.

Reproduces stats.ipynb (deleted; preserved in git history):
  - the batch data points of the merged compaction study (normalized by the
    initial gel area, hardcoded in stats.ipynb cell 17; the original
    data/compaction_data.csv was never committed),
  - the fitted population curve  s(t) = a (t + t0)^-b  with (a, b) = (1.309, 0.5515)
    as used by the simulation (config.A_CURVE / config.B_CURVE),
  - the 95% prediction band from data/area_prediction_intervals.csv (sampled
    fit + band as used for the published figure).

Usage:  python figures/compaction_curve.py [--out figures/output]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import matplotlib.pyplot as plt
import numpy as np

import config
import utils

INIT_AREA_MM2 = 28.56  # initial gel area of the 2-post molds (mm^2)

# Merged compaction-study batch means, normalized by the initial gel area
# (stats.ipynb cell 17; t in hours). These are the points of the paper's
# compaction figure.
T_BATCH = np.array([2, 3.5, 4.25, 5.75, 6, 7.5, 23, 24, 25, 28.5, 30, 30, 32.5,
                    38, 46.5, 48, 48, 51.75, 54.5, 72, 72.5])
S_BATCH = np.array([0.815450477, 0.623624856, 0.289453782, 0.447244106, 0.389906471,
                    0.341560599, 0.165998802, 0.220857047, 0.172457983, 0.159971989,
                    0.192372929, 0.150282839, 0.160196078, 0.20099386, 0.138926138,
                    0.140679272, 0.164561664, 0.137969188, 0.131959661, 0.127359944,
                    0.126437505])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="figures/output")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # fit + band sampled on the published grid (area_prediction_intervals.csv)
    band = utils.read_csv_to_array("data/area_prediction_intervals.csv")
    t, s, half = band[:, 0], band[:, 1], band[:, 2]

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.errorbar(T_BATCH, S_BATCH, fmt="o", capsize=4, color="tab:blue",
                label="Measured batch mean")
    ax.plot(t, s, "k-", label="Weighted fit")
    ax.fill_between(t, s - half, s + half, alpha=0.5, label="95% prediction band")

    # the curve actually used to drive the simulation
    t_fit = np.linspace(0, 72, 500)
    ax.plot(t_fit, config.compaction_curve(t_fit), "k--", lw=1,
            label=f"Simulation input: {config.A_CURVE} (t + {config.T0_CURVE:.3f})$^{{-{config.B_CURVE}}}$")

    # milestone markers used by the simulation (area-matched states)
    for label, area in [("3.5 h", config.AREA_MEAN_35H), ("72 h", config.AREA_72H_MEASURED),
                        ("7 D", config.AREA_MEAN_7D)]:
        ax.axhline(area, color="gray", lw=0.5, ls=":")
        ax.annotate(label, xy=(70, area), fontsize=8, color="gray", va="center")

    ax.set_xlabel("time (h)")
    ax.set_ylabel("normalized area  s(t)")
    ax.set_xlim(0, 74)
    ax.set_ylim(0, 0.9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(args.out, "compaction_curve.pdf")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
