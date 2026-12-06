"""Uncertainty-propagation figure: fiber alignment at 72 h under the compaction
band.

Three simulations driven by the fitted population curves -- upper band, mean,
lower band (TODO S4): the compaction variability measured across samples is
propagated through the mechanics to the predicted dispersion field. Replaces
the historical artificial stretch-ramp states (the notebook's
linspace(1/sqrt(0.12225), 1/sqrt(0.08239), 1000)).

States required (all 2-post geometry, saved at the fixed 72 h step; the band
runs write to their own out-dirs data/band_upper, data/band_lower):
  V_band_upper_72h / Phi_band_upper_72h   (simulation.py --compaction-curve upper)
  V_720            / Phi_720              (simulation.py, mean curve)
  V_band_lower_72h / Phi_band_lower_72h   (simulation.py --compaction-curve lower)

Usage:  python figures/uncertainty.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import igl
import matplotlib.pyplot as plt
import numpy as np

import config
import utils

STATES = [
    ("upper band", ("data/band_upper", "V_band_upper_72h")),
    ("mean", ("data", "V_720")),
    ("lower band", ("data/band_lower", "V_band_lower_72h")),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="figures/output")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    P, F = utils.load_mesh(config.GEOMETRY["2post"]["mesh"])
    rest_area = np.sum(igl.doublearea(P, F))

    fig, axes = plt.subplots(1, len(STATES), figsize=(3.2 * len(STATES), 3.6))
    im = None
    for ax, (label, (state_dir, name)) in zip(axes, STATES):
        try:
            V = np.load(os.path.join(state_dir, f"{name}.npy"))
            Phi = np.load(os.path.join(state_dir, f"Phi_{name[2:]}.npy"))
        except FileNotFoundError as e:
            print(f"missing state {name} ({e}) -- run: python simulation.py "
                  f"--geometry 2post --compaction-curve {label.split()[0] if label != 'mean' else 'mean'}")
            continue
        _, eta, _ = utils.extract_parameters(Phi)
        area_ratio = np.sum(igl.doublearea(V, F)) / rest_area
        im = ax.tripcolor(V[:, 0], V[:, 1], F, eta, cmap="turbo", vmin=0, vmax=0.5,
                          shading="flat", rasterized=True)
        ax.set_title(f"{label}\narea ratio {area_ratio:.3f}", fontsize=10)
        ax.set_aspect("equal")
        ax.axis("off")

    if im is None:
        print("no states found; nothing to plot")
        return
    fig.colorbar(im, ax=axes, label=r"dispersion factor $\eta$", shrink=0.85, pad=0.02)
    out = os.path.join(args.out, "uncertainty_sim.pdf")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
