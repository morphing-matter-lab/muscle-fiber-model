"""Side-by-side comparison of the measured and simulated fiber alignment fields,
per timepoint (3.5 h, 72 h, 7 D), 2-post geometry.

Replaces exp_results.py + sim_results.py. The experimental panel follows
exp_results.py exactly (alpha-weighted average of the per-sample dispersion and
mean-orientation images, white quivers on a 149-pixel grid, 1 mm scale bar).
The simulation panel renders the deformed mesh directly (tripcolor for the
dispersion factor eta, quivers sampled on a 66-pixel grid) instead of the
historical polyscope screenshot + 8-bit re-decode round trip; the vector
convention matches the original net effect.

Usage:  python figures/comparison.py [--timepoint 3.5h|72h|7D|all] [--samples 1 2 3]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

import config
import utils

TIMEPOINTS = {
    "3.5h": dict(state=("data", "V_40mean"), data_dir="data/3.5hrs"),
    "72h": dict(state=("data", "V_720"), data_dir="data/72h"),
    "7D": dict(state=("data", "V_7D"), data_dir="data/7D"),
}


def averaged_experiment(data_dir, samples):
    """Alpha-weighted average of the per-sample dispersion and orientation images
    (exp_results.py logic). Returns (eta, theta, mask) images + world extent."""
    mask_img = cv2.imread(os.path.join(data_dir, "mask.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    mask = (mask_img[:, :] > 128).astype(np.float32)
    height, width = mask.shape

    eta_img = np.zeros((height, width))
    alpha = np.zeros((height, width))
    z = np.zeros((height, width), dtype=np.complex128)

    for i in samples:
        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        eta_img += utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256 * img[:, :, 3]
        alpha += img[:, :, 3]

        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_mean.png"), cv2.IMREAD_UNCHANGED)
        theta = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256 + np.pi / 2
        z += (np.cos(theta) + 1j * np.sin(theta)) * img[:, :, 3]

    eta_img /= np.clip(alpha, 1, 1e6)
    eta_img *= mask
    theta_img = np.mod(np.angle(z), np.pi)

    extent = [0, width / config.WORLD_COORDS_TO_PX, 0, height / config.WORLD_COORDS_TO_PX]
    return eta_img, theta_img, mask, extent


def plot_experiment(ax, eta, theta, mask, extent, quiver_stride=149):
    height, width = mask.shape
    im = ax.imshow(eta, cmap="turbo", origin="lower", vmin=0, vmax=0.5, extent=extent,
                   aspect="equal", alpha=mask)
    X, Y = np.meshgrid(np.arange(0, width, quiver_stride), np.arange(0, height, quiver_stride))
    U = np.cos(theta)[Y, X] * mask[Y, X]
    V = np.sin(theta)[Y, X] * mask[Y, X]
    ax.quiver(X / config.WORLD_COORDS_TO_PX, Y / config.WORLD_COORDS_TO_PX, U, V,
              color="white", headlength=0, headaxislength=0, headwidth=0, scale=50, units="width")
    ax.add_artist(AnchoredSizeBar(ax.transData, size=1.0, label="1 mm", loc="lower center",
                                  pad=0.3, color="black", frameon=False, size_vertical=0.02,
                                  fontproperties=FontProperties(size=10),
                                  bbox_to_anchor=(0.9, -0.3), bbox_transform=ax.transAxes))
    ax.set_xlim(0, width / config.WORLD_COORDS_TO_PX)
    ax.set_ylim(0, height / config.WORLD_COORDS_TO_PX)
    ax.axis("off")
    return im


def plot_simulation(ax, V, F, Phi, extent, quiver_stride=66):
    """Deformed-mesh dispersion field + orientation quivers (replaces the
    polyscope screenshot pipeline of sim_results.py)."""
    _, eta, dirs = utils.extract_parameters(Phi)
    # net orientation convention of sim_results.py (its double y-flip cancels)
    theta = np.mod(np.arctan2(-dirs[:, 1], dirs[:, 0]), np.pi)

    im = ax.tripcolor(V[:, 0], V[:, 1], F, eta, cmap="turbo", vmin=0, vmax=0.5,
                      shading="flat", rasterized=True)

    centroids = V[F].mean(axis=1)
    spacing = quiver_stride / config.WORLD_COORDS_TO_PX
    n_x = max(1, int((extent[1] - extent[0]) / spacing))
    n_y = max(1, int((extent[3] - extent[2]) / spacing))
    grid_x = np.linspace(extent[0], extent[1], n_x)
    grid_y = np.linspace(extent[2], extent[3], n_y)
    gx, gy = np.meshgrid(grid_x, grid_y)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    # nearest face centroid to each grid node
    d = ((centroids[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    nearest = d.argmin(axis=0)
    U = np.cos(theta[nearest])
    V_ = np.sin(theta[nearest])
    ax.quiver(pts[:, 0], pts[:, 1], U, V_, color="white", headlength=0, headaxislength=0,
              headwidth=0, scale=50, units="width")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.axis("off")
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timepoint", default="all", choices=list(TIMEPOINTS) + ["all"])
    p.add_argument("--samples", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--state", default=None,
                   help="override the simulated state for the timepoint (e.g. V_720truearea "
                        "for the area-matched 72 h comparison; default = the release state)")
    p.add_argument("--out", default="figures/output")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    P, F = utils.load_mesh(config.GEOMETRY["2post"]["mesh"])
    tps = list(TIMEPOINTS) if args.timepoint == "all" else [args.timepoint]

    for tp in tps:
        spec = TIMEPOINTS[tp]
        state_dir, name = spec["state"]
        if args.state:
            name = args.state
        try:
            V = np.load(os.path.join(state_dir, f"{name}.npy"))
            Phi = np.load(os.path.join(state_dir, f"Phi_{name[2:]}.npy"))
        except FileNotFoundError as e:
            print(f"skipping {tp}: {e} (run simulation.py to generate the missing state)")
            continue

        eta_img, theta_img, mask, extent = averaged_experiment(spec["data_dir"], args.samples)

        fig, (ax_exp, ax_sim) = plt.subplots(1, 2, figsize=(9, 4))
        im = plot_experiment(ax_exp, eta_img, theta_img, mask, extent)
        fig.colorbar(im, ax=[ax_exp, ax_sim], label=r"$\eta$", shrink=0.85)
        plot_simulation(ax_sim, V, F, Phi, extent)

        out = os.path.join(args.out, f"comparison_{tp}.pdf" if not args.state
                           else f"comparison_{tp}_{name}.pdf")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
