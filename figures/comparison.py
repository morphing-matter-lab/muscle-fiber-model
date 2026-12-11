"""Side-by-side comparison of the measured and simulated fiber alignment fields,
per timepoint (3.5 h, 72 h, 7 D), 2-post geometry.

Replaces exp_results.py + sim_results.py. The experimental panel follows
exp_results.py's image averaging, but renders it in the WORLD frame (the mesh
frame) per the C++ image mapping in data_to_mesh.cpp: world (0,0) at the image
center, y up, so the panels and the mesh share coordinates. The historical
scripts drew the image on extent [0, w/S] x [0, h/S] with origin="lower" --
upside-down relative to the world frame, with the world origin at a corner --
which never mattered only because the April sim panel was a standalone
polyscope screenshot that shared no axes with the image. The 2026-12-09
regeneration draws the deformed mesh into the same axes and exposed the
mismatch (the mesh was clipped to its positive quadrant). Usage:  python figures/comparison.py [--timepoint 3.5h|72h|7D|all] [--samples 1 2 3] [--paper]

Release mapping (decided 2026-12-11, TODO b2i): the simulation state is
time-matched to each batch's actual imaging time -- 3.5 h -> V_40mean (the
early batch imaged at ~4.0 h; timing ambiguity), 72 h -> V_720, 7 D -> V_240
(72 h of compaction + 7 days of differentiation).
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
    "7D": dict(state=("data", "V_240"), data_dir="data/7D"),
}


def _to_mask_grid(img, shape):
    """Resample a per-sample tile-scan canvas onto the batch mask's canvas
    through the world mapping of data_to_mesh.cpp (world (0,0) at each
    image's center, shared WORLD_COORDS_TO_PX). Nearest neighbor -- for a
    larger canvas this is a centered crop. Identity when the shapes match."""
    if img.shape[:2] == shape:
        return img
    h, w = shape
    src_h, src_w = img.shape[:2]
    # target pixel (x, y) -> world ((x - w/2)/S, (h/2 - y)/S) -> source index
    px = np.clip(np.round(np.arange(w) - w / 2 + src_w / 2).astype(int), 0, src_w - 1)
    py = np.clip(np.round(np.arange(h) - h / 2 + src_h / 2).astype(int), 0, src_h - 1)
    return img[py][:, px]


def averaged_experiment(data_dir, samples):
    """Alpha-weighted average of the per-sample dispersion and orientation images
    (exp_results.py logic). Returns (eta, theta, mask) images + world extent.

    Per-sample canvases can differ from the mask's canvas (7D sample 3:
    2310x7939 vs the mask's 2182x7792; that sample has no mask3.png either).
    Off-size samples are resampled onto the mask's grid via _to_mask_grid."""
    mask_img = cv2.imread(os.path.join(data_dir, "mask.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    mask = (mask_img[:, :] > 128).astype(np.float32)
    height, width = mask.shape

    eta_img = np.zeros((height, width))
    alpha = np.zeros((height, width))
    z = np.zeros((height, width), dtype=np.complex128)

    for i in samples:
        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        img = _to_mask_grid(img, mask.shape)
        eta_img += utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256 * img[:, :, 3]
        alpha += img[:, :, 3]

        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_mean.png"), cv2.IMREAD_UNCHANGED)
        img = _to_mask_grid(img, mask.shape)
        theta = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256 + np.pi / 2
        z += (np.cos(theta) + 1j * np.sin(theta)) * img[:, :, 3]

    eta_img /= np.clip(alpha, 1, 1e6)
    eta_img *= mask
    theta_img = np.mod(np.angle(z), np.pi)

    # world frame (the mesh frame) per data_to_mesh.cpp: world (0,0) at the
    # image center, y up. NOT [0, w/S] x [0, h/S] -- that put the world origin
    # at the image corner and matched no mesh coordinate.
    hw, hh = width / (2 * config.WORLD_COORDS_TO_PX), height / (2 * config.WORLD_COORDS_TO_PX)
    extent = [-hw, hw, -hh, hh]
    return eta_img, theta_img, mask, extent


def plot_experiment(ax, eta, theta, mask, extent, quiver_stride=149):
    height, width = mask.shape
    # origin="upper": row 0 of the image is its top edge, which is world +y.
    im = ax.imshow(eta, cmap="turbo", origin="upper", vmin=0, vmax=0.5, extent=extent,
                   aspect="equal", alpha=mask)
    X, Y = np.meshgrid(np.arange(0, width, quiver_stride), np.arange(0, height, quiver_stride))
    # pixel (X, Y) -> world ((X - w/2)/S, (h/2 - Y)/S); the image's angle
    # convention is y-down, so the world-frame arrow flips the sine component
    # (consistent with the validated theta matrix: theta_meas is the mirror of
    # the world angle -- error_matrices.py reproduces the paper's 7.9% with
    # the mirrored sim angle).
    U = np.cos(theta)[Y, X] * mask[Y, X]
    V = -np.sin(theta)[Y, X] * mask[Y, X]
    ax.quiver((X - width / 2) / config.WORLD_COORDS_TO_PX,
              (height / 2 - Y) / config.WORLD_COORDS_TO_PX, U, V,
              color="white", headlength=0, headaxislength=0, headwidth=0, scale=50, units="width")
    ax.add_artist(AnchoredSizeBar(ax.transData, size=1.0, label="1 mm", loc="lower center",
                                  pad=0.3, color="black", frameon=False, size_vertical=0.02,
                                  fontproperties=FontProperties(size=10),
                                  bbox_to_anchor=(0.9, -0.3), bbox_transform=ax.transAxes))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.axis("off")
    return im


def plot_simulation(ax, V, F, Phi, extent, quiver_stride=66):
    """Deformed-mesh dispersion field + orientation quivers (replaces the
    polyscope screenshot pipeline of sim_results.py)."""
    _, eta, dirs = utils.extract_parameters(Phi)
    # world-frame fiber angle: the panel draws the mesh in its own frame now;
    # the historical -y compensated the flipped experimental panel
    theta = np.mod(np.arctan2(dirs[:, 1], dirs[:, 0]), np.pi)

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


def paper_figure(out_dir, samples):
    """The paper's 3-row release figure (fig:comparison): one row per
    timepoint -- 4 h, 72 h, 7 days post-differentiation -- with the
    simulation on the LEFT and the averaged experimental panel on the
    RIGHT (the published caption's layout) and a shared colorbar.
    Release states per the 2026-12-11 decision (TODO b2i): the
    TIMEPOINTS defaults (V_40mean, V_720, V_240)."""
    P, F = utils.load_mesh(config.GEOMETRY["2post"]["mesh"])
    fig, axes = plt.subplots(3, 2, figsize=(9, 12))
    rows = [("3.5h", "4"), ("72h", "72"), ("7D", "240")]
    for ax_row, (tp, label) in zip(axes, rows):
        spec = TIMEPOINTS[tp]
        state_dir, name = spec["state"]
        V = np.load(os.path.join(state_dir, f"{name}.npy"))
        Phi = np.load(os.path.join(state_dir, f"Phi_{name[2:]}.npy"))
        eta_img, theta_img, mask, extent = averaged_experiment(spec["data_dir"], samples)
        plot_simulation(ax_row[0], V, F, Phi, extent)
        im = plot_experiment(ax_row[1], eta_img, theta_img, mask, extent)
        ax_row[0].set_title(rf"$t = {label}\,$h", loc="left", fontsize=11)
    fig.colorbar(im, ax=axes, label=r"$\eta$", shrink=0.85)
    out = os.path.join(out_dir, "comparison_paper.pdf")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timepoint", default="all", choices=list(TIMEPOINTS) + ["all"])
    p.add_argument("--samples", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--state", default=None,
                   help="override the simulated state for the timepoint (e.g. V_720truearea "
                        "for the area-matched 72 h comparison; default = the release state)")
    p.add_argument("--paper", action="store_true",
                   help="render the paper's 3-row release figure (comparison_paper.pdf): "
                        "one row per timepoint, simulation left, experiment right")
    p.add_argument("--out", default="figures/output")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.paper:
        paper_figure(args.out, args.samples)
        return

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

        try:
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
        except ValueError as e:
            # One failing timepoint must not silently kill the rest of the
            # release set; the reason is printed. Canvas mismatches are
            # handled by the resampling in averaged_experiment (the 7D
            # sample-3 canvas was the 2026-12-09 case), so anything reaching
            # this guard is a new issue to investigate, not skip quietly.
            print(f"skipping {tp}: {e}")
            continue


if __name__ == "__main__":
    main()
