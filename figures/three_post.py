"""3-post geometry: sim-vs-experiment error matrices and comparison panels.

Port of the 3-post branch of the fitting notebook (cell 39 and the 3-post
variants of the figure scripts). The simulation state is V_3post (72 h driven
by the 2-post compaction curve); the measured samples are 2-4 of
data/3 post (the branch's cell-39 choice).

Note the frame conventions:
  - the simulated angles are rotated by +pi/6 to align the simulation frame
    with the imaging frame of the 3-post molds (as in the branch's cell 39),
  - the dispersion comparison is masked to the measured region.

Usage:  python figures/three_post.py [--samples 2 3 4] [--state V_3post|V_3post_truearea]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import cv2
import igl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config
import fabsim_py
import utils

DATA_DIR = "data/3 post"
FRAME_ROTATION = np.pi / 6  # rotation between the simulation and imaging frames


def sim_angles(dirs):
    """Simulated mean fiber angles in the imaging frame (branch cell 39)."""
    angles = np.arctan2(dirs[:, 1], dirs[:, 0])
    return np.mod(angles + FRAME_ROTATION, np.pi)


def eta_matrix(eta_sim, eta_meas, area_weights):
    n = len(eta_meas) + 1
    M = np.zeros((n, n))
    for i, eta_m in enumerate(eta_meas, start=1):
        mask = (eta_m > 0).astype(float)
        e = np.sum(mask * area_weights * np.abs(eta_sim - eta_m)) / 0.5 / np.sum(mask * area_weights)
        M[0, i] = M[i, 0] = e
    for i, eta_i in enumerate(eta_meas, start=1):
        for j, eta_j in enumerate(eta_meas, start=1):
            mask = (eta_i > 0).astype(float) * (eta_j > 0).astype(float)
            M[i, j] = np.sum(mask * area_weights * np.abs(eta_j - eta_i)) / 0.5 / np.sum(mask * area_weights)
    return M


def theta_matrix(theta_sim, theta_meas, area_weights):
    n = len(theta_meas) + 1
    M = np.zeros((n, n))
    fold = lambda e: np.where(e > np.pi / 2, np.abs(e - np.pi), e)
    for i, t in enumerate(theta_meas, start=1):
        e = np.sum(area_weights * fold(np.abs(t - theta_sim))) / (np.pi / 2) / np.sum(area_weights)
        M[0, i] = M[i, 0] = e
    for i, t_i in enumerate(theta_meas, start=1):
        for j, t_j in enumerate(theta_meas, start=1):
            e = np.sum(area_weights * fold(np.abs(t_j - t_i))) / (np.pi / 2) / np.sum(area_weights)
            M[i, j] = e
    return M


def plot_matrix(M, title, out_path, vmax=25):
    n = len(M)
    labels = ["Sim."] + [f"Exp. {i}" for i in range(1, n)]
    plt.figure(figsize=(n + 2, n + 1))
    sns.heatmap(100 * M, mask=np.eye(n, dtype=bool), annot=True, fmt=".1f", cmap="viridis",
                xticklabels=labels, yticklabels=labels, square=True,
                cbar_kws={"label": "Difference (%)"}, vmin=0, vmax=vmax)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--state", default="V_3post", choices=["V_3post", "V_3post_truearea"])
    p.add_argument("--out", default="figures/output")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    P, F = utils.load_mesh(config.GEOMETRY["3post"]["mesh"])
    V = np.load(os.path.join(DATA_DIR, f"{args.state}.npy"))
    Phi = np.load(os.path.join(DATA_DIR, f"Phi_{args.state[2:]}.npy"))
    _, eta_sim, dirs = utils.extract_parameters(Phi)
    theta_sim = sim_angles(dirs)
    area_weights = np.clip(igl.doublearea(V, F), 0, np.inf)

    eta_meas, theta_meas = [], []
    for i in args.samples:
        img = cv2.imread(os.path.join(DATA_DIR, f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        dispersion = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256
        eta_meas.append(fabsim_py.image_data_to_mesh(V, F, dispersion, config.WORLD_COORDS_TO_PX))
        np.save(os.path.join(DATA_DIR, f"eta{i}_measured.npy"), eta_meas[-1])

        img = cv2.imread(os.path.join(DATA_DIR, f"orientation{i}_mean.png"), cv2.IMREAD_UNCHANGED)
        theta_data = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256
        vectors = fabsim_py.orientation_data_to_mesh(V, F, theta_data, config.WORLD_COORDS_TO_PX)
        theta_meas.append(np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi / 2)
        np.save(os.path.join(DATA_DIR, f"theta{i}_measured.npy"), theta_meas[-1])

    M_eta = eta_matrix(eta_sim, eta_meas, area_weights)
    M_theta = theta_matrix(theta_sim, theta_meas, area_weights)

    tag = args.state
    print(f"\n=== 3 post, state {args.state}, samples {args.samples} ===")
    print("eta matrix:\n", np.round(M_eta, 4))
    print("theta matrix:\n", np.round(M_theta, 4))
    n = len(args.samples)
    print(f"sim-vs-exp mean eta: {np.sum(M_eta[0, :]) / n:.4f}   "
          f"exp-vs-exp mean eta: {np.sum(M_eta[1:, 1:]) / (n * (n - 1)):.4f}")

    plot_matrix(M_eta, rf"Differences in dispersion factor $\eta$ (%) -- 3 post, {tag}",
                os.path.join(args.out, f"3post {tag} eta.pdf"))
    plot_matrix(M_theta, r"Differences in $\theta_0$ angle (%) -- 3 post, " + tag,
                os.path.join(args.out, f"3post {tag} theta.pdf"))

    # comparison panel: averaged measurement vs simulation
    mask_img = cv2.imread(os.path.join(DATA_DIR, "mask.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    mask = (mask_img > 128).astype(np.float32)
    height, width = mask.shape
    eta_img = np.zeros((height, width))
    alpha = np.zeros((height, width))
    z = np.zeros((height, width), dtype=np.complex128)
    for i in args.samples:
        img = cv2.imread(os.path.join(DATA_DIR, f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        eta_img += utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256 * img[:, :, 3]
        alpha += img[:, :, 3]
        img = cv2.imread(os.path.join(DATA_DIR, f"orientation{i}_mean.png"), cv2.IMREAD_UNCHANGED)
        theta = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256 + np.pi / 2
        z += (np.cos(theta) + 1j * np.sin(theta)) * img[:, :, 3]
    eta_img /= np.clip(alpha, 1, 1e6)
    theta_img = np.mod(np.angle(z), np.pi)
    extent = [0, width / config.WORLD_COORDS_TO_PX, 0, height / config.WORLD_COORDS_TO_PX]

    fig, (ax_exp, ax_sim) = plt.subplots(1, 2, figsize=(9, 5))
    im = ax_exp.imshow(eta_img, cmap="turbo", origin="lower", vmin=0, vmax=0.5,
                       extent=extent, aspect="equal", alpha=mask)
    fig.colorbar(im, ax=[ax_exp, ax_sim], label=r"$\eta$", shrink=0.8)
    X, Y = np.meshgrid(np.arange(0, width, 149), np.arange(0, height, 149))
    ax_exp.quiver(X / config.WORLD_COORDS_TO_PX, Y / config.WORLD_COORDS_TO_PX,
                  np.cos(theta_img)[Y, X] * mask[Y, X], np.sin(theta_img)[Y, X] * mask[Y, X],
                  color="white", headlength=0, headaxislength=0, headwidth=0, scale=50, units="width")
    ax_exp.set_xlim(extent[0], extent[1])
    ax_exp.set_ylim(extent[2], extent[3])
    ax_exp.axis("off")

    ax_sim.tripcolor(V[:, 0], V[:, 1], F, eta_sim, cmap="turbo", vmin=0, vmax=0.5,
                     shading="flat", rasterized=True)
    centroids = V[F].mean(axis=1)
    spacing = 66 / config.WORLD_COORDS_TO_PX
    gx, gy = np.meshgrid(np.arange(P[:, 0].min(), P[:, 0].max(), spacing),
                         np.arange(P[:, 1].min(), P[:, 1].max(), spacing))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    d = ((centroids[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    nearest = d.argmin(axis=0)
    ax_sim.quiver(pts[:, 0], pts[:, 1], np.cos(theta_sim[nearest]), np.sin(theta_sim[nearest]),
                  color="white", headlength=0, headaxislength=0, headwidth=0, scale=50, units="width")
    ax_sim.set_aspect("equal")
    ax_sim.axis("off")

    out = os.path.join(args.out, f"comparison_3post_{tag}.pdf")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
