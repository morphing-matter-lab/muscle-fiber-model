"""3-post geometry: sim-vs-experiment error matrices and comparison panels.

Convention-corrected rewrite (2026-12-09; evidence trail in TODO (a2c)). The
committed matrices (eta sim-vs-exp ~0.40, theta ~0.51) were computed under two
invalid conventions, both fixed here:

  1. VACUOUS MASKING. The 3-post tile scans carry data over the WHOLE canvas
     (alpha >= 1 everywhere) and the background decodes to eta ~0.45 -- well
     ABOVE the gel's ~0.13 mean -- so the historical mask (eta_meas > 0)
     covered ~90% of the mesh footprint and the eta matrix largely compared
     the simulation against background. The measured F-actin region is a
     central blob INSIDE the post ring (per-sample masks span ~+/-1.8 mm),
     while the clamped simulation spans +/-3.2 mm with arms at the posts;
     only ~65-72% of the modeled area has a measured counterpart. Every
     comparison below is masked to the sample's own gel (mask{i}.png sampled
     on the mesh) and the coverage is printed; exp-vs-exp baselines use the
     pairwise gel intersections.

  2. FRAME ROTATION + MIRRORED ANGLES. The imaging frame is the mesh frame
     rotated about the world origin (an eta rotation sweep pins the alignment
     to the 30/150/270 class -- the mold's D3 symmetry leaves it determined
     only mod 120 deg, with a ~5 deg physical scan offset; the theta error
     collapses only under rotated sampling, 0.40 -> 0.17). The measured
     fields are therefore sampled at V @ R(+30 deg). The imaging ANGLE
     convention is additionally mirrored relative to the mesh frame (y-down
     imaging vs y-up world), as in the validated 2-post chain
     (error_matrices.py); the notebook's direct +pi/6 chain cannot absorb a
     mirror -- no rotation can -- which is why the committed theta matrix
     read ~0.51. Corrected chain:
         theta_sim  = mod(-theta_world + DELTA, pi),  DELTA = 150 deg
                      (= pi/2 image-angle offset + pi/6 frame + pi/6 notebook)
         theta_meas = arctan2(v_y, v_x) + pi/2
     The empirical landscape optimum is ~147.5 deg; the run prints the error
     at both so the quoted number carries its own sensitivity.

The comparison panels draw both sides in the shared world frame: the
experimental average is rotated into the mesh frame (the warp sign is
verified POINTWISE against the rotated-sampling gel fractions -- a
coverage-only check is D3-degenerate and shipped a 60 deg sign error on the
first attempt, caught by visual acceptance and the pointwise value check:
warp -30 deg reproduces the rotated sampling to mean|diff| 1e-4, corr
1.0000, warp +30 deg does not), the extent is the
union of image canvas and deformed mesh, and the quivers use the same
relations as the matrices (experimental arrows at DELTA - theta_img,
simulation arrows at the native world angle).

Usage:  python figures/three_post.py [--samples 2 3 4]
            [--state V_3post|V_3post_truearea] [--rotate 30] [--theta-delta 150]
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
from matplotlib.font_manager import FontProperties
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

import config
import fabsim_py
import utils

DATA_DIR = "data/3 post"


def rotation_matrix(deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, s], [-s, c]])


def eta_matrix(eta_sim, eta_meas, masks, area_weights):
    """Sim-vs-exp on each sample's own gel; exp-vs-exp on pairwise gel
    intersections. Entries are area-weighted mean |difference| / 0.5."""
    n = len(eta_meas) + 1
    M = np.zeros((n, n))
    for i, (eta_m, msk) in enumerate(zip(eta_meas, masks), start=1):
        wgt = msk * area_weights
        M[0, i] = M[i, 0] = np.sum(wgt * np.abs(eta_sim - eta_m)) / 0.5 / np.sum(wgt)
    for i, (eta_i, mi) in enumerate(zip(eta_meas, masks), start=1):
        for j, (eta_j, mj) in enumerate(zip(eta_meas, masks), start=1):
            wgt = (mi & mj) * area_weights
            M[i, j] = np.sum(wgt * np.abs(eta_j - eta_i)) / 0.5 / np.sum(wgt)
    return M


def theta_matrix(theta_sim, theta_meas, masks, area_weights):
    n = len(theta_meas) + 1
    M = np.zeros((n, n))
    fold = lambda e: np.where(e > np.pi / 2, np.abs(e - np.pi), e)
    for i, (t, msk) in enumerate(zip(theta_meas, masks), start=1):
        wgt = msk * area_weights
        M[0, i] = M[i, 0] = np.sum(wgt * fold(np.abs(t - theta_sim))) / (np.pi / 2) / np.sum(wgt)
    for i, (ti, mi) in enumerate(zip(theta_meas, masks), start=1):
        for j, (tj, mj) in enumerate(zip(theta_meas, masks), start=1):
            wgt = (mi & mj) * area_weights
            M[i, j] = np.sum(wgt * fold(np.abs(tj - ti))) / (np.pi / 2) / np.sum(wgt)
    return M


def plot_matrix(M, title, out_path, vmax=None):
    n = len(M)
    if vmax is None:
        vmax = max(25.0, np.ceil(100 * M.max()))  # no color clipping of real values
    labels = ["Sim."] + [f"Exp. {i}" for i in range(1, n)]
    plt.figure(figsize=(n + 2, n + 1))
    sns.heatmap(100 * M, mask=np.eye(n, dtype=bool), annot=True, fmt=".1f", cmap="viridis",
                xticklabels=labels, yticklabels=labels, square=True,
                cbar_kws={"label": "Difference (%)"}, vmin=0, vmax=vmax)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"wrote {out_path}")


def warp_image(img, deg):
    """Rotate a canvas about its center by `deg` (the pixel-space form of a
    world CCW rotation; the sign is verified numerically in main)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--state", default="V_3post", choices=["V_3post", "V_3post_truearea"])
    p.add_argument("--rotate", type=float, default=30.0,
                   help="spatial frame rotation (deg, world CCW) applied to the "
                        "sampling positions of the measured fields")
    p.add_argument("--theta-delta", type=float, default=150.0,
                   help="direction-convention offset (deg) of the mirrored sim chain")
    p.add_argument("--out", default="figures/output")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    P, F = utils.load_mesh(config.GEOMETRY["3post"]["mesh"])
    V = np.load(os.path.join(DATA_DIR, f"{args.state}.npy"))
    Phi = np.load(os.path.join(DATA_DIR, f"Phi_{args.state[2:]}.npy"))
    _, eta_sim, dirs = utils.extract_parameters(Phi)
    theta_world = np.mod(np.arctan2(dirs[:, 1], dirs[:, 0]), np.pi)
    theta_sim = np.mod(-theta_world + np.radians(args.theta_delta), np.pi)
    area_weights = np.clip(igl.doublearea(V, F), 0, np.inf)

    R = rotation_matrix(args.rotate)
    Vr = V @ R

    eta_meas, theta_meas, gels = [], [], []
    for i in args.samples:
        img = cv2.imread(os.path.join(DATA_DIR, f"mask{i}.png"), cv2.IMREAD_UNCHANGED)
        gel = fabsim_py.image_data_to_mesh(Vr, F, (img > 128).astype(np.float64),
                                           config.WORLD_COORDS_TO_PX) > 0.5
        gels.append(gel)

        img = cv2.imread(os.path.join(DATA_DIR, f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        dispersion = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256
        eta_m = fabsim_py.image_data_to_mesh(Vr, F, dispersion, config.WORLD_COORDS_TO_PX)
        eta_meas.append(eta_m)
        np.save(os.path.join(DATA_DIR, f"eta{i}_measured.npy"), eta_m)

        img = cv2.imread(os.path.join(DATA_DIR, f"orientation{i}_mean.png"), cv2.IMREAD_UNCHANGED)
        theta_data = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256
        vectors = fabsim_py.orientation_data_to_mesh(Vr, F, theta_data, config.WORLD_COORDS_TO_PX)
        theta_meas.append(np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi / 2)
        np.save(os.path.join(DATA_DIR, f"theta{i}_measured.npy"), theta_meas[-1])

        cov = area_weights[gel].sum() / area_weights.sum()
        print(f"sample {i}: gel covers {cov * 100:.1f}% of the simulated area "
              f"({int(gel.sum())}/{len(F)} faces)", flush=True)

    M_eta = eta_matrix(eta_sim, eta_meas, gels, area_weights)
    M_theta = theta_matrix(theta_sim, theta_meas, gels, area_weights)

    tag = args.state
    n = len(args.samples)
    print(f"\n=== 3 post, state {args.state}, samples {args.samples}, "
          f"rotate={args.rotate:g} deg, theta-delta={args.theta_delta:g} deg ===")
    print("eta matrix:\n", np.round(M_eta, 4))
    print("theta matrix:\n", np.round(M_theta, 4))
    print(f"sim-vs-exp mean eta:  {np.sum(M_eta[0, 1:]) / n:.4f}   "
          f"exp-vs-exp mean eta:  {np.sum(M_eta[1:, 1:]) / (n * (n - 1)):.4f}")
    print(f"sim-vs-exp mean theta:{np.sum(M_theta[0, 1:]) / n:.4f}   "
          f"exp-vs-exp mean theta:{np.sum(M_theta[1:, 1:]) / (n * (n - 1)):.4f}")

    fold = lambda e: np.where(e > np.pi / 2, np.abs(e - np.pi), e)
    print("theta chain sensitivity (gel-masked, mean over samples):")
    for d in (145.0, 147.5, args.theta_delta, 152.5):
        es = []
        ts = np.mod(-theta_world + np.radians(d), np.pi)
        for tm, gel in zip(theta_meas, gels):
            wgt = gel * area_weights
            es.append(np.sum(wgt * fold(np.abs(tm - ts))) / (np.pi / 2) / np.sum(wgt))
        print(f"  delta = {d:5.1f} deg: E = {np.mean(es):.4f}")

    plot_matrix(M_eta, rf"Differences in dispersion factor $\eta$ (%) -- 3 post, {tag}",
                os.path.join(args.out, f"3post {tag} eta.pdf"))
    plot_matrix(M_theta, r"Differences in $\theta_0$ angle (%) -- 3 post, " + tag,
                os.path.join(args.out, f"3post {tag} theta.pdf"))

    # ---- comparison panel: averaged measurement (rotated into the mesh
    # frame) vs simulation, shared world axes ----
    mask_img = cv2.imread(os.path.join(DATA_DIR, "mask.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    height, width = mask_img.shape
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

    # warp sign check: the warped batch mask, sampled at UNROTATED mesh
    # positions, must reproduce the ROTATED-sampling gel fractions POINTWISE.
    # (A coverage-only check is D3-degenerate: the mold's symmetry makes
    # several rotations reproduce the same coverage, and a +/-30 deg sign
    # confusion is exactly 60 deg -- the visual acceptance caught that class.)
    sub = np.arange(0, F.shape[0], 20)
    ref = fabsim_py.image_data_to_mesh(Vr, F[sub], (mask_img > 128).astype(np.float64),
                                       config.WORLD_COORDS_TO_PX)
    best = (np.inf, None)
    for sgn in (1.0, -1.0):
        warped = warp_image(mask_img, sgn * args.rotate)
        got = fabsim_py.image_data_to_mesh(V, F[sub], (warped > 128).astype(np.float64),
                                           config.WORLD_COORDS_TO_PX)
        m = (ref > 0) | (got > 0)
        diff = float(np.abs(ref[m] - got[m]).mean())
        print(f"  warp sign {sgn:+.0f}: mean|gel-fraction diff| {diff:.4f}")
        if diff < best[0]:
            best = (diff, sgn)
    if best[0] > 0.02:
        raise RuntimeError(f"warp sign check failed: best mean|gel-fraction diff| {best[0]:.4f}")
    sign = best[1]
    print(f"panel warp sign: {sign:+.0f} x {args.rotate:g} deg "
          f"(pointwise gel-fraction match {best[0]:.4f})")

    eta_w = warp_image(eta_img.astype(np.float32), sign * args.rotate)
    mask_w = warp_image(mask_img, sign * args.rotate)
    zr = warp_image(z.real.astype(np.float32), sign * args.rotate)
    zi = warp_image(z.imag.astype(np.float32), sign * args.rotate)
    theta_w = np.mod(np.angle(zr + 1j * zi), np.pi)

    S = config.WORLD_COORDS_TO_PX
    img_extent = [-width / (2 * S), width / (2 * S), -height / (2 * S), height / (2 * S)]
    extent = [min(img_extent[0], V[:, 0].min()), max(img_extent[1], V[:, 0].max()),
              min(img_extent[2], V[:, 1].min()), max(img_extent[3], V[:, 1].max())]

    # simulation on the LEFT axes, experiment on the RIGHT -- the paper
    # caption convention (fig:comparison_3_posts) and the layout of the
    # main release figure (comparison.py --paper). Caught by the 12/11
    # visual acceptance check: the panels were reversed before.
    fig, (ax_sim, ax_exp) = plt.subplots(1, 2, figsize=(11, 5.5))
    im = ax_exp.imshow(eta_w, cmap="turbo", origin="upper", vmin=0, vmax=0.5,
                       extent=img_extent, aspect="equal", alpha=(mask_w > 128).astype(float))
    fig.colorbar(im, ax=[ax_exp, ax_sim], label=r"$\eta$", shrink=0.8)
    X, Y = np.meshgrid(np.arange(0, width, 149), np.arange(0, height, 149))
    # world-frame direction of the measurement: DELTA - (decoded angle + pi/2)
    ang_w = np.radians(args.theta_delta) - theta_w
    ax_exp.quiver((X - width / 2) / S, (height / 2 - Y) / S,
                  np.cos(ang_w)[Y, X] * (mask_w > 128)[Y, X],
                  np.sin(ang_w)[Y, X] * (mask_w > 128)[Y, X],
                  color="white", headlength=0, headaxislength=0, headwidth=0, scale=50, units="width")
    ax_exp.add_artist(AnchoredSizeBar(ax_exp.transData, size=1.0, label="1 mm", loc="lower center",
                                       pad=0.3, color="black", frameon=False, size_vertical=0.02,
                                       fontproperties=FontProperties(size=10),
                                       bbox_to_anchor=(0.9, -0.3), bbox_transform=ax_exp.transAxes))
    ax_exp.set_xlim(extent[0], extent[1])
    ax_exp.set_ylim(extent[2], extent[3])
    ax_exp.set_aspect("equal")
    ax_exp.axis("off")

    ax_sim.tripcolor(V[:, 0], V[:, 1], F, eta_sim, cmap="turbo", vmin=0, vmax=0.5,
                     shading="flat", rasterized=True)
    centroids = V[F].mean(axis=1)
    spacing = 66 / S
    n_x = max(1, int((extent[1] - extent[0]) / spacing))
    n_y = max(1, int((extent[3] - extent[2]) / spacing))
    gx, gy = np.meshgrid(np.linspace(extent[0], extent[1], n_x),
                         np.linspace(extent[2], extent[3], n_y))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    d = ((centroids[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    nearest = d.argmin(axis=0)
    ax_sim.quiver(pts[:, 0], pts[:, 1], np.cos(theta_world[nearest]), np.sin(theta_world[nearest]),
                  color="white", headlength=0, headaxislength=0, headwidth=0, scale=50, units="width")
    ax_sim.set_xlim(extent[0], extent[1])
    ax_sim.set_ylim(extent[2], extent[3])
    ax_sim.set_aspect("equal")
    ax_sim.axis("off")

    out = os.path.join(args.out, f"comparison_3post_{tag}.pdf")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
