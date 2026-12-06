"""Fit the fiber modulus sigma against the measured 72 h boundary shape.

Port of the deleted fitting.ipynb (cells 22-24 + the mirror-combination of
cells 63/64). Method: at the *measured* 72 h compaction level
(stretch = 1/sqrt(0.11901)), solve the static equilibrium of the tissue with
the *measured* fiber orientation field -- dispersion and mean angle from the
72 h samples, mirror-combined across the construct for full spatial coverage
-- then minimize the signed distance of the simulated boundary and post-rim
vertices to the measured gel-mask SDFs (Nelder-Mead over sigma).

Historical result (paper): sigma = 74.2 in units of the matrix modulus E = 1,
achieved average distance ~55 um (vs ~70 um between-sample boundary std).

NOTE: the fiber modulus is only determined relative to E (the objective is
invariant under (E, sigma) -> (cE, c sigma)); E is fixed to 1 in the model and
sigma carries the fiber/matrix stiffness ratio.

Usage:  python fit_sigma.py [--x0 37] [--samples 1 2 3]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # repo root

import cv2
import igl
import numpy as np
from scipy.optimize import minimize

import config
import fabsim_py
import utils


def mirror_combined_dispersion(data_dir, samples):
    """Mirror-combined dispersion image (notebook cell 63): each sample is
    alpha-weighted and summed with its four flips (x, xy, y) to fill the
    construct symmetrically, then normalized by the accumulated alpha."""
    first = cv2.imread(os.path.join(data_dir, f"orientation{samples[0]}_dispersion.png"),
                       cv2.IMREAD_UNCHANGED)
    res = np.zeros(first.shape[:2])
    alpha = np.zeros(first.shape[:2])
    for i in samples:
        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        mean = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256 * img[:, :, 3]
        res += mean
        res += np.flip(mean, axis=1)
        res += np.flip(mean, axis=(0, 1))
        res += np.flip(mean, axis=0)
        # NOTE: accumulate the alpha channel in four separate statements (as in
        # the notebook): a single `alpha += a + flip(a) + ...` expression stays
        # in uint8 and wraps around at 256, corrupting the normalization.
        a = img[:, :, 3]
        alpha += a
        alpha += np.flip(a, axis=1)
        alpha += np.flip(a, axis=(0, 1))
        alpha += np.flip(a, axis=0)
    return res / np.clip(alpha, 1, 1e6)


def mirror_combined_mean(data_dir, samples):
    """Mirror-combined mean-orientation angle image (notebook cell 64), using
    the doubled-angle (complex) average so opposite orientations cancel."""
    first = cv2.imread(os.path.join(data_dir, f"orientation{samples[0]}_mean.png"), cv2.IMREAD_UNCHANGED)
    ca = np.zeros(first.shape[:2])
    cb = np.zeros(first.shape[:2])
    alpha = np.zeros(first.shape[:2])
    for i in samples:
        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_mean.png"), cv2.IMREAD_UNCHANGED)
        mean = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256
        a = img[:, :, 3]
        c, s = np.cos(2 * mean) * a, np.sin(2 * mean) * a
        ca += c
        ca += np.flip(c, axis=1)
        ca += np.flip(c, axis=(0, 1))
        ca += np.flip(c, axis=0)
        cb += s
        cb += np.flip(-s, axis=1)
        cb += np.flip(s, axis=(0, 1))
        cb += np.flip(-s, axis=0)
        alpha += a
        alpha += np.flip(a, axis=1)
        alpha += np.flip(a, axis=(0, 1))
        alpha += np.flip(a, axis=0)
    ca /= np.clip(alpha, 1, 1e6)
    cb /= np.clip(alpha, 1, 1e6)
    return np.mod(np.angle(np.sqrt(ca + 1j * cb)), np.pi)


def load_sdf(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--x0", type=float, default=37.0, help="initial guess for sigma")
    p.add_argument("--poisson", type=float, default=config.POISSON)
    args = p.parse_args()

    geo = config.GEOMETRY["2post"]
    P, F = utils.load_mesh(geo["mesh"])
    fixed = utils.clamped_vertices(P, geo["post_centers"], shift=0.4)

    # Phase 1 (notebook cell 43): registration ramp -- 15 fiber-free static
    # solves (empty theta/eta/phi, sigma = 0) at increasing compaction
    # (stretch 1.5 -> 2.9), each warm-started from the previous, to align the
    # mesh with the measured image frame before sampling the fiber field.
    stretch_final = 1.0 / np.sqrt(config.AREA_72H_MEASURED)  # measured 72 h compaction
    V_reg = P.copy()
    empty = np.array([])
    for i in range(15):
        fabsim_py.simulate_membrane(V_reg, P, F, empty, empty, np.array([[]]), fixed,
                                   1.5 + 0.1 * i, args.poisson, 0.0)
    print(f"registered mesh: area ratio "
          f"{utils.area_ratio(V_reg, P, F):.4f}, bbox x [{V_reg[:, 0].min():.2f}, {V_reg[:, 0].max():.2f}]")

    # Phase 2 (notebook cells 45/63/64): measured fiber field. NOTE the
    # notebook's asymmetry, kept for fidelity: the *orientation* comes from the
    # mirror-combined image (full coverage), while eta is re-sampled from the
    # plain (un-mirrored) alpha-less mean of the per-sample images -- cell 47
    # re-used `dispersion_data`, not the mirror image.
    data_dir = "data/72h"
    dispersion_mirror = mirror_combined_dispersion(data_dir, args.samples)
    mean_angles = mirror_combined_mean(data_dir, args.samples)
    first = cv2.imread(os.path.join(data_dir, f"orientation{args.samples[0]}_dispersion.png"),
                       cv2.IMREAD_UNCHANGED)
    dispersion_plain = np.zeros(first.shape[:2])
    for i in args.samples:
        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        dispersion_plain += utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256 / len(args.samples)

    # Phase 3 (notebook cells 45-47 + 22-24): fit sigma by minimizing the SDF
    # distance of the simulated boundary to the measured 72 h gel masks.
    # Faithful to the notebook's warm-start sequence:
    #   (a) sample the measured fibers on the registered mesh (cell 45),
    #   (b) solve at the paper's sigma with a coherence-weighted fiber fraction
    #       (cell 47's first call: phi = 0.025 * |orientation| / max -- a soft
    #       start that keeps the solve from inverting),
    #   (c) re-sample theta/eta at the new equilibrium (cell 47's re-sample),
    #   (d) solve again with a uniform fiber fraction (cell 47's second call),
    #   (e) Nelder-Mead over sigma; every evaluation continues from the
    #       previous equilibrium (the notebook mutates V in place).
    dist_boundary = load_sdf("data/distance-boundary.png")
    dist_post = load_sdf("data/distance-post.png")
    loops = igl.boundary_loop_all(F)
    boundary_idx = loops[0]
    post_idx = list(loops[1]) + list(loops[2])

    V = V_reg.copy()
    orientation = fabsim_py.orientation_data_to_mesh(V, F, np.pi / 2 - mean_angles,
                                                     config.WORLD_COORDS_TO_PX)
    orientation /= np.max(np.linalg.norm(orientation, axis=1))  # coherence in [0, 1]
    eta = fabsim_py.image_data_to_mesh(V, F, dispersion_mirror, config.WORLD_COORDS_TO_PX)
    theta = np.arctan2(orientation[:, 1], orientation[:, 0])

    # (b) soft start: coherence-weighted fiber fraction
    phi = 0.025 * np.clip(np.linalg.norm(orientation, axis=1), 1e-6, 1)
    fabsim_py.simulate_membrane(V, P, F, theta, eta, phi[:, None], fixed, 2.9, args.poisson,
                                config.SIGMA)
    # (c) re-sample the measured field at the new equilibrium (cell 47: eta
    # from the *un-mirrored* average, orientation from the mirror image)
    orientation = fabsim_py.orientation_data_to_mesh(V, F, np.pi / 2 - mean_angles,
                                                      config.WORLD_COORDS_TO_PX)
    orientation /= np.max(np.linalg.norm(orientation, axis=1))
    eta = fabsim_py.image_data_to_mesh(V, F, dispersion_plain, config.WORLD_COORDS_TO_PX)
    theta = np.arctan2(orientation[:, 1], orientation[:, 0])
    # (d) uniform fiber fraction
    phi = 0.025 * np.ones_like(theta)
    fabsim_py.simulate_membrane(V, P, F, theta, eta, phi[:, None], fixed, 2.9, args.poisson,
                                config.SIGMA)
    print(f"fiber field on mesh: eta [{eta.min():.4f}, {eta.max():.4f}]")

    def objective(sigma):
        fabsim_py.simulate_membrane(V, P, F, theta, eta, phi[:, None], fixed, stretch_final,
                                    args.poisson, float(sigma[0]))
        if np.isnan(V).any():
            return np.inf
        # the notebook did not reject inverted states; report them instead
        n_inverted = int(np.sum(igl.doublearea(V, F) < 0))
        if n_inverted:
            print(f"    (warning: sigma={sigma[0]:.1f} left {n_inverted} inverted faces)")
        return (fabsim_py.distance(V, boundary_idx, dist_boundary)
                + fabsim_py.distance(V, post_idx, dist_post)) / (len(boundary_idx) + len(post_idx))

    # SDF values are in mm (calibrated: the measured 72 h state V_720 scores a
    # 64 um mean outer-boundary distance, matching the paper's ~55-70 um scale)
    mm_to_um = 1000.0
    print(f"objective at paper sigma = {config.SIGMA}: "
          f"{objective(np.array([config.SIGMA])) * mm_to_um:.1f} um")
    ret = minimize(objective, x0=np.array([args.x0]), method="Nelder-Mead")
    sigma_opt = float(ret.x[0])
    print(f"optimal sigma = {sigma_opt:.1f} (E = 1), "
          f"mean SDF distance {ret.fun * mm_to_um:.1f} um "
          f"({ret.fun:.4f} mm, {len(boundary_idx) + len(post_idx)} boundary vertices)")

    # identifiability scan: the boundary-shape objective is flat in sigma, so
    # quote the achieved distance over a range rather than a single number
    print("sigma scan (warm continuation from the fitted state):")
    for sigma in [30, 40, 50, 60, 70, 80, 90]:
        d = objective(np.array([float(sigma)]))
        print(f"  sigma = {sigma:5.1f}: {d * mm_to_um:7.1f} um"
              + ("  (inverted faces)" if np.min(igl.doublearea(V, F)) < 0 else ""))
    return sigma_opt


if __name__ == "__main__":
    main()
