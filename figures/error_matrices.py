"""Sim-vs-experiment error matrices for the dispersion factor eta and the mean
orientation theta0, per timepoint (3.5 h, 72 h, 7 D).

Port of error_metrics.py (which handled one timepoint at a time via commented
switches). Release mapping (decided 2026-12-11, TODO b2i): the simulation
state is time-matched to each batch's actual imaging time:
  3.5 h -> V_40mean (early batch imaged at ~4.0 h; timing ambiguity, TODO b2i)
  72 h  -> V_720
  7 D   -> V_240 (72 h of compaction + 7 days of differentiation = 240 h)
Each matrix entry is the area-weighted mean absolute difference normalized by
the value range (0.5 for eta, pi/2 for theta0). Row/column 0 is the
simulation, 1..n are the experimental samples.

Usage:  python figures/error_matrices.py [--timepoint 3.5h|72h|7D|all]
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

TIMEPOINTS = {
    "3.5h": dict(state=("data", "V_40mean"), data_dir="data/3.5hrs"),
    "72h": dict(state=("data", "V_720"), data_dir="data/72h"),
    "7D": dict(state=("data", "V_240"), data_dir="data/7D"),
}


def load_simulation_state(state_dir, name):
    V = np.load(os.path.join(state_dir, f"{name}.npy"))
    Phi = np.load(os.path.join(state_dir, f"Phi_{name[2:]}.npy"))
    return V, Phi


def measured_eta(data_dir, samples, V, F):
    eta = []
    for i in samples:
        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        dispersion = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256
        eta.append(fabsim_py.image_data_to_mesh(V, F, dispersion, config.WORLD_COORDS_TO_PX))
    return eta


def measured_theta(data_dir, samples, V, F):
    theta = []
    for i in samples:
        img = cv2.imread(os.path.join(data_dir, f"orientation{i}_mean.png"), cv2.IMREAD_UNCHANGED)
        theta_data = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256
        vectors = fabsim_py.orientation_data_to_mesh(V, F, theta_data, config.WORLD_COORDS_TO_PX)
        theta.append(np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi / 2)
    return theta


def angular_error(a, b):
    """Folded angular difference |a - b| in [0, pi/2]."""
    error = np.abs(a - b)
    return np.where(error > np.pi / 2, np.abs(error - np.pi), error)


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
    for i, t in enumerate(theta_meas, start=1):
        e = np.sum(area_weights * angular_error(t, theta_sim)) / (np.pi / 2) / np.sum(area_weights)
        M[0, i] = M[i, 0] = e
    for i, t_i in enumerate(theta_meas, start=1):
        for j, t_j in enumerate(theta_meas, start=1):
            e = np.sum(area_weights * angular_error(t_j, t_i)) / (np.pi / 2) / np.sum(area_weights)
            M[i, j] = e
    return M


def plot_matrix(M, title, out_path):
    n = len(M)
    labels = ["Sim."] + [f"Exp. {i}" for i in range(1, n)]
    plt.figure(figsize=(n + 2, n + 1))
    sns.heatmap(100 * M, mask=np.eye(n, dtype=bool), annot=True, fmt=".1f", cmap="viridis",
                xticklabels=labels, yticklabels=labels, square=True,
                cbar_kws={"label": "Difference (%)"}, vmin=0, vmax=25)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"wrote {out_path}")


def run_timepoint(tp, spec, samples, out_dir):
    P, F = utils.load_mesh(config.GEOMETRY["2post"]["mesh"])
    state_dir, name = spec["state"]
    V, Phi = load_simulation_state(state_dir, name)
    _, eta_sim, dirs = utils.extract_parameters(Phi)
    theta_sim = np.mod(np.arctan2(-dirs[:, 1], dirs[:, 0]), np.pi)
    area_weights = np.clip(igl.doublearea(V, F), 0, np.inf)

    eta_meas = measured_eta(spec["data_dir"], samples, V, F)
    theta_meas = measured_theta(spec["data_dir"], samples, V, F)

    # refresh the on-mesh caches next to the data (as error_metrics.py did);
    # use the actual sample ids so non-contiguous sets (e.g. 7D: 1, 2, 4)
    # are not relabeled
    for i, (e, t) in zip(samples, zip(eta_meas, theta_meas)):
        np.save(os.path.join(spec["data_dir"], f"eta{i}_measured.npy"), e)
        np.save(os.path.join(spec["data_dir"], f"theta{i}_measured.npy"), t)

    M_eta = eta_matrix(eta_sim, eta_meas, area_weights)
    M_theta = theta_matrix(theta_sim, theta_meas, area_weights)

    print(f"\n=== {tp} ===")
    print("eta matrix:\n", np.round(M_eta, 4))
    print(f"sim-vs-exp mean: {np.sum(M_eta[0, :]) / (len(samples)):.4f}   "
          f"exp-vs-exp mean: {np.sum(M_eta[1:, 1:]) / (len(samples) * (len(samples) - 1)):.4f}")
    print("theta matrix:\n", np.round(M_theta, 4))
    print(f"sim-vs-exp mean: {np.sum(M_theta[0, :]) / (len(samples)):.4f}   "
          f"exp-vs-exp mean: {np.sum(M_theta[1:, 1:]) / (len(samples) * (len(samples) - 1)):.4f}")

    suffix = "" if spec["state"][1] == TIMEPOINTS[tp]["state"][1] else f"_{spec['state'][1]}"
    plot_matrix(M_eta, rf"Differences in dispersion factor $\eta$ (%)",
                os.path.join(out_dir, f"{tp}{suffix} eta.pdf"))
    plot_matrix(M_theta, r"Differences in $\theta_0$ angle (%)",
                os.path.join(out_dir, f"{tp}{suffix} theta.pdf"))
    return M_eta, M_theta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timepoint", default="all", choices=list(TIMEPOINTS) + ["all"])
    p.add_argument("--samples", type=int, nargs="+", default=[1, 2, 3],
                   help="experimental samples to include (the paper used 1-3)")
    p.add_argument("--state", default=None,
                   help="override the simulated state for the timepoint (e.g. V_720truearea "
                        "for the area-matched 72 h comparison; default = the release state)")
    p.add_argument("--out", default="figures/output")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tps = list(TIMEPOINTS) if args.timepoint == "all" else [args.timepoint]
    for tp in tps:
        spec = dict(TIMEPOINTS[tp])
        if args.state:
            spec["state"] = (spec["state"][0], args.state)
        try:
            run_timepoint(tp, spec, tuple(args.samples), args.out)
        except FileNotFoundError as e:
            print(f"skipping {tp}: {e} (run simulation.py to generate the missing state)")


if __name__ == "__main__":
    main()
