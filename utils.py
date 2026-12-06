"""Shared helpers for the aligned-fibers scripts (mesh loading, clamping,
fiber-parameter extraction, 8-bit image codecs, milestone bookkeeping)."""

import csv

import igl
import numpy as np
import pyvista as pv

import config


def load_mesh(path):
    """Load a 2D surface mesh (.obj) -> (P, F): vertex positions (n, 2) and
    triangle indices (m, 3), both float64/int32 as expected by fabsim_py."""
    mesh = pv.read(path)
    P = np.array(mesh.points, dtype=np.float64)
    F = np.array(mesh.faces, dtype=np.int32)
    F = F.reshape((F.shape[0] // 4, 4))[:, 1:]
    return P[:, :2], F


def vertices_in_post_band(P, center, radius, shift):
    """Indices of vertices within `radius` of the post at `center` and on the
    outward side of the line at signed distance `shift` from the center (the
    historical clamp-band condition, kept verbatim)."""
    center = np.asarray(center, dtype=float)
    dist = np.linalg.norm(center - P[:, :2], axis=1)
    proj = (center @ center) - (P[:, :2] @ center)
    return np.where((dist < radius + 1e-6) & (proj < shift * np.sqrt(center @ center)))[0]


def clamped_vertices(P, centers, radius=config.POST_RADIUS, shift=0.0):
    """Sorted unique list of vertices clamped by the post rims at band `shift`."""
    fixed = []
    for center in centers:
        fixed.extend(vertices_in_post_band(P, center, radius, shift).tolist())
    return np.sort(np.array(sorted(set(fixed)), dtype=int))


def extract_parameters(Phi):
    """Decompose the per-face fiber tensors into
      (phi_p, eta, dirs) = (polymerized fraction, dispersion factor, mean direction)
    faithful to the original notebook implementation (per-face eigen decomposition;
    `dirs` carries the historical y-flip used for display)."""
    n_faces = Phi.shape[0] // 2
    phi_p = np.empty(n_faces)
    eta = np.empty(n_faces)
    dirs = np.empty((n_faces, 2))
    for j in range(n_faces):
        phi_p[j] = Phi[2 * j, 0] + Phi[2 * j + 1, 1]
        M = Phi[2 * j: 2 * (j + 1), :] / phi_p[j]
        w, v = np.linalg.eig(M)
        if w[0] > 0.5:
            dirs[j, :] = v[0]
            eta[j] = w[1]
        else:
            dirs[j, :] = v[1]
            eta[j] = w[0]
    dirs[:, 1] *= -1
    return phi_p, eta, dirs


def eta_from_phi(Phi):
    """Dispersion factor per face (0 = perfectly aligned, 0.5 = isotropic)."""
    return extract_parameters(Phi)[1]


def area_ratio(V, P, F):
    """Deformed-to-rest area ratio of the mesh."""
    return np.sum(igl.doublearea(V, F)) / np.sum(igl.doublearea(P, F))


def total_area(V, F):
    """Total mesh area in mm^2."""
    return np.sum(igl.doublearea(V, F)) / 2


def substeps_for_step(schedule, i):
    """Number of mechanics substeps for outer step i, given a
    [(until_step, n_substeps), ...] schedule (None = no upper bound)."""
    for until, n_substeps in schedule:
        if until is None or i < until:
            return n_substeps
    raise ValueError(f"step {i} outside the substep schedule")


# ------------------------------------------------------- 8-bit RGB codecs ---
# The orientation/dispersion images encode float values in 16-bit precision
# split across the R, G, B channels (Photoshop/ImageJ-era convention).

def to_8bit_rgb(x):
    R = np.floor(x)
    G = np.floor((x - R) * 256)
    B = np.floor(((x - R) * 256 - G) * 256)
    return R, G, B


def from_8bit_rgb(R, G, B):
    return R + G / 256.0 + B / 256.0 / 256.0


def read_csv_to_array(filename):
    # utf-8-sig strips the BOM some editors write into the CSVs
    with open(filename, encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        data = [list(map(float, row)) for row in reader]
    return np.array(data, dtype=np.float32)


# ------------------------------------------------------------- milestones ---
class Milestones:
    """One-shot area-crossing triggers: `hit(name, ratio)` returns True the
    first time `ratio` drops below the registered threshold."""

    def __init__(self, thresholds):
        self.thresholds = dict(thresholds)
        self.done = {k: False for k in thresholds}

    def hit(self, name, ratio):
        if not self.done[name] and ratio < self.thresholds[name]:
            self.done[name] = True
            return True
        return False
