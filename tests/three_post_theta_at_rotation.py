"""Theta-chain landscape under ROTATED sampling (3-post, rho=30 deg).

Hypothesis from spatial_sweep.py: the 3-post imaging frame is rotated ~30 deg
vs the mesh frame. The notebook's +pi/6 on the sim angle then compensates the
DIRECTION offset of that rotation, but the C++ sampling used UNROTATED
positions, so the committed theta matrix (~0.5067) was polluted by spatial
misalignment. This script recomputes the measured thetas with positions
rotated by +30 deg (same transform the eta sweep validated) and scans the
folded-error landscape

  E(delta) = area-weighted mean over samples 2/3/4 of
             |fold(theta_sim_branch + delta - theta_meas)| / (pi/2)

for the direct and mirrored sim branches. Compare with theta_discriminator.py
(the rho=0 landscape, running separately): if the hypothesis holds, the direct
branch's minimum should sit near delta = pi/6 at BOTH rhos, but the minimum
ERROR should drop substantially at rho=30.

Metric note: E equals the matrix convention exactly (axial fold normalized by
pi/2), so values are directly comparable to the committed 0.5067.
"""
import sys
import time

sys.path.insert(0, '.')

import cv2
import numpy as np
import igl

import config
import fabsim_py
import utils

RHO = 30.0  # degrees; the eta sweep's alignment

P, F = utils.load_mesh(config.GEOMETRY['3post']['mesh'])
V = np.load('data/3 post/V_3post_truearea.npy')
Phi = np.load('data/3 post/Phi_3post_truearea.npy')
_, eta_sim, dirs = utils.extract_parameters(Phi)
theta_sim_raw = np.mod(np.arctan2(dirs[:, 1], dirs[:, 0]), np.pi)
area_w = np.clip(igl.doublearea(V, F), 0, np.inf)
W = area_w / area_w.sum()

rho = np.radians(RHO)
c, s = np.cos(rho), np.sin(rho)
Vr = V @ np.array([[c, s], [-s, c]])

thetas_meas = []
for i in (2, 3, 4):
    img = cv2.imread(f'data/3 post/orientation{i}_mean.png', cv2.IMREAD_UNCHANGED)
    theta_data = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256
    vectors = fabsim_py.orientation_data_to_mesh(Vr, F, theta_data, config.WORLD_COORDS_TO_PX)
    thetas_meas.append(np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi / 2)
    print(f'sample {i}: theta_meas sampled on rotated positions, '
          f'{int((vectors[:, 0] != 0).sum())} faces', flush=True)


def fold(e):
    return np.where(e > np.pi / 2, np.abs(e - np.pi), e)


def landscape(theta_sim, tag):
    best = (1e9, None)
    for d in np.linspace(0, np.pi, 73):
        es = []
        for tm in thetas_meas:
            es.append((W * fold(np.abs(np.mod(theta_sim + d, np.pi) - tm))).sum()
                      / (np.pi / 2))
        e = float(np.mean(es))
        if e < best[0]:
            best = (e, d)
    e_pi6 = float(np.mean([
        (W * fold(np.abs(np.mod(theta_sim + np.pi / 6, np.pi) - tm))).sum() / (np.pi / 2)
        for tm in thetas_meas]))
    print(f'{tag}: E at notebook chain (+pi/6) = {e_pi6:.4f} | '
          f'min E = {best[0]:.4f} at delta = {best[1]:.4f} rad ({np.degrees(best[1]):.1f} deg)',
          flush=True)
    return best


print(f'\n3-post theta error landscape at rho = {RHO:.0f} deg '
      f'(area-weighted, matrix convention, samples 2/3/4):', flush=True)
t0 = time.time()
direct = landscape(theta_sim_raw, 'direct   ')
mirror = landscape(np.mod(-theta_sim_raw, np.pi), 'mirrored ')
print(f'({time.time()-t0:.0f}s)', flush=True)
print(f'\nreference: committed truearea theta matrix (unrotated sampling, +pi/6 chain) ~0.5067; '
      f'theta_discriminator.py is printing the rho=0 landscape.', flush=True)
