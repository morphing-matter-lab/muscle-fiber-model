"""Spatial-rotation discriminator for the 3-post measured-vs-sim comparison.

data_to_mesh.cpp samples the images with an axis-aligned mapping (world (0,0)
at the image center, y up, NO rotation). The 3-post notebook carried a +pi/6
angle constant ("rotation between the simulation and imaging frames") -- if
that frame rotation is SPATIAL, the sampling is misaligned by 30 degrees and
the 3-post eta/theta errors are inflated by misalignment, not physics.

Test: sample the measured eta with the mesh ROTATED by rho about the world
origin and scan rho. eta is a scalar field (angle-convention-free), so the
error landscape's minimum is the true spatial alignment. Coarse sweep on a
face subsample, then fine sweep, then full-face confirmation at the best rho.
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

P, F = utils.load_mesh(config.GEOMETRY['3post']['mesh'])
V = np.load('data/3 post/V_3post_truearea.npy')
Phi = np.load('data/3 post/Phi_3post_truearea.npy')
_, eta_sim, dirs = utils.extract_parameters(Phi)

img = cv2.imread('data/3 post/orientation2_dispersion.png', cv2.IMREAD_UNCHANGED)
disp = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256

sub = np.arange(0, F.shape[0], 20)
F_sub, eta_sub = F[sub], eta_sim[sub]
w_sub = np.clip(igl.doublearea(V, F_sub), 0, np.inf)
w_full = np.clip(igl.doublearea(V, F), 0, np.inf)


def err_for(rho_deg, F_use, eta_use, w):
    rho = np.radians(rho_deg)
    c, s = np.cos(rho), np.sin(rho)
    Vr = V @ np.array([[c, s], [-s, c]])  # rotate positions CCW by rho
    em = fabsim_py.image_data_to_mesh(Vr, F_use, disp, config.WORLD_COORDS_TO_PX)
    mask = em > 0
    if not mask.any():
        return np.inf, 0
    e = np.sum(mask * w * np.abs(eta_use - em)) / 0.5 / np.sum(mask * w)
    return float(e), int(mask.sum())


t0 = time.time()
print('coarse sweep (sample 2, every 20th face, 15 deg steps):', flush=True)
best = (np.inf, None)
for rho in range(0, 360, 15):
    e, n = err_for(rho, F_sub, eta_sub, w_sub)
    mark = ' *' if e < best[0] else ''
    if e < best[0]:
        best = (e, rho)
    print(f'  rho={rho:3d} deg: eta err {e:.4f} ({n} faces){mark}', flush=True)
print(f'coarse best: rho={best[1]} deg, err {best[0]:.4f}  ({time.time()-t0:.0f}s)', flush=True)

print('\nfine sweep (5 deg steps around the coarse best):', flush=True)
lo = (best[1] - 15) % 360
fine_best = best
for k in range(7):
    rho = (lo + 5 * k) % 360
    e, n = err_for(rho, F_sub, eta_sub, w_sub)
    mark = ' *' if e < fine_best[0] else ''
    if e < fine_best[0]:
        fine_best = (e, rho)
    print(f'  rho={rho:3d} deg: eta err {e:.4f}{mark}', flush=True)
print(f'fine best: rho={fine_best[1]} deg, err {fine_best[0]:.4f}', flush=True)

print('\nfull-face confirmation at the fine best and its neighbors:', flush=True)
for rho in sorted({(fine_best[1] - 5) % 360, fine_best[1], (fine_best[1] + 5) % 360}):
    e, n = err_for(rho, F, eta_sim, w_full)
    print(f'  rho={rho:3d} deg: eta err {e:.4f} ({n} faces)', flush=True)
print(f'\nrho=0 (current convention) for reference:', flush=True)
e0, n0 = err_for(0, F, eta_sim, w_full)
print(f'  rho=  0 deg: eta err {e0:.4f} ({n0} faces) -- the truearea matrix value was 0.3754 for sample 2',
      flush=True)
