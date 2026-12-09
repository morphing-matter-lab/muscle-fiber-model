"""All-sample confirmation of the 3-post frame-rotation finding.

spatial_sweep.py (sample 2 only, 1/20 face subsample) flagged rho=30 deg as the
spatial alignment of the 3-post imaging frame vs the mesh frame (coarse err
0.3082 at 30 deg vs 0.3719 at 0; the mesh posts sit at 30/150/270 deg and the
notebook carried a +pi/6 angle constant). Before recomputing the committed
3-post matrices under rotated sampling, confirm on ALL matrix samples (2,3,4):

  stage 1: eta err at rho in {0, 25, 30, 35} on a 1/5 face subsample
  stage 2: full-face eta err at {0, per-sample subsample winner}

Reference: the committed V_3post_truearea eta matrix quoted sim-vs-exp
0.3754 / 0.4563 / 0.3852 (samples 2/3/4) under UNROTATED sampling.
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

sub = np.arange(0, F.shape[0], 5)
F_sub, eta_sub = F[sub], eta_sim[sub]
w_sub = np.clip(igl.doublearea(V, F_sub), 0, np.inf)
w_full = np.clip(igl.doublearea(V, F), 0, np.inf)


def err_for(rho_deg, img_disp, F_use, eta_use, w):
    rho = np.radians(rho_deg)
    c, s = np.cos(rho), np.sin(rho)
    Vr = V @ np.array([[c, s], [-s, c]])  # sample the image at rotated positions
    em = fabsim_py.image_data_to_mesh(Vr, F_use, img_disp, config.WORLD_COORDS_TO_PX)
    mask = em > 0
    if not mask.any():
        return np.inf, 0
    e = np.sum(mask * w * np.abs(eta_use - em)) / 0.5 / np.sum(mask * w)
    return float(e), int(mask.sum())


print('stage 1: per-sample eta error vs rotation (1/5 face subsample):', flush=True)
rows = {}
for i in (2, 3, 4):
    img = cv2.imread(f'data/3 post/orientation{i}_dispersion.png', cv2.IMREAD_UNCHANGED)
    disp = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256
    for rho in (0, 25, 30, 35):
        t0 = time.time()
        e, n = err_for(rho, disp, F_sub, eta_sub, w_sub)
        rows[(i, rho)] = e
        print(f'  sample {i} rho={rho:2d} deg: eta err {e:.4f} ({n} faces, {time.time()-t0:.0f}s)', flush=True)

print('\nstage 2: full-face at rho=0 and the per-sample subsample winner:', flush=True)
for i in (2, 3, 4):
    img = cv2.imread(f'data/3 post/orientation{i}_dispersion.png', cv2.IMREAD_UNCHANGED)
    disp = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256
    best = min((0, 25, 30, 35), key=lambda r: rows[(i, r)])
    for rho in sorted({0, best}):
        t0 = time.time()
        e, n = err_for(rho, disp, F, eta_sim, w_full)
        print(f'  sample {i} rho={rho:2d} deg FULL-FACE: eta err {e:.4f} ({n} faces, {time.time()-t0:.0f}s)', flush=True)

print('\nreference (committed truearea matrix, unrotated sampling): '
      'samples 2/3/4 = 0.3754 / 0.4563 / 0.3852', flush=True)
