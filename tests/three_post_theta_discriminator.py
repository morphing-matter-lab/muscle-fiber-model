"""Mirror/rotation discriminator for the 3-post theta discrepancy.

The regenerated 3-post theta error (sim-vs-exp ~0.51 of the pi/2 range vs the
exp-vs-exp baseline ~0.17) is either real physics or a residual convention
mirror in the notebook's +pi/6 / +pi/2 angle calibration. A mirror cannot be
absorbed by any constant rotation, so scanning the error over all rotations
separately for the direct and mirrored sim angles discriminates cleanly:

  E(d) = area-weighted mean over faces of |wrap(2*(theta_sim + d) - 2*theta_meas)|/pi

- if min over d of E_mirror << min over d of E_direct -> y-flip convention bug
- if E_direct(0) is already ~the min (and ~0.5)                     -> real physics
- if E_direct(d*) << E_direct(0) at some d* != 0                    -> frame-rotation mis-calibration

theta_sim = mod(arctan2(dirs_y, dirs_x) + pi/6, pi)  (three_post.py, cell 39)
theta_meas = arctan2(vectors_y, vectors_x) + pi/2    (three_post.py, cell 39)
"""
import sys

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
theta_sim = np.mod(np.arctan2(dirs[:, 1], dirs[:, 0]) + np.pi / 6, np.pi)
area_w = np.clip(igl.doublearea(V, F), 0, np.inf)
W = area_w / area_w.sum()

thetas_meas = []
for i in (2, 3, 4):
    img = cv2.imread(f'data/3 post/orientation{i}_mean.png', cv2.IMREAD_UNCHANGED)
    theta_data = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * np.pi / 256
    vectors = fabsim_py.orientation_data_to_mesh(V, F, theta_data, config.WORLD_COORDS_TO_PX)
    thetas_meas.append(np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi / 2, np.pi))
    print(f'sample {i}: sampled theta_meas on {int((vectors[:, 0] != 0).sum())} faces')

zs = np.exp(2j * theta_sim)
zs_mirror = np.exp(-2j * theta_sim)
deltas = np.linspace(0, np.pi, 73)


def landscape(z_sim, tag):
    best = (1e9, None)
    rows = []
    for d in deltas:
        rot = np.exp(2j * d)
        es = []
        for tm in thetas_meas:
            zm = np.exp(2j * tm)
            phase = np.abs(np.angle(rot * z_sim * np.conj(zm)))  # in [0, pi]
            es.append((W * phase).sum() / np.pi)
        e = float(np.mean(es))
        rows.append(e)
        if e < best[0]:
            best = (e, d)
    print(f'{tag}: E(0) = {rows[0]:.4f} | min E = {best[0]:.4f} at delta = {best[1]:.4f} rad '
          f'({np.degrees(best[1]):.1f} deg)')
    return best, rows[0]


print('\n3-post theta error landscape (area-weighted, normalized by pi/2 fold range):')
direct, direct_at_zero = landscape(zs, 'direct   ')
mirror, _ = landscape(zs_mirror, 'mirrored ')

# exp-vs-exp reference at delta 0 (the baseline the matrix reported)
es = []
for a in range(3):
    for b in range(3):
        if a != b:
            phase = np.abs(np.angle(np.exp(2j * thetas_meas[a]) * np.conj(np.exp(2j * thetas_meas[b]))))
            es.append((W * phase).sum() / np.pi)
print(f'\nexp-vs-exp theta baseline: {np.mean(es):.4f}')

print(f'\nverdict inputs: direct min {direct[0]:.4f} @ {np.degrees(direct[1]):.1f} deg; '
      f'mirror min {mirror[0]:.4f} @ {np.degrees(mirror[1]):.1f} deg')
if mirror[0] < 0.7 * direct[0]:
    print('=> MIRROR (y-flip) convention bug: the mirrored sim field matches far better.')
elif direct[0] < 0.6 * direct_at_zero:
    print(f'=> ROTATION mis-calibration: best direct fit is at delta = {np.degrees(direct[1]):.1f} deg, not 0.')
else:
    print('=> NEITHER: the theta error is not a convention artifact (real physics / model error).')
