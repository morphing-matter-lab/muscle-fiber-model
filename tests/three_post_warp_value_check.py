"""Decisive check of the 3-post panel warp: values, not coverage.

The visual acceptance flagged the exp blob's three-fold axis ~60 deg off the
mesh lobes. The panel warp was sign-'verified' by gel COVERAGE, which is
nearly invariant under the mold's D3 symmetry -- too weak. The sampling at
rho=+30 deg is certain (the theta error collapses to baseline only there),
so the correct panel transform must reproduce it POINTWISE: sampling the
WARPED image at UNROTATED mesh positions must equal sampling the RAW image at
ROTATED positions. Scan the candidate warp angles and pick the value-match.
"""
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

import config
import fabsim_py
import utils

S = config.WORLD_COORDS_TO_PX
P, F = utils.load_mesh(config.GEOMETRY['3post']['mesh'])
V = np.load('data/3 post/V_3post_truearea.npy')
sub = np.arange(0, F.shape[0], 20)
F_sub = F[sub]

img = cv2.imread('data/3 post/orientation2_dispersion.png', cv2.IMREAD_UNCHANGED)
eta = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256
h, w = eta.shape

r = np.radians(30.0)
Vr = V @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])

# reference: rotated sampling of the RAW image (the matrices' convention)
ref = fabsim_py.image_data_to_mesh(Vr, F_sub, eta, S)
print(f'reference: rotated sampling of raw image, {int((ref > 0).sum())} faces with data',
      flush=True)

eta32 = eta.astype(np.float32)
for A in (30, -30, 90, 150):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), A, 1.0)
    warped = cv2.warpAffine(eta32, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    got = fabsim_py.image_data_to_mesh(V, F_sub, warped.astype(np.float64), S)
    m = (ref > 0) & (got > 0)
    d = float(np.abs(ref[m] - got[m]).mean())
    c = float(np.corrcoef(ref[m], got[m])[0, 1])
    print(f'warp {A:+4d} deg: {int(m.sum())} common faces, mean|diff| {d:.4f}, corr {c:+.4f}',
          flush=True)
