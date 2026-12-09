"""Image-side check of the 3-post frame rotation.

The field-side discriminators (spatial_sweep.py on eta, theta_at_rotation.py
on theta) say the 3-post imaging frame is the mesh frame rotated by ~30 deg
(in-class 30/150/270, fine offset ~5 deg). Independent check from the images
alone: the post HOLES in the experimental alpha mask must sit at the mesh
post angles (30/150/270 deg about the world origin = image center) PLUS the
frame rotation. If the measured hole angles are ~mesh+30(+5), the whole frame
story is confirmed without touching the simulated fields.
"""
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

import config

S = config.WORLD_COORDS_TO_PX

print('mesh post centers (mesh frame):')
for (px, py) in config.GEOMETRY['3post']['post_centers']:
    print(f'  angle {np.degrees(np.arctan2(py, px)) % 360:5.1f} deg  r {np.hypot(px, py):.3f} mm')

for i in (2, 3, 4):
    img = cv2.imread(f'data/3 post/orientation{i}_dispersion.png', cv2.IMREAD_UNCHANGED)
    alpha = img[:, :, 3]
    h, w = alpha.shape
    n, lab, stats, cent = cv2.connectedComponentsWithStats((alpha == 0).astype(np.uint8), 8)
    posts = []
    for j in range(1, n):
        x, y, bw, bh, area = stats[j]
        if area < 20000:                     # specks
            continue
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue                         # the outer background touches the border
        cx, cy = cent[j]
        X = (cx - w / 2) / S                 # world frame: origin at image center, y up
        Y = (h / 2 - cy) / S
        r = np.hypot(X, Y)
        if r < 0.5 or r > 6.0:               # not a post-scale feature
            continue
        posts.append((float(np.degrees(np.arctan2(Y, X)) % 360), r, area))
    posts.sort(key=lambda p: -p[2])
    print(f'\nsample {i}: alpha holes not touching the border (angle deg, r mm, area px):')
    for a, r, area in posts[:5]:
        print(f'  angle {a:6.1f}  r {r:.3f}  area {area:.0f}')
