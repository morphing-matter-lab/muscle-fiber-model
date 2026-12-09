"""Quantify the 3-post masking-convention break.

Facts so far: the 3-post masks are central blobs of ~+/-1.78 mm (the measured
gels compact INSIDE the post ring at r=2.627), while the sim deformed mesh
spans +/-3.18 mm with arms clamped to the posts; the dispersion/mean images
have alpha >= 1 everywhere, so the committed matrix mask (eta_m > 0) covers
~90% of the mesh footprint -- i.e. the committed sim-vs-exp eta comparison is
largely against image BACKGROUND outside the measured gel.

This diagnostic measures (sample 2, 1/20 face subsample):
  A. image-side: alpha histogram; eta value stats inside vs outside mask2;
     does background decode to exactly 0 anywhere?
  B. mesh-side: area fraction of the sim mesh inside the measured gel
     (mask2 sampled on the mesh, rho=0 and rho=30);
  C. eta error, committed mask (eta_m>0) vs GEL-masked, rho=0 and rho=30;
  D. theta mirror-chain error at delta=147.5 deg, committed mask vs GEL-masked.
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

S = config.WORLD_COORDS_TO_PX
P, F = utils.load_mesh(config.GEOMETRY['3post']['mesh'])
V = np.load('data/3 post/V_3post_truearea.npy')
Phi = np.load('data/3 post/Phi_3post_truearea.npy')
_, eta_sim, dirs = utils.extract_parameters(Phi)

sub = np.arange(0, F.shape[0], 20)
F_sub, eta_sub = F[sub], eta_sim[sub]
w_sub = np.clip(igl.doublearea(V, F_sub), 0, np.inf)

m2 = cv2.imread('data/3 post/mask2.png', cv2.IMREAD_UNCHANGED)
gel_img = (m2 > 128).astype(np.float64)
disp_img = cv2.imread('data/3 post/orientation2_dispersion.png', cv2.IMREAD_UNCHANGED)
eta_img = utils.from_8bit_rgb(disp_img[:, :, 0], disp_img[:, :, 1], disp_img[:, :, 2]) * 0.5 / 256
mean_img = cv2.imread('data/3 post/orientation2_mean.png', cv2.IMREAD_UNCHANGED)
ang_img = utils.from_8bit_rgb(mean_img[:, :, 0], mean_img[:, :, 1], mean_img[:, :, 2]) * np.pi / 256

# A. image-side stats
a = disp_img[:, :, 3]
hist, edges = np.histogram(a, bins=[0, 2, 10, 50, 128, 200, 256])
print('A. alpha histogram (orientation2_dispersion), bins [0,2,10,50,128,200,256]:')
print('  ', hist, ' (total', a.size, ')')
inside = m2 > 128
print(f'   eta image: inside gel mean {eta_img[inside].mean():.4f} std {eta_img[inside].std():.4f} '
      f'frac==0 {(eta_img[inside] == 0).mean():.3f}')
print(f'   eta image: outside gel mean {eta_img[~inside].mean():.4f} std {eta_img[~inside].std():.4f} '
      f'frac==0 {(eta_img[~inside] == 0).mean():.3f}')


def sample(Vr, img):
    return fabsim_py.image_data_to_mesh(Vr, F_sub, img, S)


def eta_err(eta_m, mask, w=w_sub):
    if mask.sum() == 0:
        return np.inf
    return float(np.sum(mask * w * np.abs(eta_sub - eta_m)) / 0.5 / np.sum(mask * w))


def fold(e):
    return np.where(e > np.pi / 2, np.abs(e - np.pi), e)


for rho in (0, 30):
    t0 = time.time()
    r = np.radians(rho)
    Vr = V @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])
    gel_m = sample(Vr, gel_img) > 0.5
    eta_m = sample(Vr, eta_img)
    cov = float(w_sub[gel_m].sum() / w_sub.sum())
    print(f'\nrho={rho} deg ({time.time()-t0:.0f}s): gel-covered mesh area {cov*100:.1f}%  '
          f'({int(gel_m.sum())}/{len(F_sub)} faces)')
    print(f'   eta err, committed mask (eta_m>0):  {eta_err(eta_m, eta_m > 0):.4f} '
          f'({int((eta_m > 0).sum())} faces)')
    print(f'   eta err, GEL mask:                 {eta_err(eta_m, gel_m):.4f}')

    t1 = time.time()
    vectors = fabsim_py.orientation_data_to_mesh(Vr, F_sub, ang_img, S)
    tm = np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi / 2
    th_mirror = np.mod(-np.mod(np.arctan2(dirs[sub][:, 1], dirs[sub][:, 0]), np.pi) + 2.5744, np.pi)
    for tag, msk in (('committed (vectors!=0)', vectors[:, 0] != 0), ('gel mask', gel_m)):
        if msk.sum() == 0:
            continue
        e = float(np.sum(msk * w_sub * fold(np.abs(th_mirror - tm))) / (np.pi / 2) / np.sum(msk * w_sub))
        print(f'   theta err (mirror+147.5deg), {tag:24s} {e:.4f} ({int(msk.sum())} faces)')
    print(f'   (theta sampling took {time.time()-t1:.0f}s)')
