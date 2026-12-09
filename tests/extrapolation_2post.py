"""2-post mean-curve continuation: where do the remaining area milestones cross?

The 400 h continuation (launched 12/08, resumed from the completed 200 h
run's final_state) is at t=376 h, ratio 0.123119, and has NOT yet crossed
V_720mean (0.122252901): the 12/08 ~298 h projection ignored the ongoing
deceleration. Before committing an extension budget, fit the observed area
trajectory and extrapolate the crossings of 720mean / 720truearea / 7D.

Points: the regenerated states on disk carry exact sim times or curve-derived
ones (V_30 step 30; V_720 step 719; the preserved step-901 checkpoint; V_7D
at the drive curve's 7D crossing ~91.9 h; V_720upper ~2 steps later; the 200 h
run's final_state, step 1999), plus the recorded 278 h observation and the
live checkpoint (with vertex velocities for an instantaneous-rate check).

OUTCOME (2026-12-09): V_720mean crossed at ~398.1 h vs the power-law fit's
398.3 h projection -- 0.05% out-of-sample error; the 550 h extension was
launched on this fit's V_720truearea projection (~507 h). Dated method
record: the live-checkpoint and final_state inputs have since advanced (the
550 h run), so a fresh run fits the updated trajectory rather than
reproducing the quoted 12/08 numbers.
"""
import os
import sys
import time

sys.path.insert(0, '.')

import numpy as np
import igl
from scipy.optimize import brentq, curve_fit

import config
import utils

P, F = utils.load_mesh(config.GEOMETRY['2post']['mesh'])
rest2 = np.sum(igl.doublearea(P, F))


def ratio(V):
    return float(np.sum(igl.doublearea(np.asarray(V, dtype=float), F)) / rest2)


pts = []


def add(t, label, V):
    r = ratio(V)
    pts.append((t, r, label))
    print(f'{label:34s} t={t:7.1f} h  ratio={r:.6f}')


add(3.0, 'V_30 (step 30)', np.load('data/V_30.npy'))
add(71.9, 'V_720 (step 719)', np.load('data/V_720.npy'))
ck901 = np.load('data/checkpoint_step901.npz')
add(int(ck901['step']) / 10, f"checkpoint_step{int(ck901['step'])}", ck901['V'])
t7d = (config.A_CURVE / config.AREA_MEAN_7D) ** (1 / config.B_CURVE) - config.T0_CURVE
add(t7d, 'V_7D (curve 7D crossing)', np.load('data/V_7D.npy'))
add(t7d + 0.2, 'V_720upper (area crossing)', np.load('data/V_720upper.npy'))
fs = np.load('data/final_state.npz')
add(int(fs['step']) / 10, f"final_state (step {int(fs['step'])})", fs['V'])
print(f'{"/".join(["recorded 12/08 obs."]):34s} t=  278.0 h  ratio=0.128400')

ck = np.load('data/checkpoint.npz')
add(int(ck['step']) / 10, f"LIVE checkpoint (step {int(ck['step'])})", ck['V'])

# instantaneous area rate from the checkpoint's vertex velocities; the two
# candidate flat-array layouts give clearly different magnitudes, and the
# correct one is consistent across the FD step h and plausible vs the
# 278->376 h average.
V, vel = ck['V'], ck['vel']
nv = V.shape[0]
for name, dv in [('interleaved xy', vel.reshape(nv, 2)),
                 ('blocked xy', vel.reshape(2, nv).T)]:
    r0 = ratio(V)
    rates = [(ratio(V + dv * h) - r0) / h * 3600 for h in (0.5, 2.0)]
    print(f'  vel FD rate ({name}): {rates[0]:+.3e} / {rates[1]:+.3e} ratio/h')

# live-run pace: the empty .out was created at launch (tail buffers everything)
launch = os.path.getmtime(os.path.expanduser(
    '~/.local/share/opencode/shell/7c3d01252be38f27e691c8b10602a1e84772e541/'
    'sh_2558fb79a0010giOjwsHPdAOyK.out'))
done_steps = int(ck['step']) - 2000
el_h = (time.time() - launch) / 3600
print(f'  live run: {done_steps} steps in {el_h:.1f} h wall -> {el_h * 3600 / done_steps:.1f} s/step @OMP=10')

# ---- fit the tail (approach regime; the first 4.1 h are the clamp ramp) ----
T = np.array([p[0] for p in pts if p[0] is not None and p[0] >= 70.0] + [278.0])
R = np.array([p[1] for p in pts if p[0] is not None and p[0] >= 70.0] + [0.1284])
order = np.argsort(T)
T, R = T[order], R[order]
print('\nfit points (t >= 70 h):')
for t, r in zip(T, R):
    print(f'  t={t:7.1f}  r={r:.6f}')


def f_exp(t, rinf, a, tau):
    return rinf + a * np.exp(-t / tau)


def f_pow(t, rinf, a, b, t0):
    return rinf + a * (t + t0) ** (-b)


fits = {}
pe, _ = curve_fit(f_exp, T, R, p0=[0.10, 0.35, 120.0], maxfev=50000)
fits['exp'] = (f_exp, pe, np.abs(f_exp(T, *pe) - R).max())
print(f'\nexp approach: r_inf={pe[0]:.6f}  a={pe[1]:.4f}  tau={pe[2]:.1f} h  '
      f'max|res|={fits["exp"][2]:.2e}')
pp, _ = curve_fit(f_pow, T, R, p0=[0.09, 0.35, 0.55, 20.0], maxfev=50000)
fits['pow'] = (f_pow, pp, np.abs(f_pow(T, *pp) - R).max())
print(f'pow approach: r_inf={pp[0]:.6f}  b={pp[2]:.3f}  t0={pp[3]:.1f}  '
      f'max|res|={fits["pow"][2]:.2e}')

m = T != 278.0  # the 278 h point is only 4-decimal trustworthy
pe2, _ = curve_fit(f_exp, T[m], R[m], p0=[0.10, 0.35, 120.0], maxfev=50000)
print(f'exp w/o the 278 h point: r_inf={pe2[0]:.6f}  tau={pe2[2]:.1f} h')

sps = el_h * 3600 / done_steps
for name, (f, p, res) in fits.items():
    print(f'\n{name} model predictions:')
    for thr, tag in [(config.AREA_72H_CURVE, 'V_720mean  '),
                     (config.AREA_72H_MEASURED, 'V_720truearea'),
                     (config.AREA_MEAN_7D, 'V_7D-area-matched')]:
        if p[0] >= thr:
            print(f'  {tag}: NEVER (asymptote {p[0]:.6f} >= {thr:.6f})')
            continue
        g = lambda t: float(f(np.asarray(t, dtype=float), *p) - thr)
        try:
            tc = brentq(g, 380.0, 20000.0)
            print(f'  {tag}: t = {tc:7.1f} h')
        except ValueError:
            print(f'  {tag}: no root in [380, 20000] h')
    print(f'  fit(t=400) = {float(f(400.0, *p)):.6f}  '
          f'-> crosses 720mean before 400 h: {float(f(400.0, *p)) < config.AREA_72H_CURVE}')

for name in ('exp', 'pow'):
    f, p, _ = fits[name]
    try:
        tc = brentq(lambda t: float(f(np.asarray(t, dtype=float), *p) - config.AREA_72H_MEASURED),
                    380.0, 20000.0)
        rec = int(np.ceil((tc + 40) / 10) * 10)
        print(f'\n{name}: extension to {rec} h covers V_720truearea with ~40 h margin; '
              f'wall cost ~{(rec - 400) * 10 * sps / 3600:.1f} h at {sps:.0f} s/step (OMP=10)')
    except ValueError:
        print(f'\n{name}: truearea never crosses -- no extension can reach it')
