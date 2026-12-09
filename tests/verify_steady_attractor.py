"""Attractor confirmation for the steady-lane rejection verdict (TODO S6d).

The 2026-12-09 independent-lane spot check (spotcheck_steady_mode.py) found
the steady lane INVERTS the sweep ranking: the mixed corner (1e-2, 1e-3,
1e-4) -- the exact lane's best candidate at 0.110957 -- scores 0.304058
(worst) at its frozen-V equilibrium. This script confirms the steady solve
is RIGHT and the gap is real physics: the mixed corner's Newton root is the
true attractor of the integrated fiber ODE (the C++ integrator converges to
it over 50,000 s, monotonically, while drifting AWAY from Phi_720), but its
relaxation is slow (tau ~ tens of hours), so the sweep's 5000 s scoring
window catches the field mid-transient -- the exact lane's score is a
property of the window, not of the candidate's equilibrium. The paper
candidate runs as the fast-relaxation control (its root sits 2.6e-3 from
Phi_720 and the field is nearly there already at 5000 s).

Result (2026-12-09): mixed max|Phi_t - Phi*| decays 1.13e-2 -> 1.23e-3 over
5000 -> 50000 s; max|Phi_t - Phi_720| grows 4.7e-3 -> 1.42e-2. Equilibrium
distances from Phi_720: paper/low/far/mid 2.0-2.6e-3 (mean eta shift
0.8-1.1e-3 -- the flat-score floor), mixed 1.48e-2 (mean eta shift 0.20).

Run from code/ (~5 min at 8 threads):
    OMP_NUM_THREADS=8 .venv/bin/python tests/verify_steady_attractor.py
"""

import sys

sys.path.insert(0, '.')

import numpy as np

import config
import utils
import fabsim_py
import fiber_steady

P, F = utils.load_mesh(config.GEOMETRY['2post']['mesh'])
V = np.load('data/V_720.npy')
Phi0 = np.load('data/Phi_720.npy')
stretch = config.stretch_factor(72.0)
sigma = 74.2
Fg = fiber_steady.deformation_gradients(V, P, F, stretch)
x0 = fiber_steady.pack(fiber_steady.elements(Phi0))

CANDS = [(8e-3, 8e-3, 1e-4, 'paper'),
         (1e-3, 1e-3, 1e-4, 'low'),
         (1e-2, 1e-2, 1e-3, 'far'),
         (1e-2, 1e-3, 1e-4, 'mixed'),
         (5e-3, 5e-3, 5e-4, 'mid')]

print('per-candidate equilibrium distance from the committed Phi_720:')
eta0 = utils.eta_from_phi(Phi0)
for k0, k2, kd, tag in CANDS:
    x, res, done, n_fb = fiber_steady.steady_state(x0, Fg, k0, 0, k2, kd, sigma)
    PhiS = fiber_steady.to_flat(fiber_steady.unpack(x))
    etaS = utils.eta_from_phi(PhiS)
    print(f'  {tag:5}: max|Phi*-Phi_720| {np.abs(PhiS - Phi0).max():.2e}, '
          f'max|eta*-eta_720| {np.abs(etaS - eta0).max():.2e}, '
          f'mean|eta*-eta_720| {np.abs(etaS - eta0).mean():.2e}')

print('\nintegrated-ODE trajectory vs the Newton root (C++ phi_ode_sqrt, dt=0.5):')
for k0, k2, kd, tag, n_chunks in [(1e-2, 1e-3, 1e-4, 'mixed', 10),
                                  (8e-3, 8e-3, 1e-4, 'paper', 3)]:
    x, res, done, n_fb = fiber_steady.steady_state(x0, Fg, k0, 0, k2, kd, sigma)
    PhiS = fiber_steady.to_flat(fiber_steady.unpack(x))
    Phi = Phi0.copy()
    print(f'  {tag} (k0={k0:g}, k2={k2:g}, kd={kd:g}):')
    for c in range(n_chunks):
        fabsim_py.phi_ode_sqrt(Phi, V, P, F, stretch, config.POISSON, sigma,
                               k0, 0, k2, kd, 0.5, 10000)
        d = np.abs(Phi - PhiS).max()
        d0 = np.abs(Phi - Phi0).max()
        print(f'    t={(c + 1) * 5000:6d}s: max|Phi_t - Phi*| {d:.2e}, '
              f'max|Phi_t - Phi_720| {d0:.2e}', flush=True)
