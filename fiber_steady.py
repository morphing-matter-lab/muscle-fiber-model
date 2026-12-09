"""Per-element fiber steady state at frozen deformation ("form-finding").

The fiber ODE (sqrt law, paper Eq. 4) advances explicit Euler *per element*
with the deformation gradient frozen during the advance (MuscleTissueModel.cpp
computes F once, outside the substep loop), so at fixed V the steady state
dPhi/dt = 0 decouples into one 3-dof root-find per triangle. `phi_steady`
solves all of them in one batched warm-start Newton pass.

Validated against the production C++ on the 2-post 72 h state (2026-12-08):
  * the RHS below reproduces one explicit Euler step of `phi_ode_sqrt`
    bit-exactly (max |dPhi| = 0.0 at dt = 1e-7; <= 3.5e-11 mesh-wide) --
    det-based F checks CANNOT validate this (see deformation_gradients);
  * the production integrator started from Newton's root stays there
    (drift 2.9e-10 over 200k steps at dt = 0.5 s): the root IS the attractor;
  * Newton is the *more* accurate steady state: a 10-tau integration (200k
    steps) still lags 6.7e-4 behind it on slow elements.

Honest limits: warm-start Newton only (a cold isotropic start converges
1099/17714 elements -- production always has a warm state available); the
root is a frozen-V equilibrium, so release trajectories keep the exact
integrator. This module is for analysis and opt-in sweep scoring
(`sweep.py --steady`), never for release states.

Conventions (must mirror the production call in simulation.py):
  * binding convention (k0, k1 = 0, k2 = paper k1, kd): sigma_hat^2 = sigma_F;
  * F = stretch * Ds * inv(Rm) with the two edge vectors as the COLUMNS of
    Ds/Rm -- np.stack(..., axis=-1). axis=1 puts them in rows and yields
    F = Rm L^T Rm^{-1}: same trace and det as the true F, wrong stress;
    only a full RHS / 1-step comparison catches that class of bug;
  * element i owns rows (2i, 2i+1) of the (2N, 2) Phi arrays.
"""

import numpy as np

I2 = np.eye(2)
PHI_TOTAL = 0.05  # total actin fraction (paper convention)


def deformation_gradients(V, P, F, stretch):
    """Per-element F = stretch * Ds * inv(Rm); edge vectors as columns (see header)."""
    Ds = np.stack([V[F[:, 0]] - V[F[:, 2]], V[F[:, 1]] - V[F[:, 2]]], axis=-1)
    Rm = np.stack([P[F[:, 0]] - P[F[:, 2]], P[F[:, 1]] - P[F[:, 2]]], axis=-1)
    return stretch * Ds @ np.linalg.inv(Rm)


def elements(Phi):
    """(2N, 2) packed array -> (N, 2, 2) per-element tensors."""
    return np.stack([Phi[0::2], Phi[1::2]], axis=1)


def to_flat(PhiE):
    """(N, 2, 2) -> (2N, 2) packed array (the binding's Phis.block layout)."""
    return PhiE.reshape(-1, 2)


def rhs(PhiE, Fg, k0, k1, k2, kd, sigma):
    """Vectorized sqrt-law RHS, mirroring MuscleTissueModel::phi_ODE_sqrt.

    dPhi/dt = phi_g * (k0/2 I + k1 shat + k2 shat^2) - kd Phi,
    phi_g = 0.05 - tr(Phi), shat = 2x2 PSD sqrt of the fiber stress.
    """
    Ft = np.swapaxes(Fg, 1, 2)
    C = Ft @ Fg
    pf = PhiE[:, 0, 0] + PhiE[:, 1, 1]
    pg = PHI_TOTAL - pf
    CPhi = C @ PhiE
    trCPhi = CPhi[:, 0, 0] + CPhi[:, 1, 1]
    safe_pf = np.where(pf > 0, pf, 1.0)
    I5 = np.where(pf > 0, trCPhi / safe_pf, 0.0)
    ok = I5 > 1e-8
    ratio = np.where(ok, pf / np.where(ok, I5, 1.0), 1.0)
    scale = np.where(ok, sigma * (1.0 - np.sqrt(ratio)), 0.0)
    stress = (Fg @ PhiE) @ Ft * scale[:, None, None]
    t = stress[:, 0, 0] + stress[:, 1, 1]
    det = stress[:, 0, 0] * stress[:, 1, 1] - stress[:, 0, 1] * stress[:, 1, 0]
    d = np.sqrt(np.clip(det, 0.0, None))
    use_sqrt = (det > 0) & (t + 2 * d > 0)
    denom = np.sqrt(np.where(use_sqrt, t + 2 * d, 1.0))
    shat = np.where(use_sqrt[:, None, None],
                    (stress + d[:, None, None] * I2) / denom[:, None, None],
                    stress)
    A = 0.5 * k0 * I2 + k1 * shat + k2 * (shat @ shat)
    return pg[:, None, None] * A - kd * PhiE


def pack(PhiE):
    """(N, 2, 2) symmetric tensors -> (N, 3) [Phi00, Phi01, Phi11]."""
    return np.stack([PhiE[:, 0, 0], PhiE[:, 0, 1], PhiE[:, 1, 1]], axis=1)


def unpack(x):
    """(N, 3) -> (N, 2, 2) symmetric tensors."""
    PhiE = np.zeros((len(x), 2, 2))
    PhiE[:, 0, 0] = x[:, 0]
    PhiE[:, 0, 1] = x[:, 1]
    PhiE[:, 1, 0] = x[:, 1]
    PhiE[:, 1, 1] = x[:, 2]
    return PhiE


def newton(x0, Fg, k0, k1, k2, kd, sigma, tol=1e-11, maxit=60, h=1e-7):
    """Batched damped Newton on the per-element steady state (3 dof each).

    Warm-start only (see header). Returns (x, per-element residual, converged).
    """
    x = x0.copy()
    n_el = len(x)
    done = np.zeros(n_el, dtype=bool)
    for _ in range(maxit):
        g0 = pack(rhs(unpack(x), Fg, k0, k1, k2, kd, sigma))
        res = np.abs(g0).max(axis=1)
        done |= res < tol
        if done.all():
            break
        J = np.empty((n_el, 3, 3))
        for j in range(3):
            dx = np.zeros((n_el, 3))
            dx[:, j] = h
            J[:, :, j] = (pack(rhs(unpack(x + dx), Fg, k0, k1, k2, kd, sigma)) - g0) / h
        try:
            dy = np.linalg.solve(J, -g0[..., None])[..., 0]
        except np.linalg.LinAlgError:
            dy = np.einsum("nij,nj->ni", np.linalg.pinv(J), -g0)
        alpha = np.ones(n_el)
        for _ in range(30):
            xn = x + alpha[:, None] * dy
            bad = (~done) & ~(np.isfinite(xn).all(axis=1) &
                              (xn[:, 0] + xn[:, 2] > 1e-9))
            if not bad.any():
                break
            alpha[bad] *= 0.5
        resn = np.abs(pack(rhs(unpack(x + alpha[:, None] * dy), Fg,
                               k0, k1, k2, kd, sigma))).max(axis=1)
        worse = (~done) & ~(resn < res)
        alpha[worse] = 0.0
        x = x + alpha[:, None] * dy
        if ((~done) & (alpha == 0.0)).all():
            break
    gfin = pack(rhs(unpack(x), Fg, k0, k1, k2, kd, sigma))
    resfin = np.abs(gfin).max(axis=1)
    return x, resfin, done


def steady_state(x0, Fg, k0, k1, k2, kd, sigma,
                 tol=1e-11, fallback_dt=0.5, fallback_n=10000, fallback_check=500):
    """Newton for the bulk + stability-adaptive explicit-Euler fallback for stragglers.

    Newton stalls on the mesh's extreme-stretch elements (2-post 72 h mesh:
    element 12472, fiber-stretch invariant I5 ~ 133 vs mesh median 3.5), whose
    steady state is nearly rank-1 and whose deviatoric Jacobian curvature is
    ~1e-4: the full Newton step overshoots and the strict acceptance rule
    rejects it (measured 2026-12-09: residual 6.9e-4 -> 1.5e-2). The fallback
    finishes such elements with explicit Euler -- but per-element adaptive,
    because a FIXED dt = 0.5 s is marginally unstable there for stiff
    candidates (far corner: local fiber rate ~ 4.9/s > 2/dt = 4/s): the trace
    mode enters a bounded flip-flop whose endpoint is a limit-cycle phase
    with det(Phi) = -63 and eta = -174 -- not the steady state (all dt <= 0.4
    converge to the same finite root: tr 0.04999, det +2.6e-6, eta 0.00104).
    A step whose size grows (> 1.3x the previous accepted step) or goes
    nonfinite is reverted and that element's dt halved, so stragglers converge
    to their steady states; smaller dt only improves accuracy (the RHS is
    pinned to the C++ bit-exactly by the 1-step gate). This keeps a single
    element from injecting inf into a score -- the false-negative direction
    that rejected the dt=2 fast mode.
    Returns (x, per-element residual, done, n_fallback).
    """
    x, res, done = newton(x0, Fg, k0, k1, k2, kd, sigma, tol=tol)
    stuck = (~done) | ~np.isfinite(x).all(axis=1)
    n_fb = int(stuck.sum())
    if n_fb:
        PhiS = unpack(x[stuck])
        FgS = Fg[stuck]
        dt = np.full(n_fb, fallback_dt)
        prev_step = np.full(n_fb, np.nan)
        active = np.ones(n_fb, dtype=bool)
        best = float(np.abs(pack(rhs(PhiS, FgS, k0, k1, k2, kd, sigma))).max(axis=1).max())
        for it in range(fallback_n):
            g = rhs(PhiS, FgS, k0, k1, k2, kd, sigma)
            step = np.abs(dt[:, None] * pack(g)).max(axis=1)
            PhiN = PhiS + dt[:, None, None] * g
            r = np.abs(pack(rhs(PhiN, FgS, k0, k1, k2, kd, sigma))).max(axis=1)
            fin = np.isfinite(PhiN).all(axis=(1, 2)) & np.isfinite(r)
            grow = fin & (step > 1.3 * prev_step)  # nan-safe: False until accepted once
            acc = active & fin & ~grow
            PhiS[acc] = PhiN[acc]
            prev_step[acc] = step[acc]
            prev_step[~acc] = np.nan
            bad = active & ~acc
            if bad.any():
                dt[bad] *= 0.5
                active[bad & (dt < 1e-6)] = False  # hopeless: keep last accepted state
                if not active.any():
                    break
            if (it + 1) % fallback_check == 0:
                rmax = float(np.abs(pack(rhs(PhiS, FgS, k0, k1, k2, kd, sigma))).max())
                if rmax < tol or rmax > 0.999 * best:  # converged, or a plateau
                    break
                best = min(best, rmax)
        x[stuck] = pack(PhiS)
        res = np.abs(pack(rhs(unpack(x), Fg, k0, k1, k2, kd, sigma))).max(axis=1)
        done = res < tol
    return x, res, done, n_fb


def phi_steady(Phi_init, V, P, F, stretch, k0, k1, k2, kd, sigma):
    """Steady state Phi* at frozen deformation, warm-started from Phi_init.

    Returns (Phi_star (2N, 2), per-element residual, number converged,
    number of straggler elements finished by the Euler fallback).
    """
    Fg = deformation_gradients(V, P, F, stretch)
    x, res, done, n_fb = steady_state(pack(elements(Phi_init)), Fg, k0, k1, k2, kd, sigma)
    return to_flat(unpack(x)), res, int(done.sum()), n_fb
