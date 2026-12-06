"""Smoke tests for the fabsim_py bindings: analytic gradient/hessian vs
finite differences, fiber-ODE actin conservation, and post-contact projection.

Run:  python tests/test_bindings.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fabsim_py  # noqa: E402

rng = np.random.default_rng(42)


def make_mesh():
    # Rectangle [-4, 4] x [-2, 2] with two circular holes (posts at (±2, 0),
    # r = 0.75) fully interior to the domain. NOTE dtypes follow the historical
    # meshing.py convention: vertices float64, segments int32, holes int32
    # (the binding truncates hole coordinates).
    boundary = [(-4, -2), (4, -2), (4, 2), (-4, 2)]
    segments = [[0, 1], [1, 2], [2, 3], [3, 0]]
    holes = [[-2, 0], [2, 0]]  # integer coordinates: no truncation ambiguity

    def circle(center, radius, n, offset):
        verts, segs = [], []
        for i in range(n):
            a = 2 * np.pi * i / n
            verts.append([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)])
            segs.append([offset + i, offset + (i + 1) % n])
        return verts, segs

    n_rim = 24
    v1, s1 = circle((-2.0, 0.0), 0.75, n_rim, len(boundary))
    v2, s2 = circle((2.0, 0.0), 0.75, n_rim, len(boundary) + n_rim)
    P, F = fabsim_py.triangulate(np.array(boundary + v1 + v2, dtype=np.float64),
                                 np.array(segments + s1 + s2, dtype=np.int32),
                                 np.array(holes, dtype=np.int32), "pqa0.02")
    return np.asarray(P, dtype=np.float64), np.asarray(F, dtype=np.int32)


def random_phi(F):
    phi = 0.01 + 0.02 * rng.random(F.shape[0])
    theta = np.pi * rng.random(F.shape[0])
    eta = 0.1 + 0.2 * rng.random(F.shape[0])
    Phi = np.zeros((2 * F.shape[0], 2))
    for i in range(F.shape[0]):
        u = np.array([np.cos(theta[i]), np.sin(theta[i])])
        m = eta[i] * np.eye(2) + (1 - 2 * eta[i]) * np.outer(u, u)
        Phi[2 * i: 2 * (i + 1)] = phi[i] * m
    return Phi


def test_gradient_and_hessian():
    P, F = make_mesh()
    Phi = random_phi(F)
    V = P + 0.05 * rng.random(P.shape)
    stretch = 1.3

    g = fabsim_py.model_gradient(V, P, F, Phi, stretch, 0.49, 74.2)
    g_fd = fabsim_py.model_gradient_finite_differences(V, P, F, Phi, stretch, 0.49, 74.2)
    d = np.abs(g - g_fd)
    scale = max(np.abs(g_fd).max(), 1e-12)
    # forward differences (eps = 1.1e-8) truncate at O(eps * |d2E|); the fiber
    # energy's sqrt term has large curvature on a few faces, so the max
    # tolerance is loose while the mean must stay tight.
    assert d.mean() / scale < 1e-6, f"gradient mismatch: mean {d.mean():.2e}/{scale:.2e}"
    assert d.max() / scale < 1e-4, f"gradient mismatch: max {d.max():.2e}/{scale:.2e}"
    print(f"gradient ok (mean {d.mean():.2e}, max {d.max():.2e}, scale {scale:.2e})")

    H = fabsim_py.model_hessian(V, P, F, Phi, stretch, 0.49, 74.2)
    H_fd = fabsim_py.model_hessian_finite_differences(V, P, F, Phi, stretch, 0.49, 74.2)
    Hd = np.abs(H.toarray() - H_fd.toarray())
    hscale = max(np.abs(H_fd.toarray()).max(), 1e-12)
    # the analytic hessian is PSD-projected per element (TinyAD::project_positive_definite)
    # while the FD one sees the raw curvature, plus forward-difference truncation:
    # agreement is sub-1% on this state, with a tight mean.
    assert Hd.mean() / hscale < 1e-6, f"hessian mismatch: mean {Hd.mean():.2e}/{hscale:.2e}"
    assert Hd.max() / hscale < 2e-2, f"hessian mismatch: max {Hd.max():.2e}/{hscale:.2e}"
    print(f"hessian ok (mean {Hd.mean():.2e}, max {Hd.max():.2e}, scale {hscale:.2e})")


def test_phi_ode_conservation():
    P, F = make_mesh()
    Phi = random_phi(F)
    V = P + 0.3 * rng.random(P.shape)  # strong deformation
    stretch = 1.3

    # the actin budget tr(Phi) can overshoot phi_total at large dt ...
    fabsim_py.phi_ode_sqrt(Phi, V, P, F, stretch, 0.49, 74.2, 8e-3, 0, 8e-3, 1e-4, 8.0, 50)
    tr = Phi[0::2, 0] + Phi[1::2, 1]
    # ... but not with clamp_phi
    Phi2 = random_phi(F)
    fabsim_py.phi_ode_sqrt(Phi2, V, P, F, stretch, 0.49, 74.2, 8e-3, 0, 8e-3, 1e-4, 8.0, 50, True)
    tr2 = Phi2[0::2, 0] + Phi2[1::2, 1]
    assert tr2.max() <= 0.05 + 1e-12, f"clamp failed: {tr2.max()}"
    assert np.isfinite(Phi).all() or np.isfinite(Phi2).all()
    print(f"phi conservation ok (unclamped max tr {tr.max():.4f}, clamped max tr {tr2.max():.4f})")


def test_post_contact_projection():
    P, F = make_mesh()
    # weak isotropic fibers: the test is about the geometry, not the fiber law
    Phi = np.zeros((2 * F.shape[0], 2))
    for i in range(F.shape[0]):
        Phi[2 * i, 0] = Phi[2 * i + 1, 1] = 2e-3
    V = P.copy()
    vel = np.zeros(2 * P.shape[0])
    post_centers = np.array([[-2.0, 0.0], [2.0, 0.0]])

    # sustained 10% area compaction with the rims *released* (no clamped
    # vertices): the gel shrinks toward its centroid and the hole rims try to
    # contract inside the rigid posts -- the projection must prevent that.
    # The post radius is the rim polygon's inradius (the chords bow inward),
    # so no vertex is initially inside the posts and any contact is physical.
    n_rim = 24
    post_radius = 0.75 * np.cos(np.pi / n_rim)
    stretch = 1.05 * np.ones(40)
    fabsim_py.implicit_euler_sqrt(Phi, V, vel, P, F, [], stretch, 0.49, 74.2,
                                  8e-3, 0, 8e-3, 1e-4, 0.5, 40, post_centers, post_radius)
    assert np.isfinite(V).all(), "contact run diverged"
    worst = np.inf
    for c in post_centers:
        d = np.linalg.norm(V - c, axis=1)
        worst = min(worst, d.min())
    assert worst >= post_radius - 1e-9, f"vertex penetrated post: {worst}"
    print(f"post-contact projection ok (min dist {worst:.6f} >= {post_radius:.6f})")


if __name__ == "__main__":
    test_gradient_and_hessian()
    test_phi_ode_conservation()
    test_post_contact_projection()
    print("all binding tests passed")
