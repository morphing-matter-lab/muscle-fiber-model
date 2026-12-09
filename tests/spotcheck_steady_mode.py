"""Ranking-fidelity spot check for the steady-state sweep scoring mode (TODO S6d).

VERDICT (2026-12-09): REJECTED as a sweep scoring surrogate -- the steady
lane INVERTS the ranking (details and evidence below; the solver itself is
validated and remains an analysis tool).

The fiber ODE's frozen-deformation steady state decouples per element
(fiber_steady.py, validated 2026-12-08), so a candidate's re-equilibration
score can be computed as eta(Phi*) with a ~0.2 s warm-start Newton
(`sweep.py --steady`) instead of the ~9 min 5000 s integration. Before any
PSC use, the steady lane must RANK the same 5 grid-spanning candidates as
the exact integrated lane -- the protocol that rejected the dt=2 fast mode
(tests/spotcheck_fast_mode.py, exact-lane references: paper params 0.127998,
far corner (1e-2, 1e-2, 1e-3) INVERTS, mixed corner (1e-2, 1e-3, 1e-4) 0.1110).

Structural caveat tested here honestly: the steady lane runs NO mechanics,
so it cannot see mesh inversions -- candidates that invert in the exact lane
will score finitely here. That is a false-POSITIVE direction (harmless for
screening, since survivors are re-scored on the integrated lane); the fatal
false-NEGATIVE direction is audited explicitly below.

Straggler + limit-cycle artifact (2026-12-09, diagnosed): Newton stalls on
extreme-stretch elements (element 12472: fiber-stretch invariant I5 ~ 133 vs
mesh median 3.5, nearly rank-1 steady state, deviatoric Jacobian curvature
~1e-4 -- the full Newton step overshoots and the acceptance rule rejects it).
The first fallback (fixed dt = 0.5 s) was itself wrong at stiff candidates:
dt = 0.5 is marginally UNSTABLE on that element (local fiber rate ~4.9/s >
2/dt), so instead of converging it sampled a limit-cycle phase -- det(Phi) =
-63, eta = -174 on that one face (every dt <= 0.4 converges to the same
finite root: tr 0.04999, det +2.6e-6, eta 0.001). fiber_steady.steady_state
now adapts the fallback dt per element (step growth or nonfinite -> revert
and halve that element's dt), so stragglers converge to their steady
states. Note the C++ fiber-only lane inherits the same marginal dt = 0.5:
its far-corner 0.213123 is also an oscillation phase, not an equilibrium
value.

WIRING BUG (2026-12-09, found by instrumenting score_candidate with the
real measured-eta context): the first two runs of this check reported
"steady" scores IDENTICAL to the exact lane on 4/4 completers and inf for
the far corner -- too good, because build_context never set ctx["steady"],
so score_candidate's ctx.get("steady") was always falsy and the "steady"
lane silently ran the EXACT integrated lane a second time. The comparison
was vacuous and the far corner's double inf was the same lane run twice.
Found by reproducing the score path by hand (finite 0.148 for the far
corner) against score_candidate (inf) on the same state; fixed in
build_context (steady=args.steady). Lesson recorded: a lane that agrees
with the reference lane to ALL DIGITS has not been validated -- prove the
lanes differ somewhere first (the fiber-only lane's 5th-6th-digit offsets
were the only real cross-lane signal in those runs).

VERDICT (2026-12-09, independent-lane rerun + attractor confirmation):
REJECTED as a sweep scoring surrogate -- the steady lane INVERTS the
ranking. Steady scores: paper 0.128853, low 0.128578, far 0.128578,
mixed 0.304058, mid 0.128578 (exact lane: 0.127998 / 0.127939 /
inf = mesh inversion / 0.110957 / 0.128450). The mixed corner -- the
exact lane's BEST candidate -- scores WORST in the steady lane. Root
cause, confirmed by tests/verify_steady_attractor.py (C++ ODE
integrated 50,000 s from Phi_720, converging to Newton's root): the
mixed corner's equilibrium sits 1.5e-2 from Phi_720 (mean eta shift
0.20 -- its dominant k0=1e-2 isotropic growth drives a qualitatively
more isotropic root) and relaxes with tau ~ tens of hours, so the
sweep's 5000 s window catches it MID-TRANSIENT (at t=5000 s the field
is 4.7e-3 from Phi_720 but 1.1e-2 from the root): the 0.111 exact-lane
score is a property of the scoring window, not of the candidate's
equilibrium. The paper-like candidates' equilibria cluster within
2.0-2.6e-3 of Phi_720 (mean eta shift ~8e-4), so their lanes agree --
the flat sweep score is a TRANSIENT phenomenon (most candidates barely
move within the window), not equilibrium agreement. Corollary recorded
for the paper: the historical fitting protocol embeds an implicit
~5000 s re-equilibration timescale prior -- a candidate is scored by
where its fiber field sits after 5000 s, not by where it is going.
The PSC sweep therefore runs the exact lane (~155 CPU-h, as decided
after the fast-mode rejection); fiber_steady.py remains a validated
ANALYSIS tool (RHS gate bit-exact; Newton's root confirmed as the
attractor for slow and fast candidates alike; the production state is
quasi-static within 2.6e-3 of ITS equilibrium), and sweep.py --steady
stays opt-in, marked analysis-only.

Lanes (cheapest first; use --lanes to select):
  gate    -- fiber_steady.rhs must reproduce one explicit Euler step of the
            C++ binding (the check that catches convention bugs which
            det-based F checks cannot; see fiber_steady.py's header)
  steady  -- sweep.score_candidate on a --steady context (+ Newton diagnostics)
  fibonly -- the integrated fiber ODE at frozen V_720 (isolates mechanics)
  exact   -- implicit_euler_sqrt dt=0.5 x 10,000 (the production scoring lane)

The measured-eta sampling in build_context costs ~3 min (image_data_to_mesh
is ~1 min per sample); it is built ONCE and shared by all lanes.

Run from code/ (~55 min at 4 threads, dominated by the exact lane):
    OMP_NUM_THREADS=4 .venv/bin/python tests/spotcheck_steady_mode.py
"""

import argparse
import sys
from pathlib import Path

if not Path("sweep.py").exists():
    sys.exit("run this from the code/ directory (mesh and eta paths are cwd-relative)")

sys.path.insert(0, ".")

import numpy as np  # noqa: E402

import config  # noqa: E402
import fabsim_py  # noqa: E402
import fiber_steady  # noqa: E402
import sweep  # noqa: E402

CANDIDATES = [
    (8e-3, 8e-3, 1e-4),   # the paper values
    (1e-3, 1e-3, 1e-4),   # grid corner (low k0, low k1, low kd)
    (1e-2, 1e-2, 1e-3),   # grid corner (high, high, high; exact lane inverts)
    (1e-2, 1e-3, 1e-4),   # mixed corner (best exact score found)
    (5e-3, 5e-3, 5e-4),   # mid point
]


def rhs_gate(ctx):
    dt = 1e-7
    Phi_cpp = ctx["Phi_init"].copy()
    fabsim_py.phi_ode_sqrt(Phi_cpp, ctx["V_init"], ctx["P"], ctx["F"], ctx["stretch"],
                           config.POISSON, ctx["sigma"], 8e-3, 0, 8e-3, 1e-4, dt, 1, False)
    PhiE = fiber_steady.elements(ctx["Phi_init"])
    Fg = fiber_steady.deformation_gradients(ctx["V_init"], ctx["P"], ctx["F"], ctx["stretch"])
    g = fiber_steady.rhs(PhiE, Fg, 8e-3, 0, 8e-3, 1e-4, ctx["sigma"])
    d = np.abs(Phi_cpp - fiber_steady.to_flat(PhiE + dt * g)).max()
    print(f"[gate] 1-step RHS vs C++ binding (dt={dt:.0e}): max|dPhi| = {d:.2e}", flush=True)
    if d > 1e-9:
        sys.exit(f"[gate] FAILED -- fiber_steady conventions drifted from the C++ ({d:.2e})")
    print("[gate] PASS", flush=True)


def order_of(scores):
    return [CANDIDATES[i] for i in sorted(range(len(CANDIDATES)), key=lambda i: scores[i])]


def steady_diag(ctx, params):
    k0, k1, kd = params
    x, res, done, n_fb = fiber_steady.steady_state(ctx["steady_x0"], ctx["Fg"],
                                                   k0, 0, k1, kd, ctx["sigma"])
    if not np.isfinite(x).all():
        return "  NEWTON+EULER DIVERGED"
    tr = x[:, 0] + x[:, 2]
    stragglers = np.where(~done)[0][:5].tolist()
    return (f"  newton {done.sum()}/{len(x)} converged (euler fallback {n_fb}, "
            f"unresolved {stragglers}), max|g| {res.max():.1e}, "
            f"tr(Phi*) [{tr.min():.5f}, {tr.max():.5f}]")


def run_lane(name, ctx, scores, diagnostics=None):
    for i, params in enumerate(CANDIDATES):
        s = sweep.score_candidate(params, ctx)
        scores[i] = s
        extra = f" {diagnostics(ctx, params)}" if diagnostics else ""
        print(f"[{name}] {params}: score {s:.6f}{extra}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lanes", default="gate,steady,fibonly,exact",
                   help="comma-separated subset of: gate,steady,fibonly,exact")
    lanes = set(p.parse_args().lanes.split(","))

    print("building context (measured-eta sampling takes ~3 min)...", flush=True)
    args = argparse.Namespace(geometry="2post", sigma=74.2,
                               out_dir="/tmp/opencode/spotcheck_steady",
                               dt=0.5, n_iter=10000, ode_dt=0.5,
                               fiber_only=False, steady=True)
    ctx = sweep.build_context(args)  # the ONE heavy build; steady adds Fg + warm start
    ctx_exact = dict(ctx, steady=False)
    ctx_fibonly = dict(ctx, steady=False, fiber_only=True)

    results = {}

    if "gate" in lanes:
        rhs_gate(ctx_exact)

    if "steady" in lanes:
        results["steady"] = np.full(len(CANDIDATES), np.nan)
        run_lane("steady", ctx, results["steady"], steady_diag)

    if "fibonly" in lanes:
        results["fibonly"] = np.full(len(CANDIDATES), np.nan)
        run_lane("fibonly", ctx_fibonly, results["fibonly"])

    if "exact" in lanes:
        results["exact"] = np.full(len(CANDIDATES), np.nan)
        run_lane("exact", ctx_exact, results["exact"])

    if "exact" in lanes and "steady" in lanes:
        exact, steady = results["exact"], results["steady"]
        print(f"\norder exact : {order_of(exact)}", flush=True)
        print(f"order steady: {order_of(steady)}", flush=True)
        completers = [i for i in range(len(CANDIDATES)) if np.isfinite(exact[i])]
        order_fin_e = [CANDIDATES[i] for i in sorted(completers, key=lambda i: exact[i])]
        order_fin_s = [CANDIDATES[i] for i in sorted(completers, key=lambda i: steady[i])]
        print(f"order among exact-lane completers -- exact : {order_fin_e}", flush=True)
        print(f"order among exact-lane completers -- steady: {order_fin_s}", flush=True)
        false_neg = [CANDIDATES[i] for i in completers if not np.isfinite(steady[i])]
        print(f"false negatives (exact finite, steady failed): {false_neg or 'none'}",
              flush=True)
        blind = [CANDIDATES[i] for i in range(len(CANDIDATES))
                 if not np.isfinite(exact[i]) and np.isfinite(steady[i])]
        print(f"structurally blind positives (exact inverted, steady finite -- expected; "
              f"survivors re-scored on the integrated lane): {blind or 'none'}", flush=True)
        for i in completers:
            print(f"  {CANDIDATES[i]}: exact {exact[i]:.6f} vs steady {steady[i]:.6f} "
                  f"(|diff| {abs(exact[i] - steady[i]):.2e})", flush=True)
        verdict = ("RANKING PRESERVED among exact-lane completers" if order_fin_e == order_fin_s
                   else "RANKING CHANGED among completers -- steady mode not a screening surrogate")
        print(f"VERDICT: {verdict}", flush=True)

    import os
    os.makedirs("/tmp/opencode/spotcheck_steady", exist_ok=True)
    np.savez("/tmp/opencode/spotcheck_steady/results.npz",
             candidates=np.array(CANDIDATES), **results)


if __name__ == "__main__":
    main()
