"""Ranking-fidelity spot check for a fast sweep mode (TODO S6, ladder item 5).

VERDICT (2026-12-07): REJECTED. The fast mode (mechanics dt = 2 s, fiber ODE
sub-cycled at its validated 0.5 s via --ode-dt) cannot be used for the parameter
sweep even though it is accurate where it runs: dt = 2 flips candidate-stability
classification in the sweep's re-equilibration regime (foreign fiber fields
evolving from V_720 under constant compaction -- not the production trajectory
that cap-180 validated). Measured on 5 grid-spanning candidates:

    (8e-3, 8e-3, 1e-4)  paper params: exact 0.127998, fast INVERTS (inf)
    (1e-2, 1e-2, 1e-3)  far corner:   exact INVERTS (inf), fast 0.128206
    (1e-3, 1e-3, 1e-4)  agree to 4.9e-10
    (1e-2, 1e-3, 1e-4)  agree to 3.5e-7
    (5e-3, 5e-3, 5e-4)  agree to 3.2e-9

So the fast mode is accurate where it runs but wrong about WHERE it runs -- and
the fatal direction is a false negative (it would discard the paper's own
parameters), which no screening can tolerate. The sweep runs exact (dt = 0.5).
This script is kept so the decision is reproducible on PSC (~90 min at 4 threads).

Incidental landscape finding worth keeping: (1e-2, 1e-3, 1e-4) scores eta-MAD
0.1110 vs the paper params' 0.1280 -- a ~13% relative improvement, ~50x the
spread among the other survivors. CAVEAT: that is the 5000 s re-equilibration
proxy (fiber-ODE timescale 1/kd ~ 1e4 s), not the full-trajectory compaction
fit; any sweep winner must be re-validated on a full 72 h run.

Run from code/ (mesh and eta paths are cwd-relative):
    OMP_NUM_THREADS=4 .venv/bin/python tests/spotcheck_fast_mode.py
"""

import argparse
import sys
from pathlib import Path

if not Path("sweep.py").exists():
    sys.exit("run this from the code/ directory (mesh and eta paths are cwd-relative)")

sys.path.insert(0, ".")

import sweep  # noqa: E402

CANDIDATES = [
    (8e-3, 8e-3, 1e-4),   # the paper values
    (1e-3, 1e-3, 1e-4),   # grid corner (low k0, low k1, low kd)
    (1e-2, 1e-2, 1e-3),   # grid corner (high, high, high)
    (1e-2, 1e-3, 1e-4),   # mixed corner (best score found -- see docstring)
    (5e-3, 5e-3, 5e-4),   # mid point
]

INF = float("inf")


def stability_tag(exact, fast):
    """How the two modes disagree about this candidate."""
    if exact == fast:
        return ""
    if fast == INF:
        return "  <- inverts ONLY at dt=2 (fatal: false negative)"
    if exact == INF:
        return "  <- inverts ONLY at dt=0.5"
    return "  <- scores differ"


def main():
    base = dict(geometry="2post", sigma=74.2, fiber_only=False,
                out_dir="/tmp/opencode/spotcheck")
    args_exact = argparse.Namespace(dt=0.5, n_iter=10000, ode_dt=0.5, **base)
    args_fast = argparse.Namespace(dt=2.0, n_iter=2500, ode_dt=0.5, **base)

    print("building contexts (mesh + measured-eta sampling)...", flush=True)
    ctx_exact = sweep.build_context(args_exact)
    ctx_fast = sweep.build_context(args_fast)
    assert ctx_exact["ode_substeps"] == 1 and ctx_fast["ode_substeps"] == 4

    print(f"{'candidate':<28}{'exact (dt .5 x10k)':>20}"
          f"{'fast (dt 2 x2.5k)':>20}{'|diff|':>12}", flush=True)
    exact_scores, fast_scores = [], []
    for params in CANDIDATES:
        e = sweep.score_candidate(params, ctx_exact)
        f = sweep.score_candidate(params, ctx_fast)
        exact_scores.append(e)
        fast_scores.append(f)
        print(f"{str(params):<28}{e:>20.6f}{f:>20.6f}{abs(e - f):>12.2e}"
              f"{stability_tag(e, f)}", flush=True)

    order_exact = sorted(range(len(CANDIDATES)), key=lambda i: exact_scores[i])
    order_fast = sorted(range(len(CANDIDATES)), key=lambda i: fast_scores[i])
    print(f"order exact: {[CANDIDATES[i] for i in order_exact]}")
    print(f"order fast:  {[CANDIDATES[i] for i in order_fast]}")
    print("RANKING PRESERVED" if order_exact == order_fast else
          "RANKING CHANGED -- fast mode unusable for the sweep (see module docstring)")


if __name__ == "__main__":
    main()
