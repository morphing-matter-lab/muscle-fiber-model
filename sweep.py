"""Parameter sweep over the fiber evolution law (k0, k1, kd), SLURM-ready.

Method (as in the fitting notebook, "Parameter sweep" cells):
each candidate (k0, k1, kd) restarts from the 72 h simulation state
(V_720/Phi_720 for the 2-post geometry, V_3post/Phi_3post for 3-post),
re-evolves the tissue for `--n-iter` substeps of dt = 0.5 s under the constant
72 h compaction level, and scores the resulting dispersion field eta against
the measured 72 h samples (area-weighted mean absolute difference, averaged
over samples). Candidates that invert the mesh or produce NaNs are recorded
as +inf (the notebook silently recorded 0 for those, which made unstable
parameter combos look optimal).

Opt-in `--steady` scores each candidate at the frozen-deformation fiber
steady state (fiber_steady.py warm-start Newton + stability-adaptive
straggler fallback). ANALYSIS ONLY -- REJECTED (2026-12-09) as a sweep
scoring surrogate by tests/spotcheck_steady_mode.py: the steady lane
inverts the ranking (the exact lane's best candidate scores worst),
because the historical 5000 s re-equilibration window scores slow
candidates mid-transient rather than at their equilibria. Also recorded
there: a 2026-12-09 wiring bug (build_context never set ctx["steady"],
so --steady silently ran the exact lane inside score_candidate) -- the
first "validation" agreed with the exact lane to ALL DIGITS, which was
vacuous, not miraculous. The PSC sweep runs the exact lane.

Grids are given as start:stop:count (inclusive, like numpy.linspace).

Examples
--------
  # local run, 4 workers (mesh ~ 18k faces -> a few seconds per candidate):
  python sweep.py --geometry 2post --k0 1e-4:1e-2:16 --k1 1e-4:1e-2:16 \
      --kd 1e-4:1e-2:16 --local --jobs 4

  # SLURM array (100 tasks; each writes results_task{ID}.npz):
  #   see sweep.sbatch, then merge:
  python sweep.py --merge --out output/sweep_2post/results.npz
"""

import argparse
import json
import os
import glob

import numpy as np

import config
import fabsim_py
import utils

SAMPLES = {
    "2post": dict(state=("data", "V_720", "Phi_720"),
                  eta_dir="data/72h", samples=(1, 2, 3),
                  stretch=config.AREA_72H_CURVE,
                  clamp_shift=0.4),
    "3post": dict(state=("data/3 post", "V_3post", "Phi_3post"),
                  eta_dir="data/3 post", samples=(2, 3, 4),
                  stretch=config.AREA_72H_CURVE,  # NOTE: the 3-post run reuses the 2-post curve
                  clamp_shift=0.0),
}


def parse_grid(s):
    start, stop, count = map(float, s.split(":"))
    return np.linspace(start, stop, int(count))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", choices=["2post", "3post"], default="2post")
    p.add_argument("--k0", default="1e-3:1e-2:10", help="grid start:stop:count (inclusive)")
    p.add_argument("--k1", default="1e-3:1e-2:10")
    p.add_argument("--kd", default="1e-4:1e-3:10")
    p.add_argument("--sigma", type=float, default=config.SIGMA)
    p.add_argument("--n-iter", type=int, default=10000, help="fiber re-equilibration substeps (historical: 10000)")
    p.add_argument("--dt", type=float, default=0.5,
                   help="mechanics substep (s). KEEP AT 0.5 for sweep scoring: dt=2 flips "
                        "candidate-stability classification (the paper's own params invert "
                        "there) even though it is accurate where it runs -- see "
                        "tests/spotcheck_fast_mode.py")
    p.add_argument("--ode-dt", type=float, default=0.5,
                   help="cap on the fiber-ODE step in seconds; sub-cycled inside each mechanics substep "
                        "(dt/ode-dt substeps). Historical default dt=0.5 gives ode_substeps=1. KEEP AT 0.5: "
                        "the fiber ODE is only validated at <=0.5 s (8 s NaNs early, drift past 72 h).")
    p.add_argument("--fiber-only", action="store_true",
                   help="advance only the fiber ODE (no mechanics); much cheaper, small deviations")
    p.add_argument("--steady", action="store_true",
                   help="score by the frozen-V fiber steady state (fiber_steady.py warm-start "
                        "Newton + adaptive straggler fallback). ANALYSIS ONLY -- REJECTED "
                        "(2026-12-09) as a sweep scoring surrogate by "
                        "tests/spotcheck_steady_mode.py: the steady lane inverts the ranking "
                        "(the 5000 s re-equilibration window scores slow candidates "
                        "mid-transient, not at equilibrium). Do not use for sweep ranking; "
                        "the sweep runs the exact lane")
    p.add_argument("--out-dir", default=None)
    # execution modes
    p.add_argument("--local", action="store_true", help="run the full grid locally with joblib")
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--task", type=int, default=None, help="SLURM array task index (0-based)")
    p.add_argument("--ntasks", type=int, default=100, help="number of SLURM array tasks")
    p.add_argument("--merge", action="store_true", help="merge per-task results into one npz + report")
    p.add_argument("--out", default=None, help="output path for --merge")
    return p.parse_args()


def score_candidate(params, ctx):
    """Run one (k0, k1, kd) candidate; returns the eta error or np.inf on failure."""
    k0, k1, kd = params
    V = ctx["V_init"].copy()
    Phi = ctx["Phi_init"].copy()
    vel = np.zeros(ctx["V_init"].shape[0] * 2)

    try:
        if ctx.get("steady"):
            import fiber_steady
            x, res, done, n_fb = fiber_steady.steady_state(ctx["steady_x0"], ctx["Fg"],
                                                          k0, 0, k1, kd, ctx["sigma"])
            if not np.isfinite(x).all():
                return np.inf
            Phi = fiber_steady.to_flat(fiber_steady.unpack(x))
        elif ctx["fiber_only"]:
            # (k0, 0, k1, kd): the binding's k1 is the sqrt-stress coefficient and its
            # k2 slot carries the paper's k1 (the linear-in-sigma_F term; sigma_F =
            # sigma_hat^2). Same convention as the production simulation.py call.
            fabsim_py.phi_ode_sqrt(Phi, V, ctx["P"], ctx["F"], ctx["stretch"],
                                   config.POISSON, ctx["sigma"], k0, 0, k1, kd, ctx["dt"], ctx["n_iter"])
        else:
            stretch = ctx["stretch_factor"] * np.ones(ctx["n_iter"])
            fabsim_py.implicit_euler_sqrt(Phi, V, vel, ctx["P"], ctx["F"], ctx["clamped"], stretch,
                                          config.POISSON, ctx["sigma"], k0, 0, k1, kd,
                                          ctx["dt"], ctx["n_iter"], ode_substeps=ctx["ode_substeps"])
    except Exception:
        return np.inf

    if np.isnan(Phi).any() or np.isnan(V).any():
        return np.inf
    if not ctx["fiber_only"] and not ctx.get("steady"):
        import igl
        if np.min(igl.doublearea(V, ctx["F"])) < 0:
            return np.inf

    eta = utils.eta_from_phi(Phi)
    error = 0.0
    for eta_m, area_w in zip(ctx["eta_measured"], ctx["area_weights"]):
        mask = eta_m > 0
        if mask.sum() == 0:
            continue
        w = mask * area_w
        error += np.sum(w * np.abs(eta - eta_m)) / 0.5 / np.sum(w)
    return error / len(ctx["eta_measured"])


def build_context(args):
    spec = SAMPLES[args.geometry]
    out_dir = args.out_dir or f"output/sweep_{args.geometry}"
    os.makedirs(out_dir, exist_ok=True)

    P, F = utils.load_mesh(config.GEOMETRY[args.geometry]["mesh"])
    state_dir, V_name, Phi_name = spec["state"]
    V_init = np.load(os.path.join(state_dir, f"{V_name}.npy"))
    Phi_init = np.load(os.path.join(state_dir, f"{Phi_name}.npy"))

    import cv2
    import igl
    area_weights = np.clip(igl.doublearea(V_init, F), a_min=0, a_max=np.inf)
    # sample the measured dispersion images onto the current 72 h state (as
    # optim_parameters.py did; the cached eta*_measured.npy may be stale w.r.t.
    # the regenerated simulation states)
    eta_measured = []
    for i in spec["samples"]:
        img = cv2.imread(os.path.join(spec["eta_dir"], f"orientation{i}_dispersion.png"), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"missing dispersion image for sample {i} in {spec['eta_dir']}")
        dispersion = utils.from_8bit_rgb(img[:, :, 0], img[:, :, 1], img[:, :, 2]) * 0.5 / 256
        eta_measured.append(fabsim_py.image_data_to_mesh(V_init, F, dispersion, config.WORLD_COORDS_TO_PX))

    clamped = utils.clamped_vertices(P, config.GEOMETRY[args.geometry]["post_centers"],
                                      shift=spec["clamp_shift"])

    # sub-cycle the fiber ODE inside each mechanics substep so --dt can exceed
    # the validated fiber-ODE cap without changing the ODE discretization
    ode_substeps = max(1, int(np.ceil(args.dt / args.ode_dt))) if args.ode_dt > 0 else 1

    ctx = dict(P=P, F=F, V_init=V_init, Phi_init=Phi_init, clamped=clamped,
               eta_measured=eta_measured, area_weights=area_weights,
               stretch=1.0 / np.sqrt(spec["stretch"]),
               stretch_factor=1.0 / np.sqrt(spec["stretch"]),
               sigma=args.sigma, dt=args.dt, n_iter=args.n_iter,
               ode_substeps=ode_substeps,
               fiber_only=args.fiber_only, steady=args.steady, out_dir=out_dir)

    if args.steady:
        import fiber_steady
        ctx["Fg"] = fiber_steady.deformation_gradients(V_init, P, F, ctx["stretch"])
        ctx["steady_x0"] = fiber_steady.pack(fiber_steady.elements(Phi_init))

    return ctx


def main():
    args = parse_args()
    k0_grid, k1_grid, kd_grid = parse_grid(args.k0), parse_grid(args.k1), parse_grid(args.kd)
    combos = [(a, b, c) for a in k0_grid for b in k1_grid for c in kd_grid]
    ctx = build_context(args)

    grid_meta = {"geometry": args.geometry, "k0": k0_grid.tolist(), "k1": k1_grid.tolist(),
                 "kd": kd_grid.tolist(), "sigma": args.sigma, "dt": args.dt,
                 "n_iter": args.n_iter, "fiber_only": args.fiber_only,
                 "steady": args.steady, "n_combos": len(combos)}

    if args.merge:
        merge(args, grid_meta)
        return 0

    if args.local:
        from joblib import Parallel, delayed
        errors = Parallel(n_jobs=args.jobs, verbose=5)(
            delayed(score_candidate)(p, ctx) for p in combos)
        errors = np.asarray(errors).reshape(len(k0_grid), len(k1_grid), len(kd_grid))
        np.savez(os.path.join(ctx["out_dir"], "results_full.npz"),
                 errors=errors, **grid_meta)
        report(errors, k0_grid, k1_grid, kd_grid)
        return 0

    # SLURM array task: strided slice of the combo list
    task = args.task if args.task is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    mine = combos[task::args.ntasks]
    errors = np.array([score_candidate(p, ctx) for p in mine])
    np.savez(os.path.join(ctx["out_dir"], f"results_task{task:04d}.npz"),
             combos=np.array(mine), errors=errors, **{k: v for k, v in grid_meta.items()
                                                       if not isinstance(v, list)})
    print(f"task {task}: scored {len(mine)} candidates -> results_task{task:04d}.npz")
    return 0


def merge(args, grid_meta):
    """Concatenate per-task results into the full (n_k0, n_k1, n_kd) cube."""
    out_dir = args.out_dir or f"output/sweep_{args.geometry}"
    k0_grid, k1_grid, kd_grid = parse_grid(args.k0), parse_grid(args.k1), parse_grid(args.kd)
    errors = np.full((len(k0_grid), len(k1_grid), len(kd_grid)), np.nan)
    n = 0
    for f in sorted(glob.glob(os.path.join(out_dir, "results_task*.npz"))):
        d = np.load(f)
        for (k0, k1, kd), err in zip(d["combos"], d["errors"]):
            i = np.argmin(np.abs(k0_grid - k0))
            j = np.argmin(np.abs(k1_grid - k1))
            k = np.argmin(np.abs(kd_grid - kd))
            errors[i, j, k] = err
            n += 1
    out = args.out or os.path.join(out_dir, "results.npz")
    np.savez(out, errors=errors, k0=k0_grid, k1=k1_grid, kd=kd_grid,
             sigma=grid_meta["sigma"], n_iter=grid_meta["n_iter"],
             fiber_only=grid_meta["fiber_only"])
    report(errors, k0_grid, k1_grid, kd_grid)
    print(f"merged {n} candidates -> {out}")


def report(errors, k0_grid, k1_grid, kd_grid):
    finite = np.isfinite(errors)
    if not finite.any():
        print("all candidates failed")
        return
    print(f"grid {errors.shape}: {finite.sum()} ok, {(~finite).sum()} failed (inf)")
    idx = np.unravel_index(np.nanargmin(errors), errors.shape)
    print(f"best (k0, k1, kd) = ({k0_grid[idx[0]]:.4g}, {k1_grid[idx[1]]:.4g}, {kd_grid[idx[2]]:.4g}) "
          f"-> eta error {errors[idx]:.4f}")
    for name, grid, i in [("k0", k0_grid, idx[0]), ("k1", k1_grid, idx[1]), ("kd", kd_grid, idx[2])]:
        print(f"  best {name} = {grid[i]:.4g} (paper value for reference: see config.py)")


if __name__ == "__main__":
    raise SystemExit(main())
