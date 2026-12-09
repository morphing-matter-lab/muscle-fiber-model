"""Compaction simulation driver for the myoblast-laden gel (2-post and 3-post
geometries), consolidated from the fitting notebook and simulation_2posts.py.

Runs the staggered scheme: implicit-Euler mechanics (neo-Hookean matrix +
anisotropic fiber energy, reference-metric compaction) coupled to the fiber
evolution law (paper Eq. 4, called via implicit_euler_sqrt with k1 = 0, i.e.
the paper's linear law in the k2 slot -- see the C++ docstrings).

Milestone states are saved with their historical names so the figure scripts
keep working (V_40mean, V_720, V_7D, V_3post, ...).

Examples
--------
  # 2-post production run (92 h, paper parameters, robust fiber ODE):
  python simulation.py --geometry 2post

  # historical paper resolution (fiber ODE advanced once per mechanics substep;
  # unstable past ~5.5 h on Linux, see config.ODE_DT_MAX):
  python simulation.py --geometry 2post --paper-ode

  # 3-post run (stops at the measured 72 h gel area):
  python simulation.py --geometry 3post

  # band-curve runs (uncertainty propagation; the actin-budget guard is
  # needed because the post-72 h stress concentration makes the fiber ODE
  # marginally unstable even at dt = 0.5 s -- see the stability notes):
  python simulation.py --geometry 2post --compaction-curve upper --clamp-phi

  # parameter override for the sweep:
  python simulation.py --geometry 2post --k0 4e-3 --k1 6e-3 --kd 2e-4 \
      --out-dir output/sweep/k0_4e-3
"""

import argparse
import json
import os
import subprocess
import time

import igl
import numpy as np

import config
import fabsim_py
import utils


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", choices=["2post", "3post"], default="2post")
    p.add_argument("--sigma", type=float, default=config.SIGMA, help="fiber modulus")
    p.add_argument("--k0", type=float, default=config.K0, help="isotropic polymerization rate")
    p.add_argument("--k1", type=float, default=config.K1, help="stress-aligned polymerization rate")
    p.add_argument("--kd", type=float, default=config.KD, help="de-polymerization rate")
    p.add_argument("--poisson", type=float, default=config.POISSON)
    p.add_argument("--hours", type=float, default=None, help="simulation horizon (default per geometry)")
    p.add_argument("--compaction-curve", choices=["mean", "upper", "lower"], default="mean",
                   help="drive the compaction with the fitted band curves (upper/lower population "
                        "spread) instead of the mean curve; band runs save fixed-time states "
                        "(3.5 h, 72 h) for the uncertainty figure")
    p.add_argument("--ode-dt", type=float, default=config.ODE_DT_MAX,
                   help="cap on the fiber-ODE step in seconds (0 = paper ODE)")
    p.add_argument("--substep-cap", type=int, default=None,
                   help="cap on the mechanics substep count from the geometry's substep "
                        "schedule (the fiber ODE keeps its --ode-dt cap via its own "
                        "sub-cycling). Experimental accuracy/performance knob: the "
                        "one-shot-linearized implicit Euler is what the validated "
                        "schedule was tuned for -- validate against milestones before "
                        "trusting states produced with a cap.")
    p.add_argument("--paper-ode", action="store_true",
                   help="advance the fiber ODE once per mechanics substep (historical behavior)")
    p.add_argument("--clamp-phi", action="store_true",
                   help="project tr(Phi) back to the total actin fraction after each ODE step")
    p.add_argument("--contact", action="store_true",
                   help="replace rim clamping by frictionless post-contact projection (experimental)")
    p.add_argument("--out-dir", default=None, help="output directory (default per geometry)")
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--resume", default=None, help="resume from a checkpoint .npz written by this script")
    p.add_argument("--preview", action="store_true", help="live polyscope preview (needs a display)")
    return p.parse_args()


def clamp_shift_for_step(step, geo):
    """Band parameter of the rim clamp for `step`, replicating the historical
    ramp: the set in effect at step s > 0 is recomputed at the end of step s-1
    as  initial - slope*(s-1), reaching `final` at step `ramp_steps`."""
    initial, final, ramp = geo["clamp_shift_initial"], geo["clamp_shift_final"], geo["clamp_ramp_steps"]
    if step == 0 or ramp == 0 or initial == final:
        return initial
    slope = (initial - final) / (ramp - 1)
    return max(final, initial - slope * (step - 1))


def main():
    args = parse_args()
    # capture the code state at launch (the run may outlive later commits;
    # the metadata must record the code that actually executed)
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        git_rev = "unknown"
    geo = config.GEOMETRY[args.geometry]
    if args.out_dir:
        out_dir = args.out_dir
    elif args.compaction_curve != "mean":
        # band runs get their own out-dir so two of them can run in parallel
        # without clobbering each other's checkpoint/metadata files
        out_dir = os.path.join(geo["out_dir"], f"band_{args.compaction_curve}")
    else:
        out_dir = geo["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    hours = args.hours if args.hours is not None else (72 if args.compaction_curve != "mean" else geo["hours"])
    n_steps = int(10 * hours)
    ode_dt_max = 0.0 if args.paper_ode else args.ode_dt

    P, F = utils.load_mesh(geo["mesh"])
    post_centers = np.array(geo["post_centers"], dtype=np.float64)

    V = P.copy()
    Phi = np.zeros((2 * F.shape[0], 2))
    vel = np.zeros(P.shape[0] * 2)
    start_step = 0

    if args.resume:
        ck = np.load(args.resume)
        V, Phi, vel, start_step = ck["V"], ck["Phi"], ck["vel"], int(ck["step"]) + 1
        print(f"resuming from {args.resume} at step {start_step}")

    ps_mesh = None
    if args.preview:
        import polyscope as ps
        ps.init()
        ps.set_navigation_style("planar")
        ps.set_view_projection_mode("orthographic")
        ps.set_SSAA_factor(3)
        ps_mesh = ps.register_surface_mesh("Simulation mesh", P, F, smooth_shade=True,
                                           color=(42 / 255, 53 / 255, 213 / 255), edge_width=0, material="flat")

    if args.contact:
        clamped = np.array([], dtype=int)
        post_centers_arg, post_radius_arg = post_centers, config.POST_RADIUS - 1e-6
    else:
        clamped = utils.clamped_vertices(P, geo["post_centers"], shift=clamp_shift_for_step(start_step, geo))
        post_centers_arg, post_radius_arg = np.zeros((0, 2)), -1.0

    if args.compaction_curve != "mean":
        # band-curve runs (uncertainty propagation): no area-crossing
        # milestones; save the fixed experimental timepoints instead
        milestones = None
        fixed_saves = {34: f"V_band_{args.compaction_curve}_3h5",
                       719: f"V_band_{args.compaction_curve}_72h"}
        names = {}
    elif args.geometry == "2post":
        milestones = utils.Milestones({
            "40upper": config.AREA_MEAN_35H + config.AREA_HALF_35H,
            "40mean": config.AREA_MEAN_35H,
            "40lower": config.AREA_MEAN_35H - config.AREA_HALF_35H,
            "720upper": config.AREA_72H_CURVE + config.AREA_HALF_72H,
            "720mean": config.AREA_72H_CURVE,
            "720lower": config.AREA_72H_CURVE - config.AREA_HALF_72H,
            "720truearea": config.AREA_72H_MEASURED,
            "7D": config.AREA_MEAN_7D,
        })
        names = {"40upper": "V_40upper", "40mean": "V_40mean", "40lower": "V_40lower",
                 "720upper": "V_720upper", "720mean": "V_720mean", "720lower": "V_720lower",
                 "720truearea": "V_720truearea"}
    else:
        milestones = None  # 3-post milestones are a fixed step + an absolute-area stop
        names = {}
    if milestones is None and args.compaction_curve == "mean":
        fixed_saves = {}  # mean runs use the geometry branches below

    if milestones is not None and args.resume:
        # a resumed run starts past some milestones: consider them already crossed
        resume_ratio = utils.area_ratio(V, P, F)
        for key, threshold in milestones.thresholds.items():
            if key == "7D":
                if config.compaction_curve((start_step + 1) / 10) < threshold:
                    milestones.done[key] = True
            elif resume_ratio < threshold:
                milestones.done[key] = True

    # historical convention: V_x.npy + Phi_x.npy (the fiber file strips the leading V_)
    def save_state(name):
        np.save(os.path.join(out_dir, f"{name}.npy"), V)
        phi_name = f"Phi_{name[2:]}" if name.startswith("V_") else f"Phi_{name}"
        np.save(os.path.join(out_dir, f"{phi_name}.npy"), Phi)

    t_wall = time.time()
    print(f"{args.geometry}: {P.shape[0]} vertices, {F.shape[0]} faces | "
          f"sigma={args.sigma} k0={args.k0} k1={args.k1} kd={args.kd} | "
          f"ode_dt<={ode_dt_max or 'dt (paper)'}s | hours={hours} | out={out_dir}")

    last_step = start_step - 1  # the loop can break early at an area milestone
    for i in range(start_step, n_steps):
        last_step = i
        n_substeps = utils.substeps_for_step(geo["substep_schedule"], i)
        if args.substep_cap:
            n_substeps = min(n_substeps, args.substep_cap)
        dt = 360.0 / n_substeps
        ode_substeps = max(1, int(np.ceil(dt / ode_dt_max))) if ode_dt_max > 0 else 1

        t = (i + np.linspace(0, 1, n_substeps, endpoint=False)) / 10  # hours
        if args.compaction_curve == "mean":
            stretch = config.stretch_factor(t)
        else:
            stretch = config.stretch_factor_band(args.compaction_curve, t)

        fabsim_py.implicit_euler_sqrt(Phi, V, vel, P, F, clamped, stretch, args.poisson, args.sigma,
                                      args.k0, 0, args.k1, args.kd, dt, n_substeps,
                                      post_centers_arg, post_radius_arg, ode_substeps, args.clamp_phi)

        A = igl.doublearea(V, F)
        if np.isnan(V).any() or np.min(A) < 0:
            print(f"ABORT at step {i} (t = {i / 10:.1f} h): "
                  f"{'NaN' if np.isnan(V).any() else f'inverted triangle {np.min(A):.2e}'}")
            np.savez(os.path.join(out_dir, "failed_state.npz"), V=V, Phi=Phi, vel=vel, step=i)
            return 1

        if i % 10 == 0 or i == n_steps - 1:
            ratio = np.sum(A) / np.sum(igl.doublearea(P, F))
            phi_p = Phi[0::2, 0] + Phi[1::2, 1]
            print(f"step {i:4d}  t={i / 10:5.1f}h  area={ratio:.6f}  "
                  f"phi_p=[{phi_p.min():.4f},{phi_p.max():.4f}]  "
                  f"({(time.time() - t_wall) / max(1, i - start_step + 1):.2f} s/step)", flush=True)

        # ramp the rim clamp (recomputed at the end of each step, as in the notebook)
        if not args.contact and i < geo["clamp_ramp_steps"]:
            clamped = utils.clamped_vertices(P, geo["post_centers"],
                                              shift=clamp_shift_for_step(i + 1, geo))

        if args.compaction_curve != "mean":
            if i in fixed_saves:
                ratio = np.sum(A) / np.sum(igl.doublearea(P, F))
                save_state(fixed_saves[i])
                print(f"  fixed-time state {fixed_saves[i]}: area ratio {ratio:.6f}")
        elif args.geometry == "2post":
            ratio = np.sum(A) / np.sum(igl.doublearea(P, F))
            for key, name in names.items():
                if milestones.hit(key, ratio):
                    save_state(name)
                    print(f"  milestone {name}: area ratio {ratio:.6f}")
            if i == 30:
                save_state("V_30")
            if i == 719:
                save_state("V_720")
            if milestones.hit("7D", config.compaction_curve((i + 1) / 10)):
                save_state("V_7D")
                print("  milestone V_7D")
        else:
            if i == 719:
                save_state("V_3post")
                print("  milestone V_3post (72 h)")
            if np.sum(A) / 2 < config.AREA_72H_3POST_MM2:
                save_state("V_3post_truearea")
                print(f"  milestone V_3post_truearea: area {np.sum(A) / 2:.4f} mm^2")
                break

        if args.checkpoint_every and (i - start_step) % args.checkpoint_every == 0:
            np.savez(os.path.join(out_dir, "checkpoint.npz"), V=V, Phi=Phi, vel=vel, step=i)

        if ps_mesh is not None:
            ps_mesh.update_vertex_positions(V)
            eta = utils.eta_from_phi(Phi)
            ps_mesh.add_scalar_quantity("eta", eta, defined_on="faces", vminmax=(0, 0.5),
                                        enabled=True, cmap="turbo")
            ps.screenshot()

    # final state + provenance. last_step, not n_steps - 1: the loop can break
    # early at an absolute-area milestone (the 3-post truearea stop), and the
    # 2026-12-09 3-post extension showed why the label must be truthful -- it
    # recorded its ~186.6 h break state as step 1999 (t=200 h), which would
    # have mis-dated any resume from that file by ~13 h.
    np.savez(os.path.join(out_dir, "final_state.npz"), V=V, Phi=Phi, vel=vel, step=last_step)
    with open(os.path.join(out_dir, "run_metadata.json"), "w") as f:
        json.dump({"geometry": args.geometry, "sigma": args.sigma, "k0": args.k0, "k1": args.k1,
                   "kd": args.kd, "poisson": args.poisson, "hours": hours, "ode_dt_max": ode_dt_max,
                   "clamp_phi": args.clamp_phi, "contact": args.contact,
                   "compaction_curve": args.compaction_curve,
                   "resumed_from": args.resume, "resumed_at_step": start_step - 1 if args.resume else None,
                   "final_step": last_step, "stopped_early": bool(last_step < n_steps - 1),
                   "git": git_rev, "mesh": geo["mesh"]}, f, indent=2)
    print(f"done in {(time.time() - t_wall) / 60:.1f} min -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
