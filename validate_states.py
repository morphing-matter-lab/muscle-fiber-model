"""Validate the regenerated production states against the committed April states.

The mean-curve runs (2-post and 3-post) were re-executed with the ODE-substep
stabilization on Linux; this script quantifies the deviation from the April 2026
states (produced on macOS with the historical 1-ODE-step scheme, which survived
by rounding luck -- see README "Numerical stability"). MUST be run before the
regenerated states are committed: it loads the April versions from git HEAD.

Usage:  python validate_states.py [--geometry 2post|3post|all]
"""

import argparse
import io
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import config

# states committed in April (regeneration must reproduce them closely)
APRIL_STATES = {
    "2post": ["V_30", "V_40mean", "V_40upper", "V_40lower", "V_720"],
    "3post": ["V_3post"],
}
# states that were never committed and must now be produced
NEW_STATES = {
    "2post": ["V_720mean", "V_720upper", "V_720lower", "V_720truearea", "V_7D"],
    "3post": ["V_3post_truearea"],
}


def git_version(rel_path):
    """File content at git HEAD (the April state, before regeneration commits)."""
    return np.load(io.BytesIO(subprocess.check_output(["git", "show", f"HEAD:{rel_path}"])))


def check_geometry(geometry):
    out_dir = config.GEOMETRY[geometry]["out_dir"]
    print(f"=== {geometry} (out_dir: {out_dir}) ===")
    for name in APRIL_STATES[geometry]:
        fresh_path = os.path.join(out_dir, f"{name}.npy")
        if not os.path.exists(fresh_path):
            print(f"  {name}: MISSING (run simulation.py --geometry {geometry})")
            continue
        rel = os.path.relpath(fresh_path).replace(os.sep, "/")
        try:
            april = git_version(rel)
        except subprocess.CalledProcessError:
            print(f"  {name}: no committed April version at {rel}")
            continue
        fresh = np.load(fresh_path)
        if fresh.shape != april.shape:
            print(f"  {name}: SHAPE MISMATCH {fresh.shape} vs {april.shape}")
            continue
        dev = np.abs(fresh - april).max()
        scale = max(np.abs(april).max(), 1e-12)
        print(f"  {name}: max|dV| = {dev:.3e} (rel {dev / scale:.2e})")
    for name in NEW_STATES[geometry]:
        path = os.path.join(out_dir, f"{name}.npy")
        if os.path.exists(path):
            V = np.load(path)
            print(f"  {name}: produced ({V.shape[0]} verts)")
        else:
            print(f"  {name}: not yet produced")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--geometry", default="all", choices=["2post", "3post", "all"])
    args = p.parse_args()
    for g in (["2post", "3post"] if args.geometry == "all" else [args.geometry]):
        check_geometry(g)
