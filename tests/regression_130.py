"""130-step regression for fabsim_py builds (runtime work, TODO S6).

Runs the first 130 steps (13 h) of the 2-post median simulation with the
fabsim_py build under test and compares the final state against the committed
reference tests/data/reg130_ref.npz (generated with the production build).
The production solver is bit-deterministic run-to-run (two independent runs
agreed with max|dV| = max|dPhi| = 0.0), so:

  - a build that changes no floating-point math (timers, control-flow or
    build-system refactors) must reproduce the reference EXACTLY, at the
    default tolerance 0;
  - a build that changes only summation order should stay within a small
    fraction of the milestone agreement bar (~5e-4 mm) -- and regenerate the
    reference in the same commit as the accepted numerics change.

Test a sandbox build (leaving the installed code/fabsim_py.so untouched) with
--fabsim-dir: the run then resolves the module from that directory via
script-dir-first import (see the generated driver).

Usage:
  python tests/regression_130.py                     # test the installed module
  python tests/regression_130.py --fabsim-dir DIR    # test a sandbox build
  python tests/regression_130.py --tolerance 5e-6    # allow rounding-level drift
"""
import argparse
import os
import subprocess
import sys
import tempfile
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)

p = argparse.ArgumentParser()
p.add_argument("--tolerance", type=float, default=0.0, help="max accepted max|dV|, max|dPhi| (mm)")
p.add_argument("--threads", type=int, default=4, help="OMP_NUM_THREADS for the run")
p.add_argument("--hours", type=float, default=13.0, help="horizon; 13 h = the 130-step reference")
p.add_argument("--fabsim-dir", default=None,
               help="directory holding a sandbox fabsim_py*.so to test instead of the installed one")
args = p.parse_args()

scratch_root = "/tmp/opencode" if os.path.isdir("/tmp/opencode") else None
tmp = tempfile.mkdtemp(prefix="reg130_", dir=scratch_root)
driver = None

if args.fabsim_dir:
    fabsim_dir = os.path.abspath(os.path.expanduser(args.fabsim_dir))
    if not [f for f in os.listdir(fabsim_dir) if f.startswith("fabsim_py") and f.endswith(".so")]:
        sys.exit(f"no fabsim_py*.so found in {fabsim_dir}")
    driver = os.path.join(fabsim_dir, "_reg130_driver.py")
    with open(driver, "w") as f:
        f.write(textwrap.dedent(f"""\
            import os
            import sys

            sys.path.append({CODE!r})
            os.chdir({CODE!r})
            sys.argv = ["simulation.py", "--geometry", "2post",
                        "--hours", {str(args.hours)!r}, "--out-dir", {tmp!r}]
            import fabsim_py

            here = os.path.dirname(os.path.abspath(fabsim_py.__file__))
            print("regression_130: testing", fabsim_py.__file__)
            assert here == {fabsim_dir!r}, f"sandbox import failed: {{here}}"

            import simulation
            raise SystemExit(simulation.main())
            """))
    cmd = [sys.executable, driver]
else:
    cmd = [sys.executable, os.path.join(CODE, "simulation.py"), "--geometry", "2post",
           "--hours", str(args.hours), "--out-dir", tmp]

env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
print("regression_130: run dir", tmp)
print("regression_130: running", " ".join(cmd))
try:
    subprocess.run(cmd, check=True, env=env, cwd=CODE)
finally:
    if driver is not None and os.path.exists(driver):
        os.remove(driver)

got = np.load(os.path.join(tmp, "final_state.npz"))
ref = np.load(os.path.join(HERE, "data", "reg130_ref.npz"))
assert int(ref["step"]) == int(got["step"]), (int(ref["step"]), int(got["step"]))

dV = float(np.abs(ref["V"] - got["V"]).max())
dPhi = float(np.abs(ref["Phi"] - got["Phi"]).max())
print(f"regression_130: step {int(got['step'])}  max|dV| = {dV:.3e} mm  max|dPhi| = {dPhi:.3e}"
      f"  (tolerance {args.tolerance:.1e})")
ok = dV <= args.tolerance and dPhi <= args.tolerance
print("regression_130: PASS" if ok else "regression_130: FAIL")
sys.exit(0 if ok else 1)
