# Aligned fibers: compaction-driven F-actin alignment in cell-laden gels

Finite-element model of a myoblast-laden collagen gel compacting between
rigid posts, coupled to a fiber-orientation evolution law that predicts
F-actin alignment. Companion code to the paper (PLOS Comp. Bio., in
preparation). Two mold geometries are supported: **2-post** and **3-post**.

## Layout

```
CMakeLists.txt        nanobind module fabsim_py (the FE model)
MuscleTissueModel.*   neo-Hookean matrix + anisotropic fiber energy, fiber evolution law
MuscleTissueElement.* one triangle element (energy/gradient/hessian, PSD-projected)
main.cpp              python bindings
config.py             single source of truth: geometry, compaction curve, milestones, parameters
utils.py              shared helpers (mesh loading, clamping, fiber decomposition, codecs)
simulation.py         the compaction driver (both geometries, milestone states)
sweep.py / sweep.sbatch   (k0, k1, kd) parameter sweep, SLURM-array ready
figures/              figure scripts (one command per paper figure)
meshing.py            regenerates the 2-post mesh (historical; kept for provenance)
data/                 experiment images, masks, meshes, simulation states (see below)
legacy/               dead exploratory code, kept out of the build
```

## Build

Linux, CMake >= 3.24, compiler with C++20, Python >= 3.11:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target install -j       # installs fabsim_py*.so next to the sources
```

(The solver is Eigen's SimplicialLDLT. A CHOLMOD option exists — configure with
`-DWITH_CHOLMOD=ON` — but it was tested on 2026-12-07 and **rejected**: slower
than the simplicial LDLT on this low-fill 2D system, and its sqrt-based LLT
inverted rim elements within one late-phase step where the sqrt-free LDLT is
stable. Leave it off.)

## Reproducing the paper results

All commands run from this directory with the venv's python. Figures land in
`figures/output/`; simulation states in `data/` (2-post) and `data/3 post/`.

**Quick smoke path (~10 min):** `python simulation.py --geometry 2post --hours 6`
(regenerates the 3.5 h area-matched state V_40mean + V_30) followed by
`python figures/comparison.py --timepoint 3.5h` and
`python figures/error_matrices.py --timepoint 3.5h` -- exercises the whole
pipeline (build -> simulate -> figures) without the multi-hour runs.

| result | command |
|---|---|
| 2-post milestone states (V_30, V_40mean/upper/lower, V_720, V_720mean/upper/lower, V_720truearea, V_7D) | `python simulation.py --geometry 2post` (~3-6 h: most steps run at 720 substeps; measured ~30-50 s/step late, faster early) |
| 3-post states (V_3post, V_3post_truearea) | `python simulation.py --geometry 3post` (~overnight: bigger mesh, ~70 s/step late, runs past 72 h to the true-area crossing) |
| compaction band states (uncertainty propagation, TODO S4) | `python simulation.py --geometry 2post --compaction-curve upper --clamp-phi` and `... --compaction-curve lower --clamp-phi` (2 × ~6-10 h, can run in parallel; they write to `data/band_upper/`, `data/band_lower/`; the guard is needed past ~72 h, and the lower band compacts harder) |
| compaction curve + prediction band ("uncertainty.pdf") | `python figures/compaction_curve.py` |
| error matrices (eta, theta0) at 3.5 h / 72 h / 7 D | `python figures/error_matrices.py` |
| sim-vs-experiment comparison panels | `python figures/comparison.py` |
| 72 h alignment under the compaction band (upper/mean/lower) | `python figures/uncertainty.py` |
| 3-post error matrices + comparison | `python figures/three_post.py` |
| refit the fiber modulus sigma (boundary-shape objective) | `python fit_sigma.py` |

Historical note: `V_7D`, `V_720truearea` and `V_3post_truearea` were never
committed and were regenerated with `simulation.py`; the remaining states
regenerate the committed April 2026 ones to within ~1e-5 mm per vertex.

### Numerical stability of the fiber ODE

The fiber evolution law is advanced with explicit Euler. The paper's runs
used one ODE step per mechanics substep (up to dt = 8 s), which is only
marginally stable: with the paper parameters a post-rim release kick at
t ~ 5.5 h can push tr(Phi) past the total actin fraction, and the quadratic
stress term then blows up. This is what the historical notebook worked
around by resuming from checkpoints; it is reproducible on Linux with
`python simulation.py --geometry 2post --paper-ode` (fails at step 57).

`simulation.py` therefore caps the ODE step at 0.5 s by default
(`config.ODE_DT_MAX`); the trajectory reproduces the historical April states
(1.4e-5 mm at 3 h, 4.3e-4 mm at 72 h). Past ~72 h even dt = 0.5 s is
marginally unstable -- the accumulated compaction concentrates stress at the
released rims and tr(Phi) creeps over the actin budget (0.0501 at 72 h,
0.0508 by 73.2 h, then inversion). The historical run hit the same wall: the
post-72 h milestone states were never committed. Continuations beyond 72 h
(and the band-curve runs) therefore use `--clamp-phi`, which projects tr(Phi)
back onto the actin budget after each ODE step -- a no-op wherever the ODE is
healthy. Tissue-post contact is handled by clamping post-rim vertices (the
paper's treatment); `--contact` switches to frictionless post-contact
projection (experimental, see below).

## Parameter sweep

```bash
# locally, e.g. a coarse pass:
python sweep.py --geometry 2post --k0 1e-4:1e-2:16 --k1 1e-4:1e-2:16 \
    --kd 1e-4:1e-2:16 --local --jobs 16 --fiber-only

# on a SLURM cluster (see sweep.sbatch for the array layout):
sbatch --array=0-99%20 sweep.sbatch
python sweep.py --geometry 2post --merge
```

Each candidate re-equilibrates the fiber distribution from the 72 h state at
fixed compaction (the notebook's sweep method) and is scored against the
measured 72 h dispersion fields. Unstable candidates are recorded as `inf`
(the historical grid silently recorded `0`, which made unstable candidates
look optimal). `--fiber-only` skips the mechanics solve (approximate but
~100x cheaper); the default matches the historical method.

**Fiber modulus (sigma) fitting.** `fit_sigma.py` reproduces the historical
pipeline: a fiber-free registration ramp (15 static solves, stretch 1.5 -> 2.9)
aligns the mesh to the measured image frame, the measured 72 h fiber field
(mirror-combined across the construct) is sampled onto the mesh, and sigma is
fitted by Nelder-Mead against the SDF distance of the simulated boundary to the
measured gel masks. Two honest caveats that the script prints itself:
- sigma is only weakly identified: the objective is flat (~65 um mean SDF
  distance anywhere in sigma = 60-90, vs 70 um at 30). The paper's sigma = 74.2
  sits in that flat basin (with E = 1, sigma is the fiber/matrix stiffness ratio).
- at large sigma the *static* membrane equilibrium carries ~10 inverted
  elements at the clamped post rims (the dynamics avoids this via substepping).

**Regenerated vs published error numbers.** The 72 h matrices regenerated from
the fresh states land close to the published values (between-sample baselines
match exactly: 9.0%/8.2%; sim-vs-exp η 13.9% vs 12.5% quoted, θ 8.0% vs 7.9%),
with the caveat that the paper's Methods describe an *area-matched* 72 h state
(`V_720truearea`, crossing at t ≈ 175 h on the median trajectory — regenerated
by extending the run with `--clamp-phi`). At 7 D the θ numbers reproduce
(12.1%/8.0% with the four imaged samples) but the published η (10.9%) does
not: the notebook cell behind it compared a leftover-global sim field without
tissue masking and with broken normalizations, and no surviving recipe
reproduces it — including area matching (the lower-band state at area 0.140
scores η 17.1% vs V_7D's 17.5% at 0.162: the error is insensitive to the
compaction level, so no reachable state gives 10.9%). The early (3 h) row has
the same mixed-provenance signature:
the quoted η 28.2% matches the *time-matched* V_30 (27.8%), the quoted θ 16.5%
matches the lower-band V_40lower (15.4%), while the Methods doctrine calls
for the area-matched state — the release therefore quotes the area-matched
V_40mean row: η 21.9% (between-sample 15.5%), θ 18.7% (21.4%). All clean
regenerated numbers: full audit table in the project TODO.

**Historical note on the published (k0, k1, kd):** the notebook sweep that
motivated the paper's parameter choice (cell 29) had an index-shadowing bug
(`for i in range(2, 5)` for the samples overwrote the outer `i` indexing the
k0 grid), so its error cube was corrupted: all candidates' errors accumulated
into row i=4 and the other rows stayed zero. `optim_parameters.py` inherited
a serial million-simulation loop ahead of its `Parallel` call and scored
NaN/blowup candidates as 0. The grid therefore needs a clean re-run -- which
is what `sweep.py`/`sweep.sbatch` are for; its grid defaults follow the
notebook ranges (k0, k1 in [1e-3, 1e-2], kd in [1e-4, 1e-3], 10 points each,
full mechanics re-equilibration at dt = 0.5 s for 10,000 steps).

## Data layout and provenance

- `data/<3.5hrs|72h|7D>/` and `data/3 post/`: per-sample F-actin orientation
  images (8-bit RGB-encoded dispersion and mean-angle PNGs with alpha masks),
  `mask*.png` tissue masks, and the measured-on-mesh caches
  (`eta*_measured.npy`, `theta*_measured.npy`, regenerated by the figure
  scripts on every run -- sampled onto the timepoint's simulated state, so
  they change with it; untracked, kept out of git for that reason).
- `data/area_prediction_intervals.csv`: the published compaction curve and
  95% prediction band sampled hourly (source of the area milestones in
  `config.py`). The batch means behind the fit are hardcoded in
  `figures/compaction_curve.py` (from the historical `stats.ipynb`,
  preserved in git history; the original `compaction_data.csv` was lost).
- `data/top_surface_*.obj`: the 2-post and 3-post meshes.
- `data/V_*.npy`, `data/Phi_*.npy`: milestone simulation states (also under
  `data/3 post/` for the 3-post geometry).
- **Not in git**: the raw microscope CSVs (72-234 MB each; 16x/18x tilescan
  orientation-angle and pixel-intensity exports from ImageJ). The committed
  PNGs were derived from them by the historical pipeline (mirror-combining,
  Gaussian-normalized convolution, von Mises kappa->eta conversion; see
  `legacy/` and git history for the notebook cells). `data/orientation*.png`,
  `data/intensity*.png` at the data root are full-resolution intermediates of
  that pipeline and are reproducible from the CSVs.

## Known simplifications (honest list)

- Tissue-post contact is modeled by clamping post-rim vertices (bonded rim,
  with a progressive release of the gel-facing half in the 2-post case), not
  by a contact solver. `simulation.py --contact` offers frictionless
  projection as an alternative; results differ near the posts.
- The 3-post run reuses the 2-post compaction curve, although 3-post gels
  compact less; the simulated 72 h area overshoots the measured one
  (0.24 vs 0.21), so release comparisons use the area-matched state
  (crossing at t=186.5 h). Note the 3-post eta overestimation is NOT a
  compaction-level artifact: it persists at the area-matched state
  (corrected matrices, samples 2-4: eta 25.8% vs 11.1% between-sample;
  the fixed-time 72 h state scores 24.6%, i.e. the error is insensitive
  to the state) -- the mechanism is the near-isotropic central stress
  field plus the measured-region/footprint shape mismatch. Evidence:
  tests/three_post_*.py; full story in TODO (a2c)/(a2d).
- Two different "72 h" area constants exist: the fitted curve value at 72 h
  (0.12225, the V_720mean milestone) and the measured batch mean (0.11901,
  the V_720truearea milestone). See `config.py`.
- The simulation panel figures were historically produced through polyscope
  screenshots (8-bit color round trip); `figures/comparison.py` renders them
  directly, so panels are visually equivalent but not pixel-identical.
- The fiber evolution law in the C++ is exposed as `implicit_euler_sqrt`
  with the paper's k1 passed in the `k2` slot and `k1 = 0` (historical
  naming). Note that the production law's stress term uses a slightly
  different I5 normalization than the mechanics' fiber stress (see the
  docstrings in MuscleTissueModel.h); the "linear" variant that matches the
  mechanics stress exactly is available as `phi_ode` / `implicit_euler`.
  Reconciling Eq. 4 in the paper with the code is on the paper-pass TODO.
- Total actin volume fraction phi_G + phi_F = 0.05 is hardcoded in the C++
  ODE (the paper normalizes it to 1).
