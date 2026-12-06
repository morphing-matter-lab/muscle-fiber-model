"""Central configuration for the aligned-fibers model.

Single source of truth for all constants: geometry, the fitted compaction
curve, measured area milestones, and the paper's material parameters.
Every script imports from here; do not redefine these values elsewhere.

Units: lengths in mm, times in hours (simulations internally use seconds:
one outer step = 0.1 h = 360 s).
"""

import numpy as np

# ---------------------------------------------------------------- units ----
# 1 world unit (mm) in image pixels, at the imaging resolution shared by all
# orientation/dispersion/mask images (16x objective, 16x/18x tile scans)
WORLD_COORDS_TO_PX = 1287.2

# ------------------------------------------------------- compaction curve ---
# Population compaction curve fitted to the 2-post batch areas
# (stats.ipynb, weighted power-law fit):
#     normalized area  s(t) = A * (t0 + t)^(-B)      [t in hours]
# with t0 chosen so that s(0) = 1. This is the "model of compaction" input of
# the simulation (paper, Model of compaction): it prescribes the reference-metric
# contraction; the mechanics are driven through stretch = 1/sqrt(s(t)).
A_CURVE = 1.309
B_CURVE = 0.5515
T0_CURVE = (1 / A_CURVE) ** (-1 / B_CURVE)  # = 1.6294..., so that s(0) = 1


def compaction_curve(t_hours):
    """Normalized gel area s(t) of the fitted population curve (t in hours)."""
    return A_CURVE * (T0_CURVE + np.asarray(t_hours, dtype=float)) ** (-B_CURVE)


def stretch_factor(t_hours):
    """Reference-metric correction 1/sqrt(s(t)) fed to the FE model."""
    return 1.0 / np.sqrt(compaction_curve(t_hours))


# Band curves for the uncertainty-propagation simulations (TODO §4): the
# population spread of the compaction data is fitted by the same 2-parameter
# power law with s(0) = 1 (t0 = (1/a)^(-1/b)), i.e. variability is modeled as a
# slower/faster compaction *rate*. Fitted to the envelope columns of
# data/area_prediction_intervals.csv (center ± half-width, t in [2, 72] h).
# This replaces the historical artificial stretch-ramp used to produce the
# band states (the notebook's linspace(1/sqrt(0.12225), 1/sqrt(0.0824), 1000)),
# per VWW 11/18: simulate the band *curves*, don't walk the median curve.
A_CURVE_UPPER = 3.202736   # fit of center + half-width: s_u(35h) = 0.246, s_u(72h) = 0.157
B_CURVE_UPPER = 0.693651
A_CURVE_LOWER = 0.671153   # fit of center - half-width: s_l(35h) = 0.109, s_l(72h) = 0.076
B_CURVE_LOWER = 0.508575

BAND_CURVES = {
    "upper": (A_CURVE_UPPER, B_CURVE_UPPER),
    "lower": (A_CURVE_LOWER, B_CURVE_LOWER),
}


def compaction_curve_band(which, t_hours):
    """Band population curve s_upper / s_lower (rate-scaled power laws)."""
    a, b = BAND_CURVES[which]
    t0 = (1 / a) ** (-1 / b)
    return a * (t0 + np.asarray(t_hours, dtype=float)) ** (-b)


def stretch_factor_band(which, t_hours):
    return 1.0 / np.sqrt(compaction_curve_band(which, t_hours))


# ------------------------------------------------------------ milestones ---
# Measured batch statistics (source: data/area_prediction_intervals.csv and the
# sample-batch analysis in stats.ipynb). Milestone states are saved when the
# simulation's area ratio crosses these values, so that simulated and
# experimental gels are compared at equal *measured* compaction.
#
# NOTE the two different "72 h" constants:
#   - AREA_72H_CURVE    0.122252901 = the fitted *curve* value at t = 72 h
#   - AREA_72H_MEASURED 0.119010192 = mean measured area of the fixed/stained
#     72 h samples (row `72` of the CSV). The curve keeps compacting past 72 h,
#     so the area-matched state is reached slightly later (~77 h).
AREA_MEAN_35H = 0.50294354      # 3.5 h batch mean
AREA_HALF_35H = 0.163670393     # 3.5 h batch prediction-interval half width
AREA_72H_CURVE = 0.122252901    # curve value at 72 h ("720 mean")
AREA_HALF_72H = 0.039861971     # 72 h prediction-interval half width
AREA_72H_MEASURED = 0.119010192  # 72 h batch mean (area_prediction_intervals.csv)
AREA_MEAN_7D = 0.107210182       # 7-day batch mean

# 3-post geometry: measured total gel area (mm^2) at the 72 h timepoint.
# The 3-post rest area is 55.0111 mm^2, so this is an area ratio of 0.210348.
AREA_72H_3POST_MM2 = 11.5715

# ------------------------------------------------------- model parameters ---
# Paper values (fitted): fiber evolution law  dPhi/dt = phi_G (k0/2 I + k1 sigma_F) - kd Phi
SIGMA = 74.2     # fiber modulus (mu_F)
POISSON = 0.49   # Poisson ratio of the isotropic matrix (near-incompressible)
K0 = 8e-3        # isotropic polymerization rate
K1 = 8e-3        # stress-aligned polymerization rate ("k1" in the paper)
KD = 1e-4        # de-polymerization rate
PHI_TOTAL = 0.05  # total actin volume fraction (phi_G + phi_F), hardcoded in the C++ ODE

# ------------------------------------------------------------- geometry ----
POST_RADIUS = 0.75  # mm

GEOMETRY = {
    "2post": {
        "mesh": "data/top_surface_ultrahighres_deflect.obj",
        "post_centers": [(2.2, 0.0), (-2.2, 0.0)],
        # Post rims are clamped to their initial positions (the gel is bonded to
        # the posts). The gel-facing half of each rim is progressively released:
        # the band parameter is ramped 0.8 -> 0.4 over the first 41 outer steps.
        # See simulation.py and the paper's discussion of the boundary treatment.
        "clamp_shift_initial": 0.8,
        "clamp_shift_final": 0.4,
        "clamp_ramp_steps": 41,
        # Substep schedule as executed for the paper (escalating resolution):
        # outer steps are 0.1 h; below, (until_step, substeps_per_outer_step)
        "substep_schedule": [(60, 45), (120, 90), (190, 180), (320, 360), (None, 720)],
        "out_dir": "data",
        "hours": 92,  # default horizon: covers the 7D milestone (~92 h)
    },
    "3post": {
        "mesh": "data/top_surface_3posts_ultrahighres.obj",
        "post_centers": [(2.275, 2.627 / 2), (-2.275, 2.627 / 2), (0.0, -2.627)],
        # Far (outward) half of each rim clamped, constant (shift = 0).
        "clamp_shift_initial": 0.0,
        "clamp_shift_final": 0.0,
        "clamp_ramp_steps": 0,
        # Effective schedule as executed on the 3-post branch. (The notebook had
        # `if i < 190` where an `elif` was intended, so the 45/90 branches were
        # dead code; we keep the *effective* behavior.)
        "substep_schedule": [(190, 180), (370, 360), (None, 720)],
        "out_dir": "data/3 post",
        "hours": 100,  # run until the true-area milestone (area < 11.5715 mm^2)
    },
}

# Numerical stability: cap on the explicit fiber-ODE step (seconds). The
# paper's runs advanced the fiber ODE with the full mechanics dt (up to 8 s),
# which is only marginally stable: with the paper parameters a rim-release
# kick at t ~ 5.5 h makes tr(Phi) overshoot phi_total and the quadratic
# stress term blows up (NaN on Linux at step 57; the historical macOS runs
# survived by rounding luck). Capping the ODE step at 0.5 s fixes that and
# reproduces the April states (max vertex deviation 1.4e-5 mm at the 3 h
# checkpoint, 4.3e-4 mm at 72 h).
# PAST ~72 h even dt = 0.5 s is marginally unstable: the accumulated
# compaction concentrates stress at the released post rims, tr(Phi) creeps
# above the actin budget (observed: 0.0501 at t = 72 h, 0.0508 by 73.2 h) and
# the same runaway follows. The historical run hit the same wall -- it never
# produced the post-72 h milestone states. simulation.py therefore enables
# --clamp-phi (project tr(Phi) back onto the actin budget after each ODE
# step; a no-op wherever the ODE is healthy) for continuations beyond 72 h.
# Use --paper-ode to restore the historical 1-step-per-substep behavior.
ODE_DT_MAX = 0.5
