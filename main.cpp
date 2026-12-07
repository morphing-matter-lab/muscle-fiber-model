#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/string.h>

#include <chrono>
#include <cstdlib>

#ifdef FABSIM_CHOLMOD
#include <Eigen/CholmodSupport>
#endif

#include <optim/NewtonSolver.h>
#include <optim/filter_var.h>
#include <fsim/CompositeModel.h>
#include <fsim/ElasticMembrane.h>
#include <fsim/util/finite_differences.h>

#include <igl/massmatrix.h>
#include <igl/boundary_loop.h>
#include <igl/triangle/triangulate.h>

#include <iostream>
#include <numbers>

#include "distance.h"
#include "MuscleTissueModel.h"
#include "data_to_mesh.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std::numbers;

/// Total volume fraction of actin (polymerized F-actin + dissolved G-actin) in the gel.
/// Hardcoded in the fiber evolution laws: phi_G = PHI_TOTAL - tr(Phi).
// TODO: expose as a parameter if it ever needs to be fitted.
static constexpr double PHI_TOTAL = 0.05;

using StridedVecRef = Eigen::Ref<Eigen::VectorXd, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>;

/// project vertices back outside the post circles and cancel inward normal velocities.
/// `post_centers` is a n x 2 list of post centers; disabled when post_radius <= 0.
static void resolve_post_contact(StridedVecRef x, StridedVecRef v, const Eigen::MatrixXd &post_centers,
                                 double post_radius)
{
  if (post_radius <= 0 || post_centers.rows() == 0)
    return;

  const int nV = x.size() / 2;
  for (int i = 0; i < nV; ++i)
  {
    Eigen::Vector2d p = x.segment<2>(2 * i);
    for (int j = 0; j < post_centers.rows(); ++j)
    {
      Eigen::Vector2d c = post_centers.row(j).transpose();
      Eigen::Vector2d d = p - c;
      double dist = d.norm();
      if (dist < post_radius)
      {
        Eigen::Vector2d n = dist > 1e-12 ? d / dist : Eigen::Vector2d(1, 0);
        p = c + post_radius * n;
        Eigen::Vector2d vi = v.segment<2>(2 * i);
        double vn = vi.dot(n);
        if (vn < 0)
          v.segment<2>(2 * i) = vi - vn * n;
      }
    }
    x.segment<2>(2 * i) = p;
  }
}

/// Expand vertex indices into their two positional degrees of freedom.
static std::vector<int> vertex_dofs(const std::vector<int> &post_vertices)
{
  std::vector<int> fixed_idx;
  for (int k : post_vertices)
  {
    fixed_idx.push_back(2 * k);
    fixed_idx.push_back(2 * k + 1);
  }
  return fixed_idx;
}

static Eigen::SparseMatrix<double> per_dof_mass_matrix(const Eigen::MatrixXd &P, const Eigen::MatrixXi &F)
{
  using namespace Eigen;

  // mass matrix
  SparseMatrix<double> per_vertex_mass;
  igl::massmatrix(P, F, igl::MASSMATRIX_TYPE_DEFAULT, per_vertex_mass);

  // Convert the per-vertex mass matrix to a per-DOF mass matrix
  std::vector<Triplet<double>> triplets;
  for (int k = 0; k < per_vertex_mass.outerSize(); ++k)
  {
    for (SparseMatrix<double>::InnerIterator it(per_vertex_mass, k); it; ++it)
    {
      triplets.emplace_back(2 * it.row() + 0, 2 * it.col() + 0, it.value());
      triplets.emplace_back(2 * it.row() + 1, 2 * it.col() + 1, it.value());
    }
  }
  SparseMatrix<double> M(P.size(), P.size());
  M.setFromTriplets(triplets.begin(), triplets.end());
  return M;
}

/// Static equilibrium solve of the tissue under a given compaction level (used to fit the
/// stiffness parameters E and sigma against the measured boundary shape). Vertex degrees of
/// freedom listed in `post_vertices` are clamped. Returns the deformed positions in place.
void simulate_membrane(nb::DRef<Eigen::MatrixXd> V,
                        const nb::DRef<Eigen::MatrixXd> &P,
                        const nb::DRef<Eigen::MatrixXi> &F,
                        const nb::DRef<Eigen::VectorXd> &theta0,
                        const nb::DRef<Eigen::VectorXd> &eta,
                        const nb::DRef<Eigen::MatrixXd> &phi,
                        const std::vector<int> &post_vertices,
                        double stretch_factor,
                        double poisson_ratio,
                        double sigma_max)
{
  using namespace Eigen;

  std::vector<int> fixed_idx = vertex_dofs(post_vertices);

  // declare NewtonSolver object
  optim::NewtonSolver<double> solver;
  solver.options.threshold = 1e-6; // specify how small the gradient's norm has to be
  solver.options.fixed_dofs = fixed_idx;
  solver.options.display = optim::SolverDisplay::quiet;

  const double young_modulus = 1;
  if (theta0.size() != 0 && eta.size() != 0 && phi.cols() == 1)
  {
    MuscleTissueModel model(P, F, theta0, eta, phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);
    solver.solve(model, V.reshaped<RowMajor>());
    V = Map<fsim::Mat2<double>>(solver.var().data(), V.rows(), 2);
  }
  else if (phi.size() != 0 && phi.cols() == 2)
  {
    MuscleTissueModel model(P, F, phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);
    solver.solve(model, V.reshaped<RowMajor>());
    V = Map<fsim::Mat2<double>>(solver.var().data(), V.rows(), 2);
  }
  else
  {
    MuscleTissueModel model(P, F, VectorXd::Zero(F.rows()), VectorXd::Zero(F.rows()), VectorXd::Ones(F.rows()),
                            young_modulus, poisson_ratio, stretch_factor, 0.);
    solver.solve(model, V.reshaped<RowMajor>());
    V = Map<fsim::Mat2<double>>(solver.var().data(), V.rows(), 2);
  }
}

/// Jacobian determinant of the metric-corrected deformation gradient, per face.
Eigen::VectorXd J(const nb::DRef<Eigen::MatrixXd> &V,
                  const nb::DRef<Eigen::MatrixXd> &P,
                  const nb::DRef<Eigen::MatrixXi> &F,
                  double stretch_factor)
{
  using namespace Eigen;

  const double young_modulus = 1;
  const double poisson_ratio = 0.49;
  const double sigma_max = 1;
  MatrixXd Phi = MatrixXd::Zero(2 * F.rows(), 2);
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);

  VectorXd res(model._elements.size());
  for (int i = 0; i < model._elements.size(); ++i)
  {
    Matrix2d Fg = model._elements[i].deformationGradient(V.reshaped<RowMajor>(), stretch_factor);
    res(i) = Fg.determinant();
  }

  return res;
}

/// I5 invariant tr(C Phi) of the fiber tensor for the direction `orientations` (unit vectors)
/// with dispersion `eta`: tr(C Lambda) with Lambda = eta I + (1 - 2 eta) u u^T.
Eigen::VectorXd I5(const nb::DRef<Eigen::MatrixXd> &V,
                   const nb::DRef<Eigen::MatrixXd> &P,
                   const nb::DRef<Eigen::MatrixXi> &F,
                   const nb::DRef<Eigen::MatrixXd> &orientations,
                   const nb::DRef<Eigen::VectorXd> &eta,
                   double stretch_factor)
{
  using namespace Eigen;

  const double young_modulus = 1;
  const double poisson_ratio = 0.49;
  const double sigma_max = 1;
  MatrixXd Phi = MatrixXd::Zero(2 * F.rows(), 2);
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);

  VectorXd res(model._elements.size());
  for (int i = 0; i < model._elements.size(); ++i)
  {
    Matrix2d Fg = model._elements[i].deformationGradient(V.reshaped<RowMajor>(), stretch_factor);
    Matrix2d C = Fg.transpose() * Fg;
    Vector2d u = orientations.row(i);
    res(i) = eta(i) * C.trace() + (1 - 2 * eta(i)) * (Fg * u).squaredNorm();
  }

  return res;
}

/// Mean fiber directions per face, from the polar decomposition of the deformation gradient.
Eigen::MatrixXd theta0(const nb::DRef<Eigen::MatrixXd> &V,
                       const nb::DRef<Eigen::MatrixXd> &P,
                       const nb::DRef<Eigen::MatrixXi> &F,
                       double stretch_factor)
{
  using namespace Eigen;

  const double young_modulus = 1;
  const double poisson_ratio = 0.49;
  const double sigma_max = 1;
  MatrixXd Phi = MatrixXd::Zero(2 * F.rows(), 2);
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);

  return model.theta0(V.reshaped<RowMajor>());
}

/// Fiber evolution only (no mechanics): advance the fiber tensors by `n` explicit Euler steps
/// of size `dt` under the linear law (paper Eq. 4): dPhi/dt = phi_G (k0/2 I + k1 sigma_F) - kd Phi.
void phi_ode(nb::DRef<Eigen::MatrixXd> Phi,
             const nb::DRef<Eigen::MatrixXd> &V,
             const nb::DRef<Eigen::MatrixXd> &P,
             const nb::DRef<Eigen::MatrixXi> &F,
             double stretch_factor,
             double poisson_ratio,
             double sigma_max,
             double k0,
             double k1,
             double kd,
             double dt,
             int n,
             bool clamp_phi)
{
  const double young_modulus = 1;
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);
  Phi = model.phi_ODE(V.reshaped<Eigen::RowMajor>(), k0, k1, kd, dt, n, clamp_phi);
}

/// Fiber evolution only, nonlinear variant: dPhi/dt = phi_G (k0/2 I + k1 sqrt(sigma_F) + k2 sigma_F) - kd Phi.
void phi_ode_sqrt(nb::DRef<Eigen::MatrixXd> Phi,
                  const nb::DRef<Eigen::MatrixXd> &V,
                  const nb::DRef<Eigen::MatrixXd> &P,
                  const nb::DRef<Eigen::MatrixXi> &F,
                  double stretch_factor,
                  double poisson_ratio,
                  double sigma_max,
                  double k0,
                  double k1,
                  double k2,
                  double kd,
                  double dt,
                  int n,
                  bool clamp_phi)
{
  using namespace Eigen;

  const double young_modulus = 1;
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);
  Phi = model.phi_ODE_sqrt(V.reshaped<Eigen::RowMajor>(), k0, k1, k2, kd, dt, n, clamp_phi);
}

/// One call of the staggered compaction scheme over `n` substeps of size `dt`, under the
/// linear fiber evolution law (paper Eq. 4). `stretch_factors` holds one metric correction
/// 1/sqrt(s(t)) per substep. Vertices in `post_vertices` are clamped; pass `post_centers`
/// with `post_radius` > 0 to instead resolve post contact by projection. The fiber ODE is
/// advanced in `ode_substeps` explicit Euler steps of size dt/`ode_substeps` within each
/// substep (1 = paper behavior); `clamp_phi` projects tr(Phi) back to the total actin
/// fraction after each ODE step (see README "Numerical stability").
void implicit_euler(nb::DRef<Eigen::MatrixXd> Phi,
                    nb::DRef<Eigen::MatrixXd> X,
                    nb::DRef<Eigen::VectorXd> v,
                    const nb::DRef<Eigen::MatrixXd> &P,
                    const nb::DRef<Eigen::MatrixXi> &F,
                    const std::vector<int> &post_vertices,
                    const std::vector<double> stretch_factors,
                    double poisson_ratio,
                    double sigma_max,
                    double k0,
                    double k1,
                    double kd,
                    double dt,
                    int n,
                    const nb::DRef<Eigen::MatrixXd> &post_centers,
                    double post_radius,
                    int ode_substeps,
                    bool clamp_phi)
{
  using namespace Eigen;
  const double young_modulus = 1;
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factors[0], sigma_max);

  VectorXd x = X.reshaped<Eigen::RowMajor>();

  std::vector<int> fixed_idx = vertex_dofs(post_vertices);

  SparseMatrix<double> M = per_dof_mass_matrix(P, F);

  SimplicialLDLT<SparseMatrix<double>, Upper> solver;
  for (int i = 0; i < n; ++i)
  {
    model.setStretch(stretch_factors[i]);

    // Implicit Euler timestep
    SparseMatrix<double> K = model.hessian(x);
    filter_var(K, fixed_idx);

    if (i == 0)
      solver.analyzePattern(M + dt * dt * K);
    solver.factorize(M + dt * dt * K);

    if (solver.info() != Eigen::Success)
    {
      std::cout << "Solver failed.\n";
      return;
    }
    VectorXd f = -model.gradient(x);
    filter_var(f, fixed_idx);
    v = solver.solve(M * v + dt * f);
    x += v * dt;

    resolve_post_contact(x, v, post_centers, post_radius);

    Phi = model.phi_ODE(x, k0, k1, kd, dt / ode_substeps, ode_substeps, clamp_phi);
  }

  X = Map<fsim::Mat2<double>>(x.data(), X.rows(), 2);
}

/// Same staggered scheme with the nonlinear fiber evolution law
/// dPhi/dt = phi_G (k0/2 I + k1 sqrt(sigma_F) + k2 sigma_F) - kd Phi.
/// This is the variant used to generate the results of the paper (with k1 = 0).
/// `ode_substeps` and `clamp_phi` control the fiber-ODE resolution as in implicit_euler.
void implicit_euler_sqrt(nb::DRef<Eigen::MatrixXd> Phi,
                         nb::DRef<Eigen::MatrixXd> X,
                         nb::DRef<Eigen::VectorXd> v,
                         const nb::DRef<Eigen::MatrixXd> &P,
                         const nb::DRef<Eigen::MatrixXi> &F,
                         const std::vector<int> &post_vertices,
                         const std::vector<double> stretch_factors,
                         double poisson_ratio,
                         double sigma_max,
                         double k0,
                         double k1,
                         double k2,
                         double kd,
                         double dt,
                         int n,
                         const nb::DRef<Eigen::MatrixXd> &post_centers,
                         double post_radius,
                         int ode_substeps,
                         bool clamp_phi)
{
  using namespace Eigen;
  const double young_modulus = 1;
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factors[0], sigma_max);

  VectorXd x = X.reshaped<Eigen::RowMajor>();

  std::vector<int> fixed_idx = vertex_dofs(post_vertices);

  SparseMatrix<double> M = per_dof_mass_matrix(P, F);

#ifdef FABSIM_CHOLMOD
  // speed lane: CHOLMOD supernodal LLT (same math, different rounding -- must be
  // validated against the milestones before its states are trusted)
  Eigen::CholmodSupernodalLLT<SparseMatrix<double>> solver;
#else
  // release default: the committed milestone states regenerate bit-identically
  SimplicialLDLT<SparseMatrix<double>, Upper> solver;
#endif
  const char *fab_solver_name =
#ifdef FABSIM_CHOLMOD
      "cholmod-supernodal-LLT";
#else
      "eigen-simplicial-LDLT";
#endif
  SparseMatrix<double> A;  // system matrix M + dt^2 K (hoisted to time build vs factorize)

  // Coarse per-section timing for the runtime-performance work (TODO S6).
  // Enabled by the FABSIM_TIMING environment variable; zero cost otherwise.
  const bool fab_timing = std::getenv("FABSIM_TIMING") != nullptr;
  const auto fab_ms = [](std::chrono::steady_clock::duration d) {
    return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(d).count();
  };
  double t_hess = 0, t_mat = 0, t_fact = 0, t_grad = 0, t_solve = 0, t_contact = 0, t_ode = 0, t_loop = 0;
  const auto fab_t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i)
  {
    const auto s0 = std::chrono::steady_clock::now();
    model.setStretch(stretch_factors[i]);

    // Implicit Euler timestep
    SparseMatrix<double> K = model.hessian(x);
    filter_var(K, fixed_idx);

    const auto s1 = std::chrono::steady_clock::now();
    A = M + dt * dt * K;
    const auto s1a = std::chrono::steady_clock::now();
    if (i == 0)
      solver.analyzePattern(A);
    solver.factorize(A);
    const auto s2 = std::chrono::steady_clock::now();

    if (solver.info() != Eigen::Success)
    {
      std::cout << "Solver failed.\n";
      return;
    }
    VectorXd f = -model.gradient(x);
    filter_var(f, fixed_idx);
    const auto s3 = std::chrono::steady_clock::now();
    v = solver.solve(M * v + dt * f);
    x += v * dt;
    const auto s4 = std::chrono::steady_clock::now();

    resolve_post_contact(x, v, post_centers, post_radius);
    const auto s5 = std::chrono::steady_clock::now();

    Phi = model.phi_ODE_sqrt(x, k0, k1, k2, kd, dt / ode_substeps, ode_substeps, clamp_phi);
    const auto s6 = std::chrono::steady_clock::now();

    t_hess += fab_ms(s1 - s0);
    t_mat += fab_ms(s1a - s1);
    t_fact += fab_ms(s2 - s1a);
    t_grad += fab_ms(s3 - s2);
    t_solve += fab_ms(s4 - s3);
    t_contact += fab_ms(s5 - s4);
    t_ode += fab_ms(s6 - s5);
    t_loop += fab_ms(s6 - s0);
  }
  if (fab_timing)
  {
    double total = fab_ms(std::chrono::steady_clock::now() - fab_t0);
    std::cout << "[FABSIM_TIMING] substeps " << n
              << " | solver " << fab_solver_name
              << " | hessian " << t_hess << " ms (" << t_hess / n << "/substep)"
              << " | build(M+dt2K) " << t_mat << " ms (" << t_mat / n << "/substep)"
              << " | LDLT " << t_fact << " ms (" << t_fact / n << "/substep)"
              << " | gradient " << t_grad << " ms (" << t_grad / n << "/substep)"
              << " | solve " << t_solve << " ms (" << t_solve / n << "/substep)"
              << " | contact " << t_contact << " ms (" << t_contact / n << "/substep)"
              << " | phi_ODE " << t_ode << " ms (" << t_ode / n << "/substep)"
              << " | loop-sum " << t_loop << " ms (" << t_loop / n << "/substep)"
              << " | incl. overhead " << total << " ms\n";
  }

  X = Map<fsim::Mat2<double>>(x.data(), X.rows(), 2);
}

Eigen::VectorXd model_gradient(nb::DRef<Eigen::MatrixXd> V,
                               const nb::DRef<Eigen::MatrixXd> &P,
                               const nb::DRef<Eigen::MatrixXi> &F,
                               const nb::DRef<Eigen::MatrixXd> &Phi,
                               double stretch_factor,
                               double poisson_ratio,
                               double sigma_max)
{
  using namespace Eigen;
  const double young_modulus = 1;

  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);

  return model.gradient(V.reshaped<RowMajor>());
}

double model_energy(nb::DRef<Eigen::MatrixXd> V,
                    const nb::DRef<Eigen::MatrixXd> &P,
                    const nb::DRef<Eigen::MatrixXi> &F,
                    const nb::DRef<Eigen::MatrixXd> &Phi,
                    double stretch_factor,
                    double poisson_ratio,
                    double sigma_max)
{
  using namespace Eigen;
  const double young_modulus = 1;

  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);

  return model.energy(V.reshaped<RowMajor>());
}

Eigen::VectorXd model_gradient_finite_differences(nb::DRef<Eigen::MatrixXd> V,
                                                  const nb::DRef<Eigen::MatrixXd> &P,
                                                  const nb::DRef<Eigen::MatrixXi> &F,
                                                  const nb::DRef<Eigen::MatrixXd> &Phi,
                                                  double stretch_factor,
                                                  double poisson_ratio,
                                                  double sigma_max)
{
  using namespace Eigen;
  const double young_modulus = 1;

  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);

  return fsim::finite_differences([&](const VectorXd &X)
                                  { return model.energy(X); }, V.reshaped<RowMajor>());
}

Eigen::SparseMatrix<double> model_hessian(nb::DRef<Eigen::MatrixXd> V,
                                          const nb::DRef<Eigen::MatrixXd> &P,
                                          const nb::DRef<Eigen::MatrixXi> &F,
                                          const nb::DRef<Eigen::MatrixXd> &Phi,
                                          double stretch_factor,
                                          double poisson_ratio,
                                          double sigma_max)
{
  using namespace Eigen;

  const double young_modulus = 1;
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);

  SparseMatrix<double> H = model.hessian(V.reshaped<RowMajor>());
  return SparseMatrix<double>(H.selfadjointView<Upper>());
}

Eigen::SparseMatrix<double> model_hessian_finite_differences(nb::DRef<Eigen::MatrixXd> V,
                                                             const nb::DRef<Eigen::MatrixXd> &P,
                                                             const nb::DRef<Eigen::MatrixXi> &F,
                                                             const nb::DRef<Eigen::MatrixXd> &Phi,
                                                             double stretch_factor,
                                                             double poisson_ratio,
                                                             double sigma_max)
{
  using namespace Eigen;

  const double young_modulus = 1;
  MuscleTissueModel model(P, F, Phi, young_modulus, poisson_ratio, stretch_factor, sigma_max);

  SparseMatrix<double> H = fsim::finite_differences_sparse([&](const VectorXd &X)
                                                           { return model.gradient(X); },
                                                           V.reshaped<RowMajor>());
  return SparseMatrix<double>(H.selfadjointView<Upper>());
}

Eigen::VectorXd distance_finite_differences(const Eigen::MatrixXd &V, const std::vector<int> &indices,
                                            const Eigen::MatrixXd &distanceMap)
{
  using namespace Eigen;

  return fsim::finite_differences([&](const VectorXd &X)
                                  { return distance(X.reshaped<RowMajor>(V.rows(), 2), indices, distanceMap); },
                                   V.reshaped<RowMajor>());
}

NB_MODULE(fabsim_py, m)
{
  m.doc() = "Finite-element model of myoblast-laden collagen gel compaction and F-actin alignment";

  m.def("simulate_membrane", &simulate_membrane, "V"_a, "P"_a, "F"_a, "theta0"_a, "eta"_a, "phi"_a, "post_vertices"_a,
        "stretch_factor"_a, "poisson_ratio"_a, "sigma_max"_a,
        "Static equilibrium solve under a fixed compaction level (clamped post vertices).");

  m.def("implicit_euler", &implicit_euler, "Phi"_a, "X"_a, "v"_a, "P"_a, "F"_a, "post_vertices"_a, "stretch_factors"_a,
        "poisson_ratio"_a, "sigma_max"_a, "k0"_a, "k1"_a, "kd"_a, "dt"_a, "n"_a, "post_centers"_a = Eigen::MatrixXd(),
        "post_radius"_a = -1.0, "ode_substeps"_a = 1, "clamp_phi"_a = false,
        "Advance the staggered scheme by n substeps (linear fiber law, paper Eq. 4). Optionally resolves post "
        "contact by projection when post_radius > 0; see implicit_euler_sqrt for the ODE resolution options.");

  m.def("implicit_euler_sqrt", &implicit_euler_sqrt, "Phi"_a, "X"_a, "v"_a, "P"_a, "F"_a, "post_vertices"_a,
        "stretch_factors"_a, "poisson_ratio"_a, "sigma_max"_a, "k0"_a, "k1"_a, "k2"_a, "kd"_a, "dt"_a, "n"_a,
        "post_centers"_a = Eigen::MatrixXd(), "post_radius"_a = -1.0, "ode_substeps"_a = 1, "clamp_phi"_a = false,
        "Advance the staggered scheme by n substeps (nonlinear fiber law k0/2 I + k1 sqrt(sigma) + k2 sigma; the "
        "paper results were generated with k1 = 0). ode_substeps substeps the fiber ODE within each mechanics "
        "substep; clamp_phi enforces the total actin budget tr(Phi) <= 0.05 after each ODE step.");

  m.def("phi_ode", &phi_ode, "Phi"_a, "V"_a, "P"_a, "F"_a, "stretch_factor"_a, "poisson_ratio"_a, "sigma_max"_a,
        "k0"_a, "k1"_a, "kd"_a, "dt"_a, "n"_a, "clamp_phi"_a = false, "Fiber evolution only, linear law.");
  m.def("phi_ode_sqrt", &phi_ode_sqrt, "Phi"_a, "V"_a, "P"_a, "F"_a, "stretch_factor"_a, "poisson_ratio"_a,
        "sigma_max"_a, "k0"_a, "k1"_a, "k2"_a, "kd"_a, "dt"_a, "n"_a, "clamp_phi"_a = false,
        "Fiber evolution only, nonlinear law.");

  m.def("J", &J, "V"_a, "P"_a, "F"_a, "stretch_factor"_a, "Jacobian determinant per face.");
  m.def("I5", &I5, "V"_a, "P"_a, "F"_a, "orientations"_a, "eta"_a, "stretch_factor"_a, "I5 invariant per face.");
  m.def("theta0", &theta0, "V"_a, "P"_a, "F"_a, "stretch_factor"_a, "Mean fiber direction per face.");

  m.def("model_energy", &model_energy, "V"_a, "P"_a, "F"_a, "Phi"_a, "stretch_factor"_a, "poisson_ratio"_a,
        "sigma_max"_a, "Total energy of the model.");
  m.def("model_gradient", &model_gradient, "V"_a, "P"_a, "F"_a, "Phi"_a, "stretch_factor"_a, "poisson_ratio"_a,
        "sigma_max"_a, "Analytic gradient of the energy.");
  m.def("model_hessian", &model_hessian, "V"_a, "P"_a, "F"_a, "Phi"_a, "stretch_factor"_a, "poisson_ratio"_a,
        "sigma_max"_a, "Analytic hessian of the energy.");
  m.def("model_gradient_finite_differences", &model_gradient_finite_differences, "V"_a, "P"_a, "F"_a, "Phi"_a,
        "stretch_factor"_a, "poisson_ratio"_a, "sigma_max"_a, "Finite-difference gradient (for tests).");
  m.def("model_hessian_finite_differences", &model_hessian_finite_differences, "V"_a, "P"_a, "F"_a, "Phi"_a,
        "stretch_factor"_a, "poisson_ratio"_a, "sigma_max"_a, "Finite-difference hessian (for tests).");

  m.def("distance", &distance, "V"_a, "indices"_a, "distanceMap"_a,
        "Sum of the signed-distance-field values sampled at the boundary vertices (shape fitting objective).");
  m.def("distance_gradient", &distanceGrad, "V"_a, "indices"_a, "gradMapX"_a, "gradMapY"_a,
        "Analytic gradient of the distance objective.");
  m.def("distance_finite_differences", &distance_finite_differences, "V"_a, "indices"_a, "distanceMap"_a,
        "Finite-difference gradient of the distance objective (for tests).");

  m.def("image_data_to_mesh", &image_data_to_mesh, "V"_a, "F"_a, "image"_a, "world_coords_to_px"_a,
        "Average a scalar image (e.g. dispersion factor) onto the faces of the mesh.");
  m.def("orientation_data_to_mesh", &orientation_data_to_mesh, "V"_a, "F"_a, "angles"_a, "world_coords_to_px"_a,
        "Average an orientation angle image onto the faces of the mesh (result: unit vectors weighted by coherence).");

  m.def("triangulate",
        [](const nb::DRef<Eigen::MatrixXd> &P, const nb::DRef<Eigen::MatrixXi> &E, const nb::DRef<Eigen::MatrixXi> &H,
           const std::string &flags)
        {
          Eigen::MatrixXd V2; // new vertices
          Eigen::MatrixXi F2; // new faces
          igl::triangle::triangulate(P, E, H, flags, V2, F2);
          return std::make_tuple(V2, F2);
        },
        "P"_a, "E"_a, "H"_a, "flags"_a, "Triangle meshing of a planar region (wrapper around igl/triangle).");

  m.def("boundary_loops", [](const nb::DRef<Eigen::MatrixXi> &F)
        {
          std::vector<std::vector<Eigen::Index>> L;
          igl::boundary_loop(F, L);
          return L;
        },
        "F"_a, "List of boundary vertex loops of a triangle mesh.");
}
