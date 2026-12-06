// MuscleTissueModel.h
//
// Author: David Jourdan (david.jourdan@berkeley.edu)
// Created: 10/30/21

#pragma once

#include "fsim/ElementBase.h"
#include "fsim/util/typedefs.h"
#include "fsim/ModelBase.h"
#include "MuscleTissueElement.h"

/// 2D membrane model of a compacting cell-laden gel: neo-Hookean isotropic matrix +
/// anisotropic fiber component stored as a per-face fiber tensor Phi.
/// Compaction is modeled through the updated reference metric bar g = s(t) I
/// (see paper, "Model of compaction"), passed here as `stretch` = 1/sqrt(s(t)).
class MuscleTissueModel
{
public:
  /**
   * constructor for MuscleTissueModel
   * @param V  nV by 2 list of vertex positions (initial position in the 2D plane)
   * @param F  nF by 3 list of face indices
   * @param Phi  2*nF by 2 matrix stacking the 2x2 fiber tensors (one per face)
   * @param young_modulus  Young's modulus of the isotropic matrix
   * @param poisson_ratio  Poisson's ratio of the isotropic matrix
   * @param stretch  reference-metric correction 1/sqrt(s(t)) applied to the deformation gradient
   * @param sigma  fiber modulus (mu_F in the paper)
   */
  MuscleTissueModel(const Eigen::Ref<const fsim::Mat2<double>> V,
                    const Eigen::Ref<const fsim::Mat3<int>> F,
                    const Eigen::Ref<const Eigen::MatrixXd> Phi,
                    double young_modulus,
                    double poisson_ratio,
                    double stretch,
                    double sigma);

  /**
   * Same model, built from the von Mises parametrization of the fiber distribution instead of
   * the fiber tensor itself: mean angle, dispersion factor eta, and polymerized volume fraction.
   * @param theta0  nF vector of mean fiber angles
   * @param eta  nF vector of fiber dispersion factors (0 = fully anisotropic, 0.5 = isotropic)
   * @param phi  nF vector of polymerized fiber volume fractions
   */
  MuscleTissueModel(const Eigen::Ref<const fsim::Mat2<double>> V,
                    const Eigen::Ref<const fsim::Mat3<int>> F,
                    const Eigen::Ref<const Eigen::VectorXd> theta0,
                    const Eigen::Ref<const Eigen::VectorXd> eta,
                    const Eigen::Ref<const Eigen::VectorXd> phi,
                    double young_modulus,
                    double poisson_ratio,
                    double stretch,
                    double sigma);
  /**
   * energy function of this material model   f : \R^n -> \R
   * @param X  a flat vector stacking all degrees of freedom
   * @return  the energy of this model evaluated at X
   */
  double energy(const Eigen::Ref<const Eigen::VectorXd> X) const;
  /**
   * gradient of the energy  \nabla f : \R^n -> \R^n
   * @param X  a flat vector stacking all degrees of freedom
   * @param Y  gradient (or sum of gradients) vector in which we will add the gradient of energy evaluated at X
   * @return Y
   */
  Eigen::VectorXd gradient(const Eigen::Ref<const Eigen::VectorXd> X) const;
  void gradient(const Eigen::Ref<const Eigen::VectorXd> X, Eigen::Ref<Eigen::VectorXd> Y) const;
  /**
   * hessian of the energy  \nabla^2 f : \R^n -> \R^{n \times n}
   * @param X  a flat vector stacking all degrees of freedom
   * @return  hessian of the energy stored in a sparse matrix representation
   */
  Eigen::SparseMatrix<double> hessian(const Eigen::Ref<const Eigen::VectorXd> X) const;

  /**
   * (row, column, value) triplets used to build the sparse hessian matrix
   * @param X  a flat vector stacking all degrees of freedom
   * @return  all the triplets needed to build the hessian
   */
  std::vector<Eigen::Triplet<double>> hessianTriplets(const Eigen::Ref<const Eigen::VectorXd> X) const;

  /// I5 invariant of the fiber tensor: tr(C Phi) for each face
  Eigen::VectorXd I5(const Eigen::Ref<const Eigen::VectorXd> X) const;

  /**
   * Fiber evolution law (paper Eq. 4), explicit Euler over `n` substeps of size `dt`:
   *   dPhi/dt = phi_G (k0/2 I + k1 sigma_F) - kd Phi
   * where phi_G = phi_total - tr(Phi) is the dissolved G-actin volume fraction.
   * The stress factor (1 - sqrt(tr(Phi)/tr(C Phi))) matches the fiber stress of the
   * mechanics (MuscleTissueElement::stress). NOTE: the paper's published results were
   * produced by phi_ODE_sqrt with k1 = 0 (see below); this linear form is kept for
   * the comparison in the model section.
   * With `clamp_phi`, tr(Phi) is projected back to phi_total after each substep (the
   * total actin budget cannot be exceeded); use for runs that would otherwise blow up
   * at large dt, see README "Numerical stability".
   */
  Eigen::MatrixXd phi_ODE(const Eigen::Ref<const Eigen::VectorXd> X, double k0, double k1, double kd, double dt, int n,
                          bool clamp_phi = false);

  /**
   * Fiber evolution law used to generate the published results of the paper
   * (called with k1 = 0 and the paper's k1 in the k2 slot):
   *   dPhi/dt = phi_G (k0/2 I + k1 sqrt(sigma_F) + k2 sigma_F_normalized) - kd Phi
   * where sigma_F_normalized = sigma (1 - tr(Phi)/sqrt(tr(C Phi))) F Phi F^T differs from
   * the mechanics' fiber stress by the I5 normalization. The matrix square root exists so
   * that the k1 * sqrt(sigma_F) term can be explored (nonlinear variant tried in
   * March 2026 and dropped); with k1 = 0 the sqrt(sigma_F)^2 term reduces algebraically
   * to sigma_F_normalized, leaving a linear-in-stress law.
   */
  Eigen::MatrixXd phi_ODE_sqrt(const Eigen::Ref<const Eigen::VectorXd> X, double k0, double k1, double k2, double kd,
                               double dt, int n, bool clamp_phi = false);

  /// Mean fiber direction for each face, computed from the polar decomposition of the
  /// metric-corrected deformation gradient
  Eigen::MatrixXd theta0(const Eigen::Ref<const Eigen::VectorXd> X) const;

  void setStretch(double stretch)
  {
    _stretch = stretch;
  }

  void setPoissonRatio(double poisson_ratio)
  {
    _nu = poisson_ratio;
    _lambda = _E * _nu / (1 - std::pow(_nu, 2));
    _mu = 0.5 * _E / (1 + _nu);
  }

  void setYoungModulus(double young_modulus)
  {
    _E = young_modulus;
    _lambda = _E * _nu / (1 - std::pow(_nu, 2));
    _mu = 0.5 * _E / (1 + _nu);
  }

  double _stretch;
  int nV;
  double _E;
  double _nu;
  double _lambda;
  double _mu;
  double _sigma;
  std::vector<MuscleTissueElement> _elements;
};
