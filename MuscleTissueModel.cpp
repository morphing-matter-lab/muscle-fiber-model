// MuscleTissueModel.cpp
//
// Author: David Jourdan (david.jourdan@inria.fr)
// Created: 10/30/21

#include "MuscleTissueModel.h"

#include <cmath>
#include <fsim/util/geometry.h>
#include <TinyAD/Utils/HessianProjection.hh>

using namespace fsim;

MuscleTissueModel::MuscleTissueModel(const Eigen::Ref<const fsim::Mat2<double>> V,
                                     const Eigen::Ref<const fsim::Mat3<int>> F,
                                     const Eigen::Ref<const Eigen::MatrixXd> Phi,
                                     double young_modulus,
                                     double poisson_ratio,
                                     double stretch,
                                     double sigma)
    : _E(young_modulus), _nu(poisson_ratio), _stretch(stretch), nV(V.rows()), _sigma(sigma)
{
  assert(Phi.rows() == 2 * F.rows());
  _lambda = _E * _nu / (1 - std::pow(_nu, 2));
  _mu = 0.5 * _E / (1 + _nu);

  _elements.reserve(F.rows());
  for (int i = 0; i < F.rows(); ++i)
    _elements.emplace_back(V, F.row(i), Phi.block<2, 2>(2 * i, 0));
}

MuscleTissueModel::MuscleTissueModel(const Eigen::Ref<const fsim::Mat2<double>> V,
                                     const Eigen::Ref<const fsim::Mat3<int>> F,
                                     const Eigen::Ref<const Eigen::VectorXd> theta0,
                                     const Eigen::Ref<const Eigen::VectorXd> eta,
                                     const Eigen::Ref<const Eigen::VectorXd> phi,
                                     double young_modulus,
                                     double poisson_ratio,
                                     double stretch,
                                     double sigma)
    : _E(young_modulus), _nu(poisson_ratio), _stretch(stretch), nV(V.rows()), _sigma(sigma)
{
  _lambda = _E * _nu / (1 - std::pow(_nu, 2));
  _mu = 0.5 * _E / (1 + _nu);

  _elements.reserve(F.rows());
  for (int i = 0; i < F.rows(); ++i)
    _elements.emplace_back(V, F.row(i), theta0(i), eta(i), phi(i));
}

double MuscleTissueModel::energy(const Eigen::Ref<const Eigen::VectorXd> X) const
{
  double result = 0;
  for (auto &element : _elements)
  {
    result += element.energy(X, _lambda, _mu, _stretch, _sigma);
  }

  return result;
}

Eigen::VectorXd MuscleTissueModel::gradient(const Eigen::Ref<const Eigen::VectorXd> X) const
{
  using namespace Eigen;

  VectorXd Y = VectorXd::Zero(X.size());
  gradient(X, Y);
  return Y;
}

void MuscleTissueModel::gradient(const Eigen::Ref<const Eigen::VectorXd> X, Eigen::Ref<Eigen::VectorXd> Y) const
{
  for (auto &element : _elements)
  {
    fsim::Vec<double, 6> grad = element.gradient(X, _lambda, _mu, _stretch, _sigma);

    for (int j = 0; j < 3; ++j)
      Y.segment<2>(2 * element.idx(j)) += grad.segment<2>(2 * j);
  }
}

Eigen::SparseMatrix<double> MuscleTissueModel::hessian(const Eigen::Ref<const Eigen::VectorXd> X) const
{
  using namespace Eigen;

  std::vector<Triplet<double>> triplets = hessianTriplets(X);

  SparseMatrix<double> hess(X.size(), X.size());
  hess.setFromTriplets(triplets.begin(), triplets.end());
  return hess;
}

std::vector<Eigen::Triplet<double>> MuscleTissueModel::hessianTriplets(const Eigen::Ref<const Eigen::VectorXd> X) const
{
  using namespace Eigen;

  constexpr int n = 6 * (6 + 3) / 2;
  std::vector<Triplet<double>> triplets(n * _elements.size());

#pragma omp parallel for if (_elements.size() > 1000)
  for (int i = 0; i < _elements.size(); ++i)
  {
    auto &e = _elements[i];
    auto hess = e.hessian(X, _lambda, _mu, _stretch, _sigma);

    int id = 0;
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        if (e.idx(j) <= e.idx(k))
          for (int l = 0; l < 2; ++l)
            for (int m = 0; m < 2; ++m)
              triplets[n * i + id++] = Triplet<double>(2 * e.idx(j) + l, 2 * e.idx(k) + m, hess(2 * j + l, 2 * k + m));
  }

  return triplets;
}

Eigen::VectorXd MuscleTissueModel::I5(const Eigen::Ref<const Eigen::VectorXd> X) const
{
  using namespace Eigen;
  VectorXd Y(_elements.size());
  for (int i = 0; i < _elements.size(); ++i)
  {
    Matrix2d F = _elements[i].deformationGradient(X, _stretch);
    Matrix2d C = F.transpose() * F;
    Y(i) = (C * _elements[i].Phi).trace();
  }

  return Y;
}

Eigen::MatrixXd MuscleTissueModel::phi_ODE(const Eigen::Ref<const Eigen::VectorXd> X, double k0, double k1, double kd, double dt, int n,
                                           bool clamp_phi)
{
  using namespace Eigen;

#pragma omp parallel for
  for (int i = 0; i < _elements.size(); ++i)
  {
    Matrix2d F = _elements[i].deformationGradient(X, _stretch);
    Matrix2d C = F.transpose() * F;

    for (int k = 0; k < n; ++k)
    {
      Matrix2d Phi = _elements[i].Phi;
      double phi_m = 0.05 - Phi.trace();

      // compute fiber stress
      double I5 = (C * Phi).trace();
      Matrix2d stress = Matrix2d::Zero();

      if (I5 > 1e-8)
        stress += _sigma * (1 - std::sqrt(Phi.trace() / I5)) * F * Phi * F.transpose();

      Matrix2d dPhi_dt = phi_m * (k0 / 2 * Matrix2d::Identity() + k1 * stress) - kd * Phi;

      _elements[i].Phi += dt * dPhi_dt;

      if (clamp_phi)
      {
        double tr = _elements[i].Phi.trace();
        if (tr > 0.05)
          _elements[i].Phi *= 0.05 / tr;
      }
    }
  }

  MatrixXd Phis(2 * _elements.size(), 2);
  for (int i = 0; i < _elements.size(); ++i)
    Phis.block<2, 2>(2 * i, 0) = _elements[i].Phi;

  return Phis;
}

Eigen::MatrixXd MuscleTissueModel::phi_ODE_sqrt(const Eigen::Ref<const Eigen::VectorXd> X, double k0, double k1, double k2, double kd,
                                                double dt, int n, bool clamp_phi)
{
  using namespace Eigen;

#pragma omp parallel for
  for (int i = 0; i < _elements.size(); ++i)
  {
    Matrix2d F = _elements[i].deformationGradient(X, _stretch);
    Matrix2d C = F.transpose() * F;

    for (int k = 0; k < n; ++k)
    {
      Matrix2d Phi = _elements[i].Phi;
      double phi_f = Phi.trace();
      double phi_g = 0.05 - phi_f;

      // compute fiber stress
      double I5 = 0;
      if (phi_f > 0)
        I5 = (C * Phi).trace() / phi_f;
      Matrix2d stress = Matrix2d::Zero();

      if (I5 > 1e-8)
      {
        stress = _sigma * (1 - std::sqrt(Phi.trace() / I5)) * F * Phi * F.transpose();
        double t = stress.trace();
        if (stress.determinant() > 0)
        {
          double d = std::sqrt(stress.determinant());
          if (t + 2 * d > 0)
            stress = (stress + d * Matrix2d::Identity()) / std::sqrt(t + 2 * d);
        }
      }
      Matrix2d dPhi_dt = phi_g * (k0 / 2 * Matrix2d::Identity() + k1 * stress + k2 * stress * stress) - kd * Phi;

      _elements[i].Phi += dt * dPhi_dt;

      if (clamp_phi)
      {
        double tr = _elements[i].Phi.trace();
        if (tr > 0.05)
          _elements[i].Phi *= 0.05 / tr;
      }
    }
  }

  MatrixXd Phis(2 * _elements.size(), 2);
  for (int i = 0; i < _elements.size(); ++i)
    Phis.block<2, 2>(2 * i, 0) = _elements[i].Phi;

  return Phis;
}

Eigen::MatrixXd MuscleTissueModel::theta0(const Eigen::Ref<const Eigen::VectorXd> X) const
{
  using namespace Eigen;
  MatrixXd dirs(_elements.size(), 2);
  VectorXd thetas(_elements.size());
  for (int i = 0; i < _elements.size(); ++i)
  {
    Matrix2d F = _elements[i].deformationGradient(X, _stretch);

    double y1 = F(1, 0) + F(0, 1);
    double x1 = F(0, 0) - F(1, 1);
    double y2 = F(1, 0) - F(0, 1);
    double x2 = F(0, 0) + F(1, 1);

    if (std::abs(y1) < std::numeric_limits<double>::min() && std::abs(x1) < std::numeric_limits<double>::min())
    {
      thetas(i) = 0;
      dirs.row(i) << 1, 0;
    }
    else if (std::abs(y2) < std::numeric_limits<double>::min() && std::abs(x2) < std::numeric_limits<double>::min())
    {
      thetas(i) = 0;
      dirs.row(i) << 1, 0;
    }
    else
    {
      double a1 = std::atan2(y1, x1);
      double a2 = std::atan2(y2, x2);

      thetas(i) = (a2 - a1) / 2;
      dirs.row(i) << std::cos(thetas(i)), std::sin(thetas(i));
    }
  }

  return dirs;
}
