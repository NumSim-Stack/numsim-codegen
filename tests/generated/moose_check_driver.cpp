// Driver for the MOOSE-stub compile gate (#132). The gate itself is the
// BUILD of this target: every MooseMaterialTarget-emitted .C (see
// generate_moose_check.cpp for the recipe list) is compiled as its own TU
// against the minimal MOOSE API stubs in tests/moose_stub/, under the same
// -Wall -Wextra (-Werror in Debug) set as the other generated-code drivers.
// The stub tensors expose ONLY the element accessors the real MOOSE classes
// have (no raw-pointer accessor), so emitted code cannot lean on API that
// real MOOSE lacks.
//
// On top of the compile gate, the stubs are just functional enough to run one
// quadrature-point evaluation (issue #12 stretch) per recipe: construct a
// material from its own validParams(), seed its coupled inputs through the
// stub PropertyStore, call the compute hook, and check outputs against closed
// forms.

#include "Material.h" // moose_stub — PropertyStore access

#include "MooseCoupledCheck.h"
#include "MooseMixedCheck.h"
#include "MooseNewtonCheck.h"
#include "MooseShearCheck.h"
#include "MooseSpectralCheck.h"
#include "MooseTangentCheck.h"

#include <gtest/gtest.h>

#include <cmath>
#include <string>

namespace {

// Takes the name by value-free C string so callers can bind `auto const &` to
// the result without a std::string temporary in the full expression.
template <typename T> auto &prop(char const *name) {
  return moose_stub::PropertyStore::global().get_or_create<T>(name);
}
template <typename T> auto &prop(std::string const &name) {
  return moose_stub::PropertyStore::global().get_or_create<T>(name);
}

void seed_symmetric(RankTwoTensor &t, Real const (&v)[9]) {
  for (unsigned int i = 0; i < 3; ++i) {
    for (unsigned int j = 0; j < 3; ++j) {
      t(i, j) = v[i * 3 + j];
    }
  }
}

// Emitted MOOSE boilerplate for the shear material evaluates
// stress = 2·mu·eps at the current quadrature point.
TEST(MooseStubGate, ShearStressMatchesClosedForm) {
  auto params = MooseShearCheck::validParams();
  MooseShearCheck material(params);

  // Symmetric strain (roles::Strain marks eps symmetric).
  Real const values[9] = {0.10, 0.02, -0.03, 0.02, -0.20,
                          0.05, -0.03, 0.05, 0.30};
  seed_symmetric(prop<RankTwoTensor>("eps")[0], values);

  material.stubEvaluateQp();

  auto const &stress = prop<RankTwoTensor>("MooseShearCheck_stress")[0];
  Real const mu = 0.7; // validParams default
  for (unsigned int i = 0; i < 3; ++i) {
    for (unsigned int j = 0; j < 3; ++j) {
      EXPECT_NEAR(stress(i, j), 2.0 * mu * values[i * 3 + j], 1e-14)
          << "entry " << i << j;
    }
  }
}

// Scalar coupled input + scalar output: stress = T·eps, scaled = mu·T.
TEST(MooseStubGate, ScalarInputAndOutputMatchClosedForm) {
  auto params = MooseMixedCheck::validParams();
  MooseMixedCheck material(params);

  Real const T = 3.5;
  Real const values[9] = {0.10, 0.02, -0.03, 0.02, -0.20,
                          0.05, -0.03, 0.05, 0.30};
  prop<Real>("T")[0] = T;
  seed_symmetric(prop<RankTwoTensor>("eps")[0], values);

  material.stubEvaluateQp();

  auto const &stress = prop<RankTwoTensor>("MooseMixedCheck_stress")[0];
  for (unsigned int i = 0; i < 3; ++i) {
    for (unsigned int j = 0; j < 3; ++j) {
      EXPECT_NEAR(stress(i, j), T * values[i * 3 + j], 1e-14)
          << "entry " << i << j;
    }
  }
  EXPECT_NEAR(prop<Real>("MooseMixedCheck_scaled")[0], 0.7 * T, 1e-14);
}

// The consistent tangent lands in `Jacobian_mult` (rank 4) and must be the
// derivative of the emitted stress: for a symmetric increment d,
//   J : d  ==  (stress(eps + h d) − stress(eps − h d)) / (2h).
// Checks the rank-4 write path AND its index order.
TEST(MooseStubGate, TangentMatchesFiniteDifferenceOfStress) {
  auto params = MooseTangentCheck::validParams();
  MooseTangentCheck material(params);

  Real const values[9] = {0.10, 0.02, -0.03, 0.02, -0.20,
                          0.05, -0.03, 0.05, 0.30};
  Real const dir[9] = {0.3, -0.1, 0.2, -0.1, 0.5, 0.4, 0.2, 0.4, -0.6};

  auto &eps = prop<RankTwoTensor>("eps")[0];
  seed_symmetric(eps, values);
  material.stubEvaluateQp();
  // COPY: the property is overwritten by the FD evaluations below.
  RankFourTensor const jac = prop<RankFourTensor>("Jacobian_mult")[0];

  Real const h = 1e-6;
  auto stress_at = [&](Real s) {
    Real shifted[9];
    for (int k = 0; k < 9; ++k) {
      shifted[k] = values[k] + s * dir[k];
    }
    seed_symmetric(eps, shifted);
    material.stubEvaluateQp();
    return prop<RankTwoTensor>("MooseTangentCheck_stress")[0];
  };
  auto const plus = stress_at(h);
  auto const minus = stress_at(-h);

  for (unsigned int i = 0; i < 3; ++i) {
    for (unsigned int j = 0; j < 3; ++j) {
      Real jd = 0.0;
      for (unsigned int k = 0; k < 3; ++k) {
        for (unsigned int l = 0; l < 3; ++l) {
          jd += jac(i, j, k, l) * dir[k * 3 + l];
        }
      }
      EXPECT_NEAR(jd, (plus(i, j) - minus(i, j)) / (2.0 * h), 1e-7)
          << "entry " << i << j;
    }
  }
}

// stress = log(C) through the spectral runtime. C = [[2,1,0],[1,2,0],[0,0,1]]
// has eigenvalues 3 (along (1,1,0)/√2), 1, 1, so
// log C = (ln 3 / 2)·[[1,1,0],[1,1,0],[0,0,0]].
TEST(MooseStubGate, SpectralLogMatchesClosedForm) {
  auto params = MooseSpectralCheck::validParams();
  MooseSpectralCheck material(params);

  Real const C[9] = {2, 1, 0, 1, 2, 0, 0, 0, 1};
  seed_symmetric(prop<RankTwoTensor>("C")[0], C);

  material.stubEvaluateQp();

  auto const &stress = prop<RankTwoTensor>("MooseSpectralCheck_stress")[0];
  Real const half_ln3 = 0.5 * std::log(3.0);
  Real const expected[9] = {half_ln3, half_ln3, 0, half_ln3, half_ln3,
                            0,        0,        0, 0};
  for (unsigned int i = 0; i < 3; ++i) {
    for (unsigned int j = 0; j < 3; ++j) {
      EXPECT_NEAR(stress(i, j), expected[i * 3 + j], 1e-10)
          << "entry " << i << j;
    }
  }
}

// The local-Newton material solves the backward-Euler residual
// R = (alpha − alpha_old)/dt − K·alpha in computeQpProperties. With the stub
// timestep _dt = 1 the analytic fixed point is alpha* = alpha_old/(1 − K·dt),
// and the downstream output sees sigma_y = K·alpha*.
TEST(MooseStubGate, NewtonStateConvergesToFixedPoint) {
  Real const alpha_old = 0.3;
  prop<Real>(moose_stub::old_property_key("MooseNewtonCheck_alpha"))[0] =
      alpha_old;

  auto params = MooseNewtonCheck::validParams();
  MooseNewtonCheck material(params);
  material.stubEvaluateQp();

  Real const K = 0.5; // validParams default
  Real const dt = 1.0; // moose_stub Material::_dt
  Real const alpha_star = alpha_old / (1.0 - K * dt);

  EXPECT_NEAR(prop<Real>("MooseNewtonCheck_alpha")[0], alpha_star, 1e-10);
  EXPECT_NEAR(prop<Real>("MooseNewtonCheck_sigma_y")[0], K * alpha_star,
              1e-10);
}

// Coupled 2x2 system (Eigen dense solve) with dt = 1:
//   a − K1·b = a_old,   b − K2·a = b_old
// => det = 1 − K1·K2, a = (a_old + K1·b_old)/det, b = (b_old + K2·a_old)/det.
TEST(MooseStubGate, CoupledNewtonMatchesLinearSolve) {
  Real const a_old = 0.3;
  Real const b_old = 0.2;
  prop<Real>(moose_stub::old_property_key("MooseCoupledCheck_a"))[0] = a_old;
  prop<Real>(moose_stub::old_property_key("MooseCoupledCheck_b"))[0] = b_old;

  auto params = MooseCoupledCheck::validParams();
  params.set("K1", 1.0);
  params.set("K2", 0.25);
  MooseCoupledCheck material(params);
  material.stubEvaluateQp();

  Real const K1 = 1.0;
  Real const K2 = 0.25;
  Real const det = 1.0 - K1 * K2;
  Real const a = (a_old + K1 * b_old) / det;
  Real const b = (b_old + K2 * a_old) / det;
  EXPECT_NEAR(prop<Real>("MooseCoupledCheck_a")[0], a, 1e-10);
  EXPECT_NEAR(prop<Real>("MooseCoupledCheck_b")[0], b, 1e-10);
  EXPECT_NEAR(prop<Real>("MooseCoupledCheck_hardening")[0], K1 * a + K2 * b,
              1e-10);
}

} // namespace
