// Slice-5 end-to-end driver (#105): compile the generated spectral header and
// assert the generated isotropic value and tangent match the CAS evaluator
// across kinds (log/exp/sqrt), dimensions (2 and 3), and coalescence states.
// The header is emitted by generate_spectral_check at build time.

#include "SpectralCheck.h"

#include <tmech/tmech.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

TEST(SpectralE2E, GeneratedMatchesEvaluator) {
  // 0 mismatches across every baked case: log/exp/sqrt, dim 2 and 3, distinct /
  // coalesced-pair / b=I. The b=I cases are the payoff — fully coalesced
  // eigenvalues, where the divided-difference guard must give the finite
  // analytic limit rather than NaN.
  EXPECT_EQ(spectral_check::run_spectral_check(), 0);
}

// Independent (evaluator-free) check of the b=I tangent: d log(A)/dA at A=I is
// the minor-symmetric identity, so contracting it with ANY H yields sym(H).
// This catches an emitter+evaluator co-bug that run_spectral_check (which
// compares two evaluations of the same tree) structurally cannot.
TEST(SpectralE2E, IdentityLogTangentIsSymmetrizer) {
  tmech::tensor<double, 3, 2> I;
  I = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  tmech::tensor<double, 3, 2> L;
  tmech::tensor<double, 3, 4> dL;
  spectral_check::hencky_log_3(I, L, dL);

  // A deliberately non-symmetric H.
  tmech::tensor<double, 3, 2> H;
  H = {0.1, 0.3, 0.2, 0.0, 0.4, 0.5, 0.6, 0.1, 0.2};
  auto got = tmech::eval(tmech::dcontract(dL, H));
  auto symH = tmech::eval(0.5 * (H + tmech::trans(H)));
  EXPECT_TRUE(tmech::almost_equal(got, symH, 1e-12));

  // And log(I) = 0.
  tmech::tensor<double, 3, 2> zero; // default-constructed tmech tensor is zero
  EXPECT_TRUE(tmech::almost_equal(L, zero, 1e-14));
}

namespace {
template <std::size_t Dim, typename Function>
void check_finite_differences(Function function,
                              tmech::tensor<double, Dim, 2> const &A) {
  tmech::tensor<double, Dim, 2> value;
  tmech::tensor<double, Dim, 4> tangent;
  function(A, value, tangent);
  constexpr double step = 1e-5;
  // Include nonsymmetric perturbations: the emitted function acts on sym(A).
  for (std::size_t component = 0; component < Dim * Dim; ++component) {
    auto plus = A, minus = A;
    plus.raw_data()[component] += step;
    minus.raw_data()[component] -= step;
    tmech::tensor<double, Dim, 2> vp, vm, direction;
    tmech::tensor<double, Dim, 4> unused;
    function(plus, vp, unused);
    function(minus, vm, unused);
    direction.raw_data()[component] = 1.0;
    auto const action = tmech::eval(tmech::dcontract(tangent, direction));
    for (std::size_t i = 0; i < Dim * Dim; ++i) {
      const double finite_difference =
          (vp.raw_data()[i] - vm.raw_data()[i]) / (2 * step);
      EXPECT_TRUE(std::isfinite(action.raw_data()[i]));
      EXPECT_NEAR(action.raw_data()[i], finite_difference,
                  2e-6 * std::max(1.0, std::abs(finite_difference)))
          << "dim=" << Dim << " perturbation=" << component << " output=" << i;
    }
  }
}
} // namespace

TEST(SpectralE2E, GeneratedTangentsMatchFiniteDifferencesAcrossSpectra) {
  for (auto function :
       {spectral_check::hencky_log_3, spectral_check::hencky_exp_3,
        spectral_check::hencky_sqrt_3}) {
    for (tmech::tensor<double, 3, 2> const &A :
         {tmech::tensor<double, 3, 2>{4., 1., 0., 1., 3., 0., 0., 0., 2.},
          tmech::tensor<double, 3, 2>{3., 1., 1., 1., 3., 1., 1., 1., 3.},
          tmech::tensor<double, 3, 2>{2., 0., 0., 0., 2. + 1e-9, 0., 0., 0.,
                                      5.},
          tmech::tensor<double, 3, 2>{1., 0., 0., 0., 1., 0., 0., 0., 1.}})
      check_finite_differences<3>(function, A);
  }
  for (auto function :
       {spectral_check::hencky_log_2, spectral_check::hencky_exp_2,
        spectral_check::hencky_sqrt_2}) {
    for (tmech::tensor<double, 2, 2> const &A :
         {tmech::tensor<double, 2, 2>{4., 1., 1., 3.},
          tmech::tensor<double, 2, 2>{2., 0., 0., 2. + 1e-9},
          tmech::tensor<double, 2, 2>{2., 0., 0., 2.},
          tmech::tensor<double, 2, 2>{1., 0., 0., 1.}})
      check_finite_differences<2>(function, A);
  }
}

TEST(SpectralE2E, TwoDimensionalRepeatedEigenvalueRetainsScale) {
  const tmech::tensor<double, 2, 2> A{2., 0., 0., 2.};
  tmech::tensor<double, 2, 2> value;
  tmech::tensor<double, 2, 4> tangent;
  for (auto const &[function, diagonal] :
       {std::pair{&spectral_check::hencky_log_2, std::log(2.)},
        std::pair{&spectral_check::hencky_exp_2, std::exp(2.)},
        std::pair{&spectral_check::hencky_sqrt_2, std::sqrt(2.)}}) {
    function(A, value, tangent);
    const tmech::tensor<double, 2, 2> expected{diagonal, 0., 0., diagonal};
    EXPECT_TRUE(tmech::almost_equal(value, expected, 1e-12));
  }
}

TEST(SpectralE2E,
     GeneratedThirdOrderDividedDifferencesHaveAnalyticConfluentLimit) {
  const tmech::tensor<double, 2, 2> A{2., 0., 0., 2.};
  // [f;2,2,2,2] = f'''(2)/3!. Both index paths must reach this limit.
  for (auto const &[function, expected] :
       {std::pair{&spectral_check::hencky_log_2_dd3, 1.0 / 24.0},
        std::pair{&spectral_check::hencky_exp_2_dd3, std::exp(2.) / 6.0},
        std::pair{&spectral_check::hencky_sqrt_2_dd3, std::sqrt(2.) / 128.0}}) {
    for (double value : function(A)) {
      EXPECT_TRUE(std::isfinite(value));
      EXPECT_NEAR(value, expected, 1e-12);
    }
  }
}


TEST(SpectralE2E, UndefinedGuardDoesNotEvaluateSingularInverse) {
  using Tensor = tmech::tensor<double, 3, 2>;
  Tensor const zero{};
  Tensor const identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
  double const subnormal = std::numeric_limits<double>::denorm_min();
  Tensor const edge{subnormal, 0, 0, 0, 1, 0, 0, 0, 1};
  for (Tensor const &argument : {zero, edge}) {
    auto const result = spectral_check::guarded_inverse(zero, argument);
    for (std::size_t i = 0; i < 9; ++i)
      EXPECT_TRUE(std::isnan(result.raw_data()[i]));
  }
  auto const valid = spectral_check::guarded_inverse(identity, identity);
  EXPECT_TRUE(tmech::almost_equal(valid, tmech::eval(3.0 * identity), 1e-12));
}


TEST(SpectralE2E, MatrixPowerMatchesIntegerAndSingularSemantics) {
  using Tensor = tmech::tensor<double, 3, 2>;
  auto const &power = spectral_check::matrix_power;
  Tensor const diagonal{2, 0, 0, 0, 3, 0, 0, 0, 4};
  Tensor const id{1, 0, 0, 0, 1, 0, 0, 0, 1};
  Tensor const inverse_square{0.25, 0, 0, 0, 1.0 / 9.0, 0, 0, 0, 0.0625};
  EXPECT_TRUE(tmech::almost_equal(power(diagonal, 0), id, 1e-12));
  EXPECT_TRUE(tmech::almost_equal(power(diagonal, -2), inverse_square, 1e-12));
  EXPECT_THROW(power(diagonal, 0.5), std::domain_error);

  Tensor const tiny{1e-100, 0, 0, 0, 1e-100, 0, 0, 0, 1e-100};
  auto const undefined = power(tiny, -2);
  for (std::size_t i = 0; i < 9; ++i)
    EXPECT_TRUE(std::isnan(undefined.raw_data()[i]));
}
