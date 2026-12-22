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

TEST(SpectralE2E, NestedNativePrimalsOwnTheirStorageAndSymmetrizeInput) {
  const tmech::tensor<double, 3, 2> A{4., 1.7, .4, .3, 3., .2, -.4, -.2, 2.};
  EXPECT_TRUE(tmech::almost_equal(spectral_check::nested_3(A),
                                 tmech::eval(tmech::sym(A)), 1e-12));
  const tmech::tensor<double, 2, 2> B{4., 1.7, .3, 3.};
  EXPECT_TRUE(tmech::almost_equal(spectral_check::nested_2(B),
                                 tmech::eval(tmech::sym(B)), 1e-12));
}

// 100-decimal Hermite references for a=double(2-h), b=double(2+h):
// [f;a,a,b,b] = (f'(a)+f'(b)-2*(f(b)-f(a))/(b-a))/(b-a)^2.
// This formula is evaluated at high precision to avoid cancellation in the
// reference, independently of tmech's clustered Taylor implementation.
TEST(SpectralE2E, GeneratedThirdDividedDifferencesStayAccurateNearCoalescence) {
  struct Reference {
    double h, log_value, exp_value, sqrt_value;
  };
  const Reference references[] = {
      {0.001, 0.041666679166670016, 1.2315094729727145, 0.01104854587290922},
      {0.0001, 0.041666666791666661, 1.2315093510532846, 0.011048543480208492},
      {1e-05, 0.041666666667916664, 1.2315093498340901, 0.011048543456281493},
      {1e-06, 0.041666666666679161, 1.2315093498218983, 0.011048543456042221},
      {1e-07, 0.041666666666666796, 1.2315093498217762, 0.01104854345603983},
      {1e-08, 0.041666666666666671, 1.2315093498217751, 0.011048543456039806},
  };
  for (auto const &r : references) {
    const tmech::tensor<double, 2, 2> A{2 - r.h, 0., 0., 2 + r.h};
    EXPECT_NEAR(spectral_check::hencky_log_2_dd3(A)[1], r.log_value,
                2e-14 * std::abs(r.log_value)) << "h=" << r.h;
    EXPECT_NEAR(spectral_check::hencky_exp_2_dd3(A)[1], r.exp_value,
                2e-14 * std::abs(r.exp_value)) << "h=" << r.h;
    EXPECT_NEAR(spectral_check::hencky_sqrt_2_dd3(A)[1], r.sqrt_value,
                2e-14 * std::abs(r.sqrt_value)) << "h=" << r.h;
  }
}

TEST(SpectralE2E, GeneratedExponentialDifferencesStayAccurateNearZero) {
  // 100-decimal references at the exact binary64 input nodes.
  const tmech::tensor<double, 3, 2> A{0., 0., 0., 0., 1e-9, 0., 0., 0., 2e-9};
  EXPECT_NEAR(spectral_check::hencky_exp_3_dd2(A), 0.50000000050000004, 1e-14);
  const tmech::tensor<double, 2, 2> B{0., 0., 0., 2e-9};
  EXPECT_NEAR(spectral_check::hencky_exp_2_dd3(B)[1], 0.16666666683333334, 1e-14);
}

namespace {
template <std::size_t Rank, typename Derivative, typename Previous>
void check_higher_finite_differences(Derivative derivative, Previous previous) {
  for (auto const &A : {tmech::tensor<double, 2, 2>{4., .7, .3, 3.},
                        tmech::tensor<double, 2, 2>{2., 0., 0., 2.},
                        tmech::tensor<double, 2, 2>{2., 0., 0., 2. + 1e-9}}) {
    auto const result = derivative(A);
    constexpr double step = 2e-5;
    for (std::size_t component = 0; component < 4; ++component) {
      auto plus = A, minus = A;
      plus.raw_data()[component] += step;
      minus.raw_data()[component] -= step;
      auto const vp = previous(plus), vm = previous(minus);
      for (std::size_t i = 0; i < tmech::tensor<double, 2, Rank - 2>::size();
           ++i) {
        double const fd = (vp.raw_data()[i] - vm.raw_data()[i]) / (2 * step);
        EXPECT_NEAR(result.raw_data()[4 * i + component], fd,
                    2e-6 * std::max(1.0, std::abs(fd)))
            << "rank=" << Rank << " component=" << component << " output=" << i;
      }
    }
  }
}
} // namespace

TEST(SpectralE2E, GeneratedHigherDerivativesMatchFiniteDifferences) {
  auto log_first = [](auto const &A) {
    tmech::tensor<double, 2, 2> value;
    tmech::tensor<double, 2, 4> tangent;
    spectral_check::hencky_log_2(A, value, tangent);
    return tangent;
  };
  auto exp_first = [](auto const &A) {
    tmech::tensor<double, 2, 2> value;
    tmech::tensor<double, 2, 4> tangent;
    spectral_check::hencky_exp_2(A, value, tangent);
    return tangent;
  };
  auto sqrt_first = [](auto const &A) {
    tmech::tensor<double, 2, 2> value;
    tmech::tensor<double, 2, 4> tangent;
    spectral_check::hencky_sqrt_2(A, value, tangent);
    return tangent;
  };
  check_higher_finite_differences<6>(spectral_check::log_d2_dim2, log_first);
  check_higher_finite_differences<6>(spectral_check::exp_d2_dim2, exp_first);
  check_higher_finite_differences<6>(spectral_check::sqrt_d2_dim2, sqrt_first);
  check_higher_finite_differences<8>(spectral_check::log_d3_dim2,
                                     spectral_check::log_d2_dim2);
  check_higher_finite_differences<8>(spectral_check::exp_d3_dim2,
                                     spectral_check::exp_d2_dim2);
  check_higher_finite_differences<8>(spectral_check::sqrt_d3_dim2,
                                     spectral_check::sqrt_d2_dim2);
  check_higher_finite_differences<10>(spectral_check::fourth_log,
                                      spectral_check::log_d3_dim2);
  check_higher_finite_differences<10>(spectral_check::fourth_exp,
                                      spectral_check::exp_d3_dim2);
  check_higher_finite_differences<10>(spectral_check::fourth_sqrt,
                                      spectral_check::sqrt_d3_dim2);
}
