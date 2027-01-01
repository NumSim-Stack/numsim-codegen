// Check the CAS numerical adapter against the tmech API called by generated
// code. Numerical implementation and coincidence conventions live in tmech.

#include <tmech/tmech.h>

#include <numsim_tenscas/tensor/data/tensor_data_isotropic.h>
#include <numsim_tenscas/tensor/isotropic_kind.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace numsim::codegen {
namespace {

// Compare emitted-call API with the evaluator adapter for each point multiset.
template <std::size_t N>
void expect_agree(std::array<double, N> pts, const char *label) {
  auto const check = [&](auto function, tenscas::isotropic_kind kind) {
    const double got = tmech::confluent_divided_difference(function, pts);
    std::vector<double> v(pts.begin(), pts.end());
    const double ref = tenscas::iso_detail::confluent_dd(kind, v);
    const double scale = std::max(1.0, std::abs(ref));
    EXPECT_NEAR(got, ref, 1e-12 * scale)
        << "kind=" << tenscas::name(kind) << " case=" << label << " N=" << N;
  };
  check(tmech::isotropic_log{}, tenscas::isotropic_kind::log);
  check(tmech::isotropic_exp{}, tenscas::isotropic_kind::exp);
  check(tmech::isotropic_sqrt{}, tenscas::isotropic_kind::sqrt);
}

TEST(SpectralAdapter, DividedDifferenceMatchesCas) {
  // Distinct.
  expect_agree(std::array{2.0, 5.0}, "distinct_pair");
  expect_agree(std::array{1.1, 8.3}, "distinct_pair_2");
  expect_agree(std::array{1.0, 2.0, 4.0}, "distinct_triple");
  expect_agree(std::array{0.5, 1.5, 3.5, 7.0}, "distinct_quad");

  // Fully coincident (exercises the derivative-form branch on both sides).
  expect_agree(std::array{3.0, 3.0}, "coincident_pair");
  expect_agree(std::array{3.0, 3.0, 3.0}, "coincident_triple");
  expect_agree(std::array{2.0, 2.0, 2.0, 2.0}, "coincident_quad");

  // Mixed coincidence.
  expect_agree(std::array{2.0, 2.0, 5.0}, "two_then_one");
  expect_agree(std::array{2.0, 5.0, 5.0}, "one_then_two");
  expect_agree(std::array{1.0, 1.0, 4.0, 4.0}, "pair_pair");

  // Near-coincident, straddling the sqrt(eps) tolerance boundary — the case
  // where a mismatched guard/constant would surface first.
  expect_agree(std::array{2.0, 2.0 + 1e-9}, "within_tol");
  expect_agree(std::array{2.0, 2.0 + 1e-6}, "just_outside_tol");

  // Small and large magnitudes (relative-tolerance scaling). Kept below exp's
  // overflow threshold so all three kinds stay finite — the point is tmech≡cas,
  // not domain limits.
  expect_agree(std::array{1e-6, 2e-6}, "tiny_distinct");
  expect_agree(std::array{30.0, 30.0 + 1e-3}, "large_near");
}

// The diagonal fast path confluent_derivative must equal the general
// divided_difference on an all-coincident set (that identity is what lets the
// emitter substitute it for the i==j tangent terms).
TEST(SpectralAdapter, ConfluentDerivativeMatchesDividedDifference) {
  auto const check = [&](auto function, const char *name) {
    for (double x : {0.7, 2.0, 5.5}) {
      EXPECT_NEAR(
          tmech::confluent_derivative(function, x, 1),
          tmech::confluent_divided_difference(function, std::array{x, x}),
          1e-12 * std::max(1.0, std::abs(x)))
          << "order 1, kind=" << name;
      EXPECT_NEAR(tmech::confluent_derivative(function, x, 2),
                  tmech::confluent_divided_difference(function,
                                                      std::array{x, x, x}),
                  1e-12 * std::max(1.0, std::abs(x)))
          << "order 2, kind=" << name;
    }
  };
  check(tmech::isotropic_log{}, "log");
  check(tmech::isotropic_exp{}, "exp");
  check(tmech::isotropic_sqrt{}, "sqrt");
}

} // namespace
} // namespace numsim::codegen
