// Compiles the materials of generate_dot_product_check.cpp and compares the
// generated stress with finite differences of a hand-written energy, and the
// generated tangent with finite differences of the generated stress.

#include "DotLog.h"
#include "DotPower.h"
#include "DotStraight.h"
#include "DotSwapped.h"

#include <tmech/tmech.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>

namespace {

using T2 = tmech::tensor<double, 3, 2>;
using T4 = tmech::tensor<double, 3, 4>;

std::array<T2, 2> const states{T2{1.10, 0.20, 0.00, 0.05, 0.95, 0.10, 0.00, 0.08, 1.04},
                               T2{1.30, 0.20, 0.10, -0.20, 1.10, 0.30, 0.05, -0.10, 0.90}};

double straight(T2 const &F) { return tmech::dcontract(F, F) * tmech::trace(F); }
double swapped(T2 const &F) {
  return tmech::dcontract(F, tmech::trans(F)) * tmech::trace(F);
}
double power(T2 const &F) {
  T2 const C = tmech::trans(F) * F;
  return std::pow(tmech::dcontract(C, C), 2);
}
double logarithm(T2 const &F) {
  T2 const FF = F * F;
  return std::log(tmech::dcontract(F, tmech::trans(FF)));
}

template <typename Energy, typename Compute>
void check(Energy energy, Compute compute) {
  for (T2 const &F : states) {
    T2 P;
    T4 dP;
    compute(F, P, dP);
    T4 tangent;
    for (std::size_t k = 0; k < 3; ++k) {
      for (std::size_t l = 0; l < 3; ++l) {
        T2 plus = F, minus = F;
        const double h = 1e-6;
        plus(k, l) += h;
        minus(k, l) -= h;
        const double fd = (energy(plus) - energy(minus)) / (2.0 * h);
        EXPECT_NEAR(P(k, l), fd, 1e-6 * (1.0 + std::fabs(fd)));
        T2 Pp, Pm;
        T4 scratch;
        compute(plus, Pp, scratch);
        compute(minus, Pm, scratch);
        for (std::size_t i = 0; i < 3; ++i)
          for (std::size_t j = 0; j < 3; ++j) {
            const double d = (Pp(i, j) - Pm(i, j)) / (2.0 * h);
            EXPECT_NEAR(dP(i, j, k, l), d, 1e-5 * (1.0 + std::fabs(d)));
          }
      }
    }
  }
}

} // namespace

TEST(DotProductE2E, StraightMatchesFiniteDifferences) {
  check(straight, [](T2 const &F, T2 &P, T4 &dP) { DotStraight_compute(F, P, dP); });
}

TEST(DotProductE2E, SwappedMatchesFiniteDifferences) {
  check(swapped, [](T2 const &F, T2 &P, T4 &dP) { DotSwapped_compute(F, P, dP); });
}

TEST(DotProductE2E, PowerMatchesFiniteDifferences) {
  check(power, [](T2 const &F, T2 &P, T4 &dP) { DotPower_compute(F, P, dP); });
}

TEST(DotProductE2E, LogarithmMatchesFiniteDifferences) {
  check(logarithm, [](T2 const &F, T2 &P, T4 &dP) { DotLog_compute(F, P, dP); });
}

// A:B and A:B^T are different laws: each stress is its own closed form.
TEST(DotProductE2E, IndexOrdersAreDistinguished) {
  auto const I = tmech::eye<double, 3, 2>();
  for (T2 const &F : states) {
    T2 P_straight, P_swapped;
    T4 scratch;
    DotStraight_compute(F, P_straight, scratch);
    DotSwapped_compute(F, P_swapped, scratch);
    const double tr = tmech::trace(F);
    T2 const expected_straight = 2.0 * tr * F + tmech::dcontract(F, F) * I;
    T2 const expected_swapped =
        2.0 * tr * tmech::trans(F) + tmech::dcontract(F, tmech::trans(F)) * I;
    EXPECT_TRUE(tmech::almost_equal(P_straight, expected_straight, 1e-12));
    EXPECT_TRUE(tmech::almost_equal(P_swapped, expected_swapped, 1e-12));
    EXPECT_FALSE(tmech::almost_equal(P_straight, P_swapped, 1e-3));
  }
}
