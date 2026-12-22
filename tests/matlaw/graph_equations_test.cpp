#include "graph_coupled/equations.h"
#include "graph_coupled/alias.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>

namespace {

// Check off the solution, where accidentally emitting a solved update or
// differentiating through the return map instead of holding q and r fixed
// cannot pass just because the residual is small.
TEST(MatlawGraphEquations, CoupledResidualsAndLocalJacobian) {
  using graph_coupled::equations;
  constexpr double dt = 0.4;
  constexpr std::array old{0.125, 0.25};
  constexpr std::array trial{0.8, 0.35, -0.1}; // strain, q, r
  auto const [strain, q, r] = trial;
  auto const expected = std::array{
      q - old[0] - dt * (strain - q + 0.5 * r) / 2.,
      r - old[1] - dt * (q * q - r) / 2., 10. * (strain - q - 0.25 * r)};
  for (std::size_t row = 0; row < expected.size(); ++row) {
    auto value = [row, &old](auto const &x) {
      return equations::evaluate_value(row, dt, {x[0]}, old, {x[1], x[2]});
    };
    EXPECT_NEAR(value(trial), expected[row], 1e-12);
    for (std::size_t col = 0; col < trial.size(); ++col) {
      auto plus = trial, minus = trial;
      constexpr double h = 1e-6;
      plus[col] += h;
      minus[col] -= h;
      auto const fd = (value(plus) - value(minus)) / (2 * h);
      if (equations::nonzero_partials[row][col]) {
        auto const partial = equations::evaluate_partial(
            row, col, dt, {strain}, old, {q, r});
        EXPECT_NEAR(partial, fd, 1e-8) << row << ", " << col;
      } else {
        EXPECT_NEAR(fd, 0., 1e-10);
      }
    }
  }
}

} // namespace
