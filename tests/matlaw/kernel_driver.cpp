#include <array>

#include <gtest/gtest.h>

#include "be/kernel.h"
#include "fe/kernel.h"
#include "mixed/kernel.h"
#include "be/alias.h"
#include "fe/alias.h"
#include "mixed/alias.h"
#include "slow/kernel.h"
#include "slow/alias.h"

namespace {

constexpr double time_step = 0.5;
constexpr double tau = 2.0;
constexpr double stiffness = 10.0;
constexpr double tolerance = 1e-10;

template <std::size_t States> struct trial_result {
  std::array<double, 1> outputs{};
  std::array<double, States> state{};
  double tangent = -1.;
};

template <class Evaluate, std::size_t States>
trial_result<States> run_trial(Evaluate evaluate, double strain,
                               std::array<double, States> const &committed) {
  trial_result<States> result;
  evaluate({strain}, committed, time_step, result.outputs, result.state,
           result.tangent);
  return result;
}

template <class Evaluate>
void check_relaxation(Evaluate evaluate, double rate_factor) {
  std::array<double, 1> const committed{0.125};
  constexpr double strain = 0.75;
  constexpr double perturbation = 1e-5;
  auto const result = run_trial(evaluate, strain, committed);

  double const expected_state =
      committed[0] + rate_factor * (strain - committed[0]);
  EXPECT_NEAR(result.state[0], expected_state, tolerance);
  EXPECT_NEAR(result.outputs[0], stiffness * (strain - expected_state),
              tolerance);
  EXPECT_NEAR(result.tangent, stiffness * (1. - rate_factor), tolerance);

  auto const left = run_trial(evaluate, strain - perturbation, committed);
  auto const right = run_trial(evaluate, strain + perturbation, committed);
  EXPECT_NEAR(result.tangent,
              (right.outputs[0] - left.outputs[0]) / (2. * perturbation), 1e-8);

  // The rejected trials leave the committed snapshot usable for replay.
  auto const rejected = run_trial(evaluate, -0.5, committed);
  EXPECT_NE(rejected.state, result.state);
  EXPECT_EQ(committed[0], 0.125);
  auto const replay = run_trial(evaluate, strain, committed);
  EXPECT_EQ(replay.state, result.state);
  EXPECT_EQ(replay.outputs, result.outputs);
  EXPECT_EQ(replay.tangent, result.tangent);

  double const next_state =
      expected_state + rate_factor * (strain - expected_state);
  auto const next = run_trial(evaluate, strain, replay.state);
  EXPECT_NEAR(next.state[0], next_state, tolerance);
}

TEST(StatefulGeneratedKernel, BackwardEulerRelaxation) {
  check_relaxation(be::evaluate,
                   time_step / (tau + time_step));
}

TEST(StatefulGeneratedKernel, ForwardEulerRelaxation) {
  check_relaxation(fe::evaluate, time_step / tau);
}

TEST(StatefulGeneratedKernel, MixedMethodsReadTheCommittedSnapshot) {
  std::array<double, 3> const committed{0.125, 0.25, 0.5};
  constexpr double strain = 0.75;
  auto const trial =
      run_trial(mixed::evaluate, strain, committed);

  double const q = committed[0] + time_step / tau * (strain - committed[0]);
  double const r =
      committed[1] + time_step / tau * (committed[0] - committed[1]);
  double const s = committed[2] + time_step / (tau + time_step) *
                                      (committed[0] - committed[2]);
  EXPECT_NEAR(trial.state[0], q, tolerance);
  EXPECT_NEAR(trial.state[1], r, tolerance);
  EXPECT_NEAR(trial.state[2], s, tolerance);
  EXPECT_NEAR(trial.outputs[0], q + r + s, tolerance);
  EXPECT_EQ(trial.tangent, 0.);
}

} // namespace

TEST(StatefulGeneratedKernel, LargeTimeScalePreservesTheStateIncrement) {
  std::array<double, 1> stress{}, trial{};
  double tangent{};
  slow::evaluate({0.75}, {0.125}, 5e11, stress, trial, tangent);
  EXPECT_NEAR(trial[0], 0.25, 1e-12);
  EXPECT_NEAR(stress[0], 5., 1e-12);
  EXPECT_NEAR(tangent, 8., 1e-12);
}

TEST(StatefulGeneratedKernel, StiffRelaxationStopsAtRoundoff) {
  std::array<double, 1> stress{}, trial{};
  double tangent{};
  for (auto dt : {1e7, 1e8, 1e12}) {
    be::evaluate({0.75}, {0.125}, dt, stress, trial, tangent);
    EXPECT_NEAR(trial[0], (tau * 0.125 + dt * 0.75) / (tau + dt), 1e-14);
    EXPECT_NEAR(tangent, stiffness * tau / (tau + dt), 1e-14);
  }
}
