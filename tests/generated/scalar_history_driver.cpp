#include "BindingDecayCheck.h"
#include "scalar_history_fixture.h"

#include <gtest/gtest.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace {
using namespace numsim::codegen::physics_ir;

struct ScalarTrial {
  std::size_t session, revision;
  std::string kernel;
  std::size_t point;
  double response, state;
};

// Test host. An instance owns one committed value and an optional accepted
// candidate per material point. Only the matching live trial can be committed.
struct ScalarHistory {
  using Kernel = void (*)(double, double, double, double &, double &);
  std::size_t session; // unique per live run, including restarts
  std::string kernel_key;
  Kernel compute;
  std::array<double, 2> committed;
  std::array<std::optional<ScalarTrial>, 2> trial{};
  std::size_t revision = 0;

  ScalarTrial evaluate(std::size_t point, double load, double dt) {
    auto const nan = std::numeric_limits<double>::quiet_NaN();
    ScalarTrial result{session, ++revision, kernel_key, point, nan, nan};
    trial.at(point).reset();
    compute(load, committed.at(point), dt, result.response, result.state);
    if (std::isfinite(result.response) && std::isfinite(result.state))
      trial.at(point) = result;
    return result;
  }

  void rebind(std::string key, Kernel next) {
    ++revision;
    trial = {};
    kernel_key = std::move(key);
    compute = next;
  }

  void reject(std::size_t point) { trial.at(point).reset(); }

  bool commit(ScalarTrial const &accepted) {
    auto &candidate = trial.at(accepted.point);
    if (!candidate || accepted.session != session ||
        candidate->revision != accepted.revision ||
        accepted.kernel != kernel_key)
      return false;
    committed.at(accepted.point) = candidate->state;
    candidate.reset();
    return true;
  }
};

auto fixture_kernel(resolved_integration const &plan) -> ScalarHistory::Kernel {
  return plan.solver ? scalar_history_backward::ScalarHistoryCheck_compute
                     : scalar_history_forward::ScalarHistoryCheck_compute;
}

auto fixture_key(resolved_integration const &plan,
                 std::string_view source = "rate-v1") {
  return plan.kernel_key(source, "standalone-v1");
}
} // namespace

TEST(CompileCheckGenerated, ScalarHistoryTrialsAndCheckpointReplay) {
  constexpr double load = 0.25, dt = 0.2, h = 1e-6;
  std::array<double, 2> const initial{1.0, 3.0};
  for (auto const *method : {"backward-euler", "forward-euler"}) {
    SCOPED_TRACE(method);
    auto binding = scalar_history_fixture::rate_binding("solid", method);
    auto const plan = resolve_integration(binding);
    bool const implicit = std::string(method) == "backward-euler";
    ASSERT_EQ(plan.scheme, method);
    ASSERT_EQ(plan.solver.has_value(), implicit);
    ScalarHistory host{1, fixture_key(plan), fixture_kernel(plan), initial};
    auto const original = host.evaluate(0, load, dt);
    auto const other = host.evaluate(1, load, dt);
    auto const repeat = host.evaluate(0, load, dt);
    EXPECT_DOUBLE_EQ(original.state, repeat.state);
    EXPECT_DOUBLE_EQ(original.response, repeat.response);
    auto expected = [&](double old) {
      return implicit ? (old + dt * load) / (1.0 - dt)
                      : old + dt * (load + old);
    };
    EXPECT_NEAR(repeat.state, expected(initial[0]), 1e-12);
    EXPECT_NEAR(other.state, expected(initial[1]), 1e-12);
    EXPECT_NEAR(repeat.response, load + dt * repeat.state, 1e-12);
    EXPECT_FALSE(host.commit(original));
    host.reject(0);
    EXPECT_FALSE(host.commit(repeat));

    if (implicit) {
      // dt=1 makes the generated backward-Euler Jacobian singular.
      auto const pending = host.evaluate(0, load, dt);
      auto const failed = host.evaluate(0, load, 1.0);
      EXPECT_TRUE(std::isnan(failed.state));
      EXPECT_FALSE(host.commit(failed));
      EXPECT_FALSE(host.commit(pending));
    }
    EXPECT_EQ(host.committed, initial);

    auto const left = host.evaluate(0, load - h, dt);
    auto const right = host.evaluate(0, load + h, dt);
    auto const accepted = host.evaluate(0, load, dt);
    EXPECT_EQ(host.committed, initial);
    EXPECT_DOUBLE_EQ(accepted.state, repeat.state);
    EXPECT_DOUBLE_EQ(accepted.response, repeat.response);

    std::array requests{derivative_request{"solid", "response", "load",
                                           derivative_kind::effective}};
    auto const tangent = plan_derivatives(std::span(&binding, 1), requests);
    numsim::tenscas::scalar_evaluator<double> eval;
    eval.set(std::get<scalar>(tangent.state.at({"solid", "dt"})), dt);
    EXPECT_NEAR(eval.apply(std::get<scalar>(tangent.blocks.at(0).value)),
                (right.response - left.response) / (2 * h), 1e-9);

    ASSERT_TRUE(host.commit(accepted));
    EXPECT_DOUBLE_EQ(host.committed[0], accepted.state);
    EXPECT_DOUBLE_EQ(host.committed[1], initial[1]);
    EXPECT_FALSE(host.commit(accepted));

    // This fixture fixes the source, target and solver defaults. Only the
    // selected method varies. The key must still match after reconstruction.
    std::stringstream checkpoint;
    checkpoint << std::quoted(plan.scheme) << ' '
               << std::quoted(host.kernel_key) << ' ' << host.revision << ' '
               << std::setprecision(std::numeric_limits<double>::max_digits10)
               << host.committed[0] << ' ' << host.committed[1];
    std::string saved_method, saved_key;
    std::size_t saved_revision{};
    std::array<double, 2> saved{};
    ASSERT_TRUE(checkpoint >> std::quoted(saved_method) >>
                std::quoted(saved_key) >> saved_revision >> saved[0] >>
                saved[1]);
    auto restored = scalar_history_fixture::rate_binding("solid", saved_method);
    auto const restored_plan = resolve_integration(restored);
    ASSERT_EQ(restored_plan.canonical_plan(), plan.canonical_plan());
    ASSERT_EQ(fixture_key(restored_plan), saved_key);
    ScalarHistory reloaded{2,     saved_key, fixture_kernel(restored_plan),
                           saved, {},        saved_revision};
    EXPECT_EQ(reloaded.committed, host.committed);
    auto const continued = host.evaluate(0, 0.75, 0.125);
    auto const replayed = reloaded.evaluate(0, 0.75, 0.125);
    EXPECT_DOUBLE_EQ(replayed.state, continued.state);
    EXPECT_DOUBLE_EQ(replayed.response, continued.response);
    ASSERT_EQ(continued.revision, replayed.revision);
    EXPECT_FALSE(
        reloaded.commit(continued)); // same key and generation, different run
    EXPECT_FALSE(reloaded.commit(accepted));
    EXPECT_FALSE(reloaded.commit(other));
    EXPECT_TRUE(reloaded.commit(replayed));
    ASSERT_TRUE(host.commit(other));
    EXPECT_DOUBLE_EQ(host.committed[0], accepted.state);
    EXPECT_DOUBLE_EQ(host.committed[1], other.state);
  }
}

TEST(CompileCheckGenerated, ScalarHistoryRejectsStaleRevisions) {
  auto const backward =
      resolve_integration(scalar_history_fixture::rate_binding("solid"));
  auto const forward = resolve_integration(
      scalar_history_fixture::rate_binding("solid", "forward-euler"));
  auto const other =
      resolve_integration(scalar_history_fixture::rate_binding("other"));
  auto const key = fixture_key(backward);
  ScalarHistory host{1, key, fixture_kernel(backward), {1.0, 3.0}};
  auto const original = host.evaluate(0, 0.25, 0.2);
  // Leave point 1 untouched during A → B → A. A new evaluation would
  // invalidate its candidate independently of the plan change.
  auto const untouched = host.evaluate(1, 0.25, 0.2);
  host.rebind(fixture_key(forward), fixture_kernel(forward));
  EXPECT_FALSE(host.commit(original));
  auto const explicit_step = host.evaluate(0, 0.25, 0.2);
  EXPECT_NE(explicit_step.state, original.state);
  host.rebind(key, fixture_kernel(backward));
  EXPECT_FALSE(host.commit(untouched));
  EXPECT_DOUBLE_EQ(host.committed[1], 3.0);
  EXPECT_FALSE(host.commit(explicit_step));
  auto const current = host.evaluate(0, 0.5, 0.2);
  EXPECT_FALSE(host.commit(original));

  // Even a matching generation cannot authorize another source, scheme or
  // instance.
  for (auto const &stale_key : {fixture_key(backward, "rate-v0"),
                                fixture_key(forward), fixture_key(other)}) {
    auto stale = current;
    stale.kernel = stale_key;
    EXPECT_FALSE(host.commit(stale));
  }
  EXPECT_DOUBLE_EQ(host.committed[0], 1.0);
  ASSERT_TRUE(host.commit(current));
  EXPECT_DOUBLE_EQ(host.committed[0], current.state);
}
