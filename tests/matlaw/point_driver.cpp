#include "be/point.h"
#include "be/alias.h"
#include "retry/point.h"
#include "retry/alias.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include <numsim-materials/core/traits.h>
#include <numsim-materials/driver/external_state_source.h>
#include <numsim-materials/driver/material_point.h>

namespace {

namespace nm = numsim::materials;
using traits = nm::material_policy_default;
using source = nm::external_scalar_source<traits>;
using point_type = nm::material_point<traits>;

traits::ParameterHandler named(std::string const &name) {
  traits::ParameterHandler parameters;
  parameters.insert<std::string>("name", name);
  return parameters;
}

double evaluate(point_type &point, double old_strain, double strain,
                double old_time, double dt) {
  point.input<source>("strain").bind(old_strain, strain);
  point.input<source>("clock").bind(old_time, old_time + dt);
  point.evaluate();
  return point.output<double>("relaxation::stress");
}

TEST(MatlawMaterialPoint, RelaxationHistoryAndEffectiveTangent) {
  nm::material_context<traits> context;
  auto strain_parameters = named("strain");
  auto clock = named("clock");
  context.create<source>(strain_parameters);
  context.create<source>(clock);
  auto law = named("relaxation");
  law.insert<std::string>("time_source", "clock::state");
  context.create<be::material<traits>>(law);
  context.finalize();

  traits::ParameterHandler parameters;
  parameters.insert<std::vector<std::string>>("inputs", {"strain", "clock"});
  point_type point{context, parameters};
  auto const &q = point.history<double>("relaxation", "q");
  auto const &tangent =
      point.derivative<double>("relaxation::stress", "strain");
  EXPECT_EQ(q.old_value(), 0.125);
  EXPECT_EQ(q.new_value(), 0.125);
  EXPECT_EQ(point.history_width(), 1u);

  constexpr double E = 10.0, tau = 2.0, dt = 0.5;
  auto const step = [](double previous, double strain, double increment) {
    return (previous + increment / tau * strain) / (1.0 + increment / tau);
  };
  auto const q1 = step(0.125, 0.8, dt);
  EXPECT_NEAR(evaluate(point, 0.0, 0.8, 0.0, dt), E * (0.8 - q1), 1e-12);
  EXPECT_NEAR(q.new_value(), q1, 1e-12);
  EXPECT_EQ(q.old_value(), 0.125);
  EXPECT_NEAR(tangent, E / (1.0 + dt / tau), 1e-12);
  point.accept();
  EXPECT_NEAR(q.old_value(), q1, 1e-12);

  auto const q2 = step(q1, 1.1, dt);
  auto const stress = evaluate(point, 0.8, 1.1, dt, dt);
  EXPECT_NEAR(stress, E * (1.1 - q2), 1e-12);
  EXPECT_NEAR(q.new_value(), q2, 1e-12);
  point.reset();
  EXPECT_DOUBLE_EQ(q.new_value(), q.old_value());

  constexpr double h = 1e-6;
  auto const plus = evaluate(point, 0.8, 1.1 + h, dt, dt);
  auto const minus = evaluate(point, 0.8, 1.1 - h, dt, dt);
  EXPECT_NEAR((plus - minus) / (2 * h), tangent, 1e-8);
  EXPECT_NEAR(q.old_value(), q1, 1e-12);

  point.reset();
  EXPECT_THROW(evaluate(point, 0.8, 1.1, dt, 0.0), std::invalid_argument);
  EXPECT_NEAR(q.old_value(), q1, 1e-12);
  EXPECT_DOUBLE_EQ(q.new_value(), q.old_value());

  point.reset();
  EXPECT_DOUBLE_EQ(evaluate(point, 0.8, 1.1, dt, dt), stress);
  EXPECT_NEAR(q.new_value(), q2, 1e-12);
  point.accept();
  EXPECT_NEAR(q.old_value(), q2, 1e-12);
}

TEST(MatlawMaterialPoint, SingularStepCanBeRetriedFromCommittedHistory) {
  nm::material_context<traits> context;
  auto in = named("strain");
  auto time_params = named("clock");
  context.create<source>(in);
  context.create<source>(time_params);
  auto law = named("relaxation");
  law.insert<std::string>("time_source", "clock::state");
  context.create<retry::material<traits>>(law);
  context.finalize();
  traits::ParameterHandler parameters;
  parameters.insert<std::vector<std::string>>("inputs", {"strain", "clock"});
  point_type point{context, parameters};
  auto const &q = point.history<double>("relaxation", "q");
  EXPECT_THROW(evaluate(point, 0., 1., 0., 1.), nm::cutback_error);
  point.reset();
  EXPECT_DOUBLE_EQ(q.old_value(), 0.);
  EXPECT_DOUBLE_EQ(evaluate(point, 0., 1., 0., 0.5), 1.);
  point.accept();
  EXPECT_DOUBLE_EQ(q.old_value(), 1.);
}
} // namespace
