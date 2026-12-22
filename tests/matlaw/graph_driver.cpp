#include "be/kernel.h"
#include "be/alias.h"
#include "coupled/kernel.h"
#include "coupled/alias.h"
#include "fe/kernel.h"
#include "fe/alias.h"
#include "mixed/kernel.h"
#include "mixed/alias.h"

#include "graph_be/point.h"
#include "graph_be/alias.h"
#include "graph_coupled/point.h"
#include "graph_coupled/alias.h"
#include "graph_extreme/point.h"
#include "graph_extreme/alias.h"
#include "graph_fe/point.h"
#include "graph_fe/alias.h"
#include "graph_mixed/point.h"
#include "graph_mixed/alias.h"
#include "graph_retry/point.h"
#include "graph_retry/alias.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <numsim-materials/core/material_base.h>
#include <numsim-materials/core/traits.h>
#include <numsim-materials/driver/external_state_source.h>
#include <numsim-materials/driver/material_point.h>
#include <numsim-materials/report/property_columns.h>

namespace {

namespace nm = numsim::materials;
using traits = nm::material_policy_default;
using source = nm::external_scalar_source<traits>;
using point_type = nm::material_point<traits>;

constexpr double dt = 0.5;
constexpr double tau = 2.;
constexpr double E = 10.;
constexpr double h = 1e-5;
constexpr double tolerance = 1e-10;
constexpr double difference_tolerance = 1e-8;

class square_stress final : public nm::material_base<square_stress, traits> {
  using base = nm::material_base<square_stress, traits>;

public:
  template <typename... Args>
  explicit square_stress(Args &&...args)
      : base(std::forward<Args>(args)...),
        stress_(add_input<double>("law", "stress", nm::EdgeKind::Global)),
        square_(add_output<double>("value")) {
    add_callback(&square_stress::compute, square_)
        .reads(stress_)
        .partials(square_, stress_);
  }

private:
  void compute() {
    auto const stress = stress_.get();
    square_ = stress * stress;
    if (want_partial(square_, stress_))
      partial(square_, stress_) = 2. * stress;
  }

  nm::input_property<double> const &stress_;
  double &square_;
};

traits::ParameterHandler named(std::string const &name) {
  traits::ParameterHandler parameters;
  parameters.insert<std::string>("name", name);
  return parameters;
}

template <class Material>
point_type make_point(nm::material_context<traits> &context,
                      bool downstream = false) {
  auto strain = named("strain");
  auto clock = named("clock");
  context.create<source>(strain);
  context.create<source>(clock);
  auto law = named("law");
  law.insert<std::string>("time_source", "clock::state");
  context.create<Material>(law);
  if (downstream) {
    auto square = named("square");
    context.create<square_stress>(square);
  }
  context.finalize();

  traits::ParameterHandler parameters;
  parameters.insert<std::vector<std::string>>("inputs", {"strain", "clock"});
  return point_type{context, parameters};
}

void evaluate(point_type &point, double old_strain, double strain,
              double time = 0., double increment = dt) {
  point.input<source>("strain").bind(old_strain, strain);
  point.input<source>("clock").bind(time, time + increment);
  point.evaluate();
}

template <std::size_t States> struct trial_result {
  std::array<double, 1> outputs{};
  std::array<double, States> state{};
  double tangent{};
};

template <class Evaluate, std::size_t States>
trial_result<States> run_kernel(Evaluate kernel, double strain,
                                std::array<double, States> const &committed) {
  trial_result<States> result;
  kernel({strain}, committed, dt, result.outputs, result.state, result.tangent);
  return result;
}

TEST(MatlawMaterialGraph, BackwardEulerRelaxationComposesAndReplays) {
  nm::material_context<traits> context;
  auto point = make_point<graph_be::material<traits>>(context, true);
  auto const &q = point.history<double>("law", "q");
  auto const &stress = point.output<double>("law::stress");
  auto const &square = point.output<double>("square::value");
  auto const &tangent = point.derivative<double>("law::stress", "strain");
  auto const &square_tangent =
      point.derivative<double>("square::value", "strain");
  nm::report::property_columns<traits> const columns(
      context, {{"q", "law::q"},
                {"stress", "law::stress"},
                {"residual", "law::residual_q"},
                {"iterations", "law::iterations"}});

  constexpr double q0 = 0.125, first_strain = 0.8, next_strain = 1.1;
  ASSERT_EQ(point.history_width(), 1u);
  EXPECT_DOUBLE_EQ(q.old_value(), q0);
  EXPECT_DOUBLE_EQ(q.new_value(), q0);
  auto const q1 = (tau * q0 + dt * first_strain) / (tau + dt);
  evaluate(point, 0., first_strain);
  EXPECT_NEAR(q.new_value(), q1, tolerance);
  EXPECT_NEAR(stress, E * (first_strain - q1), tolerance);
  EXPECT_NEAR(tangent, E * tau / (tau + dt), tolerance);

  auto const reported = columns.values();
  EXPECT_DOUBLE_EQ(reported[0], q.new_value());
  EXPECT_DOUBLE_EQ(reported[1], stress);
  EXPECT_NEAR(reported[2], 0., tolerance);
  EXPECT_GT(reported[3], 0.);

  point.accept();
  auto const checkpoint = point.checkpoint();
  evaluate(point, first_strain, next_strain, dt);
  auto const second_stress = stress;
  auto const second_tangent = tangent;
  auto const reference = run_kernel(be::evaluate, next_strain, std::array{q1});
  EXPECT_NEAR(q.old_value(), q1, tolerance);
  EXPECT_NEAR(q.new_value(), reference.state[0], tolerance);
  EXPECT_NEAR(stress, reference.outputs[0], tolerance);
  EXPECT_NEAR(tangent, reference.tangent, tolerance);
  EXPECT_NEAR(square, stress * stress, tolerance);
  auto const second_square_tangent = square_tangent;
  EXPECT_NEAR(second_square_tangent, 2. * stress * tangent, tolerance);

  point.reset();
  EXPECT_DOUBLE_EQ(q.new_value(), q.old_value());
  evaluate(point, first_strain, next_strain + h, dt);
  auto const plus = std::array{stress, square};
  point.reset();
  evaluate(point, first_strain, next_strain - h, dt);
  EXPECT_NEAR(second_tangent, (plus[0] - stress) / (2. * h),
              difference_tolerance);
  EXPECT_NEAR(second_square_tangent, (plus[1] - square) / (2. * h),
              difference_tolerance);
  EXPECT_NEAR(q.old_value(), q1, tolerance);

  point.reset();
  evaluate(point, first_strain, next_strain, dt);
  EXPECT_DOUBLE_EQ(stress, second_stress);
  point.accept();
  EXPECT_NEAR(q.old_value(), reference.state[0], tolerance);

  nm::material_context<traits> other_context;
  auto other = make_point<graph_be::material<traits>>(other_context);
  auto const &other_q = other.history<double>("law", "q");
  EXPECT_DOUBLE_EQ(other_q.old_value(), q0);
  evaluate(other, 0., -0.5);
  other.accept();

  point.restore(checkpoint);
  EXPECT_NEAR(q.old_value(), q1, tolerance);
  EXPECT_NEAR(q.new_value(), q1, tolerance);
  evaluate(point, first_strain, next_strain, dt);
  EXPECT_DOUBLE_EQ(stress, second_stress);
  EXPECT_DOUBLE_EQ(square_tangent, second_square_tangent);
  EXPECT_NEAR(other_q.old_value(), (tau * q0 - dt * 0.5) / (tau + dt),
              tolerance);
}

TEST(MatlawMaterialGraph, CoupledNewtonAndTangentMatchKernel) {
  nm::material_context<traits> context;
  auto point = make_point<graph_coupled::material<traits>>(context);
  auto const &q = point.history<double>("law", "q");
  auto const &r = point.history<double>("law", "r");
  auto const &stress = point.output<double>("law::stress");
  auto const &tangent = point.derivative<double>("law::stress", "strain");

  constexpr std::array committed{0.125, 0.25};
  constexpr double strain = 0.8;
  evaluate(point, 0., strain);
  auto const reference = run_kernel(coupled::evaluate, strain, committed);
  EXPECT_NEAR(q.new_value(), reference.state[0], tolerance);
  EXPECT_NEAR(r.new_value(), reference.state[1], tolerance);
  EXPECT_NEAR(stress, reference.outputs[0], tolerance);
  EXPECT_GT(point.output<double>("law::iterations"), 1.);

  // Solve the two-by-two linearization at the converged state.
  constexpr double alpha = dt / tau, diagonal = 1. + alpha;
  auto const dq =
      alpha * diagonal / (diagonal * diagonal - alpha * alpha * q.new_value());
  auto const dr = 2. * alpha * q.new_value() * dq / diagonal;
  EXPECT_NEAR(tangent, E * (1. - dq - 0.25 * dr), tolerance);
  auto const trial_tangent = tangent;

  point.reset();
  evaluate(point, 0., strain + h);
  auto const plus = stress;
  point.reset();
  evaluate(point, 0., strain - h);
  EXPECT_NEAR(trial_tangent, (plus - stress) / (2. * h), difference_tolerance);
  auto const kernel_plus = run_kernel(coupled::evaluate, strain + h, committed);
  auto const kernel_minus =
      run_kernel(coupled::evaluate, strain - h, committed);
  EXPECT_NEAR(trial_tangent,
              (kernel_plus.outputs[0] - kernel_minus.outputs[0]) / (2. * h),
              difference_tolerance);
  EXPECT_DOUBLE_EQ(q.old_value(), committed[0]);
  EXPECT_DOUBLE_EQ(r.old_value(), committed[1]);
}

TEST(MatlawMaterialGraph, SingularTrialCutsBackFromCommittedState) {
  nm::material_context<traits> context;
  auto point = make_point<graph_retry::material<traits>>(context);
  auto const &q = point.history<double>("law", "q");
  auto const &stress = point.output<double>("law::stress");
  auto const &tangent = point.derivative<double>("law::stress", "strain");

  // The history report checks reachability even for a purely indirect load.
  EXPECT_TRUE(point.has_path("law::stress", "strain"));
  EXPECT_TRUE(point.has_path("law::stress", "clock"));
  evaluate(point, 0., 3., 0., 0.25);
  point.accept();
  EXPECT_DOUBLE_EQ(q.old_value(), 1.);
  EXPECT_THROW(evaluate(point, 3., 1., 0.25, 1.), nm::cutback_error);
  EXPECT_DOUBLE_EQ(q.old_value(), 1.);

  point.reset();
  EXPECT_DOUBLE_EQ(q.new_value(), q.old_value());
  evaluate(point, 3., 1., 0.25, 0.5);
  EXPECT_DOUBLE_EQ(stress, 3.);
  EXPECT_DOUBLE_EQ(tangent, 1.);
  point.accept();
  EXPECT_DOUBLE_EQ(q.old_value(), 3.);
}

TEST(MatlawMaterialGraph, MissingPartialDoesNotDisableOtherOutputs) {
  nm::material_context<traits> context;
  auto point = make_point<graph_extreme::material<traits>>(context);
  auto const &tangent = point.derivative<double>("law::good", "strain");
  evaluate(point, 0., 0.25);
  EXPECT_NEAR(tangent, dt / (1. + dt), tolerance);
  EXPECT_TRUE(std::isfinite(point.output<double>("law::y")));
  // CAS folds the coefficient of strain in dy/dstrain to infinity.
  EXPECT_THROW(point.derivative<double>("law::y", "strain"), std::logic_error);
}

TEST(MatlawMaterialGraph, ForwardEulerMatchesKernel) {
  nm::material_context<traits> context;
  auto point = make_point<graph_fe::material<traits>>(context);
  auto const &q = point.history<double>("law", "q");
  auto const &tangent = point.derivative<double>("law::stress", "strain");

  constexpr double strain = 0.8;
  evaluate(point, 0., strain);
  auto const reference = run_kernel(fe::evaluate, strain, std::array{0.125});
  EXPECT_NEAR(q.new_value(), reference.state[0], tolerance);
  EXPECT_NEAR(point.output<double>("law::stress"), reference.outputs[0],
              tolerance);
  EXPECT_NEAR(tangent, reference.tangent, tolerance);
}

TEST(MatlawMaterialGraph, MixedMethodsReadTheCommittedSnapshot) {
  nm::material_context<traits> context;
  auto point = make_point<graph_mixed::material<traits>>(context);
  auto const &response = point.output<double>("law::response");
  auto const &tangent = point.derivative<double>("law::response", "strain");

  constexpr std::array committed{0.125, 0.25, 0.5};
  constexpr double strain = 0.75;
  point.load_history(committed);
  evaluate(point, 0., strain);
  auto const reference = run_kernel(mixed::evaluate, strain, committed);
  EXPECT_NEAR(point.history<double>("law", "q").new_value(), reference.state[0],
              tolerance);
  EXPECT_NEAR(point.history<double>("law", "r").new_value(), reference.state[1],
              tolerance);
  EXPECT_NEAR(point.history<double>("law", "s").new_value(), reference.state[2],
              tolerance);
  EXPECT_NEAR(response, reference.outputs[0], tolerance);
  EXPECT_NEAR(tangent, dt / tau, tolerance);
  point.reset();
  evaluate(point, 0., strain + h);
  auto const plus = response;
  point.reset();
  evaluate(point, 0., strain - h);
  EXPECT_NEAR(tangent, (plus - response) / (2. * h), difference_tolerance);
}

} // namespace
