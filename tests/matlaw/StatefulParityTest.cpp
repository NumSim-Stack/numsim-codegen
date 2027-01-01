#include "stateful_examples.h"
#include <gtest/gtest.h>

#include <numsim_codegen/matlaw/stateful.h>
#include <numsim_codegen/physics_ir/integration.h>

namespace numsim::codegen::matlaw {
namespace {

using physics_ir::material_instance;
using physics_ir::resolve_integration;

TEST(StatefulParity, RelaxationMatchesHandwrittenEulerKernels) {
  auto parsed = bind_stateful(test::relaxation);
  ASSERT_TRUE(parsed.ok()) << (parsed.diagnostics.empty()
                                   ? std::string{}
                                   : format_diagnostic(
                                         parsed.diagnostics.front()));

  ConstitutiveModel model("Relaxation");
  auto strain = model.add_scalar_input("strain");
  auto tau = model.add_parameter("tau", 2.);
  auto stiffness = model.add_parameter("E", 10.);
  auto initial = tenscas::make_expression<tenscas::scalar_constant>(0.125);
  auto q = model.add_scalar_state_variable("q", initial);
  model.add_scalar_evolution_equation(q, (strain - q.current) / tau);
  model.add_output("stress", stiffness * (strain - q.current));
  material_instance recipe{
      "Relaxation", model, {{"strain", {"strain"}}}, "Relaxation"};

  ASSERT_EQ(parsed.instance->model.state_variables().size(), 1u);
  auto const &actual_initial = std::get<physics_ir::scalar>(
      parsed.instance->model.state_variables()[0].initial_value);
  EXPECT_EQ(actual_initial, initial);

  for (std::string const scheme : {"backward-euler", "forward-euler"}) {
    SCOPED_TRACE(scheme);
    // The default plan uses backward Euler.
    if (scheme == "forward-euler")
      parsed.instance->integration.scheme = scheme;
    recipe.integration.scheme = scheme;
    auto actual = resolve_integration(*parsed.instance);
    auto expected = resolve_integration(recipe);
    EXPECT_EQ(actual.scheme, scheme);
    EXPECT_EQ(actual.required_history, std::vector<std::string>{"q_old"});
    EXPECT_EQ(actual.canonical_plan(), expected.canonical_plan());
    EXPECT_EQ(actual.emit_compute_function(), expected.emit_compute_function());
  }
}

TEST(StatefulParity, CommittedStateDoesNotCoupleRateSchemes) {
  auto parsed = bind_stateful(test::coupled);
  ASSERT_TRUE(parsed.ok()) << (parsed.diagnostics.empty()
                                   ? std::string{}
                                   : format_diagnostic(
                                         parsed.diagnostics.front()));

  ConstitutiveModel model("Coupled");
  auto strain = model.add_scalar_input("strain");
  auto tau = model.add_parameter("tau", 2.);
  auto initial = tenscas::make_expression<tenscas::scalar_constant>(0.125);
  auto zero = tenscas::make_expression<tenscas::scalar_constant>(0.);
  auto q = model.add_scalar_state_variable("q", initial);
  auto r = model.add_scalar_state_variable("r", zero);
  auto s = model.add_scalar_state_variable("s", zero);
  model.add_scalar_evolution_equation(q, (strain - q.current) / tau);
  model.add_scalar_evolution_equation(r, (q.current - r.current) / tau);
  model.add_scalar_evolution_equation(s, (q.previous - s.current) / tau);
  model.add_output("response", q.current + r.current + s.current);
  material_instance recipe{
      "Coupled", model, {{"strain", {"strain"}}}, "Coupled"};

  parsed.instance->integration.equation_schemes = {{"r", "forward-euler"}};
  recipe.integration.equation_schemes = {{"q", "forward-euler"}};
  auto actual = resolve_integration(*parsed.instance);
  auto expected = resolve_integration(recipe);
  EXPECT_EQ(actual.scheme, "mixed");
  EXPECT_EQ(actual.equation_schemes.at("q"), "forward-euler");
  EXPECT_EQ(actual.equation_schemes.at("r"), "forward-euler");
  EXPECT_EQ(actual.equation_schemes.at("s"), "backward-euler");
  EXPECT_EQ(actual.required_history,
            (std::vector<std::string>{"q_old", "r_old", "s_old"}));
  EXPECT_EQ(actual.canonical_plan(), expected.canonical_plan());
  EXPECT_EQ(actual.emit_compute_function(), expected.emit_compute_function());

  auto &schemes = parsed.instance->integration.equation_schemes;
  schemes.emplace("q", "backward-euler");
  EXPECT_THROW((void)resolve_integration(*parsed.instance),
               std::invalid_argument);
  schemes = {{"q_old", "forward-euler"}};
  EXPECT_THROW((void)resolve_integration(*parsed.instance),
               std::invalid_argument);
  schemes = {{"q", "invalid"}};
  EXPECT_THROW((void)resolve_integration(*parsed.instance),
               std::invalid_argument);
}

} // namespace
} // namespace numsim::codegen::matlaw
