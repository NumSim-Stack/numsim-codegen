#include "matlaw_test.h"
#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/physics_ir/integration.h>
#include <numsim_codegen/targets/numsim_material.h>

namespace numsim::codegen::physics_ir {
namespace {
material_instance decay(bool switching = false) {
  ConstitutiveModel m("Decay");
  auto k = m.add_parameter("k", 1.7);
  auto t = m.add_scalar_input("temperature");
  auto x = m.add_scalar_state_variable(
      "x", tenscas::make_expression<tenscas::scalar_constant>(1.));
  auto rate = t - k * x.current;
  if (switching)
    rate = t - tenscas::abs(k * x.current);
  m.add_scalar_evolution_equation(x, rate);
  m.add_output("response", 2 * x.current + t);
  return {"solid", m, {{"temperature", {"T"}}}, "point"};
}

TEST(IntegrationPlan, DefaultsAndArtifactAreStableAcrossSwitches) {
  auto i = decay();
  auto source = i.model.emit_compute_function();
  auto hash = i.model.evolution_equations().front().rate.get().value_hash();
  auto a = resolve_integration(i);
  ASSERT_TRUE(a.solver);
  EXPECT_EQ(a.solver->tol, NewtonOptions{}.tol);
  EXPECT_EQ(a.solver->max_iter, NewtonOptions{}.max_iter);
  EXPECT_EQ(a.required_history, std::vector<std::string>{"x_old"});
  auto key = a.kernel_key(source, "standalone-v1");
  i.integration.scheme = "forward-euler";
  auto b = resolve_integration(i);
  EXPECT_FALSE(b.solver);
  EXPECT_THROW((void)b.passthrough_model(), std::invalid_argument);
  EXPECT_THROW((void)a.passthrough_model(), std::invalid_argument);
  EXPECT_NE(key, b.kernel_key(source, "standalone-v1"));
  EXPECT_NE(a.emit_compute_function(), b.emit_compute_function());
  i.integration.scheme = "backward-euler";
  auto again = resolve_integration(i);
  EXPECT_EQ(again.canonical_plan(), a.canonical_plan());
  EXPECT_EQ(again.emit_compute_function(), a.emit_compute_function());
  EXPECT_EQ(key, again.kernel_key(source, "standalone-v1"));
  EXPECT_EQ(source, i.model.emit_compute_function());
  EXPECT_EQ(hash,
            i.model.evolution_equations().front().rate.get().value_hash());
  EXPECT_FALSE(i.model.local_newton_enabled());
  i.integration.solver = NewtonOptions{.tol = 1e-8, .max_iter = 12};
  auto tuned = resolve_integration(i);
  EXPECT_EQ(tuned.solver->max_iter, 12);
  EXPECT_NE(key, tuned.kernel_key(source, "standalone-v1"));
  EXPECT_NE(tuned.emit_compute_function(), a.emit_compute_function());
  i.integration = {};
  i.parameters["k"] = 2.;
  EXPECT_NE(key, resolve_integration(i).kernel_key(source, "standalone-v1"));
}

TEST(IntegrationPlan, DerivativesUseTheSelectedUpdateAtFixedHistory) {
  auto a = decay(), b = a;
  b.id = "other";
  b.integration.scheme = "forward-euler";
  std::array bindings{a, b};
  std::array demands{
      derivative_request{"solid", "response", "T", derivative_kind::effective},
      derivative_request{"other", "response", "T", derivative_kind::effective},
      derivative_request{"other", "response", "T"}};
  auto p = plan_derivatives(bindings, demands);
  ASSERT_EQ(p.blocks.size(), 3u);
  EXPECT_EQ(p.blocks[0].scheme, "backward-euler");
  EXPECT_EQ(p.blocks[1].scheme, "forward-euler");
  tenscas::scalar_evaluator<double> ev;
  ev.set(std::get<scalar>(p.state.at({"solid", "dt"})), 0.2);
  ev.set(std::get<scalar>(p.state.at({"other", "dt"})), 0.3);
  auto eval = [&](std::size_t n) {
    return ev.apply(std::get<scalar>(p.blocks[n].value));
  };
  EXPECT_NEAR(eval(0), 1 + 2 * 0.2 / (1 + 1.7 * 0.2), 1e-12);
  EXPECT_NEAR(eval(1), 1 + 2 * 0.3, 1e-12);
  EXPECT_DOUBLE_EQ(eval(2), 1.);
}

TEST(IntegrationPlan, GroupOverridesAreTransitiveAndCanonical) {
  ConstitutiveModel m("Groups");
  auto zero = tenscas::make_expression<tenscas::scalar_constant>(0.);
  auto a = m.add_scalar_state_variable("a", zero);
  auto b = m.add_scalar_state_variable("b", zero);
  auto c = m.add_scalar_state_variable("c", zero);
  auto d = m.add_scalar_state_variable("d", zero);
  m.add_scalar_evolution_equation(c, -c.current);
  m.add_scalar_evolution_equation(b, c.current);
  m.add_scalar_evolution_equation(a, b.current);
  m.add_scalar_evolution_equation(d, a.previous - d.current);
  material_instance i{"first", m, {}, "point"};
  auto source = i.model.emit_compute_function();
  i.integration.equation_schemes = {{"a", "forward-euler"}};
  auto p = resolve_integration(i);
  EXPECT_EQ(p.scheme, "mixed");
  EXPECT_TRUE(p.solver);
  EXPECT_THROW((void)p.passthrough_model(), std::invalid_argument);
  for (auto name : {"a", "b", "c"})
    EXPECT_EQ(p.equation_schemes.at(name), "forward-euler");
  EXPECT_EQ(p.equation_schemes.at("d"), "backward-euler");
  auto key = p.kernel_key(source, "standalone");
  i.integration.equation_schemes = {{"c", "forward-euler"}};
  auto same = resolve_integration(i);
  EXPECT_EQ(same.kernel_key(source, "standalone"), key);
  EXPECT_EQ(same.emit_compute_function(), p.emit_compute_function());
  i.integration.equation_schemes = {{"d", "forward-euler"}};
  auto swapped = resolve_integration(i);
  EXPECT_EQ(swapped.scheme, "mixed");
  EXPECT_NE(swapped.kernel_key(source, "standalone"), key);
  i.integration.scheme = "forward-euler";
  i.integration.equation_schemes = {{"d", "backward-euler"}};
  EXPECT_EQ(resolve_integration(i).canonical_plan(), p.canonical_plan());
  EXPECT_EQ(i.model.emit_compute_function(), source);
  i.integration.equation_schemes.clear();
  auto all = resolve_integration(i);
  EXPECT_FALSE(all.solver);
  EXPECT_EQ(all.emit_compute_function().find("for ("), std::string::npos);
  i.integration.solver = NewtonOptions{};
  EXPECT_THROW((void)resolve_integration(i), std::invalid_argument);
  i.integration = {};
  i.integration.source = "law:21";
  i.integration.equation_schemes = {{"a", "forward-euler"},
                                    {"c", "backward-euler"}};
  try {
    (void)resolve_integration(i);
    FAIL() << "conflicting group overrides accepted";
  } catch (std::invalid_argument const &e) {
    EXPECT_NE(std::string(e.what()).find("law:21"), std::string::npos);
  }
  i.integration.equation_schemes = {{"a_old", "forward-euler"}};
  EXPECT_THROW((void)resolve_integration(i), std::invalid_argument);
  i.integration.equation_schemes = {{"a", "bogus"}};
  EXPECT_THROW((void)resolve_integration(i), std::invalid_argument);
}

TEST(IntegrationPlan, MixedDerivativesUseTheSameHistoryAndMethodsAsTheKernel) {
  ConstitutiveModel m("Mixed");
  auto t = m.add_scalar_input("temperature");
  auto zero = tenscas::make_expression<tenscas::scalar_constant>(0.);
  auto x = m.add_scalar_state_variable("x", zero);
  auto y = m.add_scalar_state_variable("y", zero);
  auto z = m.add_scalar_state_variable("z", zero);
  m.add_scalar_evolution_equation(x, t * y.current);
  m.add_scalar_evolution_equation(y, x.current);
  m.add_scalar_evolution_equation(z, t - z.current);
  m.add_output("response", x.current + y.current + z.current + t);
  m.add_output("independent", z.current);
  material_instance i{"solid", m, {{"temperature", {"T"}}}, "point"};
  i.integration.equation_schemes["y"] = "forward-euler";
  std::array requests{
      derivative_request{"solid", "response", "T", derivative_kind::effective},
      derivative_request{"solid", "response", "T"}};
  auto p = plan_derivatives(std::array{i}, requests);
  EXPECT_EQ(p.blocks[0].scheme, "mixed");
  tenscas::scalar_evaluator<double> ev;
  ev.set(std::get<scalar>(p.state.at({"solid", "dt"})), 0.2);
  ev.set(std::get<scalar>(p.state.at({"solid", "y_old"})), 3.);
  auto response = [](double u) {
    return (2. + 0.2 * u * 3.) + (3. + 0.2 * 2.) + (4. + 0.2 * u) / 1.2 + u;
  };
  constexpr double h = 1e-5;
  EXPECT_NEAR(ev.apply(std::get<scalar>(p.blocks[0].value)),
              (response(1. + h) - response(1. - h)) / (2 * h), 1e-9);
  EXPECT_DOUBLE_EQ(ev.apply(std::get<scalar>(p.blocks[1].value)), 1.);

  // An unrelated coupled implicit solve must not block the explicit block.
  i.integration.equation_schemes = {{"z", "forward-euler"}};
  EXPECT_THROW((void)plan_derivatives(std::array{i}, requests),
               std::invalid_argument);
  requests[0].output = "independent";
  auto independent = plan_derivatives(std::array{i}, requests);
  ev.set(std::get<scalar>(independent.state.at({"solid", "dt"})), 0.3);
  EXPECT_NEAR(ev.apply(std::get<scalar>(independent.blocks[0].value)), 0.3,
              1e-12);
}

TEST(IntegrationPlan, RejectsInvalidSelectionsAtTheSource) {
  auto reject = [](material_instance i) {
    i.integration.source = "law:17";
    try {
      (void)resolve_integration(i);
      FAIL() << "expected rejection";
    } catch (std::invalid_argument const &e) {
      EXPECT_NE(std::string(e.what()).find("law:17"), std::string::npos);
    }
  };
  auto i = decay();
  i.history.clear();
  reject(i);
  i = decay();
  i.integration.scheme = "radial-return";
  reject(i);
  i = decay();
  i.integration.constraint = "complementarity";
  reject(i);
  i = decay();
  i.integration.reduction = "radial-return";
  reject(i);
  i = decay();
  i.integration.solver = NewtonOptions{.tol = 0.};
  reject(i);
  i.integration.solver = NewtonOptions{.max_iter = -1};
  reject(i);
  i.integration.solver = NewtonOptions{};
  i.integration.scheme = "forward-euler";
  reject(i);
  i = decay(true);
  i.integration.scheme = "forward-euler";
  reject(i);
}

TEST(IntegrationPlan, DiscreteResidualBypassesTimeDiscretization) {
  ConstitutiveModel m("Return");
  auto E = m.add_tensor_input("strain", 3, 2);
  auto z = m.add_scalar_state_variable(
      "z", tenscas::make_expression<tenscas::scalar_constant>(0.));
  m.add_scalar_residual_equation(z, z.current - z.previous - tenscas::trace(E));
  material_instance i{"return", m, {{"strain", {"E", 3, 2}}}, "ip"};
  auto p = resolve_integration(i);
  EXPECT_EQ(p.scheme, "discrete-residual");
  EXPECT_TRUE(p.passthrough_model().evolution_equations().empty());
  EXPECT_TRUE(p.passthrough_model().parameters().empty());
  ASSERT_EQ(p.passthrough_model().residual_equations().size(), 1u);
  EXPECT_EQ(p.passthrough_model().residual_equations().front().residual,
            m.residual_equations().front().residual);
  i.integration.equation_schemes["z"] = "backward-euler";
  EXPECT_THROW((void)resolve_integration(i), std::invalid_argument);
  i.integration.equation_schemes.clear();
  i.integration.scheme = "backward-euler";
  EXPECT_THROW((void)resolve_integration(i), std::invalid_argument);
}

TEST(IntegrationPlan, StatelessMatLawRetainsItsGeneratedFiles) {
  auto law = matlaw::bind_material(
      matlaw::test::read_file("examples/matlaw/neo_hooke.matlaw"));
  ASSERT_TRUE(law.material);
  auto original = law.material->lower();
  ASSERT_TRUE(original.ok());
  material_instance i{
      "law", *original.model, {{"deformation_gradient", {"F", 3, 2}}}};
  auto p = resolve_integration(i);
  EXPECT_EQ(p.scheme, "stateless");
  EXPECT_TRUE(p.required_history.empty());
  auto a = NumSimMaterialTarget{}.emit(*original.model);
  auto b = NumSimMaterialTarget{}.emit(p.passthrough_model());
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t n = 0; n < a.size(); ++n)
    EXPECT_EQ(a[n].contents, b[n].contents);
  i.integration.scheme = "forward-euler";
  EXPECT_THROW((void)resolve_integration(i), std::invalid_argument);
}
} // namespace
} // namespace numsim::codegen::physics_ir
