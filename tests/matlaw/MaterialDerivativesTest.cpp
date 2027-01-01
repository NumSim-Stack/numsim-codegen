#include "matlaw_test.h"
#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/physics_ir/derivatives.h>

namespace numsim::codegen::physics_ir {
namespace {
constexpr auto total = derivative_kind::effective;
constexpr double h = 1e-6;

TEST(MaterialDerivatives, MixedBlocksMatchDirectionalDifferences) {
  ConstitutiveModel m("Thermal");
  auto T = m.add_scalar_input("temperature");
  auto E = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto g = m.add_tensor_input("gradient", 3, 1);
  m.add_output("entropy", 2 * tenscas::trace(E));
  m.add_output("stress", T * E);
  m.add_output("flux", -T * g);
  m.add_output("capacity", T * T);
  std::array instances{material_instance{"solid",
                                         m,
                                         {{"temperature", {"T"}},
                                          {"strain", {"E", 3, 2, true}},
                                          {"gradient", {"G", 3, 1}}}}};
  std::array requests{derivative_request{"solid", "entropy", "E"},
                      derivative_request{"solid", "stress", "T"},
                      derivative_request{"solid", "flux", "G"},
                      derivative_request{"solid", "capacity", "G"},
                      derivative_request{"solid", "capacity", "T"}};
  auto p = plan_derivatives(instances, requests);
  ASSERT_EQ(p.blocks.size(), 5u);
  EXPECT_TRUE(p.blocks[3].proven_zero);
  EXPECT_FALSE(p.blocks[4].proven_zero);
  auto strain = std::make_shared<tenscas::tensor_data<double, 3, 2>>();
  for (int j = 0; j < 9; ++j)
    strain->raw_data()[j] = 0.1 * (j + 1);
  tenscas::tensor_evaluator<double> ev;
  ev.set(std::get<tensor>(p.inputs.at("E")), strain);
  double t = 4;
  ev.set_scalar(std::get<scalar>(p.inputs.at("T")), t);
  auto eval = [&](std::size_t i) {
    return ev.apply(std::get<tensor>(p.blocks[i].value));
  };
  auto entropy = eval(0), stress = eval(1), flux = eval(2);
  for (int j = 0; j < 9; ++j) {
    double e = strain->raw_data()[j];
    double perturb = j % 4 == 0 ? h : 0.;
    EXPECT_NEAR(entropy->raw_data()[j],
                (2 * (e + perturb) - 2 * (e - perturb)) / (2 * h), 1e-8);
    EXPECT_NEAR(stress->raw_data()[j], ((t + h) * e - (t - h) * e) / (2 * h),
                1e-8);
    EXPECT_NEAR(flux->raw_data()[j],
                (-t * (e + perturb) + t * (e - perturb)) / (2 * h), 1e-8);
  }
}

TEST(MaterialDerivatives, TwoNeoHookeInstancesShareOnlyTheMappedGradient) {
  auto text = matlaw::test::read_file("examples/matlaw/neo_hooke.matlaw");
  auto binding = matlaw::bind_material(text);
  ASSERT_TRUE(binding.material);
  auto recipe = binding.material->lower();
  ASSERT_TRUE(recipe.ok());
  material_instance a{
      "matrix", *recipe.model, {{"deformation_gradient", {"F", 3, 2}}}};
  auto b = a;
  b.id = "inclusion";
  b.parameters = {{"p_mu", 8}, {"p_lambda", 15}};
  std::array instances{a, b};
  std::array requests{derivative_request{"matrix", "stress", "F", total},
                      derivative_request{"inclusion", "stress", "F", total}};
  auto p = plan_derivatives(instances, requests);
  ASSERT_EQ(p.inputs.size(), 1u);
  auto f = std::make_shared<tenscas::tensor_data<double, 3, 2>>();
  std::fill_n(f->raw_data(), 9, 0.);
  f->raw_data()[0] = 1.2;
  f->raw_data()[4] = f->raw_data()[8] = 1;
  tenscas::tensor_evaluator<double> ev;
  ev.set(std::get<tensor>(p.inputs.at("F")), f);
  auto A = std::get<tensor>(p.blocks.at(0).value);
  auto B = std::get<tensor>(p.blocks.at(1).value);
  auto sum = ev.apply(A + B);
  auto stress = [](double x) {
    return 12 * (x - 1 / x) + 22.5 * std::log(x) / x;
  };
  EXPECT_NEAR(sum->raw_data()[0], (stress(1.2 + h) - stress(1.2 - h)) / (2 * h),
              1e-7);
  EXPECT_NEAR(ev.apply(B)->raw_data()[0], 2 * ev.apply(A)->raw_data()[0],
              1e-10);
  EXPECT_EQ(recipe.model->parameters().front().default_value, 4);
}

material_instance kinetic(bool implicit) {
  ConstitutiveModel m("Kinetics");
  auto t = m.add_scalar_input("temperature");
  auto zero = tenscas::make_expression<tenscas::scalar_constant>(0.);
  auto x = m.add_scalar_state_variable("x", zero);
  auto y = m.add_scalar_state_variable("y", zero);
  if (implicit)
    m.add_scalar_evolution_equation(x, t - x.current);
  else {
    auto step = m.add_parameter("step", 0.25);
    m.add_scalar_update_equation(x, x.previous + step * (t - x.previous));
  }
  m.add_scalar_update_equation(y, y.previous + x.current * x.current);
  m.add_output("response", y.current + t);
  return {
      implicit ? "implicit" : "explicit", m, {{"temperature", {"T"}}}, "point"};
}

TEST(MaterialDerivatives, FixedHistoryIncludesPostUpdatesAndResolvedScheme) {
  std::array instances{kinetic(true), kinetic(false)};
  std::array requests{derivative_request{"implicit", "response", "T"},
                      derivative_request{"explicit", "response", "T", total},
                      derivative_request{"implicit", "response", "T", total}};
  auto p = plan_derivatives(instances, requests);
  EXPECT_EQ(p.blocks[1].scheme, "explicit-update");
  EXPECT_EQ(p.blocks[2].scheme, "backward-euler");
  EXPECT_EQ(p.blocks[2].history, "point");
  tenscas::scalar_evaluator<double> ev;
  ev.set(std::get<scalar>(p.inputs.at("T")), 4.);
  auto set = [&](std::string id, std::string name, double v) {
    ev.set(std::get<scalar>(p.state.at({id, name})), v);
  };
  set("implicit", "dt", 0.25);
  set("implicit", "x", (2. + 0.25 * 4) / 1.25);
  set("explicit", "x_old", 3.);
  auto value = [&](std::size_t i) {
    return ev.apply(std::get<scalar>(p.blocks.at(i).value));
  };
  EXPECT_DOUBLE_EQ(value(0), 1.);
  for (std::size_t i : {1u, 2u}) {
    auto solve = [&](double t) {
      double x = i == 1 ? 3. + 0.25 * (t - 3.) : (2. + 0.25 * t) / 1.25;
      return 7. + x * x + t;
    };
    EXPECT_NEAR(value(i), (solve(4 + h) - solve(4 - h)) / (2 * h), 1e-8);
  }
}

TEST(MaterialDerivatives, DiscreteResidualPropagatesThroughTensorHistory) {
  ConstitutiveModel m("Return");
  auto E = m.add_tensor_input("strain", 3, 2);
  auto z = m.add_scalar_state_variable(
      "z", tenscas::make_expression<tenscas::scalar_constant>(0.));
  auto a = m.add_tensor_state_variable(
      "a", 3, 2, tenscas::make_expression<tenscas::tensor_zero>(3, 2));
  m.add_scalar_residual_equation(z, 2 * z.current - z.previous - tenscas::trace(E));
  m.add_tensor_update_equation(a, a.previous + z.current * E);
  m.add_output("stress", a.current);
  std::array instances{
      material_instance{"solid", m, {{"strain", {"E", 3, 2}}}, "ip1"}};
  std::array requests{derivative_request{"solid", "stress", "E", total}};
  auto p = plan_derivatives(instances, requests);
  ASSERT_EQ(p.blocks.front().scheme, "discrete-residual");
  auto e = std::make_shared<tenscas::tensor_data<double, 3, 2>>();
  std::fill_n(e->raw_data(), 9, 0.);
  e->raw_data()[0] = 0.6;
  tenscas::tensor_evaluator<double> ev;
  ev.set(std::get<tensor>(p.inputs.at("E")), e);
  ev.set_scalar(std::get<scalar>(p.state.at({"solid", "z"})), 0.4);
  auto A = ev.apply(std::get<tensor>(p.blocks.front().value));
  auto stress = [](double x) { return 1.7 + x * (0.2 + x) / 2; };
  EXPECT_NEAR(A->raw_data()[0], (stress(0.6 + h) - stress(0.6 - h)) / (2 * h),
              1e-8);
  EXPECT_NEAR(A->raw_data()[4], 0.3, 1e-10);
}

TEST(MaterialDerivatives, CoupledSolveIsUnavailableRatherThanZero) {
  ConstitutiveModel m("Coupled");
  auto t = m.add_scalar_input("temperature");
  auto zero = tenscas::make_expression<tenscas::scalar_constant>(0.);
  auto x = m.add_scalar_state_variable("x", zero);
  auto y = m.add_scalar_state_variable("y", zero);
  m.add_scalar_evolution_equation(x, t - y.current);
  m.add_scalar_evolution_equation(y, x.current);
  m.add_output("response", y.current);
  std::array instances{
      material_instance{"a", m, {{"temperature", {"T"}}}, "point"}};
  std::array requests{derivative_request{"a", "response", "T"}};
  EXPECT_TRUE(plan_derivatives(instances, requests).blocks.front().proven_zero);
  requests[0].kind = total;
  EXPECT_THROW((void)plan_derivatives(instances, requests),
               std::invalid_argument);
}

TEST(MaterialDerivatives, RejectsUndeclaredAndWrongShapeUpdates) {
  auto i = kinetic(true);
  auto &m = i.model;
  auto extra = m.add_scalar_state_variable(
      "extra", tenscas::make_expression<tenscas::scalar_constant>(0.));
  m.add_scalar_update_equation(
      extra, tenscas::make_expression<tenscas::scalar>("ghost") * extra.previous);
  std::array r{derivative_request{"implicit", "response", "T", total}};
  EXPECT_THROW((void)plan_derivatives(std::array{i}, r), std::invalid_argument);
  auto j = kinetic(true);
  auto a = j.model.add_tensor_state_variable(
      "a", 3, 2, tenscas::make_expression<tenscas::tensor_zero>(3, 2));
  j.model.add_tensor_update_equation(
      a, tenscas::make_expression<tenscas::tensor_zero>(3, 1));
  EXPECT_THROW((void)plan_derivatives(std::array{j}, r), std::invalid_argument);
}

TEST(MaterialDerivatives, SingularBoundJacobianIsUnavailable) {
  ConstitutiveModel m("Singular");
  auto k = m.add_parameter("k", 1.);
  auto E = m.add_tensor_input("strain", 3, 2);
  auto z = m.add_scalar_state_variable(
      "z", tenscas::make_expression<tenscas::scalar_constant>(0.));
  m.add_scalar_residual_equation(z, k * z.current - tenscas::trace(E));
  m.add_output("response", z.current);
  std::array instances{
      material_instance{"a", m, {{"strain", {"E", 3, 2}}}, "ip", {{"k", 0.}}}};
  std::array requests{derivative_request{"a", "response", "E", total}};
  EXPECT_THROW((void)plan_derivatives(instances, requests),
               std::invalid_argument);
}

TEST(MaterialDerivatives, ForeignTensorIsNotAnIndependentZero) {
  ConstitutiveModel m("WrongShape");
  m.add_tensor_input("E", 3, 2);
  auto a = m.add_tensor_state_variable(
      "a", 3, 2, tenscas::make_expression<tenscas::tensor_zero>(3, 2));
  auto foreign = tenscas::make_expression<tenscas::tensor>("E", 3, 1);
  m.add_tensor_update_equation(a, tenscas::otimes(foreign, foreign));
  m.add_output("response", a.current);
  std::array instances{material_instance{"a", m, {{"E", {"E", 3, 2}}}, "ip"}};
  std::array requests{derivative_request{"a", "response", "E", total}};
  EXPECT_THROW((void)plan_derivatives(instances, requests),
               std::invalid_argument);
}

TEST(MaterialDerivatives, InvalidDemandsFailBeforeLowering) {
  auto i = kinetic(true);
  auto reject = [](std::vector<material_instance> const &instances,
                   derivative_request r) {
    EXPECT_THROW((void)plan_derivatives(instances, std::array{r}),
                 std::invalid_argument);
  };
  derivative_request r{"implicit", "response", "T"};
  reject({i, i}, r);
  reject({i}, {"other", "response", "T"});
  reject({i}, {"implicit", "missing", "T"});
  reject({i}, {"implicit", "response", "x_old"});
  i.model.add_scalar_input("second");
  reject({i}, r);
  i.inputs["second"] = {"T"};
  reject({i}, r);
  i.inputs["second"] = {"other", 3, 1};
  reject({i}, r);
  i.inputs["second"] = {"other"};
  i.history.clear();
  reject({i}, r);
}
} // namespace
} // namespace numsim::codegen::physics_ir
