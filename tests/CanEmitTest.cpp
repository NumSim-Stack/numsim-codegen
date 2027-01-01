// #137: Target::can_emit — would emit() succeed? For every target the verdict
// must equal "emit() does not throw" and carry emit()'s exact message (the base
// class dry-runs emit(); targets may add a cheap shape pre-check).

#include <numsim_codegen/numsim_codegen.h>
#include <numsim_codegen/targets/target_factory.h>

#include "recipe_registry.h"

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <gtest/gtest.h>

#include <array>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace numsim::codegen {
namespace {

using namespace numsim::tenscas;

// σ = 2μ ε — in scope for StandaloneCxx and MOOSE; out of scope for
// NumSimMaterial, whose stateless scope needs a tangent for every stress.
auto build_elastic_shear() -> ConstitutiveModel {
  ConstitutiveModel m("ElasticShear");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  return m;
}

// dα/dt = K·α — the canonical NumSimMaterial rate recipe. Out of scope for
// MOOSE (evolution equations without enable_local_newton()).
auto build_linear_hardening() -> ConstitutiveModel {
  ConstitutiveModel m("LinearHardening");
  auto K = m.add_parameter("K", -1.0);
  auto alpha =
      m.add_scalar_state_variable("alpha", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(alpha, K * alpha.current);
  return m;
}

// R(z, ε) = z − c·tr(ε), σ = z·ε — the Mode-B residual recipe NumSimMaterial
// supports.
auto build_return_map() -> ConstitutiveModel {
  ConstitutiveModel m("ReturnMap");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_output("stress", z.current * eps, roles::Stress);
  return m;
}

// Returns the emit() exception message (or a sentinel) so the equality tests
// can compare against the can_emit reason.
auto emit_throw_message(Target const &t, ConstitutiveModel const &m)
    -> std::string {
  try {
    // Expected to throw; the [[nodiscard]] return is never reached.
    [[maybe_unused]] auto const discarded = t.emit(m);
  } catch (std::exception const &e) {
    return e.what();
  }
  return "<did not throw>";
}

// ─── StandaloneCxx: self-contained pipeline shape guards ────────────────────

TEST(CanEmit, StandaloneAcceptsSelfContainedShapes) {
  StandaloneCxxTarget const t;
  EXPECT_TRUE(t.can_emit(build_elastic_shear()).has_value());
  EXPECT_TRUE(t.can_emit(build_linear_hardening()).has_value());
}

// A residual recipe has no self-contained emit path (emit_compute_function
// rejects it): can_emit must say so instead of reporting success.
TEST(CanEmit, StandaloneRejectsResidualRecipeWithEmitMessage) {
  StandaloneCxxTarget const t;
  auto const m = build_return_map();
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("implicit residual equations"),
            std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

TEST(CanEmit, StandaloneRejectsTensorStateWithEmitMessage) {
  StandaloneCxxTarget const t;
  ConstitutiveModel m("TensorState");
  m.add_tensor_state_variable("ep", 3, 2, make_expression<tensor_zero>(3, 2));
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("tensor state variable 'ep'"),
            std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

// ─── MooseMaterial ───────────────────────────────────────────────────────────

TEST(CanEmit, MooseAcceptsSupportedRecipe) {
  EXPECT_TRUE(MooseMaterialTarget{}.can_emit(build_elastic_shear()).has_value());
}

TEST(CanEmit, MooseRejectsEvolutionWithoutLocalNewtonWithEmitMessage) {
  MooseMaterialTarget const t;
  auto const m = build_linear_hardening();
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  // The documented reason...
  EXPECT_NE(verdict.error().find("local Newton solving is not enabled"),
            std::string::npos)
      << verdict.error();
  // ...and byte-for-byte the message emit() throws.
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

TEST(CanEmit, MooseRejectsStatefulInputWithEmitMessage) {
  MooseMaterialTarget const t;
  auto m = build_elastic_shear();
  m.add_tensor_input("eps_p", 3, 2,
                     Role{.name = "plastic_strain",
                          .is_stateful = true,
                          .expected_rank = 2});
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("requires the History machinery"),
            std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

TEST(CanEmit, MooseRejectsResidualRecipeWithEmitMessage) {
  MooseMaterialTarget const t;
  auto const m = build_return_map();
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("implicit residual equations"),
            std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

// issue #15 (main): a stateful OUTPUT is rejected by emit(); can_emit must
// report the same reason rather than let the guard throw out of the query.
TEST(CanEmit, MooseRejectsStatefulOutputWithEmitMessage) {
  MooseMaterialTarget const t;
  ConstitutiveModel m("StatefulOut");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("h_new", eps, roles::History);
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("output 'h_new'"), std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

// #148: app_name is target STATE, not recipe shape; the verdict must still see
// the emit() rejection.
TEST(CanEmit, MooseRejectsNonIdentifierAppNameWithEmitMessage) {
  MooseMaterialTarget const t("not an identifier");
  auto const m = build_elastic_shear();
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("app_name"), std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

// ─── NumSimMaterial: rate path ───────────────────────────────────────────────

TEST(CanEmit, NumSimAcceptsRateRecipe) {
  EXPECT_TRUE(
      NumSimMaterialTarget{}.can_emit(build_linear_hardening()).has_value());
}

TEST(CanEmit, NumSimRejectsStatelessRecipeWithEmitMessage) {
  NumSimMaterialTarget const t;
  auto const m = build_elastic_shear(); // stress without a tangent
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("exactly one scalar state variable"),
            std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

// ─── NumSimMaterial: residual (Mode-B) path ─────────────────────────────────

TEST(CanEmit, NumSimAcceptsResidualRecipe) {
  EXPECT_TRUE(NumSimMaterialTarget{}.can_emit(build_return_map()).has_value());
}

TEST(CanEmit, NumSimRejectsOutputlessResidualWithEmitMessage) {
  NumSimMaterialTarget const t;
  ConstitutiveModel m("NoOutput");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("needs at least one output"),
            std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

// ─── Polymorphic use through the factory (the registry generator's path) ────

TEST(CanEmit, QueryableThroughTargetBasePointer) {
  auto const t = make_target("numsim_material");
  EXPECT_TRUE(t->can_emit(build_linear_hardening()).has_value());
  EXPECT_FALSE(t->can_emit(build_elastic_shear()).has_value());
}

// ─── Emit-time validation is part of the verdict ────────────────────────────

TEST(CanEmit, NonFiniteDefaultIsReportedWithEmitMessage) {
  ConstitutiveModel m("NanDefault");
  auto K = m.add_parameter("K", std::numeric_limits<double>::quiet_NaN());
  auto alpha =
      m.add_scalar_state_variable("alpha", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(alpha, K * alpha.current);

  NumSimMaterialTarget const t;
  auto const verdict = t.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("non-finite default"), std::string::npos)
      << verdict.error();
  EXPECT_EQ(verdict.error(), emit_throw_message(t, m));
}

// ─── Agreement: can_emit.has_value() == (emit() does not throw) ─────────────
//
// For every target the factory knows, over the shipped registry plus recipes
// built to sit on each side of every guard class (shape guards, emit-time
// validation, name collisions, non-finite defaults, rank/dim storage limits).
// can_emit must agree with emit() and carry its message byte for byte.

using Build = std::function<ConstitutiveModel()>;

auto rate_with_tensor(std::string in, std::string par, std::string out)
    -> Build {
  return [=] {
    ConstitutiveModel m("T");
    auto K = m.add_parameter(par, -1.0);
    auto eps = m.add_tensor_input(in, 3, 2, roles::Strain);
    auto a = m.add_scalar_state_variable(
        "a", make_expression<scalar_constant>(0.0));
    m.add_scalar_evolution_equation(a, K * a.current);
    m.add_output(out, a.current * eps, roles::Stress);
    return m;
  };
}

auto residual_with(std::string in, std::string par, std::string out, double d)
    -> Build {
  return [=] {
    ConstitutiveModel m("R");
    auto c = m.add_parameter(par, d);
    auto eps = m.add_tensor_input(in, 3, 2, roles::Strain);
    auto z =
        m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
    m.add_scalar_residual_equation(z, z.current - c * trace(eps));
    m.add_output(out, z.current * eps, roles::Stress);
    return m;
  };
}

auto elastic_with_tangent(std::string tangent_of, std::string tangent_wrt,
                          double mu_default, std::size_t dim = 3) -> Build {
  return [=] {
    ConstitutiveModel m("E");
    auto mu = m.add_parameter("mu", mu_default);
    auto eps = m.add_tensor_input("eps", dim, 2, roles::Strain);
    m.add_output("stress", 2 * mu * eps, roles::Stress);
    m.add_algorithmic_tangent("C", tangent_of, tangent_wrt);
    return m;
  };
}

auto elastic_param_named(std::string name) -> Build {
  return [=] {
    ConstitutiveModel m("E");
    auto mu = m.add_parameter(name, 0.5);
    auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
    m.add_output("stress", 2 * mu * eps, roles::Stress);
    return m;
  };
}

auto adversarial_recipes() -> std::vector<std::pair<std::string, Build>> {
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::pair<std::string, Build>> v;
  v.emplace_back("elastic_shear", build_elastic_shear);
  v.emplace_back("empty", [] { return ConstitutiveModel("Empty"); });
  v.emplace_back("rate_ok", build_linear_hardening);
  v.emplace_back("rate_newton", [] {
    auto m = build_linear_hardening();
    m.enable_local_newton();
    return m;
  });
  v.emplace_back("rate_newton_throw", [] {
    auto m = build_linear_hardening();
    NewtonOptions o;
    o.on_failure = NewtonOptions::OnFailure::Throw;
    m.enable_local_newton(o);
    return m;
  });
  v.emplace_back("rate_inf_default", [] {
    ConstitutiveModel m("H");
    auto K = m.add_parameter("K", std::numeric_limits<double>::infinity());
    auto a = m.add_scalar_state_variable(
        "a", make_expression<scalar_constant>(0.0));
    m.add_scalar_evolution_equation(a, K * a.current);
    return m;
  });
  v.emplace_back("rate_reserved_param", [] {
    ConstitutiveModel m("H");
    auto K = m.add_parameter("solver", -1.0);
    auto a = m.add_scalar_state_variable(
        "a", make_expression<scalar_constant>(0.0));
    m.add_scalar_evolution_equation(a, K * a.current);
    return m;
  });
  v.emplace_back("rate_plus_update_eq", [] {
    ConstitutiveModel m("T");
    auto K = m.add_parameter("K", -1.0);
    auto a = m.add_scalar_state_variable(
        "a", make_expression<scalar_constant>(0.0));
    auto b = m.add_scalar_state_variable(
        "b", make_expression<scalar_constant>(0.0));
    m.add_scalar_evolution_equation(a, K * a.current);
    m.add_scalar_update_equation(b, a.current);
    return m;
  });
  for (auto const &[tag, args] :
       std::vector<std::pair<std::string,
                             std::array<std::string, 3>>>{
           {"rt_ok", {"eps", "K", "stress"}},
           {"rt_in_rate", {"rate", "K", "stress"}},
           {"rt_in_src", {"strain", "strain_source", "stress"}},
           {"rt_in_integrator", {"integrator", "K", "stress"}},
           {"rt_par_rate", {"eps", "rate", "stress"}},
           {"rt_par_isrc", {"eps", "integrator_source", "stress"}},
           {"rt_out_out_a", {"eps", "K", "out_a"}},
           {"rt_out_Jacobian_mult", {"eps", "K", "Jacobian_mult"}},
       }) {
    v.emplace_back(tag, rate_with_tensor(args[0], args[1], args[2]));
  }
  v.emplace_back("resid_ok", build_return_map);
  v.emplace_back("resid_no_output", [] {
    ConstitutiveModel m("NoOutput");
    auto c = m.add_parameter("c", 2.0);
    auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
    auto z =
        m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
    m.add_scalar_residual_equation(z, z.current - c * trace(eps));
    return m;
  });
  v.emplace_back("resid_tangent_ok", [] {
    auto m = build_return_map();
    m.add_algorithmic_tangent("C", "stress", "strain");
    return m;
  });
  v.emplace_back("resid_tangent_bad_output", [] {
    auto m = build_return_map();
    m.add_algorithmic_tangent("C", "nope", "strain");
    return m;
  });
  v.emplace_back("resid_tangent_bad_input", [] {
    auto m = build_return_map();
    m.add_algorithmic_tangent("C", "stress", "nope");
    return m;
  });
  v.emplace_back("resid_two_tangents", [] {
    auto m = build_return_map();
    m.add_algorithmic_tangent("C", "stress", "strain");
    m.add_algorithmic_tangent("C2", "stress", "strain");
    return m;
  });
  for (auto const &[tag, args] :
       std::vector<std::pair<std::string, std::array<std::string, 3>>>{
           {"rs_in_solver", {"solver", "c", "stress"}},
           {"rs_in_src", {"strain", "strain_source", "stress"}},
           {"rs_par_solver_source", {"strain", "solver_source", "stress"}},
           {"rs_par_out_stress", {"strain", "out_stress", "stress"}},
           {"rs_par_dz", {"strain", "dz", "stress"}},
           {"rs_out_residual", {"strain", "c", "residual"}},
           {"rs_out_jacobian", {"strain", "c", "jacobian"}},
           {"rs_out_dz", {"strain", "c", "dz"}},
       }) {
    v.emplace_back(tag, residual_with(args[0], args[1], args[2], 2.0));
  }
  v.emplace_back("rs_nan_default", residual_with("strain", "c", "stress", nan));
  v.emplace_back("elastic_tangent", elastic_with_tangent("stress", "eps", 0.5));
  v.emplace_back("elastic_tangent_nan",
                 elastic_with_tangent("stress", "eps", nan));
  v.emplace_back("elastic_tangent_dim2",
                 elastic_with_tangent("stress", "eps", 0.5, 2));
  v.emplace_back("elastic_nan", [] {
    ConstitutiveModel m("E");
    auto mu = m.add_parameter("mu", std::numeric_limits<double>::quiet_NaN());
    auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
    m.add_output("stress", 2 * mu * eps, roles::Stress);
    return m;
  });
  v.emplace_back("elastic_two_tangents", [] {
    auto m = elastic_with_tangent("stress", "eps", 0.5)();
    m.add_algorithmic_tangent("C2", "stress", "eps");
    return m;
  });
  v.emplace_back("elastic_jacobian_mult_output", [] {
    auto m = elastic_with_tangent("stress", "eps", 0.5)();
    auto mu = m.add_parameter("nu", 0.5);
    auto eps = m.add_tensor_input("eps2", 3, 2, roles::Strain);
    m.add_output("Jacobian_mult", 2 * mu * eps, roles::Stress);
    return m;
  });
  v.emplace_back("elastic_reserved_ncg", [] {
    ConstitutiveModel m("E");
    auto mu = m.add_parameter("ncg_mu", 0.5);
    auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
    m.add_output("stress", 2 * mu * eps, roles::Stress);
    m.add_algorithmic_tangent("C", "stress", "eps");
    return m;
  });
  v.emplace_back("elastic_dim2", [] {
    ConstitutiveModel m("E");
    auto mu = m.add_parameter("mu", 0.5);
    auto eps = m.add_tensor_input("eps", 2, 2, roles::Strain);
    m.add_output("stress", 2 * mu * eps, roles::Stress);
    return m;
  });
  v.emplace_back("rank3_input", [] {
    ConstitutiveModel m("T");
    auto mu = m.add_parameter("mu", 0.5);
    auto eps = m.add_tensor_input("eps", 3, 3, roles::Other);
    m.add_output("o", 2 * mu * eps, roles::Other);
    return m;
  });
  v.emplace_back("tensor_state_only", [] {
    ConstitutiveModel m("T");
    auto mu = m.add_parameter("mu", 0.5);
    auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
    m.add_tensor_state_variable("ep", 3, 2, make_expression<tensor_zero>(3, 2));
    m.add_output("stress", 2 * mu * eps, roles::Stress);
    return m;
  });
  v.emplace_back("nonconstant_state_initial", [] {
    ConstitutiveModel m("T");
    auto k = m.add_parameter("k", 0.5);
    auto a = m.add_scalar_state_variable("a", k);
    m.add_scalar_evolution_equation(a, k * a.current);
    m.enable_local_newton();
    return m;
  });
  v.emplace_back("param_generated_name_t1", elastic_param_named("t1"));
  v.emplace_back("param_generated_name_T1", elastic_param_named("T1"));
  v.emplace_back("param_dt", elastic_param_named("dt"));
  v.emplace_back("param_ncg_prefix", residual_with("strain", "ncg_c", "stress", 2.0));
  v.emplace_back("stateful_output", [] {
    ConstitutiveModel m("StatefulOut");
    auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
    m.add_output("h_new", eps, roles::History);
    return m;
  });
  v.emplace_back("stateful_input", [] {
    auto m = build_elastic_shear();
    m.add_tensor_input("eps_p", 3, 2,
                       Role{.name = "plastic_strain",
                            .is_stateful = true,
                            .expected_rank = 2});
    return m;
  });
  return v;
}

TEST(CanEmit, AgreesWithEmitForEveryTargetOnRegistryAndAdversarialRecipes) {
  auto recipes = adversarial_recipes();
  for (auto const &e : numsim::examples::registry()) {
    recipes.emplace_back(std::string(e.name), e.build);
  }
  for (auto const name : target_names()) {
    auto const target = make_target(name);
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    for (auto const &[recipe_name, build] : recipes) {
      SCOPED_TRACE(std::string(name) + " / " + recipe_name);
      auto const model = build();
      auto const verdict = target->can_emit(model);
      std::string thrown;
      bool threw = false;
      try {
        [[maybe_unused]] auto const discarded = target->emit(model);
      } catch (std::exception const &e) {
        threw = true;
        thrown = e.what();
      }
      EXPECT_EQ(verdict.has_value(), !threw)
          << (verdict ? "can_emit accepted but emit threw: " + thrown
                      : "can_emit rejected but emit worked: " + verdict.error());
      if (!verdict.has_value() && threw) {
        EXPECT_EQ(verdict.error(), thrown);
      }
      (threw ? rejected : accepted) += 1;
    }
    // Not vacuous: every target both accepts and rejects something here.
    EXPECT_GT(accepted, 0u) << name;
    EXPECT_GT(rejected, 0u) << name;
  }
}

} // namespace
} // namespace numsim::codegen
