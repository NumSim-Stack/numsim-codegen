#include <numsim_codegen/recipe.h>

#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <gtest/gtest.h>

namespace numsim::codegen {

TEST(Recipe, ScalarRecipeProducesValidFunctionSignature) {
  ConstitutiveModel m("ScaleAdd");
  auto a = m.add_parameter("a", 2.0);
  auto b = m.add_parameter("b", 3.0);
  auto x = m.add_scalar_input("x");
  m.add_output("y", a * x + b);

  auto src = m.emit_compute_function();

  // Function name must match the model name.
  EXPECT_NE(src.find("void ScaleAdd_compute"), std::string::npos)
      << "got: " << src;
  // Parameters and inputs both appear as `const` doubles.
  EXPECT_NE(src.find("double const x"), std::string::npos) << "got: " << src;
  EXPECT_NE(src.find("double const a"), std::string::npos) << "got: " << src;
  EXPECT_NE(src.find("double const b"), std::string::npos) << "got: " << src;
  // Output is a non-const double reference.
  EXPECT_NE(src.find("double &y_out"), std::string::npos) << "got: " << src;
  // The final assignment writes to y_out.
  EXPECT_NE(src.find("y_out = "), std::string::npos) << "got: " << src;
}

TEST(Recipe, TensorRecipeProducesTemplatedSignature) {
  ConstitutiveModel m("Scale");
  auto k = m.add_parameter("k", 1.5);
  auto eps = m.add_tensor_input("eps", 3, 2);
  m.add_output("y", k * eps);

  auto src = m.emit_compute_function();

  // Tensor arguments are template parameters so the caller can pass a
  // tmech::tensor, a tmech::adaptor, or any other tmech::tensor_base
  // subclass without forcing a materialised copy.
  EXPECT_NE(src.find("template <typename T0, typename T1>"),
            std::string::npos)
      << "got: " << src;
  EXPECT_NE(src.find("T0 const &eps"), std::string::npos) << "got: " << src;
  EXPECT_NE(src.find("T1 &y_out"), std::string::npos) << "got: " << src;
}

TEST(Recipe, LinearElasticityShearTermEmitsSomething) {
  // Phase-A smoke test: σ = 2μ ε (shear term only). Full LE needs the
  // `t2s * tensor` operator that numsim-cas hasn't exposed yet.
  ConstitutiveModel m("LinearElasticShear");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("eps", 3, 2);

  auto sigma = 2 * mu * eps;
  m.add_output("stress", sigma);

  auto src = m.emit_compute_function();

  EXPECT_NE(src.find("mu"), std::string::npos) << "got:\n" << src;
  EXPECT_NE(src.find("eps"), std::string::npos) << "got:\n" << src;
  EXPECT_NE(src.find("stress_out = "), std::string::npos) << "got:\n" << src;
  // Templated parameters (T0, T1) replace concrete tmech::tensor.
  EXPECT_NE(src.find("template <"), std::string::npos) << "got:\n" << src;
}

TEST(Recipe, MultipleOutputsShareCseAcrossBody) {
  // If two outputs share a subexpression, it should be emitted once.
  ConstitutiveModel m("Shared");
  auto a = m.add_parameter("a", 1.0);
  auto x = m.add_scalar_input("x");

  auto shared = sin(a * x);
  m.add_output("y1", shared + 1);
  m.add_output("y2", shared * 2);

  auto src = m.emit_compute_function();

  // sin(a*x) should appear exactly once in the body — both outputs reference
  // the same temporary.
  std::size_t sin_count = 0;
  for (std::size_t pos = 0;
       (pos = src.find("std::sin", pos)) != std::string::npos; ++pos) {
    ++sin_count;
  }
  EXPECT_EQ(sin_count, 1u)
      << "Shared sin(a*x) should be emitted exactly once. got:\n"
      << src;
}

// ─── #142: tensor_to_scalar outputs (scalar-from-tensor) ─────────────────────

// A t2s expression (trace(ε)) declared as an output is SCALAR-valued: the
// generated signature carries `double &<name>_out` and the body routes
// through the t2s emitter (tmech::trace).
TEST(Recipe, TensorToScalarOutputEmitsScalarSignature) {
  ConstitutiveModel m("TraceOut");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("tr_eps", trace(eps));

  ASSERT_EQ(m.outputs().size(), 1u);
  EXPECT_EQ(m.outputs()[0].kind, OutputDecl::Kind::Scalar);

  auto src = m.emit_compute_function();
  EXPECT_NE(src.find("double &tr_eps_out"), std::string::npos)
      << "got:\n" << src;
  EXPECT_NE(src.find("tmech::trace"), std::string::npos) << "got:\n" << src;
  EXPECT_NE(src.find("tr_eps_out = "), std::string::npos) << "got:\n" << src;
}

// Duplicate-name rejection covers the new overload too.
TEST(Recipe, TensorToScalarOutputRejectsDuplicateName) {
  ConstitutiveModel m("DupT2s");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("q", trace(eps));
  EXPECT_THROW(m.add_output("q", trace(eps)), std::runtime_error);
  // ...and against an existing symbol name.
  EXPECT_THROW(m.add_output("eps", trace(eps)), std::runtime_error);
}

// Role attribute check: a rank-0 role passes; a role expecting rank 2 can
// never be satisfied by a scalar-valued output and throws at add time.
TEST(Recipe, TensorToScalarOutputRoleRankCheck) {
  ConstitutiveModel m("RoleT2s");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("diss", trace(eps), roles::Dissipation); // expected_rank == 0
  try {
    m.add_output("bad", trace(eps), roles::Stress); // expected_rank == 2
    FAIL() << "expected throw on rank-2 role for a t2s (scalar) output";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("rank"), std::string::npos)
        << e.what();
  }
  // The rejected output must not have been recorded.
  EXPECT_EQ(m.outputs().size(), 1u);
}

// A t2s output referencing an undeclared tensor leaf is caught by
// SymbolValidationPass at emit time (the same guarantee scalar/tensor
// outputs have — the new variant alternative must not bypass it).
TEST(Recipe, TensorToScalarOutputValidatesLeaves) {
  ConstitutiveModel m("T2sLeaves");
  auto bogus = cas::make_expression<cas::tensor>("undeclared_eps", 3, 2);
  m.add_output("tr", trace(bogus));
  try {
    m.validate();
    FAIL() << "expected throw on undeclared tensor leaf in a t2s output";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("undeclared_eps"), std::string::npos)
        << e.what();
  }
}

// ─── Phase D: implicit residual equations (strain-coupled state) ─────────────

// A scalar state defined by an implicit residual R(z, ε)=0. Unlike a rate, the
// residual MAY reference a tensor strain input — that is the coupling.
TEST(Recipe, AddScalarResidualEquationStoresStrainCoupledResidual) {
  ConstitutiveModel m("ReturnMap");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps)); // R = z - c·tr(ε)
  ASSERT_EQ(m.residual_equations().size(), 1u);
  EXPECT_TRUE(m.residual_equations()[0].residual.is_valid());
  EXPECT_TRUE(m.evolution_equations().empty());
}

// The residual's leaves must all be declared symbols.
TEST(Recipe, ResidualRejectsUndeclaredLeaf) {
  ConstitutiveModel m("Bad");
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  auto bogus = cas::make_expression<cas::scalar>("T_bogus");
  try {
    m.add_scalar_residual_equation(z, z.current - bogus * trace(eps));
    FAIL() << "expected throw on undeclared leaf";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("T_bogus"), std::string::npos)
        << e.what();
  }
}

// The residual must depend on its own state, else ∂R/∂z ≡ 0 (singular Jacobian).
TEST(Recipe, ResidualMustReferenceOwnState) {
  ConstitutiveModel m("NoState");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  try {
    m.add_scalar_residual_equation(z, c * trace(eps)); // no z
    FAIL() << "expected throw on state-independent residual";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("does not reference its own state"),
              std::string::npos)
        << e.what();
  }
}

// A state carries either a rate OR a residual — never both (rate first).
TEST(Recipe, StateCannotHaveRateThenResidual) {
  ConstitutiveModel m("Both");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_evolution_equation(z, c * z.current);
  try {
    m.add_scalar_residual_equation(z, z.current - c * trace(eps));
    FAIL() << "expected throw: state already has a rate";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("at most one rate or residual"),
              std::string::npos)
        << e.what();
  }
}

// ...and residual first, then rate.
TEST(Recipe, StateCannotHaveResidualThenRate) {
  ConstitutiveModel m("Both2");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  try {
    m.add_scalar_evolution_equation(z, c * z.current);
    FAIL() << "expected throw: state already has a residual";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("at most one rate or residual"),
              std::string::npos)
        << e.what();
  }
}

// The state may appear only as a tensor COEFFICIENT inside the t2s (e.g.
// trace(z·ε)) — the state-appears guard must still find it, i.e. collect_t2s
// recurses scalar coefficients. A false rejection here would block valid models.
TEST(Recipe, ResidualStateMayAppearAsTensorCoefficient) {
  ConstitutiveModel m("CoeffState");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, trace(z.current * eps) - c);
  EXPECT_EQ(m.residual_equations().size(), 1u);
}

// A residual may reference a declared SCALAR input (not only tensor inputs).
TEST(Recipe, ResidualMayReferenceScalarInput) {
  ConstitutiveModel m("ScalarInputResid");
  auto temp = m.add_scalar_input("temperature");
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - temp * trace(eps));
  EXPECT_EQ(m.residual_equations().size(), 1u);
}

// A state variable is bound to at most ONE evolution mechanism — adding a second
// rate to the same state is rejected (the XOR guard's evolution-side branch).
TEST(Recipe, StateRejectsSecondRate) {
  ConstitutiveModel m("TwoRates");
  auto c = m.add_parameter("c", 2.0);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_evolution_equation(z, c * z.current);
  try {
    m.add_scalar_evolution_equation(z, c * z.current);
    FAIL() << "expected throw: state already has a rate";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("already has a rate"),
              std::string::npos)
        << e.what();
  }
}

// Finding A (holistic review 2026-06-17): the self-contained code path
// (standalone / MOOSE) has no pass that lowers an implicit residual into a
// Newton solve, so emit_compute_function would otherwise emit a function that
// SILENTLY DROPS the declared state. Reject loudly instead — residual emission
// lives only on the graph-coupled NumSimMaterialTarget (Mode B).
TEST(Recipe, EmitComputeFunctionRejectsResidualRecipe) {
  ConstitutiveModel m("ReturnMapStandalone");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  try {
    [[maybe_unused]] auto const discarded = m.emit_compute_function();
    FAIL() << "expected throw: residuals unsupported on the self-contained path";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("residual"), std::string::npos)
        << e.what();
  }
}

// Issue #8: user symbols named like generated identifiers (`t0`, `t1`, …
// CSE temporaries; `T0`, `T1`, … template parameters) must not be
// redeclared / shadowed by the generated code.
TEST(Recipe, UserSymbolsNamedLikeGeneratedIdentifiersDoNotCollide) {
  ConstitutiveModel m("ReservedNames");
  auto t0 = m.add_scalar_input("t0");
  auto t1 = m.add_scalar_input("t1");
  auto T0 = m.add_tensor_input("T0", 3, 2);
  m.add_output("y", t0 * t1 + sin(t0));
  m.add_output("T1", t0 * T0);

  auto src = m.emit_compute_function();

  // No generated temporary may redeclare the inputs.
  EXPECT_EQ(src.find("auto t0 ="), std::string::npos) << "got:\n" << src;
  EXPECT_EQ(src.find("auto t1 ="), std::string::npos) << "got:\n" << src;
  // Template parameters skip the declared T0 (tensor input) and T1 (tensor
  // output): the two tensor arguments get the next free names T2, T3.
  EXPECT_EQ(src.find("typename T0"), std::string::npos) << "got:\n" << src;
  EXPECT_EQ(src.find("typename T1"), std::string::npos) << "got:\n" << src;
  EXPECT_NE(src.find("template <typename T2, typename T3>"),
            std::string::npos)
      << "got:\n" << src;
  EXPECT_NE(src.find("T2 const &T0"), std::string::npos) << "got:\n" << src;
  EXPECT_NE(src.find("T3 &T1_out"), std::string::npos) << "got:\n" << src;
}

TEST(Recipe, GeneratedNamingUnchangedWithoutCollision) {
  // Skip-only-on-collision guarantee: a recipe with no `tN`/`TN`-shaped
  // symbols keeps the exact numbering it always had (T0/T1 templates,
  // temps starting at t0).
  ConstitutiveModel m("NoCollision");
  auto k = m.add_parameter("k", 1.5);
  auto x = m.add_scalar_input("x");
  auto eps = m.add_tensor_input("eps", 3, 2);
  m.add_output("y", k * x + sin(x));
  m.add_output("sigma", k * eps);

  auto src = m.emit_compute_function();

  EXPECT_NE(src.find("template <typename T0, typename T1>"),
            std::string::npos)
      << "got:\n" << src;
  EXPECT_NE(src.find("T0 const &eps"), std::string::npos) << "got:\n" << src;
  EXPECT_NE(src.find("T1 &sigma_out"), std::string::npos) << "got:\n" << src;
  EXPECT_NE(src.find("auto t0 ="), std::string::npos) << "got:\n" << src;
}

// The shared handle-resolution defends against cross-recipe handle use.
TEST(Recipe, ResidualRejectsForeignHandle) {
  ConstitutiveModel m1("M1");
  ConstitutiveModel m2("M2");
  auto c = m2.add_parameter("c", 2.0);
  auto eps = m2.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z1 = m1.add_scalar_state_variable(
      "z", cas::make_expression<cas::scalar_constant>(0.0));
  try {
    m2.add_scalar_residual_equation(z1, z1.current - c * trace(eps)); // m1 handle
    FAIL() << "expected throw on foreign handle";
  } catch (std::exception const &e) {
    EXPECT_NE(std::string(e.what()).find("different ConstitutiveModel"),
              std::string::npos)
        << e.what();
  }
}

// ─── Derived-name collisions (issue #79) ────────────────────────────────
//
// The lowering passes synthesise `<sv>_residual` / `<sv>_jacobian` outputs and
// the renderer appends `_out` to every output / solved-state parameter, so a
// parameter's final identifier is only knowable AFTER passes run. A user
// declaration that renders to the same identifier as another parameter would
// emit duplicate C++ parameters. This is detected at emit time against the
// actual rendered argument list (sound — no false positives, whatever lowering
// path produced the names). (`<sv>_old` clashes are caught earlier, at add
// time — see StateVariableTest — because the paired symbol is registered
// eagerly.)

// An input whose name equals another output's out-parameter identifier collides.
TEST(Recipe, EmitRejectsOutParamVsInputCollision) {
  ConstitutiveModel m("OutParamClash");
  // Output `stress` emits the out-param `stress_out`; an input literally named
  // `stress_out` renders to the same identifier.
  auto stress_out = m.add_scalar_input("stress_out");
  m.add_output("stress", 2 * stress_out);
  try {
    [[maybe_unused]] auto const discarded = m.emit_compute_function();
    FAIL() << "expected emit to reject the duplicate parameter";
  } catch (std::runtime_error const &e) {
    std::string const msg = e.what();
    EXPECT_NE(msg.find("stress_out"), std::string::npos) << msg;
    EXPECT_NE(msg.find("two"), std::string::npos) << msg;
  }
}

// An input colliding with the SYNTHESISED residual output's out-parameter
// (`<sv>_residual_out`) — the two-hop name the pristine-recipe guard missed.
TEST(Recipe, EmitRejectsSynthesisedResidualOutParamCollision) {
  ConstitutiveModel m("ResidualOutClash");
  // `alpha` carries a rate → TimeIntegrationPass synthesises output
  // `alpha_residual` → renderer emits out-param `alpha_residual_out`.
  auto bad = m.add_scalar_input("alpha_residual_out");
  auto alpha = m.add_scalar_state_variable(
      "alpha", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_evolution_equation(alpha, bad); // rate references the input
  try {
    [[maybe_unused]] auto const discarded = m.emit_compute_function();
    FAIL() << "expected emit to reject the duplicate parameter";
  } catch (std::runtime_error const &e) {
    std::string const msg = e.what();
    EXPECT_NE(msg.find("alpha_residual_out"), std::string::npos) << msg;
  }
}

// A tangent's out-parameter (`<tangent>_out`) colliding with an input.
TEST(Recipe, EmitRejectsTangentOutParamVsInputCollision) {
  ConstitutiveModel m("TangentOutClash");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  // Input rendering to the tangent's out-param identifier `dstress_deps_out`.
  [[maybe_unused]] auto const clash =
      m.add_tensor_input("dstress_deps_out", 3, 4, roles::Other);
  try {
    [[maybe_unused]] auto const discarded = m.emit_compute_function();
    FAIL() << "expected emit to reject the duplicate parameter";
  } catch (std::runtime_error const &e) {
    std::string const msg = e.what();
    EXPECT_NE(msg.find("dstress_deps_out"), std::string::npos) << msg;
  }
}

// Regression: the check must NOT reject the passes' OWN synthesis. A normal
// external-driver evolution recipe legitimately produces `alpha_residual` /
// `alpha_jacobian` outputs — emit must succeed and emit their out-params.
TEST(Recipe, LegitimateResidualSynthesisStillEmits) {
  ConstitutiveModel m("LegitResidual");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress", eps, roles::Stress);
  auto alpha = m.add_scalar_state_variable(
      "alpha", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_scalar_evolution_equation(
      alpha, cas::make_expression<cas::scalar_constant>(0.5));
  std::string src;
  EXPECT_NO_THROW(src = m.emit_compute_function());
  EXPECT_NE(src.find("alpha_residual_out"), std::string::npos) << src;
  EXPECT_NE(src.find("alpha_jacobian_out"), std::string::npos) << src;
}

// Regression (no false positive): a state variable WITHOUT an evolution
// equation never synthesises `<sv>_residual`, so an output named
// `<sv>_residual` is a legitimate, collision-free name. validate() must not
// reject it (the old pristine-recipe guard wrongly did).
TEST(Recipe, StateVarWithoutEvolutionAllowsResidualNamedOutput) {
  ConstitutiveModel m("NoEvoResidualName");
  auto x = m.add_scalar_input("x");
  [[maybe_unused]] auto const alpha = m.add_scalar_state_variable(
      "alpha", cas::make_expression<cas::scalar_constant>(0.0));
  m.add_output("alpha_residual", 2 * x); // no synthesis for this state var
  EXPECT_NO_THROW(m.validate());
}

// ── #108 add_hyperelastic_potential guards ──────────────────────────────────

TEST(Recipe, HyperelasticPotentialDerivesStressAndTangent) {
  using namespace numsim::cas;
  ConstitutiveModel m("Hyper");
  auto mu = m.add_parameter("mu", 0.5);
  auto E = m.add_tensor_input("E", 3, 2, roles::Strain);
  m.add_hyperelastic_potential("S", mu * dot(E), E, "dS_dE");
  // Registers exactly one stress output and one tangent.
  EXPECT_EQ(m.outputs().size(), 1u);
  EXPECT_EQ(m.tangents().size(), 1u);
}

TEST(Recipe, HyperelasticPotentialRejectsNonInputStrain) {
  using namespace numsim::cas;
  ConstitutiveModel m("Hyper");
  auto mu = m.add_parameter("mu", 0.5);
  auto E = m.add_tensor_input("E", 3, 2, roles::Strain);
  // A derived expression, not the registered input leaf, is rejected loudly.
  EXPECT_THROW(m.add_hyperelastic_potential("S", mu * dot(E), 2.0 * E, "dS_dE"),
               std::runtime_error);
}

TEST(Recipe, HyperelasticPotentialRejectsStrainIndependentEnergy) {
  using namespace numsim::cas;
  ConstitutiveModel m("Hyper");
  auto mu = m.add_parameter("mu", 0.5);
  auto E = m.add_tensor_input("E", 3, 2, roles::Strain);
  auto F = m.add_tensor_input("F", 3, 2, roles::Strain);
  // ψ depends on F, not on the strain E we differentiate against → ∂ψ/∂E ≡ 0.
  EXPECT_THROW(m.add_hyperelastic_potential("S", mu * dot(F), E, "dS_dE"),
               std::runtime_error);
}

TEST(Recipe, HyperelasticPotentialRejectsStateVariableStrain) {
  using namespace numsim::cas;
  ConstitutiveModel m("Hyper");
  auto mu = m.add_parameter("mu", 0.5);
  auto ep = m.add_tensor_state_variable(
      "eps_p", 3, 2, make_expression<tensor_zero>(std::size_t{3}, std::size_t{2}));
  // A state-variable handle is registered in m_tensor_symbols but is NOT a
  // kinematic input — it must be rejected, not silently differentiated against.
  EXPECT_THROW(
      m.add_hyperelastic_potential("S", mu * dot(ep.current), ep.current, "dS_dE"),
      std::runtime_error);
}

TEST(Recipe, HyperelasticPotentialRollsBackStressOutputOnBadTangentName) {
  using namespace numsim::cas;
  ConstitutiveModel m("Hyper");
  auto mu = m.add_parameter("mu", 0.5);
  auto E = m.add_tensor_input("E", 3, 2, roles::Strain);
  // An invalid tangent name makes add_algorithmic_tangent throw AFTER the stress
  // output was added — the stress output must be rolled back, leaving the model
  // clean so a corrected retry succeeds.
  EXPECT_THROW(m.add_hyperelastic_potential("S", mu * dot(E), E, "bad name"),
               std::runtime_error);
  EXPECT_EQ(m.outputs().size(), 0u) << "stress output must be rolled back";
  EXPECT_NO_THROW(m.add_hyperelastic_potential("S", mu * dot(E), E, "dS_dE"));
  EXPECT_EQ(m.outputs().size(), 1u);
}

} // namespace numsim::codegen
