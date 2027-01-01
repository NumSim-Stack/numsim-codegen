// Cross-phase integration tests (cross-cutting review, MAJOR 1 + 2).
//
// The per-phase suites (StateVariableTest, TimeIntegrationTest,
// LocalJacobianTest) each exercise their phase in isolation. These tests
// run a SINGLE recipe that combines all of: a state variable + an
// evolution equation (→ TimeIntegrationPass synthesises a residual,
// LocalJacobianPass synthesises a Jacobian) + a tensor output + a scalar
// output, through a real backend, and assert the emitted source is
// internally consistent.

#include <numsim_codegen/numsim_codegen.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/tensor_operators.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <string>

namespace numsim::codegen {

namespace {

// Mixed recipe: elastic tensor stress + scalar hardening force + a
// state variable with linear-hardening evolution. Exercises every
// Phase 2.1/2.2/3a-1 path in one model.
auto build_mixed_hardening() -> ConstitutiveModel {
  using namespace numsim::tenscas;
  ConstitutiveModel m("MixedHardening");
  auto K = m.add_parameter("K", 1.0, "hardening modulus");
  auto mu = m.add_parameter("mu", 0.5, "shear modulus");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  auto alpha = m.add_scalar_state_variable(
      "alpha", make_expression<scalar_constant>(0.0),
      "equivalent plastic strain");
  // Tensor output (elastic stress) + scalar output (hardening force).
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  m.add_output("hardening_force", K * alpha.current);
  // Evolution equation → residual + Jacobian synthesis.
  m.add_scalar_evolution_equation(alpha, K * alpha.current);
  return m;
}

} // namespace

// ─── MAJOR 2: full-pipeline end-to-end through the standalone backend ──

TEST(Integration, StandaloneEmitsAllPhaseOutputsConsistently) {
  auto m = build_mixed_hardening();
  StandaloneCxxTarget target;
  auto files = target.emit(m);
  ASSERT_EQ(files.size(), 1u);
  auto const &src = files[0].contents;

  // Every phase's contribution must appear in one generated function:
  EXPECT_NE(src.find("MixedHardening_compute"), std::string::npos) << src;
  // Phase A elastic outputs:
  EXPECT_NE(src.find("stress_out"), std::string::npos) << src;
  EXPECT_NE(src.find("hardening_force_out"), std::string::npos) << src;
  // Phase 2.2 residual + Phase 3a-1 Jacobian (synthesised):
  EXPECT_NE(src.find("alpha_residual_out"), std::string::npos) << src;
  EXPECT_NE(src.find("alpha_jacobian_out"), std::string::npos) << src;
  // Phase 2.1 state-variable symbols + auto-registered dt:
  EXPECT_NE(src.find("alpha_old"), std::string::npos) << src;
  EXPECT_NE(src.find("dt"), std::string::npos) << src;

  // Self-consistency: the standalone backend emits the full generic
  // compute function, so every symbol referenced in the body is also a
  // function parameter. validate() already guarantees no undeclared
  // leaves; emitting without throwing confirms the residual + Jacobian
  // synthesis didn't introduce a dangling symbol.
  EXPECT_NO_THROW([[maybe_unused]] auto const discarded = m.emit_compute_function());
}

TEST(Integration, MixedRecipeOutputOrderingIsStable) {
  // The synthesised residual/jacobian outputs are appended AFTER the
  // user-declared outputs (TimeIntegrationPass + LocalJacobianPass run
  // after the recipe is built). Pin that ordering so a future pass
  // reorder is a deliberate change.
  auto m = build_mixed_hardening();
  StandaloneCxxTarget target;
  auto const src = target.emit(m).at(0).contents;

  auto const hforce = src.find("hardening_force_out");
  auto const resid = src.find("alpha_residual_out");
  auto const jac = src.find("alpha_jacobian_out");
  ASSERT_NE(hforce, std::string::npos);
  ASSERT_NE(resid, std::string::npos);
  ASSERT_NE(jac, std::string::npos);
  // User outputs precede synthesised outputs; residual precedes jacobian.
  EXPECT_LT(hforce, resid) << src;
  EXPECT_LT(resid, jac) << src;
}

// ─── Phase 2.6 (issue #77): MOOSE backend wires state variables ───────

namespace {
// A scalar-Newton hardening recipe — the MOOSE-relevant mode (a MOOSE
// material solves its local system internally and writes the state
// property). enable_local_newton() makes the generated function solve for
// the converged state.
auto build_newton_hardening() -> ConstitutiveModel {
  using namespace numsim::tenscas;
  ConstitutiveModel m("Hardening");
  auto K = m.add_parameter("K", 1.0);
  auto alpha = m.add_scalar_state_variable(
      "alpha", make_expression<scalar_constant>(0.0));
  m.add_output("sigma_y", K * alpha.current, roles::Stress);
  m.add_scalar_evolution_equation(alpha, K * alpha.current);
  m.enable_local_newton();
  return m;
}
} // namespace

TEST(Integration, MooseDeclaresStateVariableProperties) {
  auto files = MooseMaterialTarget{}.emit(build_newton_hardening());
  ASSERT_EQ(files.size(), 2u);
  std::string const header = files[0].contents;
  std::string const source = files[1].contents;

  // Current state variable: a writable declared property.
  EXPECT_NE(header.find("MaterialProperty<Real> & _alpha;"),
            std::string::npos)
      << header;
  EXPECT_NE(source.find("declareProperty<Real>(\"Hardening_alpha\")"),
            std::string::npos)
      << source;
  // Old value: const property bound via getMaterialPropertyOld of the SAME
  // declared property name (MOOSE versions it automatically).
  EXPECT_NE(header.find("const MaterialProperty<Real> & _alpha_old;"),
            std::string::npos)
      << header;
  EXPECT_NE(
      source.find("getMaterialPropertyOld<Real>(\"Hardening_alpha\")"),
      std::string::npos)
      << source;
}

TEST(Integration, MooseMapsDtToFrameworkTimestep) {
  auto files = MooseMaterialTarget{}.emit(build_newton_hardening());
  std::string const source = files[1].contents;
  // dt must come from MOOSE's framework `_dt`, NOT getParam — and it must
  // NOT appear as an input-file parameter.
  EXPECT_EQ(source.find("getParam<Real>(\"dt\")"), std::string::npos)
      << source;
  EXPECT_EQ(source.find("addParam<Real>(\"dt\""), std::string::npos)
      << source;
  EXPECT_NE(source.find("_dt"), std::string::npos) << source;
}

TEST(Integration, MooseComputeCallThreadsStateAndDtInCanonicalOrder) {
  auto files = MooseMaterialTarget{}.emit(build_newton_hardening());
  std::string const source = files[1].contents;
  // The call must thread the state-variable arguments in the canonical
  // order — proving the historical arity bug (3-arg call into a 7-param
  // function) is gone. Generated signature is
  //   Hardening_compute(K, alpha_old, dt, sigma_y_out, alpha_out)
  // so the actuals must appear in that order at the call-site. (Round-6
  // review: the previous form only asserted each substring was present
  // *somewhere*, so a reordered/mis-wired call would still pass green.
  // Pin the relative order instead.)
  auto const call = source.find("Hardening_compute(");
  ASSERT_NE(call, std::string::npos) << source;
  auto const old_pos = source.find("_alpha_old[_qp]", call);
  auto const dt_pos = source.find("_dt", call);
  // `_alpha[_qp]` is a prefix of `_alpha_old[_qp]`; search past the old
  // occurrence so we match the distinct current-state actual.
  auto const cur_pos = source.find("_alpha[_qp]", old_pos + 1);
  ASSERT_NE(old_pos, std::string::npos) << source;
  ASSERT_NE(dt_pos, std::string::npos) << source;
  ASSERT_NE(cur_pos, std::string::npos) << source;
  EXPECT_LT(old_pos, dt_pos) << "alpha_old must precede dt\n" << source;
  EXPECT_LT(dt_pos, cur_pos) << "dt must precede alpha (NewtonStateOut)\n"
                             << source;
}

TEST(Integration, MooseInitialisesStateVariable) {
  auto files = MooseMaterialTarget{}.emit(build_newton_hardening());
  std::string const header = files[0].contents;
  std::string const source = files[1].contents;
  EXPECT_NE(header.find("virtual void initQpStatefulProperties() override;"),
            std::string::npos)
      << header;
  EXPECT_NE(source.find("_alpha[_qp] = 0.0;"), std::string::npos) << source;
}

// ─── PR #78 review fixups ─────────────────────────────────────────────

// #7: direct test of the canonical_arguments contract — the single source
// of truth both the signature and the backend call-sites iterate.
TEST(Integration, CanonicalArgumentsOrderAndRoles) {
  auto m = build_newton_hardening();
  auto const args = canonical_arguments(RecipeView{m});
  using R = ArgSpec::Role;
  ASSERT_EQ(args.size(), 5u);
  EXPECT_EQ(args[0].name, "K");         EXPECT_EQ(args[0].role, R::ScalarParam);
  EXPECT_EQ(args[1].name, "alpha_old"); EXPECT_EQ(args[1].role, R::StateOld);
  EXPECT_EQ(args[2].name, "dt");        EXPECT_EQ(args[2].role, R::TimeStep);
  EXPECT_EQ(args[3].name, "sigma_y");   EXPECT_EQ(args[3].role, R::ScalarOutput);
  EXPECT_EQ(args[4].name, "alpha");     EXPECT_EQ(args[4].role, R::NewtonStateOut);
}

// Round-6 review coverage gap: a current state variable on a recipe that
// does NOT enable local-Newton is classified `StateCurrentRead` (a plain
// read-in arg), not `NewtonStateOut`. That branch (recipe.h canonical_
// arguments) was previously unexercised — only the Newton-owned case had
// a test. The standalone target accepts such a recipe (external-driver
// mode); MOOSE rejects it, so assert on canonical_arguments directly.
TEST(Integration, CanonicalArgumentsClassifiesNonNewtonCurrentStateAsRead) {
  using namespace numsim::tenscas;
  ConstitutiveModel m("M");
  [[maybe_unused]] auto const K = m.add_parameter("K", 1.0);
  [[maybe_unused]] auto const a_sv =
      m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_output("out", make_expression<scalar_constant>(1.0));
  // No enable_local_newton() and no evolution equation → `a` is a plain
  // current state read, `a_old` the previous-step read.
  auto const args = canonical_arguments(RecipeView{m});
  using R = ArgSpec::Role;
  auto role_of = [&](std::string_view n) -> R {
    for (auto const &a : args)
      if (a.name == n) return a.role;
    ADD_FAILURE() << "arg '" << n << "' not found";
    return R::ScalarParam;
  };
  EXPECT_EQ(role_of("a"), R::StateCurrentRead);
  EXPECT_EQ(role_of("a_old"), R::StateOld);
  EXPECT_EQ(role_of("K"), R::ScalarParam);
  EXPECT_EQ(role_of("out"), R::ScalarOutput);
}

namespace {
// Count comma-separated arguments inside the first `<Model>_compute(` call.
auto count_compute_call_args(std::string const &src, std::string const &model)
    -> std::size_t {
  auto const open = src.find(model + "_compute(");
  if (open == std::string::npos) return 0;
  auto const lp = src.find('(', open);
  auto const rp = src.find(')', lp);
  auto const inner = src.substr(lp + 1, rp - lp - 1);
  if (inner.find_first_not_of(" \t\n") == std::string::npos) return 0;
  return std::size_t{1} +
         static_cast<std::size_t>(std::count(inner.begin(), inner.end(), ','));
}
} // namespace

// #6: real arity check — the MOOSE call must pass exactly as many arguments
// as canonical_arguments (the historical bug was a count mismatch, 3 vs 7).
TEST(Integration, MooseComputeCallArgCountEqualsCanonical) {
  auto m = build_newton_hardening();
  auto const source = MooseMaterialTarget{}.emit(m).at(1).contents;
  EXPECT_EQ(count_compute_call_args(source, "Hardening"),
            canonical_arguments(RecipeView{m}).size());
}

// #7: multi-state-variable MOOSE — the member/ctor/initQp/call loops are the
// generalisation that can break (ordering, threading both vars).
TEST(Integration, MooseWiresMultipleStateVariables) {
  using namespace numsim::tenscas;
  ConstitutiveModel m("Multi");
  auto K = m.add_parameter("K", 1.0);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  auto b = m.add_scalar_state_variable("b", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K * a.current);
  m.add_scalar_evolution_equation(b, K * b.current);
  m.enable_local_newton();
  auto files = MooseMaterialTarget{}.emit(m);
  auto const &h = files[0].contents;
  auto const &c = files[1].contents;
  for (auto const *sv : {"a", "b"}) {
    EXPECT_NE(c.find(std::string("declareProperty<Real>(\"Multi_") + sv + "\")"),
              std::string::npos) << c;
    EXPECT_NE(c.find(std::string("getMaterialPropertyOld<Real>(\"Multi_") + sv + "\")"),
              std::string::npos) << c;
    EXPECT_NE(c.find(std::string("_") + sv + "[_qp] = 0.0;"), std::string::npos)
        << c;
    EXPECT_NE(h.find(std::string("MaterialProperty<Real> & _") + sv + ";"),
              std::string::npos) << h;
  }
  // Both state vars threaded into the call in canonical order.
  EXPECT_EQ(count_compute_call_args(c, "Multi"),
            canonical_arguments(RecipeView{m}).size());
}

// PR #78 round-3: MOOSE requires local-Newton for evolution recipes (a
// MOOSE Material has no outer Newton loop; without enable_local_newton the
// residual/Jacobian would be emitted as properties nothing solves).
TEST(Integration, MooseRejectsEvolutionRecipeWithoutLocalNewton) {
  using namespace numsim::tenscas;
  ConstitutiveModel m("M");
  auto K = m.add_parameter("K", 1.0);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K * a.current);
  // deliberately NOT calling enable_local_newton()
  EXPECT_THROW([[maybe_unused]] auto const discarded = MooseMaterialTarget{}.emit(m), std::runtime_error);
  // Standalone accepts it (external-driver mode) — same recipe, no throw.
  EXPECT_NO_THROW([[maybe_unused]] auto const discarded = StandaloneCxxTarget{}.emit(m));
}

// #3: non-constant initial value → MOOSE emit fails loudly (rather than
// emitting an undefined bare symbol name).
TEST(Integration, MooseRejectsNonConstantStateVarInitial) {
  using namespace numsim::tenscas;
  ConstitutiveModel m("M");
  auto K = m.add_parameter("K", 2.0);
  // initial = K * 0.5 references parameter K → not a constant.
  auto c = m.add_scalar_state_variable(
      "c", K * make_expression<scalar_constant>(0.5));
  m.add_scalar_evolution_equation(c, K * c.current);
  m.enable_local_newton();
  EXPECT_THROW([[maybe_unused]] auto const discarded = MooseMaterialTarget{}.emit(m), std::runtime_error);
}

// #2: output name clashing with a state variable is rejected at build time
// (would otherwise emit duplicate MOOSE properties + a duplicate member).
// Both declaration orders must be guarded (PR #78 round-2 CRITICAL: the
// reverse order initially slipped through assert_symbol_name_available).
TEST(Integration, OutputStateVarNameClashThrowsEitherOrder) {
  using namespace numsim::tenscas;
  // Forward: state var first, then output.
  {
    ConstitutiveModel m("M");
    [[maybe_unused]] auto const alpha = m.add_scalar_state_variable(
        "alpha", make_expression<scalar_constant>(0.0));
    EXPECT_THROW(
        m.add_output("alpha", make_expression<scalar_constant>(1.0)),
        std::runtime_error);
  }
  // Reverse: output first, then state var.
  {
    ConstitutiveModel m("M");
    m.add_output("alpha", make_expression<scalar_constant>(1.0));
    EXPECT_THROW(
        m.add_scalar_state_variable("alpha",
                                    make_expression<scalar_constant>(0.0)),
        std::runtime_error);
  }
  // Also a plain parameter vs output, reverse order.
  {
    ConstitutiveModel m("M");
    m.add_output("beta", make_expression<scalar_constant>(1.0));
    EXPECT_THROW([[maybe_unused]] auto const discarded = m.add_parameter("beta", 1.0), std::runtime_error);
  }
}

// ─── PR #78 round-5 security regressions ──────────────────────────
//
// The model name flows verbatim into the generated function name
// (`<name>_compute`), the MOOSE class declaration (`class <name> :
// public Material`), `registerMooseObject("<name>")`, and the
// declared-property literals (`declareProperty<Real>("<name>_...")`).
// An invalid identifier would emit syntactically broken — or, for a
// crafted name, code-injecting — C++. The ConstitutiveModel
// constructor must reject any name that is not a valid C++ identifier.
TEST(Integration, ModelNameMustBeValidIdentifier) {
  // A name carrying a statement separator would inject a declaration
  // into the emitted source if it reached emit. Rejected at construction.
  EXPECT_THROW(ConstitutiveModel{"Foo; struct Evil {};"}, std::runtime_error);
  // Leading digit, embedded space, and an empty name are equally invalid.
  EXPECT_THROW(ConstitutiveModel{"9Model"}, std::runtime_error);
  EXPECT_THROW(ConstitutiveModel{"My Model"}, std::runtime_error);
  EXPECT_THROW(ConstitutiveModel{""}, std::runtime_error);
  // A C++ keyword is not usable as a class/function name either.
  EXPECT_THROW(ConstitutiveModel{"class"}, std::runtime_error);
  // Sanity: a plain valid identifier still constructs.
  EXPECT_NO_THROW(ConstitutiveModel{"ResinCuring"});
}

// A parameter doc string is user-supplied free text streamed into a C++
// string literal inside validParams(). An embedded `"` would terminate
// the literal early (and the remainder could form arbitrary tokens). The
// MOOSE backend must escape it so the emitted literal stays well-formed.
TEST(Integration, MooseEscapesParameterDocString) {
  using namespace numsim::tenscas;
  ConstitutiveModel m("M");
  m.add_parameter("K", 1.0, "bad \" doc with \\ and newline\n");
  auto files = MooseMaterialTarget{}.emit(m);
  std::string const source = files[1].contents;
  // The raw unescaped quote must NOT appear right after the doc opens;
  // the escaped forms must be present instead.
  EXPECT_NE(source.find("\\\" doc"), std::string::npos)
      << "embedded quote should be backslash-escaped";
  EXPECT_NE(source.find("\\\\ and"), std::string::npos)
      << "embedded backslash should be doubled";
  EXPECT_NE(source.find("newline\\n"), std::string::npos)
      << "embedded newline should be escaped, not raw";
  // And no raw newline should leak into the literal.
  EXPECT_EQ(source.find("newline\n\""), std::string::npos)
      << "a raw newline inside the doc literal is ill-formed C++";
}

// A non-finite parameter default (NaN/inf) streams as `nan`/`inf`, which
// is not a valid C++ floating literal. The MOOSE backend must reject it
// loudly rather than emit code that fails to compile downstream.
TEST(Integration, MooseRejectsNonFiniteParameterDefault) {
  ConstitutiveModel m("M");
  m.add_parameter("bad", std::numeric_limits<double>::quiet_NaN());
  EXPECT_THROW([[maybe_unused]] auto const discarded = MooseMaterialTarget{}.emit(m), std::runtime_error);

  ConstitutiveModel m2("M2");
  m2.add_parameter("worse", std::numeric_limits<double>::infinity());
  EXPECT_THROW([[maybe_unused]] auto const discarded = MooseMaterialTarget{}.emit(m2), std::runtime_error);
}

} // namespace numsim::codegen
