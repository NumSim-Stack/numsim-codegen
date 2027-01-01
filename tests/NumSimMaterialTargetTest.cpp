// Phase B (graph-coupled roadmap): NumSimMaterialTarget emits a numsim-materials
// rate-function material conforming to the rk_integrator contract — `rate` (= f)
// and `rate_derivative` (= ∂f/∂x via tenscas::diff) as Local-edge properties.
//
// These are STRUCTURAL checks on the emitted text. The end-to-end proof (the
// generated header compiles against real numsim-materials with g++-14 and runs
// through rk_integrator, converging to e^K) was done as a cross-repo spike; it
// can't run in this repo's CI without the numsim-materials toolchain.

#include <numsim_codegen/numsim_codegen.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <gtest/gtest.h>

#include <format>
#include <limits>
#include <set>
#include <string>

namespace numsim::codegen {
namespace {

using namespace numsim::tenscas;

// Linear hardening dα/dt = K·α — the canonical first-increment recipe.
auto build_linear_hardening() -> ConstitutiveModel {
  ConstitutiveModel m("LinearHardening");
  auto K = m.add_parameter("K", -1.0);
  auto alpha =
      m.add_scalar_state_variable("alpha", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(alpha, K * alpha.current);
  return m;
}

auto header_of(std::vector<EmittedFile> const &files) -> std::string {
  for (auto const &f : files)
    if (f.kind == EmittedFile::Kind::Header) return f.contents;
  return {};
}

// Returns the emit() exception message (or a sentinel) so a rejection test can
// assert WHICH guard fired, not merely that *some* runtime_error was thrown.
auto emit_throw_message(ConstitutiveModel const &m) -> std::string {
  try {
    // Expected to throw; the [[nodiscard]] return is never reached.
    [[maybe_unused]] auto const discarded = NumSimMaterialTarget{}.emit(m);
  } catch (std::exception const &e) {
    return e.what();
  }
  return "<did not throw>";
}

TEST(NumSimMaterialTarget, EmitsHeaderAndJsonConfig) {
  auto m = build_linear_hardening();
  auto files = NumSimMaterialTarget{}.emit(m);
  ASSERT_EQ(files.size(), 2u);
  EXPECT_EQ(files[0].filename, "LinearHardening.h");
  EXPECT_EQ(files[0].kind, EmittedFile::Kind::Header);
  EXPECT_EQ(files[1].filename, "LinearHardening.config.json");
}

TEST(NumSimMaterialTarget, MaterialConformsToRkIntegratorContract) {
  auto const src = header_of(NumSimMaterialTarget{}.emit(build_linear_hardening()));
  // CRTP material_base subclass.
  EXPECT_NE(src.find("class LinearHardening final"), std::string::npos) << src;
  EXPECT_NE(src.find("material_base<LinearHardening<Traits>, Traits>"),
            std::string::npos)
      << src;
  // The two contract properties: rate (with compute callback) + rate_derivative.
  EXPECT_NE(src.find("add_output<value_type>(\n            \"rate\")"),
            std::string::npos)
      << src;
  EXPECT_NE(src.find("add_output<value_type>(\"rate_derivative\")"),
            std::string::npos)
      << src;
  EXPECT_NE(src.find("add_callback(&LinearHardening::compute,\n"
                     "                       m_rate,\n"
                     "                       m_rate_derivative)\n"
                     "        .reads(m_alpha);"),
            std::string::npos)
      << src;
  // State read from the integrator over a Local edge.
  EXPECT_NE(src.find("add_input<value_type>(\n            m_integrator_source, "
                     "\"state\",\n            numsim::materials::EdgeKind::Local)"),
            std::string::npos)
      << src;
}

TEST(NumSimMaterialTarget, ComputeEmitsRateAndDerivative) {
  auto const src = header_of(NumSimMaterialTarget{}.emit(build_linear_hardening()));
  // f = K·α  → rate; ∂f/∂α = K → rate_derivative (tenscas::diff).
  EXPECT_NE(src.find("[[maybe_unused]] const auto alpha = m_alpha.get();"),
            std::string::npos)
      << src;
  EXPECT_NE(src.find("auto t0 = m_K * alpha;"), std::string::npos) << src;
  EXPECT_NE(src.find("m_rate = t0;"), std::string::npos) << src;
  EXPECT_NE(src.find("m_rate_derivative = m_K;"), std::string::npos) << src;
}

TEST(NumSimMaterialTarget, ParameterSchemaUsesRecipeDefault) {
  auto const src = header_of(NumSimMaterialTarget{}.emit(build_linear_hardening()));
  // The recipe default (-1) flows into the material's parameter schema.
  EXPECT_NE(src.find("insert<value_type>(\"K\").template "
                     "add<numsim_core::set_default>(value_type{-1})"),
            std::string::npos)
      << src;
  EXPECT_NE(src.find("insert<std::string>(\"integrator_source\")"),
            std::string::npos)
      << src;
}

TEST(NumSimMaterialTarget, JsonWiresIntegratorToMaterial) {
  auto files = NumSimMaterialTarget{}.emit(build_linear_hardening());
  std::string json;
  for (auto const &f : files)
    if (f.filename == "LinearHardening.config.json") json = f.contents;
  EXPECT_NE(json.find("\"type\": \"rk_integrator\""), std::string::npos) << json;
  EXPECT_NE(json.find("\"function\": \"LinearHardening\""), std::string::npos)
      << json;
  EXPECT_NE(json.find("\"integrator_source\": \"integrator\""),
            std::string::npos)
      << json;
  EXPECT_NE(json.find("\"K\": -1"), std::string::npos) << json;
}

TEST(NumSimMaterialTarget, RejectsTensorStateMissingEvolution) {
  // Tensor-valued state is out of scope (needs Mandel + the vector solver,
  // numsim-materials#11/#12). Evolution is scalar-only in the recipe API, so a
  // tensor state has no evolution equation and is rejected by the equation-count
  // guard (the tensor-kind branch is defensive/unreachable via the public API).
  ConstitutiveModel m("TensorState");
  m.add_tensor_state_variable("ep", 3, 2, make_expression<tensor_zero>(3, 2));
  EXPECT_THROW([[maybe_unused]] auto const discarded = NumSimMaterialTarget{}.emit(m), std::runtime_error);
}

TEST(NumSimMaterialTarget, RejectsMultipleCoupledStates) {
  ConstitutiveModel m("Coupled");
  auto K1 = m.add_parameter("K1", 1.0);
  auto K2 = m.add_parameter("K2", 2.0);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  auto b = m.add_scalar_state_variable("b", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K1 * b.current);
  m.add_scalar_evolution_equation(b, K2 * a.current);
  // Hits the equation-count guard.
  EXPECT_NE(emit_throw_message(m).find("exactly one scalar state variable"),
            std::string::npos);
}

// Review #88: silently dropping a declared output/tangent/input is worse than a
// hard failure for a code generator — reject loudly instead. Round-2: each test
// asserts WHICH guard fired (message substring), not just that it threw.
// Phase B.1: a scalar output is now emitted as its own `<name>` property with an
// `update_<name>()` callback computed from the state + parameters.
TEST(NumSimMaterialTarget, EmitsScalarOutputProperty) {
  ConstitutiveModel m("WithScalarOutput");
  auto K = m.add_parameter("K", -1.0);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K * a.current);
  m.add_output("energy", K * a.current * a.current); // state + param, scalar
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  EXPECT_NE(h.find("add_callback(&WithScalarOutput::update_energy,\n"
                   "                       m_out_energy)\n        .reads(m_a);"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("void update_energy() {"), std::string::npos) << h;
  EXPECT_NE(h.find("value_type& m_out_energy;"), std::string::npos) << h;
}

// Phase B (tensor path): a tensor stress output computed from a scalar state and
// a tensor strain input IS emitted — strain wired as a Global-edge input, stress
// as a tmech tensor property with its own callback. (No tensor STATE here, so no
// Mandel/vector solver needed.)
TEST(NumSimMaterialTarget, EmitsTensorStressOutput) {
  ConstitutiveModel m("WithTensorStress");
  auto mu = m.add_parameter("mu", 0.5);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, mu * a.current);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  m.add_output("stress", a.current * eps, roles::Stress);
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  EXPECT_NE(h.find("#include <tmech/tmech.h>"), std::string::npos) << h;
  // strain wired as a Global-edge tensor input from a `strain_source` producer
  EXPECT_NE(h.find("add_input<tmech::tensor<value_type, 3, 2>>"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("numsim::materials::EdgeKind::Global"), std::string::npos)
      << h;
  EXPECT_NE(h.find("insert<std::string>(\"strain_source\")"), std::string::npos)
      << h;
  // stress published as a tmech tensor property with its own callback
  EXPECT_NE(h.find("add_output<tmech::tensor<value_type, 3, 2>>(\n"
                   "            \"stress\")"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("add_callback(&WithTensorStress::update_stress,\n"
                   "                       m_out_stress)\n"
                   "        .reads(m_a, m_strain);"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("void update_stress() {"), std::string::npos) << h;
}

// #142: a tensor_to_scalar output (scalar-from-tensor, e.g. trace(strain)) is
// expressible on the recipe but this target's output wiring does not support
// it yet — the guard must reject LOUDLY (never bad_variant_access, never a
// silently dropped output).
TEST(NumSimMaterialTarget, RejectsTensorToScalarOutput) {
  ConstitutiveModel m("WithT2sOutput");
  auto K = m.add_parameter("K", -1.0);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K * a.current);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  m.add_output("tr_strain", trace(eps));
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("tensor_to_scalar"), std::string::npos) << msg;
  EXPECT_NE(msg.find("tr_strain"), std::string::npos) << msg;
}

// A tensor input named like a synthesized member must be rejected (it would
// emit a duplicate `m_rate` member). The recipe permits the name (it isn't a
// recipe-reserved word); the emitter's uniqueness guard catches it.
TEST(NumSimMaterialTarget, RejectsTensorInputCollidingWithSynthesizedMember) {
  ConstitutiveModel m("InputNameClash");
  auto K = m.add_parameter("K", -1.0);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K * a.current);
  auto rate = m.add_tensor_input("rate", 3, 2, roles::Strain); // → m_rate clash
  m.add_output("stress", a.current * rate, roles::Stress);
  EXPECT_NE(emit_throw_message(m).find("would be duplicated"), std::string::npos);
}

// An input "strain" alongside a parameter "strain_source" both want
// m_strain_source — the recipe allows the two distinct symbols, the emitter
// uniqueness guard rejects the collision.
TEST(NumSimMaterialTarget, RejectsInputSourceParamCollision) {
  ConstitutiveModel m("SourceNameClash");
  auto K = m.add_parameter("K", -1.0);
  auto ss = m.add_parameter("strain_source", 1.0); // collides with strain's _source
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, (K + ss) * a.current);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  m.add_output("stress", a.current * eps, roles::Stress);
  EXPECT_NE(emit_throw_message(m).find("would be duplicated"), std::string::npos);
}

// Scalar inputs are not yet wired (tensor inputs ARE) — rejected loudly.
TEST(NumSimMaterialTarget, RejectsScalarInput) {
  ConstitutiveModel m("WithScalarInput");
  auto K = m.add_parameter("K", -1.0);
  m.add_scalar_input("temperature"); // scalar inputs are a follow-up
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K * a.current);
  EXPECT_NE(emit_throw_message(m).find("scalar input"), std::string::npos);
}

// Review #88 (cpp-pro): a parameter named like an emitted fixed member would
// produce a duplicate member / ctor initializer in the generated material.
TEST(NumSimMaterialTarget, RejectsReservedParameterName) {
  ConstitutiveModel m("ReservedParam");
  auto rate = m.add_parameter("rate", 1.0); // collides with m_rate
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, rate * a.current);
  EXPECT_NE(emit_throw_message(m).find("collides with an emitted member"),
            std::string::npos);
}

// Round-2 (code-reviewer M2): the STATE-name reserved guard branch — previously
// untested (only the parameter loop was covered).
TEST(NumSimMaterialTarget, RejectsReservedStateName) {
  ConstitutiveModel m("ReservedState");
  auto K = m.add_parameter("K", -1.0);
  // state literally named `rate` → would emit a duplicate m_rate member.
  auto rate =
      m.add_scalar_state_variable("rate", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(rate, K * rate.current);
  // Pin to the STATE branch specifically (the param branch shares the "collides"
  // substring).
  EXPECT_NE(emit_throw_message(m).find("state variable name 'rate'"),
            std::string::npos);
}

// Phase D: the consistent tangent dσ/dε is emitted as a rank-4 tensor property
// via tenscas::diff(stress, strain). With a strain-INDEPENDENT rate (dα/dε=0) this is
// the exact consistent tangent. For σ=2μ·ε the tangent is 2μ·P_sym, so the
// emitted rank-4 RHS is minor-symmetric (otimesu + otimesl).
TEST(NumSimMaterialTarget, EmitsConsistentTangent) {
  ConstitutiveModel m("WithTangent");
  auto mu = m.add_parameter("mu", 0.5);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, mu * a.current);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  m.add_algorithmic_tangent("dstress_dstrain", "stress", "strain");
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  // rank-4 tensor property + its own callback
  EXPECT_NE(h.find("add_output<tmech::tensor<value_type, 3, 4>>(\n"
                   "            \"dstress_dstrain\")"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("void update_dstress_dstrain() {"), std::string::npos) << h;
  // minor-symmetric: both otimesu AND otimesl present in the tangent RHS
  EXPECT_NE(h.find("tmech::otimesu"), std::string::npos) << h;
  EXPECT_NE(h.find("tmech::otimesl"), std::string::npos) << h;
}

// A tangent whose `of_output` is not a declared tensor output is rejected.
TEST(NumSimMaterialTarget, RejectsTangentOfMissingStress) {
  ConstitutiveModel m("BadTangent");
  auto mu = m.add_parameter("mu", 0.5);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, mu * a.current);
  m.add_tensor_input("strain", 3, 2, roles::Strain);
  m.add_algorithmic_tangent("dstress_dstrain", "stress", "strain"); // no "stress"
  EXPECT_NE(emit_throw_message(m).find("not a declared tensor output"),
            std::string::npos);
}

// Review #88 (cpp-pro): a rate function cannot depend on dt / old-state /
// inputs — the integrator owns discretization. Reject at emit time rather than
// emitting an unbound identifier that fails the consumer's build.
TEST(NumSimMaterialTarget, RejectsRateDependingOnOldState) {
  ConstitutiveModel m("UsesOldState");
  auto K = m.add_parameter("K", -1.0);
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  // rate references a.previous (the old-step value) — invalid for a rate fn.
  m.add_scalar_evolution_equation(a, K * (a.current - a.previous));
  EXPECT_NE(emit_throw_message(m).find("neither the state"), std::string::npos);
}

// Round-2 (cpp-pro): a non-finite default would emit `value_type{nan}`/`{inf}`
// (no such C++ literal) and an invalid JSON number — reject at emit time.
TEST(NumSimMaterialTarget, RejectsNonFiniteDefault) {
  ConstitutiveModel m("NonFinite");
  auto K = m.add_parameter("K", std::numeric_limits<double>::infinity());
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K * a.current);
  EXPECT_NE(emit_throw_message(m).find("non-finite default"), std::string::npos);
}

// Review #88 (cpp-pro / code-reviewer): non-round float defaults must round-trip
// exactly into the emitted C++ and JSON (not truncate to ~6 sig figs).
TEST(NumSimMaterialTarget, FloatDefaultRoundTrips) {
  ConstitutiveModel m("Precise");
  auto K = m.add_parameter("K", 1.0 / 3.0); // 0.3333333333333333
  auto a = m.add_scalar_state_variable("a", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(a, K * a.current);
  auto const src = header_of(NumSimMaterialTarget{}.emit(m));
  // 6-sig-fig truncation would emit "0.333333"; the emitter uses the shortest
  // round-tripping representation (std::format), reproduced here so the
  // assertion can't drift from the formatter.
  EXPECT_EQ(src.find("value_type{0.333333}"), std::string::npos) << src;
  EXPECT_NE(src.find("value_type{" + std::format("{}", 1.0 / 3.0) + "}"),
            std::string::npos)
      << src;
}

// ─── Phase 2a: Mode-B strain-coupled residual emission ───────────────────────

// A return-map recipe R(z, ε) = z − c·tr(ε), σ = z·ε. The state z is solved
// implicitly by local_newton; the material drives the Newton loop itself.
auto build_return_map() -> ConstitutiveModel {
  ConstitutiveModel m("ReturnMap");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_output("stress", z.current * eps);
  return m;
}

// #142 review: the residual (Mode-B) path has its own output loop, so it needs
// its own rejection — the guard must fire there too.
TEST(NumSimMaterialTarget, RejectsTensorToScalarOutputOnResidualPath) {
  ConstitutiveModel m("ReturnMapT2s");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_output("stress", z.current * eps);
  m.add_output("tr_strain", trace(eps));
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("tensor_to_scalar"), std::string::npos) << msg;
  EXPECT_NE(msg.find("tr_strain"), std::string::npos) << msg;
}

// The emitted residual material conforms to the Mode-B (caller-driven)
// contract: a material_ref<local_newton>, a solve(eval) call, the
// residual and its jacobian inside the eval lambda, an owned history state, and
// the stress output bound to compute().
TEST(NumSimMaterialTarget, EmitsModeBResidualMaterial) {
  auto const h = header_of(NumSimMaterialTarget{}.emit(build_return_map()));
  // Mode-B structural surface.
  EXPECT_NE(h.find("using solver_type = numsim::materials::local_newton<Traits>"),
            std::string::npos) << h;
  EXPECT_NE(h.find("add_material_ref<solver_type>"), std::string::npos) << h;
  EXPECT_NE(h.find("m_solver.get().solve(eval)"), std::string::npos) << h;
  EXPECT_NE(h.find("add_history_output<value_type>(\"z\")"), std::string::npos)
      << h;
  // One callback fills the stress and the state from the strain.
  EXPECT_NE(h.find("add_callback(&ReturnMap::compute,\n"
                   "                       m_out_stress,\n"
                   "                       m_z)\n        .reads(m_strain);"),
            std::string::npos)
      << h;
  // The clamp is the material's, on a converged solution only.
  EXPECT_NE(h.find("if (!ncg_solution.converged)"), std::string::npos) << h;
  EXPECT_NE(h.find("dz = std::max(ncg_solution.x, value_type{0});"),
            std::string::npos)
      << h;
  // The eval lambda returns {residual, jacobian}.
  EXPECT_NE(h.find("return {residual, jacobian};"), std::string::npos) << h;
  // Pin the RESIDUAL RHS, not just the jacobian — the load-bearing output. A
  // dropped coupling term or wrong sign must fail here, at the always-run unit
  // layer (the tensor e2e is a separate, heavier layer). R = z − c·tr(ε): the rendered scalar
  // must reference the state z and the strain trace.
  EXPECT_NE(h.find("const value_type residual = "), std::string::npos) << h;
  EXPECT_NE(h.find("tmech::trace(strain)"), std::string::npos) << h;
  // ∂R/∂z = 1 exactly, rendered "1.0" (terminating ';' so "= 1.5" etc can't
  // false-match).
  EXPECT_NE(h.find("const value_type jacobian = 1.0;"), std::string::npos) << h;
  // State applied as old + increment.
  EXPECT_NE(h.find("m_z.new_value() = m_z.old_value() + dz"), std::string::npos)
      << h;
  // The solver_source param is required.
  EXPECT_NE(h.find("insert<std::string>(\"solver_source\")"), std::string::npos)
      << h;
}

// Two outputs share the single compute() body and one block of temporaries:
// no temporary may be declared twice, and EVERY output must drive the solve
// (one callback fills them all), not just the first.
TEST(NumSimMaterialTarget, MultiOutputResidualSharesCseAndDrivesAll) {
  ConstitutiveModel m("MultiOut");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_output("stress", sin(z.current) * eps);  // CSE temp
  m.add_output("stress2", cos(z.current) * eps); // CSE temp
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  // Both outputs drive the solve.
  EXPECT_NE(h.find("add_callback(&MultiOut::compute,\n"
                   "                       m_out_stress,\n"
                   "                       m_out_stress2,\n"),
            std::string::npos)
      << h;
  // Each temporary of compute() is declared exactly once in its scope.
  auto const post = h.substr(h.find("const value_type z = m_z.new_value();"));
  std::set<std::string> declared;
  std::size_t temps = 0;
  for (auto pos = post.find("auto t"); pos != std::string::npos;
       pos = post.find("auto t", pos + 1)) {
    auto const name = post.substr(pos + 5, post.find(' ', pos + 5) - pos - 5);
    EXPECT_TRUE(declared.insert(name).second) << name << " redeclared:\n" << h;
    ++temps;
  }
  EXPECT_GE(temps, 2u) << h;
}

// Review (cpp-pro): a residual must not reference the previous-step state
// `<state>_old` — it is a declared symbol (so the recipe accepts it) but has no
// local in the emitted compute(), which would emit an unbound identifier. Guard
// at emit time.
// #92: a residual referencing the PREVIOUS-step state is now legitimate (the
// increment form Δ = z.current − z.previous, e.g. J2's plastic multiplier). The
// `_old` value is bound as a compute()-local, no longer rejected as unbound.
TEST(NumSimMaterialTarget, EmitsResidualReferencingOldState) {
  ConstitutiveModel m("UsesOld");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  // R = (z − z_old) − c·tr(ε): references the previous-step state.
  m.add_scalar_residual_equation(z, z.current - z.previous - c * trace(eps));
  m.add_output("stress", z.current * eps);
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  // The previous value is bound as a local from the history's old_value().
  EXPECT_NE(h.find("const value_type z_old = m_z.old_value();"),
            std::string::npos)
      << h;
}

// #92: a TENSOR internal variable (updated by a post-solve equation, not solved)
// is emitted as tensor history — the capability numsim-core#16 unlocked. This is
// what makes a return map path-dependent (e.g. J2 plastic strain εᵖ).
TEST(NumSimMaterialTarget, EmitsTensorInternalVariableHistory) {
  ConstitutiveModel m("WithInternal");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  auto acc = m.add_tensor_state_variable(
      "acc", 3, 2, make_expression<tensor_zero>(3, std::size_t{2}));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_tensor_update_equation(acc, acc.previous + z.current * eps); // acc += z·ε
  m.add_output("stress", z.current * eps);
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  // tensor history: ctor add_history_output<tensor> + member.
  EXPECT_NE(h.find("add_history_output<tmech::tensor<value_type, 3, 2>>(\"acc\")"),
            std::string::npos) << h;
  EXPECT_NE(h.find("numsim_core::history_property<tmech::tensor<value_type, 3, 2>>& "
                   "m_acc;"),
            std::string::npos) << h;
  // previous value bound + post-solve update emitted.
  EXPECT_NE(h.find("const auto& acc_old = m_acc.old_value();"),
            std::string::npos) << h;
  EXPECT_NE(h.find("m_acc.new_value() = "), std::string::npos) << h;
  // Pin the update RHS, not just that an assignment exists: acc.new = acc_old +
  // z·ε. A dropped acc_old, wrong operand, or a collapse to 0 must fail here (the
  // tensor e2e is gcc-gated — this always-run layer is the only guard).
  EXPECT_NE(h.find("z * strain"), std::string::npos) << h;   // z·ε term
  EXPECT_NE(h.find("+ acc_old"), std::string::npos) << h;    // accumulation
}

// A state variable that is neither solved (residual) nor updated (update
// equation) is a dangling declaration — rejected loudly.
TEST(NumSimMaterialTarget, RejectsDanglingStateVariable) {
  ConstitutiveModel m("Dangling");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  [[maybe_unused]] auto const acc = m.add_tensor_state_variable(
      "acc", 3, 2, make_expression<tensor_zero>(3, std::size_t{2})); // no eq
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_output("stress", z.current * eps);
  EXPECT_NE(emit_throw_message(m).find(
                "neither the Newton unknown (a residual) nor an internal"),
            std::string::npos);
}

// #92: a SCALAR internal variable (e.g. accumulated plastic strain p += Δ) — the
// scalar-update path, distinct from the tensor one above.
TEST(NumSimMaterialTarget, EmitsScalarInternalVariableHistory) {
  ConstitutiveModel m("ScalarInternal");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  auto p = m.add_scalar_state_variable("p", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_scalar_update_equation(p, p.previous + z.current); // p += z
  m.add_output("stress", z.current * eps);
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  EXPECT_NE(h.find("add_history_output<value_type>(\"p\")"), std::string::npos)
      << h;
  EXPECT_NE(h.find("const value_type p_old = m_p.old_value();"),
            std::string::npos) << h;
  EXPECT_NE(h.find("m_p.new_value() = "), std::string::npos) << h;
  EXPECT_NE(h.find("p_old"), std::string::npos) << h; // update reads p_old
}

// API fail-early (cr#2): a state solved by a residual cannot also be an internal
// variable, and an internal var carries at most one update equation.
TEST(NumSimMaterialTarget, RejectsResidualStateGivenUpdateEquation) {
  ConstitutiveModel m("Both");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  EXPECT_THROW(m.add_scalar_update_equation(z, z.current), std::runtime_error);
}

TEST(NumSimMaterialTarget, RejectsSecondUpdateEquation) {
  ConstitutiveModel m("TwoUpdates");
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  auto acc = m.add_tensor_state_variable(
      "acc", 3, 2, make_expression<tensor_zero>(3, std::size_t{2}));
  m.add_tensor_update_equation(acc, acc.previous + z.current * eps);
  EXPECT_THROW(m.add_tensor_update_equation(acc, acc.previous),
               std::runtime_error);
}

// #92 (cr#6): an internal variable's POST-UPDATE (current) value is NOT bound —
// only its `_old`. An output referencing the current value is rejected. This is
// load-bearing for the tangent (see the emitter comment).
TEST(NumSimMaterialTarget, RejectsOutputReferencingInternalCurrent) {
  ConstitutiveModel m("UsesInternalCurrent");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  auto acc = m.add_tensor_state_variable(
      "acc", 3, 2, make_expression<tensor_zero>(3, std::size_t{2}));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_tensor_update_equation(acc, acc.previous + z.current * eps);
  m.add_output("bad", acc.current); // references the internal var's CURRENT value
  EXPECT_NE(emit_throw_message(m).find(
                "not a declared tensor input or an internal variable's previous"),
            std::string::npos);
}

// cpp-pro MED#1: state whose name ends in _old + an internal var whose `_old`
// local collides with the synthesized `d<state>` increment local.
TEST(NumSimMaterialTarget, RejectsInternalVarCollidingWithIncrementLocal) {
  ConstitutiveModel m("IncCol");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto a = m.add_scalar_state_variable("alpha_old",
                                       make_expression<scalar_constant>(0.0));
  auto d = m.add_tensor_state_variable(
      "dalpha", 3, 2, make_expression<tensor_zero>(3, std::size_t{2}));
  m.add_scalar_residual_equation(a, a.current - c * trace(eps));
  m.add_tensor_update_equation(d, d.previous + a.current * eps);
  m.add_output("stress", a.current * eps);
  EXPECT_NE(emit_throw_message(m).find("Newton-increment local"),
            std::string::npos);
}

// cpp-pro MED#2: an internal-variable name colliding with a reserved emit-local.
TEST(NumSimMaterialTarget, RejectsReservedInternalVarName) {
  ConstitutiveModel m("ResvInternal");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z = m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  auto ev = m.add_tensor_state_variable(
      "eval", 3, 2, make_expression<tensor_zero>(3, std::size_t{2}));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_tensor_update_equation(ev, ev.previous + z.current * eps);
  m.add_output("stress", z.current * eps);
  EXPECT_NE(emit_throw_message(m).find("internal-variable name"),
            std::string::npos);
}

// Review (cpp-pro / code-reviewer): the emitter synthesizes the fixed member
// `m_solver` and the compute() locals `eval`/`residual`/`jacobian`. A recipe
// symbol named like one of these must be rejected with a rename message, not
// surface as a downstream redefinition.
TEST(NumSimMaterialTarget, RejectsSolverNameCollisionOnResidualMaterial) {
  ConstitutiveModel m("SolverClash");
  auto solver = m.add_parameter("solver", 2.0); // collides with m_solver
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - solver * trace(eps));
  m.add_output("stress", z.current * eps);
  EXPECT_NE(emit_throw_message(m).find("rename"), std::string::npos);
}

// ...and a state named like a compute() local (`residual`) is rejected too.
TEST(NumSimMaterialTarget, RejectsResidualLocalNameCollision) {
  ConstitutiveModel m("LocalClash");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto residual = m.add_scalar_state_variable(
      "residual", make_expression<scalar_constant>(0.0)); // collides
  m.add_scalar_residual_equation(residual, residual.current - c * trace(eps));
  m.add_output("stress", residual.current * eps);
  EXPECT_NE(emit_throw_message(m).find("rename"), std::string::npos);
}

// The strain-coupled consistent tangent is a follow-up (PR 2b): an algorithmic
// tangent on a residual material must be rejected with a message naming PR 2b,
// not silently dropped.
// Phase 2b: the strain-coupled consistent tangent dσ/dε for a Mode-B residual
// material. σ = z·ε, R = z − c·tr(ε) ⇒
//   dσ/dε = ∂σ/∂ε + ∂σ/∂z ⊗ dz/dε = z·I⁴ˢ + ε ⊗ (c·I),   dz/dε = −∂R/∂ε/∂R/∂z = c·I.
// The correction term ε⊗(c·I) is what a naive ∂σ/∂ε alone would drop.
TEST(NumSimMaterialTarget, EmitsConsistentTangentForResidualMaterial) {
  auto m = build_return_map();
  m.add_algorithmic_tangent("dstress_dstrain", "stress", "strain");
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));

  // Emitted as a rank-4 output, filled by compute() like every output.
  EXPECT_NE(h.find("add_output<tmech::tensor<value_type, 3, 4>>"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("add_callback(&ReturnMap::compute,\n"
                   "                       m_out_stress,\n"
                   "                       m_out_dstress_dstrain,\n"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("tmech::tensor<value_type, 3, 4>& m_out_dstress_dstrain;"),
            std::string::npos)
      << h;

  // The implicit correction ∂σ/∂z ⊗ dz/dε: ∂σ/∂z = ε (the strain), assembled as
  // an outer product. Pinning this is the whole point — a dropped coupling term
  // would still leave a plausible-but-wrong ∂σ/∂ε.
  EXPECT_NE(h.find("tmech::otimes(strain,"),
            std::string::npos)
      << h;
  // dz/dε = −∂R/∂ε/∂R/∂z carries a negation — pin the sign (a dropped/flipped
  // sign flips the coupling term, which the compiler-independent layer must
  // catch, not only the gcc-gated numeric e2e).
  EXPECT_NE(h.find("-1.0 *"), std::string::npos) << h;
  // The explicit base term ∂σ/∂ε = z·I⁴ˢ: minor-symmetric identity (BOTH otimesu
  // AND otimesl — mirroring the rate-path tangent test) scaled by the state z.
  EXPECT_NE(h.find("tmech::otimesu(tmech::eye<double, 3, 2>()"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("tmech::otimesl(tmech::eye<double, 3, 2>()"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("z * "), std::string::npos) << h; // the z·I⁴ˢ coefficient
  EXPECT_NE(h.find("m_out_dstress_dstrain ="), std::string::npos) << h;

  // The tangent is evaluated AFTER the solve (uses the converged z).
  auto const solve_at = h.find("m_solver.get().solve(eval)");
  auto const tangent_at = h.find("m_out_dstress_dstrain =");
  ASSERT_NE(solve_at, std::string::npos);
  ASSERT_NE(tangent_at, std::string::npos);
  EXPECT_LT(solve_at, tangent_at) << "tangent must use the converged state";
}

// The coupling term is gated on the increment not having been clamped, and the
// gate reads the first solve's result instead of calling the solver again.
TEST(NumSimMaterialTarget, GatesTangentCouplingWithoutASecondSolve) {
  auto m = build_return_map();
  m.add_algorithmic_tangent("dstress_dstrain", "stress", "strain");
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  EXPECT_NE(h.find("const bool ncg_at_root = !(ncg_solution.x < value_type{0});"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("if (ncg_at_root) {"), std::string::npos) << h;
  auto const first = h.find("m_solver.get().solve(");
  ASSERT_NE(first, std::string::npos);
  EXPECT_EQ(h.find("m_solver.get().solve(", first + 1), std::string::npos) << h;

  // Without a tangent no gate is emitted.
  auto const plain = header_of(NumSimMaterialTarget{}.emit(build_return_map()));
  EXPECT_EQ(plain.find("ncg_at_root"), std::string::npos) << plain;
}

// The `ncg_` prefix is reserved for the emitted gate locals.
TEST(NumSimMaterialTarget, RejectsReservedPrefixOnResidualMaterial) {
  ConstitutiveModel m("PrefixClash");
  auto c = m.add_parameter("ncg_at_root", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_output("stress", z.current * eps);
  EXPECT_NE(emit_throw_message(m).find("rename"), std::string::npos);
}

// A tangent can only differentiate a TENSOR (stress) output.
TEST(NumSimMaterialTarget, RejectsTangentOfScalarOutputOnResidualMaterial) {
  auto m = build_return_map();
  m.add_output("scalar_out", 2.0 * make_expression<scalar>("c"));
  m.add_algorithmic_tangent("dsc_dstrain", "scalar_out", "strain");
  EXPECT_NE(emit_throw_message(m).find("is scalar"), std::string::npos);
}

// wrt_input must be a declared tensor input.
TEST(NumSimMaterialTarget, RejectsTangentWrtUnknownInputOnResidualMaterial) {
  auto m = build_return_map();
  m.add_algorithmic_tangent("dstress_dghost", "stress", "ghost");
  EXPECT_NE(emit_throw_message(m).find("not a declared tensor input"),
            std::string::npos);
}

// The tangent output name shares the emitted-identifier collision surface. A
// name like "solver" is not a recipe symbol (so the request-time
// availability check passes) but collides with the emitted m_solver member —
// caught by the emit-time guard.
TEST(NumSimMaterialTarget, RejectsTangentNameCollidingWithEmittedMember) {
  auto m = build_return_map();
  m.add_algorithmic_tangent("solver", "stress", "strain");
  EXPECT_NE(emit_throw_message(m).find("collides"), std::string::npos);
}

// A residual material needs at least one output to anchor compute() (the output
// pull drives the solve) — reject loudly rather than emit an un-driven solve.
TEST(NumSimMaterialTarget, RejectsResidualWithoutOutput) {
  ConstitutiveModel m("NoOutput");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  EXPECT_NE(emit_throw_message(m).find("at least one output"),
            std::string::npos);
}

// Scalar inputs into a residual material are a follow-up — rejected for now.
TEST(NumSimMaterialTarget, RejectsScalarInputOnResidualMaterial) {
  ConstitutiveModel m("ScalarIn");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto temp = m.add_scalar_input("temperature");
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps) - temp);
  m.add_output("stress", z.current * eps);
  EXPECT_NE(emit_throw_message(m).find("scalar input"), std::string::npos);
}

// ── Stateless materials (no state variable, no equation) ───────────────────

// ψ = K/2 tr(ε)² + G dev(ε):dev(ε) → stress and tangent from one callback.
auto build_stateless_elastic() -> ConstitutiveModel {
  ConstitutiveModel m("StatelessElastic");
  auto K = m.add_parameter("K", 10.0);
  auto G = m.add_parameter("G", 4.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto const tr = trace(eps);
  m.add_hyperelastic_potential("stress", 0.5 * K * tr * tr + G * dot(dev(eps)),
                               eps, "tangent");
  return m;
}

// Fourier law q = -k g: rank-1 input and output, so the conductivity is rank 2.
auto build_stateless_fourier() -> ConstitutiveModel {
  ConstitutiveModel m("StatelessFourier");
  auto k = m.add_parameter("k", 2.5);
  auto g = m.add_tensor_input("temperature_gradient", 3, 1);
  m.add_output("heat_flux", -1.0 * k * g);
  m.add_algorithmic_tangent("conductivity", "heat_flux", "temperature_gradient");
  return m;
}

TEST(NumSimMaterialTarget, EmitsStatelessMaterial) {
  auto const m = build_stateless_elastic();
  auto const files = NumSimMaterialTarget{}.emit(m);
  ASSERT_EQ(files.size(), 2u);
  auto const h = header_of(files);
  EXPECT_EQ(h.find("unsymmetric_output"), std::string::npos);
  // One callback fills both outputs and reads the strain.
  EXPECT_NE(h.find("add_callback(&StatelessElastic::compute,\n"
                   "                       m_out_stress,\n"
                   "                       m_out_tangent)\n"
                   "        .reads(m_strain);"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("\"tangent\""), std::string::npos) << h;
  EXPECT_NE(h.find("add_output<tmech::tensor<value_type, 3, 4>>"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("insert<std::string>(\"strain_source\")"),
            std::string::npos)
      << h;
  // No integrator, no solver.
  EXPECT_EQ(h.find("integrator_source"), std::string::npos) << h;
  EXPECT_EQ(h.find("solver_source"), std::string::npos) << h;
  EXPECT_EQ(h.find("\"rate\""), std::string::npos) << h;
  EXPECT_NE(h.find("insert<value_type>(\"K\")"), std::string::npos) << h;
}

TEST(NumSimMaterialTarget, StatelessConfigHasNoSolverMaterial) {
  auto const files = NumSimMaterialTarget{}.emit(build_stateless_elastic());
  std::string json;
  for (auto const &f : files)
    if (f.kind == EmittedFile::Kind::Other) json = f.contents;
  EXPECT_NE(json.find("\"type\": \"StatelessElastic\""), std::string::npos)
      << json;
  EXPECT_NE(json.find("\"strain_source\": \"strain_producer\""),
            std::string::npos)
      << json;
  EXPECT_NE(json.find("\"K\": 10"), std::string::npos) << json;
  EXPECT_EQ(json.find("integrator"), std::string::npos) << json;
  EXPECT_EQ(json.find("solver"), std::string::npos) << json;
}

TEST(NumSimMaterialTarget, CanEmitAcceptsStatelessMaterial) {
  EXPECT_TRUE(NumSimMaterialTarget{}
                  .can_emit(build_stateless_elastic())
                  .has_value());
}

// A stress without a tangent is not a complete elastic material for the
// numsim-materials graph; the rejection also names the rate contract.
TEST(NumSimMaterialTarget, RejectsStatelessWithoutTangent) {
  ConstitutiveModel m("NoTangent");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("consistent tangent"), std::string::npos) << msg;
  EXPECT_NE(msg.find("exactly one scalar state variable"), std::string::npos)
      << msg;
}

// Only stress-role outputs need a tangent; the rule is per output, not per
// recipe.
TEST(NumSimMaterialTarget, RejectsSecondStressWithoutTangent) {
  ConstitutiveModel m("TwoStress");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  m.add_algorithmic_tangent("tangent", "stress", "strain");
  m.add_output("stress_b", mu * eps, roles::Stress);
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("stress output 'stress_b' has no consistent tangent"),
            std::string::npos)
      << msg;
  auto const verdict = NumSimMaterialTarget{}.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_EQ(verdict.error(), msg);
}

TEST(NumSimMaterialTarget, AcceptsNonStressOutputWithoutTangent) {
  auto m = build_stateless_fourier();
  auto g = m.tensor_symbol_map().front().second;
  m.add_output("flux_copy", 2.0 * g);
  EXPECT_TRUE(NumSimMaterialTarget{}.can_emit(m).has_value());
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  EXPECT_NE(h.find("m_out_flux_copy"), std::string::npos) << h;
}

// Two inputs of different dimension: a tangent across them cannot compile.
auto add_mixed_dim_tangents(ConstitutiveModel &m) {
  auto mu = m.add_parameter("mu", 0.5);
  auto e = m.add_tensor_input("e", 3, 2, roles::Strain);
  m.add_tensor_input("e2", 2, 2, roles::Strain);
  m.add_output("stress", mu * e, roles::Stress);
  m.add_algorithmic_tangent("C", "stress", "e");
  m.add_algorithmic_tangent("C2", "stress", "e2");
}

void expect_dimension_rejection(ConstitutiveModel const &m) {
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("consistent tangent 'C2': output 'stress' (dim 3) and "
                     "input 'e2' (dim 2) have different tensor dimensions"),
            std::string::npos)
      << msg;
  auto const verdict = NumSimMaterialTarget{}.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_EQ(verdict.error(), msg);
}

TEST(NumSimMaterialTarget, RejectsStatelessTangentDimensionMismatch) {
  ConstitutiveModel m("MixedDim");
  add_mixed_dim_tangents(m);
  expect_dimension_rejection(m);
}

TEST(NumSimMaterialTarget, RejectsRateTangentDimensionMismatch) {
  ConstitutiveModel m("MixedDimRate");
  auto K = m.add_parameter("K", -1.0);
  auto alpha =
      m.add_scalar_state_variable("alpha", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(alpha, K * alpha.current);
  add_mixed_dim_tangents(m);
  expect_dimension_rejection(m);
}

TEST(NumSimMaterialTarget, RejectsStatelessStatefulOutputRole) {
  ConstitutiveModel m("StatefulOut");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("h_new", eps, roles::History);
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("stateful role 'history' on output 'h_new'"),
            std::string::npos)
      << msg;
  auto const verdict = NumSimMaterialTarget{}.can_emit(m);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_EQ(verdict.error(), msg);
}

TEST(NumSimMaterialTarget, RejectsStatelessStatefulInputRole) {
  auto m = build_stateless_elastic();
  m.add_tensor_input("h", 3, 2, roles::History);
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("stateful role 'history' on input 'h'"),
            std::string::npos)
      << msg;
}

// Output kind and role are checked before the missing tangent.
TEST(NumSimMaterialTarget, RejectsStatelessScalarStressOutput) {
  ConstitutiveModel m("ScalarStress");
  auto c = m.add_parameter("c", 1.0);
  m.add_output("stress", c + c, roles::Stress);
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("output 'stress' must be a tensor or a scalar with role "
                     "strain_energy_density"),
            std::string::npos)
      << msg;
}

TEST(NumSimMaterialTarget, RejectsStatelessScalarOutput) {
  auto m = build_stateless_elastic();
  auto c = m.add_parameter("c", 1.0);
  m.add_output("twice", c + c);
  auto const msg = emit_throw_message(m);
  EXPECT_NE(msg.find("output 'twice' must be a tensor or a scalar with role "
                     "strain_energy_density"),
            std::string::npos)
      << msg;
}

TEST(NumSimMaterialTarget, RejectsStatelessScalarInput) {
  auto m = build_stateless_elastic();
  m.add_scalar_input("temperature");
  EXPECT_NE(emit_throw_message(m).find("scalar input"), std::string::npos);
}

TEST(NumSimMaterialTarget, RejectsStatelessMemberCollision) {
  ConstitutiveModel m("Collide");
  auto mu = m.add_parameter("strain_source", 0.5);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  m.add_hyperelastic_potential("stress", mu * dot(eps), eps, "tangent");
  EXPECT_NE(emit_throw_message(m).find("would be duplicated"),
            std::string::npos);
}

TEST(NumSimMaterialTarget, StatelessTangentRankFollowsOperands) {
  auto const h =
      header_of(NumSimMaterialTarget{}.emit(build_stateless_fourier()));
  EXPECT_NE(h.find("tmech::tensor<value_type, 3, 2>& m_out_conductivity;"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("tmech::tensor<value_type, 3, 1>& m_out_heat_flux;"),
            std::string::npos)
      << h;
  EXPECT_EQ(h.find("tmech::tensor<value_type, 3, 4>"), std::string::npos) << h;
}

TEST(NumSimMaterialTarget, RateTangentRankFollowsOperands) {
  ConstitutiveModel m("RateFourier");
  auto K = m.add_parameter("K", -1.0);
  auto alpha =
      m.add_scalar_state_variable("alpha", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(alpha, K * alpha.current);
  auto g = m.add_tensor_input("temperature_gradient", 3, 1);
  m.add_output("heat_flux", -1.0 * K * g);
  m.add_algorithmic_tangent("conductivity", "heat_flux", "temperature_gradient");
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  EXPECT_NE(h.find("tmech::tensor<value_type, 3, 2>& m_out_conductivity;"),
            std::string::npos)
      << h;
  EXPECT_EQ(h.find("tmech::tensor<value_type, 3, 4>"), std::string::npos) << h;
}

// can_emit and emit agree on the stateless route: an accepted recipe emits, and
// a rejected one carries emit()'s message (also for emit-time rejections that
// follow a passing scope check).
TEST(NumSimMaterialTarget, StatelessCanEmitAgreesWithEmit) {
  NumSimMaterialTarget const t;
  auto const ok = build_stateless_elastic();
  EXPECT_TRUE(t.can_emit(ok).has_value());
  EXPECT_NO_THROW([[maybe_unused]] auto const files = t.emit(ok));

  ConstitutiveModel collide("Collide");
  auto mu = collide.add_parameter("strain_source", 0.5);
  auto eps = collide.add_tensor_input("strain", 3, 2, roles::Strain);
  collide.add_hyperelastic_potential("stress", mu * dot(eps), eps, "tangent");
  auto const verdict = t.can_emit(collide);
  ASSERT_FALSE(verdict.has_value());
  EXPECT_NE(verdict.error().find("would be duplicated"), std::string::npos);
  EXPECT_EQ(verdict.error(), emit_throw_message(collide));
}

} // namespace
} // namespace numsim::codegen
