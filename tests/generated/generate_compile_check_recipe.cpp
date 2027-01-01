// Generator program for the compile-check test. CMake runs this at build
// time with one destination header path per emitted recipe (argv[1..N]). The
// outputs are self-contained headers that the compile-check driver then
// #include's.
//
// The recipes (each documented at its block below; kept in sync with
// compile_check_driver.cpp + tests/CMakeLists, one argv path per recipe):
//   1. CompileCheck       — elastic recipe pipeline + adaptor zero-copy
//   2. HardeningCheck      — scalar state var + residual/jacobian emission
//   3. NewtonCheck         — in-function local Newton (linear)
//   4. AutocatalyticCheck  — in-function local Newton (nonlinear, iterates)
//   5. CoupledCheck        — coupled 2×2 Newton (Eigen dense solve)
//   6. PiecewiseCheck      — tensor_if_then_else emission vs tmech
//   7. PiecewiseT2sCheck   — tensor_to_scalar_if_then_else (subterm)
//   8. TangentCheck        — FD consistent-tangent verification (#90)
//   9. T2sOutputCheck      — tensor_to_scalar OUTPUT (scalar-from-tensor, #142)
//  10. ReservedNamesCheck  — user symbols named t0/t1/T0/T1 vs generated
//                            temporaries + template parameters (#8)
//  11. BindingDecayCheck — two integration methods for one scalar rate

#include "scalar_history_fixture.h"

#include <numsim_codegen/numsim_codegen.h>
#include <numsim_codegen/physics_ir/integration.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_dot.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_norm.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_trace.h>

#include <fstream>
#include <iostream>
#include <string>

namespace {

auto write_single_file(numsim::codegen::ConstitutiveModel const &model,
                       char const *out_path) -> int {
  numsim::codegen::StandaloneCxxTarget target;
  auto files = target.emit(model);
  if (files.size() != 1) {
    std::cerr << "expected single emitted file, got " << files.size() << "\n";
    return 1;
  }
  std::ofstream out(out_path);
  if (!out) {
    std::cerr << "could not open '" << out_path << "' for writing\n";
    return 1;
  }
  out << files[0].contents;
  return 0;
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc < 12) {
    std::cerr << "usage: " << argv[0]
              << " <CompileCheck.h> <HardeningCheck.h> <NewtonCheck.h>"
                 " <AutocatalyticCheck.h> <CoupledCheck.h> <PiecewiseCheck.h>"
                 " <PiecewiseT2sCheck.h> <TangentCheck.h> <T2sOutputCheck.h>"
                 " <ReservedNamesCheck.h> <BindingDecayCheck.h>\n";
    return 1;
  }

  using namespace numsim::tenscas;
  using namespace numsim::codegen;

  // ── Recipe 1: elastic compile-check (existing) ──────────────────────
  {
    ConstitutiveModel model("CompileCheck");
    auto a = model.add_parameter("a", 2.0);
    auto x = model.add_scalar_input("x");
    auto mu = model.add_parameter("mu", 0.5);
    auto eps = model.add_tensor_input("eps", 3, 2);
    model.add_output("y", a * x + sin(x));
    model.add_output("sigma", 2 * mu * eps);
    if (int rc = write_single_file(model, argv[1]); rc != 0) return rc;
  }

  // ── Recipe 2: hardening compile-check (Phase 3a-1) ──────────────────
  //
  // Linear hardening: rate = K·α. Backward-Euler residual then
  // discretises to `R = (α − α_old)/dt − K·α`. tenscas::diff produces the
  // Jacobian `J = ∂R/∂α = 1/dt − K`. The driver evaluates both at
  // concrete inputs to catch any tenscas::diff regression.
  {
    ConstitutiveModel model("HardeningCheck");
    auto K = model.add_parameter("K", 1.0);
    auto alpha = model.add_scalar_state_variable(
        "alpha", make_expression<scalar_constant>(0.0));
    model.add_scalar_evolution_equation(alpha, K * alpha.current);
    if (int rc = write_single_file(model, argv[2]); rc != 0) return rc;
  }

  // ── Recipe 3: in-function Newton solve (Phase 3a-2, issue #75) ───────
  //
  // Same linear-hardening physics, but `enable_local_newton()` makes the
  // generated function SOLVE for the converged α internally and expose it
  // as `alpha_out`, instead of emitting R/J outputs. The residual is
  // linear in α, so Newton hits the root in one step; the driver verifies
  // convergence to the analytic fixed point α* = α_old / (1 − K·dt) and
  // that the downstream output (sigma_y = K·α) sees the converged value.
  // This is the Phase 1.3 (#32) de-risk spike realised as a CI test.
  {
    ConstitutiveModel model("NewtonCheck");
    auto K = model.add_parameter("K", 1.0);
    auto alpha = model.add_scalar_state_variable(
        "alpha", make_expression<scalar_constant>(0.0));
    model.add_output("sigma_y", K * alpha.current);
    model.add_scalar_evolution_equation(alpha, K * alpha.current);
    model.enable_local_newton();
    if (int rc = write_single_file(model, argv[3]); rc != 0) return rc;
  }

  // ── Recipe 4: AUTOCATALYTIC Newton solve (Phase 3a-2, issue #75) ─────
  //
  // Kamal cure kinetics dα/dt = (K1 + K2·α)·(1−α)^1.5 — NONLINEAR in α, so
  // the generated Newton loop genuinely iterates (the linear NewtonCheck
  // above converges in one step and would not catch a broken iteration).
  // The driver steps backward-Euler through a cure history and verifies
  // the residual is driven to ~0 at every converged point.
  {
    ConstitutiveModel model("AutocatalyticCheck");
    auto K1 = model.add_parameter("K1", 0.2);
    auto K2 = model.add_parameter("K2", 2.0);
    auto c = model.add_scalar_state_variable(
        "c", make_expression<scalar_constant>(0.0));
    auto one = make_expression<scalar_constant>(1.0);
    auto n = make_expression<scalar_constant>(1.5);
    model.add_scalar_evolution_equation(
        c, (K1 + K2 * c.current) * pow(one - c.current, n));
    model.enable_local_newton();
    if (int rc = write_single_file(model, argv[4]); rc != 0) return rc;
  }

  // ── Recipe 5: COUPLED 2×2 Newton solve (Phase 3b-2b, issue #35) ──────
  //
  // Two mutually-referencing evolution equations a' = K1·b, b' = K2·a with
  // DISTINCT coefficients (asymmetric, so a transposed Jacobian would give a
  // different — wrong — answer). LocalNewtonLoweringPass detects the coupling
  // and emits ONE dense Newton loop solved with Eigen. Backward-Euler is
  // linear here, so the analytic fixed point is the solution of
  //   [1, −dt·K1; −dt·K2, 1] [a; b] = [a_old; b_old]
  // The driver compares the generated solve against that closed form — the
  // numerical lock the string-matching structural tests cannot provide
  // (PR #83 review F3). Requires Eigen on the compile path.
  {
    ConstitutiveModel model("CoupledCheck");
    auto K1 = model.add_parameter("K1", 1.0);
    auto K2 = model.add_parameter("K2", 2.0);
    auto a = model.add_scalar_state_variable(
        "a", make_expression<scalar_constant>(0.0));
    auto b = model.add_scalar_state_variable(
        "b", make_expression<scalar_constant>(0.0));
    model.add_scalar_evolution_equation(a, K1 * b.current);
    model.add_scalar_evolution_equation(b, K2 * a.current);
    model.enable_local_newton();
    if (int rc = write_single_file(model, argv[5]); rc != 0) return rc;
  }

  // ── Recipe 6: PIECEWISE tensor output (CAS f3e799e if_then_else) ─────
  //
  // `if_then_else(x, 2*eps, -eps)` builds a `tensor_if_then_else` node —
  // a SCALAR condition selecting between two TENSOR branches. The CAS pin
  // bump (#275/#285, move_to_virtual) made codegen's tensor/t2s visitors
  // grow these as pure-virtuals; this exercises the materialized-ternary
  // emission `(cond != 0.0 ? tmech::tensor<…>(then) : tmech::tensor<…>(else))`
  // end-to-end. The driver compiles it against real tmech and verifies both
  // branches numerically — the lock that proves the emitted construct is a
  // valid tmech expression, which a string test cannot.
  {
    ConstitutiveModel model("PiecewiseCheck");
    auto x = model.add_scalar_input("x");
    auto eps = model.add_tensor_input("eps", 3, 2);
    model.add_output("sigma", if_then_else(x, 2.0 * eps, -eps));
    if (int rc = write_single_file(model, argv[6]); rc != 0) return rc;
  }

  // ── Recipe 7: PIECEWISE tensor-to-scalar (review #87 t2s coverage) ──
  //
  // The SIBLING node `tensor_to_scalar_if_then_else` — cond/then/else ALL
  // t2s — was implemented in the same catch-up but had no end-to-end test
  // (a t2s output was inexpressible pre-#142: `add_output` took only
  // scalar/tensor). This recipe keeps the historical SUBTERM shape — the
  // t2s if_then_else lifted into a tensor output via
  // `tensor_to_scalar_with_tensor_mul`:
  //   sigma = (trace(eps) != 0 ? trace(eps) : norm(eps)) * eps
  // The condition is itself t2s (`trace(eps)`), exercising the t2s emitter's
  // condition path (NOT the scalar one) — the one subtlety this node has.
  // The driver picks a trace≠0 strain and a traceless one to hit both
  // branches numerically.
  {
    ConstitutiveModel model("PiecewiseT2sCheck");
    auto eps = model.add_tensor_input("eps", 3, 2);
    auto tr = make_expression<tensor_trace>(eps);  // t2s
    auto nrm = make_expression<tensor_norm>(eps);   // t2s
    auto pick = if_then_else(tr, tr, nrm);          // t2s if_then_else
    auto sigma = make_expression<tensor_to_scalar_with_tensor_mul>(eps, pick);
    model.add_output("sigma", sigma);
    if (int rc = write_single_file(model, argv[7]); rc != 0) return rc;
  }

  // ── Recipe 8: consistent-tangent FD check (verification spine #90) ───
  //
  // Nonlinear hyperelastic stress σ = 2μ·ε + c·(ε:ε)·ε, so the consistent
  // tangent dσ/dε is NON-constant (a linear σ would make FD trivially exact
  // and test nothing). `add_algorithmic_tangent` emits dσ/dε via tenscas::diff.
  // SCOPE: no state variable / no local Newton, so only the EXPLICIT term
  // ∂σ/∂ε is exercised — the strain-coupled implicit correction (gated on
  // TensCAS#275) is absent and not verified here. See the driver test.
  {
    ConstitutiveModel model("TangentCheck");
    auto mu = model.add_parameter("mu", 0.7);
    auto c = model.add_parameter("c", 1.5);
    // roles::Strain marks eps SYMMETRIC, so tenscas::diff returns the minor-
    // symmetric rank-4 identity and the tangent is minor-symmetric (C_ijkl =
    // C_ijlk) — as a stress-strain tangent must be, and as the symmetric FD
    // reference (num_diff_sym_central) expects. (A plain input would give the
    // non-symmetric δ_ik δ_jl identity — the FD harness catches that.)
    auto eps = model.add_tensor_input("eps", 3, 2, roles::Strain);
    auto dot = make_expression<tensor_dot>(eps); // ε:ε (t2s)
    auto sigma = 2 * mu * eps +
                 make_expression<tensor_to_scalar_with_tensor_mul>(c * eps, dot);
    model.add_output("stress", sigma, roles::Stress);
    model.add_algorithmic_tangent("dstress_deps", "stress", "eps");
    if (int rc = write_single_file(model, argv[8]); rc != 0) return rc;
  }

  // ── Recipe 9: tensor_to_scalar OUTPUT (#142) ─────────────────────────
  //
  // Scalar-from-tensor outputs (von Mises, dissipation) were inexpressible
  // before #142 — `add_output` took only scalar/tensor expressions. Two t2s
  // outputs from one recipe exercise both the plain t2s leaf function and
  // t2s arithmetic + a t2s std function:
  //   tr_eps  = trace(eps)          (t2s leaf node)
  //   vm_like = sqrt(w · (ε : ε))   (scalar·t2s mul under a t2s sqrt)
  // Both must surface as `double &<name>_out` parameters. The driver checks
  // hand-computed values on a known strain.
  {
    ConstitutiveModel model("T2sOutputCheck");
    auto w = model.add_parameter("w", 1.5);
    auto eps = model.add_tensor_input("eps", 3, 2, roles::Strain);
    model.add_output("tr_eps", make_expression<tensor_trace>(eps));
    auto dot = make_expression<tensor_dot>(eps); // ε:ε
    model.add_output("vm_like", sqrt(w * dot), roles::Dissipation);
    if (int rc = write_single_file(model, argv[9]); rc != 0) return rc;
  }

  // ── Recipe 10: RESERVED generated names (issue #8) ────────────────────
  //
  // Every symbol is deliberately named like a GENERATED identifier: scalar
  // inputs `t0`/`t1` collide with the CSE temporaries, tensor input `T0`
  // and tensor output `T1` collide with the template parameters. Before
  // the fix the emitted header redeclared `t0` (`auto t0 = ...` next to
  // the parameter) and shadowed `T0` (`template <typename T0>(T0 const
  // &T0)`) — an uncompilable header. Compiling this header IS the
  // regression gate; the driver additionally checks the math.
  {
    ConstitutiveModel model("ReservedNamesCheck");
    auto t0 = model.add_scalar_input("t0");
    auto t1 = model.add_parameter("t1", 2.0);
    auto T0 = model.add_tensor_input("T0", 3, 2);
    model.add_output("y", t0 * t1 + sin(t0));
    model.add_output("T1", (t0 + t1) * T0);
    if (int rc = write_single_file(model, argv[10]); rc != 0) return rc;
  }

  // #240: two bindings share one rate law, with parameter-before-state
  // registration and no auxiliary outputs to mask a missing state update.
  {
    using namespace numsim::codegen::physics_ir;
    ConstitutiveModel model("BindingDecayCheck");
    auto k = model.add_parameter("k", 1.0);
    auto x = model.add_scalar_state_variable(
        "x", make_expression<scalar_constant>(1.0));
    model.add_scalar_evolution_equation(x, -k * x.current);
    material_instance a{"a", model, {}, "point"};
    auto b = a;
    b.id = "b";
    b.integration.scheme = "forward-euler";
    auto implicit = resolve_integration(a);
    auto explicit_step = resolve_integration(b);
    auto const implicit_source = implicit.emit_compute_function();
    auto const explicit_source = explicit_step.emit_compute_function();
    if (explicit_step.solver.has_value() ||
        explicit_source.find("for (") != std::string::npos ||
        explicit_source.find("while (") != std::string::npos) {
      std::cerr << "forward Euler must emit a direct update without Newton\n";
      return 1;
    }
    std::ofstream out(argv[11]);
    if (!out) return 1;
    out << "#pragma once\n#include <cmath>\n#include <limits>\n#include <Eigen/Dense>\nnamespace binding_backward {\n" << implicit_source << "\n}\n"
        << "namespace binding_forward {\n" << explicit_source << "\n}\n";

    // #245: one override selects the whole coupled component; the other
    // component keeps backward Euler. Keep declaration orders distinct.
    ConstitutiveModel mixed("BindingMixedCheck");
    auto mx = mixed.add_scalar_state_variable(
        "x", make_expression<scalar_constant>(1.0));
    auto my = mixed.add_scalar_state_variable(
        "y", make_expression<scalar_constant>(0.3));
    auto mz = mixed.add_scalar_state_variable(
        "z", make_expression<scalar_constant>(2.0));
    mixed.add_output("observed", mx.current + 3.0 * my.current + 5.0 * mz.current);
    mixed.add_scalar_evolution_equation(mz, -0.7 * mz.current);
    mixed.add_scalar_evolution_equation(my, 2.0 * mx.current);
    mixed.add_scalar_evolution_equation(mx, my.current);
    material_instance coupled_implicit{"coupled_implicit", mixed, {}, "point"};
    coupled_implicit.integration.equation_schemes["z"] = "forward-euler";
    auto coupled_explicit = coupled_implicit;
    coupled_explicit.id = "coupled_explicit";
    coupled_explicit.integration.equation_schemes.clear();
    coupled_explicit.integration.equation_schemes["x"] = "forward-euler";
    out << "namespace binding_coupled_implicit {\n"
        << resolve_integration(coupled_implicit).emit_compute_function() << "\n}\n"
        << "namespace binding_coupled_explicit {\n"
        << resolve_integration(coupled_explicit).emit_compute_function() << "\n}\n";

    for (auto const *method : {"backward-euler", "forward-euler"}) {
      auto plan = resolve_integration(
          scalar_history_fixture::rate_binding("solid", method));
      out << "namespace scalar_history_" << (plan.solver ? "backward" : "forward")
          << " {\n" << plan.emit_compute_function() << "\n}\n";
    }
  }

  return 0;
}
