// Compile-check + runtime-check driver. Includes the codegen-generated
// header and invokes the emitted function with concrete tmech::tensor and
// tmech::adaptor arguments. Verifies:
//   1. The generated header compiles standalone (no MOOSE / Abaqus / etc.).
//   2. Templated tensor arguments accept both tmech::tensor and
//      tmech::adaptor without copying.
//   3. The math is correct (verified against hand-computed values).

#include "AutocatalyticCheck.h"
#include "CompileCheck.h"
#include "CoupledCheck.h"
#include "HardeningCheck.h"
#include "NewtonCheck.h"
#include "PiecewiseCheck.h"
#include "PiecewiseT2sCheck.h"
#include "T2sOutputCheck.h"
#include "ReservedNamesCheck.h"
#include "BindingDecayCheck.h"
#include "TangentCheck.h"
#include "numerical_tangent_verifier.h"
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include <tmech/tmech.h>

TEST(CompileCheckGenerated, ScalarOutputMatchesExpected) {
  double const a = 3.0;
  double const x = 0.5;
  double const mu = 0.7;
  tmech::tensor<double, 3, 2> eps;  // zero-initialised
  // Set a single component so the tensor output is non-trivial.
  eps(1, 1) = 1.0;

  double y_out = 0.0;
  tmech::tensor<double, 3, 2> sigma_out;

  CompileCheck_compute(a, x, mu, eps, y_out, sigma_out);

  // y = a*x + sin(x) = 3*0.5 + sin(0.5)
  EXPECT_NEAR(y_out, a * x + std::sin(x), 1e-12);

  // sigma = 2*mu*eps — only the (1,1) component is non-zero.
  EXPECT_NEAR(sigma_out(1, 1), 2.0 * mu * 1.0, 1e-12);
  EXPECT_NEAR(sigma_out(2, 2), 0.0, 1e-12);
}

TEST(CompileCheckGenerated, AdaptorArgumentsAvoidCopy) {
  // The compute function is templated on tensor types, so passing
  // tmech::adaptor over a raw buffer compiles and works without an
  // intermediate tmech::tensor materialisation. This is the test that
  // guards the MOOSE boundary's zero-copy claim.
  double const a = 1.0;
  double const x = 0.0;
  double const mu = 1.0;

  double eps_buf[9] = {2.0, 0.0, 0.0,
                       0.0, 3.0, 0.0,
                       0.0, 0.0, 5.0};
  double sigma_buf[9] = {0.0};

  tmech::adaptor<double const, 3, 2, tmech::full<3>> eps_ad(eps_buf);
  tmech::adaptor<double, 3, 2, tmech::full<3>> sigma_ad(sigma_buf);

  double y_out = 0.0;
  CompileCheck_compute(a, x, mu, eps_ad, y_out, sigma_ad);

  // sigma = 2*1*eps. The buffer should now hold 2*eps_buf.
  EXPECT_NEAR(sigma_buf[0], 4.0, 1e-12);
  EXPECT_NEAR(sigma_buf[4], 6.0, 1e-12);
  EXPECT_NEAR(sigma_buf[8], 10.0, 1e-12);
}

// End-to-end check that `LocalJacobianPass` emits a numerically-correct
// Jacobian via `tenscas::diff`. Substring-matching in
// `tests/LocalJacobianTest.cpp` cannot catch a regression that emits a
// plausible-but-wrong expression — this test compiles + calls the
// generated hardening function and verifies both the residual and the
// Jacobian against hand-computed values.
TEST(CompileCheckGenerated, HardeningResidualAndJacobianAreNumericallyCorrect) {
  double const K = 2.0;
  double const alpha = 1.5;
  double const alpha_old = 1.0;
  double const dt = 0.1;
  double residual_out = 0.0;
  double jacobian_out = 0.0;

  // Generated signature (parameters in registration order):
  //   K (param), alpha (state-var current), alpha_old (state-var old),
  //   dt (auto-registered param),
  //   alpha_residual_out, alpha_jacobian_out.
  HardeningCheck_compute(K, alpha, alpha_old, dt, residual_out, jacobian_out);

  // R = (alpha - alpha_old)/dt - K*alpha
  //   = (1.5 - 1.0)/0.1 - 2.0*1.5
  //   = 5.0 - 3.0 = 2.0
  EXPECT_NEAR(residual_out, (alpha - alpha_old) / dt - K * alpha, 1e-12);
  EXPECT_NEAR(residual_out, 2.0, 1e-12);

  // J = ∂R/∂alpha = 1/dt - K
  //   = 1.0/0.1 - 2.0
  //   = 10.0 - 2.0 = 8.0
  EXPECT_NEAR(jacobian_out, 1.0 / dt - K, 1e-12);
  EXPECT_NEAR(jacobian_out, 8.0, 1e-12);
}

TEST(CompileCheckGenerated, HardeningJacobianIndependentOfAlphaOld) {
  // PR #71 round-1 #2 invariant: tenscas::diff must treat the `alpha_old`
  // leaf as independent of `alpha`. The Jacobian must be unchanged
  // when alpha_old varies (only the residual changes).
  double const K = 3.0;
  double const alpha = 2.0;
  double const dt = 0.5;

  double r1 = 0.0, j1 = 0.0;
  HardeningCheck_compute(K, alpha, /*alpha_old=*/0.0, dt, r1, j1);

  double r2 = 0.0, j2 = 0.0;
  HardeningCheck_compute(K, alpha, /*alpha_old=*/5.0, dt, r2, j2);

  EXPECT_NE(r1, r2) << "residual must depend on alpha_old";
  EXPECT_NEAR(j1, j2, 1e-12)
      << "Jacobian must be independent of alpha_old";
  EXPECT_NEAR(j1, 1.0 / dt - K, 1e-12);
}

// Phase 3a-2 (issue #75) — the realised Phase 1.3 de-risk spike. The
// NewtonCheck recipe enables in-function local Newton solving, so the
// generated function solves for the converged state variable internally
// and exposes it as `alpha_out` (no R/J outputs). We compile + call it
// and verify convergence to the analytic fixed point.
//
// Linear hardening residual R = (alpha - alpha_old)/dt - K*alpha = 0
//   ⇒ alpha* = alpha_old / (1 - K*dt)
// The residual is linear in alpha, so Newton reaches the root in one step.
TEST(CompileCheckGenerated, NewtonSolveConvergesToAnalyticFixedPoint) {
  double const K = 2.0;
  double const alpha_old = 1.0;
  double const dt = 0.1;            // 1 - K*dt = 0.8 > 0, well-posed
  double sigma_y_out = 0.0;
  double alpha_out = 0.0;

  // Generated signature: (K, alpha_old, dt, sigma_y_out, alpha_out).
  NewtonCheck_compute(K, alpha_old, dt, sigma_y_out, alpha_out);

  double const alpha_star = alpha_old / (1.0 - K * dt);  // = 1.25
  EXPECT_NEAR(alpha_out, alpha_star, 1e-10);
  EXPECT_NEAR(alpha_out, 1.25, 1e-10);

  // The downstream output sees the CONVERGED state, not the initial guess.
  EXPECT_NEAR(sigma_y_out, K * alpha_star, 1e-10);  // = 2.5
  EXPECT_NEAR(sigma_y_out, 2.5, 1e-10);
}

// issue #85: a SINGULAR Jacobian must not silently write garbage. NewtonCheck's
// residual R = (α − α_old)/dt − K·α has ∂R/∂α = 1/dt − K, which is exactly zero
// when K·dt = 1. With a non-zero α_old the initial residual is non-zero, so the
// solve needs a step it cannot take — the guarded update is non-finite, the loop
// exits un-converged, and the default policy writes a quiet NaN (not a bogus
// finite value the host would trust).
TEST(CompileCheckGenerated, NewtonSolveSignalsSingularJacobianWithNaN) {
  double const K = 10.0;
  double const dt = 0.1; // K*dt = 1 ⇒ J = 1/dt - K = 0 (singular)
  double sigma_y_out = 0.0;
  double alpha_out = 0.0;
  NewtonCheck_compute(K, /*alpha_old=*/1.0, dt, sigma_y_out, alpha_out);
  EXPECT_TRUE(std::isnan(alpha_out))
      << "singular-Jacobian solve must signal failure (NaN), got " << alpha_out;
}

TEST(CompileCheckGenerated, NewtonSolveHandlesZeroOldState) {
  // alpha_old = 0 ⇒ residual root is alpha* = 0; the initial guess IS the
  // root, so the convergence check breaks on iteration 0.
  double const K = 5.0;
  double const dt = 0.01;
  double sigma_y_out = 1.0, alpha_out = 1.0;
  NewtonCheck_compute(K, /*alpha_old=*/0.0, dt, sigma_y_out, alpha_out);
  EXPECT_NEAR(alpha_out, 0.0, 1e-12);
  EXPECT_NEAR(sigma_y_out, 0.0, 1e-12);
}

// Phase 3a-2: NONLINEAR Newton convergence. The autocatalytic Kamal rate
// dα/dt = (K1 + K2·α)·(1−α)^1.5 makes the per-step residual nonlinear, so
// the generated Newton loop must genuinely ITERATE (the linear NewtonCheck
// converges in one step and would not catch a broken loop). We step
// backward-Euler through a cure history and verify, at every converged
// point, that the residual is ~0 — re-derived here independently of the
// generated code.
namespace {
double autocat_residual(double c, double c_old, double dt, double K1,
                        double K2) {
  return (c - c_old) / dt - (K1 + K2 * c) * std::pow(1.0 - c, 1.5);
}
} // namespace

TEST(CompileCheckGenerated, AutocatalyticNewtonConvergesOverCureHistory) {
  double const K1 = 0.2, K2 = 2.0, dt = 0.05;
  double c_old = 0.0;
  double prev = 0.0;
  for (int step = 0; step < 40; ++step) {
    double c_out = 0.0;
    AutocatalyticCheck_compute(K1, K2, c_old, dt, c_out);

    // The generated Newton solve drove the residual to ~0.
    EXPECT_LT(std::abs(autocat_residual(c_out, c_old, dt, K1, K2)), 1e-9)
        << "step " << step << " residual not converged (c=" << c_out << ")";
    // Physically admissible + monotonic cure.
    EXPECT_GE(c_out, prev) << "cure must not decrease at step " << step;
    EXPECT_GE(c_out, 0.0);
    EXPECT_LE(c_out, 1.0);

    prev = c_out;
    c_old = c_out;
  }
  // After 40 steps of dt=0.05 (t=2.0) the autocatalytic cure is well
  // advanced but not yet complete.
  EXPECT_GT(c_old, 0.7) << "cure should be well advanced by t=2.0";
  EXPECT_LT(c_old, 1.0);
}

// Phase 3b-2b (issue #35), PR #83 review F3: NUMERICAL lock for the coupled
// vector-Newton dense (Eigen) solve. Two mutually-referencing equations
// a' = K1·b, b' = K2·a with DISTINCT coefficients (asymmetric, so a transposed
// Jacobian would give a different — wrong — answer). Backward-Euler is linear,
// so the converged (a,b) solve
//     [1, −dt·K1; −dt·K2] [a; b] = [a_old; b_old]
// whose closed form we compare against. This is the compile-AND-RUN check the
// structural string tests cannot provide.
TEST(CompileCheckGenerated, CoupledNewtonMatchesAnalyticLinearSolve) {
  double const K1 = 1.0, K2 = 2.0, dt = 0.1;
  double const a_old = 1.0, b_old = 0.3;
  double a_out = 0.0, b_out = 0.0;
  CoupledCheck_compute(K1, K2, a_old, b_old, dt, a_out, b_out);

  double const det = 1.0 - dt * dt * K1 * K2;
  double const a_ref = (a_old + dt * K1 * b_old) / det;
  double const b_ref = (b_old + dt * K2 * a_old) / det;
  EXPECT_NEAR(a_out, a_ref, 1e-9) << "a_out=" << a_out << " ref=" << a_ref;
  EXPECT_NEAR(b_out, b_ref, 1e-9) << "b_out=" << b_out << " ref=" << b_ref;

  // The coupled backward-Euler residuals are driven to ~0 at the solution.
  EXPECT_LT(std::abs((a_out - a_old) / dt - K1 * b_out), 1e-9);
  EXPECT_LT(std::abs((b_out - b_old) / dt - K2 * a_out), 1e-9);

  // Asymmetry sanity: with these inputs a transposed Jacobian (swapping the
  // off-diagonals) would NOT satisfy the residuals — a_ref != b_ref so the
  // answer is genuinely orientation-sensitive.
  EXPECT_GT(std::abs(a_ref - b_ref), 0.1);
}

// issue #85 review: the coupled path's convergence test must not read a
// NON-FINITE residual as converged. Eigen's `cwiseAbs().maxCoeff()` skips a NaN
// entry, so R = [0, NaN] (here: K2 = NaN, a_old = b_old = 0 ⇒ R_a = 0, R_b =
// NaN at the initial guess) used to read as ‖R‖∞ = 0 < tol and return the
// finite initial guess (0, 0) as a "converged" answer with no failure signal.
TEST(CompileCheckGenerated, CoupledNewtonNonFiniteResidualSignalsNaN) {
  double const K1 = 1.0, dt = 0.1;
  double const K2 = std::numeric_limits<double>::quiet_NaN();
  double a_out = 0.0, b_out = 0.0;
  CoupledCheck_compute(K1, K2, /*a_old=*/0.0, /*b_old=*/0.0, dt, a_out, b_out);
  EXPECT_TRUE(std::isnan(a_out)) << "a_out=" << a_out;
  EXPECT_TRUE(std::isnan(b_out)) << "b_out=" << b_out;
}

// issue #85: a SINGULAR coupled Jacobian (K1·K2·dt² = 1 ⇒ det J = 0) with a
// non-zero residual must signal failure, not return the last iterate.
TEST(CompileCheckGenerated, CoupledNewtonSingularJacobianSignalsNaN) {
  double const K1 = 10.0, K2 = 10.0, dt = 0.1;
  double a_out = 0.0, b_out = 0.0;
  CoupledCheck_compute(K1, K2, /*a_old=*/1.0, /*b_old=*/0.0, dt, a_out, b_out);
  EXPECT_TRUE(std::isnan(a_out)) << "a_out=" << a_out;
  EXPECT_TRUE(std::isnan(b_out)) << "b_out=" << b_out;
}

// CAS f3e799e catch-up (#275/#285): the `tensor_if_then_else` node — a SCALAR
// condition selecting between two TENSOR branches — emits as a materialized
// ternary `(cond != 0.0 ? tmech::tensor<…>(then) : tmech::tensor<…>(else))`.
// The move_to_virtual refactor turned codegen's tensor/t2s visitor overrides
// into pure-virtuals; this compile-AND-RUN check is the lock that the emitted
// construct is a valid tmech expression AND that both branches are selected
// correctly — neither of which a string test can prove. PiecewiseCheck emits
// `sigma = (x != 0 ? 2*eps : -eps)`.
TEST(CompileCheckGenerated, PiecewiseTensorSelectsBranchAndCompilesVsTmech) {
  tmech::tensor<double, 3, 2> eps;  // zero-initialised
  eps(0, 0) = 1.0;
  eps(1, 1) = 2.0;
  eps(0, 1) = eps(1, 0) = 0.5;
  tmech::tensor<double, 3, 2> sigma;

  // x != 0 ⇒ then branch (2*eps)
  PiecewiseCheck_compute(1.0, eps, sigma);
  EXPECT_NEAR(sigma(0, 0), 2.0, 1e-12);
  EXPECT_NEAR(sigma(1, 1), 4.0, 1e-12);
  EXPECT_NEAR(sigma(0, 1), 1.0, 1e-12);

  // x == 0 ⇒ else branch (-eps)
  PiecewiseCheck_compute(0.0, eps, sigma);
  EXPECT_NEAR(sigma(0, 0), -1.0, 1e-12);
  EXPECT_NEAR(sigma(1, 1), -2.0, 1e-12);
  EXPECT_NEAR(sigma(0, 1), -0.5, 1e-12);
}

// Review #87 t2s coverage: the SIBLING node tensor_to_scalar_if_then_else —
// cond/then/else ALL t2s, with the condition itself in the t2s domain. Emits
// `sigma = (trace(eps) != 0 ? trace(eps) : norm(eps)) * eps`. This is the
// end-to-end lock the original PR #87 lacked for the t2s override (a t2s
// output is inexpressible, so it's lifted into a tensor via with_tensor_mul).
TEST(CompileCheckGenerated, PiecewiseT2sSelectsBranchAndCompilesVsTmech) {
  // trace ≠ 0 ⇒ then branch: pick = trace(eps) = 3, sigma = 3*eps.
  {
    tmech::tensor<double, 3, 2> eps;  // zero-initialised
    eps(0, 0) = 1.0;
    eps(1, 1) = 2.0;                  // trace = 3
    tmech::tensor<double, 3, 2> sigma;
    PiecewiseT2sCheck_compute(eps, sigma);
    EXPECT_NEAR(sigma(0, 0), 3.0 * 1.0, 1e-12);
    EXPECT_NEAR(sigma(1, 1), 3.0 * 2.0, 1e-12);
  }
  // traceless ⇒ else branch: pick = norm(eps) = sqrt(0.5), sigma = norm*eps.
  {
    tmech::tensor<double, 3, 2> eps;  // zero-initialised, trace = 0
    eps(0, 1) = eps(1, 0) = 0.5;
    tmech::tensor<double, 3, 2> sigma;
    PiecewiseT2sCheck_compute(eps, sigma);
    double const norm = std::sqrt(0.5 * 0.5 + 0.5 * 0.5);  // = sqrt(0.5)
    EXPECT_NEAR(sigma(0, 1), norm * 0.5, 1e-12);
    EXPECT_NEAR(sigma(1, 0), norm * 0.5, 1e-12);
    EXPECT_NEAR(sigma(0, 0), 0.0, 1e-12);
  }
}

// #142: tensor_to_scalar OUTPUTS. The T2sOutputCheck recipe declares two
// scalar-from-tensor outputs — tr_eps = trace(eps) and
// vm_like = sqrt(w·(ε:ε)) — which pre-#142 were inexpressible (add_output
// took only scalar/tensor). Both must surface as `double &<name>_out`
// out-parameters (that they do is proven by the call compiling) and carry
// the hand-computed values.
TEST(CompileCheckGenerated, TensorToScalarOutputsMatchHandComputedValues) {
  double const w = 1.5;
  tmech::tensor<double, 3, 2> eps; // zero-initialised
  eps(0, 0) = 1.0;
  eps(1, 1) = 2.0;
  eps(2, 2) = -0.5;
  eps(0, 1) = eps(1, 0) = 0.25;

  double tr_out = 0.0;
  double vm_out = 0.0;
  // Generated signature: (w, eps, tr_eps_out, vm_like_out).
  T2sOutputCheck_compute(w, eps, tr_out, vm_out);

  // tr = 1.0 + 2.0 - 0.5 = 2.5
  EXPECT_NEAR(tr_out, 2.5, 1e-12);

  // vm_like = sqrt(w * eps:eps), eps:eps = 1 + 4 + 0.25 + 2*0.25^2 = 5.375
  double const dot = 1.0 + 4.0 + 0.25 + 2.0 * 0.25 * 0.25;
  EXPECT_NEAR(vm_out, std::sqrt(w * dot), 1e-12);
}

TEST(CompileCheckGenerated, TensorToScalarOutputsOnZeroStrain) {
  tmech::tensor<double, 3, 2> eps; // zero-initialised
  double tr_out = 1.0, vm_out = 1.0;
  T2sOutputCheck_compute(1.5, eps, tr_out, vm_out);
  EXPECT_NEAR(tr_out, 0.0, 1e-12);
  EXPECT_NEAR(vm_out, 0.0, 1e-12);
}

// Verification spine (numsim-codegen#90, item 1). SCOPE: this verifies the
// EXPLICIT tangent term ∂σ/∂ε (= tenscas::diff(tensor,tensor)) only. TangentCheck
// has no state variable / no local Newton, so the strain-coupled implicit
// correction (∂σ/∂x·dx/dε) — the genuinely risky path, still gated on
// TensCAS#275 and not yet emitted — is structurally absent and NOT verified
// here. The reusable artifact is `NumericalTangentVerifier`; coupled-tangent FD
// coverage is a later #90 item. Within that scope this is the first NUMERICAL
// tangent check (prior tests were structural — they only asserted the emitted
// expression contained otimesu/otimesl).
//
// σ = 2μ·ε + c·(ε:ε)·ε is genuinely nonlinear, so dσ/dε is non-constant. We
// (a) anchor the emitted stress against an independent recomputation of the
// formula (independent of the generated EXPRESSION — it catches a codegen bug:
// wrong operand order, tensor_dot mapped to the wrong op, a dropped constant;
// tmech itself is the trusted foundation the whole check already runs on), and
// (b) FD-check the emitted tangent.
namespace {
// FD error floor for a 2nd-order central difference at h: truncation ~O(h²)
// plus round-off ~O(ε_machine/h); for this cubic at h=5e-6 the achieved
// deviation is ~1e-10, so 1e-8 tolerances leave ~2 orders of margin while still
// having real teeth (the old 1e-6 was ~4 orders too loose to catch much).
constexpr double kTangentAbsTol = 1e-8;
constexpr double kTangentRelTol = 1e-8;
constexpr double kTangentFdStep = 5e-6;
} // namespace

TEST(CompileCheckGenerated, ConsistentTangentMatchesNumericalDiff) {
  using T2 = tmech::tensor<double, 3, 2>;
  using T4 = tmech::tensor<double, 3, 4>;
  double const mu = 0.7, c = 1.5;

  // Generated signature: (mu, c, eps, stress_out, dstress_deps_out).
  auto stress_only = [&](auto const &e) -> T2 {
    T2 s;
    T4 t;
    TangentCheck_compute(mu, c, e, s, t);
    return s;
  };

  // Symmetric strains. The last is HIGH-magnitude so the cubic term is a
  // majority of the tangent (c·(ε:ε) vs 2μ), not a ~4% perturbation — without
  // it a partly-wrong nonlinear term could hide under the elastic 2μ·I.
  std::vector<T2> samples(4);
  samples[0].fill(0.0);
  samples[0](0, 0) = 0.20; samples[0](1, 1) = -0.10; samples[0](2, 2) = 0.05;
  samples[1].fill(0.0);
  samples[1](0, 1) = samples[1](1, 0) = 0.25; samples[1](0, 0) = 0.15;
  samples[2].fill(0.0);
  samples[2](0, 0) = 0.30; samples[2](1, 1) = 0.20; samples[2](2, 2) = -0.25;
  samples[2](0, 2) = samples[2](2, 0) = 0.12;
  samples[3].fill(0.0); // cubic-dominant: c·(ε:ε) ≈ 0.9 vs 2μ = 1.4
  samples[3](0, 0) = 0.55; samples[3](1, 1) = -0.45; samples[3](2, 2) = 0.35;
  samples[3](0, 1) = samples[3](1, 0) = 0.20;

  numsim::codegen::verify::NumericalTangentVerifier<3> const verifier(
      {.abs_tol = kTangentAbsTol,
       .rel_tol = kTangentRelTol,
       .fd_step = kTangentFdStep});

  for (std::size_t n = 0; n < samples.size(); ++n) {
    auto const &eps = samples[n];
    T2 s;
    T4 emitted_tangent;
    TangentCheck_compute(mu, c, eps, s, emitted_tangent);

    // (a) Anchor: emitted stress matches the formula recomputed independently
    // of the generated expression.
    T2 const expected =
        T2(2.0 * mu * eps + c * tmech::dcontract(eps, eps) * eps);
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j) {
        EXPECT_NEAR(s(i, j), expected(i, j), 1e-12)
            << "stress anchor mismatch sample " << n << " at (" << i << "," << j
            << ")";
      }

    // (b) Emitted tangent vs central-difference of the emitted stress.
    auto const r = verifier.verify(stress_only, eps, emitted_tangent);
    EXPECT_TRUE(r.passed)
        << "tangent FD mismatch sample " << n << ": max_abs=" << r.max_abs_dev
        << " max_rel=" << r.max_rel_dev << " at (" << r.worst_index[0] << ","
        << r.worst_index[1] << "," << r.worst_index[2] << ","
        << r.worst_index[3] << ")";
  }
}

// Issue #8: the ReservedNamesCheck recipe names every symbol like a GENERATED
// identifier (scalar inputs t0/t1 vs CSE temporaries, tensor input T0 / tensor
// output T1 vs template parameters). That this TU compiles at all is the
// regression gate — before the fix the generated header redeclared t0 and
// shadowed its own template parameter T0. The numeric checks below confirm the
// renamed generated identifiers still wire the right values through.
TEST(CompileCheckGenerated, ReservedUserNamesCompileAndEvaluate) {
  double const t0 = 0.5;
  double const t1 = 2.0;
  tmech::tensor<double, 3, 2> T0;  // zero-initialised
  T0(0, 0) = 1.0;
  T0(1, 2) = 0.25;

  double y_out = 0.0;
  tmech::tensor<double, 3, 2> T1_out;

  // Generated signature (registration order): t0, t1, T0, y_out, T1_out.
  ReservedNamesCheck_compute(t0, t1, T0, y_out, T1_out);

  // y = t0*t1 + sin(t0)
  EXPECT_NEAR(y_out, t0 * t1 + std::sin(t0), 1e-12);
  // T1 = (t0 + t1) * T0
  EXPECT_NEAR(T1_out(0, 0), (t0 + t1) * 1.0, 1e-12);
  EXPECT_NEAR(T1_out(1, 2), (t0 + t1) * 0.25, 1e-12);
  EXPECT_NEAR(T1_out(2, 2), 0.0, 1e-12);
}

// Negative control (review #91 H2): the verifier must have discriminating
// power — a correct tangent passes, a deliberately-wrong one FAILS, and the
// worst index points at the corrupted component. Without this, a verifier that
// returned passed=true unconditionally would look identical to a working one.
TEST(CompileCheckGenerated, TangentVerifierRejectsWrongTangent) {
  using T2 = tmech::tensor<double, 3, 2>;
  using T4 = tmech::tensor<double, 3, 4>;
  double const mu = 0.7, c = 1.5;
  auto stress_only = [&](auto const &e) -> T2 {
    T2 s;
    T4 t;
    TangentCheck_compute(mu, c, e, s, t);
    return s;
  };
  T2 eps;
  eps.fill(0.0);
  eps(0, 0) = 0.20; eps(1, 1) = -0.10;
  eps(0, 1) = eps(1, 0) = 0.15;

  T2 s;
  T4 emitted;
  TangentCheck_compute(mu, c, eps, s, emitted);

  numsim::codegen::verify::NumericalTangentVerifier<3> const verifier(
      {.abs_tol = kTangentAbsTol,
       .rel_tol = kTangentRelTol,
       .fd_step = kTangentFdStep});

  // The correct tangent passes.
  EXPECT_TRUE(verifier.verify(stress_only, eps, emitted).passed);

  // Corrupt one component by far more than tolerance — must be rejected, and
  // localized to it. (0,0,0,0) is self-symmetric under minor symmetry.
  {
    T4 wrong = emitted;
    wrong(0, 0, 0, 0) += 0.1;
    auto const r = verifier.verify(stress_only, eps, wrong);
    EXPECT_FALSE(r.passed) << "verifier failed to reject a perturbed tangent";
    EXPECT_EQ(r.worst_index, (std::array<std::size_t, 4>{{0, 0, 0, 0}}));
  }
  // An OFF-diagonal component: the comparison is per-component vs a minor-
  // symmetric FD reference, so perturbing only (0,1,0,1) (not its symmetric
  // partners) must still localize there — confirms the symmetric FD doesn't
  // smear the error and that localization isn't hardcoded to the origin.
  {
    T4 wrong = emitted;
    wrong(0, 1, 0, 1) += 0.1;
    auto const r = verifier.verify(stress_only, eps, wrong);
    EXPECT_FALSE(r.passed);
    EXPECT_EQ(r.worst_index, (std::array<std::size_t, 4>{{0, 1, 0, 1}}));
  }
}

// #240: each binding resolves the same continuous law independently.
TEST(CompileCheckGenerated, BindingIntegrationDecayHistory) {
  double const k = 1.7;
  double const dt = 0.08;
  double backward = 2.3;
  double forward = backward;
  double backward_expected = backward;
  double forward_expected = forward;
  for (int step = 0; step < 6; ++step) {
    double backward_out = std::numeric_limits<double>::quiet_NaN();
    double forward_out = std::numeric_limits<double>::quiet_NaN();
    binding_backward::BindingDecayCheck_compute(k, backward, dt, backward_out);
    binding_forward::BindingDecayCheck_compute(k, forward, dt, forward_out);
    backward_expected /= 1.0 + k * dt;
    forward_expected *= 1.0 - k * dt;
    ASSERT_NEAR(backward_out, backward_expected, 1e-12);
    ASSERT_NEAR(forward_out, forward_expected, 1e-12);
    backward = backward_out;
    forward = forward_out;
  }
}

// #245: mixed methods preserve authored history/output ordering and use
// simultaneous old-state values for both equations in an explicit component.
TEST(CompileCheckGenerated, BindingMixedComponentHistories) {
  for (bool const explicit_coupled : {false, true}) {
    SCOPED_TRACE(explicit_coupled);
    double x = 1.0, y = 0.3, z = 2.0;
    double x_ref = x, y_ref = y, z_ref = z;
    double const dt = 0.08;
    for (int step = 0; step < 6; ++step) {
      SCOPED_TRACE(step);
      double observed = std::numeric_limits<double>::quiet_NaN();
      double xo = observed, yo = observed, zo = observed;
      // History: x,y,z (state registration); outputs: observed,z,y,x
      // (output followed by evolution declaration order).
      if (explicit_coupled)
        binding_coupled_explicit::BindingMixedCheck_compute(
            x, y, z, dt, observed, zo, yo, xo);
      else
        binding_coupled_implicit::BindingMixedCheck_compute(
            x, y, z, dt, observed, zo, yo, xo);
      double const old_x = x_ref, old_y = y_ref;
      if (explicit_coupled) {
        x_ref = old_x + dt * old_y;
        y_ref = old_y + 2.0 * dt * old_x;
        z_ref /= 1.0 + 0.7 * dt;
      } else {
        double const det = 1.0 - 2.0 * dt * dt;
        x_ref = (old_x + dt * old_y) / det;
        y_ref = (old_y + 2.0 * dt * old_x) / det;
        z_ref *= 1.0 - 0.7 * dt;
      }
      ASSERT_NEAR(xo, x_ref, 1e-10);
      ASSERT_NEAR(yo, y_ref, 1e-10);
      ASSERT_NEAR(zo, z_ref, 1e-10);
      ASSERT_NEAR(observed, x_ref + 3.0 * y_ref + 5.0 * z_ref, 1e-10);
      x = xo;
      y = yo;
      z = zo;
    }
  }
}
