// Tests for the spectral emit handlers (#105): eigenvalue, eigenprojection,
// eigenvector, the isotropic primal value f(A)=Σf(λ_i)E_i, and the confluent
// divided difference — plus the shared-decomposition interning and the shared
// direct tmech API (ascending decomposition + divided-difference math).

#include <numsim_codegen/code_emit/codegen_context.h>
#include <numsim_codegen/code_emit/scalar_code_emit.h>
#include <numsim_codegen/code_emit/tensor_code_emit.h>
#include <numsim_codegen/code_emit/tensor_to_scalar_code_emit.h>

#include <numsim_tenscas/tensor/isotropic_kind.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/wrappers/tensor_eigenprojection.h>
#include <numsim_tenscas/tensor/wrappers/tensor_eigenvector.h>
#include <numsim_tenscas/tensor/wrappers/tensor_isotropic_function.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_divided_difference.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_eigenvalue.h>

#include <tmech/tmech.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace numsim::codegen {
namespace {

auto throwing_t2s_apply() -> TensorCodeEmit::T2sApply {
  return [](auto const &) -> std::string {
    throw std::logic_error("throwing_t2s_apply invoked unexpectedly");
  };
}

// Count non-overlapping occurrences of `needle` in `hay`.
auto count(std::string const &hay, std::string const &needle) -> std::size_t {
  std::size_t n = 0, pos = 0;
  while ((pos = hay.find(needle, pos)) != std::string::npos) {
    ++n;
    pos += needle.size();
  }
  return n;
}

struct Fixture {
  CodeGenContext ctx;
  ScalarCodeEmit scalar{ctx};
  TensorCodeEmit tensor{ctx, scalar, throwing_t2s_apply()};
  TensorToScalarCodeEmit t2s{ctx, scalar, tensor};
  tenscas::expression_holder<tenscas::tensor_expression> A =
      tenscas::make_expression<tenscas::tensor>("A", 3, 2);
  Fixture() { ctx.register_symbol_tensor(A, "A"); }
};

// ─── Eigenvalue: reads .eigenvalues[i] off a shared decomposition ──────
TEST(SpectralCodeEmit, EigenvalueReadsSharedDecomposition) {
  Fixture f;
  auto ev = tenscas::make_expression<tenscas::tensor_to_scalar_eigenvalue>(f.A, 1);
  f.t2s.apply(ev);
  auto r = f.ctx.render_statements();

  EXPECT_NE(r.find("tmech::eigen_decomposition(tmech::sym("
                   "tmech::tensor<double, 3, 2>(A))).decompose_ascending()"),
            std::string::npos)
      << r;
  EXPECT_NE(r.find(".eigenvalues[1]"), std::string::npos) << r;
}

// ─── Eigenprojection: E_i = n_i ⊗ n_i ──────────────────────────────────
TEST(SpectralCodeEmit, EigenprojectionEmitsOtimesOfEigenvector) {
  Fixture f;
  auto E = tenscas::make_expression<tenscas::tensor_eigenprojection>(f.A, 0);
  f.tensor.apply(E);
  auto r = f.ctx.render_statements();

  EXPECT_NE(r.find("tmech::otimes("), std::string::npos) << r;
  EXPECT_EQ(count(r, ".eigenvectors[0]"), 2u)
      << "E_i is n_i ⊗ n_i — the eigenvector appears twice\n"
      << r;
}

// ─── Eigenvector: n_i ───────────────────────────────────────────────────
TEST(SpectralCodeEmit, EigenvectorReadsEigenvectorsSlot) {
  Fixture f;
  auto n = tenscas::make_expression<tenscas::tensor_eigenvector>(f.A, 2);
  f.tensor.apply(n);
  auto r = f.ctx.render_statements();
  EXPECT_NE(r.find(".eigenvectors[2]"), std::string::npos) << r;
}

// ─── The interning payoff: eig_0(A) and E_0(A) share ONE decompose ──────
TEST(SpectralCodeEmit, SharedDecompositionEmittedOncePerArgument) {
  Fixture f;
  // Same tensor A, one t2s spectral quantity and two tensor spectral
  // quantities — all must reference a single spectral_decompose(A).
  f.t2s.apply(tenscas::make_expression<tenscas::tensor_to_scalar_eigenvalue>(f.A, 0));
  f.tensor.apply(tenscas::make_expression<tenscas::tensor_eigenprojection>(f.A, 1));
  f.tensor.apply(tenscas::make_expression<tenscas::tensor_eigenvector>(f.A, 2));
  auto r = f.ctx.render_statements();

  EXPECT_EQ(count(r, ".decompose_ascending()"), 1u)
      << "all spectral quantities over the same A must share one "
         "decomposition\n"
      << r;
}

// ─── Distinct arguments get distinct decompositions ────────────────────
TEST(SpectralCodeEmit, DistinctArgumentsGetDistinctDecompositions) {
  Fixture f;
  auto B = tenscas::make_expression<tenscas::tensor>("B", 3, 2);
  f.ctx.register_symbol_tensor(B, "B");
  // Two eigenvalue nodes over different arguments are different values.
  auto eA = tenscas::make_expression<tenscas::tensor_to_scalar_eigenvalue>(f.A, 0);
  auto eB = tenscas::make_expression<tenscas::tensor_to_scalar_eigenvalue>(B, 0);
  f.t2s.apply(eA);
  f.t2s.apply(eB);
  auto r = f.ctx.render_statements();
  EXPECT_EQ(count(r, ".decompose_ascending()"), 2u) << r;
}

// ─── Divided difference: emits a direct tmech call ─────────
TEST(SpectralCodeEmit, DividedDifferenceEmitsHelperCall) {
  Fixture f;
  auto dd = tenscas::make_expression<tenscas::tensor_to_scalar_divided_difference>(
      f.A, tenscas::isotropic_kind::log, std::vector<std::size_t>{0, 1});
  f.t2s.apply(dd);
  auto r = f.ctx.render_statements();
  EXPECT_EQ(count(r, ".decompose_ascending()"), 1u) << r;
  EXPECT_NE(r.find("tmech::confluent_divided_difference("
                   "tmech::isotropic_function_kind::log, "
                   "std::array<double, 2>{"),
            std::string::npos)
      << r;
  EXPECT_NE(r.find(".eigenvalues[0]"), std::string::npos) << r;
  EXPECT_NE(r.find(".eigenvalues[1]"), std::string::npos) << r;
}

// A repeated index (confluent point) still emits both slots — the helper
// collapses them to the derivative form at runtime.
TEST(SpectralCodeEmit, DividedDifferenceConfluentIndices) {
  Fixture f;
  auto dd = tenscas::make_expression<tenscas::tensor_to_scalar_divided_difference>(
      f.A, tenscas::isotropic_kind::sqrt, std::vector<std::size_t>{1, 1, 2});
  f.t2s.apply(dd);
  auto r = f.ctx.render_statements();
  EXPECT_NE(r.find("isotropic_function_kind::sqrt"), std::string::npos) << r;
  EXPECT_NE(r.find("std::array<double, 3>{"), std::string::npos) << r;
}

// ─── Isotropic value f(A) = Σ f(λ_i) E_i (slice 3) ─────────────────────
TEST(SpectralCodeEmit, IsotropicValueEmitsSpectralSum) {
  Fixture f;
  auto L = tenscas::make_expression<tenscas::tensor_isotropic_function>(
      f.A, tenscas::isotropic_kind::log);
  f.tensor.apply(L);
  auto r = f.ctx.render_statements();

  // dim 3 ⇒ three spectral terms, one shared decomposition, std::log per λ_i.
  EXPECT_EQ(count(r, ".decompose_ascending()"), 1u) << r;
  EXPECT_EQ(count(r, "std::log("), 3u) << r;
  EXPECT_EQ(count(r, "tmech::otimes("), 3u) << r;
  EXPECT_EQ(count(r, ".eigenvalues["), 3u) << r;
  // E_i = n_i ⊗ n_i ⇒ eigenvectors referenced twice per term (6 total).
  EXPECT_EQ(count(r, ".eigenvectors["), 6u) << r;
}

TEST(SpectralCodeEmit, IsotropicValueUsesRequestedKind) {
  Fixture f;
  auto S = tenscas::make_expression<tenscas::tensor_isotropic_function>(
      f.A, tenscas::isotropic_kind::sqrt);
  f.tensor.apply(S);
  auto r = f.ctx.render_statements();
  EXPECT_NE(r.find("std::sqrt("), std::string::npos) << r;
  EXPECT_EQ(r.find("std::log("), std::string::npos) << r;
}

// The emitted formula's MATH, exercised directly through tmech:
// L = Σ log(λ_i) E_i then exp of that reconstructs A (exp(log A) = A).
TEST(SpectralRuntime, IsotropicLogExpRoundTrips) {
  tmech::tensor<double, 3, 2> A;
  A = {4.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 2.0}; // SPD, distinct eigs
  auto isofn = [](auto const &X, auto f) {
    auto d = tmech::eigen_decomposition(tmech::sym(X)).decompose_ascending();
    tmech::tensor<double, 3, 2> out;
    for (std::size_t i = 0; i < 3; ++i)
      out += f(d.eigenvalues[i]) *
             tmech::otimes(d.eigenvectors[i], d.eigenvectors[i]);
    return out;
  };
  auto L = isofn(A, [](double x) { return std::log(x); });
  auto back = isofn(L, [](double x) { return std::exp(x); });
  EXPECT_TRUE(tmech::almost_equal(back, A, 1e-12));
}

// ─── Shared divided-difference API ──
TEST(SpectralRuntime, DividedDifferenceValues) {
  using tmech::confluent_divided_difference;
  using tmech::isotropic_function_kind;
  // Distinct pair: (log b − log a)/(b − a).
  EXPECT_NEAR(confluent_divided_difference(isotropic_function_kind::log,
                                           std::array{2.0, 5.0}),
              (std::log(5.0) - std::log(2.0)) / (5.0 - 2.0), 1e-12);
  // Coincident pair → f'(λ): log'(2) = 1/2.
  EXPECT_NEAR(confluent_divided_difference(isotropic_function_kind::log,
                                           std::array{2.0, 2.0}),
              0.5, 1e-12);
  // Triple coincident → f''(λ)/2!: log''(2)/2 = (−1/4)/2 = −1/8.
  EXPECT_NEAR(confluent_divided_difference(isotropic_function_kind::log,
                                           std::array{2.0, 2.0, 2.0}),
              -0.125, 1e-12);
  // exp is its own derivative at all orders → [exp;x,x] = exp(x).
  EXPECT_NEAR(confluent_divided_difference(isotropic_function_kind::exp,
                                           std::array{1.5, 1.5}),
              std::exp(1.5), 1e-12);
  // Order-independence (helper sorts): [f;a,b] == [f;b,a].
  EXPECT_NEAR(confluent_divided_difference(isotropic_function_kind::sqrt,
                                           std::array{4.0, 9.0}),
              confluent_divided_difference(isotropic_function_kind::sqrt,
                                           std::array{9.0, 4.0}),
              1e-15);
}

// ─── Runtime helper: ascending eigenvalues, correct projectors ─────────
TEST(SpectralRuntime, SpectralDecomposeSortsAscending) {
  tmech::tensor<double, 3, 2> A;
  A = {9.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0}; // eigs {9,2,5}
  auto d = tmech::eigen_decomposition(tmech::sym(A)).decompose_ascending();
  EXPECT_NEAR(d.eigenvalues[0], 2.0, 1e-12);
  EXPECT_NEAR(d.eigenvalues[1], 5.0, 1e-12);
  EXPECT_NEAR(d.eigenvalues[2], 9.0, 1e-12);
  // Reconstruct A = Σ λ_i E_i from the returned eigenpairs.
  tmech::tensor<double, 3, 2> recon;
  for (std::size_t i = 0; i < 3; ++i)
    recon +=
        d.eigenvalues[i] * tmech::otimes(d.eigenvectors[i], d.eigenvectors[i]);
  EXPECT_TRUE(tmech::almost_equal(recon, A, 1e-12));
}

TEST(SpectralCodeEmit, InvalidDividedDifferenceIndicesFailBeforeEmission) {
  for (auto indices : {std::vector<std::size_t>{}, std::vector<std::size_t>{3},
                       std::vector<std::size_t>{0, 3}}) {
    Fixture fixture;
    auto invalid =
        tenscas::make_expression<tenscas::tensor_to_scalar_divided_difference>(
            fixture.A, tenscas::isotropic_kind::log, std::move(indices));
    EXPECT_THROW(fixture.t2s.apply(invalid), std::runtime_error);
    EXPECT_TRUE(fixture.ctx.render_statements().empty());
  }
}

} // namespace
} // namespace numsim::codegen
