#ifndef NUMSIM_CODEGEN_LINEAR_ALGEBRA_EMITTER_H
#define NUMSIM_CODEGEN_LINEAR_ALGEBRA_EMITTER_H

// Phase 3b-2b (issue #35): the dense linear-algebra backend used by GENERATED
// code for a coupled local-Newton system's `J·Δx = R` solve — behind a small
// emit interface so the library (Eigen today; Armadillo / LAPACK / a hand-rolled
// fallback later) is selected PER-TARGET by passing a `LinearAlgebraEmitter
// const&` (defaulting to Eigen) — see the accessor block at the bottom.
//
// Division of labour: the Newton-loop *frame* is library-agnostic and stays in
// `render_compute_function` — it declares one `double` iterate per unknown, the
// `for (… < max_iter; …)` loop, the loop-local CSE temps, and the writeback.
// This interface owns only the per-iteration *body*: assemble the residual
// vector R and the dense Jacobian J (row-major, `jacobian_rhs[i][j] = ∂R_i/∂x_j`),
// `break` when the residual ∞-norm < tol, solve `J·Δx = R`, and update each
// unknown `x_i -= Δx_i`.

#include <format>
#include <ostream>
#include <string>
#include <vector>

namespace numsim::codegen {

class LinearAlgebraEmitter {
public:
  virtual ~LinearAlgebraEmitter() = default;

  // Header(s) the generated code needs, raw/unwrapped (e.g. {"<Eigen/Dense>"}).
  // A backend wraps them per its own convention — MOOSE, for instance, wraps
  // third-party linalg headers in libmesh/ignore_warnings.h to survive -Werror.
  [[nodiscard]] virtual auto includes() const -> std::vector<std::string> = 0;

  // A token that appears in emitted code IFF this backend was used. A backend
  // gates its include on `emitted_source.contains(usage_marker())`, so the
  // include can never drift from what was actually emitted.
  [[nodiscard]] virtual auto usage_marker() const -> std::string = 0;

  // The per-system local-variable name suffixes this backend introduces (e.g.
  // {"r","J","dx"} → `<prefix>_r`, `<prefix>_J`, `<prefix>_dx`). The caller uses
  // these to pick a `<prefix>` that collides with no user identifier, so the
  // collision-avoidance stays correct when the backend changes its locals.
  [[nodiscard]] virtual auto local_suffixes() const
      -> std::vector<std::string> = 0;

  // Emit the per-iteration body (4-space indented, inside the Newton for-loop).
  // `prefix` is a collision-free local-name stem chosen by the caller. Emits a
  // `break;` on convergence and `<unknown> -= …;` updates for each unknown.
  //
  // SCOPE (PR #83 round-3 review): this is the dense-solve emission for a
  // CLASSICAL scalar Newton step — it bakes in the ∞-norm convergence test and
  // the `jacobian_rhs[i][j] = ∂R_i/∂x_j` solve, and takes residual/Jacobian as
  // pre-rendered C++ TEXT (the expression structure is already gone). That is
  // exactly right for "swap the dense C++ linalg library", and rules out
  // structural/sparse/cross-language backends behind this seam. Phase 3b-2a
  // (Fischer-Burmeister: a semismooth Jacobian + merit-function convergence) and
  // 3b-2d (tensor unknowns: block assembly) are EXPECTED to extend this
  // interface — it is not a frozen general "coupled solver" contract.
  // `converged_flag` (issue #85): a `bool` in the caller's scope that this
  // step sets `true` when `‖R‖∞ < tol`, so the render frame can detect a
  // max-iter/singular failure after the loop. The step also `break`s without
  // setting it when the dense solve is non-finite (singular Jacobian).
  // `iter_var` / `max_iter` (issue #85): the loop runs `iter_var <= max_iter`,
  // so the residual of the final update is checked; the step caps the UPDATE at
  // `max_iter` by `break`ing (post-convergence-check) when `iter_var == max_iter`.
  virtual void emit_newton_step(
      std::ostream &os, std::string const &prefix,
      std::vector<std::string> const &unknowns,
      std::vector<std::string> const &residual_rhs,
      std::vector<std::vector<std::string>> const &jacobian_rhs,
      double tol, std::string const &converged_flag,
      std::string const &iter_var, int max_iter) const = 0;

protected:
  // Match scalar Newton at the roundoff floor. Require every component
  // to be below tolerance and unchanged by the proposed correction.
  static void emit_roundoff_check(std::ostream &os,
                                  std::vector<std::string> const &unknowns,
                                  std::string const &dx, double tol,
                                  std::string const &converged_flag) {
    os << "    if (";
    for (std::size_t i = 0; i < unknowns.size(); ++i) {
      auto const delta = std::format("{}({})", dx, i);
      os << (i ? " && " : "") << "std::abs(" << delta << ") < "
         << std::format("{}", tol) << " && " << unknowns[i] << " - "
         << delta << " == " << unknowns[i];
    }
    os << ") {\n      " << converged_flag << " = true;\n      break;\n    }\n";
  }
};

// Eigen implementation — fixed-size `Eigen::Matrix<double,N,·>` + partial-pivot
// LU (no heap). The whole Eigen dependency of generated code lives here.
class EigenLinearAlgebraEmitter final : public LinearAlgebraEmitter {
public:
  [[nodiscard]] auto includes() const -> std::vector<std::string> override {
    return {"<Eigen/Dense>"};
  }
  [[nodiscard]] auto usage_marker() const -> std::string override {
    return "Eigen::";
  }
  [[nodiscard]] auto local_suffixes() const
      -> std::vector<std::string> override {
    return {"r", "J", "dx"};
  }
  void emit_newton_step(
      std::ostream &os, std::string const &prefix,
      std::vector<std::string> const &unknowns,
      std::vector<std::string> const &residual_rhs,
      std::vector<std::vector<std::string>> const &jacobian_rhs,
      double tol, std::string const &converged_flag,
      std::string const &iter_var, int max_iter) const override {
    auto const n = unknowns.size();
    auto L = [&](char const *s) { return prefix + "_" + s; };
    // Residual vector R (size N).
    os << "    Eigen::Matrix<double, " << n << ", 1> " << L("r") << ";\n    "
       << L("r") << " << ";
    for (std::size_t i = 0; i < n; ++i) {
      os << (i ? ", " : "") << residual_rhs[i];
    }
    os << ";\n";
    // Dense Jacobian J (N×N), `<<` fills row-major: J(i,j) = ∂R_i/∂x_j.
    os << "    Eigen::Matrix<double, " << n << ", " << n << "> " << L("J")
       << ";\n    " << L("J") << " << ";
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        os << ((i || j) ? ", " : "") << jacobian_rhs[i][j];
      }
    }
    os << ";\n";
    // A non-finite residual must FAIL, not converge: `cwiseAbs().maxCoeff()`
    // silently skips a NaN entry (Eigen's default NaN policy), so R = [0, NaN]
    // would read as ‖R‖∞ = 0 < tol and report a bogus convergence.
    os << "    if (!" << L("J") << ".allFinite()) {\n      break;\n    }\n";
    os << "    if (!" << L("r") << ".allFinite()) {\n      break;\n    }\n";
    // Convergence on the residual ∞-norm (issue #85: record it).
    os << "    if (" << L("r") << ".cwiseAbs().maxCoeff() < "
       << std::format("{}", tol) << ") {\n      " << converged_flag << " = true;\n      break;\n    }\n";
    // issue #85: the loop runs one pass past max_iter to check the final
    // update's residual (above); cap the UPDATE itself at max_iter.
    os << "    if (" << iter_var << " == " << max_iter
       << ") {\n      break;\n    }\n";
    // Solve J·Δx = R. issue #85: partialPivLu does NO rank check — on a
    // singular J it returns garbage (often non-finite). Guard the solution and
    // break rather than propagate it. (A near-singular-but-finite solution is
    // NOT caught here — it either fails to converge within max_iter, or, like any
    // Newton-without-globalization, may reach a spurious root; inherent, not a
    // guarantee this guard provides.)
    os << "    Eigen::Matrix<double, " << n << ", 1> " << L("dx") << " = "
       << L("J") << ".partialPivLu().solve(" << L("r") << ");\n";
    os << "    if (!" << L("dx") << ".allFinite()) {\n      break;\n    }\n";
    emit_roundoff_check(os, unknowns, L("dx"), tol, converged_flag);
    for (std::size_t i = 0; i < n; ++i) {
      os << "    " << unknowns[i] << " -= " << L("dx") << "(" << i << ");\n";
    }
  }
};

// Armadillo implementation — fixed-size `arma::mat::fixed` / `arma::vec::fixed`
// + `arma::solve` (LAPACK). A worked second backend, proving the interface is
// library-agnostic: Armadillo's API differs from Eigen's in every emitted line
// (element assignment vs comma-init, `arma::norm(·,"inf")` vs
// `cwiseAbs().maxCoeff()`, `arma::solve` vs `partialPivLu().solve`), yet it
// slots behind the same four methods. NOTE: `arma::solve` links LAPACK/BLAS, a
// heavier downstream dependency than header-only Eigen.
//
// STATUS: opt-in DEMONSTRATOR, kept for a possible future non-Eigen backend.
// Nothing in the library selects it (Eigen is the default and the only backend
// any target uses), so its emitted code is exercised by STRING assertions only
// (LinearAlgebraEmitterTest) — it is never compiled or run. Treat the emitted
// Armadillo (e.g. the bool-overload `arma::solve(dx, J, r)` below) as
// plausible-but-unverified until a gated compile test is added.
class ArmadilloLinearAlgebraEmitter final : public LinearAlgebraEmitter {
public:
  [[nodiscard]] auto includes() const -> std::vector<std::string> override {
    return {"<armadillo>"};
  }
  [[nodiscard]] auto usage_marker() const -> std::string override {
    return "arma::";
  }
  [[nodiscard]] auto local_suffixes() const
      -> std::vector<std::string> override {
    return {"r", "J", "dx"};
  }
  void emit_newton_step(
      std::ostream &os, std::string const &prefix,
      std::vector<std::string> const &unknowns,
      std::vector<std::string> const &residual_rhs,
      std::vector<std::vector<std::string>> const &jacobian_rhs,
      double tol, std::string const &converged_flag,
      std::string const &iter_var, int max_iter) const override {
    auto const n = unknowns.size();
    auto L = [&](char const *s) { return prefix + "_" + s; };
    // Residual vector R (size N) — element assignment (Armadillo has no
    // version-stable fixed-size comma-init).
    os << "    arma::vec::fixed<" << n << "> " << L("r") << ";\n";
    for (std::size_t i = 0; i < n; ++i) {
      os << "    " << L("r") << "(" << i << ") = " << residual_rhs[i] << ";\n";
    }
    // Dense Jacobian J (N×N): J(i,j) = ∂R_i/∂x_j.
    os << "    arma::mat::fixed<" << n << ", " << n << "> " << L("J") << ";\n";
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        os << "    " << L("J") << "(" << i << ", " << j
           << ") = " << jacobian_rhs[i][j] << ";\n";
      }
    }
    // A non-finite residual must FAIL, not converge: arma::norm(·, "inf")
    // skips NaN entries (see the Eigen sibling).
    os << "    if (!" << L("J") << ".is_finite()) {\n      break;\n    }\n";
    os << "    if (!" << L("r") << ".is_finite()) {\n      break;\n    }\n";
    // Convergence on the residual ∞-norm (issue #85: record it).
    os << "    if (arma::norm(" << L("r") << ", \"inf\") < "
       << std::format("{}", tol) << ") {\n      " << converged_flag << " = true;\n      break;\n    }\n";
    // issue #85: cap the update at max_iter (see the Eigen sibling).
    os << "    if (" << iter_var << " == " << max_iter
       << ") {\n      break;\n    }\n";
    // Solve J·Δx = R via arma::solve's bool overload with `no_approx`: by
    // default the bool overload does NOT fail on a singular system — it falls
    // back to an approximate (least-squares) solution and returns true, so the
    // Newton step would silently continue. `no_approx` makes it return false on
    // a singular / rank-deficient system (issue #85) — break rather than update
    // with garbage. A near-singular-but-finite step is caught by the outer
    // convergence flag (the loop exhausts max_iter).
    os << "    arma::vec::fixed<" << n << "> " << L("dx") << ";\n";
    os << "    if (!arma::solve(" << L("dx") << ", " << L("J") << ", " << L("r")
       << ", arma::solve_opts::no_approx)) {\n      break;\n    }\n";
    emit_roundoff_check(os, unknowns, L("dx"), tol, converged_flag);
    for (std::size_t i = 0; i < n; ++i) {
      os << "    " << unknowns[i] << " -= " << L("dx") << "(" << i << ");\n";
    }
  }
};

// Backend accessors (stable singletons). Selection is PER-EMIT / per-target —
// a target takes a `LinearAlgebraEmitter const&` (defaulting to Eigen) and
// threads the SAME instance through emission AND its include decision, so the
// emitted body and its `#include` can never disagree, and one build can emit a
// MOOSE material (Eigen, libMesh-bundled) and a standalone file (e.g. Armadillo)
// at once. (A build-wide `#ifdef` selector was a category error here: the
// interface is runtime-polymorphic, and a per-TU-inconsistent macro on an inline
// selector is an ODR/IFNDR hazard — PR #83 round-3 review.)
[[nodiscard]] inline auto eigen_linear_algebra_emitter()
    -> LinearAlgebraEmitter const & {
  static EigenLinearAlgebraEmitter const emitter;
  return emitter;
}
[[nodiscard]] inline auto armadillo_linear_algebra_emitter()
    -> LinearAlgebraEmitter const & {
  static ArmadilloLinearAlgebraEmitter const emitter;
  return emitter;
}
// The default backend: Eigen (header-only; bundled with libMesh/MOOSE).
[[nodiscard]] inline auto default_linear_algebra_emitter()
    -> LinearAlgebraEmitter const & {
  return eigen_linear_algebra_emitter();
}

// Include-gating predicate (#139): does the EMITTED body actually use `la`'s
// backend? Keyed on the emitter's usage marker so the include decision tracks
// the emitted code, not a re-derived coupling predicate (PR #83 round-2 #4) —
// gating on a predicate could diverge from what was emitted (e.g. a future
// pass-synthesized coupling) → a missing header for code that uses it. Shared
// by every target that gates a linalg include on `body`; pass the SAME `la`
// that drove emission so they cannot disagree.
[[nodiscard]] inline auto uses_linear_algebra(std::string const &body,
                                              LinearAlgebraEmitter const &la)
    -> bool {
  return body.find(la.usage_marker()) != std::string::npos;
}

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_LINEAR_ALGEBRA_EMITTER_H
