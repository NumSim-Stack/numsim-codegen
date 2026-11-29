// Phase 3b-2b (issue #35): the LinearAlgebraEmitter abstraction — the per-target
// dense-solve backend used by generated coupled-Newton code. These pin the Eigen
// implementation's contract and that it's the default, so a future backend swap
// (Armadillo / LAPACK / …) is a deliberate, visible change.

#include <numsim_codegen/code_emit/linear_algebra_emitter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace numsim::codegen {

namespace {

TEST(LinearAlgebraEmitter, DefaultBackendIsEigen) {
  auto const &la = default_linear_algebra_emitter();
  EXPECT_EQ(la.usage_marker(), "Eigen::");
  ASSERT_EQ(la.includes().size(), 1u);
  EXPECT_EQ(la.includes()[0], "<Eigen/Dense>");
}

TEST(LinearAlgebraEmitter, EigenAdvertisesItsLocalSuffixes) {
  // The caller uses these to keep the solve-local names collision-free; they
  // must cover every local the emitter introduces.
  EigenLinearAlgebraEmitter const e;
  auto const s = e.local_suffixes();
  for (char const *expected : {"r", "J", "dx"}) {
    EXPECT_NE(std::find(s.begin(), s.end(), expected), s.end())
        << "missing suffix '" << expected << "'";
  }
}

TEST(LinearAlgebraEmitter, EigenEmitsDenseSolveBody) {
  EigenLinearAlgebraEmitter const e;
  std::ostringstream os;
  e.emit_newton_step(os, "sys", {"a", "b"}, {"Ra", "Rb"},
                     {{"J00", "J01"}, {"J10", "J11"}}, 1e-10, "sys_converged",
                     "sys_iter", 25);
  auto const src = os.str();
  // Fixed-size matrices, row-major fill, ∞-norm convergence, partial-pivot LU.
  EXPECT_NE(src.find("Eigen::Matrix<double, 2, 1> sys_r"), std::string::npos)
      << src;
  EXPECT_NE(src.find("sys_r << Ra, Rb"), std::string::npos) << src;
  EXPECT_NE(src.find("Eigen::Matrix<double, 2, 2> sys_J"), std::string::npos)
      << src;
  EXPECT_NE(src.find("sys_J << J00, J01, J10, J11"), std::string::npos) << src;
  EXPECT_NE(src.find("sys_r.cwiseAbs().maxCoeff() < 1e-10"), std::string::npos)
      << src;
  EXPECT_NE(src.find("sys_J.partialPivLu().solve(sys_r)"), std::string::npos)
      << src;
  // issue #85: convergence recorded, update capped at max_iter, singular guard.
  EXPECT_NE(src.find("sys_converged = true"), std::string::npos) << src;
  EXPECT_NE(src.find("sys_iter == 25"), std::string::npos) << src;
  EXPECT_NE(src.find("sys_dx.allFinite()"), std::string::npos) << src;
  // A non-finite residual is guarded BEFORE the (NaN-skipping) ∞-norm test.
  {
    auto const fin = src.find("!sys_r.allFinite()");
    auto const conv = src.find("sys_r.cwiseAbs().maxCoeff()");
    ASSERT_NE(fin, std::string::npos) << src;
    ASSERT_NE(conv, std::string::npos) << src;
    EXPECT_LT(fin, conv) << src;
  }
  // Each unknown updated from the solution vector.
  EXPECT_NE(src.find("a -= sys_dx(0)"), std::string::npos) << src;
  EXPECT_NE(src.find("b -= sys_dx(1)"), std::string::npos) << src;
}

// The convergence tolerance is an emitted double like any other: default
// ostream precision (6 digits) would silently loosen/alter a user tolerance.
TEST(LinearAlgebraEmitter, ToleranceLiteralRoundTripsExactly) {
  constexpr double tol = 1.2345678901234567e-9;
  EigenLinearAlgebraEmitter const eigen;
  ArmadilloLinearAlgebraEmitter const armadillo;
  for (LinearAlgebraEmitter const *e :
       {static_cast<LinearAlgebraEmitter const *>(&eigen),
        static_cast<LinearAlgebraEmitter const *>(&armadillo)}) {
    std::ostringstream os;
    e->emit_newton_step(os, "sys", {"a"}, {"Ra"}, {{"J00"}}, tol,
                        "sys_converged", "sys_iter", 7);
    auto const src = os.str();
    auto const lt = src.find(" < ");
    ASSERT_NE(lt, std::string::npos) << src;
    EXPECT_EQ(std::strtod(src.c_str() + lt + 3, nullptr), tol) << src;
  }
}

// The Armadillo backend exercises a genuinely different API behind the same
// interface — proof the seam is library-agnostic.
TEST(LinearAlgebraEmitter, ArmadilloAdvertisesItsContract) {
  ArmadilloLinearAlgebraEmitter const a;
  EXPECT_EQ(a.usage_marker(), "arma::");
  ASSERT_EQ(a.includes().size(), 1u);
  EXPECT_EQ(a.includes()[0], "<armadillo>");
  auto const s = a.local_suffixes();
  for (char const *expected : {"r", "J", "dx"}) {
    EXPECT_NE(std::find(s.begin(), s.end(), expected), s.end());
  }
}

TEST(LinearAlgebraEmitter, ArmadilloEmitsDenseSolveBody) {
  ArmadilloLinearAlgebraEmitter const a;
  std::ostringstream os;
  a.emit_newton_step(os, "sys", {"a", "b"}, {"Ra", "Rb"},
                     {{"J00", "J01"}, {"J10", "J11"}}, 1e-10, "sys_converged",
                     "sys_iter", 25);
  auto const src = os.str();
  // Fixed-size types, element assignment, ∞-norm via arma::norm, arma::solve.
  EXPECT_NE(src.find("arma::vec::fixed<2> sys_r"), std::string::npos) << src;
  EXPECT_NE(src.find("sys_r(0) = Ra;"), std::string::npos) << src;
  EXPECT_NE(src.find("arma::mat::fixed<2, 2> sys_J"), std::string::npos) << src;
  EXPECT_NE(src.find("sys_J(0, 1) = J01;"), std::string::npos) << src; // ∂R_0/∂x_1
  EXPECT_NE(src.find("sys_J(1, 0) = J10;"), std::string::npos) << src; // ∂R_1/∂x_0
  EXPECT_NE(src.find("arma::norm(sys_r, \"inf\") < 1e-10"), std::string::npos)
      << src;
  // issue #85: the bool overload of arma::solve (out, A, B) — false on singular.
  // `no_approx` is load-bearing: the default bool overload returns TRUE on a
  // singular system (approximate solution) and would never trip the guard.
  EXPECT_NE(src.find("arma::solve(sys_dx, sys_J, sys_r, "
                     "arma::solve_opts::no_approx)"),
            std::string::npos)
      << src;
  {
    auto const fin = src.find("!sys_r.is_finite()");
    auto const conv = src.find("arma::norm(sys_r");
    ASSERT_NE(fin, std::string::npos) << src;
    ASSERT_NE(conv, std::string::npos) << src;
    EXPECT_LT(fin, conv) << src;
  }
  EXPECT_NE(src.find("sys_converged = true"), std::string::npos) << src;
  EXPECT_NE(src.find("sys_iter == 25"), std::string::npos) << src;
  EXPECT_NE(src.find("a -= sys_dx(0)"), std::string::npos) << src;
  EXPECT_NE(src.find("b -= sys_dx(1)"), std::string::npos) << src;
  // No Eigen leakage.
  EXPECT_EQ(src.find("Eigen::"), std::string::npos) << src;
}

// PR #83 round-3 design review: the `usage_marker()` contract is "a token that
// appears in emitted code IFF this backend was used" — the include gate relies
// on it. Enforce the load-bearing direction (no false negatives): every
// backend's own marker must appear in what it emits.
TEST(LinearAlgebraEmitter, EveryBackendEmitsItsUsageMarker) {
  std::vector<LinearAlgebraEmitter const *> const backends = {
      &eigen_linear_algebra_emitter(), &armadillo_linear_algebra_emitter()};
  for (auto const *la : backends) {
    std::ostringstream os;
    la->emit_newton_step(os, "p", {"a", "b"}, {"Ra", "Rb"},
                         {{"J00", "J01"}, {"J10", "J11"}}, 1e-10, "p_converged",
                         "p_iter", 10);
    auto const src = os.str();
    EXPECT_NE(src.find(la->usage_marker()), std::string::npos)
        << "marker '" << la->usage_marker() << "' absent from its emission";
    // And every advertised local suffix must actually appear as <p>_<suffix>.
    for (auto const &suf : la->local_suffixes()) {
      EXPECT_NE(src.find("p_" + suf), std::string::npos)
          << "suffix '" << suf << "' advertised but not emitted";
    }
  }
}

TEST(LinearAlgebraEmitter, DefaultIsEigenAccessor) {
  EXPECT_EQ(&default_linear_algebra_emitter(), &eigen_linear_algebra_emitter());
}

} // namespace

} // namespace numsim::codegen
