// CalculiX end-to-end gate driver. Two layers, no external dependencies:
//   Recipe: FD-verify the emitted tangent through LinearElastic_compute and
//     anchor the stress to the closed-form isotropic law.
//   ABI: call the emitted NCG_UMAT as ccx would, and check stre(6)/stiff(21)
//     against an INDEPENDENT oracle — pinning the Voigt boundary and the
//     column-major packing before ccx is built. A negative control confirms the
//     oracle discriminates order, not just values.

#include "LinearElastic.h" // StandaloneCxx: LinearElastic_compute(...)

#include "numerical_tangent_verifier.h"

#include <tmech/tmech.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>

// ── The emitted external-behaviour ABI (LinearElastic_ext.cpp) — the exact
// `calculixptr` signature ccx dlsym's and calls. ─────────────────────────────
extern "C" void NCG_UMAT(
    char const *amat, int const *iel, int const *iint, int const *NPROPS,
    double const *MPROPS, double const *STRAN1, double const *STRAN0,
    double const *beta, double const *F0, double const *voj, double const *F1,
    double const *vj, int const *ithermal, double const *TEMP1,
    double const *DTIME, double const *time, double const *ttime,
    int const *icmd, int const *ielas, int const *mi, int const *NSTATV,
    double const *STATEV0, double *STATEV1, double *STRESS, double *DDSDDE,
    int const *iorien, double const *pgauss, double const *orab, double *PNEWDT,
    int const *ipkon, int size);

namespace {

constexpr double kLambda = 1.3;
constexpr double kMu = 0.7;

using T2 = tmech::tensor<double, 3, 2>;
using T4 = tmech::tensor<double, 3, 4>;

// Symmetric strain tensor from emec(6), abq_std order, tensorial shear.
auto strain_tensor_from_emec(std::array<double, 6> const &e) -> T2 {
  T2 eps;
  eps(0, 0) = e[0];
  eps(1, 1) = e[1];
  eps(2, 2) = e[2];
  eps(0, 1) = eps(1, 0) = e[3];
  eps(0, 2) = eps(2, 0) = e[4];
  eps(1, 2) = eps(2, 1) = e[5];
  return eps;
}

// Closed-form isotropic stress σ = λ·tr(ε)·I + 2μ·ε.
auto isotropic_stress(T2 const &eps, double lambda, double mu) -> T2 {
  double const tr = eps(0, 0) + eps(1, 1) + eps(2, 2);
  T2 I = tmech::eye<double, 3, 2>();
  return T2(lambda * tr * I + 2.0 * mu * eps);
}
auto isotropic_stress(T2 const &eps) -> T2 {
  return isotropic_stress(eps, kLambda, kMu);
}

// Independent isotropic tangent packed into stiff(21): column-major upper,
// k = i + j*(j+1)/2. Built WITHOUT touching the emitted code.
auto expected_stiff_column_major() -> std::array<double, 21> {
  // Engineering 6×6 isotropic D matrix (abq_std order {11,22,33,12,13,23}).
  double const a = kLambda + 2.0 * kMu; // diagonal normal
  double const b = kLambda;             // off-diagonal normal
  double D[6][6] = {{a, b, b, 0, 0, 0}, {b, a, b, 0, 0, 0},
                    {b, b, a, 0, 0, 0}, {0, 0, 0, kMu, 0, 0},
                    {0, 0, 0, 0, kMu, 0}, {0, 0, 0, 0, 0, kMu}};
  std::array<double, 21> s{};
  for (int j = 0; j < 6; ++j)
    for (int i = 0; i <= j; ++i) s[static_cast<std::size_t>(i + j * (j + 1) / 2)] = D[i][j];
  return s;
}

// Call NCG_UMAT for one integration point as ccx's dlopen path does.
// Inputs a test may set to values the plugin must refuse.
struct ExtOptions {
  int icmd = 1;
  int iorien = 0;
  int ielas = 0;
  int kode = -102; // -100 - #constants
  std::array<double, 6> beta{};
};

void call_ext(std::array<double, 6> const &emec_in, std::array<double, 6> &stre,
              std::array<double, 21> &stiff, double lambda, double mu,
              ExtOptions const &opt) {
  std::array<double, 2> mprops{lambda, mu};
  std::array<double, 6> stran1 = emec_in, stran0{}, beta = opt.beta;
  int iel = 1, iint = 1, nprops = opt.kode, icmd = opt.icmd, ielas = opt.ielas,
      mi = 1, nstatv = 0, iorien = opt.iorien, ipkon = 0, ithermal = 0;
  double f0[9] = {}, voj = 1.0, f1[9] = {}, vj = 1.0, temp1 = 0.0, dtime = 1.0,
         time_[2] = {}, ttime = 0.0, statev0 = 0.0, statev1 = 0.0, pgauss[3] = {},
         orab[7] = {}, pnewdt = 1.0;
  char amat[81] = "@LINEARELASTIC_NCG_UMAT";
  stre.fill(0.0);
  stiff.fill(0.0);
  NCG_UMAT(amat, &iel, &iint, &nprops, mprops.data(), stran1.data(),
           stran0.data(), beta.data(), f0, &voj, f1, &vj, &ithermal, &temp1,
           &dtime, time_, &ttime, &icmd, &ielas, &mi, &nstatv, &statev0,
           &statev1, stre.data(), stiff.data(), &iorien, pgauss, orab, &pnewdt,
           &ipkon, 80);
}

void call_ext(std::array<double, 6> const &emec_in, std::array<double, 6> &stre,
              std::array<double, 21> &stiff, double lambda = kLambda,
              double mu = kMu, int icmd_val = 1) {
  ExtOptions opt;
  opt.icmd = icmd_val;
  call_ext(emec_in, stre, stiff, lambda, mu, opt);
}

// A spread of strain states: uniaxial, pure shear, and a general symmetric one.
auto sample_strains() -> std::vector<std::array<double, 6>> {
  return {
      {{0.01, 0.0, 0.0, 0.0, 0.0, 0.0}},         // uniaxial ε11
      {{0.0, 0.0, 0.0, 0.02, 0.0, 0.0}},         // pure shear ε12
      {{0.005, -0.003, 0.002, 0.004, -0.001, 0.006}}, // general
  };
}

} // namespace

// ── Phase 0: recipe correctness through the standalone _compute ──────────────

TEST(CalculiXGate, StandaloneStressMatchesIsotropicLaw) {
  for (auto const &e : sample_strains()) {
    T2 const eps = strain_tensor_from_emec(e);
    T2 sigma;
    T4 tangent;
    LinearElastic_compute(kLambda, kMu, eps, sigma, tangent);
    T2 const expected = isotropic_stress(eps);
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j)
        EXPECT_NEAR(sigma(i, j), expected(i, j), 1e-12)
            << "stress mismatch at (" << i << "," << j << ")";
  }
}

TEST(CalculiXGate, ConsistentTangentMatchesFiniteDifference) {
  auto stress_only = [&](auto const &e) -> T2 {
    T2 s;
    T4 t;
    LinearElastic_compute(kLambda, kMu, e, s, t);
    return s;
  };
  numsim::codegen::verify::NumericalTangentVerifier<3> const verifier(
      {.abs_tol = 1e-7, .rel_tol = 1e-6, .fd_step = 1e-6});
  for (auto const &e : sample_strains()) {
    T2 const eps = strain_tensor_from_emec(e);
    T2 s;
    T4 emitted_tangent;
    LinearElastic_compute(kLambda, kMu, eps, s, emitted_tangent);
    auto const r = verifier.verify(stress_only, eps, emitted_tangent);
    EXPECT_TRUE(r.passed) << "tangent FD mismatch: max_abs=" << r.max_abs_dev
                          << " max_rel=" << r.max_rel_dev;
  }
}

// ── External NCG_UMAT ABI boundary + stiff packing ───────────────────────────

TEST(CalculiXGate, ExternalUmatStressMatchesIsotropicOracle) {
  for (auto const &e : sample_strains()) {
    std::array<double, 6> stre{};
    std::array<double, 21> stiff{};
    call_ext(e, stre, stiff);
    T2 const sigma = isotropic_stress(strain_tensor_from_emec(e));
    // stre is abq_std order {11,22,33,12,13,23}.
    EXPECT_NEAR(stre[0], sigma(0, 0), 1e-12);
    EXPECT_NEAR(stre[1], sigma(1, 1), 1e-12);
    EXPECT_NEAR(stre[2], sigma(2, 2), 1e-12);
    EXPECT_NEAR(stre[3], sigma(0, 1), 1e-12);
    EXPECT_NEAR(stre[4], sigma(0, 2), 1e-12);
    EXPECT_NEAR(stre[5], sigma(1, 2), 1e-12);
  }
}

TEST(CalculiXGate, ExternalUmatStiffMatchesColumnMajorPackedOracle) {
  auto const expected = expected_stiff_column_major();
  // Strain-independent here; use a general state so every column participates.
  std::array<double, 6> stre{};
  std::array<double, 21> stiff{};
  call_ext(sample_strains().back(), stre, stiff);
  for (std::size_t k = 0; k < 21; ++k)
    EXPECT_NEAR(stiff[k], expected[k], 1e-12) << "stiff mismatch at index " << k;
}

// Negative control: packing ORDER is observable — index 2 holds D(0,2)=λ
// column-major vs D(1,1)=λ+2μ row-major. stiff must match column-major only.
TEST(CalculiXGate, StiffPackingIsColumnMajorNotRowMajor) {
  double const a = kLambda + 2.0 * kMu, b = kLambda;
  double D[6][6] = {{a, b, b, 0, 0, 0}, {b, a, b, 0, 0, 0},
                    {b, b, a, 0, 0, 0}, {0, 0, 0, kMu, 0, 0},
                    {0, 0, 0, 0, kMu, 0}, {0, 0, 0, 0, 0, kMu}};
  std::array<double, 21> row_major{};
  std::size_t k = 0;
  for (int i = 0; i < 6; ++i)
    for (int j = i; j < 6; ++j) row_major[k++] = D[i][j];

  std::array<double, 6> stre{};
  std::array<double, 21> stiff{};
  call_ext(sample_strains().back(), stre, stiff);

  // stiff equals the column-major oracle but NOT the row-major one.
  auto const col_major = expected_stiff_column_major();
  bool differs_from_row_major = false;
  for (std::size_t idx = 0; idx < 21; ++idx) {
    EXPECT_NEAR(stiff[idx], col_major[idx], 1e-12);
    if (std::abs(stiff[idx] - row_major[idx]) > 1e-9) differs_from_row_major = true;
  }
  EXPECT_TRUE(differs_from_row_major)
      << "column-major and row-major packings are indistinguishable here — "
         "the negative control has no discriminating power";
}

// Regression: MPROPS must be read on EVERY call. The thread_local material once
// cached the first call's constants, so a second call with different λ/μ
// silently returned the first answer. Two back-to-back calls must both be
// correct. (CalculiX legitimately varies the constants by temperature.)
TEST(CalculiXGate, ExternalReadsConstantsEveryCall) {
  std::array<double, 6> const e{{0.01, 0.0, 0.0, 0.0, 0.0, 0.0}};
  std::array<double, 6> s1{}, s2{};
  std::array<double, 21> k1{}, k2{};
  call_ext(e, s1, k1, /*lambda=*/1.3, /*mu=*/0.7);
  call_ext(e, s2, k2, /*lambda=*/0.5, /*mu=*/0.2); // same thread, new constants
  // S11 = (λ+2μ)·0.01: 0.027 then 0.009 — must differ and both be correct.
  EXPECT_NEAR(s1[0], (1.3 + 2 * 0.7) * 0.01, 1e-12);
  EXPECT_NEAR(s2[0], (0.5 + 2 * 0.2) * 0.01, 1e-12);
  EXPECT_GT(std::abs(s1[0] - s2[0]), 1e-6) << "constants not re-read per call";
}

// icmd==3 requests stress only: stress must still be correct, and stiff must be
// left untouched. The call helpers pre-fill stiff with 0.0, so an untouched
// stiff stays all-zero — whereas the icmd=1 path writes nonzero packed entries
// (e.g. λ+2μ). Assert both to make "untouched" meaningful.
TEST(CalculiXGate, StressOnlyIcmd3LeavesStiffUntouched) {
  auto const e = sample_strains().back(); // copy: don't bind a ref into a temporary
  T2 const sigma = isotropic_stress(strain_tensor_from_emec(e));
  std::array<double, 6> stre{};
  std::array<double, 21> stiff3{}, stiff1{};
  call_ext(e, stre, stiff3, kLambda, kMu, /*icmd=*/3);
  call_ext(e, stre, stiff1, kLambda, kMu, /*icmd=*/1);
  EXPECT_NEAR(stre[0], sigma(0, 0), 1e-12); // stress still correct
  for (std::size_t k = 0; k < 21; ++k)
    EXPECT_DOUBLE_EQ(stiff3[k], 0.0) << "stiff written on icmd==3 at " << k;
  EXPECT_GT(stiff1[0], 0.0) << "icmd==1 must fill stiff (control)";
}

// ── Refusals: each must terminate loudly, never return a wrong answer ────────
// exit(-1) is ccx's own convention for an unrecoverable material error.

namespace {
void call_once(ExtOptions const &opt) {
  std::array<double, 6> stre{};
  std::array<double, 21> stiff{};
  call_ext(sample_strains().back(), stre, stiff, kLambda, kMu, opt);
}

// POSIX keeps the low 8 bits of the status (255); Windows reports -1 itself.
#ifdef _WIN32
constexpr int kExitMinusOne = -1;
#else
constexpr int kExitMinusOne = 255;
#endif

void expect_refused(ExtOptions const &opt, char const *message_regex) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(call_once(opt), ::testing::ExitedWithCode(kExitMinusOne),
              message_regex);
}
} // namespace

// *ORIENTATION: the native hook does not rotate, so an oriented element would
// be evaluated in the wrong frame.
TEST(CalculiXGate, RefusesOrientation) {
  ExtOptions opt;
  opt.iorien = 1;
  expect_refused(opt, "iorien");
}

// *INITIAL CONDITIONS, TYPE=STRESS: ccx passes beta = -(initial stress), so
// stre = law(strain) - beta. Six distinct values pin the sign and the order; the
// tangent must not change; icmd == 3 (stress only) needs it too.
TEST(CalculiXGate, InitialStressIsSuperposedOnTheLaw) {
  auto const e = sample_strains().back(); // copy: don't bind a ref into a temporary
  ExtOptions opt;
  opt.beta = {-1e-3, 2e-3, -3e-3, 4e-3, -5e-3, 6e-3};
  T2 const sigma = isotropic_stress(strain_tensor_from_emec(e));
  std::array<double, 6> const law{sigma(0, 0), sigma(1, 1), sigma(2, 2),
                                  sigma(0, 1), sigma(0, 2), sigma(1, 2)};
  for (int const icmd : {1, 3}) {
    opt.icmd = icmd;
    std::array<double, 6> stre{};
    std::array<double, 21> stiff{};
    call_ext(e, stre, stiff, kLambda, kMu, opt);
    for (std::size_t i = 0; i < 6; ++i)
      EXPECT_NEAR(stre[i], law[i] - opt.beta[i], 1e-12)
          << "component " << i << ", icmd " << icmd;
    if (icmd == 3) continue;
    auto const expected = expected_stiff_column_major();
    for (std::size_t k = 0; k < 21; ++k)
      EXPECT_NEAR(stiff[k], expected[k], 1e-12) << "stiff changed at " << k;
  }
}

TEST(CalculiXGate, AcceptsElasticIteration) {
  // ielas = 1 (buckling/frequency): a stateless recipe is a pure strain->stress
  // map, so the answer is the same and must NOT be refused.
  ExtOptions opt;
  opt.ielas = 1;
  std::array<double, 6> stre{};
  std::array<double, 21> stiff{};
  call_ext(sample_strains().back(), stre, stiff, kLambda, kMu, opt);
  T2 const sigma = isotropic_stress(strain_tensor_from_emec(sample_strains().back()));
  EXPECT_NEAR(stre[0], sigma(0, 0), 1e-12);
}

// MPROPS is read positionally: a deck with the wrong CONSTANTS count would feed
// the recipe stale memory.
TEST(CalculiXGate, RefusesWrongConstantCount) {
  ExtOptions few;
  few.kode = -101; // 1 constant, recipe needs 2
  expect_refused(few, "constant count");
  ExtOptions many;
  many.kode = -103;
  expect_refused(many, "constant count");
}
