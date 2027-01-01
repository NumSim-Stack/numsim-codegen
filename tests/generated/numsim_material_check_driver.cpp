// Phase B end-to-end gate — driver half.
//
// Compiles the NumSimMaterialTarget-GENERATED materials (LinearHardening.h and
// NonlinearDecay.h, produced at build time by generate_numsim_material_check)
// against the REAL numsim-materials + numsim-core headers, wires each to the
// REAL rk_integrator in a property graph, and checks:
//   * convergence to the closed-form solution (e^-1 for dα/dt=K·α with K=-1;
//     0.5 for dα/dt=K·α² with α(0)=1, K=-1), and
//   * the emitted rate / rate_derivative VALUES at a known state — the check
//     that catches a wrong-but-convergent emitted derivative.
//
// This is the proof the string-asserting NumSimMaterialTargetTest cannot give:
// that the emitted code actually compiles and runs against the solver contract.
#include <cmath>
#include <limits>
#include <string>
#include <functional>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "numsim-materials/core/material_context.h"
#include "numsim-materials/core/history_property.h"
#include "numsim-materials/solvers/rk_integrator.h"

#include "LinearHardening.h" // generated: dα/dt = K·α (+ scalar output)
#include "NonlinearDecay.h"  // generated: dα/dt = K·α²

// issue #140: this block was `#if GCC && !clang` while numsim-core#16
// (history_property<tensor>'s triviality static_assert failing under clang)
// was unfixed — which silently hollowed 11 of 17 tests out of the clang CI
// legs with no skip report. The core pin now includes the numsim-core#17
// fix (see the _ncg_core_pin comment in tests/CMakeLists.txt), so the gate
// is stale: all tests compile and run under both compilers. If a future
// upstream regression re-breaks clang, prefer a loud cmake-level exclusion
// with a warning over a silent preprocessor compile-out.
#define NCG_TENSOR_E2E 1
#include <tmech/tmech.h>
#include "numsim-materials/solvers/local_newton.h"
#include "numsim-materials/materials/tensor_component_stepper.h"
#include "Viscoelastic.h" // generated: σ = α·ε (tensor stress from scalar state)
#include "ReturnMap.h"     // generated: implicit residual R(z,ε)=z−c·tr(ε), σ=z·ε
#include "ReturnMapCubic.h" // generated: NONLINEAR residual R=z+z³−c·tr(ε)
#include "J2Return.h"       // generated: J2 deviatoric radial return (golden, #90)
#include "J2Voce.h"         // generated: J2 with Voce (saturating) hardening
#include "J2Swift.h"        // generated: J2 with Swift (power-law) hardening
#include "J2PathDep.h"      // generated: PATH-DEPENDENT J2 (tensor εᵖ history, #92)
#include "J2ReturnDerived.h" // generated: J2 return map DERIVED from yield f (#108)
#include "ReturnMapIdentity.h" // generated: ReturnMap with σ = z·ε + c·I

#include <gtest/gtest.h>

namespace {

using policy = numsim::materials::material_policy_default;
using T = policy::value_type;
using ctx_type = numsim::materials::material_context<policy>;
using param_type = policy::ParameterHandler;
using RK = numsim::materials::rk_integrator<policy>;

using Linear = numsim::materials::generated::LinearHardening<policy>;
using Nonlinear = numsim::materials::generated::NonlinearDecay<policy>;
#ifdef NCG_TENSOR_E2E
using Visco = numsim::materials::generated::Viscoelastic<policy>;
using ReturnMap = numsim::materials::generated::ReturnMap<policy>;
using ReturnMapCubic = numsim::materials::generated::ReturnMapCubic<policy>;
using J2Return = numsim::materials::generated::J2Return<policy>;
using J2Voce = numsim::materials::generated::J2Voce<policy>;
using J2Swift = numsim::materials::generated::J2Swift<policy>;
using J2PathDep = numsim::materials::generated::J2PathDep<policy>;
using J2ReturnDerived = numsim::materials::generated::J2ReturnDerived<policy>;
using ReturnMapIdentity = numsim::materials::generated::ReturnMapIdentity<policy>;
using tensor2 = tmech::tensor<T, 3, 2>;
#endif

constexpr T kK = T{-1.0};

// Build a graph of rk_integrator + the generated material `Mat` (registered
// under `name`, matching the integrator's "function"), with parameter K = kK.
template <typename Mat>
void build(ctx_type& ctx, const std::string& name,
           const std::string& tableau, T step_size) {
  param_type p;
  p.insert<std::string>("name", "integrator");
  p.insert<std::string>("function", name);
  p.insert<T>("step_size", step_size);
  p.insert<std::string>("tableau", tableau);
  ctx.create<RK>(p);

  p.clear();
  p.insert<std::string>("name", name);
  p.insert<std::string>("integrator_source", "integrator");
  p.insert<T>("K", kK);
  ctx.create<Mat>(p);

  ctx.finalize();
}

// Integrate over t ∈ [0,1] in N steps from α(0)=1 through the real rk_integrator
// wired to the generated material `Mat`. Returns α(1).
template <typename Mat>
T integrate(const std::string& name, int N,
            const std::string& tableau) {
  ctx_type ctx;
  build<Mat>(ctx, name, tableau, T{1.0} / T(N));

  auto* hist = dynamic_cast<
      numsim_core::history_property<T, numsim::materials::property_traits>*>(
      ctx.find_property("integrator", "state"));
  EXPECT_NE(hist, nullptr) << "integrator must publish a `state` history";
  hist->old_value() = T{1};
  hist->new_value() = T{1};

  for (int i = 0; i < N; ++i) {
    ctx.update();
    ctx.commit();
  }
  return ctx.get<T>("integrator", "state");
}

// Fire the generated material's compute() at a known α and return its emitted
// (rate, rate_derivative). White-box: we trigger compute() via the "rate"
// property's update callback — the same callback the integrator invokes through
// update_source() — so this reads exactly what the solver would read.
template <typename Mat>
std::pair<T, T> emitted_values(const std::string& name, T alpha) {
  ctx_type ctx;
  build<Mat>(ctx, name, "forward_euler", T{0.1});

  auto* hist = dynamic_cast<
      numsim_core::history_property<T, numsim::materials::property_traits>*>(
      ctx.find_property("integrator", "state"));
  EXPECT_NE(hist, nullptr);
  hist->new_value() = alpha; // input_property::get() reads the trial new_value

  auto* rate_prop = ctx.find_property(name, "rate");
  EXPECT_NE(rate_prop, nullptr) << "generated material must publish a `rate`";
  if (!rate_prop) return {std::nan(""), std::nan("")};
  rate_prop->traits().update(); // fire compute()
  return {ctx.get<T>(name, "rate"), ctx.get<T>(name, "rate_derivative")};
}

// Fire a generated scalar OUTPUT's update callback at a known α and return its
// emitted value — verifies B.1 output emission through the real material graph.
template <typename Mat>
T emitted_output(const std::string& name, const std::string& prop, T alpha) {
  ctx_type ctx;
  build<Mat>(ctx, name, "forward_euler", T{0.1});

  auto* hist = dynamic_cast<
      numsim_core::history_property<T, numsim::materials::property_traits>*>(
      ctx.find_property("integrator", "state"));
  EXPECT_NE(hist, nullptr);
  hist->new_value() = alpha;

  auto* p = ctx.find_property(name, prop);
  EXPECT_NE(p, nullptr) << "generated material must publish output `" << prop << "`";
  if (!p) return std::nan("");
  p->traits().update();
  return ctx.get<T>(name, prop);
}

// ── Linear: dα/dt = K·α (constant derivative) ────────────────────────────────

const T kExactLinear = std::exp(-1.0); // α(1) for dα/dt = -α, α(0) = 1

TEST(NumSimMaterialEndToEnd, LinearForwardEulerConverges) {
  EXPECT_NEAR(integrate<Linear>("LinearHardening", 1000,
                                "forward_euler"),
              kExactLinear, 1e-3);
}

// High-order explicit near machine precision confirms the rate is evaluated at
// the integrator's *trial* state (input_property::get() returns new_value).
TEST(NumSimMaterialEndToEnd, LinearRK4HitsHighAccuracy) {
  EXPECT_NEAR(
      integrate<Linear>("LinearHardening", 100, "rk4"),
      kExactLinear, 1e-8);
}

// Implicit path wires+reads the generated `rate_derivative` edge (a MISSING one
// fails here). Convergence alone does NOT verify its value — see the value test.
TEST(NumSimMaterialEndToEnd, LinearImplicitEulerWiresRateDerivative) {
  EXPECT_NEAR(integrate<Linear>("LinearHardening", 1000,
                                "implicit_euler"),
              kExactLinear, 1e-3);
}

TEST(NumSimMaterialEndToEnd, LinearEmittedValuesAreCorrect) {
  auto [rate, drate] = emitted_values<Linear>("LinearHardening", T{2});
  EXPECT_NEAR(rate, kK * T{2}, 1e-12);  // K·α
  EXPECT_NEAR(drate, kK, 1e-12);        // K
}

// B.1: a generated scalar output property computes correctly through the graph.
TEST(NumSimMaterialEndToEnd, LinearEmittedScalarOutputIsCorrect) {
  EXPECT_NEAR(emitted_output<Linear>("LinearHardening", "twice_state", T{2.5}),
              T{5.0}, 1e-12); // 2·α
}

// ── Nonlinear: dα/dt = K·α² (non-constant derivative 2·K·α) ───────────────────

TEST(NumSimMaterialEndToEnd, NonFiniteRateRequestsCutback) {
  EXPECT_THROW(emitted_values<Nonlinear>("NonlinearDecay", std::numeric_limits<T>::max()),
               numsim::materials::cutback_error);
}

TEST(NumSimMaterialEndToEnd, NonlinearRK4ConvergesToClosedForm) {
  // dα/dt = -α², α(0)=1 ⇒ α(t) = 1/(1+t), α(1) = 0.5.
  EXPECT_NEAR(
      integrate<Nonlinear>("NonlinearDecay", 200, "rk4"),
      T{0.5}, 1e-6);
}

// Verifies tenscas::diff produced a NON-constant derivative: at α=3, rate = K·9,
// rate_derivative = 2·K·3 — distinct values, so a constant/swapped derivative
// is caught.
TEST(NumSimMaterialEndToEnd, NonlinearEmittedValuesAreCorrect) {
  auto [rate, drate] = emitted_values<Nonlinear>("NonlinearDecay", T{3});
  EXPECT_NEAR(rate, kK * T{9}, 1e-12);       // K·α²
  EXPECT_NEAR(drate, T{2} * kK * T{3}, 1e-12); // 2·K·α
}

// ── Tensor stress (gcc and clang; see the NCG_TENSOR_E2E note at the top) ──
#ifdef NCG_TENSOR_E2E

// Read a plain tensor property (stress/strain are add_output properties).
tensor2 read_tensor(ctx_type& ctx, const char* mat, const char* prop) {
  auto* tp = dynamic_cast<
      numsim_core::property<tensor2, numsim::materials::property_traits>*>(
      ctx.find_property(mat, prop));
  EXPECT_NE(tp, nullptr) << "tensor property " << mat << "::" << prop;
  return tp ? tp->get() : tensor2{};
}

// Drive a strain producer + scalar integrator + the generated Viscoelastic
// material through the real graph; check the tensor stress output σ = α·ε.
TEST(NumSimMaterialEndToEnd, TensorStressFromScalarStateAndStrain) {
  ctx_type ctx;
  param_type p;

  // strain producer: accumulates `increment` into component (0,0) per update.
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.01});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

  p.clear();
  p.insert<std::string>("name", "integrator");
  p.insert<std::string>("function", "Viscoelastic");
  p.insert<T>("step_size", T{0.1});
  p.insert<std::string>("tableau", "forward_euler");
  ctx.create<RK>(p);

  p.clear();
  p.insert<std::string>("name", "Viscoelastic");
  p.insert<std::string>("integrator_source", "integrator");
  p.insert<std::string>("strain_source", "stepper");
  p.insert<T>("K", kK);
  ctx.create<Visco>(p);

  ctx.finalize();
  auto* hist = dynamic_cast<
      numsim_core::history_property<T, numsim::materials::property_traits>*>(
      ctx.find_property("integrator", "state"));
  ASSERT_NE(hist, nullptr);
  hist->old_value() = T{1};
  hist->new_value() = T{1};
  for (int i = 0; i < 5; ++i) {
    ctx.update();
    ctx.commit();
  }

  const T alpha = ctx.get<T>("integrator", "state"); // scalar history — fine
  const auto eps = read_tensor(ctx, "stepper", "strain");
  const auto sig = read_tensor(ctx, "Viscoelastic", "stress");
  EXPECT_NEAR(sig(0, 0), alpha * eps(0, 0), 1e-12); // σ = α·ε on the driven comp
  EXPECT_NEAR(sig(0, 1), T{0}, 1e-12);              // off-diagonal strain is 0

  // Phase D: consistent tangent dσ/dε = α·P_sym (rank-4, minor-symmetric).
  using tensor4 = tmech::tensor<T, 3, 4>;
  auto* cp = dynamic_cast<
      numsim_core::property<tensor4, numsim::materials::property_traits>*>(
      ctx.find_property("Viscoelastic", "dstress_dstrain"));
  ASSERT_NE(cp, nullptr);
  const auto C = cp->get();
  EXPECT_NEAR(C(0, 0, 0, 0), alpha, 1e-12);       // P_sym(0,0,0,0)=1
  EXPECT_NEAR(C(0, 1, 0, 1), alpha * 0.5, 1e-12); // minor-symmetric ½
  EXPECT_NEAR(C(0, 0, 1, 1), T{0}, 1e-12);        // off-block zero
}

// Relative error of the emitted `<mat>::dstress_dstrain` against central differences
// of `<mat>::stress` in the stepper's strain. Every sample restarts from the committed
// histories; the graph is left as it was found.
T tangent_rel_error(ctx_type& ctx, const std::string& mat) {
  using tensor4 = tmech::tensor<T, 3, 4>;
  using tmech::sequence;
  auto& strain = ctx.get_mutable<tensor2>("stepper", "strain");
  const std::unordered_set<const numsim::materials::property_base*> exclude{
      ctx.find_property("stepper", "strain")};
  const tensor2 saved = strain;
  const tensor4 analytical = ctx.get<tensor4>(mat, "dstress_dstrain");
  auto evaluate = [&](const tensor2& e) -> tensor2 {
    strain = e;
    ctx.revert();
    ctx.update_property(mat, "stress", exclude);
    return ctx.get<tensor2>(mat, "stress");
  };
  using direction = std::tuple<sequence<1, 2>, sequence<2, 1>>;
  using result = std::tuple<sequence<3, 4, 1, 2>, sequence<4, 3, 1, 2>,
                            sequence<3, 4, 2, 1>, sequence<4, 3, 2, 1>>;
  const tensor4 numerical =
      tmech::num_diff_sym_central<direction, result>(evaluate, saved, T{1e-7});
  evaluate(saved);
  const tensor4 diff = analytical - numerical;
  T d = 0, n = 0;
  for (std::size_t i = 0; i < diff.size(); ++i) {
    d += diff.raw_data()[i] * diff.raw_data()[i];
    n += analytical.raw_data()[i] * analytical.raw_data()[i];
  }
  return std::sqrt(d) / (n > T{1e-60} ? std::sqrt(n) : T{1});
}

// ── Strain-coupled implicit residual (Mode B) ────────────────────────────────
// Proof the residual emit (material_ref<local_newton> + solve(eval)) compiles
// and runs against the REAL local_newton: drive a strain
// producer + the generated ReturnMap; the material solves R(z,ε)=z−c·tr(ε)=0
// internally, so z = c·tr(ε) and σ = z·ε.
TEST(NumSimMaterialEndToEnd, ResidualReturnMapSolvesAgainstLocalNewton) {
  ctx_type ctx;
  param_type p;

  // strain producer: accumulates `increment` into component (0,0) per update.
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.02});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

  // The material drives solve().
  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-12});
  p.insert<int>("max_iter", 50);
  ctx.create<numsim::materials::local_newton<policy>>(p);

  p.clear();
  const T c = T{2.0};
  p.insert<std::string>("name", "ReturnMap");
  p.insert<T>("c", c);
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<ReturnMap>(p);

  ctx.finalize();
  ctx.update();
  ctx.commit();

  const auto eps = read_tensor(ctx, "stepper", "strain");
  const T tr = eps(0, 0) + eps(1, 1) + eps(2, 2);
  const T z = ctx.get<T>("ReturnMap", "z");        // solved scalar state
  const auto sig = read_tensor(ctx, "ReturnMap", "stress");

  EXPECT_NEAR(z, c * tr, 1e-10);                   // R=0 ⇒ z = c·tr(ε)
  EXPECT_NEAR(sig(0, 0), z * eps(0, 0), 1e-10);    // σ = z·ε
  EXPECT_NEAR(sig(0, 1), T{0}, 1e-12);             // off-diagonal strain is 0
}

// Phase 2b: the strain-coupled CONSISTENT TANGENT of the generated ReturnMap,
// verified numerically through the real local_newton solve. For σ = z·ε with
// z solving R = z − c·tr(ε) = 0:
//   dσ/dε = ∂σ/∂ε + ∂σ/∂z ⊗ dz/dε = z·I⁴ˢ + ε ⊗ (c·I).
// The second term is the implicit coupling a naive explicit ∂σ/∂ε drops. The
// load-bearing assertion is the off-block C_{0011} = c·ε₀₀ ≠ 0 — exactly the
// component the rate-path (strain-only) Viscoelastic tangent above has as ZERO.
TEST(NumSimMaterialEndToEnd, ResidualReturnMapConsistentTangentHasCouplingTerm) {
  ctx_type ctx;
  param_type p;

  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.02});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-12});
  p.insert<int>("max_iter", 50);
  ctx.create<numsim::materials::local_newton<policy>>(p);

  p.clear();
  const T c = T{2.0};
  p.insert<std::string>("name", "ReturnMap");
  p.insert<T>("c", c);
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<ReturnMap>(p);

  ctx.finalize();
  ctx.update();
  ctx.commit();

  const auto eps = read_tensor(ctx, "stepper", "strain");
  const T e00 = eps(0, 0);
  const T z = ctx.get<T>("ReturnMap", "z"); // = c·tr(ε) = c·e00

  using tensor4 = tmech::tensor<T, 3, 4>;
  auto* cp = dynamic_cast<
      numsim_core::property<tensor4, numsim::materials::property_traits>*>(
      ctx.find_property("ReturnMap", "dstress_dstrain"));
  ASSERT_NE(cp, nullptr);
  const auto C = cp->get();

  // Coupling term (the whole point): C_{0011} = z·I⁴ˢ_{0011} + ε₀₀·(c·I)_{11}
  //                                           = 0 + c·e00.  Naive ∂σ/∂ε ⇒ 0.
  EXPECT_NEAR(C(0, 0, 1, 1), c * e00, 1e-10);
  EXPECT_GT(std::abs(C(0, 0, 1, 1)), 1e-6) << "coupling term must be nonzero";
  // Explicit base term (correction vanishes here): C_{0101} = z·I⁴ˢ_{0101} = z·½.
  EXPECT_NEAR(C(0, 1, 0, 1), z * T{0.5}, 1e-10);
  // Diagonal: C_{0000} = z·I⁴ˢ_{0000} + c·e00 = z + c·e00.
  EXPECT_NEAR(C(0, 0, 0, 0), z + c * e00, 1e-10);
}

// Phase C (#90, roadmap D18): INDEPENDENT verification of the generated
// consistent tangent. The prior tests pin specific components against a
// hand-derived closed form; this instead finite-differences the WHOLE dσ/dε through the real property graph — perturbing the
// strain, re-solving the Newton (reverting the z history each sample so every
// perturbation restarts from the same z_old), and comparing every rank-4
// component against our emitted `dstress_dstrain`. This catches any component
// the closed-form assertions did not enumerate, and validates the coupling term
// via the re-solve rather than by construction.
TEST(NumSimMaterialEndToEnd, ResidualReturnMapTangentMatchesNumericalDiff) {
  ctx_type ctx;
  param_type p;

  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.02});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-13});
  p.insert<int>("max_iter", 50);
  ctx.create<numsim::materials::local_newton<policy>>(p);

  p.clear();
  p.insert<std::string>("name", "ReturnMap");
  p.insert<T>("c", T{2.0});
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<ReturnMap>(p);

  ctx.finalize();

  // Step through several increments; the tangent must FD-match at every state.
  T max_rel = 0;
  for (int i = 0; i < 8; ++i) {
    ctx.update();
    max_rel = std::max(max_rel, tangent_rel_error(ctx, "ReturnMap"));
    ctx.commit();
  }
  // Smooth response (z = c·tr(ε), no transitions), so central FD is tight.
  EXPECT_LT(max_rel, 1e-6) << "generated dσ/dε disagrees with numerical diff";
}

// The state is named m_c0, like a member of the generated class: the identity
// in σ = z·ε + c·I must still read the shared constant, not the state.
TEST(NumSimMaterialEndToEnd, StateNamedLikeAMemberReadsTheConstants) {
  ctx_type ctx;
  param_type p;

  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.02});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-13});
  p.insert<int>("max_iter", 50);
  ctx.create<numsim::materials::local_newton<policy>>(p);

  p.clear();
  const T c = T{2.0};
  p.insert<std::string>("name", "ReturnMapIdentity");
  p.insert<T>("c", c);
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<ReturnMapIdentity>(p);

  ctx.finalize();
  T max_rel = 0;
  for (int i = 0; i < 4; ++i) {
    ctx.update();
    const auto eps = read_tensor(ctx, "stepper", "strain");
    const T z = ctx.get<T>("ReturnMapIdentity", "m_c0");
    const auto sig = read_tensor(ctx, "ReturnMapIdentity", "stress");
    EXPECT_NEAR(z, c * (eps(0, 0) + eps(1, 1) + eps(2, 2)), 1e-10);
    EXPECT_NEAR(sig(0, 0), z * eps(0, 0) + c, 1e-10);
    EXPECT_NEAR(sig(1, 1), c, 1e-10);
    EXPECT_NEAR(sig(0, 1), T{0}, 1e-12);
    max_rel = std::max(max_rel, tangent_rel_error(ctx, "ReturnMapIdentity"));
    ctx.commit();
  }
  EXPECT_LT(max_rel, 1e-6) << "generated dσ/dε disagrees with numerical diff";
}

// NONLINEAR residual R(z,ε) = z + z³ − c·tr(ε), so ∂R/∂z = 1 + 3z². This is the
// test that VALIDATES THE EMITTED JACOBIAN: with a tight Newton budget and a
// root z≈0.682 (where ∂R/∂z≈2.4 ≫ 1), a wrong derivative oscillates and the
// converged residual is NOT ~0 — unlike the linear case where any jacobian
// reaches the root. We drive c·tr(ε)=1 (strain increment 0.5 on one component).
TEST(NumSimMaterialEndToEnd, NonlinearResidualValidatesEmittedJacobian) {
  ctx_type ctx;
  param_type p;

  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.5}); // tr(ε) = 0.5 after one update
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

  // Tight iteration budget: the correct jacobian (1+3z²) converges in ~6 Newton
  // steps; a wrong constant jacobian would not reach tol here.
  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-13});
  p.insert<int>("max_iter", 12);
  ctx.create<numsim::materials::local_newton<policy>>(p);

  p.clear();
  const T c = T{2.0};
  p.insert<std::string>("name", "ReturnMapCubic");
  p.insert<T>("c", c);
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<ReturnMapCubic>(p);

  ctx.finalize();
  ctx.update();
  ctx.commit();

  const auto eps = read_tensor(ctx, "stepper", "strain");
  const T tr = eps(0, 0) + eps(1, 1) + eps(2, 2);
  const T z = ctx.get<T>("ReturnMapCubic", "z");
  const auto sig = read_tensor(ctx, "ReturnMapCubic", "stress");

  // The converged state must satisfy R(z,ε)=0: z + z³ = c·tr(ε). A wrong
  // emitted ∂R/∂z fails to converge within the budget, so this residual ≠ 0.
  const T residual = z + z * z * z - c * tr;
  EXPECT_NEAR(residual, T{0}, 1e-9) << "z=" << z << " (∂R/∂z must be 1+3z²)";
  // Sanity: the root of z+z³=1 is ≈ 0.6823278.
  EXPECT_NEAR(z, T{0.6823278038280193}, 1e-6);
  EXPECT_NEAR(sig(0, 0), z * eps(0, 0), 1e-10); // σ = z·ε

  // Phase 2b: the tangent on the NONLINEAR residual VALIDATES THE DIVISION by
  // ∂R/∂z. Here ∂R/∂z = 1+3z² ≠ 1, so dz/dε = c·I/(1+3z²) and the coupling term
  // C_{0011} = ε₀₀·c/(1+3z²). If the emitter dropped the /∂R/∂z factor (which the
  // LINEAR ReturnMap's ∂R/∂z≡1 cannot detect), C_{0011} would be ε₀₀·c instead —
  // off by the ~2.4× jacobian here. This is the load-bearing division check.
  using tensor4 = tmech::tensor<T, 3, 4>;
  auto* cp = dynamic_cast<
      numsim_core::property<tensor4, numsim::materials::property_traits>*>(
      ctx.find_property("ReturnMapCubic", "dstress_dstrain"));
  ASSERT_NE(cp, nullptr);
  const auto C = cp->get();
  const T dRdz = T{1} + T{3} * z * z; // = ∂R/∂z at the converged z
  EXPECT_GT(dRdz, T{2}) << "must be ≫1 so the division is observable";
  EXPECT_NEAR(C(0, 0, 1, 1), c * eps(0, 0) / dRdz, 1e-9);
  // Contrast: without the division it would be c·ε₀₀ — assert we are NOT that.
  EXPECT_GT(std::abs(C(0, 0, 1, 1) - c * eps(0, 0)), 1e-3)
      << "tangent must divide by ∂R/∂z, not omit it";
}

// ── Phase C golden (#90): J2 radial-return consistent tangent ────────────────
// A REAL, validated plasticity model driven end-to-end through the real solver.
// σ = s_trial − 2G·Δγ·n with s_trial = 2G·dev(ε), Δγ from R = ‖s_trial‖ − 2G·Δγ
// − σ_y − H·Δγ = 0 (plastic branch). Two independent checks:
//   (1) PHYSICS: the updated stress sits on the hardened yield surface,
//       ‖dev(σ)‖ = σ_y + H·Δγ (the return-map consistency condition);
//   (2) TANGENT: the emitted consistent tangent dσ/dε — which carries the full
//       flow-direction structure (P_dev, n⊗n, geometric softening ∝ 1/‖s_trial‖)
//       — FD-matches numerical differences through the real re-solve.
// Loading is monotonic so the increment Δγ stays ≥ 0 (the emitted clamp
// never activates) and the state stays on the plastic branch.
TEST(NumSimMaterialEndToEnd, J2RadialReturnTangentMatchesNumericalDiff) {
  ctx_type ctx;
  param_type p;

  const T G = T{80.0}, sy = T{1.0}, H = T{10.0};

  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.02}); // monotonic uniaxial-ish loading
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-13});
  p.insert<int>("max_iter", 50);
  ctx.create<numsim::materials::local_newton<policy>>(p);

  p.clear();
  p.insert<std::string>("name", "J2Return");
  p.insert<T>("G", G);
  p.insert<T>("sy", sy);
  p.insert<T>("H", H);
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<J2Return>(p);


  ctx.finalize();

  T max_rel = 0;
  for (int i = 0; i < 8; ++i) {
    ctx.update();

    [[maybe_unused]] const auto eps = read_tensor(ctx, "stepper", "strain");
    const T dgamma = ctx.get<T>("J2Return", "dgamma");
    const auto sig = read_tensor(ctx, "J2Return", "stress");

    // Must be on the plastic branch (Δγ > 0) for this golden to be meaningful.
    ASSERT_GT(dgamma, T{0}) << "step " << i << ": expected plastic loading";

    // (1) PHYSICS — the returned stress is on the hardened yield surface:
    //     ‖dev(σ)‖ = σ_y + H·Δγ.
    auto dev_sig = sig - (sig(0, 0) + sig(1, 1) + sig(2, 2)) / T{3} *
                             tmech::eye<T, 3, 2>();
    const T dev_sig_norm = std::sqrt(tmech::dcontract(dev_sig, dev_sig));
    EXPECT_NEAR(dev_sig_norm, sy + H * dgamma, 1e-9)
        << "step " << i << ": stress must lie on the yield surface";

    // (2) TANGENT — the emitted dσ/dε FD-matches through the real re-solve.
    max_rel = std::max(max_rel, tangent_rel_error(ctx, "J2Return"));
    ctx.commit();
  }
  EXPECT_LT(max_rel, 1e-6) << "J2 consistent tangent disagrees with numerical diff";
}

// #108 plastic front-end: the DERIVED J2 return map (add_j2_radial_return —
// author writes only the yield f = ‖dev σ‖ − (σy + H·Δγ), the helper derives
// n = ∂f/∂σ, the consistency residual, the stress update and the tangent) must
// reproduce the hand-written `J2Return` golden step-for-step through the real
// local_newton solver, and its consistent tangent must independently FD-match.
TEST(NumSimMaterialEndToEnd, J2DerivedFromYieldReproducesHandWrittenGolden) {
  struct Step { T dgamma; tensor2 stress; T tangent_rel; T eps00; };
  const T G = T{80.0}, sy = T{1.0}, H = T{10.0};

  auto run = [&]<class Material>(const char* mat_name) -> std::vector<Step> {
    ctx_type ctx;
    param_type p;
    p.insert<std::string>("name", "stepper");
    p.insert<T>("increment", T{0.02}); // monotonic uniaxial-ish loading
    p.insert<std::vector<std::size_t>>("indices", {0, 0});
    ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

    p.clear();
    p.insert<std::string>("name", "solver");
    p.insert<T>("tolerance", T{1e-13});
    p.insert<int>("max_iter", 50);
    ctx.create<numsim::materials::local_newton<policy>>(p);

    p.clear();
    p.insert<std::string>("name", mat_name);
    p.insert<T>("G", G);
    p.insert<T>("sy", sy);
    p.insert<T>("H", H);
    p.insert<std::string>("solver_source", "solver");
    p.insert<std::string>("strain_source", "stepper");
    ctx.create<Material>(p);


    ctx.finalize();

    std::vector<Step> trace;
    for (int i = 0; i < 8; ++i) {
      ctx.update();
      trace.push_back({ctx.get<T>(mat_name, "dgamma"),
                       read_tensor(ctx, mat_name, "stress"),
                       tangent_rel_error(ctx, mat_name),
                       read_tensor(ctx, "stepper", "strain")(0, 0)});
      ctx.commit();
    }
    return trace;
  };

  const auto hand = run.template operator()<J2Return>("J2Return");
  const auto derived =
      run.template operator()<J2ReturnDerived>("J2ReturnDerived");

  // Independent closed-form oracle (not either generated path). Uniaxial-strain
  // loading ε = diag(ε₀₀,0,0) ⇒ ‖dev ε‖ = ε₀₀·√(2/3), so the trial equivalent
  // stress is q_trial = 2G·ε₀₀·√(2/3). Linear-hardening radial return gives the
  // consistency solution Δγ = (q_trial − σy)/(2G + H) directly. This pins the
  // PHYSICS, catching a reduction that is self-consistent (F-D passes) but wrong.
  auto dgamma_oracle = [&](T eps00) {
    const T q_trial = T{2} * G * eps00 * std::sqrt(T{2} / T{3});
    return (q_trial - sy) / (T{2} * G + H);
  };

  ASSERT_EQ(hand.size(), derived.size());
  for (std::size_t i = 0; i < hand.size(); ++i) {
    ASSERT_GT(derived[i].dgamma, T{0})
        << "step " << i << ": expected plastic loading";
    // (1) derived Δγ matches the independent closed-form oracle (soundness, not
    // just agreement with the sibling generated path).
    EXPECT_NEAR(derived[i].dgamma, dgamma_oracle(derived[i].eps00), 1e-10)
        << "step " << i << ": derived Δγ disagrees with the closed-form J2 oracle";
    // (2) plastic multiplier identical to the hand-written golden
    EXPECT_NEAR(derived[i].dgamma, hand[i].dgamma, 1e-12)
        << "step " << i << ": derived Δγ must match the hand-written golden";
    // (3) return-mapped stress identical, component-wise
    const tensor2 d = derived[i].stress - hand[i].stress;
    EXPECT_LT(std::sqrt(tmech::dcontract(d, d)), 1e-10)
        << "step " << i << ": derived stress must match the hand-written golden";
    // (4) returned stress lies on the hardened yield surface ‖dev σ‖ = σy+H·Δγ
    // (independent physics check on the stress, not just Δγ).
    const tensor2 ds = derived[i].stress -
                       (derived[i].stress(0, 0) + derived[i].stress(1, 1) +
                        derived[i].stress(2, 2)) / T{3} * tmech::eye<T, 3, 2>();
    EXPECT_NEAR(std::sqrt(tmech::dcontract(ds, ds)), sy + H * derived[i].dgamma,
                1e-9)
        << "step " << i << ": derived stress must lie on the yield surface";
    // (5) derived consistent tangent FD-matches through the real re-solve
    EXPECT_LT(derived[i].tangent_rel, 1e-6)
        << "step " << i << ": derived consistent tangent disagrees with FD";
  }
}

// Strain producer that increments a component AND its transpose partner, so an
// off-diagonal path stays a valid SYMMETRIC strain (tensor_component_stepper only
// touches (i,j), which for i != j yields a non-symmetric tensor that the symmetric
// strain role does not model).
template <typename Traits>
class symmetric_component_stepper
    : public numsim::materials::material_base<symmetric_component_stepper<Traits>,
                                              Traits> {
public:
  using base = numsim::materials::material_base<symmetric_component_stepper<Traits>,
                                                Traits>;
  using value_type = typename base::value_type;
  using input_parameter_controller = typename base::input_parameter_controller;
  using tensor = tmech::tensor<value_type, base::Dim, 2>;
  using indices = std::vector<std::size_t>;

  template <typename... Args>
  explicit symmetric_component_stepper(Args &&...args)
      : base(std::forward<Args>(args)...),
        m_tensor(base::template add_output<tensor>("strain")),
        m_inc(base::template get_parameter<value_type>("increment")),
        m_indices(base::template get_parameter<indices>("indices")) {
    // adds to its last value
    base::add_callback(&symmetric_component_stepper::update, m_tensor)
        .reads()
        .stateful();
  }

  static input_parameter_controller parameters() {
    input_parameter_controller para{base::parameters()};
    para.template insert<value_type>("increment")
        .template add<numsim_core::is_required>();
    para.template insert<indices>("indices")
        .template add<numsim_core::is_required>();
    return para;
  }

  void update() {
    m_tensor(m_indices[0], m_indices[1]) += m_inc;
    if (m_indices[0] != m_indices[1])
      m_tensor(m_indices[1], m_indices[0]) += m_inc;
  }

private:
  tensor &m_tensor;
  const value_type &m_inc;
  const indices &m_indices;
};

// ── Clamped-root (elastic) steps: consistent tangent of Mode-B residual materials ──
//
// compute() clamps the solved increment to >= 0 when the UNCLAMPED root is negative
// (trial state inside the yield surface). The
// state then does not react to ε, so dz/dε = 0 and the consistent tangent must be
// the explicit ∂σ/∂ε only; the implicit coupling term is valid only where R = 0 at
// the accepted increment. These tests drive real solves through elastic steps, the
// elastic->plastic transition and a legitimate root at 0, each against the
// finite-difference tangent_rel_error.
struct J2Step { T dgamma; tensor2 stress; tensor2 strain; T tangent_rel; };

template <class Material>
std::vector<J2Step> run_j2_path(const char* mat_name,
                                std::vector<std::size_t> indices, T increment,
                                int nsteps) {
  ctx_type ctx;
  param_type p;
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", increment);
  p.insert<std::vector<std::size_t>>("indices", indices);
  ctx.create<symmetric_component_stepper<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-13});
  p.insert<int>("max_iter", 50);
  ctx.create<numsim::materials::local_newton<policy>>(p);
  p.clear();
  p.insert<std::string>("name", mat_name);
  p.insert<T>("G", T{80.0});
  p.insert<T>("sy", T{1.0});
  p.insert<T>("H", T{10.0});
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<Material>(p);
  ctx.finalize();
  std::vector<J2Step> trace;
  for (int i = 0; i < nsteps; ++i) {
    ctx.update();
    trace.push_back({ctx.get<T>(mat_name, "dgamma"),
                     read_tensor(ctx, mat_name, "stress"),
                     read_tensor(ctx, "stepper", "strain"),
                     tangent_rel_error(ctx, mat_name)});
    ctx.commit();
  }
  return trace;
}

// Elastic step (strain 1e-3: ‖s_trial‖ = 0.1 < σy = 1): stress is the elastic
// 2G·dev(ε) and the tangent must be the elastic one (FD-consistent), for BOTH the
// derived and the hand-written J2 return map.
TEST(NumSimMaterialEndToEnd, J2ElasticStepTangentMatchesNumericalDiff) {
  auto check = [&](auto const& trace, const char* name) {
    ASSERT_EQ(trace.size(), 1u);
    const auto& s = trace[0];
    EXPECT_NEAR(s.dgamma, T{0}, 1e-14) << name;
    const T tr = s.strain(0, 0) + s.strain(1, 1) + s.strain(2, 2);
    const tensor2 el = T{2} * T{80.0} *
                       (s.strain - tr / T{3} * tmech::eye<T, 3, 2>());
    const tensor2 d = s.stress - el;
    EXPECT_LT(std::sqrt(tmech::dcontract(d, d)), 1e-12)
        << name << ": elastic step must return the elastic stress";
    EXPECT_LT(s.tangent_rel, 1e-6)
        << name << ": elastic-step tangent must equal the elastic tangent (FD)";
  };
  check(run_j2_path<J2ReturnDerived>("J2ReturnDerived", {0, 0}, T{0.001}, 1),
        "J2ReturnDerived");
  check(run_j2_path<J2Return>("J2Return", {0, 0}, T{0.001}, 1), "J2Return");
}

// One callback fills every output: pulling the TANGENT alone must solve and fill the
// stress and the state too.
TEST(NumSimMaterialEndToEnd, PullingOnlyTheTangentDrivesTheSolve) {
  ctx_type ctx;
  param_type p;
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.02});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<symmetric_component_stepper<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "solver");
  ctx.create<numsim::materials::local_newton<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "J2Return");
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<J2Return>(p);
  ctx.finalize();
  ctx.update_property("J2Return", "dstress_dstrain");
  EXPECT_GT(ctx.get<T>("J2Return", "dgamma"), T{0});
  EXPECT_GT(read_tensor(ctx, "J2Return", "stress")(0, 0), T{0});
}

// A Newton that runs out of iterations must throw, not feed a non-root into the graph.
TEST(NumSimMaterialEndToEnd, NonConvergedSolveThrows) {
  ctx_type ctx;
  param_type p;
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.5});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<symmetric_component_stepper<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<int>("max_iter", 1); // R = z + z³ − c·tr(ε) needs several
  ctx.create<numsim::materials::local_newton<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "ReturnMapCubic");
  p.insert<T>("c", T{2.0});
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<ReturnMapCubic>(p);
  ctx.finalize();
  EXPECT_THROW(ctx.update(), std::runtime_error);
}

// Elastic steps, then the first plastic step after them (the clamp releases): the
// tangent must stay FD-consistent on every step, and the plastic steps must still
// match the closed-form oracle.
TEST(NumSimMaterialEndToEnd, J2TangentConsistentAcrossElasticToPlasticTransition) {
  const T G = T{80.0}, sy = T{1.0}, H = T{10.0};
  auto check = [&](auto const& trace, const char* name) {
    int plastic = 0, elastic = 0;
    for (std::size_t i = 0; i < trace.size(); ++i) {
      const T q = T{2} * G * trace[i].strain(0, 0) * std::sqrt(T{2} / T{3});
      const T expect = std::max(T{0}, (q - sy) / (T{2} * G + H));
      EXPECT_NEAR(trace[i].dgamma, expect, 1e-10) << name << " step " << i;
      EXPECT_LT(trace[i].tangent_rel, 1e-6) << name << " step " << i;
      (expect > T{0} ? plastic : elastic)++;
    }
    EXPECT_GE(elastic, 2) << name << ": path must contain elastic steps";
    EXPECT_GE(plastic, 2) << name << ": path must contain plastic steps";
  };
  check(run_j2_path<J2ReturnDerived>("J2ReturnDerived", {0, 0}, T{0.002}, 8),
        "J2ReturnDerived");
  check(run_j2_path<J2Return>("J2Return", {0, 0}, T{0.002}, 8), "J2Return");
}

// Shear-containing path (symmetric component pair (0,1)/(1,0)): derived vs hand-written golden,
// closed-form oracle (‖dev ε‖ = √2·ε₀₁ for the symmetric shear) and FD tangent, elastic then plastic.
TEST(NumSimMaterialEndToEnd, J2DerivedShearPathMatchesGoldenAndOracle) {
  const T G = T{80.0}, sy = T{1.0}, H = T{10.0};
  const auto hand = run_j2_path<J2Return>("J2Return", {0, 1}, T{0.004}, 8);
  const auto derived =
      run_j2_path<J2ReturnDerived>("J2ReturnDerived", {0, 1}, T{0.004}, 8);
  ASSERT_EQ(hand.size(), derived.size());
  int plastic = 0;
  for (std::size_t i = 0; i < hand.size(); ++i) {
    const T q = T{2} * G * derived[i].strain(0, 1) * std::sqrt(T{2});
    const T expect = std::max(T{0}, (q - sy) / (T{2} * G + H));
    plastic += expect > T{0} ? 1 : 0;
    EXPECT_NEAR(derived[i].dgamma, expect, 1e-10) << "step " << i;
    EXPECT_NEAR(derived[i].dgamma, hand[i].dgamma, 1e-12) << "step " << i;
    const tensor2 d = derived[i].stress - hand[i].stress;
    EXPECT_LT(std::sqrt(tmech::dcontract(d, d)), 1e-10) << "step " << i;
    EXPECT_LT(derived[i].tangent_rel, 1e-6) << "step " << i;
    EXPECT_LT(hand[i].tangent_rel, 1e-6) << "step " << i;
  }
  EXPECT_GE(plastic, 2);
}

// Legitimate root at ZERO must KEEP the coupling term: R = z − c·tr(ε) with a pure
// shear strain has tr(ε) = 0, so the solve returns z = 0 as a true root (not a
// clamp), and dσ/dε = z·I + ε ⊗ c·I still has the non-zero off-block c·ε₀₁.
// Keying the gate on "increment == 0" would wrongly drop it.
TEST(NumSimMaterialEndToEnd, ResidualReturnMapRootAtZeroKeepsCouplingTerm) {
  ctx_type ctx;
  param_type p;
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.02});
  p.insert<std::vector<std::size_t>>("indices", {0, 1});
  ctx.create<symmetric_component_stepper<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-12});
  p.insert<int>("max_iter", 50);
  ctx.create<numsim::materials::local_newton<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "ReturnMap");
  p.insert<T>("c", T{2.0});
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<ReturnMap>(p);
  ctx.finalize();
  ctx.update();
  EXPECT_NEAR(ctx.get<T>("ReturnMap", "z"), T{0}, 1e-14); // genuine root at 0
  const auto eps = read_tensor(ctx, "stepper", "strain");
  using tensor4 = tmech::tensor<T, 3, 4>;
  auto* cp = dynamic_cast<
      numsim_core::property<tensor4, numsim::materials::property_traits>*>(
      ctx.find_property("ReturnMap", "dstress_dstrain"));
  ASSERT_NE(cp, nullptr);
  const auto C = cp->get();
  // Off-block coupling: C_{01,kk} = c·ε₀₁ for k = 0,1,2.
  for (std::size_t k = 0; k < 3; ++k)
    EXPECT_NEAR(C(0, 1, k, k), T{2.0} * eps(0, 1), 1e-12) << "k=" << k;
}

// Same J2 golden with NONLINEAR isotropic hardening. Now σ_y(Δγ) is nonlinear, so
// ∂R/∂Δγ is Δγ-dependent — the emitted jacobian AND the dΔγ/dε = −∂R/∂ε/∂R/∂Δγ
// division in the tangent both exercise tenscas::diff of the hardening law (exp / pow).
// The FD check would fail if either were wrong. Params are gentle so the
// Newton stays well-conditioned on the plastic branch.
static void run_nonlinear_j2_golden(
    const char* mat, param_type mat_params,
    const std::function<T(T)>& sy_of_dgamma) {
  ctx_type ctx;
  param_type p;
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.02});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);

  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-13});
  p.insert<int>("max_iter", 100);
  ctx.create<numsim::materials::local_newton<policy>>(p);

  mat_params.insert<std::string>("name", mat);
  mat_params.insert<std::string>("solver_source", "solver");
  mat_params.insert<std::string>("strain_source", "stepper");
  if (std::string(mat) == "J2Voce")
    ctx.create<J2Voce>(mat_params);
  else
    ctx.create<J2Swift>(mat_params);

  ctx.finalize();

  T max_rel = 0;
  for (int i = 0; i < 8; ++i) {
    ctx.update();
    const T dgamma = ctx.get<T>(mat, "dgamma");
    const auto sig = read_tensor(ctx, mat, "stress");
    ASSERT_GT(dgamma, T{0}) << mat << " step " << i << ": expected plastic loading";
    // PHYSICS: ‖dev(σ)‖ = σ_y(Δγ) (nonlinear hardened yield surface).
    auto dev_sig = sig - (sig(0, 0) + sig(1, 1) + sig(2, 2)) / T{3} *
                             tmech::eye<T, 3, 2>();
    const T dev_sig_norm = std::sqrt(tmech::dcontract(dev_sig, dev_sig));
    EXPECT_NEAR(dev_sig_norm, sy_of_dgamma(dgamma), 1e-9)
        << mat << " step " << i << ": stress off the nonlinear yield surface";
    // TANGENT: FD-match through the real re-solve.
    max_rel = std::max(max_rel, tangent_rel_error(ctx, mat));
    ctx.commit();
  }
  EXPECT_LT(max_rel, 1e-6) << mat << " nonlinear-hardening tangent disagrees with FD";
}

TEST(NumSimMaterialEndToEnd, J2VoceHardeningTangentMatchesNumericalDiff) {
  param_type p;
  const T sy0 = T{1.0}, Q = T{0.8}, b = T{25.0};
  p.insert<T>("G", T{80.0});
  p.insert<T>("sy0", sy0);
  p.insert<T>("Q", Q);
  p.insert<T>("b", b);
  run_nonlinear_j2_golden("J2Voce", p, [=](T dg) {
    return sy0 + Q * (T{1} - std::exp(-b * dg)); // Voce
  });
}

TEST(NumSimMaterialEndToEnd, J2SwiftHardeningTangentMatchesNumericalDiff) {
  param_type p;
  const T C = T{2.0}, e0 = T{0.05}, k = T{0.3};
  p.insert<T>("G", T{80.0});
  p.insert<T>("C", C);
  p.insert<T>("e0", e0);
  p.insert<T>("k", k);
  run_nonlinear_j2_golden("J2Swift", p, [=](T dg) {
    return C * std::pow(e0 + dg, k); // Swift power law
  });
}

// ── #92 golden: PATH-DEPENDENT J2 (tensor εᵖ history) ────────────────────────
// The property that single-increment plasticity CANNOT show: plastic strain
// accumulates under load and is RETAINED on unload (residual plastic strain),
// and unloading is elastic. εᵖ is carried across steps as tensor history.
namespace {
void set_strain00(ctx_type& ctx, tensor2& eps,
                  const std::unordered_set<const numsim::materials::property_base*>& excl,
                  T e) {
  tensor2 E{}; E(0, 0) = e; eps = E;
  ctx.update_property("J2", "stress", excl);
}
} // namespace

TEST(NumSimMaterialEndToEnd, J2PathDependentRetainsPlasticStrainOnUnload) {
  ctx_type ctx;
  param_type p;
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0});
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);
  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-13});
  p.insert<int>("max_iter", 50);
  ctx.create<numsim::materials::local_newton<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "J2");
  p.insert<T>("G", T{80}); p.insert<T>("sy", T{1.0}); p.insert<T>("H", T{10.0});
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<J2PathDep>(p);
  ctx.finalize();

  auto& eps = ctx.get_mutable<tensor2>("stepper", "strain");
  auto* ep = ctx.find_property("stepper", "strain");
  const std::unordered_set<const numsim::materials::property_base*> excl{ep};

  // Load well into the plastic regime, committing each step so εᵖ accumulates.
  T peak_epsp = 0;
  for (T e : {T{0.006}, T{0.010}, T{0.015}, T{0.020}}) {
    set_strain00(ctx, eps, excl, e);
    ctx.commit();
    peak_epsp = ctx.get<tensor2>("J2", "eps_p")(0, 0);
  }
  ASSERT_GT(peak_epsp, T{1e-3}) << "should have accumulated plastic strain";
  const auto peak_epsp_tensor = ctx.get<tensor2>("J2", "eps_p");
  const T peak_alpha = ctx.get<T>("J2", "alpha");
  const T peak_sig = read_tensor(ctx, "J2", "stress")(0, 0);

  // Unload elastically to a lower strain (still above the reverse-yield point).
  set_strain00(ctx, eps, excl, T{0.010});
  ctx.commit();
  const T unl_epsp = ctx.get<tensor2>("J2", "eps_p")(0, 0);
  const T unl_sig = read_tensor(ctx, "J2", "stress")(0, 0);

  EXPECT_NEAR(ctx.get<T>("J2", "alpha"), peak_alpha, 1e-12);
  const auto unloaded_epsp = ctx.get<tensor2>("J2", "eps_p");
  for (std::size_t k = 0; k < unloaded_epsp.size(); ++k)
    EXPECT_NEAR(unloaded_epsp.raw_data()[k], peak_epsp_tensor.raw_data()[k], 1e-12);
  EXPECT_LT(tangent_rel_error(ctx, "J2"), 1e-6);

  // εᵖ is RETAINED (elastic unloading — no plastic flow), stress drops.
  EXPECT_NEAR(unl_epsp, peak_epsp, 1e-12)
      << "plastic strain must be retained on elastic unloading";
  EXPECT_LT(unl_sig, peak_sig) << "stress must decrease on unload";
  // Exact deviatoric elastic unload slope: Δσ00 = 2G·(2/3)·Δε00.
  EXPECT_NEAR(peak_sig - unl_sig, T{160} * T{2} / T{3} * T{0.010}, 1e-12);
}

// FD-verify the consistent tangent of the path-dependent material — the FD
// samples must revert BOTH histories (α AND εᵖ) so each perturbation is taken at
// fixed history, matching the analytical tangent (which holds εᵖ_old fixed).
// Mixed axial/shear loading changes the flow direction while staying plastic;
// the unload test above checks the elastic branch at nonzero committed history.
TEST(NumSimMaterialEndToEnd, J2PathDependentTangentMatchesNumericalDiff) {
  ctx_type ctx;
  param_type p;
  p.insert<std::string>("name", "stepper");
  p.insert<T>("increment", T{0.01}); // ε_yield ≈ 0.0077 → every step is plastic
  p.insert<std::vector<std::size_t>>("indices", {0, 0});
  ctx.create<numsim::materials::tensor_component_stepper<2, policy>>(p);
  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<T>("tolerance", T{1e-13});
  p.insert<int>("max_iter", 60);
  ctx.create<numsim::materials::local_newton<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "J2");
  p.insert<T>("G", T{80}); p.insert<T>("sy", T{1.0}); p.insert<T>("H", T{10.0});
  p.insert<std::string>("solver_source", "solver");
  p.insert<std::string>("strain_source", "stepper");
  ctx.create<J2PathDep>(p);
  ctx.finalize();

  auto* alpha_history = dynamic_cast<
      numsim_core::history_property<T, numsim::materials::property_traits>*>(
      ctx.find_property("J2", "alpha"));
  auto* epsp_history = dynamic_cast<
      numsim_core::history_property<tensor2, numsim::materials::property_traits>*>(
      ctx.find_property("J2", "eps_p"));
  ASSERT_NE(alpha_history, nullptr);
  ASSERT_NE(epsp_history, nullptr);
  auto& strain = ctx.get_mutable<tensor2>("stepper", "strain");
  const std::unordered_set<const numsim::materials::property_base*> exclude{
      ctx.find_property("stepper", "strain")};
  T max_rel = 0;
  for (int i = 0; i < 6; ++i) {
    SCOPED_TRACE(i);
    const T old_alpha = alpha_history->old_value();
    const tensor2 old_epsp = epsp_history->old_value();
    // Rotate the trial flow direction after the initial axial plastic step.
    strain = tensor2{};
    strain(0, 0) = T{0.01} * T(i + 1);
    strain(0, 1) = strain(1, 0) = T{0.003} * T(i * i);
    ctx.update_property("J2", "stress", exclude);
    const T alpha = ctx.get<T>("J2", "alpha");
    const tensor2 epsp = ctx.get<tensor2>("J2", "eps_p");
    ASSERT_GT(alpha, old_alpha) << "expected active return";
    const auto stress = read_tensor(ctx, "J2", "stress");
    T stress_norm_squared = 0;
    for (std::size_t k = 0; k < stress.size(); ++k)
      stress_norm_squared += stress.raw_data()[k] * stress.raw_data()[k];
    EXPECT_NEAR(std::sqrt(stress_norm_squared), T{1} + T{10} * alpha, 1e-11);
    if (i > 0) { EXPECT_GT(epsp(0, 1), old_epsp(0, 1)); }
    max_rel = std::max(max_rel, tangent_rel_error(ctx, "J2"));

    // Trial solves and FD perturbations must leave BOTH committed histories intact.
    EXPECT_EQ(alpha_history->old_value(), old_alpha);
    EXPECT_NEAR(alpha_history->new_value(), alpha, 1e-12);
    for (std::size_t k = 0; k < old_epsp.size(); ++k) {
      EXPECT_EQ(epsp_history->old_value().raw_data()[k], old_epsp.raw_data()[k]);
      EXPECT_NEAR(epsp_history->new_value().raw_data()[k], epsp.raw_data()[k], 1e-12);
    }
    ctx.revert();
    EXPECT_EQ(alpha_history->new_value(), old_alpha);
    for (std::size_t k = 0; k < old_epsp.size(); ++k)
      EXPECT_EQ(epsp_history->new_value().raw_data()[k], old_epsp.raw_data()[k]);
    ctx.update_property("J2", "stress", exclude);
    ctx.commit();
    EXPECT_NEAR(alpha_history->old_value(), alpha, 1e-12);
    for (std::size_t k = 0; k < epsp.size(); ++k)
      EXPECT_NEAR(epsp_history->old_value().raw_data()[k], epsp.raw_data()[k], 1e-12);
  }
  EXPECT_LT(max_rel, 1e-6) << "path-dependent J2 tangent disagrees with FD";
}

#endif // NCG_TENSOR_E2E

} // namespace
