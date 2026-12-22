// End-to-end gate for the material-law front-end, driver half.
//
// matlaw_NeoHooke.h, matlaw_MooneyRivlin.h and matlaw_Yeoh.h are generated
// from examples/matlaw/*.matlaw; NeoHookeRecipe.h is the same Neo-Hooke
// energy as a C++ recipe. Compiled against the real numsim-materials headers,
// checked:
//   * Neo-Hooke from text against the C++ recipe and against numsim-materials'
//     hand-written neo_hooke (same energy with K = lambda + 2 mu / 3, G = mu),
//     stress and tangent, at random admissible F, relative 1e-10;
//   * for each law the tangent against central differences of the stress and
//     the stress against central differences of the energy in closed form;
//   * matlaw_AllFunctions.h (every function of the format inside a power or a
//     product) and matlaw_double.h (names that are keywords and macros): they
//     compile, and their tangents match differences.
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tmech/tmech.h>

#include "numsim-materials/core/material_base.h"
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/core/partial_check.h"
#include "numsim-materials/materials/deformation_gradient_kinematics.h"
#include "numsim-materials/materials/neo_hooke.h"

#include "matlaw_AllFunctions.h"
#include "matlaw_MooneyRivlin.h"
#include "matlaw_NeoHooke.h"
#include "NeoHookeRecipe.h"
#include "ScalarRates.h"
#include "matlaw_Yeoh.h"
#include "matlaw_double.h"

#include <gtest/gtest.h>

namespace {

namespace nm = numsim::materials;
using policy = nm::material_policy_default;
using T = policy::value_type;
using ctx_type = nm::material_context<policy>;
using param_type = policy::ParameterHandler;
using tensor2 = tmech::tensor<T, 3, 2>;
using tensor4 = tmech::tensor<T, 3, 4>;

// Publishes the deformation gradient, set by the test through get_mutable.
template <typename Traits>
class source : public nm::material_base<source<Traits>, Traits> {
public:
  using base = nm::material_base<source<Traits>, Traits>;
  using input_parameter_controller = typename base::input_parameter_controller;
  using tensor = tmech::tensor<typename base::value_type, base::Dim, 2>;

  template <typename... Args>
  explicit source(Args &&...args)
      : base(std::forward<Args>(args)...),
        m_value(base::template add_output<tensor>("deformation_gradient")) {
    base::unsymmetric_output(m_value);
  }

  static input_parameter_controller parameters() {
    return input_parameter_controller{base::parameters()};
  }

private:
  tensor &m_value;
};

// A graph with the producer "src" and one material named "law".
struct graph {
  ctx_type ctx;

  graph() {
    param_type p;
    p.insert<std::string>("name", "src");
    ctx.create<source<policy>>(p);
  }

  // Parameters are left at the defaults written in the law.
  template <template <typename> class Material> void add_generated(param_type p = param_type{}) {
    p.insert<std::string>("name", "law");
    p.insert<std::string>("deformation_gradient_source", "src");
    ctx.create<Material<policy>>(p);
    ctx.finalize();
  }

  void evaluate(const tensor2 &F) {
    ctx.get_mutable<tensor2>("src", "deformation_gradient") = F;
    ctx.revert();
    const std::unordered_set<const nm::property_base *> exclude{
        ctx.find_property("src", "deformation_gradient")};
    ctx.update_property("law", "stress", exclude);
    ctx.update_property("law", "tangent", exclude);
  }
  T energy() { return ctx.get<T>("law", "strain_energy"); }
  tensor2 stress() { return ctx.get<tensor2>("law", "stress"); }
  tensor4 tangent() { return ctx.get<tensor4>("law", "tangent"); }
};

template <typename Tensor> T relative_error(const Tensor &a, const Tensor &b) {
  T d = 0, n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d += (a.raw_data()[i] - b.raw_data()[i]) * (a.raw_data()[i] - b.raw_data()[i]);
    n += b.raw_data()[i] * b.raw_data()[i];
  }
  return std::sqrt(d / n);
}

// Deformation gradients with det F > 0.3, the same sequence in every run.
std::vector<tensor2> admissible_gradients(std::size_t count) {
  std::mt19937 gen(172);
  std::uniform_real_distribution<T> dist(-0.25, 0.25);
  std::vector<tensor2> out;
  while (out.size() < count) {
    tensor2 F;
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j)
        F(i, j) = (i == j ? T{1} : T{0}) + dist(gen);
    if (tmech::det(F) > 0.3) out.push_back(F);
  }
  return out;
}

void check_graph_derivative(graph &g) {
  const auto &derivative =
      g.ctx.derivative<tensor4>("law", "stress", "src", "deformation_gradient");
  g.ctx.update();
  EXPECT_LT(relative_error(derivative, g.tangent()), 1e-12);
  for (const auto &mismatch : nm::check_partials(g.ctx, "law"))
    ADD_FAILURE() << mismatch;
}

tensor4 numerical_tangent(graph &g, const tensor2 &F, T h) {
  tensor4 A;
  for (std::size_t k = 0; k < 3; ++k) {
    for (std::size_t l = 0; l < 3; ++l) {
      tensor2 Fp = F, Fm = F;
      Fp(k, l) += h;
      Fm(k, l) -= h;
      g.evaluate(Fp);
      const tensor2 sp = g.stress();
      g.evaluate(Fm);
      const tensor2 sm = g.stress();
      for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
          A(i, j, k, l) = (sp(i, j) - sm(i, j)) / (2 * h);
    }
  }
  return A;
}

tensor2 numerical_stress(const std::function<T(const tensor2 &)> &energy,
                         const tensor2 &F, T h) {
  tensor2 P;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      tensor2 Fp = F, Fm = F;
      Fp(i, j) += h;
      Fm(i, j) -= h;
      P(i, j) = (energy(Fp) - energy(Fm)) / (2 * h);
    }
  }
  return P;
}

struct invariants {
  T I1, I2, J;
};

invariants invariants_of(const tensor2 &F) {
  const tensor2 C = tmech::trans(F) * F;
  const T I1 = tmech::trace(C);
  return {I1, (I1 * I1 - tmech::dcontract(C, C)) / 2, tmech::det(F)};
}

// The energies of examples/matlaw at the default parameters, in closed form.
T neo_hooke_energy(const tensor2 &F) {
  constexpr T mu = 4, lambda = 7.5;
  const auto [I1, I2, J] = invariants_of(F);
  return mu / 2 * (I1 - 3) - mu * std::log(J) +
         lambda / 2 * std::log(J) * std::log(J);
}

T mooney_rivlin_energy(const tensor2 &F) {
  constexpr T c10 = 0.4, c01 = 0.1, kappa = 50;
  const auto [I1, I2, J] = invariants_of(F);
  const T I1bar = std::pow(J, -2.0 / 3.0) * I1;
  const T I2bar = std::pow(J, -4.0 / 3.0) * I2;
  return c10 * (I1bar - 3) + c01 * (I2bar - 3) + kappa / 2 * (J - 1) * (J - 1);
}

T yeoh_energy(const tensor2 &F) {
  constexpr T c1 = 0.5, c2 = -0.05, c3 = 0.01, kappa = 100;
  const auto [I1, I2, J] = invariants_of(F);
  const T x = std::pow(J, -2.0 / 3.0) * I1 - 3;
  return c1 * x + c2 * x * x + c3 * x * x * x + kappa / 2 * (J - 1) * (J - 1);
}

// Tangent against differences of the stress, stress against differences of
// the energy.
void check_against_finite_differences(
    graph &g, const std::function<T(const tensor2 &)> &energy) {
  T worst_tangent = 0, worst_stress = 0;
  for (const tensor2 &F : admissible_gradients(5)) {
    g.evaluate(F);
    const tensor2 P = g.stress();
    const tensor4 A = g.tangent();
    check_graph_derivative(g);
    worst_tangent =
        std::max(worst_tangent, relative_error(A, numerical_tangent(g, F, 1e-6)));
    worst_stress =
        std::max(worst_stress, relative_error(P, numerical_stress(energy, F, 1e-5)));
  }
  std::cout << "  max relative deviation: tangent vs FD of stress "
            << worst_tangent << ", stress vs FD of energy " << worst_stress
            << "\n";
  EXPECT_LT(worst_tangent, 1e-7);
  EXPECT_LT(worst_stress, 1e-7);
}

TEST(MatlawEndToEnd, NeoHookeFromTextMatchesTheRecipe) {
  graph text, recipe;
  text.add_generated<nm::generated::matlaw_NeoHooke>();
  recipe.add_generated<nm::generated::NeoHookeRecipe>();
  T worst_stress = 0, worst_tangent = 0;
  for (const tensor2 &F : admissible_gradients(25)) {
    text.evaluate(F);
    recipe.evaluate(F);
    worst_stress =
        std::max(worst_stress, relative_error(text.stress(), recipe.stress()));
    worst_tangent =
        std::max(worst_tangent, relative_error(text.tangent(), recipe.tangent()));
  }
  std::cout << "  max relative deviation: stress " << worst_stress
            << ", tangent " << worst_tangent << "\n";
  EXPECT_LT(worst_stress, 1e-10);
  EXPECT_LT(worst_tangent, 1e-10);
}

TEST(MatlawEndToEnd, NeoHookeFromTextMatchesTheHandWrittenMaterial) {
  constexpr T mu = 4, lambda = 7.5;
  graph text, ref;
  text.add_generated<nm::generated::matlaw_NeoHooke>();

  param_type p;
  p.insert<std::string>("name", "kin");
  p.insert<std::string>("deformation_gradient_source", "src");
  ref.ctx.create<nm::deformation_gradient_kinematics<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "law");
  p.insert<T>("K", lambda + 2 * mu / 3);
  p.insert<T>("G", mu);
  p.insert<std::string>("deformation_gradient_source", "src");
  p.insert<std::string>("kinematics_source", "kin");
  ref.ctx.create<nm::neo_hooke<policy>>(p);
  ref.ctx.finalize();

  // Include the stress-free identity explicitly: relative stress error is
  // undefined there. Component checks also pin every first-Piola/tangent entry.
  auto gradients = admissible_gradients(25);
  gradients.insert(gradients.begin(), tensor2{tmech::eye<T, 3, 2>()});
  for (std::size_t sample = 0; sample < gradients.size(); ++sample) {
    SCOPED_TRACE(sample);
    const auto &F = gradients[sample];
    text.evaluate(F);
    ref.evaluate(F);
    EXPECT_NEAR(text.energy(), neo_hooke_energy(F), 1e-10);
    const auto P = text.stress(), reference_P = ref.stress();
    const auto A = text.tangent(), reference_A = ref.tangent();
    for (std::size_t i = 0; i < P.size(); ++i)
      EXPECT_NEAR(P.raw_data()[i], reference_P.raw_data()[i],
                  1e-10 * (1 + std::abs(reference_P.raw_data()[i]))) << i;
    for (std::size_t i = 0; i < A.size(); ++i)
      EXPECT_NEAR(A.raw_data()[i], reference_A.raw_data()[i],
                  1e-10 * (1 + std::abs(reference_A.raw_data()[i]))) << i;
  }
}

TEST(MatlawEndToEnd, InvertedAndSingularDeformationsRequestCutback) {
  graph g;
  g.add_generated<nm::generated::matlaw_NeoHooke>();
  for (const T diagonal : {-1.0, 0.0}) {
    tensor2 F = tmech::eye<T, 3, 2>();
    F(0, 0) = diagonal;
    EXPECT_THROW(g.evaluate(F), nm::cutback_error);
  }
  EXPECT_NO_THROW(g.evaluate(tensor2{tmech::eye<T, 3, 2>()}));
}

TEST(MatlawEndToEnd, NonFiniteOutputAtPositiveDeterminantRequestsCutback) {
  graph g;
  param_type p;
  p.insert<T>("p_b", 0.5); // outside the domain of acosh(b)
  g.add_generated<nm::generated::matlaw_AllFunctions>(std::move(p));
  EXPECT_THROW(g.evaluate(tensor2{tmech::eye<T, 3, 2>()}), nm::cutback_error);
}

TEST(MatlawEndToEnd, NeoHookeMatchesFiniteDifferences) {
  graph g;
  g.add_generated<nm::generated::matlaw_NeoHooke>();
  check_against_finite_differences(g, neo_hooke_energy);
}

TEST(MatlawEndToEnd, MooneyRivlinMatchesFiniteDifferences) {
  graph g;
  g.add_generated<nm::generated::matlaw_MooneyRivlin>();
  check_against_finite_differences(g, mooney_rivlin_energy);
}

TEST(MatlawEndToEnd, AllFunctionsTangentMatchesFiniteDifferences) {
  graph g;
  g.add_generated<nm::generated::matlaw_AllFunctions>();
  T worst = 0;
  for (const tensor2 &F : admissible_gradients(5)) {
    g.evaluate(F);
    const tensor4 A = g.tangent();
    check_graph_derivative(g);
    worst = std::max(worst, relative_error(A, numerical_tangent(g, F, 1e-6)));
  }
  std::cout << "  max relative deviation: tangent vs FD of stress " << worst
            << "\n";
  EXPECT_LT(worst, 1e-7);
}

// A law whose names are keywords, macros and names of the generated class.
TEST(MatlawEndToEnd, AwkwardNamesCompileAndMatchFiniteDifferences) {
  graph g;
  g.add_generated<nm::generated::matlaw_double>();
  T worst = 0;
  for (const tensor2 &F : admissible_gradients(5)) {
    g.evaluate(F);
    const tensor4 A = g.tangent();
    check_graph_derivative(g);
    worst = std::max(worst, relative_error(A, numerical_tangent(g, F, 1e-6)));
  }
  std::cout << "  max relative deviation: tangent vs FD of stress " << worst
            << "\n";
  EXPECT_LT(worst, 1e-7);
}

TEST(MatlawEndToEnd, YeohMatchesFiniteDifferences) {
  graph g;
  g.add_generated<nm::generated::matlaw_Yeoh>();
  check_against_finite_differences(g, yeoh_energy);
}

} // namespace

// Exercise the exported property itself, including every deformation-gradient
// component, so a separate or stale energy implementation cannot pass.
template <template <typename> class Material>
void check_exported_energy(const std::function<T(const tensor2 &)> &reference) {
  graph g;
  g.add_generated<Material>();
  auto paths = admissible_gradients(5);
  tensor2 identity{tmech::eye<T, 3, 2>()};
  paths.push_back(identity);
  auto extension = identity; extension(0, 0) = 1.2; paths.push_back(extension);
  auto shear = identity; shear(0, 1) = 0.3; paths.push_back(shear);
  auto dilation = identity; dilation *= 1.1; paths.push_back(dilation);
  for (auto const &F : paths) {
    g.evaluate(F);
    EXPECT_NEAR(g.energy(), reference(F), 1e-10);
    auto stress = g.stress();
    for (std::size_t k = 0; k < 9; ++k) {
      auto plus = F, minus = F;
      plus.raw_data()[k] += 1e-6;
      minus.raw_data()[k] -= 1e-6;
      g.evaluate(plus); auto ep = g.energy();
      g.evaluate(minus); auto em = g.energy();
      EXPECT_NEAR((ep - em) / 2e-6, stress.raw_data()[k], 1e-7);
    }
  }
}

TEST(MatlawCompiled, ExportedNeoHookeEnergy) {
  check_exported_energy<nm::generated::matlaw_NeoHooke>(neo_hooke_energy);
}
TEST(MatlawCompiled, ExportedMooneyRivlinEnergy) {
  check_exported_energy<nm::generated::matlaw_MooneyRivlin>(mooney_rivlin_energy);
}

TEST(MatlawCompiled, ExportedEnergyUsesParameterOverrides) {
  graph g;
  param_type p;
  p.insert<T>("p_mu", 8.0);
  p.insert<T>("p_lambda", 15.0);
  g.add_generated<nm::generated::matlaw_NeoHooke>(p);
  for (auto const &F : admissible_gradients(5)) {
    g.evaluate(F);
    EXPECT_NEAR(g.energy(), 2 * neo_hooke_energy(F), 1e-10);
  }
}

// Compile the v2 kernels and advance from the same starting state.
TEST(MatlawEndToEnd, ContinuousRatesFollowTheSelectedPlan) {
  constexpr double tau = 2., modulus = 10., dt = 0.5;
  for (bool implicit : {false, true}) {
    auto step = implicit ? implicit_rate::Relaxation_compute
                         : explicit_rate::Relaxation_compute;
    double q = 0.125;
    for (double strain : {0.75, 0.75, -0.5, 0.}) {
      double stress{}, next{};
      step(strain, tau, modulus, q, dt, stress, next);
      double const expected = q + dt * (strain - q) / (implicit ? tau + dt : tau);
      ASSERT_NEAR(next, expected, 1e-12);
      EXPECT_NEAR(stress, modulus * (strain - expected), 1e-12);
      q = next;
    }
  }

  // q and r advance simultaneously. The independent implicit s reads old(q).
  double response{}, q{}, r{}, s{};
  mixed_rates::Coupled_compute(0.75, tau, 0.25, 0.1, 0.2, dt, response, q, r, s);
  EXPECT_NEAR(q, 0.375, 1e-12);
  EXPECT_NEAR(r, 0.1375, 1e-12);
  EXPECT_NEAR(s, 0.21, 1e-12);
  EXPECT_NEAR(response, 0.7225, 1e-12);
}
