// End-to-end gate for stateless NumSimMaterialTarget materials — driver half.
//
// Compiles the generated StatelessLinearElastic / StatelessSaintVenant /
// StatelessNeoHooke / StatelessFourier / StatelessMixedRank /
// StatelessIdentityStress against the real
// numsim-materials headers, drives them through a property graph and checks
//   * stress and tangent of the energy-derived materials against the
//     hand-written numsim-materials material of the same law (relative 1e-10),
//   * the outputs and tangents of Fourier and MixedRank against closed forms,
//     and
//   * every tangent against central differences of the output.
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <unordered_set>

#include <tmech/tmech.h>

#include "numsim-materials/core/material_base.h"
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/materials/deformation_gradient_kinematics.h"
#include "numsim-materials/materials/linear_elasticity.h"
#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/materials/saint_venant_kirchhoff.h"

#include "StatelessFourier.h"
#include "StatelessIdentityStress.h"
#include "StatelessLinearElastic.h"
#include "StatelessMixedRank.h"
#include "StatelessNeoHooke.h"
#include "StatelessSaintVenant.h"

#include <gtest/gtest.h>

namespace {

namespace nm = numsim::materials;
using policy = nm::material_policy_default;
using T = policy::value_type;
using ctx_type = nm::material_context<policy>;
using param_type = policy::ParameterHandler;
using tensor2 = tmech::tensor<T, 3, 2>;
using tensor4 = tmech::tensor<T, 3, 4>;

constexpr T kK = 10.0;
constexpr T kG = 4.0;

// Publishes one rank-`Rank` property, set by the test through get_mutable.
template <typename Traits, std::size_t Rank = 2>
class tensor_source
    : public nm::material_base<tensor_source<Traits, Rank>, Traits> {
public:
  using base = nm::material_base<tensor_source<Traits, Rank>, Traits>;
  using input_parameter_controller = typename base::input_parameter_controller;
  using tensor = tmech::tensor<typename base::value_type, base::Dim, Rank>;

  template <typename... Args>
  explicit tensor_source(Args &&...args)
      : base(std::forward<Args>(args)...),
        m_value(base::template add_output<tensor>(
            base::template get_parameter<std::string>("property"))) {}

  static input_parameter_controller parameters() {
    input_parameter_controller para{base::parameters()};
    para.template insert<std::string>("property")
        .template add<numsim_core::is_required>();
    return para;
  }

private:
  tensor &m_value;
};

using source = tensor_source<policy>;
using source1 = tensor_source<policy, 1>;
using tensor1 = tmech::tensor<T, 3, 1>;
using tensor3 = tmech::tensor<T, 3, 3>;

// A graph holding the input producer "src" (publishing `property`) and one
// material evaluated through "stress" / "tangent".
struct graph {
  ctx_type ctx;
  std::string material;
  std::string property;

  void add_source(const std::string &prop) {
    property = prop;
    param_type p;
    p.insert<std::string>("name", "src");
    p.insert<std::string>("property", prop);
    ctx.create<source>(p);
  }

  void evaluate(const tensor2 &input) {
    ctx.get_mutable<tensor2>("src", property) = input;
    ctx.revert();
    const std::unordered_set<const nm::property_base *> exclude{
        ctx.find_property("src", property)};
    ctx.update_property(material, "stress", exclude);
    ctx.update_property(material, "tangent", exclude);
  }
  tensor2 stress() { return ctx.get<tensor2>(material, "stress"); }
  tensor4 tangent() { return ctx.get<tensor4>(material, "tangent"); }
};

T relative_error(const tensor2 &a, const tensor2 &b) {
  T d = 0, n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d += (a.raw_data()[i] - b.raw_data()[i]) * (a.raw_data()[i] - b.raw_data()[i]);
    n += b.raw_data()[i] * b.raw_data()[i];
  }
  return std::sqrt(d / n);
}

T relative_error(const tensor4 &a, const tensor4 &b) {
  T d = 0, n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d += (a.raw_data()[i] - b.raw_data()[i]) * (a.raw_data()[i] - b.raw_data()[i]);
    n += b.raw_data()[i] * b.raw_data()[i];
  }
  return std::sqrt(d / n);
}

// Central differences of the stress in every component of the (non-symmetric)
// input: A(i,j,k,l) = d stress_ij / d input_kl.
tensor4 numerical_tangent(graph &g, const tensor2 &x0, T h) {
  tensor4 A;
  for (std::size_t k = 0; k < 3; ++k) {
    for (std::size_t l = 0; l < 3; ++l) {
      tensor2 xp = x0, xm = x0;
      xp(k, l) += h;
      xm(k, l) -= h;
      g.evaluate(xp);
      const tensor2 sp = g.stress();
      g.evaluate(xm);
      const tensor2 sm = g.stress();
      for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
          A(i, j, k, l) = (sp(i, j) - sm(i, j)) / (2 * h);
    }
  }
  g.evaluate(x0);
  return A;
}

// Symmetric central differences for a symmetric-strain input: the tangent of a
// symmetric argument is the minor-symmetric projection of the full derivative.
tensor4 symmetrized(const tensor4 &A) {
  tensor4 S;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t l = 0; l < 3; ++l)
          S(i, j, k, l) = 0.5 * (A(i, j, k, l) + A(i, j, l, k));
  return S;
}

tensor2 from_rows(const std::array<std::array<T, 3>, 3> &rows) {
  tensor2 t;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) t(i, j) = rows[i][j];
  return t;
}

tensor2 sample_strain() {
  return from_rows({{{0.012, 0.004, -0.003},
                     {0.004, -0.008, 0.005},
                     {-0.003, 0.005, 0.02}}});
}

tensor2 sample_deformation_gradient() {
  return from_rows({{{1.08, 0.12, -0.05},
                     {-0.03, 0.94, 0.09},
                     {0.07, -0.11, 1.15}}});
}

void make_generated(graph &g, const std::string &input_name, const std::string &type_name) {
  g.add_source(input_name);
  param_type p;
  p.insert<std::string>("name", type_name);
  p.insert<std::string>(input_name + "_source", "src");
  p.insert<T>("K", kK);
  p.insert<T>("G", kG);
  g.material = type_name;
  if (type_name == "StatelessLinearElastic")
    g.ctx.create<nm::generated::StatelessLinearElastic<policy>>(p);
  else if (type_name == "StatelessIdentityStress")
    g.ctx.create<nm::generated::StatelessIdentityStress<policy>>(p);
  else if (type_name == "StatelessSaintVenant")
    g.ctx.create<nm::generated::StatelessSaintVenant<policy>>(p);
  else
    g.ctx.create<nm::generated::StatelessNeoHooke<policy>>(p);
  g.ctx.finalize();
}

TEST(NumSimStatelessEndToEnd, LinearElasticMatchesHandWrittenAndFiniteDifferences) {
  graph gen, ref;
  make_generated(gen, "strain", "StatelessLinearElastic");

  ref.add_source("strain");
  ref.material = "ref";
  param_type p;
  p.insert<std::string>("name", "ref");
  p.insert<T>("K", kK);
  p.insert<T>("G", kG);
  p.insert<std::string>("strain_producer_name", "src");
  ref.ctx.create<nm::linear_elasticity<policy>>(p);
  ref.ctx.finalize();

  const tensor2 eps = sample_strain();
  gen.evaluate(eps);
  ref.evaluate(eps);
  EXPECT_LT(relative_error(gen.stress(), ref.stress()), 1e-10);
  EXPECT_LT(relative_error(gen.tangent(), ref.tangent()), 1e-10);
  EXPECT_LT(relative_error(gen.tangent(), symmetrized(numerical_tangent(gen, eps, 1e-6))), 1e-7);
}

// The strain is named m_c0, like a member of the generated class: the
// identity the stress reads must still be the shared constant, not the input.
TEST(NumSimStatelessEndToEnd, InputNamedLikeAMemberReadsTheConstants) {
  graph gen, ref;
  make_generated(gen, "m_c0", "StatelessIdentityStress");

  ref.add_source("strain");
  ref.material = "ref";
  param_type p;
  p.insert<std::string>("name", "ref");
  p.insert<T>("K", kK);
  p.insert<T>("G", kG);
  p.insert<std::string>("strain_producer_name", "src");
  ref.ctx.create<nm::linear_elasticity<policy>>(p);
  ref.ctx.finalize();

  const tensor2 eps = sample_strain();
  gen.evaluate(eps);
  ref.evaluate(eps);
  EXPECT_LT(relative_error(gen.stress(), ref.stress()), 1e-10);
  EXPECT_LT(relative_error(gen.tangent(), ref.tangent()), 1e-10);
  EXPECT_LT(relative_error(gen.tangent(), symmetrized(numerical_tangent(gen, eps, 1e-6))), 1e-7);
}

TEST(NumSimStatelessEndToEnd, SaintVenantMatchesHandWrittenAndFiniteDifferences) {
  graph gen, ref;
  make_generated(gen, "deformation_gradient", "StatelessSaintVenant");

  ref.add_source("deformation_gradient");
  ref.material = "ref";
  param_type p;
  p.insert<std::string>("name", "ref");
  p.insert<T>("K", kK);
  p.insert<T>("G", kG);
  p.insert<std::string>("deformation_gradient_source", "src");
  ref.ctx.create<nm::saint_venant_kirchhoff<policy>>(p);
  ref.ctx.finalize();

  const tensor2 F = sample_deformation_gradient();
  gen.evaluate(F);
  ref.evaluate(F);
  EXPECT_LT(relative_error(gen.stress(), ref.stress()), 1e-10);
  EXPECT_LT(relative_error(gen.tangent(), ref.tangent()), 1e-10);
  EXPECT_LT(relative_error(gen.tangent(), numerical_tangent(gen, F, 1e-6)), 1e-7);
}

TEST(NumSimStatelessEndToEnd, NeoHookeMatchesHandWrittenAndFiniteDifferences) {
  graph gen, ref;
  make_generated(gen, "deformation_gradient", "StatelessNeoHooke");

  ref.add_source("deformation_gradient");
  ref.material = "ref";
  param_type p;
  p.insert<std::string>("name", "kin");
  p.insert<std::string>("deformation_gradient_source", "src");
  ref.ctx.create<nm::deformation_gradient_kinematics<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "ref");
  p.insert<T>("K", kK);
  p.insert<T>("G", kG);
  p.insert<std::string>("deformation_gradient_source", "src");
  p.insert<std::string>("kinematics_source", "kin");
  ref.ctx.create<nm::neo_hooke<policy>>(p);
  ref.ctx.finalize();

  const tensor2 F = sample_deformation_gradient();
  gen.evaluate(F);
  ref.evaluate(F);
  EXPECT_LT(relative_error(gen.stress(), ref.stress()), 1e-10);
  EXPECT_LT(relative_error(gen.tangent(), ref.tangent()), 1e-10);
  EXPECT_LT(relative_error(gen.tangent(), numerical_tangent(gen, F, 1e-6)), 1e-7);
}

// Fourier law q = -k g: rank-1 in and out, so the conductivity is rank 2.
TEST(NumSimStatelessEndToEnd, FourierMatchesClosedFormAndFiniteDifferences) {
  constexpr T k = 2.5;
  ctx_type ctx;
  param_type src;
  src.insert<std::string>("name", "src");
  src.insert<std::string>("property", "temperature_gradient");
  ctx.create<source1>(src);
  param_type p;
  p.insert<std::string>("name", "fourier");
  p.insert<std::string>("temperature_gradient_source", "src");
  p.insert<T>("k", k);
  ctx.create<nm::generated::StatelessFourier<policy>>(p);
  ctx.finalize();

  auto evaluate = [&](const tensor1 &g) {
    ctx.get_mutable<tensor1>("src", "temperature_gradient") = g;
    ctx.revert();
    const std::unordered_set<const nm::property_base *> exclude{
        ctx.find_property("src", "temperature_gradient")};
    ctx.update_property("fourier", "heat_flux", exclude);
    ctx.update_property("fourier", "conductivity", exclude);
  };

  tensor1 g;
  g(0) = 0.3;
  g(1) = -1.2;
  g(2) = 0.7;
  evaluate(g);
  const tensor1 q = ctx.get<tensor1>("fourier", "heat_flux");
  const tensor2 conductivity = ctx.get<tensor2>("fourier", "conductivity");
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(q(i), -k * g(i), 1e-14);
    for (std::size_t j = 0; j < 3; ++j)
      EXPECT_NEAR(conductivity(i, j), i == j ? -k : T{0}, 1e-14);
  }

  constexpr T h = 1e-6;
  for (std::size_t j = 0; j < 3; ++j) {
    tensor1 gp = g, gm = g;
    gp(j) += h;
    gm(j) -= h;
    evaluate(gp);
    const tensor1 qp = ctx.get<tensor1>("fourier", "heat_flux");
    evaluate(gm);
    const tensor1 qm = ctx.get<tensor1>("fourier", "heat_flux");
    for (std::size_t i = 0; i < 3; ++i)
      EXPECT_NEAR(conductivity(i, j), (qp(i) - qm(i)) / (2 * h), 1e-8);
  }
}

// v = a F g + b F^T g with a != b and a non-symmetric F:
//   dv_i/dg_j  = a F_ij + b F_ji                    (rank 2)
//   dv_i/dF_jk = a delta_ij g_k + b delta_ik g_j    (rank 3)
// Neither tangent is invariant under any non-identity permutation of its
// indices.
TEST(NumSimStatelessEndToEnd, MixedRankTangentsKeepTheirIndexOrder) {
  constexpr T a = 1.7;
  constexpr T b = -0.6;
  ctx_type ctx;
  param_type sf;
  sf.insert<std::string>("name", "srcF");
  sf.insert<std::string>("property", "F");
  ctx.create<source>(sf);
  param_type sg;
  sg.insert<std::string>("name", "srcg");
  sg.insert<std::string>("property", "g");
  ctx.create<source1>(sg);
  param_type p;
  p.insert<std::string>("name", "mixed");
  p.insert<std::string>("F_source", "srcF");
  p.insert<std::string>("g_source", "srcg");
  p.insert<T>("a", a);
  p.insert<T>("b", b);
  ctx.create<nm::generated::StatelessMixedRank<policy>>(p);
  ctx.finalize();

  auto evaluate = [&](const tensor2 &F, const tensor1 &g) {
    ctx.get_mutable<tensor2>("srcF", "F") = F;
    ctx.get_mutable<tensor1>("srcg", "g") = g;
    ctx.revert();
    const std::unordered_set<const nm::property_base *> exclude{
        ctx.find_property("srcF", "F"), ctx.find_property("srcg", "g")};
    for (const char *out : {"v", "dv_dg", "dv_dF"})
      ctx.update_property("mixed", out, exclude);
  };
  auto value = [&] { return ctx.get<tensor1>("mixed", "v"); };

  const tensor2 F = sample_deformation_gradient();
  tensor1 g;
  g(0) = 0.3;
  g(1) = -1.2;
  g(2) = 0.7;
  evaluate(F, g);
  const tensor1 v = value();
  const tensor2 dv_dg = ctx.get<tensor2>("mixed", "dv_dg");
  const tensor3 dv_dF = ctx.get<tensor3>("mixed", "dv_dF");

  for (std::size_t i = 0; i < 3; ++i) {
    T expected = 0;
    for (std::size_t j = 0; j < 3; ++j) {
      expected += (a * F(i, j) + b * F(j, i)) * g(j);
      EXPECT_NEAR(dv_dg(i, j), a * F(i, j) + b * F(j, i), 1e-13);
      for (std::size_t k = 0; k < 3; ++k) {
        const T closed = (i == j ? a * g(k) : T{0}) + (i == k ? b * g(j) : T{0});
        EXPECT_NEAR(dv_dF(i, j, k), closed, 1e-13);
      }
    }
    EXPECT_NEAR(v(i), expected, 1e-13);
  }

  constexpr T h = 1e-6;
  for (std::size_t j = 0; j < 3; ++j) {
    tensor1 gp = g, gm = g;
    gp(j) += h;
    gm(j) -= h;
    evaluate(F, gp);
    const tensor1 vp = value();
    evaluate(F, gm);
    const tensor1 vm = value();
    for (std::size_t i = 0; i < 3; ++i)
      EXPECT_NEAR(dv_dg(i, j), (vp(i) - vm(i)) / (2 * h), 1e-8);
  }
  for (std::size_t j = 0; j < 3; ++j) {
    for (std::size_t k = 0; k < 3; ++k) {
      tensor2 Fp = F, Fm = F;
      Fp(j, k) += h;
      Fm(j, k) -= h;
      evaluate(Fp, g);
      const tensor1 vp = value();
      evaluate(Fm, g);
      const tensor1 vm = value();
      for (std::size_t i = 0; i < 3; ++i)
        EXPECT_NEAR(dv_dF(i, j, k), (vp(i) - vm(i)) / (2 * h), 1e-8);
    }
  }
}

} // namespace
