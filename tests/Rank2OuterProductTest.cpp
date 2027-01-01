// Rank-2 ⊗ rank-2 outer products are emitted as tmech::otimes / otimesu /
// otimesl. Every index placement, and every basis_change folded into one, is
// checked numerically against tmech's general outer_product.

#include <numsim_codegen/code_emit/code_emit_pipeline.h>
#include <numsim_codegen/numsim_codegen.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/sequence.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <tmech/tmech.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace numsim::codegen {
namespace {

using T2 = tmech::tensor<double, 3, 2>;
using T4 = tmech::tensor<double, 3, 4>;
using Positions = std::array<std::size_t, 4>;

// All 24 placements of (lhs_i, lhs_j, rhs_k, rhs_l), 0-based.
constexpr auto placements = [] {
  std::array<Positions, 24> out{};
  Positions p{0, 1, 2, 3};
  for (auto &o : out) {
    o = p;
    std::next_permutation(p.begin(), p.end());
  }
  return out;
}();

template <std::size_t N> auto general_outer(T2 const &A, T2 const &B) -> T4 {
  constexpr auto p = placements[N];
  return tmech::outer_product<tmech::sequence<p[0] + 1, p[1] + 1>,
                              tmech::sequence<p[2] + 1, p[3] + 1>>(A, B);
}

template <std::size_t N> auto basis_change(T4 const &R) -> T4 {
  constexpr auto p = placements[N];
  return tmech::basis_change<
      tmech::sequence<p[0] + 1, p[1] + 1, p[2] + 1, p[3] + 1>>(R);
}

// The value of the named product the emitter prints for `f`.
auto named(TensorCodeEmit::Rank2OuterForm const &f, T2 const &A, T2 const &B)
    -> T4 {
  T2 const &x = f.swap ? B : A;
  T2 const &y = f.swap ? A : B;
  T2 const X = f.trans_x ? T2(tmech::trans(x)) : x;
  T2 const Y = f.trans_y ? T2(tmech::trans(y)) : y;
  if (f.fn == "otimes") return tmech::otimes(X, Y);
  if (f.fn == "otimesu") return tmech::otimesu(X, Y);
  EXPECT_EQ(f.fn, "otimesl");
  return tmech::otimesl(X, Y);
}

auto max_diff(T4 const &a, T4 const &b) -> double {
  double d = 0.0;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t l = 0; l < 3; ++l)
          d = std::max(d, std::abs(a(i, j, k, l) - b(i, j, k, l)));
  return d;
}

auto random_tensor(std::mt19937 &gen) -> T2 {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  T2 t;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) t(i, j) = u(gen);
  return t;
}

template <typename F> void for_each_placement(F &&f) {
  [&]<std::size_t... N>(std::index_sequence<N...>) {
    (f(std::integral_constant<std::size_t, N>{}), ...);
  }(std::make_index_sequence<24>{});
}

auto position_string(Positions const &p) -> std::string {
  return std::to_string(p[0] + 1) + std::to_string(p[1] + 1) + "|" +
         std::to_string(p[2] + 1) + std::to_string(p[3] + 1);
}

} // namespace

TEST(Rank2OuterProduct, EveryPlacementEqualsItsNamedProduct) {
  std::mt19937 gen(7);
  auto const A = random_tensor(gen);
  auto const B = random_tensor(gen);
  std::map<std::string_view, int> per_fn;
  for_each_placement([&](auto n) {
    constexpr std::size_t N = decltype(n)::value;
    auto const f = TensorCodeEmit::rank2_outer_form(placements[N]);
    ++per_fn[f.fn];
    EXPECT_EQ(max_diff(named(f, A, B), general_outer<N>(A, B)), 0.0)
        << "placement " << position_string(placements[N]) << " -> " << f.fn;
  });
  // Each of the three pairings of four positions takes 8 placements.
  EXPECT_EQ(per_fn["otimes"], 8);
  EXPECT_EQ(per_fn["otimesu"], 8);
  EXPECT_EQ(per_fn["otimesl"], 8);
}

TEST(Rank2OuterProduct, BasisChangeFoldsIntoTheNamedProduct) {
  std::mt19937 gen(11);
  auto const A = random_tensor(gen);
  auto const B = random_tensor(gen);
  for_each_placement([&](auto m) {
    constexpr std::size_t M = decltype(m)::value;
    auto const R = general_outer<M>(A, B);
    for_each_placement([&](auto n) {
      constexpr std::size_t N = decltype(n)::value;
      auto const &perm = placements[N];
      auto const pos = TensorCodeEmit::permute_positions(
          placements[M], std::vector<std::size_t>(perm.begin(), perm.end()));
      auto const f = TensorCodeEmit::rank2_outer_form(pos);
      EXPECT_EQ(max_diff(named(f, A, B), basis_change<N>(R)), 0.0)
          << "outer " << position_string(placements[M]) << ", basis_change "
          << position_string(perm);
    });
  });
}

TEST(Rank2OuterProduct, EmitterPrintsTheNamedProduct) {
  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  auto A = tenscas::make_expression<tenscas::tensor>("A", 3, 2);
  auto B = tenscas::make_expression<tenscas::tensor>("B", 3, 2);
  ctx.register_symbol_tensor(A, "A");
  ctx.register_symbol_tensor(B, "B");
  auto const outer = [&](tenscas::sequence a, tenscas::sequence b) {
    return tenscas::make_expression<tenscas::outer_product_wrapper>(A, std::move(a), B,
                                                            std::move(b));
  };
  EXPECT_EQ(p.tensor().apply(outer({1, 3}, {4, 2})), "t0");
  EXPECT_EQ(p.tensor().apply(outer({4, 1}, {3, 2})), "t1");
  EXPECT_EQ(p.tensor().apply(outer({3, 4}, {1, 2})), "t2");
  auto const s = ctx.statements();
  ASSERT_EQ(s.size(), 3u);
  EXPECT_EQ(s[0].rhs, "tmech::otimesu(A, tmech::trans(B))");
  EXPECT_EQ(s[1].rhs, "tmech::otimesl(tmech::trans(A), tmech::trans(B))");
  EXPECT_EQ(s[2].rhs, "tmech::otimes(B, A)");
}

TEST(Rank2OuterProduct, EmitterFoldsAFollowingBasisChange) {
  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  auto A = tenscas::make_expression<tenscas::tensor>("A", 3, 2);
  auto B = tenscas::make_expression<tenscas::tensor>("B", 3, 2);
  ctx.register_symbol_tensor(A, "A");
  ctx.register_symbol_tensor(B, "B");
  auto const AB = tenscas::make_expression<tenscas::outer_product_wrapper>(
      A, tenscas::sequence{1, 2}, B, tenscas::sequence{3, 4});
  // basis_change<1,3,2,4>(A_ij B_kl) = A_ik B_jl.
  p.tensor().apply(tenscas::make_expression<tenscas::permute_indices_wrapper>(
      AB, tenscas::sequence{1, 3, 2, 4}));
  // basis_change<2,1,3,4>(otimesu(I, I)) = otimesl(I, I).
  auto const I4 = tenscas::make_expression<tenscas::identity_tensor>(std::size_t{3},
                                                             std::size_t{4});
  p.tensor().apply(tenscas::make_expression<tenscas::permute_indices_wrapper>(
      I4, tenscas::sequence{2, 1, 3, 4}));
  auto const src = ctx.render_statements();
  EXPECT_NE(src.find("= tmech::otimesu(A, B);"), std::string::npos) << src;
  EXPECT_NE(src.find("= tmech::otimesl(t1, t1);"), std::string::npos) << src;
  EXPECT_EQ(src.find("outer_product"), std::string::npos) << src;
  EXPECT_EQ(src.find("basis_change"), std::string::npos) << src;
}

TEST(Rank2OuterProduct, NeoHookeTangentUsesNamedProducts) {
  using namespace numsim::tenscas;
  ConstitutiveModel m("NeoHooke");
  auto mu = m.add_parameter("mu", 4.0);
  auto lambda = m.add_parameter("lambda", 7.5);
  auto F = m.add_tensor_input("deformation_gradient", 3, 2,
                              roles::DeformationGradient);
  auto const C = inner_product(trans(F), sequence{2}, F, sequence{1});
  auto const lnJ = log(det(F));
  auto const two = make_expression<scalar_constant>(2.0);
  auto const psi = mu / two * (trace(C) - 3.0) - mu * lnJ +
                   lambda / two * pow(lnJ, two);
  m.add_hyperelastic_potential("stress", psi, F, "tangent");
  std::string h;
  for (auto const &f : NumSimMaterialTarget{}.emit(m))
    if (f.kind == EmittedFile::Kind::Header) h = f.contents;

  // Current CAS retains rank-6 identity products in the hoisted constant
  // pool. The evaluated rank-2 operand products must still use named forms.
  auto const begin = h.find("void compute() {");
  ASSERT_NE(begin, std::string::npos);
  auto const body = h.substr(begin, h.find("\n  }\n", begin) - begin);
  EXPECT_EQ(body.find("tmech::outer_product<"), std::string::npos) << body;
  EXPECT_NE(h.find("tmech::otimesu("), std::string::npos) << h;
  EXPECT_NE(h.find("tmech::otimesl("), std::string::npos) << h;
  EXPECT_NE(h.find("tmech::otimes("), std::string::npos) << h;
}

} // namespace numsim::codegen
