// Value-based common-subexpression elimination: structurally equal subtrees
// share one temporary, whichever tree, output or pass produced them.

#include <numsim_codegen/code_emit/code_emit_pipeline.h>
#include <numsim_codegen/numsim_codegen.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/tensor/sequence.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <gtest/gtest.h>

#include <cctype>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace numsim::codegen {
namespace {

using namespace numsim::tenscas;

auto count(std::string const &hay, std::string const &needle) -> std::size_t {
  std::size_t n = 0;
  for (auto pos = hay.find(needle); pos != std::string::npos;
       pos = hay.find(needle, pos + needle.size()))
    ++n;
  return n;
}

auto identifiers(std::string const &s) -> std::vector<std::string> {
  std::vector<std::string> ids;
  for (std::size_t i = 0; i < s.size();) {
    if (std::isalpha(static_cast<unsigned char>(s[i])) || s[i] == '_') {
      auto j = i;
      while (j < s.size() &&
             (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_'))
        ++j;
      ids.push_back(s.substr(i, j - i));
      i = j;
    } else {
      ++i;
    }
  }
  return ids;
}

// The `auto tN = rhs;` declarations of a generated source, in order.
auto declarations(std::string const &src)
    -> std::vector<CodeGenContext::Statement> {
  std::vector<CodeGenContext::Statement> out;
  std::regex const decl{R"(auto (t[0-9]+) = (.*);\n)"};
  for (std::sregex_iterator it(src.begin(), src.end(), decl), end; it != end;
       ++it)
    out.push_back({(*it)[1].str(), (*it)[2].str()});
  return out;
}

// Every temporary is declared once, before any statement reads it, and is
// read by a later statement or by `uses` (the code after the declarations);
// no two temporaries compute the same right-hand side.
void expect_well_formed(std::vector<CodeGenContext::Statement> const &stmts,
                        std::string const &uses, std::string const &dump) {
  std::set<std::string> all, declared, read, rhs_seen;
  for (auto const &s : stmts) all.insert(s.lhs);
  for (auto const &s : stmts) {
    for (auto const &id : identifiers(s.rhs)) {
      if (!all.contains(id)) continue;
      EXPECT_TRUE(declared.contains(id))
          << s.lhs << " reads " << id << " before its declaration\n" << dump;
      read.insert(id);
    }
    EXPECT_TRUE(declared.insert(s.lhs).second)
        << s.lhs << " declared twice\n" << dump;
    EXPECT_TRUE(rhs_seen.insert(s.rhs).second)
        << "duplicate temporary for " << s.rhs << "\n" << dump;
  }
  for (auto const &id : identifiers(uses)) read.insert(id);
  for (auto const &s : stmts)
    EXPECT_TRUE(read.contains(s.lhs)) << s.lhs << " is never read\n" << dump;
}

// Neo-Hooke energy, written the way the material-law front-end lowers it.
auto make_neo_hooke() -> ConstitutiveModel {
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
  return m;
}

auto header_of(std::vector<EmittedFile> const &files) -> std::string {
  for (auto const &f : files)
    if (f.kind == EmittedFile::Kind::Header) return f.contents;
  return {};
}

} // namespace

TEST(ValueCse, SharedSubexpressionEmittedOnceAcrossTwoOutputs) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto mu = make_expression<scalar>("mu");
  // Two independently built copies of inv(trans(F)): equal, not the same node.
  auto const inv_a = inv(trans(F));
  auto const inv_b = inv(trans(F));
  ASSERT_NE(&inv_a.get(), &inv_b.get());

  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  ctx.register_symbol_tensor(F, "F");
  ctx.register_symbol_scalar(mu, "mu");
  auto const a = p.tensor().apply(mu * inv_a);
  auto const b = p.tensor().apply(det(F) * inv_b);

  auto const src = ctx.render_statements();
  EXPECT_EQ(count(src, "tmech::basis_change<"), 1u) << src;
  EXPECT_EQ(count(src, "tmech::inv("), 1u) << src;
  EXPECT_NE(a, b);
  expect_well_formed(ctx.statements(), a + " " + b, src);
}

TEST(ValueCse, ResidualAndItsDerivativeShareTemporaries) {
  // tenscas::diff builds a fresh tree; its subtrees equal to the residual's reuse
  // the residual's temporaries.
  auto x = make_expression<scalar>("x");
  auto dt = make_expression<scalar>("dt");
  auto K = make_expression<scalar>("K");
  auto const R = x / dt - K * sin(x / dt);
  auto const J = diff(R, x);

  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  auto const r = p.scalar().apply(R);
  auto const j = p.scalar().apply(J);

  auto const src = ctx.render_statements();
  EXPECT_EQ(count(src, "std::pow(dt, -1.0)"), 1u) << src;
  EXPECT_EQ(count(src, "std::sin("), 1u) << src;
  EXPECT_EQ(count(src, "std::cos("), 1u) << src;
  expect_well_formed(ctx.statements(), r + " " + j, src);
}

TEST(ValueCse, EmissionOrderRespectsDependencies) {
  auto const m = make_neo_hooke();
  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  std::string roots;
  for (auto const &o : m.outputs())
    roots += p.tensor().apply(
                 std::get<expression_holder<tensor_expression>>(o.expr)) +
             " ";
  auto const &F = m.tensor_symbol_map().begin()->second;
  roots += p.tensor().apply(diff(
               std::get<expression_holder<tensor_expression>>(
                   m.outputs().front().expr),
               F)) +
           " ";
  ASSERT_GT(ctx.temporary_count(), 10u);
  expect_well_formed(ctx.statements(), roots, ctx.render_statements());
}

TEST(ValueCse, TableKeepsEmittedTreesAlive) {
  auto F = make_expression<tensor>("F", 3, 2);
  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  std::string first;
  {
    auto const scratch = inv(trans(F));
    first = p.tensor().apply(scratch);
  }
  // The first tree is gone; an equal one still finds its temporary.
  EXPECT_EQ(p.tensor().apply(inv(trans(F))), first);
  EXPECT_EQ(ctx.temporary_count(), 2u);
}

TEST(ValueCse, ResetForgetsValues) {
  auto F = make_expression<tensor>("F", 3, 2);
  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  auto const first = p.tensor().apply(inv(F));
  ctx.reset();
  auto const second = p.tensor().apply(inv(F));
  EXPECT_NE(first, second);
  EXPECT_EQ(ctx.temporary_count(), 1u);
}

TEST(ValueCse, StatelessMaterialSharesStressAndTangentTemporaries) {
  auto const h = header_of(NumSimMaterialTarget{}.emit(make_neo_hooke()));
  // TensCAS differentiates the determinant through a cofactor. Stress and
  // tangent share that cofactor and the determinant used in their expressions.
  EXPECT_EQ(count(h, " = tmech::cof("), 1u) << h;
  EXPECT_EQ(count(h, " = tmech::det("), 1u) << h;
  EXPECT_EQ(count(h, "tmech::basis_change<tmech::sequence<2, 1>>("), 1u) << h;
  EXPECT_EQ(count(h, "tmech::otimesu(tmech::eye<double, 3, 2>(), "
                    "tmech::eye<double, 3, 2>())"),
            1u)
      << h;
  EXPECT_EQ(count(h, " = tmech::eye<double, 3, 2>();"), 1u) << h;
  auto const body = h.substr(h.find("void compute()"));
  auto const writes = body.substr(body.find("m_out_stress ="));
  expect_well_formed(declarations(body), writes, body);
}

TEST(ValueCse, ResidualMaterialSharesTemporariesAcrossOutputs) {
  ConstitutiveModel m("Shared");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  auto acc = m.add_scalar_state_variable(
      "acc", make_expression<scalar_constant>(0.0));
  m.add_scalar_residual_equation(z, z.current - c * trace(eps));
  m.add_scalar_update_equation(acc, acc.previous + sin(z.current));
  m.add_output("stress", sin(z.current) * eps);
  m.add_output("stress2", sin(z.current) * trans(eps));
  m.add_algorithmic_tangent("tangent", "stress", "strain");
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));

  auto const post = h.substr(h.find("const value_type z = m_z.new_value();"));
  EXPECT_EQ(count(post, "std::sin(z)"), 1u) << h;
  auto const writes = post.substr(post.find("m_acc.new_value() ="));
  expect_well_formed(declarations(post), writes, h);
}

// The acceptance case of the issue: every residual and Jacobian of a
// multi-state recipe reads one shared 1/dt.
TEST(ValueCse, ComputeFunctionEmitsInverseTimeStepOnce) {
  ConstitutiveModel m("Multi");
  auto K = m.add_parameter("K", 1.0);
  auto zero = make_expression<scalar_constant>(0.0);
  auto a = m.add_scalar_state_variable("a", zero);
  auto b = m.add_scalar_state_variable("b", zero);
  auto c = m.add_scalar_state_variable("c", zero);
  m.add_scalar_evolution_equation(a, K * a.current);
  m.add_scalar_evolution_equation(b, K);
  m.add_scalar_evolution_equation(c, K * c.current);
  auto const src = m.emit_compute_function();
  EXPECT_EQ(count(src, "std::pow(dt, -1.0)"), 1u) << src;
}

} // namespace numsim::codegen
