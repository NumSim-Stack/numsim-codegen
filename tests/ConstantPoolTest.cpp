// Values that read no symbol are hoisted out of generated callbacks into
// members of the generated class, one member per distinct value.

#include <numsim_codegen/code_emit/code_emit_pipeline.h>
#include <numsim_codegen/code_emit/constant_pool.h>
#include <numsim_codegen/numsim_codegen.h>

#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/identity_tensor.h>
#include <numsim_cas/tensor/projection_tensor.h>
#include <numsim_cas/tensor/sequence.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <gtest/gtest.h>

#include <map>
#include <set>
#include <string>

namespace numsim::codegen {
namespace {

using namespace numsim::cas;

auto header_of(std::vector<EmittedFile> const &files) -> std::string {
  for (auto const &f : files)
    if (f.kind == EmittedFile::Kind::Header)
      return f.contents;
  return {};
}

// The body of `void <name>()` in a generated header.
auto callback(std::string const &h, std::string const &name) -> std::string {
  auto const begin = h.find("void " + name + "() {");
  return h.substr(begin, h.find("\n  }\n", begin) - begin);
}

auto identity4() {
  return make_expression<identity_tensor>(std::size_t{3}, std::size_t{4});
}

} // namespace

TEST(ConstantPool, HoistsSymbolFreeStatementsAndRenamesTheirUses) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto mu = make_expression<scalar>("mu");
  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  ctx.register_symbol_tensor(F, "F");
  ctx.register_symbol_scalar(mu, "m_mu");
  auto const half = make_expression<scalar_constant>(0.5);
  // half * I4 is constant; the sum with F ⊗ F and its product with mu are not.
  auto rhs = p.tensor().apply(mu * (half * identity4() + otimes(F, F)));

  ConstantPool pool({"c0"});
  auto const renames = pool.hoist(ctx);
  rhs = ConstantPool::rename(rhs, renames);

  auto const &members = pool.members();
  ASSERT_EQ(members.size(), 2u);
  EXPECT_EQ(members[0].name, "m_c1"); // c0 is taken
  EXPECT_EQ(members[0].rank, 4u);
  EXPECT_EQ(members[0].rhs, "tmech::otimesu(tmech::eye<double, 3, 2>(), "
                            "tmech::eye<double, 3, 2>())");
  EXPECT_EQ(members[1].rhs, "0.5 * m_c1");
  auto const src = ctx.render_statements();
  EXPECT_EQ(src.find("eye"), std::string::npos) << src;
  EXPECT_NE(src.find("m_c2"), std::string::npos) << src;
  EXPECT_NE(src.find("m_mu"), std::string::npos) << src;
}

TEST(ConstantPool, ParameterExpressionsStayInTheCallback) {
  // set_parameter can change a parameter after construction.
  auto mu = make_expression<scalar>("mu");
  CodeGenContext ctx;
  CodeEmitPipeline p(ctx);
  ctx.register_symbol_scalar(mu, "m_mu");
  auto const rhs =
      p.scalar().apply(make_expression<scalar_constant>(2.0) * sin(mu));
  ConstantPool pool({});
  EXPECT_TRUE(pool.hoist(ctx).empty());
  EXPECT_TRUE(pool.members().empty());
  EXPECT_EQ(ctx.temporary_count(), 2u) << rhs;
}

TEST(ConstantPool, EqualConstantsOfTwoCallbacksShareOneMember) {
  ConstantPool pool({});
  for (int i = 0; i < 2; ++i) {
    auto F = make_expression<tensor>("F", 3, 2);
    CodeGenContext ctx;
    CodeEmitPipeline p(ctx);
    ctx.register_symbol_tensor(F, "F");
    auto const emitted = p.tensor().apply(identity4() + otimes(F, F));
    auto const rhs = ConstantPool::rename(emitted, pool.hoist(ctx));
    EXPECT_NE(ctx.render_statements().find("m_c0"), std::string::npos)
        << rhs << "\n"
        << ctx.render_statements();
  }
  EXPECT_EQ(pool.members().size(), 1u);
}

TEST(ConstantPool, RenameTouchesWholeIdentifiersOnly) {
  std::map<std::string, std::string> const renames{{"t1", "m_c0"}};
  EXPECT_EQ(ConstantPool::rename("t1 * t10 + at1 - 1.0e1 * t1", renames),
            "m_c0 * t10 + at1 - 1.0e1 * m_c0");
}

TEST(ConstantPool, StatelessMaterialHoistsIdentityConstants) {
  ConstitutiveModel m("NeoHooke");
  auto mu = m.add_parameter("mu", 4.0);
  auto lambda = m.add_parameter("lambda", 7.5);
  auto F = m.add_tensor_input("deformation_gradient", 3, 2,
                              roles::DeformationGradient);
  auto const C = inner_product(trans(F), sequence{2}, F, sequence{1});
  auto const lnJ = log(det(F));
  auto const two = make_expression<scalar_constant>(2.0);
  auto const psi =
      mu / two * (trace(C) - 3.0) - mu * lnJ + lambda / two * pow(lnJ, two);
  m.add_hyperelastic_potential("stress", psi, F, "tangent");
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));

  auto const body = callback(h, "compute");
  EXPECT_EQ(body.find("tmech::eye"), std::string::npos) << body;
  EXPECT_EQ(body.find("std::pow(2.0"), std::string::npos) << body;
  EXPECT_NE(h.find("  tmech::tensor<value_type, 3, 2> const m_c"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("  tmech::tensor<value_type, 3, 4> const m_c"),
            std::string::npos)
      << h;
  EXPECT_NE(h.find("  value_type const m_c"), std::string::npos) << h;
  // Parameters are read on every call.
  EXPECT_NE(body.find("m_mu"), std::string::npos) << body;
}

TEST(ConstantPool, RateMaterialSharesConstantsAcrossCallbacks) {
  ConstitutiveModel m("RateWithTangent");
  auto c = m.add_parameter("c", 2.0);
  auto eps = m.add_tensor_input("strain", 3, 2, roles::Strain);
  auto z =
      m.add_scalar_state_variable("z", make_expression<scalar_constant>(0.0));
  auto const I =
      make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  m.add_scalar_evolution_equation(z, -c * z.current);
  m.add_output("stress", z.current * dev(eps), roles::Stress);
  m.add_algorithmic_tangent("tangent", "stress", "strain");
  m.add_output("shifted", eps + I);
  m.add_output("scaled", z.current * eps + I);
  auto const h = header_of(NumSimMaterialTarget{}.emit(m));
  for (auto const *name :
       {"update_stress", "update_tangent", "update_shifted", "update_scaled"})
    EXPECT_EQ(callback(h, name).find("tmech::eye"), std::string::npos)
        << callback(h, name);
  // Each distinct constant is one member.
  std::set<std::string> rhs;
  for (auto pos = h.find(" const m_c"); pos != std::string::npos;
       pos = h.find(" const m_c", pos + 1)) {
    auto const eq = h.find(" = ", pos);
    EXPECT_TRUE(rhs.insert(h.substr(eq, h.find(";\n", eq) - eq)).second) << h;
  }
  EXPECT_TRUE(rhs.contains(" = tmech::eye<double, 3, 2>()")) << h;
}

} // namespace numsim::codegen
