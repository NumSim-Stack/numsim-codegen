// The numbers a law computes, judged on what TensCAS makes of it: constants
// it merges, divisors it keeps, and what the derivatives add.
#include "matlaw_test.h"

#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/targets/numsim_material.h>

#include <regex>

namespace numsim::codegen::matlaw {

namespace {

using test::errors_of;
using test::with_body;

// Refused by parse_matlaw with `code` on `line`.
void expect_refused(std::string const &body, std::string_view code,
                    std::size_t line) {
  SCOPED_TRACE(body);
  auto const r = parse_matlaw(with_body(body), "doc.matlaw");
  EXPECT_FALSE(r.ok());
  auto const errors = errors_of(r);
  ASSERT_EQ(errors.size(), 1u);
  EXPECT_EQ(errors[0].code, code) << format_diagnostic(errors[0]);
  EXPECT_EQ(errors[0].line, line) << format_diagnostic(errors[0]);
  EXPECT_FALSE(errors[0].message.empty());
}

// Generated: the files, which must hold no number that is not finite.
std::string generate(std::string const &body) {
  auto const r = parse_matlaw(with_body(body), "doc.matlaw");
  EXPECT_TRUE(r.ok()) << body;
  if (!r.ok()) return {};
  auto const built = build_model(*r.document, "doc.matlaw");
  EXPECT_TRUE(built.ok()) << body;
  if (!built.ok()) return {};
  std::string all;
  for (auto const &f : NumSimMaterialTarget{}.emit(*built.model))
    all += f.contents;
  return all;
}

} // namespace

// Constants that only TensCAS brings together, and functions of numbers
// outside their domain.
TEST(MatlawValues, ConstantsAsTensCASComputesThem) {
  expect_refused("energy = tr(F)*exp(709)*exp(709)\n", "non-finite-constant", 4);
  expect_refused("let a = tr(F) - tr(F) + 1000\nenergy = tr(F) + exp(a)\n",
                 "non-finite-constant", 5);
  expect_refused("let z = det(F) - det(F)\nenergy = tr(F)/(z + 0)\n",
                 "division-by-zero", 5);
  expect_refused("energy = tr(F) + log(tr(identity_tensor(3, 2)) - 4)\n",
                 "non-finite-constant", 4);
  expect_refused("energy = tr(F)*log(tr(identity_tensor(3, 2)) - 6)\n",
                 "non-finite-constant", 4);
  expect_refused(
      "energy = tr(F)*sqrt(1 - first_invariant(identity_tensor(3, 2)))\n",
      "non-finite-constant", 4);
  expect_refused("energy = tr(F)*tr(identity_tensor(3, 2))^1000\n",
                 "non-finite-constant", 4);
  expect_refused("energy = det(1e200*F)\n", "non-finite-constant", 4);
  expect_refused("energy = tr(F)*pow(1 - tr(identity_tensor(3, 2))/1.5, 1.5)\n",
                 "non-finite-constant", 4);
  expect_refused("energy = tr(F)*exp(tr(identity_tensor(3, 2))*2e7/3)\n",
                 "non-finite-constant", 4);
  // Also in a definition the energy does not use.
  expect_refused("let unused = exp(tr(identity_tensor(3, 2))*300)\n"
                 "energy = tr(F)\n",
                 "non-finite-constant", 4);
}

// A divisor or the argument of a logarithm that is zero whatever F is, also
// when TensCAS does not see it: they are evaluated at integer-valued F,
// where such an expression comes out as exactly 0.
TEST(MatlawValues, ZeroWhateverFIs) {
  expect_refused("energy = tr(F)/tr(skew(F))\n", "division-by-zero", 4);
  expect_refused("energy = tr(F)/tr(dev(F))\n", "division-by-zero", 4);
  expect_refused("energy = tr(F)*tr(dev(F))^-2\n", "division-by-zero", 4);
  expect_refused("energy = tr(F) + log(tr(skew(F)))\n", "non-finite-constant",
                 4);
  expect_refused("parameter p = 2\nlet s = p*tr(skew(F))\nenergy = tr(F)/s\n",
                 "division-by-zero", 6);
  expect_refused("energy = tr(inv(dev(F) + vol(F) - F)) + tr(F)\n",
                 "division-by-zero", 4);
  // Where an inverse inside meets a singular F, the rest is still zero.
  expect_refused("energy = tr(F)/(tr(inv(F))*tr(skew(F)))\n",
                 "division-by-zero", 4);
  expect_refused("energy = dot(F) + log(tr(inv(F))*tr(skew(F)))\n",
                 "non-finite-constant", 4);
  // Zero at some F is not zero whatever F is.
  EXPECT_TRUE(parse_matlaw(with_body("energy = tr(F)/det(F) + log(det(F)) + "
                                     "1/(tr(F) - 3) + tr(inv(sym(F)))\n"))
                  .ok());
}

// A refused expression is freed while the check goes on with the next one; what
// was learnt of its nodes must not be taken for the nodes that reuse their
// memory.
TEST(MatlawValues, ARefusedExpressionLeavesNothingBehind) {
  for (int i = 0; i < 20; ++i) {
    std::string const step = std::to_string(i + 2);
    expect_refused("parameter p0 = 3.4\nlet A0 = sym(F)\n"
                   "let q0 = -tr(identity_tensor(3, 2))/2.25\n"
                   "let q1 = pow(q0, q0)/sqrt(2) + pow((p0)^-1, " + step + ")\n"
                   "let q2 = (pow(q0, det(A0)))^10 + det(A0 + A0)\n"
                   "energy = tr(F) + q2\n",
                   "non-finite-constant", 7);
  }
}

// What the parameters compute at their defaults: a warning, as a law may be
// meant for other values.
TEST(MatlawValues, DefaultsOutsideTheDomain) {
  for (auto const *body :
       {"parameter p = 0\nenergy = tr(F)/p\n",
        "parameter p = 2\nenergy = tr(F)*asin(p)\n",
        "parameter p = -1\nlet q = sqrt(p)\nenergy = q*tr(F)\n",
        "parameter p = 0\nenergy = tr(F)*pow(p, -1)\n",
        // Zero whatever F is, with the parameters at their defaults.
        "parameter p = 1\nenergy = tr(F)/((p - 1)*dot(F))\n",
        "parameter p = 1\nenergy = tr(F)/(dot(F) - p*dot(F))\n",
        "parameter p = 1\nenergy = tr(inv(F - F*p))*tr(F)\n",
        // A singular tensor to invert is never inverted.
        "parameter p = 0\nlet A = inv(inner_product(identity_tensor(3, 2)*p, "
        "[2], identity_tensor(3, 2), [1]))\nenergy = tr(F)\n"}) {
    auto const r = parse_matlaw(with_body(body), "doc.matlaw");
    ASSERT_TRUE(r.ok()) << body;
    bool defaults = false;
    for (auto const &d : r.diagnostics)
      defaults = defaults || (d.code == "unguarded-domain" &&
                              d.message.find("default") != std::string::npos);
    EXPECT_TRUE(defaults) << body;
  }
}

// What the derivatives add is checked when stress and tangent are derived: a
// diagnostic, never a number the emitter cannot write. The derivative of c^x
// holds log(c); differentiating a finite coefficient times dot(F) can overflow
// the doubled coefficient even though every primal constant is finite.
TEST(MatlawValues, DerivativesHaveFiniteConstants) {
  for (auto const &[body, code] :
       std::vector<std::pair<std::string_view, std::string_view>>{
           {"energy = pow(tr(identity_tensor(3, 2)) - 4, tr(F))\n",
            "non-finite-constant"},
           {"energy = tr(F) + pow(tr(identity_tensor(3, 2)) - 5, det(F))\n",
            "non-finite-constant"},
           {"energy = 1e308*dot(F)\n", "non-finite-constant"},
           {"energy = tr(F)^1e200 + exp(1e200*tr(F)) + 1e308*det(F)^3\n",
            "non-finite-constant"}}) {
    SCOPED_TRACE(body);
    auto const r = parse_matlaw(with_body(std::string(body)), "doc.matlaw");
    ASSERT_TRUE(r.ok());
    auto const built = build_model(*r.document, "doc.matlaw");
    ASSERT_FALSE(built.ok());
    auto const errors = test::errors_of(parse_result{std::nullopt, built.diagnostics});
    ASSERT_EQ(errors.size(), 1u);
    EXPECT_EQ(errors[0].code, code) << format_diagnostic(errors[0]);
    EXPECT_TRUE(errors[0].message.starts_with("in the derived stress"));
  }
}

// trace(skew(F)) is identically zero. Its retained primal operations must
// contribute zero to stress and tangent, without a spurious 0/0 diagnostic.
TEST(MatlawValues, ZeroSkewTraceDoesNotChangeDerivedStressAndTangent) {
  auto const baseline = parse_matlaw(
      with_body("parameter mu = 1\nenergy = mu*dot(F)\n"), "doc.matlaw");
  auto const zero_term = parse_matlaw(
      with_body(
          "parameter mu = 1\nenergy = mu*dot(F) + sqrt(tr(skew(F))^2 + 0)\n"),
      "doc.matlaw");
  ASSERT_TRUE(baseline.ok());
  ASSERT_TRUE(zero_term.ok());
  auto const baseline_model = build_model(*baseline.document, "doc.matlaw");
  auto const zero_term_model = build_model(*zero_term.document, "doc.matlaw");
  ASSERT_TRUE(baseline_model.ok());
  ASSERT_TRUE(zero_term_model.ok());
  ASSERT_EQ(baseline_model.model->outputs().size(), 2u);
  ASSERT_EQ(zero_term_model.model->outputs().size(), 2u);
  ASSERT_EQ(baseline_model.model->outputs()[1].name, stress_name);
  ASSERT_EQ(zero_term_model.model->outputs()[1].name, stress_name);
  ASSERT_EQ(baseline_model.model->tensor_symbol_map().size(), 1u);
  ASSERT_EQ(zero_term_model.model->tensor_symbol_map().size(), 1u);
  ASSERT_EQ(baseline_model.model->tensor_symbol_map().front().first, input_name);
  ASSERT_EQ(zero_term_model.model->tensor_symbol_map().front().first, input_name);
  using tensor_h = tenscas::expression_holder<tenscas::tensor_expression>;
  auto const baseline_stress =
      std::get<tensor_h>(baseline_model.model->outputs()[1].expr);
  auto const zero_term_stress =
      std::get<tensor_h>(zero_term_model.model->outputs()[1].expr);
  EXPECT_TRUE(baseline_stress == zero_term_stress);
  EXPECT_TRUE(
      tenscas::diff(baseline_stress,
                baseline_model.model->tensor_symbol_map().front().second) ==
      tenscas::diff(zero_term_stress,
                zero_term_model.model->tensor_symbol_map().front().second));
  EXPECT_FALSE(NumSimMaterialTarget{}.emit(*zero_term_model.model).empty());
}

// What the derivatives compute at the defaults of the parameters: a warning,
// as for the law itself. Here the stress is 0/0 whatever F is.
TEST(MatlawValues, DerivativesAtTheDefaults) {
  for (auto const *body :
       {"parameter p = 0\nenergy = dot(F) + sqrt(p*dot(F))\n",
        "parameter p = 1\nenergy = dot(F) + sqrt((p - 1)^2*dot(F))\n"}) {
    SCOPED_TRACE(body);
    auto const r = parse_matlaw(with_body(body), "doc.matlaw");
    ASSERT_TRUE(r.ok());
    auto const built = build_model(*r.document, "doc.matlaw");
    ASSERT_TRUE(built.ok());
    bool warned = false;
    for (auto const &d : built.diagnostics)
      warned = warned ||
               (d.level == severity::warning &&
                d.code == "unguarded-domain" &&
                d.message.starts_with("in the derived stress or tangent: with "
                                      "the default values of its parameters"));
    EXPECT_TRUE(warned);
  }
}

// What passes is generated with finite numbers only.
TEST(MatlawValues, WhatPassesHasFiniteNumbers) {
  std::regex const bad(R"(\b(inf|nan|INFINITY|NAN)\b)");
  for (auto const *body :
       {"energy = tr(F)*exp(700)*exp(8)\n",
        "let a = tr(F) - tr(F) + 700\nenergy = tr(F) + exp(a)\n",
        "energy = tr(F) + log(tr(identity_tensor(3, 2)) - 2)\n",
        "energy = tr(F)*tr(identity_tensor(3, 2))^600\n",
        "parameter p = 1\nenergy = tr(F)/p + asin(p/2)*det(F)\n",
        // The large primal terms can overflow for some inputs, but the
        // coefficients folded into their derivatives must remain finite.
        "energy = tr(F)^1e150 + exp(1e150*tr(F)) + 1e300*det(F)^3\n",
        // At the larger probes the power swallows the small term.
        "let q0 = 2 - pow(2*det(F), 6) - (3 - tr(F))\n"
        "let q1 = dot_product(F, [1, 2], sym(F), [2, 1]) - q0\n"
        "energy = (q0 + q1)^-1 + tr(F)\n"}) {
    SCOPED_TRACE(body);
    auto const code = generate(body);
    EXPECT_FALSE(code.empty());
    std::smatch m;
    EXPECT_FALSE(std::regex_search(code, m, bad)) << m.str();
  }
}

} // namespace numsim::codegen::matlaw
