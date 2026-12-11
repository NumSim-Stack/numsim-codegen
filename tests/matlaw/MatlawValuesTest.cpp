// The numbers a law computes, judged on what numsim-cas makes of it: constants
// it merges and divisors it keeps.
#include "matlaw_test.h"

#include <numsim_codegen/matlaw/matlaw.h>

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

} // namespace

// Constants that only numsim-cas brings together, and functions of numbers
// outside their domain.
TEST(MatlawValues, ConstantsAsNumsimCasComputesThem) {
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
// when numsim-cas does not see it: they are evaluated at integer-valued F,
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

} // namespace numsim::codegen::matlaw
