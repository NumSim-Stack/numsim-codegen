// The types of the expressions of a material law: what the numsim-cas parser
// makes of them, and the energy.
#include "matlaw_test.h"

#include <numsim_codegen/matlaw/matlaw.h>

namespace numsim::codegen::matlaw {

namespace {

using test::with_body;

void expect_error(std::string const &text, std::string_view code,
                  std::size_t line, std::size_t column) {
  test::expect_error(&parse_matlaw, text, code, line, column);
}

law expect_ok(std::string const &text) {
  return test::expect_ok(&parse_matlaw, text);
}

} // namespace

TEST(MatlawTyping, TypeErrorsKeepTheirPosition) {
  // Errors of the numsim-cas parser, mapped to the document.
  expect_error(with_body("energy = tr(F, F)\n"), "invalid-expression", 4, 10);
  expect_error(with_body("energy = tr(F) + sin(det(F))\n"), "invalid-expression",
               4, 18);
  // tensor*tensor is refused by the parser at the operator.
  expect_error(with_body("let C = trans(F)*F\nenergy = tr(C)\n"),
               "invalid-expression", 4, 17);
  // On a continuation line.
  expect_error(with_body("energy = tr(F) \\\n   + det(F) \\\n   + 2 3\n"),
               "invalid-expression", 6, 8);
  // Behind a name that stands for a scalar function of F (rewritten for the
  // parser): the column is the one of the document.
  expect_error(with_body("let I1 = tr(F)\nlet J = det(F)\n"
                         "energy = I1*J + I1 J\n"),
               "invalid-expression", 6, 20);
  expect_error(with_body("let I1 = tr(F)\nenergy = I1 + I1*F\n"),
               "invalid-expression", 5, 17);
  // Errors of the expression constructors carry no position of their own.
  expect_error(with_body("energy = tr(inner_product(F, [5], F, [1]))\n"),
               "invalid-expression", 4, 10);
  expect_error(with_body("let a = F + tr(F)\nenergy = tr(F)\n"),
               "invalid-expression", 4, 10);
}

TEST(MatlawTyping, EnergyType) {
  expect_error(with_body("energy = trans(F)\n"), "energy-not-scalar", 4, 10);
  expect_error(with_body("let C = inner_product(trans(F), [2], F, [1])\n"
                         "energy = C\n"),
               "energy-not-scalar", 5, 10);
  expect_error(with_body("parameter a = 1\nenergy = 2*a\n"),
               "energy-independent-of-input", 5, 10);
  expect_error(with_body("energy = tr(identity_tensor(3, 2))\n"),
               "energy-independent-of-input", 4, 10);
  expect_error(with_body("energy = tr(F) - tr(F)\n"),
               "energy-independent-of-input", 4, 10);
  // A mistake elsewhere is reported alone.
  expect_error(with_body("parameter a = 1\nenergy = a*nope\n"),
               "undefined-name", 5, 12);
}

TEST(MatlawTyping, FunctionsOfTensors) {
  expect_error(with_body("energy = tr(log(F))\n"), "unsupported-function", 4, 13);
  expect_error(with_body("let C = inner_product(trans(F), [2], F, [1])\n"
                         "energy = dot(sqrt(C))\n"),
               "unsupported-function", 5, 14);
  expect_error(with_body("energy = tr(exp(F - trans(F)))\n"),
               "unsupported-function", 4, 13);
  // A power of a tensor has no spelling; second_invariant is left out because
  // its derivative needs one.
  expect_error(with_body("energy = tr(pow(F, 2))\n"), "invalid-expression", 4,
               13);
  expect_error(with_body("energy = tr(F^2)\n"), "invalid-expression", 4, 14);
  // A contraction to a scalar uses every index of both tensors.
  (void)expect_ok(with_body("energy = dot_product(F, [1, 2], F, [2, 1])*tr(F)\n"));
  expect_error(with_body("energy = dot_product(F, [1], F, [1])\n"),
               "invalid-expression", 4, 10);
}

} // namespace numsim::codegen::matlaw
