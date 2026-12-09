// The estimate of what a law costs to generate, and the laws it refuses.
#include "matlaw_test.h"

#include "cost.h"

#include <iostream>

#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/targets/numsim_material.h>

namespace numsim::codegen::matlaw {

namespace {

using test::read_file;
using test::with_body;

// The estimate for one expression; F and every other name cost one leaf.
detail::cost estimate(std::string const &text) {
  std::vector<detail::token> tokens;
  detail::syntax_tree tree;
  EXPECT_FALSE(detail::tokenize(text, tokens));
  EXPECT_FALSE(detail::parse_tree(text, tokens, tree));
  return detail::estimate_cost(text, tokens, tree, [](std::string_view name) {
    return detail::cost{1.0, name == "F" ? 1.0 : 0.0, 0.0, name == "F"};
  });
}

std::string product(std::size_t factors) {
  std::string e = "(det(F)+1)";
  for (std::size_t i = 2; i <= factors; ++i)
    e += "*(det(F)+" + std::to_string(i) + ")";
  return e;
}

void expect_too_costly(std::string const &text, std::size_t line) {
  auto const r = parse_matlaw(text, "doc.matlaw");
  EXPECT_FALSE(r.ok());
  auto const errors = test::errors_of(r);
  ASSERT_EQ(errors.size(), 1u);
  EXPECT_EQ(errors[0].code, "law-too-costly") << format_diagnostic(errors[0]);
  EXPECT_EQ(errors[0].line, line);
}

} // namespace

TEST(MatlawCost, WhatDoesNotDependOnTheInputCostsNothing) {
  EXPECT_EQ(estimate("a*b + sin(c)/2").second, 0.0);
  EXPECT_FALSE(estimate("a*b + sin(c)/2").varies);
  EXPECT_TRUE(estimate("a*tr(F)").varies);
  EXPECT_GT(estimate("a*tr(F)").first, 0.0);
}

TEST(MatlawCost, GrowsWithTheShapeNotOnlyTheLength) {
  // A sum grows linearly, a product of n factors roughly with n^3.
  auto const sum = [](std::size_t n) {
    std::string e = "det(F)";
    for (std::size_t i = 1; i < n; ++i) e += "+det(F)";
    return e;
  };
  double const s10 = estimate(sum(10)).second, s40 = estimate(sum(40)).second;
  EXPECT_LT(s40, 5.0 * s10);
  EXPECT_GT(s40, 3.0 * s10);
  double const p10 = estimate(product(10)).second,
               p40 = estimate(product(40)).second;
  EXPECT_GT(p40, 12.0 * p10);
  EXPECT_GT(p10, s10);
  // A quotient costs more than the product of the same operands.
  EXPECT_GT(estimate("det(F)/tr(F)").second, estimate("det(F)*tr(F)").second);
  // A function that is linear in its argument adds less than det.
  EXPECT_LT(estimate("tr(F)*tr(F)").second, estimate("det(F)*det(F)").second);
}

// The laws shipped with the project are far below the limit.
TEST(MatlawCost, OrdinaryLawsPass) {
  for (auto const *file :
       {"examples/matlaw/neo_hooke.matlaw", "examples/matlaw/mooney_rivlin.matlaw",
        "examples/matlaw/yeoh.matlaw", "tests/matlaw/all_functions.matlaw",
        "tests/matlaw/awkward_names.matlaw"}) {
    SCOPED_TRACE(file);
    EXPECT_TRUE(parse_matlaw(read_file(file)).ok());
  }
  EXPECT_TRUE(parse_matlaw(with_body("energy = " + product(20) + "\n")).ok());
}

// The parts of the estimate, pinned: a cofactor costs more than a function of
// a number, a projection of a tensor adds a contraction to each derivative.
TEST(MatlawCost, WeightsOfTheParts) {
  auto const parts = [](std::string const &e) {
    auto const c = estimate(e);
    return std::vector<double>{c.size, c.first, c.second};
  };
  EXPECT_EQ(parts("det(F)"), (std::vector<double>{2, 6, 13}));
  EXPECT_EQ(parts("exp(tr(F))"), (std::vector<double>{3, 6, 19}));
  EXPECT_EQ(parts("dev(inv(F))"), (std::vector<double>{3, 9, 25}));
  EXPECT_EQ(parts("tr(F)*det(F)"), (std::vector<double>{5, 16, 37}));
  // Powers and repeated factors are the same thing.
  EXPECT_EQ(parts("tr(F)^3"), parts("tr(F)*tr(F)*tr(F)"));
  EXPECT_EQ(parts("tr(F)^3"), parts("pow(tr(F), 3)"));
  EXPECT_EQ(parts("det(F)/tr(F)"), parts("det(F)*tr(F)^-1"));
  EXPECT_EQ(parts("det(F)*tr(F)/det(F)"), parts("tr(F)"));
}

// A law is refused exactly where its estimate exceeds the limit.
TEST(MatlawCost, TheLimitIsWhereTheEstimateSaysSo) {
  std::size_t factors = 2;
  while (estimate(product(factors + 1)).second <=
         static_cast<double>(limits::derivative_cost))
    ++factors;
  EXPECT_TRUE(
      parse_matlaw(with_body("energy = " + product(factors) + "\n")).ok());
  expect_too_costly(with_body("energy = " + product(factors + 1) + "\n"), 4);
  // The step is small against the limit.
  EXPECT_LT(estimate(product(factors + 1)).second,
            1.5 * static_cast<double>(limits::derivative_cost));
}

// Laws whose stress and tangent would be megabytes of code are refused by
// the check, before anything is differentiated.
TEST(MatlawCost, ExplosiveLawsAreRefused) {
  // A product of 50 factors. With 130 it is too long to be looked at.
  expect_too_costly(with_body("energy = " + product(50) + "\n"), 4);
  test::expect_error(&parse_matlaw,
                     with_body("energy = " + product(130) + "\n"),
                     "expression-too-long", 4, 10);
  // A chain of definitions, each the product of the one before with itself.
  std::string chain = "let a0 = tr(F)\n";
  for (int i = 1; i <= 10; ++i)
    chain += "let a" + std::to_string(i) + " = exp(a" + std::to_string(i - 1) +
             ")*a" + std::to_string(i - 1) + "\n";
  auto const r = parse_matlaw(with_body(chain + "energy = a10\n"));
  EXPECT_FALSE(r.ok());
  auto const errors = test::errors_of(r);
  ASSERT_FALSE(errors.empty());
  EXPECT_EQ(errors[0].code, "law-too-costly");
  // A chain of quotients.
  std::string quotient = "det(F)";
  for (int i = 2; i <= 40; ++i) quotient += "/(tr(F)+" + std::to_string(i) + ")";
  expect_too_costly(with_body("energy = " + quotient + "\n"), 4);
  // An unused definition is not generated, but it is checked like the rest.
  expect_too_costly(
      with_body("let big = " + product(50) + "\nenergy = tr(F)\n"), 4);
}

// The largest product that passes is generated within the bound of the
// library on stress and tangent. It is above the default size limit of
// numsim_matlaw, which --check and --out apply to the generated files.
TEST(MatlawCost, WhatPassesIsGenerated) {
  std::size_t factors = 20;
  while (parse_matlaw(with_body("energy = " + product(factors + 1) + "\n")).ok())
    ++factors;
  EXPECT_LT(factors, 50u);
  auto const r = parse_matlaw(with_body("energy = " + product(factors) + "\n"));
  ASSERT_TRUE(r.ok());
  auto const built = build_model(*r.document);
  ASSERT_TRUE(built.ok());
  std::size_t bytes = 0;
  for (auto const &file : NumSimMaterialTarget{}.emit(*built.model))
    bytes += file.contents.size();
  EXPECT_LT(bytes, 2u * 1024u * 1024u);
  std::cout << "  " << factors << " factors pass: " << bytes << " bytes\n";
}

} // namespace numsim::codegen::matlaw
