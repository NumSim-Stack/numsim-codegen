// The expression language of a material law below the types: tokens,
// precedence, and the value of what is made of numbers only.
#include "expression.h"

#include <numsim_codegen/matlaw/document.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <string>

namespace numsim::codegen::matlaw::detail {

namespace {

// The value of an expression of numbers, or NaN if it does not read.
double value_of(std::string const &text) {
  std::vector<token> tokens;
  syntax_tree tree;
  if (tokenize(text, tokens) || tokens.empty() || check_shape(text, tokens) ||
      parse_tree(text, tokens, tree))
    return std::nan("");
  auto const &constant = tree.nodes[tree.root].constant;
  return constant ? *constant : std::nan("");
}

// The mistake in an expression as "code@offset", or "" if it reads.
std::string mistake_in(std::string const &text) {
  std::vector<token> tokens;
  syntax_tree tree;
  auto bad = tokenize(text, tokens);
  if (!bad && !tokens.empty()) bad = check_shape(text, tokens);
  if (!bad && !tokens.empty()) bad = parse_tree(text, tokens, tree);
  if (!bad && !tokens.empty()) bad = check_constants(text, tokens, tree);
  return bad ? std::string(bad->code) + "@" + std::to_string(bad->offset)
             : std::string();
}

} // namespace

// Precedence and associativity of format version 1. A file of that version
// means the same with every later reader.
TEST(MatlawExpression, Precedence) {
  EXPECT_EQ(value_of("1 + 2*3"), 7.0);
  EXPECT_EQ(value_of("(1 + 2)*3"), 9.0);
  EXPECT_EQ(value_of("2*3^2"), 18.0);
  EXPECT_EQ(value_of("-2^2"), -4.0);     // -(2^2)
  EXPECT_EQ(value_of("(-2)^2"), 4.0);
  EXPECT_EQ(value_of("2^3^2"), 512.0);   // 2^(3^2)
  EXPECT_EQ(value_of("(2^3)^2"), 64.0);
  EXPECT_EQ(value_of("2^-1"), 0.5);
  EXPECT_EQ(value_of("2^-3^2"), std::pow(2.0, -9.0)); // 2^(-(3^2))
  EXPECT_EQ(value_of("2^-1*4"), 2.0);    // (2^-1)*4
  EXPECT_EQ(value_of("8/4/2"), 1.0);     // (8/4)/2
  EXPECT_EQ(value_of("8/4*2"), 4.0);     // (8/4)*2
  EXPECT_EQ(value_of("2/3"), 2.0 / 3.0); // real division
  EXPECT_EQ(value_of("7/2"), 3.5);
  EXPECT_EQ(value_of("1 - 2 - 3"), -4.0); // (1 - 2) - 3
  EXPECT_EQ(value_of("1 - -2"), 3.0);
  EXPECT_EQ(value_of("--2"), 2.0);
  EXPECT_EQ(value_of("-2*3"), -6.0);
  EXPECT_EQ(value_of("2*-3"), -6.0);
  EXPECT_EQ(value_of("-2*-3"), 6.0);
  EXPECT_EQ(value_of("6/-3"), -2.0);
  EXPECT_EQ(value_of("2 - 3*4 + 10/5^2"), 2.0 - 12.0 + 10.0 / 25.0);
  EXPECT_EQ(value_of("pow(2, 3)^2"), 64.0);
  EXPECT_EQ(value_of("-pow(2, 2)"), -4.0);
  EXPECT_EQ(value_of("2^pow(3, 2)"), 512.0);
}

TEST(MatlawExpression, Numbers) {
  EXPECT_EQ(value_of("12"), 12.0);
  EXPECT_EQ(value_of("1.5"), 1.5);
  EXPECT_EQ(value_of("2."), 2.0);
  EXPECT_EQ(value_of(".5"), 0.5);
  EXPECT_EQ(value_of("1e3"), 1000.0);
  EXPECT_EQ(value_of("2.5E-2"), 0.025);
  EXPECT_EQ(value_of("1e+2"), 100.0);
  EXPECT_EQ(value_of("1e3 - 1"), 999.0);
  EXPECT_EQ(mistake_in("1e"), "invalid-number@0");
  EXPECT_EQ(mistake_in("1e+"), "invalid-number@0");
  EXPECT_EQ(mistake_in("2x"), "invalid-number@0");
  EXPECT_EQ(mistake_in("1.2.3"), "invalid-number@0");
  EXPECT_EQ(mistake_in("3 + 1e999"), "invalid-number@4");
  EXPECT_EQ(mistake_in("0x10"), "invalid-number@0");
  // A sign is an operator, and there is no '+' sign.
  EXPECT_EQ(mistake_in("+1"), "invalid-expression@0");
  EXPECT_EQ(mistake_in("2*+1"), "invalid-expression@2");
}

TEST(MatlawExpression, NumbersWithoutExponent) {
  std::mt19937_64 gen(172);
  std::vector<double> values{0.0, 1.0, 0.1, 1e300, 1e-300, 5e-324,
                             1.7976931348623157e308, 1.0 / 3.0, 1e22, 1e23};
  for (int i = 0; i < 2000; ++i) {
    std::uint64_t const bits = gen() & 0x7FFFFFFFFFFFFFFFULL;
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof v);
    if (std::isfinite(v)) values.push_back(v);
  }
  for (double const v : values) {
    std::string const text = plain_number(v);
    EXPECT_EQ(text.find_first_of("eE"), std::string::npos) << text;
    EXPECT_EQ(value_of(text), v) << text;
  }
}

TEST(MatlawExpression, Functions) {
  EXPECT_EQ(value_of("sqrt(16)"), 4.0);
  EXPECT_EQ(value_of("abs(-3)"), 3.0);
  EXPECT_EQ(value_of("sign(-3) + sign(0) + sign(2)"), 0.0);
  EXPECT_EQ(value_of("max(2, 3) - min(2, 3)"), 1.0);
  EXPECT_EQ(value_of("pow(2, 10)"), 1024.0);
  EXPECT_EQ(value_of("log10(1000)"), 3.0);
  EXPECT_EQ(value_of("exp(0) + log(1) + sin(0) + cos(0) + tan(0)"), 2.0);
  EXPECT_EQ(value_of("asin(0) + acos(1) + atan(0) + sinh(0) + tanh(0)"), 0.0);
  EXPECT_EQ(value_of("cosh(0) + asinh(0) + acosh(1) + atanh(0)"), 1.0);
  // What is not a function of numbers has no value here.
  EXPECT_TRUE(std::isnan(value_of("tr(2)")));
  EXPECT_TRUE(std::isnan(value_of("sqrt(1, 2)")));
  EXPECT_TRUE(std::isnan(value_of("2*x")));
}

TEST(MatlawExpression, Shape) {
  EXPECT_EQ(mistake_in("f(x) + 2*(a - b)^-c/d"), "");
  EXPECT_EQ(mistake_in("inner_product(A, [2], B, [1, 2])"), "");
  EXPECT_EQ(mistake_in("a +"), "invalid-expression@2");
  EXPECT_EQ(mistake_in("a + (b"), "invalid-expression@4");
  EXPECT_EQ(mistake_in("a) + b"), "invalid-expression@1");
  EXPECT_EQ(mistake_in("f(a]"), "invalid-expression@3");
  EXPECT_EQ(mistake_in("a b"), "invalid-expression@2");
  EXPECT_EQ(mistake_in("a + * b"), "invalid-expression@4");
  EXPECT_EQ(mistake_in("f()"), "invalid-expression@2");
  EXPECT_EQ(mistake_in("f(a,)"), "invalid-expression@4");
  EXPECT_EQ(mistake_in("f(a b)"), "invalid-expression@4");
  EXPECT_EQ(mistake_in("(a)(b)"), "invalid-expression@3");
  EXPECT_EQ(mistake_in("2 3"), "invalid-expression@2");
  EXPECT_EQ(mistake_in("[1]"), "invalid-expression@0");
  EXPECT_EQ(mistake_in("f([])"), "invalid-expression@3");
  EXPECT_EQ(mistake_in("f([1.5])"), "invalid-expression@3");
  EXPECT_EQ(mistake_in("f([a])"), "invalid-expression@3");
  EXPECT_EQ(mistake_in("f([1 2])"), "invalid-expression@5");
  EXPECT_EQ(mistake_in("a ^ ^ b"), "invalid-expression@4");
  EXPECT_EQ(mistake_in("a < b"), "invalid-character@2");
  EXPECT_EQ(mistake_in("a{rank=2}"), "invalid-character@1");
  EXPECT_EQ(mistake_in("a; b"), "invalid-character@1");
}

TEST(MatlawExpression, ConstantsThatAreNotNumbers) {
  EXPECT_EQ(mistake_in("x/0"), "division-by-zero@1");
  EXPECT_EQ(mistake_in("x/(2 - 2)"), "division-by-zero@1");
  EXPECT_EQ(mistake_in("x*(0/0)"), "division-by-zero@4");
  EXPECT_EQ(mistake_in("1/0 - 1/0"), "division-by-zero@1");
  EXPECT_EQ(mistake_in("x + pow(10, 400)"), "non-finite-constant@4");
  EXPECT_EQ(mistake_in("x + 10^400"), "non-finite-constant@6");
  EXPECT_EQ(mistake_in("0*log(0)*x"), "non-finite-constant@2");
  EXPECT_EQ(mistake_in("sqrt(-1)"), "non-finite-constant@0");
  EXPECT_EQ(mistake_in("0^-1"), "non-finite-constant@1");
  EXPECT_EQ(mistake_in("1e308*10"), "non-finite-constant@5");
  // The first one in the text is the one reported.
  EXPECT_EQ(mistake_in("log(0) + x/0"), "non-finite-constant@0");
  EXPECT_EQ(mistake_in("x/0 + log(0)"), "division-by-zero@1");
  EXPECT_EQ(mistake_in("0/2 + x/1e-300 + 2^0.5"), "");
}

TEST(MatlawExpression, IntegerConstants) {
  auto const integer = [](std::string const &text) {
    std::vector<token> tokens;
    syntax_tree tree;
    EXPECT_FALSE(tokenize(text, tokens));
    EXPECT_FALSE(parse_tree(text, tokens, tree));
    return is_integer_constant(tree.nodes[tree.root]);
  };
  EXPECT_TRUE(integer("2"));
  EXPECT_TRUE(integer("-3"));
  EXPECT_TRUE(integer("2.0"));
  EXPECT_TRUE(integer("4/2"));
  EXPECT_TRUE(integer("(1 + 1)"));
  EXPECT_FALSE(integer("1/2"));
  EXPECT_FALSE(integer("0.5"));
  EXPECT_FALSE(integer("a"));
  EXPECT_FALSE(integer("2*a"));
}

// The nesting of an expression is what a recursive parser spends on it.
TEST(MatlawExpression, Nesting) {
  auto const deepest = [](std::string const &text) {
    std::vector<token> tokens;
    EXPECT_FALSE(tokenize(text, tokens));
    std::size_t depth = 0;
    for (auto const cost : nesting_costs(text, tokens))
      depth = std::max(depth, cost);
    return depth;
  };
  EXPECT_EQ(deepest("a + b*c"), 0u);
  EXPECT_EQ(deepest("(a)"), 1u);
  EXPECT_EQ(deepest("f(g(a), (b))"), 2u);
  EXPECT_EQ(deepest("---a"), 3u);
  EXPECT_EQ(deepest("a^b^c^d"), 3u);
  EXPECT_EQ(deepest("a^b + c^d"), 1u);
  EXPECT_EQ(deepest("-(-(a))"), 4u);
  EXPECT_EQ(deepest("f([1, 2])"), 2u);
  // The tree is built by recursion, and the limit on nesting bounds it.
  std::string deep(limits::nesting, '(');
  deep += "a" + std::string(limits::nesting, ')');
  EXPECT_EQ(deepest(deep), limits::nesting);
  EXPECT_EQ(mistake_in(deep), "");
}

} // namespace numsim::codegen::matlaw::detail
