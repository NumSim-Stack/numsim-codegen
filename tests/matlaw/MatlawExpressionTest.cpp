// The expression language of a material law below the types: tokens, the
// shape of brackets, and nesting.
#include "expression.h"

#include <gtest/gtest.h>

#include <string>

namespace numsim::codegen::matlaw::detail {

namespace {

// True for an expression that is one number.
bool is_number(std::string const &text) {
  std::vector<token> tokens;
  return !tokenize(text, tokens) && tokens.size() == 1 &&
         tokens[0].what == token::kind::number && tokens[0].end == text.size();
}

// The mistake in an expression as "code@offset", or "" if its tokens and
// brackets are good.
std::string mistake_in(std::string const &text) {
  std::vector<token> tokens;
  auto bad = tokenize(text, tokens);
  if (!bad && !tokens.empty()) bad = check_shape(text, tokens);
  return bad ? std::string(bad->code) + "@" + std::to_string(bad->offset)
             : std::string();
}

} // namespace

TEST(MatlawExpression, Numbers) {
  for (auto const *number : {"12", "1.5", "2.", ".5", "1e3", "2.5E-2", "1e+2"})
    EXPECT_TRUE(is_number(number)) << number;
  EXPECT_EQ(mistake_in("1e"), "invalid-number@0");
  EXPECT_EQ(mistake_in("1e+"), "invalid-number@0");
  EXPECT_EQ(mistake_in("2x"), "invalid-number@0");
  EXPECT_EQ(mistake_in("1.2.3"), "invalid-number@0");
  EXPECT_EQ(mistake_in("3 + 1e999"), "invalid-number@4");
  EXPECT_EQ(mistake_in("0x10"), "invalid-number@0");
  // A sign is an operator.
  std::vector<token> tokens;
  EXPECT_FALSE(tokenize("-1", tokens));
  EXPECT_EQ(tokens.size(), 2u);
}

TEST(MatlawExpression, Shape) {
  EXPECT_EQ(mistake_in("f(x) + 2*(a - b)^-c/d"), "");
  EXPECT_EQ(mistake_in("inner_product(A, [2], B, [1, 2])"), "");
  EXPECT_EQ(mistake_in("a +"), "invalid-expression@2");
  EXPECT_EQ(mistake_in("a + (b"), "invalid-expression@4");
  EXPECT_EQ(mistake_in("a) + b"), "invalid-expression@1");
  EXPECT_EQ(mistake_in("f(a]"), "invalid-expression@3");
  EXPECT_EQ(mistake_in("a < b"), "invalid-character@2");
  EXPECT_EQ(mistake_in("a{rank=2}"), "invalid-character@1");
  EXPECT_EQ(mistake_in("a; b"), "invalid-character@1");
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
  std::string deep(64, '(');
  deep += "a" + std::string(64, ')');
  EXPECT_EQ(deepest(deep), 64u);
  EXPECT_EQ(mistake_in(deep), "");
}

} // namespace numsim::codegen::matlaw::detail
