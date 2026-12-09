#ifndef NUMSIM_CODEGEN_SRC_MATLAW_EXPRESSION_H
#define NUMSIM_CODEGEN_SRC_MATLAW_EXPRESSION_H

// The expression language of a material law as text: tokens, operator
// precedence and the value of subexpressions made of numbers only. Types are
// not known here; they are the business of the numsim-cas parser.

#include "detail.h"

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw::detail {

struct token {
  enum class kind { number, identifier, punct };
  kind what;
  std::size_t begin;
  std::size_t end;
};

// A mistake at a byte of the expression.
struct lex_error {
  std::size_t offset;
  std::string_view code;
  std::string message;
};

[[nodiscard]] inline std::string_view spelling(std::string_view s,
                                               token const &t) {
  return s.substr(t.begin, t.end - t.begin);
}

[[nodiscard]] inline bool is_punct(std::string_view s, token const &t, char c) {
  return t.what == token::kind::punct && s[t.begin] == c;
}

// Splits an expression into tokens. Only the alphabet of format version 1
// passes.
[[nodiscard]] std::optional<lex_error> tokenize(std::string_view s,
                                                std::vector<token> &out);

// Brackets pair up and the expression does not end in an operator.
[[nodiscard]] std::optional<lex_error>
check_shape(std::string_view s, std::vector<token> const &tokens);

// The nesting up to each token: brackets, unary-minus runs and ^-chains along
// the path to it. This is the recursion a parser spends on the expression.
[[nodiscard]] std::vector<std::size_t>
nesting_costs(std::string_view s, std::vector<token> const &tokens);

[[nodiscard]] double number_value(std::string_view s, token const &t);

// `value` without exponent, shortest text that reads back exactly.
[[nodiscard]] std::string plain_number(double value);

struct node {
  enum class kind { number, name, call, negate, binary, index_list };
  kind what = kind::number;
  char op = 0;           // binary: + - * / ^
  std::size_t token = 0; // number, name, call: itself; else the operator
  std::size_t first = 0; // its tokens are [first, last)
  std::size_t last = 0;
  std::vector<std::size_t> children; // operands or arguments, in order
  std::optional<double> constant;    // its value when it is a number
};

struct syntax_tree {
  std::vector<node> nodes;
  std::size_t root = 0;
};

// The value of a name that stands for a number, if it does.
using known_constants =
    std::function<std::optional<double>(std::string_view)>;

// Reads the tokens with the precedence of the format. The tokens must have
// passed check_shape and the nesting limit, which bounds the recursion.
[[nodiscard]] std::optional<lex_error>
parse_tree(std::string_view s, std::vector<token> const &tokens,
           syntax_tree &out, known_constants const &known = {});

// The first constant that is not a finite number, or division by a constant
// zero.
[[nodiscard]] std::optional<lex_error>
check_constants(std::string_view s, std::vector<token> const &tokens,
                syntax_tree const &tree);

// True when the node is a constant with an integer value.
[[nodiscard]] bool is_integer_constant(node const &n);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_EXPRESSION_H
