#ifndef NUMSIM_CODEGEN_SRC_MATLAW_EXPRESSION_H
#define NUMSIM_CODEGEN_SRC_MATLAW_EXPRESSION_H

// The expression language of a material law as text: its tokens, the shape of
// its brackets and how deep it nests.

#include "detail.h"

#include <cstddef>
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

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_EXPRESSION_H
