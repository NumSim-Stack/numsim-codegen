#include "rate_expression.h"

#include "expression.h"
#include <numsim_codegen/code_emit/scalar_code_emit.h>

#include <exception>
#include <new>
#include <utility>

namespace numsim::codegen::matlaw::detail {
namespace {

// The shared parser also reads v1 tensor syntax. Restrict its input before
// parsing, including the shape of the sole supported call, old(state).
std::optional<lex_error> check_rate_syntax(std::string_view text,
                                           std::vector<token> const &tokens) {
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    auto const &t = tokens[i];
    auto const word = spelling(text, t);
    if (t.what == token::kind::punct && word.find_first_of("^[],") == 0)
      return lex_error{t.begin, "invalid-expression",
                       "'" + std::string(word) +
                           "' is not a scalar rate operator"};
    if (t.what != token::kind::identifier || i + 1 == tokens.size() ||
        !is_punct(text, tokens[i + 1], '('))
      continue;
    if (word == "abs" || word == "sign" || word == "max" || word == "min" ||
        word == "if_then_else")
      return lex_error{t.begin, "nonsmooth-branch",
                       "MatLaw 2 requires smooth scalar expressions"};
    if (word != "old")
      return lex_error{t.begin, "unsupported-function",
                       "only old(state) may be called in a scalar expression"};
    if (i + 3 >= tokens.size() ||
        tokens[i + 2].what != token::kind::identifier ||
        !is_punct(text, tokens[i + 3], ')'))
      return lex_error{t.begin, "invalid-history-reference",
                       "old requires exactly one state name"};
  }
  return std::nullopt;
}

std::optional<lex_error> binary_value(char op, std::size_t offset,
                                      rate_value const &lhs,
                                      rate_value const &rhs,
                                      rate_value &result) {
  if (op == '+' || op == '-') {
    if (lhs.units && rhs.units && lhs.units != rhs.units)
      return lex_error{offset, "unit-mismatch",
                       "addition and subtraction require equal units"};
    result.units = lhs.units ? lhs.units : rhs.units;
  } else if (lhs.units && rhs.units) {
    // At most 500 tokens, each unit exponent has magnitude at most two.
    result.units = lhs.units;
    for (std::size_t i = 0; i < result.units->size(); ++i)
      (*result.units)[i] += (op == '*' ? 1 : -1) * (*rhs.units)[i];
  }
  switch (op) {
  case '+':
    result.value = lhs.value + rhs.value;
    break;
  case '-':
    result.value = lhs.value - rhs.value;
    break;
  case '*':
    result.value = lhs.value * rhs.value;
    break;
  case '/':
    if (tenscas::is_constant_zero(rhs.value))
      return lex_error{offset, "division-by-zero", "division by zero"};
    result.value = lhs.value / rhs.value;
    break;
  }
  return std::nullopt;
}

} // namespace

std::optional<rate_value> rate_expression(std::string_view text,
                                          source_position start,
                                          rate_symbols const &symbols,
                                          std::size_t &document_tokens,
                                          sink &out) {
  auto const fail = [&](lex_error error) -> std::optional<rate_value> {
    out.error(error.code, {start.line, start.column + error.offset},
              std::move(error.message));
    return std::nullopt;
  };
  if (text.size() > limits::expression_bytes)
    return fail(
        {0, "expression-too-long", "the expression exceeds the byte limit"});
  std::vector<token> tokens;
  if (auto const bad = tokenize(text, tokens))
    return fail(*bad);
  if (tokens.empty())
    return fail({0, "empty-expression", "a scalar expression is required"});
  if (tokens.size() > limits::expression_tokens)
    return fail({tokens[limits::expression_tokens].begin, "expression-too-long",
                 "the expression exceeds the token limit"});
  if (document_tokens + tokens.size() > limits::document_tokens)
    return fail({0, "law-too-large",
                 "the expressions exceed the document token limit"});
  document_tokens += tokens.size();
  if (auto const bad = check_shape(text, tokens))
    return fail(*bad);
  if (auto const bad = check_rate_syntax(text, tokens))
    return fail(*bad);
  auto const nesting = nesting_costs(text, tokens);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    if (nesting[i] > limits::nesting)
      return fail({tokens[i].begin, "nesting-too-deep",
                   "the expression exceeds the nesting limit"});

  syntax_tree tree;
  if (auto const bad = parse_tree(text, tokens, tree))
    return fail(*bad);
  if (auto const bad = check_constants(text, tokens, tree))
    return fail(*bad);

  // The parser puts operands before their parent. A single pass produces a
  // CAS expression and unit information at the original operator position.
  std::vector<rate_value> values;
  values.reserve(tree.nodes.size());
  std::size_t offset = 0;
  try {
    for (auto const &n : tree.nodes) {
      offset = tokens[n.token].begin;
      rate_value result;
      switch (n.what) {
      case node::kind::number:
        result = {tenscas::make_scalar_constant(*n.constant),
                  physics_ir::dimensionless};
        break;
      case node::kind::name: {
        auto const name = spelling(text, tokens[n.token]);
        auto const it = symbols.find(name);
        if (it == symbols.end())
          return fail({offset, "undefined-name",
                       "unknown name '" + std::string(name) + "'"});
        result = {it->second.value, it->second.units, it->second.previous};
        break;
      }
      case node::kind::call: {
        auto const &argument = values[n.children[0]];
        if (!argument.previous)
          return fail({tokens[tree.nodes[n.children[0]].token].begin,
                       "invalid-history-reference",
                       "old requires a state name"});
        result = {*argument.previous, argument.units};
        break;
      }
      case node::kind::negate: {
        auto const &operand = values[n.children[0]];
        result = {-operand.value, operand.units};
        break;
      }
      case node::kind::binary:
        if (auto const bad = binary_value(n.op, offset, values[n.children[0]],
                                          values[n.children[1]], result))
          return fail(*bad);
        break;
      case node::kind::index_list:
        return fail(
            {offset, "invalid-expression", "index lists are unsupported"});
      }
      values.push_back(std::move(result));
    }
    // Report CAS-folded nonfinite coefficients at the source expression.
    CodeGenContext context;
    (void)ScalarCodeEmit(context).apply(values[tree.root].value);
  } catch (std::bad_alloc const &) {
    throw;
  } catch (std::exception const &e) {
    return fail({offset, "invalid-expression", e.what()});
  }
  auto result = std::move(values[tree.root]);
  result.previous.reset();
  return result;
}

} // namespace numsim::codegen::matlaw::detail
