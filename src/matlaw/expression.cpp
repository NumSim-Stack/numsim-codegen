// Tokens, brackets and nesting of the expression language.
#include "expression.h"

#include <charconv>
#include <cmath>
#include <utility>

namespace numsim::codegen::matlaw::detail {

std::optional<lex_error> tokenize(std::string_view s, std::vector<token> &out) {
  std::size_t i = 0;
  while (i < s.size()) {
    char const c = s[i];
    if (is_space(c)) {
      ++i;
      continue;
    }
    std::size_t const begin = i;
    if (is_digit(c) || (c == '.' && i + 1 < s.size() && is_digit(s[i + 1]))) {
      while (i < s.size() && is_digit(s[i])) ++i;
      if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && is_digit(s[i])) ++i;
      }
      if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        std::size_t k = i + 1;
        if (k < s.size() && (s[k] == '+' || s[k] == '-')) ++k;
        if (k < s.size() && is_digit(s[k])) {
          while (k < s.size() && is_digit(s[k])) ++k;
          i = k;
        }
      }
      if (i < s.size() && (is_word(s[i]) || s[i] == '.'))
        return lex_error{begin, "invalid-number", "malformed number"};
      double parsed = 0.0;
      auto const r = std::from_chars(s.data() + begin, s.data() + i, parsed);
      if (r.ec != std::errc{} || r.ptr != s.data() + i || !std::isfinite(parsed))
        return lex_error{begin, "invalid-number",
                         "the number is outside the range of a double"};
      out.push_back({token::kind::number, begin, i});
    } else if (is_alpha(c) || c == '_') {
      while (i < s.size() && is_word(s[i])) ++i;
      out.push_back({token::kind::identifier, begin, i});
    } else if (c == '(' || c == ')' || c == '[' || c == ']' || c == ',' ||
               c == '+' || c == '-' || c == '*' || c == '/' || c == '^') {
      ++i;
      out.push_back({token::kind::punct, begin, i});
    } else if (c == '{' || c == '}') {
      return lex_error{begin, "invalid-character",
                       "tensor declarations `A{...}` are not part of a law; "
                       "the only tensor input is F, declared by `kinematics`"};
    } else if (c == '<' || c == '>' || c == '=' || c == '!') {
      return lex_error{begin, "invalid-character",
                       std::string("'") + c +
                           "': comparison operators are not part of format "
                           "version 1"};
    } else {
      return lex_error{begin, "invalid-character",
                       std::string("'") + c +
                           "' is not allowed in an expression"};
    }
  }
  return std::nullopt;
}

std::optional<lex_error> check_shape(std::string_view s,
                                     std::vector<token> const &tokens) {
  std::vector<std::size_t> open;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i].what != token::kind::punct) continue;
    char const c = s[tokens[i].begin];
    if (c == '(' || c == '[') {
      open.push_back(i);
    } else if (c == ')' || c == ']') {
      char const expected = c == ')' ? '(' : '[';
      if (open.empty() || s[tokens[open.back()].begin] != expected)
        return lex_error{tokens[i].begin, "invalid-expression",
                         std::string("'") + c + "' closes nothing"};
      open.pop_back();
    }
  }
  if (!open.empty())
    return lex_error{tokens[open.back()].begin, "invalid-expression",
                     std::string("'") + s[tokens[open.back()].begin] +
                         "' is never closed"};
  auto const &last = tokens.back();
  if (last.what == token::kind::punct && s[last.begin] != ')' &&
      s[last.begin] != ']')
    return lex_error{last.begin, "invalid-expression",
                     std::string("the expression ends with '") + s[last.begin] +
                         "'"};
  return std::nullopt;
}

std::vector<std::size_t> nesting_costs(std::string_view s,
                                       std::vector<token> const &tokens) {
  std::vector<std::size_t> cost(tokens.size(), 0);
  std::vector<std::pair<std::size_t, std::size_t>> saved;
  std::size_t base = 0, minus_run = 0, caret_run = 0;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    auto const &t = tokens[i];
    char const c = t.what == token::kind::punct ? s[t.begin] : 'x';
    if (c == '(' || c == '[') {
      saved.emplace_back(minus_run, caret_run);
      base += minus_run + caret_run + 1;
      minus_run = caret_run = 0;
    } else if (c == ')' || c == ']') {
      if (!saved.empty()) {
        auto const [m, k] = saved.back();
        saved.pop_back();
        base -= m + k + 1;
        minus_run = 0;
        caret_run = k;
      }
    } else if (c == '^') {
      ++caret_run;
    } else if (c == '+' || c == '*' || c == '/' || c == ',') {
      minus_run = caret_run = 0;
    } else if (c == '-') {
      caret_run = 0;
      ++minus_run;
    } else {
      minus_run = 0;
    }
    cost[i] = base + minus_run + caret_run;
  }
  return cost;
}

} // namespace numsim::codegen::matlaw::detail
