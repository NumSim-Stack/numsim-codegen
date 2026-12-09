// Tokens, precedence and constants of the expression language.
#include "expression.h"

#include <array>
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

double number_value(std::string_view s, token const &t) {
  double value = 0.0;
  std::from_chars(s.data() + t.begin, s.data() + t.end, value);
  return value;
}

std::string plain_number(double value) {
  std::array<char, 400> buffer{};
  auto const r = std::to_chars(buffer.data(), buffer.data() + buffer.size(),
                               value, std::chars_format::fixed);
  return std::string(buffer.data(), r.ptr);
}

bool is_integer_constant(node const &n) {
  return n.constant && std::isfinite(*n.constant) &&
         std::nearbyint(*n.constant) == *n.constant;
}

namespace {

double sign_of(double x) { return x > 0.0 ? 1.0 : x < 0.0 ? -1.0 : 0.0; }

// The functions of a number, for constants. Tensor functions are not here.
std::optional<double> apply_function(std::string_view name,
                                     std::vector<double> const &a) {
  using unary = double (*)(double);
  static constexpr std::array<std::pair<std::string_view, unary>, 18> one{{
      {"abs", [](double x) { return std::fabs(x); }},
      {"acos", [](double x) { return std::acos(x); }},
      {"acosh", [](double x) { return std::acosh(x); }},
      {"asin", [](double x) { return std::asin(x); }},
      {"asinh", [](double x) { return std::asinh(x); }},
      {"atan", [](double x) { return std::atan(x); }},
      {"atanh", [](double x) { return std::atanh(x); }},
      {"cos", [](double x) { return std::cos(x); }},
      {"cosh", [](double x) { return std::cosh(x); }},
      {"exp", [](double x) { return std::exp(x); }},
      {"log", [](double x) { return std::log(x); }},
      {"log10", [](double x) { return std::log10(x); }},
      {"sign", sign_of},
      {"sin", [](double x) { return std::sin(x); }},
      {"sinh", [](double x) { return std::sinh(x); }},
      {"sqrt", [](double x) { return std::sqrt(x); }},
      {"tan", [](double x) { return std::tan(x); }},
      {"tanh", [](double x) { return std::tanh(x); }},
  }};
  if (a.size() == 1) {
    for (auto const &[known, fn] : one)
      if (known == name) return fn(a[0]);
  } else if (a.size() == 2) {
    if (name == "pow") return std::pow(a[0], a[1]);
    if (name == "max") return std::fmax(a[0], a[1]);
    if (name == "min") return std::fmin(a[0], a[1]);
  }
  return std::nullopt;
}

// expression := product (('+' | '-') product)*
// product    := unary (('*' | '/') unary)*
// unary      := '-' unary | power
// power      := primary ['^' unary]
// primary    := number | name | name '(' argument (',' argument)* ')'
//             | '(' expression ')'
// argument   := '[' integer (',' integer)* ']' | expression
class tree_parser {
public:
  tree_parser(std::string_view s, std::vector<token> const &tokens,
              syntax_tree &out, known_constants const &known)
      : m_s(s), m_tokens(tokens), m_out(out), m_known(known) {}

  std::optional<lex_error> run() {
    auto const root = expression();
    if (!m_error && m_i < m_tokens.size())
      fail(m_i, at_operand_start()
                    ? "an operator is missing in front of this"
                    : "unexpected '" + std::string(spelling(m_s, m_tokens[m_i])) +
                          "'");
    if (m_error) return m_error;
    m_out.root = root;
    return std::nullopt;
  }

private:
  [[nodiscard]] bool at(char c) const {
    return m_i < m_tokens.size() && is_punct(m_s, m_tokens[m_i], c);
  }
  [[nodiscard]] bool at_operand_start() const {
    return m_i < m_tokens.size() &&
           (m_tokens[m_i].what != token::kind::punct || at('('));
  }

  std::size_t fail(std::size_t token_index, std::string message) {
    if (!m_error) {
      std::size_t const offset = token_index < m_tokens.size()
                                     ? m_tokens[token_index].begin
                                     : m_s.size();
      m_error = lex_error{offset, "invalid-expression", std::move(message)};
    }
    m_i = m_tokens.size();
    return 0;
  }

  std::size_t add(node n) {
    m_out.nodes.push_back(std::move(n));
    return m_out.nodes.size() - 1;
  }

  std::size_t binary(char op, std::size_t op_token, std::size_t lhs,
                     std::size_t rhs) {
    node n;
    n.what = node::kind::binary;
    n.op = op;
    n.token = op_token;
    n.first = m_out.nodes[lhs].first;
    n.last = m_out.nodes[rhs].last;
    n.children = {lhs, rhs};
    auto const &a = m_out.nodes[lhs].constant;
    auto const &b = m_out.nodes[rhs].constant;
    if (a && b) {
      switch (op) {
      case '+': n.constant = *a + *b; break;
      case '-': n.constant = *a - *b; break;
      case '*': n.constant = *a * *b; break;
      case '/': n.constant = *a / *b; break;
      default: n.constant = std::pow(*a, *b); break;
      }
    }
    return add(std::move(n));
  }

  std::size_t expression() {
    std::size_t lhs = product();
    while (!m_error && (at('+') || at('-'))) {
      std::size_t const op = m_i++;
      std::size_t const rhs = product();
      if (m_error) break;
      lhs = binary(m_s[m_tokens[op].begin], op, lhs, rhs);
    }
    return lhs;
  }

  std::size_t product() {
    std::size_t lhs = unary();
    while (!m_error && (at('*') || at('/'))) {
      std::size_t const op = m_i++;
      std::size_t const rhs = unary();
      if (m_error) break;
      lhs = binary(m_s[m_tokens[op].begin], op, lhs, rhs);
    }
    return lhs;
  }

  std::size_t unary() {
    if (!at('-')) return power();
    std::size_t const op = m_i++;
    std::size_t const operand = unary();
    if (m_error) return 0;
    node n;
    n.what = node::kind::negate;
    n.token = op;
    n.first = op;
    n.last = m_out.nodes[operand].last;
    n.children = {operand};
    if (auto const &c = m_out.nodes[operand].constant) n.constant = -*c;
    return add(std::move(n));
  }

  std::size_t power() {
    std::size_t const base = primary();
    if (m_error || !at('^')) return base;
    std::size_t const op = m_i++;
    std::size_t const exponent = unary();
    if (m_error) return 0;
    return binary('^', op, base, exponent);
  }

  std::size_t primary() {
    if (m_i >= m_tokens.size())
      return fail(m_i, "the expression ends where an operand is expected");
    auto const &t = m_tokens[m_i];
    if (t.what == token::kind::number) {
      node n;
      n.token = n.first = m_i;
      n.last = ++m_i;
      n.constant = number_value(m_s, t);
      return add(std::move(n));
    }
    if (t.what == token::kind::identifier) {
      std::size_t const name = m_i++;
      if (!at('(')) {
        node n;
        n.what = node::kind::name;
        n.token = n.first = name;
        n.last = m_i;
        if (m_known) n.constant = m_known(spelling(m_s, m_tokens[name]));
        return add(std::move(n));
      }
      return call(name);
    }
    if (at('(')) {
      std::size_t const open = m_i++;
      std::size_t const inner = expression();
      if (m_error) return 0;
      if (!at(')')) return fail(m_i, "')' is expected here");
      ++m_i;
      // The brackets belong to the operand.
      m_out.nodes[inner].first = open;
      m_out.nodes[inner].last = m_i;
      return inner;
    }
    if (at('+'))
      return fail(m_i, "a sign '+' in front of an operand is not part of the "
                       "format");
    if (at('['))
      return fail(m_i, "an index list `[...]` is an argument of "
                       "inner_product only");
    return fail(m_i, "an operand is expected in front of '" +
                         std::string(spelling(m_s, t)) + "'");
  }

  std::size_t call(std::size_t name) {
    node n;
    n.what = node::kind::call;
    n.token = n.first = name;
    ++m_i; // '('
    std::vector<double> values;
    bool constant = true;
    for (;;) {
      std::size_t const argument = at('[') ? index_list() : expression();
      if (m_error) return 0;
      n.children.push_back(argument);
      auto const &c = m_out.nodes[argument].constant;
      constant = constant && c.has_value();
      if (c) values.push_back(*c);
      if (at(',')) {
        ++m_i;
        continue;
      }
      if (at(')')) break;
      return fail(m_i, "',' or ')' is expected here");
    }
    n.last = ++m_i;
    if (constant)
      n.constant = apply_function(spelling(m_s, m_tokens[name]), values);
    return add(std::move(n));
  }

  std::size_t index_list() {
    node n;
    n.what = node::kind::index_list;
    n.token = n.first = m_i++;
    for (;;) {
      bool integer = m_i < m_tokens.size() &&
                     m_tokens[m_i].what == token::kind::number;
      if (integer)
        for (char const c : spelling(m_s, m_tokens[m_i]))
          integer = integer && is_digit(c);
      if (!integer)
        return fail(m_i, "an index list holds integers: `[1, 2]`");
      ++m_i;
      if (at(',')) {
        ++m_i;
        continue;
      }
      if (at(']')) break;
      return fail(m_i, "',' or ']' is expected here");
    }
    n.last = ++m_i;
    return add(std::move(n));
  }

  std::string_view m_s;
  std::vector<token> const &m_tokens;
  syntax_tree &m_out;
  known_constants const &m_known;
  std::size_t m_i = 0;
  std::optional<lex_error> m_error;
};

} // namespace

std::optional<lex_error> parse_tree(std::string_view s,
                                    std::vector<token> const &tokens,
                                    syntax_tree &out,
                                    known_constants const &known) {
  out.nodes.clear();
  out.nodes.reserve(tokens.size());
  return tree_parser(s, tokens, out, known).run();
}

std::optional<lex_error> check_constants(std::string_view s,
                                         std::vector<token> const &tokens,
                                         syntax_tree const &tree) {
  std::optional<lex_error> first;
  auto const report = [&](std::size_t token_index, std::string_view code,
                          std::string message) {
    std::size_t const offset = tokens[token_index].begin;
    if (!first || offset < first->offset)
      first = lex_error{offset, code, std::move(message)};
  };
  for (auto const &n : tree.nodes) {
    if (n.what == node::kind::binary && n.op == '/') {
      auto const &divisor = tree.nodes[n.children[1]].constant;
      if (divisor && *divisor == 0.0) {
        report(n.token, "division-by-zero", "division by zero");
        continue;
      }
    }
    if (!n.constant || std::isfinite(*n.constant)) continue;
    bool source = true;
    for (auto const child : n.children) {
      auto const &c = tree.nodes[child].constant;
      source = source && c && std::isfinite(*c);
    }
    if (!source) continue;
    std::string const what =
        n.what == node::kind::call
            ? std::string(spelling(s, tokens[n.token])) + " of these numbers"
            : std::string("this operation on numbers");
    report(n.token, "non-finite-constant", what + " is not a finite number");
  }
  return first;
}

} // namespace numsim::codegen::matlaw::detail
