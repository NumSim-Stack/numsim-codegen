// Semantic analysis of a material law and its translation into a recipe.
#include "detail.h"

#include <numsim_codegen/code_emit/leaf_collector.h>
#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/passes/symbol_validation_pass.h>
#include <numsim_codegen/recipe.h>

#include <numsim_cas/parser/parse_error.h>
#include <numsim_cas/parser/parser.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <variant>

namespace numsim::codegen::matlaw {

namespace {

// Functions of format version 1, sorted. Every tensor of a version 1 law is of
// rank 2 and dimension 3, so nothing here raises the rank.
constexpr std::array<std::string_view, 37> v1_functions{
    "abs",           "acos",            "acosh",           "asin",
    "asinh",         "atan",            "atanh",           "cos",
    "cosh",          "det",             "dev",             "dot",
    "dot_product",   "exp",             "first_invariant", "identity_tensor",
    "inner_product", "inv",             "log",             "log10",
    "max",           "min",             "norm",            "pow",
    "sign",          "sin",             "sinh",            "skew",
    "sqrt",          "sym",             "tan",             "tanh",
    "third_invariant", "tr",            "trace",           "trans",
    "vol"};

constexpr std::array<std::string_view, 1> v1_kinematics{"finite_strain"};

} // namespace

std::span<std::string_view const> functions() { return v1_functions; }

std::span<std::string_view const> kinematics() { return v1_kinematics; }

namespace detail {

namespace {

using scalar_h = cas::expression_holder<cas::scalar_expression>;
using tensor_h = cas::expression_holder<cas::tensor_expression>;
using t2s_h = cas::expression_holder<cas::tensor_to_scalar_expression>;
using value = std::variant<scalar_h, tensor_h, t2s_h>;

constexpr std::size_t tensor_dim = 3;
constexpr std::size_t tensor_rank = 2;

bool is_alpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_word(char c) { return is_alpha(c) || is_digit(c) || c == '_'; }

bool is_function(std::string_view name) {
  auto const all = functions();
  return std::binary_search(all.begin(), all.end(), name);
}

// Names the generated material class cannot carry.
bool is_reserved_law_name(std::string_view name) {
  static constexpr std::array<std::string_view, 22> reserved{
      "Args",       "Dim",        "EdgeKind",   "Traits",
      "args",       "base",       "compute",    "deformation_gradient",
      "generated",  "input_parameter_controller", "input_property",
      "material_base", "materials", "numsim",   "numsim_core",
      "parameters", "property_traits", "std",   "stress",
      "tangent",    "tmech",      "value_type"};
  return name.starts_with("m_") ||
         std::find(reserved.begin(), reserved.end(), name) != reserved.end();
}

// Parameter names that collide with a member or parameter of the material.
bool is_reserved_parameter_name(std::string_view name) {
  static constexpr std::array<std::string_view, 13> reserved{
      "deformation_gradient", "deformation_gradient_source",
      "dt",         "name",       "out_stress", "out_tangent",
      "outputs",    "owner",      "properties", "property_handler",
      "store",      "stress",     "tangent"};
  return std::find(reserved.begin(), reserved.end(), name) != reserved.end();
}

struct token {
  enum class kind { number, identifier, punct };
  kind what;
  std::size_t begin;
  std::size_t end;
};

struct lex_error {
  std::size_t offset;
  std::string_view code;
  std::string message;
};

// Splits an expression into the tokens of the numsim-cas parser. Only the
// alphabet of format version 1 passes.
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
      if (c == '.')
        return lex_error{begin, "invalid-number",
                         "a number in an expression starts with a digit; "
                         "write 0.5, not .5"};
      while (i < s.size() && is_digit(s[i])) ++i;
      if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && is_digit(s[i])) ++i;
      }
      if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        std::size_t k = i + 1;
        if (k < s.size() && (s[k] == '+' || s[k] == '-')) ++k;
        if (k < s.size() && is_digit(s[k]))
          return lex_error{begin, "invalid-number",
                           "exponent notation is not available in an "
                           "expression; write the number out or use pow(10, "
                           "n)"};
      }
      if (i < s.size() && (is_word(s[i]) || s[i] == '.'))
        return lex_error{begin, "invalid-number", "malformed number"};
      double parsed = 0.0;
      auto const r = std::from_chars(s.data() + begin, s.data() + i, parsed);
      if (r.ec != std::errc{} || !std::isfinite(parsed))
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

bool is_punct(std::string_view s, token const &t, char c) {
  return t.what == token::kind::punct && s[t.begin] == c;
}

// The recursion budget the numsim-cas parser spends up to each token:
// brackets, unary-minus runs and ^-chains along the current path.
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

// Brackets must pair up and the expression must not end in an operator; the
// parser reports both, but far from the place.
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

bool is_integer_literal(std::string_view s, token const &t) {
  if (t.what != token::kind::number) return false;
  for (std::size_t i = t.begin; i < t.end; ++i)
    if (!is_digit(s[i])) return false;
  return true;
}

// Index of the bracket closing the one at `open`, or tokens.size().
std::size_t closing(std::string_view s, std::vector<token> const &tokens,
                    std::size_t open) {
  std::size_t depth = 0;
  for (std::size_t i = open; i < tokens.size(); ++i) {
    if (is_punct(s, tokens[i], '(') || is_punct(s, tokens[i], '[')) ++depth;
    if (is_punct(s, tokens[i], ')') || is_punct(s, tokens[i], ']')) {
      if (--depth == 0) return i;
    }
  }
  return tokens.size();
}

// Tokens [begin, end) spell an integer: n, -n, or either in brackets.
bool is_integer_exponent(std::string_view s, std::vector<token> const &tokens,
                         std::size_t begin, std::size_t end) {
  while (end - begin >= 2 && is_punct(s, tokens[begin], '(') &&
         closing(s, tokens, begin) == end - 1) {
    ++begin;
    --end;
  }
  if (end - begin == 2 && is_punct(s, tokens[begin], '-')) ++begin;
  return end - begin == 1 && is_integer_literal(s, tokens[begin]);
}

// "parse error at 1:7: body\n  snippet\n  ^" -> "body".
std::string parser_message(std::string_view what) {
  auto const newline = what.find('\n');
  if (newline != std::string_view::npos) what = what.substr(0, newline);
  if (what.starts_with("parse error at ")) {
    auto const colon = what.find(": ", 15);
    if (colon != std::string_view::npos) what = what.substr(colon + 2);
  }
  if (what.find("tao::pegtl") != std::string_view::npos) {
    return what.find("eof") != std::string_view::npos
               ? "syntax error: an operator or the end of the expression was "
                 "expected here"
               : "syntax error";
  }
  std::string message(what);
  if (message.starts_with("operator '*' is not defined"))
    message += " (a tensor product is written inner_product(A, [2], B, [1]); "
               "a tensor cannot be scaled by an expression of a tensor)";
  return message;
}

// Replaces leaves of a parsed expression in one pass. What is put in is not
// walked again, so a definition used twice stays one shared subexpression.
class replacement {
public:
  void add(scalar_h from, scalar_h to) {
    m_scalars.emplace_back(std::move(from), std::move(to));
  }
  void add(tensor_h from, tensor_h to) {
    m_tensors.emplace_back(std::move(from), std::move(to));
  }
  void add(t2s_h from, t2s_h to) {
    m_t2s.emplace_back(std::move(from), std::move(to));
  }

  [[nodiscard]] value apply(value const &in) {
    return std::visit([&](auto const &e) -> value { return apply(e); }, in);
  }
  [[nodiscard]] scalar_h apply(scalar_h const &e) { return m_scalar.apply(e); }
  [[nodiscard]] tensor_h apply(tensor_h const &e) { return m_tensor.apply(e); }
  [[nodiscard]] t2s_h apply(t2s_h const &e) { return m_t2s_visitor.apply(e); }

private:
  template <class Holder>
  static Holder const *
  find(std::vector<std::pair<Holder, Holder>> const &pairs, Holder const &e) {
    if (!e.is_valid()) return nullptr;
    for (auto const &[from, to] : pairs)
      if (e == from) return &to;
    return nullptr;
  }

  struct scalar_visitor final : cas::scalar_rebuild_visitor {
    explicit scalar_visitor(replacement &r) : owner(r) {}
    scalar_h apply(scalar_h const &e) override {
      if (auto const *to = find(owner.m_scalars, e)) return *to;
      return cas::scalar_rebuild_visitor::apply(e);
    }
    replacement &owner;
  };
  struct tensor_visitor final : cas::tensor_rebuild_visitor {
    explicit tensor_visitor(replacement &r) : owner(r) {}
    tensor_h apply(tensor_h const &e) override {
      if (auto const *to = find(owner.m_tensors, e)) return *to;
      return cas::tensor_rebuild_visitor::apply(e);
    }
    scalar_h apply_scalar(scalar_h const &e) override { return owner.apply(e); }
    t2s_h apply_t2s(t2s_h const &e) override { return owner.apply(e); }
    replacement &owner;
  };
  struct t2s_visitor final : cas::tensor_to_scalar_rebuild_visitor {
    explicit t2s_visitor(replacement &r) : owner(r) {}
    t2s_h apply(t2s_h const &e) override {
      if (auto const *to = find(owner.m_t2s, e)) return *to;
      return cas::tensor_to_scalar_rebuild_visitor::apply(e);
    }
    scalar_h apply_scalar(scalar_h const &e) override { return owner.apply(e); }
    tensor_h apply_tensor(tensor_h const &e) override { return owner.apply(e); }
    replacement &owner;
  };

  std::vector<std::pair<scalar_h, scalar_h>> m_scalars;
  std::vector<std::pair<tensor_h, tensor_h>> m_tensors;
  std::vector<std::pair<t2s_h, t2s_h>> m_t2s;
  scalar_visitor m_scalar{*this};
  tensor_visitor m_tensor{*this};
  t2s_visitor m_t2s_visitor{*this};
};

class analyzer {
public:
  analyzer(law const &document, origins const *where, sink &out)
      : m_law(document), m_where(where), m_out(out) {}

  void run(std::optional<ConstitutiveModel> *model_out) {
    check_header();
    if (m_out.errors() != 0 && !m_model) return;
    declare_parameters();
    declare_definitions();
    auto const energy = resolve_energy();
    report_unused();
    report_unguarded();
    if (m_out.errors() != 0 || !energy || !model_out) return;
    try {
      m_model->add_hyperelastic_potential(std::string(stress_name), *energy,
                                          m_input, std::string(tangent_name));
    } catch (std::exception const &e) {
      m_out.error("generation-failed", {},
                  std::string("deriving stress and tangent failed: ") +
                      e.what());
      return;
    }
    *model_out = std::move(m_model);
  }

private:
  struct symbol {
    enum class role { input, parameter, definition };
    role what = role::definition;
    std::size_t index = 0;
    bool resolved = false; // false: a definition that failed
    value expr;
    std::size_t depth = 0;  // nesting with every definition expanded
    std::size_t tokens = 1; // tokens with every definition expanded
    std::set<std::string, std::less<>> references;
  };

  // What an expression refers to, and what the parser makes of it.
  struct resolved {
    value expr;
    std::size_t depth = 0;
    std::size_t tokens = 0;
    std::set<std::string, std::less<>> references;
  };

  [[nodiscard]] source_position locate(origin const *where, std::size_t offset,
                                       source_position fallback) const {
    if (where == nullptr || where->empty())
      return fallback.line != 0 ? fallback : source_position{0, offset + 1};
    if (offset < where->size()) return (*where)[offset];
    auto p = where->back();
    ++p.column;
    return p;
  }

  // Identifier rules shared by the law name, parameters and definitions.
  bool check_name(std::string_view name, std::string_view what,
                  source_position at) {
    bool shape = !name.empty() && is_alpha(name.front());
    for (char const c : name) shape = shape && is_word(c);
    if (!shape || name.find("__") != std::string_view::npos) {
      m_out.error("invalid-name", at,
                  std::string(what) +
                      " must be a letter followed by letters, digits and "
                      "single underscores");
      return false;
    }
    if (name.size() > limits::name_length) {
      m_out.error("invalid-name", at,
                  std::string(what) + " is longer than " +
                      std::to_string(limits::name_length) + " characters");
      return false;
    }
    if (!SymbolValidationPass::is_valid_cxx_identifier(std::string(name))) {
      m_out.error("reserved-name", at,
                  "'" + std::string(name) +
                      "' is a C++ keyword and cannot name " +
                      std::string(what));
      return false;
    }
    return true;
  }

  void check_header() {
    if (m_law.version != format_version)
      m_out.error("unsupported-version", {},
                  "format version " + std::to_string(m_law.version) +
                      " is not supported; this reader reads version " +
                      std::to_string(format_version));
    bool name_ok = check_name(m_law.name, "the law name", m_law.name_position);
    if (name_ok && is_reserved_law_name(m_law.name)) {
      m_out.error("reserved-name", m_law.name_position,
                  "'" + m_law.name +
                      "' is used by the generated material and cannot name "
                      "the law");
      name_ok = false;
    }
    if (m_law.kinematics != v1_kinematics.front())
      m_out.error("unsupported-kinematics", m_law.kinematics_position,
                  "kinematics '" + m_law.kinematics +
                      "' is not supported; format version 1 has "
                      "`finite_strain` (input F, the deformation gradient)");
    if (m_law.parameters.size() > limits::parameters)
      m_out.error("too-many-parameters", {},
                  "more than " + std::to_string(limits::parameters) +
                      " parameters");
    if (m_law.definitions.size() > limits::definitions)
      m_out.error("too-many-definitions", {},
                  "more than " + std::to_string(limits::definitions) +
                      " definitions");
    if (m_law.parameters.size() > limits::parameters ||
        m_law.definitions.size() > limits::definitions)
      return;
    // Analysis goes on under a stand-in name so that more can be reported.
    m_model.emplace(name_ok ? m_law.name : std::string("law"));
    m_input = m_model->add_tensor_input(std::string(input_name), tensor_dim,
                                        tensor_rank, roles::DeformationGradient);
    symbol f;
    f.what = symbol::role::input;
    f.resolved = true;
    f.expr = m_input;
    m_symbols.emplace(std::string(deformation_gradient_symbol), std::move(f));
  }

  // Rules for a name that enters the single namespace of a law.
  bool check_declared_name(std::string const &name, std::string_view what,
                           source_position at) {
    if (!check_name(name, what, at)) return false;
    if (name == deformation_gradient_symbol) {
      m_out.error("shadows-input", at,
                  "'" + name + "' is the deformation gradient and cannot be "
                               "redefined");
      return false;
    }
    if (is_function(name)) {
      m_out.error("reserved-name", at,
                  "'" + name + "' is a function and cannot name " +
                      std::string(what));
      return false;
    }
    return true;
  }

  void declare_parameters() {
    for (std::size_t i = 0; i < m_law.parameters.size(); ++i) {
      auto const &p = m_law.parameters[i];
      if (!check_declared_name(p.name, "a parameter", p.position)) continue;
      if (is_reserved_parameter_name(p.name)) {
        m_out.error("reserved-name", p.position,
                    "'" + p.name +
                        "' is used by the generated material and cannot name "
                        "a parameter");
        continue;
      }
      if (m_symbols.contains(p.name)) {
        m_out.error("duplicate-name", p.position,
                    "parameter '" + p.name + "' is declared more than once");
        continue;
      }
      bool ok = true;
      if (!std::isfinite(p.default_value) ||
          (p.min && !std::isfinite(*p.min)) ||
          (p.max && !std::isfinite(*p.max))) {
        m_out.error("invalid-number", p.position,
                    "parameter '" + p.name +
                        "': default and bounds must be finite numbers");
        ok = false;
      } else if (p.min && p.max && *p.min > *p.max) {
        m_out.error("invalid-bounds", p.position,
                    "parameter '" + p.name + "': min " + format_number(*p.min) +
                        " is greater than max " + format_number(*p.max));
        ok = false;
      } else if ((p.min && p.default_value < *p.min) ||
                 (p.max && p.default_value > *p.max)) {
        m_out.error("invalid-bounds", p.position,
                    "parameter '" + p.name + "': the default " +
                        format_number(p.default_value) +
                        " is outside its bounds");
        ok = false;
      }
      bool doc_ok = p.doc.size() <= limits::doc_length;
      for (char const c : p.doc)
        doc_ok = doc_ok && c >= 0x20 && c <= 0x7E && c != '"' && c != '\\';
      if (!doc_ok) {
        m_out.error("invalid-doc", p.position,
                    "parameter '" + p.name + "': the doc text is at most " +
                        std::to_string(limits::doc_length) +
                        " printable ASCII characters without '\"' and '\\'");
        ok = false;
      }
      symbol s;
      s.what = symbol::role::parameter;
      s.index = i;
      if (ok) {
        s.resolved = true;
        s.expr = m_model->add_parameter(p.name, p.default_value, p.doc);
      }
      m_symbols.emplace(p.name, std::move(s));
    }
  }

  void declare_definitions() {
    // Names of all definitions, to tell a forward reference from a typo.
    for (std::size_t i = 0; i < m_law.definitions.size(); ++i)
      m_definition_index.emplace(m_law.definitions[i].name, i);

    for (std::size_t i = 0; i < m_law.definitions.size(); ++i) {
      auto const &d = m_law.definitions[i];
      if (!check_declared_name(d.name, "a definition", d.position)) continue;
      if (auto const it = m_symbols.find(d.name); it != m_symbols.end()) {
        if (it->second.what == symbol::role::parameter)
          m_out.error("shadows-parameter", d.position,
                      "'" + d.name + "' is a parameter and cannot be "
                                     "redefined");
        else
          m_out.error("duplicate-name", d.position,
                      "'" + d.name + "' is defined more than once");
        continue;
      }
      origin const *where =
          m_where != nullptr && i < m_where->definitions.size()
              ? &m_where->definitions[i]
              : nullptr;
      symbol s;
      s.index = i;
      if (auto r = resolve(d.expression, where, d.position,
                           "definition '" + d.name + "'", i)) {
        bool shape_ok = true;
        if (auto const *t = std::get_if<tensor_h>(&r->expr)) {
          if (t->get().dim() != tensor_dim || t->get().rank() != tensor_rank) {
            m_out.error("unsupported-tensor", d.position,
                        "definition '" + d.name + "' is a tensor of rank " +
                            std::to_string(t->get().rank()) +
                            "; format version 1 has tensors of rank 2 only");
            shape_ok = false;
          }
        }
        if (shape_ok) {
          s.resolved = true;
          s.expr = std::move(r->expr);
          s.depth = r->depth;
          s.tokens = r->tokens;
        }
        s.references = std::move(r->references);
      }
      m_symbols.emplace(d.name, std::move(s));
    }
  }

  std::optional<t2s_h> resolve_energy() {
    origin const *where = m_where != nullptr ? &m_where->energy : nullptr;
    auto r = resolve(m_law.energy, where, m_law.energy_position, "energy",
                     m_law.definitions.size());
    if (!r) return std::nullopt;
    m_energy_references = std::move(r->references);
    m_energy_resolved = true;
    auto const at = locate(where, 0, m_law.energy_position);
    auto const *energy = std::get_if<t2s_h>(&r->expr);
    if (energy == nullptr) {
      if (std::holds_alternative<tensor_h>(r->expr))
        m_out.error("energy-not-scalar", at,
                    "the energy is a tensor; it must be a scalar function of "
                    "F");
      else
        m_out.error("energy-independent-of-input", at,
                    "the energy does not depend on F");
      return std::nullopt;
    }
    LeafCollector leaves;
    leaves.collect_t2s(*energy);
    auto const &tensors = leaves.tensor_names();
    if (std::find(tensors.begin(), tensors.end(), input_name) == tensors.end()) {
      m_out.error("energy-independent-of-input", at,
                  "the energy does not depend on F");
      return std::nullopt;
    }
    // Every leaf must be bound to the model, or the emitter cannot name it.
    for (auto const &name : tensors) {
      if (name != input_name) {
        m_out.error("internal-error", at,
                    "unbound tensor '" + std::string(name) +
                        "' left in the energy");
        return std::nullopt;
      }
    }
    for (auto const &name : leaves.scalar_names()) {
      auto const it = m_symbols.find(name);
      if (it == m_symbols.end() ||
          it->second.what != symbol::role::parameter) {
        m_out.error("internal-error", at,
                    "unbound scalar '" + std::string(name) +
                        "' left in the energy");
        return std::nullopt;
      }
    }
    return *energy;
  }

  // Checks one expression and resolves it against the names declared before
  // it. `self` is the index of the definition (definitions.size() for energy).
  std::optional<resolved> resolve(std::string_view text, origin const *where,
                                  source_position fallback,
                                  std::string const &context,
                                  std::size_t self) {
    auto const at = [&](std::size_t offset) {
      return locate(where, offset, fallback);
    };
    // Without positions in a document the message names the statement.
    std::string const prefix =
        (where == nullptr || where->empty()) ? context + ": " : std::string();

    if (text.empty()) {
      m_out.error("empty-expression", at(0), context + " has no expression");
      return std::nullopt;
    }
    if (text.size() > limits::expression_bytes) {
      m_out.error("expression-too-long", at(0),
                  prefix + "the expression has " + std::to_string(text.size()) +
                      " bytes; the limit is " +
                      std::to_string(limits::expression_bytes));
      return std::nullopt;
    }
    std::vector<token> tokens;
    if (auto const bad = tokenize(text, tokens)) {
      m_out.error(bad->code, at(bad->offset), prefix + bad->message);
      return std::nullopt;
    }
    if (tokens.empty()) {
      m_out.error("empty-expression", at(0), context + " has no expression");
      return std::nullopt;
    }
    if (auto const bad = check_shape(text, tokens)) {
      m_out.error(bad->code, at(bad->offset), prefix + bad->message);
      return std::nullopt;
    }
    auto const cost = nesting_costs(text, tokens);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      if (cost[i] > limits::nesting) {
        m_out.error("nesting-too-deep", at(tokens[i].begin),
                    prefix + "the expression nests deeper than " +
                        std::to_string(limits::nesting) + " levels");
        return std::nullopt;
      }
    }

    resolved result;
    result.tokens = tokens.size();
    bool ok = true;
    bool poisoned = false;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      auto const &t = tokens[i];
      result.depth = std::max(result.depth, cost[i]);
      if (t.what != token::kind::identifier) continue;
      auto const name = text.substr(t.begin, t.end - t.begin);
      bool const call =
          i + 1 < tokens.size() && is_punct(text, tokens[i + 1], '(');
      if (call) {
        if (!is_function(name)) {
          m_out.error("unknown-function", at(t.begin),
                      prefix + "'" + std::string(name) +
                          "' is not a function of format version 1");
          ok = false;
        } else if (!check_call(text, tokens, i, at, prefix)) {
          ok = false;
        }
        continue;
      }
      auto const it = m_symbols.find(name);
      if (it == m_symbols.end()) {
        auto const later = m_definition_index.find(name);
        if (later != m_definition_index.end() && later->second == self)
          m_out.error("forward-reference", at(t.begin),
                      prefix + "'" + std::string(name) +
                          "' is used in its own definition");
        else if (later != m_definition_index.end() && later->second > self)
          m_out.error("forward-reference", at(t.begin),
                      prefix + "'" + std::string(name) +
                          "' is defined further down; a definition may use "
                          "only what stands above it");
        else if (is_function(name))
          m_out.error("undefined-name", at(t.begin),
                      prefix + "'" + std::string(name) +
                          "' is a function and needs arguments");
        else
          m_out.error("undefined-name", at(t.begin),
                      prefix + "'" + std::string(name) +
                          "' is neither F, a parameter nor a definition");
        ok = false;
        continue;
      }
      result.references.emplace(name);
      if (!it->second.resolved) {
        poisoned = true; // its own error is reported already
        continue;
      }
      result.depth = std::max(result.depth, cost[i] + it->second.depth);
      result.tokens =
          std::min(result.tokens + it->second.tokens, limits::expanded_tokens + 1);
    }
    if (!ok) return std::nullopt;
    if (result.depth > limits::expanded_nesting ||
        result.tokens > limits::expanded_tokens) {
      m_out.error("law-too-large", at(0),
                  prefix + "with its definitions written out the expression "
                           "exceeds the limit of " +
                      std::to_string(limits::expanded_tokens) + " tokens or " +
                      std::to_string(limits::expanded_nesting) +
                      " nesting levels");
      return std::nullopt;
    }
    if (poisoned) return std::nullopt;
    if (!parse(text, tokens, result, at, prefix)) return std::nullopt;
    return result;
  }

  // Restrictions of format version 1 on single functions, and the functions
  // the target emits without a domain guard.
  template <class At>
  bool check_call(std::string_view text, std::vector<token> const &tokens,
                  std::size_t i, At const &at, std::string const &prefix) {
    auto const name = text.substr(tokens[i].begin, tokens[i].end - tokens[i].begin);
    auto const spells = [&](std::size_t k, std::string_view word) {
      return k < tokens.size() &&
             text.substr(tokens[k].begin, tokens[k].end - tokens[k].begin) ==
                 word;
    };
    if (name == "identity_tensor") {
      if (!(spells(i + 2, "3") && spells(i + 3, ",") && spells(i + 4, "2") &&
            spells(i + 5, ")"))) {
        m_out.error("unsupported-tensor", at(tokens[i].begin),
                    prefix + "format version 1 has the identity "
                             "identity_tensor(3, 2) only");
        return false;
      }
      return true;
    }
    if (name == "log" || name == "log10" || name == "sqrt") {
      note_unguarded(name, at(tokens[i].begin));
    } else if (name == "pow") {
      // The exponent is what follows the first comma of this call.
      std::size_t const close = closing(text, tokens, i + 1);
      std::size_t depth = 0;
      for (std::size_t k = i + 1; k < close; ++k) {
        if (is_punct(text, tokens[k], '(') || is_punct(text, tokens[k], '['))
          ++depth;
        if (is_punct(text, tokens[k], ')') || is_punct(text, tokens[k], ']'))
          --depth;
        if (depth == 1 && is_punct(text, tokens[k], ',')) {
          if (!is_integer_exponent(text, tokens, k + 1, close))
            note_unguarded("pow", at(tokens[i].begin));
          break;
        }
      }
    }
    return true;
  }

  // Keeps the first use in the document of each function.
  void note_unguarded(std::string_view function, source_position at) {
    auto const [it, inserted] = m_unguarded.emplace(std::string(function), at);
    if (!inserted && std::pair(at.line, at.column) <
                         std::pair(it->second.line, it->second.column))
      it->second = at;
  }

  // The tokens [first, last) as parser input. The parser has scalar and
  // tensor leaves only, so a name standing for a scalar function of a tensor
  // is written as the trace of a placeholder tensor and replaced afterwards.
  std::string rewrite(std::string_view text, std::vector<token> const &tokens,
                      std::size_t first, std::size_t last,
                      std::vector<std::size_t> *back) const {
    std::string source;
    if (first >= last) return source;
    std::size_t copied = tokens[first].begin;
    auto const copy_until = [&](std::size_t end) {
      for (; copied < end; ++copied) {
        source.push_back(text[copied]);
        if (back != nullptr) back->push_back(copied);
      }
    };
    for (std::size_t i = first; i < last; ++i) {
      auto const &t = tokens[i];
      if (t.what != token::kind::identifier) continue;
      if (i + 1 < tokens.size() && is_punct(text, tokens[i + 1], '(')) continue;
      auto const name = text.substr(t.begin, t.end - t.begin);
      auto const &s = m_symbols.find(name)->second;
      if (!std::holds_alternative<t2s_h>(s.expr)) continue;
      copy_until(t.begin);
      std::string const stand_in = "tr(" + placeholder(s.index) + ")";
      source += stand_in;
      if (back != nullptr) back->insert(back->end(), stand_in.size(), t.begin);
      copied = t.end;
    }
    copy_until(tokens[last - 1].end);
    return source;
  }

  // Runs the numsim-cas parser and replaces its leaves by what they stand for.
  template <class At>
  bool parse(std::string_view text, std::vector<token> const &tokens,
             resolved &result, At const &at, std::string const &prefix) {
    // `^` with a non-integer exponent is an unguarded power as well.
    for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
      if (!is_punct(text, tokens[i], '^')) continue;
      std::size_t end = i + 2;
      if (is_punct(text, tokens[i + 1], '(')) {
        end = closing(text, tokens, i + 1);
        end = end < tokens.size() ? end + 1 : end;
      }
      if (!is_integer_exponent(text, tokens, i + 1, end))
        note_unguarded("pow", at(tokens[i].begin));
    }

    std::vector<std::size_t> back; // byte of `source` -> byte of `text`
    std::string const source = rewrite(text, tokens, 0, tokens.size(), &back);

    cas::parser::symbol_table table;
    try {
      for (auto const &name : result.references) {
        auto const &s = m_symbols.find(name)->second;
        if (std::holds_alternative<tensor_h>(s.expr))
          (void)table.get_or_declare_tensor(name, tensor_rank, tensor_dim);
        else if (std::holds_alternative<t2s_h>(s.expr))
          (void)table.get_or_declare_tensor(placeholder(s.index), tensor_rank,
                                            tensor_dim);
      }
      value const parsed = std::visit(
          [](auto const &e) -> value { return e; },
          cas::parser::parse(source, table));
      replacement leaves;
      for (auto const &name : result.references) {
        auto const &s = m_symbols.find(name)->second;
        if (auto const *scalar = std::get_if<scalar_h>(&s.expr)) {
          leaves.add(table.get_or_declare_scalar(name), *scalar);
        } else if (auto const *tensor = std::get_if<tensor_h>(&s.expr)) {
          leaves.add(
              table.get_or_declare_tensor(name, tensor_rank, tensor_dim),
              *tensor);
        } else {
          leaves.add(cas::parser::parse_t2s("tr(" + placeholder(s.index) + ")",
                                            table),
                     std::get<t2s_h>(s.expr));
        }
      }
      value expr = leaves.apply(parsed);
      // log, exp and sqrt of a tensor are isotropic tensor functions; the
      // material generated for them needs a runtime header and is refused.
      for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
        auto const name =
            text.substr(tokens[i].begin, tokens[i].end - tokens[i].begin);
        if (tokens[i].what != token::kind::identifier ||
            !is_punct(text, tokens[i + 1], '(') ||
            (name != "log" && name != "exp" && name != "sqrt"))
          continue;
        std::size_t const close = closing(text, tokens, i + 1);
        auto const argument = cas::parser::parse(
            rewrite(text, tokens, i + 2, close, nullptr), table);
        if (std::holds_alternative<tensor_h>(argument)) {
          m_out.error("unsupported-function", at(tokens[i].begin),
                      prefix + std::string(name) +
                          " of a tensor is not part of format version 1; its "
                          "argument must be scalar-valued");
          return false;
        }
      }
      result.expr = std::move(expr);
      return true;
    } catch (cas::parser::parse_error const &e) {
      std::size_t offset = 0;
      if (e.has_position() && !back.empty())
        offset = e.position() < back.size() ? back[e.position()] : text.size();
      m_out.error("invalid-expression", at(offset),
                  prefix + parser_message(e.what()));
    } catch (std::exception const &e) {
      m_out.error("invalid-expression", at(0), prefix + e.what());
    }
    return false;
  }

  // Tensor leaf standing for the t2s definition `index`; no law name can
  // start with an underscore.
  static std::string placeholder(std::size_t index) {
    return "_d" + std::to_string(index);
  }

  void report_unused() {
    if (!m_energy_resolved) return;
    std::set<std::string, std::less<>> used = m_energy_references;
    for (std::size_t i = m_law.definitions.size(); i-- > 0;) {
      auto const &name = m_law.definitions[i].name;
      auto const it = m_symbols.find(name);
      if (it == m_symbols.end() || it->second.index != i ||
          it->second.what != symbol::role::definition || !used.contains(name))
        continue;
      used.insert(it->second.references.begin(), it->second.references.end());
    }
    for (std::size_t i = 0; i < m_law.definitions.size(); ++i) {
      auto const &d = m_law.definitions[i];
      auto const it = m_symbols.find(d.name);
      if (it != m_symbols.end() && it->second.index == i &&
          it->second.what == symbol::role::definition && !used.contains(d.name))
        m_out.warning("unused-definition", d.position,
                      "definition '" + d.name + "' is not used by the energy");
    }
    for (std::size_t i = 0; i < m_law.parameters.size(); ++i) {
      auto const &p = m_law.parameters[i];
      auto const it = m_symbols.find(p.name);
      if (it != m_symbols.end() && it->second.index == i &&
          it->second.what == symbol::role::parameter && !used.contains(p.name))
        m_out.warning("unused-parameter", p.position,
                      "parameter '" + p.name + "' is not used by the energy");
    }
  }

  void report_unguarded() {
    for (auto const &[function, at] : m_unguarded) {
      m_out.warning(
          "unguarded-domain", at,
          function == "pow"
              ? std::string("a power with a non-integer exponent is generated "
                            "without a domain check: a negative base gives "
                            "NaN, not an error")
              : function + " is generated without a domain check: an argument "
                           "outside its domain gives NaN, not an error");
    }
  }

  law const &m_law;
  origins const *m_where;
  sink &m_out;
  std::optional<ConstitutiveModel> m_model;
  tensor_h m_input;
  std::map<std::string, symbol, std::less<>> m_symbols;
  std::map<std::string, std::size_t, std::less<>> m_definition_index;
  std::set<std::string, std::less<>> m_energy_references;
  bool m_energy_resolved = false;
  std::map<std::string, source_position> m_unguarded; // first use of each
};

} // namespace

void analyze(law const &document, origins const *where, sink &out,
             std::optional<ConstitutiveModel> *model) {
  try {
    analyzer(document, where, out).run(model);
  } catch (std::exception const &e) {
    out.error("internal-error", {}, std::string("unexpected failure: ") +
                                        e.what());
  }
}

} // namespace detail

parse_result parse_matlaw(std::string_view text, std::string_view filename) {
  parse_result result;
  detail::sink out{std::string(filename), result.diagnostics};
  try {
    detail::origins where;
    law document = detail::read_document(text, out, where);
    if (out.errors() == 0) detail::analyze(document, &where, out, nullptr);
    if (out.errors() == 0) result.document = std::move(document);
  } catch (std::exception const &e) {
    out.error("internal-error", {}, std::string("unexpected failure: ") +
                                        e.what());
  }
  detail::sort_diagnostics(result.diagnostics);
  return result;
}

std::vector<diagnostic> validate(law const &document) {
  std::vector<diagnostic> diagnostics;
  detail::sink out{"<law>", diagnostics};
  detail::analyze(document, nullptr, out, nullptr);
  return diagnostics;
}

build_result build_model(law const &document, std::string_view filename) {
  build_result result;
  detail::sink out{std::string(filename), result.diagnostics};
  detail::analyze(document, nullptr, out, &result.model);
  if (out.errors() != 0) result.model.reset();
  return result;
}

} // namespace numsim::codegen::matlaw
