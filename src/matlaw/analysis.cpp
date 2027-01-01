// Names, limits and expressions of a material law.
#include "analysis.h"
#include "cost.h"
#include "expression.h"
#include "values.h"

#include <numsim_codegen/code_emit/leaf_collector.h>
#include <numsim_codegen/matlaw/matlaw.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <string>

namespace numsim::codegen::matlaw {

namespace {

// Functions of format version 1, sorted. Every tensor of a version 1 law is of
// rank 2 and dimension 3, so nothing here raises the rank.
constexpr std::array<std::string_view, 37> v1_functions{
    "abs",   "acos",            "acosh",           "asin",
    "asinh", "atan",            "atanh",           "cos",
    "cosh",  "det",             "dev",             "dot",
    "dot_product",              "exp",             "first_invariant",
    "identity_tensor",          "inner_product",   "inv",
    "log",   "log10",           "max",             "min",
    "norm",  "pow",             "sign",            "sin",
    "sinh",  "skew",            "sqrt",            "sym",
    "tan",   "tanh",            "third_invariant", "tr",
    "trace", "trans",           "vol"};

constexpr std::array<std::string_view, 1> v1_kinematics{"finite_strain"};

// Functions the parser has but a law cannot use yet, and what to write.
constexpr std::array<std::pair<std::string_view, std::string_view>, 1>
    v1_unsupported{{
        {"second_invariant",
         "write (pow(tr(A), 2) - tr(inner_product(A, [2], A, [1])))/2"},
    }};

} // namespace

std::span<std::string_view const> functions() { return v1_functions; }

std::span<std::string_view const> kinematics() { return v1_kinematics; }

namespace detail {

namespace {

bool is_function(std::string_view name) {
  auto const all = functions();
  return std::binary_search(all.begin(), all.end(), name);
}

std::string_view unsupported_hint(std::string_view name) {
  for (auto const &[function, hint] : v1_unsupported)
    if (function == name) return hint;
  return {};
}

// Plain symbols, for a law that is checked but not generated.
class plain_leaves final : public leaf_source {
public:
  scalar_h parameter(matlaw::parameter const &p) override {
    return tenscas::make_expression<tenscas::scalar>(p.name);
  }
  tensor_h input() override {
    return tenscas::make_expression<tenscas::tensor>(std::string(input_name()),
                                             tensor_dim, tensor_rank);
  }
  std::string_view input_name() const override {
    return deformation_gradient_symbol;
  }
};

class analyzer {
public:
  analyzer(law const &document, origins const *where, sink &out,
           leaf_source &leaves)
      : m_law(document), m_where(where), m_out(out), m_leaves(leaves) {}

  std::optional<t2s_h> run() {
    if (!check_header() || !lex_expressions()) return std::nullopt;
    symbol f;
    f.what = symbol::role::input;
    f.resolved = true;
    f.varies = true;
    f.expr = m_leaves.input();
    f.effort = cost{1.0, 1.0, 0.0, true};
    m_symbols.emplace(std::string(deformation_gradient_symbol), std::move(f));
    declare_parameters();
    start_value_check();
    declare_definitions();
    auto energy = resolve_energy();
    report_unused();
    report_unguarded();
    if (m_out.errors() != 0) return std::nullopt;
    return energy;
  }

private:
  struct symbol {
    enum class role { input, parameter, definition };
    role what = role::definition;
    std::size_t id = 0;    // names its stand-in in the parser input
    std::size_t index = 0; // among the parameters or the definitions
    bool resolved = false; // false: a definition that failed
    bool zero = false;     // zero whatever F is
    bool varies = false;   // depends on F
    value expr;
    std::size_t depth = 0;  // nesting with every definition expanded
    std::size_t tokens = 1; // tokens with every definition expanded
    std::optional<double> constant; // a definition that is a number
    cost effort;            // of generating what it stands for
    std::set<std::string, std::less<>> references;
  };

  // What an expression refers to, and what the parser makes of it.
  struct resolved {
    value expr;
    std::size_t depth = 0;
    std::size_t tokens = 0;
    std::optional<double> constant;
    bool varies = false;
    cost effort;
    std::set<std::string, std::less<>> references;
  };

  // One expression of the document, split into tokens.
  struct lexed {
    std::string_view text;
    std::vector<token> tokens;
    std::optional<lex_error> error;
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

  [[nodiscard]] origin const *origin_of(std::size_t expression) const {
    if (m_where == nullptr) return nullptr;
    if (expression == m_law.definitions.size()) return &m_where->energy;
    return expression < m_where->definitions.size()
               ? &m_where->definitions[expression]
               : nullptr;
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
    return true;
  }

  bool check_header() {
    if (m_law.version != format_version)
      m_out.error("unsupported-version", {},
                  "format version " + std::to_string(m_law.version) +
                      " is not supported; this reader reads version " +
                      std::to_string(format_version));
    (void)check_name(m_law.name, "the law name", m_law.name_position);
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
    return m_law.parameters.size() <= limits::parameters &&
           m_law.definitions.size() <= limits::definitions;
  }

  // Splits every expression into tokens and applies the size limits, before
  // anything is parsed: the cost of checking a law is bounded by its tokens.
  bool lex_expressions() {
    std::size_t total = 0;
    bool ok = true;
    for (std::size_t i = 0; i <= m_law.definitions.size(); ++i) {
      bool const energy = i == m_law.definitions.size();
      lexed e;
      e.text = energy ? std::string_view(m_law.energy)
                      : std::string_view(m_law.definitions[i].expression);
      auto const fallback =
          energy ? m_law.energy_position : m_law.definitions[i].position;
      auto const at = locate(origin_of(i), 0, fallback);
      if (e.text.size() > limits::expression_bytes) {
        e.error = lex_error{0, "expression-too-long",
                            "the expression has more than " +
                                std::to_string(limits::expression_bytes) +
                                " bytes"};
      } else {
        e.error = tokenize(e.text, e.tokens);
        if (!e.error && e.tokens.size() > limits::expression_tokens)
          e.error = lex_error{0, "expression-too-long",
                              "the expression has " +
                                  std::to_string(e.tokens.size()) +
                                  " tokens; the limit is " +
                                  std::to_string(limits::expression_tokens)};
      }
      // An expression over its own limit is reported here, once.
      if (e.error && e.error->code == "expression-too-long") {
        m_out.error(e.error->code, at, e.error->message);
        ok = false;
      } else {
        total += e.tokens.size();
        if (ok && total > limits::document_tokens) {
          m_out.error("law-too-large", at,
                      "the expressions of the law have more than " +
                          std::to_string(limits::document_tokens) +
                          " tokens together");
          ok = false;
        }
      }
      m_lexed.push_back(std::move(e));
    }
    return ok;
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
    if (is_function(name) || !unsupported_hint(name).empty()) {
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
      s.id = m_symbols.size();
      s.what = symbol::role::parameter;
      s.index = i;
      if (ok) {
        s.resolved = true;
        s.expr = m_leaves.parameter(p);
      }
      m_symbols.emplace(p.name, std::move(s));
    }
  }

  // The parameters with their defaults, and F, for the checks of values.
  void start_value_check() {
    std::vector<std::pair<scalar_h, double>> parameters;
    for (auto const &p : m_law.parameters) {
      auto const it = m_symbols.find(p.name);
      if (it == m_symbols.end() || !it->second.resolved ||
          it->second.what != symbol::role::parameter)
        continue;
      parameters.emplace_back(std::get<scalar_h>(it->second.expr),
                              p.default_value);
    }
    auto const &input =
        m_symbols.find(deformation_gradient_symbol)->second.expr;
    m_values = std::make_unique<value_check>(std::move(parameters),
                                             std::get<tensor_h>(input));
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
      s.id = m_symbols.size();
      s.index = i;
      if (auto r = resolve(where, d.position, "definition '" + d.name + "'",
                           i)) {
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
          s.zero = is_zero(r->expr);
          s.expr = std::move(r->expr);
          m_leaves.definition(d, s.expr);
          s.depth = r->depth;
          s.tokens = r->tokens;
          s.constant = r->constant;
          s.varies = r->varies;
          s.effort = r->effort;
        }
        s.references = std::move(r->references);
      }
      m_symbols.emplace(d.name, std::move(s));
    }
  }

  std::optional<t2s_h> resolve_energy() {
    std::size_t const self = m_law.definitions.size();
    origin const *where = origin_of(self);
    auto r = resolve(where, m_law.energy_position, "energy", self);
    if (!r) return std::nullopt;
    m_energy_references = std::move(r->references);
    m_energy_resolved = true;
    auto const at = locate(where, 0, m_law.energy_position);
    auto const *energy = std::get_if<t2s_h>(&r->expr);
    if (std::holds_alternative<tensor_h>(r->expr)) {
      m_out.error("energy-not-scalar", at,
                  "the energy is a tensor; it must be a scalar function of F");
      return std::nullopt;
    }
    LeafCollector leaves;
    if (energy != nullptr) leaves.collect_t2s(*energy);
    auto const &tensors = leaves.tensor_names();
    if (energy == nullptr || tensors.empty()) {
      // An earlier mistake may be what removed F.
      if (m_out.errors() == 0)
        m_out.error("energy-independent-of-input", at,
                    "the energy does not depend on F");
      return std::nullopt;
    }
    // Every leaf must be one the source handed out.
    for (auto const &name : tensors) {
      if (name != m_leaves.input_name()) {
        m_out.error("internal-error", at,
                    "unbound tensor '" + std::string(name) +
                        "' left in the energy");
        return std::nullopt;
      }
    }
    return *energy;
  }

  // Checks one expression and resolves it against the names declared before
  // it. `self` is the index of the definition (definitions.size() for energy).
  std::optional<resolved> resolve(origin const *where, source_position fallback,
                                  std::string const &context,
                                  std::size_t self) {
    auto const &lex = m_lexed[self];
    std::string_view const text = lex.text;
    auto const &tokens = lex.tokens;
    auto const at = [&](std::size_t offset) {
      return locate(where, offset, fallback);
    };
    // Without positions in a document the message names the statement.
    std::string const prefix =
        (where == nullptr || where->empty()) ? context + ": " : std::string();
    auto const refuse = [&](lex_error const &bad) {
      m_out.error(bad.code, at(bad.offset), prefix + bad.message);
      return std::nullopt;
    };

    if (lex.error) return refuse(*lex.error);
    if (tokens.empty()) {
      m_out.error("empty-expression", at(0), context + " has no expression");
      return std::nullopt;
    }
    if (auto const bad = check_shape(text, tokens)) return refuse(*bad);
    auto const cost = nesting_costs(text, tokens);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      if (cost[i] > limits::nesting)
        return refuse({tokens[i].begin, "nesting-too-deep",
                       "the expression nests deeper than " +
                           std::to_string(limits::nesting) + " levels"});
    }
    syntax_tree tree;
    // A definition that is a number counts as that number where it is used.
    auto const known = [&](std::string_view name) -> std::optional<double> {
      auto const it = m_symbols.find(name);
      return it == m_symbols.end() ? std::nullopt : it->second.constant;
    };
    if (auto const bad = parse_tree(text, tokens, tree, known))
      return refuse(*bad);

    resolved result;
    result.tokens = tokens.size();
    result.constant = tree.nodes[tree.root].constant;
    bool ok = true;
    bool poisoned = false;
    for (auto const &n : tree.nodes) {
      auto const &t = tokens[n.token];
      auto const name = spelling(text, t);
      result.depth = std::max(result.depth, cost[n.token]);
      if (n.what == node::kind::call) {
        ok = check_call(text, tokens, tree, n, at, prefix) && ok;
        continue;
      }
      if (n.what != node::kind::name) continue;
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
      result.varies = result.varies || it->second.varies;
      if (!it->second.resolved) {
        poisoned = true; // its own error is reported already
        continue;
      }
      result.depth = std::max(result.depth, cost[n.token] + it->second.depth);
      result.tokens = std::min(result.tokens + it->second.tokens,
                               limits::expanded_tokens + 1);
    }
    if (!ok) return std::nullopt;
    if (auto const bad = check_constants(text, tokens, tree))
      return refuse(*bad);
    if (result.depth > limits::expanded_nesting ||
        result.tokens > limits::expanded_tokens)
      return refuse({0, "law-too-large",
                     "with its definitions written out the expression "
                     "exceeds the limit of " +
                         std::to_string(limits::expanded_tokens) +
                         " tokens or " +
                         std::to_string(limits::expanded_nesting) +
                         " nesting levels"});
    if (poisoned) return std::nullopt;
    result.effort = estimate_cost(text, tokens, tree, [&](std::string_view name) {
      return m_symbols.find(name)->second.effort;
    });
    if (result.effort.second > static_cast<double>(limits::derivative_cost))
      return refuse({0, "law-too-costly",
                     "stress and tangent of this would be too large to "
                     "generate: its estimated cost of " +
                         std::to_string(static_cast<unsigned long long>(
                             std::min(result.effort.second, 1e18))) +
                         " exceeds " +
                         std::to_string(limits::derivative_cost) +
                         "; products and quotients of many factors that "
                         "depend on F are what grows"});
    std::vector<bound_name> names;
    for (auto const &name : result.references) {
      auto const &s = m_symbols.find(name)->second;
      names.push_back({name, s.id, &s.expr, s.zero});
    }
    if (auto const bad = type_expression(text, tokens, tree, names, result.expr))
      return refuse(*bad);
    // What TensCAS made of it: constants it merged, divisors it kept.
    if (auto const bad = m_values->check(result.expr))
      return refuse({0, bad->code, bad->message});
    if (auto const &problem = m_values->default_problem())
      m_out.warning("unguarded-domain", at(0), prefix + *problem);
    note_domains(text, tokens, tree, at);
    return result;
  }

  // The functions of format version 1 and their restrictions.
  template <class At>
  bool check_call(std::string_view text, std::vector<token> const &tokens,
                  syntax_tree const &tree, node const &call, At const &at,
                  std::string const &prefix) {
    auto const name = spelling(text, tokens[call.token]);
    auto const where = at(tokens[call.token].begin);
    if (auto const hint = unsupported_hint(name); !hint.empty()) {
      m_out.error("unsupported-function", where,
                  prefix + "'" + std::string(name) +
                      "' cannot be generated yet; " + std::string(hint));
      return false;
    }
    if (!is_function(name)) {
      m_out.error("unknown-function", where,
                  prefix + "'" + std::string(name) +
                      "' is not a function of format version 1");
      return false;
    }
    if (name == "identity_tensor") {
      auto const is = [&](std::size_t k, std::string_view digits) {
        auto const &n = tree.nodes[call.children[k]];
        return n.what == node::kind::number && n.last - n.first == 1 &&
               spelling(text, tokens[n.token]) == digits;
      };
      if (call.children.size() != 2 || !is(0, "3") || !is(1, "2")) {
        m_out.error("unsupported-tensor", where,
                    prefix + "format version 1 has the identity "
                             "identity_tensor(3, 2) only");
        return false;
      }
    }
    return true;
  }

  // Functions the target emits without a domain check, unless their arguments
  // are numbers: log, log10, sqrt, asin, acos, acosh, atanh, a power whose
  // exponent is not an integer, and a division by an expression of the
  // parameters (a divisor that depends on F is the business of the law).
  template <class At>
  void note_domains(std::string_view text, std::vector<token> const &tokens,
                    syntax_tree const &tree, At const &at) {
    // Operands come before their operator in `nodes`.
    std::vector<char> varies(tree.nodes.size(), 0);
    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
      auto const &n = tree.nodes[i];
      if (n.what == node::kind::name) {
        auto const it = m_symbols.find(spelling(text, tokens[n.token]));
        varies[i] = it != m_symbols.end() && it->second.varies;
      }
      for (auto const child : n.children)
        varies[i] = varies[i] || varies[child];
    }
    auto const divides = [&](std::size_t divisor) {
      return !tree.nodes[divisor].constant && varies[divisor] == 0;
    };
    for (auto const &n : tree.nodes) {
      if (n.constant) continue;
      auto const where = at(tokens[n.token].begin);
      bool const power = (n.what == node::kind::binary && n.op == '^') ||
                         (n.what == node::kind::call &&
                          spelling(text, tokens[n.token]) == "pow" &&
                          n.children.size() == 2);
      if (power) {
        auto const &exponent = tree.nodes[n.children[1]];
        if (!is_integer_constant(exponent))
          note_unguarded("pow", where);
        else if (*exponent.constant < 0.0 && divides(n.children[0]))
          note_unguarded("division", where);
      } else if (n.what == node::kind::call) {
        static constexpr std::array<std::string_view, 7> unguarded{
            "acos", "acosh", "asin", "atanh", "log", "log10", "sqrt"};
        auto const name = spelling(text, tokens[n.token]);
        if (std::find(unguarded.begin(), unguarded.end(), name) !=
            unguarded.end())
          note_unguarded(name, where);
      } else if (n.what == node::kind::binary && n.op == '/' &&
                 divides(n.children[1])) {
        note_unguarded("division", where);
      }
    }
  }

  // Keeps the first use in the document of each function.
  void note_unguarded(std::string_view function, source_position at) {
    auto const [it, inserted] = m_unguarded.emplace(std::string(function), at);
    if (!inserted && std::pair(at.line, at.column) <
                         std::pair(it->second.line, it->second.column))
      it->second = at;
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
                            "NaN")
          : function == "division"
              ? std::string("a division by an expression of the parameters is "
                            "generated without a check: a divisor of zero "
                            "gives an infinite or NaN result")
              : function + " is generated without a domain check: an argument "
                           "outside its domain gives NaN");
    }
  }

  law const &m_law;
  origins const *m_where;
  sink &m_out;
  leaf_source &m_leaves;
  std::vector<lexed> m_lexed; // the definitions in order, then the energy
  std::map<std::string, symbol, std::less<>> m_symbols;
  std::map<std::string, std::size_t, std::less<>> m_definition_index;
  std::set<std::string, std::less<>> m_energy_references;
  bool m_energy_resolved = false;
  std::map<std::string, source_position> m_unguarded; // first use of each
  std::unique_ptr<value_check> m_values;
};

} // namespace

std::optional<t2s_h> analyze(law const &document, origins const *where,
                             sink &out, leaf_source *leaves) {
  try {
    plain_leaves plain;
    return analyzer(document, where, out, leaves != nullptr ? *leaves : plain)
        .run();
  } catch (std::bad_alloc const &) {
    throw; // not a mistake in the law
  } catch (std::exception const &e) {
    out.error("internal-error", {}, std::string("unexpected failure: ") +
                                        e.what());
  }
  return std::nullopt;
}

} // namespace detail

parse_result parse_matlaw(std::string_view text, std::string_view filename) {
  parse_result result;
  detail::sink out{std::string(filename), result.diagnostics};
  try {
    detail::origins where;
    law document = detail::read_document(text, out, where);
    if (out.errors() == 0) (void)detail::analyze(document, &where, out, nullptr);
    if (out.errors() == 0) result.document = std::move(document);
  } catch (std::bad_alloc const &) {
    throw; // not a mistake in the law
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
  (void)detail::analyze(document, nullptr, out, nullptr);
  return diagnostics;
}

} // namespace numsim::codegen::matlaw
