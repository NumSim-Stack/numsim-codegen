// Names and expressions of a material law.
#include "analysis.h"
#include "expression.h"

#include <numsim_codegen/matlaw/matlaw.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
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

class analyzer {
public:
  analyzer(law const &document, origins const *where, sink &out)
      : m_law(document), m_where(where), m_out(out) {}

  bool run() {
    if (!check_header() || !lex_expressions()) return false;
    symbol f;
    f.what = symbol::role::input;
    f.resolved = true;
    m_symbols.emplace(std::string(deformation_gradient_symbol), std::move(f));
    declare_parameters();
    declare_definitions();
    resolve_energy();
    report_unused();
    return m_out.errors() == 0;
  }

private:
  struct symbol {
    enum class role { input, parameter, definition };
    role what = role::definition;
    std::size_t index = 0; // among the parameters or the definitions
    bool resolved = false; // false: a definition that failed
    std::set<std::string, std::less<>> references;
  };

  // What an expression refers to.
  struct resolved {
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

  // Splits every expression into tokens.
  bool lex_expressions() {
    for (std::size_t i = 0; i <= m_law.definitions.size(); ++i) {
      bool const energy = i == m_law.definitions.size();
      lexed e;
      e.text = energy ? std::string_view(m_law.energy)
                      : std::string_view(m_law.definitions[i].expression);
      e.error = tokenize(e.text, e.tokens);
      m_lexed.push_back(std::move(e));
    }
    return true;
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
      s.what = symbol::role::parameter;
      s.index = i;
      s.resolved = ok;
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
      if (auto r = resolve(where, d.position, "definition '" + d.name + "'",
                           i)) {
        s.resolved = true;
        s.references = std::move(r->references);
      }
      m_symbols.emplace(d.name, std::move(s));
    }
  }

  void resolve_energy() {
    std::size_t const self = m_law.definitions.size();
    auto r = resolve(origin_of(self), m_law.energy_position, "energy", self);
    if (!r) return;
    m_energy_references = std::move(r->references);
    m_energy_resolved = true;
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
    // The nesting limit bounds the recursion of the parser.
    syntax_tree tree;
    if (auto const bad = parse_tree(text, tokens, tree)) return refuse(*bad);

    resolved result;
    bool ok = true;
    bool poisoned = false;
    for (auto const &n : tree.nodes) {
      auto const &t = tokens[n.token];
      auto const name = spelling(text, t);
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
      if (!it->second.resolved) poisoned = true; // reported already
    }
    if (!ok || poisoned) return std::nullopt;
    return result;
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

  law const &m_law;
  origins const *m_where;
  sink &m_out;
  std::vector<lexed> m_lexed; // the definitions in order, then the energy
  std::map<std::string, symbol, std::less<>> m_symbols;
  std::map<std::string, std::size_t, std::less<>> m_definition_index;
  std::set<std::string, std::less<>> m_energy_references;
  bool m_energy_resolved = false;
};

} // namespace

bool analyze(law const &document, origins const *where, sink &out) {
  try {
    return analyzer(document, where, out).run();
  } catch (std::bad_alloc const &) {
    throw; // not a mistake in the law
  } catch (std::exception const &e) {
    out.error("internal-error", {}, std::string("unexpected failure: ") +
                                        e.what());
  }
  return false;
}

} // namespace detail

parse_result parse_matlaw(std::string_view text, std::string_view filename) {
  parse_result result;
  detail::sink out{std::string(filename), result.diagnostics};
  try {
    detail::origins where;
    law document = detail::read_document(text, out, where);
    if (out.errors() == 0) (void)detail::analyze(document, &where, out);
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
  (void)detail::analyze(document, nullptr, out);
  return diagnostics;
}

} // namespace numsim::codegen::matlaw
