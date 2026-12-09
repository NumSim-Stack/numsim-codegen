// Names and declarations of a material law.
#include "analysis.h"

#include <numsim_codegen/matlaw/matlaw.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <new>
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
  analyzer(law const &document, sink &out) : m_law(document), m_out(out) {}

  bool run() {
    if (!check_header()) return false;
    declare_parameters();
    declare_definitions();
    return m_out.errors() == 0;
  }

private:
  struct symbol {
    enum class role { parameter, definition };
    role what = role::definition;
  };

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
      if (!std::isfinite(p.default_value) ||
          (p.min && !std::isfinite(*p.min)) ||
          (p.max && !std::isfinite(*p.max))) {
        m_out.error("invalid-number", p.position,
                    "parameter '" + p.name +
                        "': default and bounds must be finite numbers");
      } else if (p.min && p.max && *p.min > *p.max) {
        m_out.error("invalid-bounds", p.position,
                    "parameter '" + p.name + "': min " + format_number(*p.min) +
                        " is greater than max " + format_number(*p.max));
      } else if ((p.min && p.default_value < *p.min) ||
                 (p.max && p.default_value > *p.max)) {
        m_out.error("invalid-bounds", p.position,
                    "parameter '" + p.name + "': the default " +
                        format_number(p.default_value) +
                        " is outside its bounds");
      }
      bool doc_ok = p.doc.size() <= limits::doc_length;
      for (char const c : p.doc)
        doc_ok = doc_ok && c >= 0x20 && c <= 0x7E && c != '"' && c != '\\';
      if (!doc_ok) {
        m_out.error("invalid-doc", p.position,
                    "parameter '" + p.name + "': the doc text is at most " +
                        std::to_string(limits::doc_length) +
                        " printable ASCII characters without '\"' and '\\'");
      }
      m_symbols.emplace(p.name, symbol{symbol::role::parameter});
    }
  }

  void declare_definitions() {
    for (auto const &d : m_law.definitions) {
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
      m_symbols.emplace(d.name, symbol{symbol::role::definition});
    }
  }

  law const &m_law;
  sink &m_out;
  std::map<std::string, symbol, std::less<>> m_symbols;
};

} // namespace

bool analyze(law const &document, sink &out) {
  try {
    return analyzer(document, out).run();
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
    law document = detail::read_document(text, out);
    if (out.errors() == 0) (void)detail::analyze(document, out);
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
  (void)detail::analyze(document, out);
  return diagnostics;
}

} // namespace numsim::codegen::matlaw
