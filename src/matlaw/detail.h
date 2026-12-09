#ifndef NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H
#define NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H

#include <numsim_codegen/matlaw/matlaw.h>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace numsim::codegen {
class ConstitutiveModel;
}

namespace numsim::codegen::matlaw::detail {

// Collects diagnostics for one document.
class sink {
public:
  sink(std::string file, std::vector<diagnostic> &out)
      : m_file(std::move(file)), m_out(out) {}

  void error(std::string_view code, source_position at, std::string message) {
    add(severity::error, code, at, std::move(message));
    ++m_errors;
  }
  void warning(std::string_view code, source_position at, std::string message) {
    add(severity::warning, code, at, std::move(message));
  }
  [[nodiscard]] std::size_t errors() const { return m_errors; }

private:
  void add(severity level, std::string_view code, source_position at,
           std::string message) {
    m_out.push_back(diagnostic{level, std::string(code), m_file, at.line,
                               at.column, std::move(message)});
  }
  std::string m_file;
  std::vector<diagnostic> &m_out;
  std::size_t m_errors = 0;
};

// Where each byte of an expression came from in the document.
using origin = std::vector<source_position>;

struct origins {
  std::vector<origin> definitions;
  origin energy;
};

// Syntax only: statements, order, numbers and strings. Names and expressions
// are checked by analyze().
[[nodiscard]] law read_document(std::string_view text, sink &out,
                                origins &where);

// Names, limits and every expression. With `model`, also binds the leaves and
// derives stress and tangent into it; `where` may be null (a law built in code).
void analyze(law const &document, origins const *where, sink &out,
             std::optional<ConstitutiveModel> *model);

// Whitespace runs collapsed to one space, ends trimmed.
[[nodiscard]] std::string normalize_expression(std::string_view text);

[[nodiscard]] bool is_space(char c);

// Sorts by position; diagnostics without a line come last, in their order.
void sort_diagnostics(std::vector<diagnostic> &diagnostics);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H
