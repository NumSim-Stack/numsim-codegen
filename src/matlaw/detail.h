#ifndef NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H
#define NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H

#include <numsim_codegen/matlaw/document.h>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw {
struct stateful_result;
namespace detail {
// The CLI resolves and preflights its selected plan after parsing.
stateful_result read_stateful_source(std::string_view text, std::string_view filename);
}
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

// Statements, order, numbers and strings; `where` receives the position of
// every byte of every expression.
[[nodiscard]] law read_document(std::string_view text, sink &out,
                                origins &where);

// Whitespace runs collapsed to one space, ends trimmed.
[[nodiscard]] std::string normalize_expression(std::string_view text);

[[nodiscard]] bool is_space(char c);

[[nodiscard]] constexpr bool is_alpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
[[nodiscard]] constexpr bool is_digit(char c) { return c >= '0' && c <= '9'; }
[[nodiscard]] constexpr bool is_word(char c) {
  return is_alpha(c) || is_digit(c) || c == '_';
}

// `text` as a JSON string literal, quotes included.
[[nodiscard]] std::string json_string(std::string_view text);

// Sorts by position; diagnostics without a line come last, in their order.
void sort_diagnostics(std::vector<diagnostic> &diagnostics);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H
