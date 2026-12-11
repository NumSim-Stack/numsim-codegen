#ifndef NUMSIM_CODEGEN_MATLAW_DOCUMENT_H
#define NUMSIM_CODEGEN_MATLAW_DOCUMENT_H

// Material-law documents (`.matlaw`, format version 1) as data: a law, its
// canonical text, and the diagnostics that report a mistake in one.

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw {

// The format version this reader and writer implement.
inline constexpr int format_version = 1;

// 1-based position in the document; 0 means "not known" (a law built in code).
struct source_position {
  std::size_t line = 0;
  std::size_t column = 0;
};

struct parameter {
  std::string name;
  double default_value = 0.0;
  std::optional<double> min;
  std::optional<double> max;
  std::string doc;
  source_position position; // not part of equality
};

struct definition {
  std::string name;
  std::string expression; // whitespace runs collapsed to one space
  source_position position; // not part of equality
};

struct law {
  int version = format_version;
  std::string name;
  std::string kinematics;
  std::vector<parameter> parameters;
  std::vector<definition> definitions;
  std::string energy; // whitespace runs collapsed to one space
  // Not part of equality.
  source_position name_position;
  source_position kinematics_position;
  source_position energy_position;
};

// Structural equality: everything but source positions.
[[nodiscard]] bool operator==(parameter const &a, parameter const &b);
[[nodiscard]] bool operator==(definition const &a, definition const &b);
[[nodiscard]] bool operator==(law const &a, law const &b);

enum class severity { error, warning };

struct diagnostic {
  severity level = severity::error;
  std::string code; // stable identifier, e.g. "undefined-name"
  std::string file;
  std::size_t line = 0;   // 1-based; 0 = not tied to a line
  std::size_t column = 0; // 1-based byte column; 0 = not tied to a column
  std::string message;
};

[[nodiscard]] bool has_errors(std::span<diagnostic const> diagnostics);

// "file:line:column: error: message [code]".
[[nodiscard]] std::string format_diagnostic(diagnostic const &d);

// {"ok": bool, "diagnostics": [{severity, code, file, line, column, message}]}
[[nodiscard]] std::string
diagnostics_to_json(std::span<diagnostic const> diagnostics);

// Canonical text of a law: one statement per line, expressions with single
// spaces, numbers in the shortest form that reads back exactly.
[[nodiscard]] std::string write_matlaw(law const &document);

// Shortest decimal text that reads back as exactly `value`.
[[nodiscard]] std::string format_number(double value);

} // namespace numsim::codegen::matlaw

#endif // NUMSIM_CODEGEN_MATLAW_DOCUMENT_H
