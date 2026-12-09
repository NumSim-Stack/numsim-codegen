#ifndef NUMSIM_CODEGEN_MATLAW_MATLAW_H
#define NUMSIM_CODEGEN_MATLAW_MATLAW_H

// Material-law documents (`.matlaw`, format version 1): a hyperelastic law
// written as text. Reader, canonical writer and diagnostics; see docs/matlaw.md.
// This header pulls in neither numsim-cas nor the recipe API.

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw {

// The format version this reader and writer implement.
inline constexpr int format_version = 1;

// Hard limits of the reader; exceeding one is an error, never a truncation.
struct limits {
  static constexpr std::size_t input_bytes = 262144;
  static constexpr std::size_t parameters = 256;
  static constexpr std::size_t definitions = 256;
  static constexpr std::size_t name_length = 64;
  static constexpr std::size_t doc_length = 256;
  static constexpr std::size_t expression_bytes = 16384;
  // Brackets, unary-minus runs and ^-chains of one expression.
  static constexpr std::size_t nesting = 64;
  // The same measure with every definition expanded in place.
  static constexpr std::size_t expanded_nesting = 128;
  // Tokens of an expression with every definition expanded in place.
  static constexpr std::size_t expanded_tokens = 20000;
};

// Names fixed by kinematics `finite_strain`: the input as written in a law, and
// the symbols a generated material exposes.
inline constexpr std::string_view deformation_gradient_symbol = "F";
inline constexpr std::string_view input_name = "deformation_gradient";
inline constexpr std::string_view stress_name = "stress";
inline constexpr std::string_view tangent_name = "tangent";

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

struct parse_result {
  std::optional<law> document; // set exactly when there is no error
  std::vector<diagnostic> diagnostics;
  [[nodiscard]] bool ok() const { return document.has_value(); }
};

// Reads and validates a document: syntax, names, and the type of every
// expression. User errors come back as diagnostics; nothing is thrown for them.
[[nodiscard]] parse_result parse_matlaw(std::string_view text,
                                        std::string_view filename = "<input>");

// Validates a law built in code, with the checks parse_matlaw applies.
[[nodiscard]] std::vector<diagnostic> validate(law const &document);

// Canonical text of a law. For a law that validates,
// parse_matlaw(write_matlaw(x)).document == x.
[[nodiscard]] std::string write_matlaw(law const &document);

// Shortest decimal text that reads back as exactly `value`.
[[nodiscard]] std::string format_number(double value);

// Functions an expression may call in format version 1, sorted.
[[nodiscard]] std::span<std::string_view const> functions();

// Kinematics a law may declare in format version 1.
[[nodiscard]] std::span<std::string_view const> kinematics();

// `text` as a JSON string literal, quotes included.
[[nodiscard]] std::string json_string(std::string_view text);

} // namespace numsim::codegen::matlaw

#endif // NUMSIM_CODEGEN_MATLAW_MATLAW_H
