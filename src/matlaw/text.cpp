// Equality, canonical writer, number and diagnostic formatting.
#include "detail.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>

namespace numsim::codegen::matlaw {

namespace detail {

bool is_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string normalize_expression(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  bool pending_space = false;
  for (char const c : text) {
    if (is_space(c)) {
      pending_space = !out.empty();
      continue;
    }
    if (pending_space) out.push_back(' ');
    pending_space = false;
    out.push_back(c);
  }
  return out;
}

void sort_diagnostics(std::vector<diagnostic> &diagnostics) {
  std::stable_sort(diagnostics.begin(), diagnostics.end(),
                   [](diagnostic const &a, diagnostic const &b) {
                     if ((a.line == 0) != (b.line == 0)) return b.line == 0;
                     if (a.line != b.line) return a.line < b.line;
                     return a.column < b.column;
                   });
}

} // namespace detail

bool operator==(parameter const &a, parameter const &b) {
  return a.name == b.name && a.default_value == b.default_value &&
         a.min == b.min && a.max == b.max && a.doc == b.doc;
}

bool operator==(definition const &a, definition const &b) {
  return a.name == b.name && detail::normalize_expression(a.expression) ==
                                 detail::normalize_expression(b.expression);
}

bool operator==(law const &a, law const &b) {
  return a.version == b.version && a.name == b.name &&
         a.kinematics == b.kinematics && a.parameters == b.parameters &&
         a.definitions == b.definitions &&
         detail::normalize_expression(a.energy) ==
             detail::normalize_expression(b.energy);
}

bool has_errors(std::span<diagnostic const> diagnostics) {
  return std::any_of(diagnostics.begin(), diagnostics.end(),
                     [](diagnostic const &d) {
                       return d.level == severity::error;
                     });
}

std::string format_number(double value) {
  std::array<char, 64> buffer{};
  auto const r = std::to_chars(buffer.data(), buffer.data() + buffer.size(),
                               value);
  return std::string(buffer.data(), r.ptr);
}

std::string write_matlaw(law const &document) {
  std::string out;
  out += "matlaw " + std::to_string(document.version) + "\n";
  out += "name " + document.name + "\n";
  out += "kinematics " + document.kinematics + "\n";
  if (!document.parameters.empty()) out += "\n";
  for (auto const &p : document.parameters) {
    out += "parameter " + p.name + " = " + format_number(p.default_value);
    if (p.min) out += " min " + format_number(*p.min);
    if (p.max) out += " max " + format_number(*p.max);
    if (!p.doc.empty()) out += " doc \"" + p.doc + "\"";
    out += "\n";
  }
  if (!document.definitions.empty()) out += "\n";
  for (auto const &d : document.definitions) {
    out += "let " + d.name + " = " +
           detail::normalize_expression(d.expression) + "\n";
  }
  out += "\nenergy = " + detail::normalize_expression(document.energy) + "\n";
  return out;
}

namespace {

// Length of the well-formed UTF-8 sequence at `i`, or 0.
std::size_t utf8_length(std::string_view s, std::size_t i) {
  auto const byte = [&](std::size_t k) {
    return static_cast<std::uint8_t>(s[k]);
  };
  auto const continuation = [&](std::size_t k) {
    return k < s.size() && (byte(k) & 0xC0U) == 0x80U;
  };
  std::uint8_t const b0 = byte(i);
  if (b0 >= 0xC2U && b0 <= 0xDFU) return continuation(i + 1) ? 2 : 0;
  if (b0 >= 0xE0U && b0 <= 0xEFU) {
    if (!continuation(i + 1) || !continuation(i + 2)) return 0;
    std::uint8_t const b1 = byte(i + 1);
    if (b0 == 0xE0U && b1 < 0xA0U) return 0; // overlong
    if (b0 == 0xEDU && b1 > 0x9FU) return 0; // surrogate
    return 3;
  }
  if (b0 >= 0xF0U && b0 <= 0xF4U) {
    if (!continuation(i + 1) || !continuation(i + 2) || !continuation(i + 3))
      return 0;
    std::uint8_t const b1 = byte(i + 1);
    if (b0 == 0xF0U && b1 < 0x90U) return 0; // overlong
    if (b0 == 0xF4U && b1 > 0x8FU) return 0; // beyond U+10FFFF
    return 4;
  }
  return 0;
}

} // namespace

namespace detail {

std::string json_string(std::string_view text) {
  std::string out = "\"";
  for (std::size_t i = 0; i < text.size();) {
    auto const c = static_cast<std::uint8_t>(text[i]);
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(static_cast<char>(c));
      ++i;
    } else if (c < 0x20U || c == 0x7FU) {
      std::array<char, 8> esc{};
      std::snprintf(esc.data(), esc.size(), "\\u%04x", static_cast<unsigned>(c));
      out += esc.data();
      ++i;
    } else if (c < 0x80U) {
      out.push_back(static_cast<char>(c));
      ++i;
    } else if (auto const n = utf8_length(text, i); n != 0) {
      out.append(text.substr(i, n));
      i += n;
    } else {
      out += "\\ufffd"; // a byte that is not UTF-8
      ++i;
    }
  }
  out.push_back('"');
  return out;
}

} // namespace detail

std::string format_diagnostic(diagnostic const &d) {
  std::string out = d.file;
  if (d.line != 0) {
    out += ":" + std::to_string(d.line);
    if (d.column != 0) out += ":" + std::to_string(d.column);
  }
  out += d.level == severity::error ? ": error: " : ": warning: ";
  out += d.message + " [" + d.code + "]";
  return out;
}

std::string diagnostics_to_json(std::span<diagnostic const> diagnostics) {
  std::string out = "{\n  \"ok\": ";
  out += has_errors(diagnostics) ? "false" : "true";
  out += ",\n  \"diagnostics\": [";
  bool first = true;
  for (auto const &d : diagnostics) {
    out += first ? "\n" : ",\n";
    first = false;
    out += "    {\"severity\": ";
    out += d.level == severity::error ? "\"error\"" : "\"warning\"";
    out += ", \"code\": " + detail::json_string(d.code);
    out += ", \"file\": " + detail::json_string(d.file);
    out += ", \"line\": " + std::to_string(d.line);
    out += ", \"column\": " + std::to_string(d.column);
    out += ", \"message\": " + detail::json_string(d.message) + "}";
  }
  out += first ? "]\n}\n" : "\n  ]\n}\n";
  return out;
}

} // namespace numsim::codegen::matlaw
