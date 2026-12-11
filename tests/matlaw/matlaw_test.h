#ifndef NUMSIM_CODEGEN_TESTS_MATLAW_TEST_H
#define NUMSIM_CODEGEN_TESTS_MATLAW_TEST_H

// Helpers shared by the tests of the material-law front-end.

#include <numsim_codegen/matlaw/document.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

namespace numsim::codegen::matlaw::test {

// read_matlaw or parse_matlaw.
using reader = parse_result (*)(std::string_view, std::string_view);

inline constexpr char const *header =
    "matlaw 1\nname Law\nkinematics finite_strain\n";

// A valid document around the given statements (line 4 onwards).
inline std::string with_body(std::string const &body) { return header + body; }

inline std::vector<diagnostic> errors_of(parse_result const &r) {
  std::vector<diagnostic> out;
  for (auto const &d : r.diagnostics)
    if (d.level == severity::error) out.push_back(d);
  return out;
}

// The document must be refused with exactly one error: this code, here.
inline void expect_error(reader read, std::string const &text,
                         std::string_view code, std::size_t line,
                         std::size_t column) {
  SCOPED_TRACE(text.substr(0, 300));
  auto const r = read(text, "doc.matlaw");
  EXPECT_FALSE(r.ok());
  auto const errors = errors_of(r);
  ASSERT_EQ(errors.size(), 1u)
      << (errors.empty() ? std::string("no error")
                         : format_diagnostic(errors[0]) + " / " +
                               format_diagnostic(errors[1]));
  EXPECT_EQ(errors[0].code, code) << format_diagnostic(errors[0]);
  EXPECT_EQ(errors[0].line, line) << format_diagnostic(errors[0]);
  EXPECT_EQ(errors[0].column, column) << format_diagnostic(errors[0]);
  EXPECT_EQ(errors[0].file, "doc.matlaw");
  EXPECT_FALSE(errors[0].message.empty());
}

inline law expect_ok(reader read, std::string const &text) {
  auto const r = read(text, "doc.matlaw");
  EXPECT_TRUE(r.ok()) << text.substr(0, 300) << "\n"
                      << (r.diagnostics.empty()
                              ? std::string()
                              : format_diagnostic(r.diagnostics.front()));
  return r.ok() ? *r.document : law{};
}

} // namespace numsim::codegen::matlaw::test

#endif // NUMSIM_CODEGEN_TESTS_MATLAW_TEST_H
