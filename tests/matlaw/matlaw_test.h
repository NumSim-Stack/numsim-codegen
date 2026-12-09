#ifndef NUMSIM_CODEGEN_TESTS_MATLAW_TEST_H
#define NUMSIM_CODEGEN_TESTS_MATLAW_TEST_H

// Helpers shared by the tests of the material-law front-end.

#include <numsim_codegen/matlaw/document.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace numsim::codegen::matlaw::test {

// read_matlaw or parse_matlaw.
using reader = parse_result (*)(std::string_view, std::string_view);

inline std::string read_file(std::string const &relative) {
  std::ifstream is(std::string(NUMSIM_CODEGEN_SOURCE_DIR) + "/" + relative,
                   std::ios::binary);
  EXPECT_TRUE(is) << relative;
  std::ostringstream os;
  os << is.rdbuf();
  return os.str();
}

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

inline bool has_code(std::vector<diagnostic> const &diagnostics,
                     std::string_view code) {
  return std::any_of(diagnostics.begin(), diagnostics.end(),
                     [&](diagnostic const &d) { return d.code == code; });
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

// A valid law of random shape. Names are tracked by what they stand for.
inline law random_law(std::mt19937 &gen) {
  auto const pick = [&](std::size_t n) {
    return std::uniform_int_distribution<std::size_t>(0, n - 1)(gen);
  };
  std::uniform_real_distribution<double> real(-10.0, 10.0);
  law d;
  d.name = "Law" + std::to_string(pick(1000));
  d.kinematics = "finite_strain";
  std::vector<std::string> scalars, tensors{"F"}, t2s;
  std::size_t const n_parameters = 1 + pick(5);
  for (std::size_t i = 0; i < n_parameters; ++i) {
    parameter p;
    p.name = "p" + std::to_string(i);
    p.default_value = real(gen);
    if (pick(3) == 0) p.min = p.default_value - std::abs(real(gen));
    if (pick(3) == 0) p.max = p.default_value + std::abs(real(gen));
    if (pick(2) == 0) p.doc = "parameter #" + std::to_string(i) + " (test)";
    scalars.push_back(p.name);
    d.parameters.push_back(std::move(p));
  }
  auto const one = [&](std::vector<std::string> const &from) {
    return from[pick(from.size())];
  };
  std::size_t const n_definitions = 1 + pick(12);
  for (std::size_t i = 0; i < n_definitions; ++i) {
    definition def;
    def.name = "d" + std::to_string(i);
    std::size_t const kind = t2s.empty() ? 1 + pick(2) : pick(3);
    if (kind == 0) { // scalar
      switch (pick(3)) {
      case 0: def.expression = one(scalars) + "*" + one(scalars) + " + 1.5"; break;
      case 1: def.expression = "sin(" + one(scalars) + ")/3"; break;
      default: def.expression = "-" + one(scalars) + "^2"; break;
      }
      scalars.push_back(def.name);
    } else if (kind == 1) { // tensor
      switch (pick(5)) {
      case 0: def.expression = "trans(" + one(tensors) + ")"; break;
      case 1:
        def.expression = "inner_product(" + one(tensors) + ", [2], " +
                         one(tensors) + ", [1])";
        break;
      case 2: def.expression = one(tensors) + " + 2.5*" + one(tensors); break;
      case 3: def.expression = "dev(sym(" + one(tensors) + "))"; break;
      default: def.expression = one(tensors) + " - identity_tensor(3, 2)"; break;
      }
      tensors.push_back(def.name);
    } else { // scalar function of F
      switch (pick(6)) {
      case 0: def.expression = "trace(" + one(tensors) + ")"; break;
      case 1: def.expression = "det(" + one(tensors) + ") + " + one(scalars); break;
      case 2: def.expression = "dot(" + one(tensors) + ")/2"; break;
      case 3:
        def.expression = t2s.empty() ? "tr(F)" : one(t2s) + "*" + one(t2s);
        break;
      case 4:
        def.expression = t2s.empty() ? "det(F)" : "pow(" + one(t2s) + ", 2)";
        break;
      default:
        def.expression = t2s.empty() ? "dot(F)"
                                     : one(scalars) + "*exp(" + one(t2s) + "/10)";
        break;
      }
      t2s.push_back(def.name);
    }
    d.definitions.push_back(std::move(def));
  }
  if (t2s.empty()) {
    d.energy = "tr(" + one(tensors) + ") + dot(F)";
  } else {
    d.energy = one(scalars) + "*" + one(t2s) + " + " + one(t2s) + " + dot(F)";
  }
  return d;
}

} // namespace numsim::codegen::matlaw::test

#endif // NUMSIM_CODEGEN_TESTS_MATLAW_TEST_H
