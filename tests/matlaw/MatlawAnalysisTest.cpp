// The declarations of a material law and their names.
#include "matlaw_test.h"

#include <numsim_codegen/matlaw/matlaw.h>

#include <cmath>

namespace numsim::codegen::matlaw {

namespace {

using test::errors_of;
using test::has_code;
using test::with_body;

void expect_error(std::string const &text, std::string_view code,
                  std::size_t line, std::size_t column) {
  test::expect_error(&parse_matlaw, text, code, line, column);
}

law expect_ok(std::string const &text) {
  return test::expect_ok(&parse_matlaw, text);
}

} // namespace

TEST(MatlawAnalysis, LawName) {
  auto const doc = [](std::string const &name) {
    return "matlaw 1\nname " + name +
           "\nkinematics finite_strain\nenergy = tr(F)\n";
  };
  expect_error(doc("_Law"), "invalid-name", 2, 6);
  expect_error(doc("My__Law"), "invalid-name", 2, 6);
  expect_error(doc("L" + std::string(64, 'a')), "invalid-name", 2, 6);
  // Keywords, macros, standard headers and names of the generated class are
  // plain names: the generated code carries none of them as written.
  for (auto const *name : {"class", "double", "base", "value_type", "std",
                           "numsim", "tmech", "m_stress", "compute", "stdio",
                           "NULL", "EOF", "linux", "con", "nul", "type"})
    expect_ok(doc(name));
  expect_error("matlaw 1\nname 9Law\nkinematics finite_strain\n"
               "energy = tr(F)\n",
               "invalid-name", 2, 6);
  expect_ok(doc("L" + std::string(63, 'a')));
  expect_ok(doc("Neo_Hooke_2"));
}

TEST(MatlawAnalysis, Kinematics) {
  expect_error("matlaw 1\nname Law\nkinematics small_strain\nenergy = tr(F)\n",
               "unsupported-kinematics", 3, 12);
  expect_error("matlaw 1\nname Law\nkinematics Finite_Strain\nenergy = tr(F)\n",
               "unsupported-kinematics", 3, 12);
}

TEST(MatlawAnalysis, ParameterNames) {
  auto const doc = [](std::string const &name) {
    return with_body("parameter " + name + " = 1\nenergy = tr(F)\n");
  };
  expect_error(doc("F"), "shadows-input", 4, 11);
  for (auto const *name : {"for", "name", "type", "stress", "tangent", "dt",
                           "deformation_gradient", "out_stress", "owner",
                           "store", "outputs", "base", "NULL", "pi", "e"})
    expect_ok(with_body("parameter " + std::string(name) + " = 1\nenergy = " +
                        name + "*tr(F)\n"));
  expect_error(doc("log"), "reserved-name", 4, 11);
  expect_error(doc("trace"), "reserved-name", 4, 11);
  expect_error(doc("dot_product"), "reserved-name", 4, 11);
  expect_error(doc("second_invariant"), "reserved-name", 4, 11);
  expect_error(doc("_a"), "invalid-name", 4, 11);
  expect_error(doc("a__b"), "invalid-name", 4, 11);
  expect_error(with_body("parameter a = 1\nparameter a = 2\nenergy = a*tr(F)\n"),
               "duplicate-name", 5, 11);
}

TEST(MatlawAnalysis, ParameterBoundsAndDoc) {
  expect_error(with_body("parameter a = 1 min 2\nenergy = a*tr(F)\n"),
               "invalid-bounds", 4, 11);
  expect_error(with_body("parameter a = 1 min 2 max 0\nenergy = a*tr(F)\n"),
               "invalid-bounds", 4, 11);
  // Bounds that contradict each other are named as such.
  auto const crossed = errors_of(parse_matlaw(
      with_body("parameter a = 1 min 2 max 0\nenergy = a*tr(F)\n")));
  ASSERT_EQ(crossed.size(), 1u);
  EXPECT_NE(crossed[0].message.find("min 2 is greater than max 0"),
            std::string::npos)
      << crossed[0].message;
  expect_error(with_body("parameter a = 5 max 4\nenergy = a*tr(F)\n"),
               "invalid-bounds", 4, 11);
  expect_error(with_body("parameter a = 1 doc \"a\\b\"\nenergy = a*tr(F)\n"),
               "invalid-doc", 4, 11);
  expect_error(with_body("parameter a = 1 doc \"" + std::string(257, 'x') +
                         "\"\nenergy = a*tr(F)\n"),
               "invalid-doc", 4, 11);
  expect_ok(with_body("parameter a = 1 min 1 max 1\nenergy = a*tr(F)\n"));
}

TEST(MatlawAnalysis, DefinitionNames) {
  expect_error(with_body("let F = trans(F)\nenergy = tr(F)\n"), "shadows-input",
               4, 5);
  expect_error(with_body("parameter a = 1\nlet a = det(F)\nenergy = a*tr(F)\n"),
               "shadows-parameter", 5, 5);
  expect_error(with_body("let J = det(F)\nlet J = tr(F)\nenergy = J\n"),
               "duplicate-name", 5, 5);
  expect_error(with_body("let det = det(F)\nenergy = tr(F)\n"), "reserved-name",
               4, 5);
  expect_ok(with_body("let new = det(F)\nenergy = new\n"));
  expect_error(with_body("let J_ = det(F)\nlet J__2 = J_\nenergy = J_\n"),
               "invalid-name", 5, 5);
}

TEST(MatlawAnalysis, LawBuiltInCode) {
  law d;
  d.name = "Law";
  d.kinematics = "finite_strain";
  d.parameters.push_back({"mu", 2.0, {}, {}, "", {}});
  d.definitions.push_back({"J", "det(F)", {}});
  d.energy = "mu*J";
  EXPECT_TRUE(validate(d).empty());

  // Keywords are names like any other.
  d.name = "class";
  d.parameters.push_back({"type", 1.0, {}, {}, "", {}});
  d.energy = "mu*J*type";
  EXPECT_TRUE(validate(d).empty());
  d.name = "Law";
  d.version = 2;
  EXPECT_TRUE(has_code(validate(d), "unsupported-version"));
  d.version = 1;
  d.name = "a b";
  EXPECT_TRUE(has_code(validate(d), "invalid-name"));
  d.name = "Law";
  d.parameters[0].default_value = std::nan("");
  EXPECT_TRUE(has_code(validate(d), "invalid-number"));
  d.parameters[0].default_value = 2.0;
  d.parameters[0].doc = "line\nbreak";
  EXPECT_TRUE(has_code(validate(d), "invalid-doc"));
  d.parameters[0].doc.clear();
  d.definitions.resize(limits::definitions + 1, {"x", "1", {}});
  EXPECT_TRUE(has_code(validate(d), "too-many-definitions"));
}

TEST(MatlawAnalysis, RandomLawsAreValid) {
  std::mt19937 gen(172);
  for (int i = 0; i < 300; ++i) {
    law const d = test::random_law(gen);
    SCOPED_TRACE(write_matlaw(d));
    EXPECT_FALSE(has_errors(validate(d)));
    EXPECT_TRUE(parse_matlaw(write_matlaw(d)).ok());
  }
}

} // namespace numsim::codegen::matlaw
