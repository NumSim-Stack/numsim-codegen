// Names and references of a material law, and the syntax of its expressions.
#include "matlaw_test.h"

#include <numsim_codegen/matlaw/matlaw.h>

#include <cmath>

namespace numsim::codegen::matlaw {

namespace {

using test::errors_of;
using test::has_code;
using test::header;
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

TEST(MatlawAnalysis, UndefinedAndForwardReferences) {
  expect_error(with_body("energy = mu*tr(F)\n"), "undefined-name", 4, 10);
  expect_error(with_body("let J = det(G)\nenergy = J\n"), "undefined-name", 4,
               13);
  expect_error(with_body("let a = b + tr(F)\nlet b = det(F)\nenergy = a + b\n"),
               "forward-reference", 4, 9);
  expect_error(with_body("let a = tr(F) + a\nenergy = a\n"), "forward-reference",
               4, 17);
  expect_error(with_body("energy = tr(F) + det\n"), "undefined-name", 4, 18);
  // An error in a definition is reported once, not again at each use.
  expect_error(with_body("let a = det(G)\nlet b = a + 1\nenergy = a + b\n"),
               "undefined-name", 4, 13);
}

TEST(MatlawAnalysis, ExpressionCharactersAndNumbers) {
  expect_error(with_body("energy = tr(F{rank=2, dim=3})\n"), "invalid-character",
               4, 14);
  expect_error(with_body("energy = tr(F) < 3\n"), "invalid-character", 4, 16);
  expect_error(with_body("energy = tr(F) == 3\n"), "invalid-character", 4, 16);
  expect_error(with_body("energy = tr(F) % 3\n"), "invalid-character", 4, 16);
  expect_error(with_body("energy = tr(F); 3\n"), "invalid-character", 4, 15);
  expect_error(with_body("energy = \"tr(F)\"\n"), "invalid-character", 4, 10);
  // A number is written as in a parameter, but for the sign.
  (void)expect_ok(with_body("energy = 1.5e3*tr(F) + tr(F)*.5 + 2.*tr(F) + "
                            "tr(F)*2E-3 + 1e+2*det(F) + "
                            "100000000000000000000000*det(F)\n"));
  expect_error(with_body("energy = 1e*tr(F)\n"), "invalid-number", 4, 10);
  expect_error(with_body("energy = 1e999*tr(F)\n"), "invalid-number", 4, 10);
  expect_error(with_body("energy = 2x*tr(F)\n"), "invalid-number", 4, 10);
  expect_error(with_body("energy = 1.2.3*tr(F)\n"), "invalid-number", 4, 10);
  expect_error(with_body("energy = tr(F)*" + std::string(400, '9') + "\n"),
               "invalid-number", 4, 16);
}

TEST(MatlawAnalysis, SyntaxErrorsAreFoundAtTheirPlace) {
  expect_error(with_body("energy = tr(F) +\n"), "invalid-expression", 4, 16);
  expect_error(with_body("energy = tr(F) + (det(F)\n"), "invalid-expression", 4,
               18);
  expect_error(with_body("energy = tr(F)) + det(F)\n"), "invalid-expression", 4,
               15);
  expect_error(with_body("energy = tr(F] + det(F)\n"), "invalid-expression", 4,
               14);
  expect_error(with_body("energy = tr(F) det(F)\n"), "invalid-expression", 4, 16);
  expect_error(with_body("energy = tr(F) + * det(F)\n"), "invalid-expression", 4,
               18);
  expect_error(with_body("energy = +tr(F)\n"), "invalid-expression", 4, 10);
  expect_error(with_body("energy = tr(F)*+2\n"), "invalid-expression", 4, 16);
  expect_error(with_body("energy = tr()\n"), "invalid-expression", 4, 13);
  expect_error(with_body("energy = tr(F,)\n"), "invalid-expression", 4, 15);
  expect_error(with_body("energy = tr(F) + [1]\n"), "invalid-expression", 4, 18);
  expect_error(with_body("energy = tr(inner_product(F, [], F, [1]))\n"),
               "invalid-expression", 4, 31);
  expect_error(with_body("energy = tr(inner_product(F, [2.5], F, [1]))\n"),
               "invalid-expression", 4, 31);
  expect_error(with_body("energy = (tr(F) 2)\n"), "invalid-expression", 4, 17);
}

TEST(MatlawAnalysis, Warnings) {
  auto const r = parse_matlaw(with_body(
      "parameter a = 1\nparameter unused = 2\nlet J = det(F)\n"
      "let lonely = tr(F)\nlet chained = lonely + 1\n"
      "energy = a*J + J^2\n"));
  ASSERT_TRUE(r.ok());
  std::vector<std::string> seen;
  for (auto const &d : r.diagnostics) {
    EXPECT_EQ(d.level, severity::warning);
    seen.push_back(d.code + "@" + std::to_string(d.line) + ":" +
                   std::to_string(d.column));
  }
  EXPECT_EQ(seen, (std::vector<std::string>{"unused-parameter@5:11",
                                            "unused-definition@7:5",
                                            "unused-definition@8:5"}));
}

TEST(MatlawAnalysis, SeveralErrorsAreReportedInOrder) {
  auto const r = parse_matlaw(with_body(
      "parameter F = 1\nlet a = foo(G)\nlet b = det(F) +\nenergy = zz\n"));
  auto const errors = errors_of(r);
  ASSERT_EQ(errors.size(), 4u);
  EXPECT_EQ(errors[0].code, "shadows-input");
  EXPECT_EQ(errors[1].code, "undefined-name");
  EXPECT_EQ(errors[2].code, "invalid-expression");
  EXPECT_EQ(errors[3].code, "undefined-name");
  EXPECT_EQ(format_diagnostic(errors[0]),
            "<input>:4:11: error: 'F' is the deformation gradient and cannot "
            "be redefined [shadows-input]");
  EXPECT_TRUE(format_diagnostic(errors[3]).starts_with(
      "<input>:7:10: error: 'zz' is neither"));
}

TEST(MatlawAnalysis, Nesting) {
  auto const nested = [](std::size_t depth, std::string const &inner) {
    return std::string(depth, '(') + inner + std::string(depth, ')');
  };
  // tr( adds one level to the brackets around it.
  expect_ok(with_body("energy = " + nested(limits::nesting - 1, "tr(F)") + "\n"));
  expect_error(with_body("energy = " + nested(limits::nesting, "tr(F)") + "\n"),
               "nesting-too-deep", 4, 10 + limits::nesting + 2);
  // Unary minus runs and ^-chains count like brackets.
  expect_error(with_body("energy = " + std::string(limits::nesting + 1, '-') +
                         "tr(F)\n"),
               "nesting-too-deep", 4, 10 + limits::nesting);
  std::string chain = "tr(F)";
  for (std::size_t i = 0; i <= limits::nesting; ++i) chain += "^2";
  expect_error(with_body("energy = " + chain + "\n"), "nesting-too-deep", 4,
               15 + 2 * limits::nesting);
}

TEST(MatlawAnalysis, LawBuiltInCode) {
  law d;
  d.name = "Law";
  d.kinematics = "finite_strain";
  d.parameters.push_back({"mu", 2.0, {}, {}, "", {}});
  d.definitions.push_back({"J", "det(F)", {}});
  d.energy = "mu*J + nope";
  auto const diagnostics = validate(d);
  ASSERT_EQ(diagnostics.size(), 1u);
  EXPECT_EQ(diagnostics[0].code, "undefined-name");
  // No document: the column counts within the expression, the message names it.
  EXPECT_EQ(diagnostics[0].line, 0u);
  EXPECT_EQ(diagnostics[0].column, 8u);
  EXPECT_TRUE(diagnostics[0].message.starts_with("energy: "));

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
  d.energy = "mu*J # comment";
  EXPECT_TRUE(has_code(validate(d), "invalid-character"));
  d.energy = "";
  EXPECT_TRUE(has_code(validate(d), "empty-expression"));
  d.energy = "mu*J";
  d.definitions.resize(limits::definitions + 1, {"x", "1", {}});
  EXPECT_TRUE(has_code(validate(d), "too-many-definitions"));
}

namespace {

// Whatever the bytes, the reader returns: a law and no error, or errors.
void expect_well_behaved(std::string const &text) {
  parse_result r;
  ASSERT_NO_THROW(r = parse_matlaw(text, "fuzz.matlaw"));
  EXPECT_EQ(r.ok(), !has_errors(r.diagnostics));
  for (auto const &d : r.diagnostics) {
    EXPECT_FALSE(d.code.empty());
    EXPECT_FALSE(d.message.empty());
    EXPECT_EQ(d.file, "fuzz.matlaw");
  }
  ASSERT_NO_THROW((void)diagnostics_to_json(r.diagnostics));
  if (!r.ok()) return;
  std::string const canonical = write_matlaw(*r.document);
  auto const again = parse_matlaw(canonical);
  ASSERT_TRUE(again.ok()) << canonical;
  EXPECT_EQ(*again.document, *r.document);
}

} // namespace

TEST(MatlawAnalysis, RandomLawsAreValid) {
  std::mt19937 gen(172);
  for (int i = 0; i < 300; ++i) {
    law const d = test::random_law(gen);
    SCOPED_TRACE(write_matlaw(d));
    EXPECT_FALSE(has_errors(validate(d)));
    EXPECT_TRUE(parse_matlaw(write_matlaw(d)).ok());
  }
}

TEST(MatlawAnalysis, RandomTokens) {
  static constexpr char const *pieces[] = {
      "matlaw", "1", "name", "kinematics", "finite_strain", "parameter", "let",
      "energy", "=", " ", " ", "\n", "\n", "\\\n", "#", "\"", "min", "max",
      "doc", "F", "a", "b", "J", "tr(", "det(", "trans(", "inner_product(",
      "identity_tensor(3, 2)", "pow(", "log(", "(", ")", "[", "]", ",", "+",
      "-", "*", "/", "^", "2", "0.5", "1e9", "-", "_", "{", "}", "<", "\t",
      "\r\n", "\xC3\xA4", "sqrt(", "exp("};
  std::mt19937 gen(2);
  std::uniform_int_distribution<std::size_t> piece(0, std::size(pieces) - 1);
  std::uniform_int_distribution<std::size_t> count(0, 120);
  for (int i = 0; i < 3000; ++i) {
    std::string text = i % 3 == 0 ? "" : header;
    for (std::size_t k = count(gen); k-- > 0;) text += pieces[piece(gen)];
    expect_well_behaved(text);
  }
}

// Shapes that drive recursion in a parser or in the expression visitors.
TEST(MatlawAnalysis, DeepAndLongExpressions) {
  for (std::size_t depth : {limits::nesting - 1, limits::nesting + 1,
                            std::size_t{5000}}) {
    for (std::string const open : {"(", "tr(", "exp(", "-", "inv(", "["}) {
      std::string e;
      for (std::size_t i = 0; i < depth; ++i) e += open;
      e += "F";
      if (open != "-")
        for (std::size_t i = 0; i < depth; ++i) e += open == "[" ? "]" : ")";
      expect_well_behaved(with_body("energy = tr(" + e + ")\n"));
      expect_well_behaved(with_body("let a = " + e + "\nenergy = tr(F)\n"));
    }
  }
  for (std::string const step :
       {"+tr(F)", "-det(F)", "*dot(F)", "/det(F)", "^2", "+mu*tr(F)"}) {
    std::string e = "tr(F)";
    while (e.size() + step.size() <= 16384) e += step;
    expect_well_behaved(with_body("parameter mu = 1\nenergy = " + e + "\n"));
  }
}

} // namespace numsim::codegen::matlaw
