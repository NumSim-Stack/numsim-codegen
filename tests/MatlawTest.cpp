#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/matlaw/matlaw.h>
#include <numsim_codegen/targets/numsim_material.h>

#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/sequence.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace numsim::codegen::matlaw {

namespace {

std::string read_file(std::string const &relative) {
  std::ifstream is(std::string(NUMSIM_CODEGEN_SOURCE_DIR) + "/" + relative,
                   std::ios::binary);
  EXPECT_TRUE(is) << relative;
  std::ostringstream os;
  os << is.rdbuf();
  return os.str();
}

constexpr char const *header = "matlaw 1\nname Law\nkinematics finite_strain\n";

// A valid document around the given statements (line 4 onwards).
std::string with_body(std::string const &body) { return header + body; }

std::vector<diagnostic> errors_of(parse_result const &r) {
  std::vector<diagnostic> out;
  for (auto const &d : r.diagnostics)
    if (d.level == severity::error) out.push_back(d);
  return out;
}

bool has_code(std::vector<diagnostic> const &diagnostics, std::string_view code) {
  return std::any_of(diagnostics.begin(), diagnostics.end(),
                     [&](diagnostic const &d) { return d.code == code; });
}

// The document must be refused with exactly one error: this code, here.
void expect_error(std::string const &text, std::string_view code,
                  std::size_t line, std::size_t column) {
  SCOPED_TRACE(text.substr(0, 300));
  auto const r = parse_matlaw(text, "doc.matlaw");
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

law expect_ok(std::string const &text) {
  auto const r = parse_matlaw(text, "doc.matlaw");
  EXPECT_TRUE(r.ok()) << text.substr(0, 300) << "\n"
                      << (r.diagnostics.empty()
                              ? std::string()
                              : format_diagnostic(r.diagnostics.front()));
  return r.ok() ? *r.document : law{};
}

constexpr char const *example_files[] = {"examples/matlaw/neo_hooke.matlaw",
                                         "examples/matlaw/mooney_rivlin.matlaw",
                                         "examples/matlaw/yeoh.matlaw",
                                         "tests/matlaw/all_functions.matlaw"};

} // namespace

// ─── Reading ────────────────────────────────────────────────────────────────

TEST(MatlawRead, NeoHookeExample) {
  auto const r = parse_matlaw(read_file("examples/matlaw/neo_hooke.matlaw"));
  ASSERT_TRUE(r.ok());
  auto const &d = *r.document;
  EXPECT_EQ(d.version, 1);
  EXPECT_EQ(d.name, "NeoHooke");
  EXPECT_EQ(d.kinematics, "finite_strain");
  ASSERT_EQ(d.parameters.size(), 2u);
  EXPECT_EQ(d.parameters[0].name, "mu");
  EXPECT_EQ(d.parameters[0].default_value, 4.0);
  EXPECT_EQ(d.parameters[0].min, 0.0);
  EXPECT_FALSE(d.parameters[0].max.has_value());
  EXPECT_EQ(d.parameters[0].doc, "shear modulus");
  EXPECT_EQ(d.parameters[1].name, "lambda");
  EXPECT_EQ(d.parameters[1].default_value, 7.5);
  ASSERT_EQ(d.definitions.size(), 3u);
  EXPECT_EQ(d.definitions[0].name, "C");
  EXPECT_EQ(d.definitions[0].expression,
            "inner_product(trans(F), [2], F, [1])");
  EXPECT_EQ(d.definitions[2].name, "J");
  EXPECT_EQ(d.energy, "mu/2*(I1 - 3) - mu*log(J) + lambda/2*pow(log(J), 2)");
  // The only diagnostic is the warning about the unguarded logarithm.
  ASSERT_EQ(r.diagnostics.size(), 1u);
  EXPECT_EQ(r.diagnostics[0].level, severity::warning);
  EXPECT_EQ(r.diagnostics[0].code, "unguarded-domain");
  EXPECT_EQ(r.diagnostics[0].line, 15u);
  EXPECT_EQ(r.diagnostics[0].column, 29u);
}

TEST(MatlawRead, EveryExampleIsValid) {
  for (auto const *file : example_files) {
    SCOPED_TRACE(file);
    auto const r = parse_matlaw(read_file(file), file);
    EXPECT_TRUE(r.ok());
    EXPECT_FALSE(has_errors(r.diagnostics));
  }
}

TEST(MatlawRead, LayoutDoesNotMatter) {
  auto const plain = expect_ok(with_body(
      "parameter mu = 2 doc \"a # b\"\nlet J = det(F)\nenergy = mu*J + tr(F)\n"));
  auto const untidy = expect_ok(
      "\xEF\xBB\xBF# comment\r\n\r\n  matlaw   1  # version\r\n"
      "name Law\r\nkinematics\tfinite_strain\r\n\r\n"
      "parameter  mu=2   doc \"a # b\"   # the '#' in the text stays\r\n"
      "let J=det( F )\r\n"
      "energy = mu * J \\\r\n   + tr(F)   # two lines\r\n");
  EXPECT_EQ(plain.parameters, untidy.parameters);
  EXPECT_EQ(untidy.parameters[0].doc, "a # b");
  EXPECT_EQ(untidy.definitions[0].expression, "det( F )");
  EXPECT_EQ(untidy.energy, "mu * J + tr(F)");
}

TEST(MatlawRead, PositionsOfStatements) {
  auto const d = expect_ok(with_body(
      "parameter mu = 2\n  let  J = det(F)\nenergy =  mu*J\n"));
  EXPECT_EQ(d.name_position.line, 2u);
  EXPECT_EQ(d.name_position.column, 6u);
  EXPECT_EQ(d.kinematics_position.line, 3u);
  EXPECT_EQ(d.kinematics_position.column, 12u);
  EXPECT_EQ(d.parameters[0].position.line, 4u);
  EXPECT_EQ(d.parameters[0].position.column, 11u);
  EXPECT_EQ(d.definitions[0].position.line, 5u);
  EXPECT_EQ(d.definitions[0].position.column, 8u);
  EXPECT_EQ(d.energy_position.line, 6u);
  EXPECT_EQ(d.energy_position.column, 11u);
}

TEST(MatlawRead, ParameterNumbers) {
  auto const d = expect_ok(with_body(
      "parameter a = 1e3\nparameter b = -2.5E-2 min -1 max +1\n"
      "parameter c = .5\nparameter d = 7.\n"
      "energy = (a + b + c + d)*tr(F)\n"));
  EXPECT_EQ(d.parameters[0].default_value, 1000.0);
  EXPECT_EQ(d.parameters[1].default_value, -0.025);
  EXPECT_EQ(d.parameters[1].min, -1.0);
  EXPECT_EQ(d.parameters[1].max, 1.0);
  EXPECT_EQ(d.parameters[2].default_value, 0.5);
  EXPECT_EQ(d.parameters[3].default_value, 7.0);
}

// ─── Diagnostics: the statement level ───────────────────────────────────────

TEST(MatlawDiagnostics, VersionLine) {
  expect_error("", "missing-version", 1, 1);
  expect_error("# only a comment\n\n", "missing-version", 2, 1);
  expect_error("name Law\n", "missing-version", 1, 1);
  expect_error("\n  energy = tr(F)\n", "missing-version", 2, 3);
  expect_error("matlaw\n", "malformed-version", 1, 7);
  expect_error("matlaw one\n", "malformed-version", 1, 8);
  expect_error("matlaw 1.0\n", "malformed-version", 1, 8);
  expect_error("matlaw 1 2\n", "malformed-version", 1, 8);
  expect_error("matlaw -1\n", "malformed-version", 1, 8);
  expect_error("matlaw 12345678901\n", "malformed-version", 1, 8);
  expect_error("matlaw 2\nname Law\n", "unsupported-version", 1, 8);
  expect_error("matlaw 0\n", "unsupported-version", 1, 8);
  expect_error("matlaw1\n", "missing-version", 1, 1);
}

TEST(MatlawDiagnostics, UnknownKey) {
  expect_error(with_body("fibre a0 = 1\nenergy = tr(F)\n"), "unknown-key", 4, 1);
  expect_error(with_body("  Energy = tr(F)\nenergy = tr(F)\n"), "unknown-key", 4,
               3);
  expect_error(with_body("include other.matlaw\nenergy = tr(F)\n"),
               "unknown-key", 4, 1);
}

TEST(MatlawDiagnostics, MalformedStatements) {
  expect_error(with_body("= 3\nenergy = tr(F)\n"), "malformed-statement", 4, 1);
  expect_error(with_body("let = 3\nenergy = tr(F)\n"), "malformed-statement", 4,
               5);
  expect_error(with_body("let x 3\nenergy = tr(F)\n"), "malformed-statement", 4,
               7);
  expect_error(with_body("let x\nenergy = tr(F)\n"), "malformed-statement", 4,
               6);
  expect_error(with_body("let x-y = 3\nenergy = tr(F)\n"),
               "malformed-statement", 4, 5);
  expect_error(with_body("energy tr(F)\n"), "malformed-statement", 4, 8);
  expect_error("matlaw 1\nname\nkinematics finite_strain\nenergy = tr(F)\n",
               "malformed-statement", 2, 5);
  expect_error("matlaw 1\nname A B\nkinematics finite_strain\nenergy = tr(F)\n",
               "malformed-statement", 2, 6);
  expect_error(with_body("parameter a = 1 unit 3\nenergy = a*tr(F)\n"),
               "malformed-statement", 4, 17);
  expect_error(with_body("parameter a = 1 min 0 min 0\nenergy = a*tr(F)\n"),
               "malformed-statement", 4, 23);
  expect_error(with_body("parameter a = 1 doc x\nenergy = a*tr(F)\n"),
               "malformed-statement", 4, 21);
  expect_error(with_body("parameter a = 1 doc \"x\"y\nenergy = a*tr(F)\n"),
               "malformed-statement", 4, 24);
  expect_error(with_body("parameter a = 1 doc \"x\nenergy = a*tr(F)\n"),
               "unterminated-string", 4, 21);
}

TEST(MatlawDiagnostics, ParameterValues) {
  expect_error(with_body("parameter a = x\nenergy = a*tr(F)\n"),
               "invalid-number", 4, 15);
  expect_error(with_body("parameter a =\nenergy = a*tr(F)\n"), "invalid-number",
               4, 14);
  expect_error(with_body("parameter a = 1e999\nenergy = a*tr(F)\n"),
               "invalid-number", 4, 15);
  expect_error(with_body("parameter a = nan\nenergy = a*tr(F)\n"),
               "invalid-number", 4, 15);
  expect_error(with_body("parameter a = inf\nenergy = a*tr(F)\n"),
               "invalid-number", 4, 15);
  expect_error(with_body("parameter a = 0x10\nenergy = a*tr(F)\n"),
               "invalid-number", 4, 15);
  expect_error(with_body("parameter a = 1 max 1e\nenergy = a*tr(F)\n"),
               "invalid-number", 4, 21);
  expect_error(with_body("parameter a = 1 min 2\nenergy = a*tr(F)\n"),
               "invalid-bounds", 4, 11);
  expect_error(with_body("parameter a = 1 min 2 max 0\nenergy = a*tr(F)\n"),
               "invalid-bounds", 4, 11);
  expect_error(with_body("parameter a = 5 max 4\nenergy = a*tr(F)\n"),
               "invalid-bounds", 4, 11);
  expect_error(with_body("parameter a = 1 doc \"a\\b\"\nenergy = a*tr(F)\n"),
               "invalid-doc", 4, 11);
  expect_error(with_body("parameter a = 1 doc \"" + std::string(257, 'x') +
                         "\"\nenergy = a*tr(F)\n"),
               "invalid-doc", 4, 11);
}

TEST(MatlawDiagnostics, DuplicateAndOrder) {
  expect_error("matlaw 1\nmatlaw 1\nname Law\nkinematics finite_strain\n"
               "energy = tr(F)\n",
               "duplicate-statement", 2, 1);
  expect_error("matlaw 1\nname Law\nname Law\nkinematics finite_strain\n"
               "energy = tr(F)\n",
               "duplicate-statement", 3, 1);
  expect_error(with_body("kinematics finite_strain\nenergy = tr(F)\n"),
               "duplicate-statement", 4, 1);
  expect_error(with_body("energy = tr(F)\nenergy = det(F)\n"),
               "duplicate-statement", 5, 1);
  expect_error("matlaw 1\nname Law\nparameter a = 1\nkinematics finite_strain\n"
               "energy = a*tr(F)\n",
               "statement-order", 4, 1);
  expect_error(with_body("let J = det(F)\nparameter a = 1\nenergy = a*J\n"),
               "statement-order", 5, 1);
  expect_error(with_body("energy = tr(F)\nlet J = det(F)\n"), "statement-order",
               5, 1);
  expect_error(with_body("energy = tr(F)\nparameter a = 1\n"), "statement-order",
               5, 1);
}

TEST(MatlawDiagnostics, MissingStatements) {
  expect_error("matlaw 1\nkinematics finite_strain\nenergy = tr(F)\n",
               "missing-statement", 3, 1);
  expect_error("matlaw 1\nname Law\nenergy = tr(F)\n", "missing-statement", 3,
               1);
  expect_error(with_body("parameter a = 1\n"), "missing-statement", 4, 1);
  auto const r = parse_matlaw("matlaw 1\n");
  EXPECT_EQ(errors_of(r).size(), 3u);
}

TEST(MatlawDiagnostics, CharactersAndContinuation) {
  expect_error(with_body("energy = tr(F)\x01\n"), "invalid-character", 4, 15);
  expect_error(with_body("energy = tr(F) + \xC3\xA4\n"), "invalid-character", 4,
               18);
  expect_error(with_body(std::string("energy = tr(F)") + '\0' + "\n"),
               "invalid-character", 4, 15);
  expect_error(with_body("energy = tr(F)\rlet\n"), "invalid-character", 4, 15);
  expect_error(with_body("energy = tr(F) + \\"), "dangling-continuation", 4, 18);
  expect_error(with_body("energy = tr(F) + \\\n"), "dangling-continuation", 4,
               18);
  // Anything goes in a comment.
  expect_ok(with_body(std::string("energy = tr(F) # \xC3\xA4 \x01 ") + '\0' +
                      " \\\n"));
}

TEST(MatlawDiagnostics, EmptyExpressions) {
  expect_error(with_body("let x =\nenergy = tr(F)\n"), "empty-expression", 4, 8);
  expect_error(with_body("let x =   # nothing\nenergy = tr(F)\n"),
               "empty-expression", 4, 8);
  expect_error(with_body("energy =\n"), "empty-expression", 4, 9);
}

// ─── Diagnostics: names ─────────────────────────────────────────────────────

TEST(MatlawDiagnostics, LawName) {
  auto const doc = [](std::string const &name) {
    return "matlaw 1\nname " + name +
           "\nkinematics finite_strain\nenergy = tr(F)\n";
  };
  expect_error(doc("_Law"), "invalid-name", 2, 6);
  expect_error(doc("My__Law"), "invalid-name", 2, 6);
  expect_error(doc("L" + std::string(64, 'a')), "invalid-name", 2, 6);
  expect_error(doc("class"), "reserved-name", 2, 6);
  expect_error(doc("double"), "reserved-name", 2, 6);
  expect_error(doc("base"), "reserved-name", 2, 6);
  expect_error(doc("value_type"), "reserved-name", 2, 6);
  expect_error(doc("std"), "reserved-name", 2, 6);
  expect_error(doc("numsim"), "reserved-name", 2, 6);
  expect_error(doc("tmech"), "reserved-name", 2, 6);
  expect_error(doc("m_stress"), "reserved-name", 2, 6);
  expect_error(doc("compute"), "reserved-name", 2, 6);
  expect_error("matlaw 1\nname 9Law\nkinematics finite_strain\n"
               "energy = tr(F)\n",
               "invalid-name", 2, 6);
  expect_ok(doc("L" + std::string(63, 'a')));
  expect_ok(doc("Neo_Hooke_2"));
}

TEST(MatlawDiagnostics, Kinematics) {
  expect_error("matlaw 1\nname Law\nkinematics small_strain\nenergy = tr(F)\n",
               "unsupported-kinematics", 3, 12);
  expect_error("matlaw 1\nname Law\nkinematics Finite_Strain\nenergy = tr(F)\n",
               "unsupported-kinematics", 3, 12);
}

TEST(MatlawDiagnostics, ParameterNames) {
  auto const doc = [](std::string const &name) {
    return with_body("parameter " + name + " = 1\nenergy = tr(F)\n");
  };
  expect_error(doc("F"), "shadows-input", 4, 11);
  expect_error(doc("for"), "reserved-name", 4, 11);
  expect_error(doc("name"), "reserved-name", 4, 11);
  expect_error(doc("stress"), "reserved-name", 4, 11);
  expect_error(doc("tangent"), "reserved-name", 4, 11);
  expect_error(doc("deformation_gradient"), "reserved-name", 4, 11);
  expect_error(doc("deformation_gradient_source"), "reserved-name", 4, 11);
  expect_error(doc("out_stress"), "reserved-name", 4, 11);
  expect_error(doc("log"), "reserved-name", 4, 11);
  expect_error(doc("trace"), "reserved-name", 4, 11);
  expect_error(doc("_a"), "invalid-name", 4, 11);
  expect_error(doc("a__b"), "invalid-name", 4, 11);
  expect_error(with_body("parameter a = 1\nparameter a = 2\nenergy = a*tr(F)\n"),
               "duplicate-name", 5, 11);
}

TEST(MatlawDiagnostics, DefinitionNames) {
  expect_error(with_body("let F = trans(F)\nenergy = tr(F)\n"), "shadows-input",
               4, 5);
  expect_error(with_body("parameter a = 1\nlet a = det(F)\nenergy = a*tr(F)\n"),
               "shadows-parameter", 5, 5);
  expect_error(with_body("let J = det(F)\nlet J = tr(F)\nenergy = J\n"),
               "duplicate-name", 5, 5);
  expect_error(with_body("let det = det(F)\nenergy = tr(F)\n"), "reserved-name",
               4, 5);
  expect_error(with_body("let new = det(F)\nenergy = tr(F)\n"), "reserved-name",
               4, 5);
  expect_error(with_body("let J_ = det(F)\nlet J__2 = J_\nenergy = J_\n"),
               "invalid-name", 5, 5);
}

TEST(MatlawDiagnostics, UndefinedAndForwardReferences) {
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

// ─── Diagnostics: expressions ───────────────────────────────────────────────

TEST(MatlawDiagnostics, ExpressionCharactersAndNumbers) {
  expect_error(with_body("energy = tr(F{rank=2, dim=3})\n"), "invalid-character",
               4, 14);
  expect_error(with_body("energy = tr(F) < 3\n"), "invalid-character", 4, 16);
  expect_error(with_body("energy = tr(F) == 3\n"), "invalid-character", 4, 16);
  expect_error(with_body("energy = tr(F) % 3\n"), "invalid-character", 4, 16);
  expect_error(with_body("energy = tr(F); 3\n"), "invalid-character", 4, 15);
  expect_error(with_body("energy = \"tr(F)\"\n"), "invalid-character", 4, 10);
  expect_error(with_body("energy = 1.5e3*tr(F)\n"), "invalid-number", 4, 10);
  expect_error(with_body("energy = tr(F)*.5\n"), "invalid-number", 4, 16);
  (void)expect_ok(with_body("energy = 2.*tr(F) + 0.5*det(F)\n"));
  expect_error(with_body("energy = tr(F)*2E-3\n"), "invalid-number", 4, 16);
  expect_error(with_body("energy = 2x*tr(F)\n"), "invalid-number", 4, 10);
  expect_error(with_body("energy = 1.2.3*tr(F)\n"), "invalid-number", 4, 10);
  expect_error(with_body("energy = tr(F)*" + std::string(400, '9') + "\n"),
               "invalid-number", 4, 16);
}

TEST(MatlawDiagnostics, Functions) {
  expect_error(with_body("energy = foo(F)\n"), "unknown-function", 4, 10);
  expect_error(with_body("energy = tr(F) + otimes(F, F)\n"), "unknown-function",
               4, 18);
  expect_error(with_body("energy = tr(F) + eigenvalue(F, 1)\n"),
               "unknown-function", 4, 18);
  expect_error(with_body("energy = if_then_else(1, 2, 3)*tr(F)\n"),
               "unknown-function", 4, 10);
  expect_error(with_body("energy = tr(identity_tensor(3, 4))\n"),
               "unsupported-tensor", 4, 13);
  expect_error(with_body("energy = tr(identity_tensor(2, 2))\n"),
               "unsupported-tensor", 4, 13);
  expect_error(with_body("energy = tr(identity_tensor(1000000, 8))\n"),
               "unsupported-tensor", 4, 13);
  expect_error(with_body("energy = tr(log(F))\n"), "unsupported-function", 4, 13);
  expect_error(with_body("let C = inner_product(trans(F), [2], F, [1])\n"
                         "energy = dot(sqrt(C))\n"),
               "unsupported-function", 5, 14);
  expect_error(with_body("energy = tr(exp(F - trans(F)))\n"),
               "unsupported-function", 4, 13);
  // A power of a tensor has no spelling; second_invariant is left out because
  // its derivative needs one.
  expect_error(with_body("energy = tr(pow(F, 2))\n"), "invalid-expression", 4,
               13);
  expect_error(with_body("energy = tr(F^2)\n"), "invalid-expression", 4, 14);
  expect_error(with_body("energy = second_invariant(F)\n"), "unknown-function",
               4, 10);
}

TEST(MatlawDiagnostics, ParserErrorsKeepTheirPosition) {
  // Found before the parser runs: brackets and a trailing operator.
  expect_error(with_body("energy = tr(F) +\n"), "invalid-expression", 4, 16);
  expect_error(with_body("energy = tr(F) + (det(F)\n"), "invalid-expression", 4,
               18);
  expect_error(with_body("energy = tr(F)) + det(F)\n"), "invalid-expression", 4,
               15);
  expect_error(with_body("energy = tr(F] + det(F)\n"), "invalid-expression", 4,
               14);
  // Errors of the numsim-cas parser, mapped to the document.
  expect_error(with_body("energy = tr(F) det(F)\n"), "invalid-expression", 4, 16);
  expect_error(with_body("energy = tr(F) + * det(F)\n"), "invalid-expression", 4,
               16);
  expect_error(with_body("energy = tr(F, F)\n"), "invalid-expression", 4, 10);
  expect_error(with_body("energy = tr(F) + sin(det(F))\n"), "invalid-expression",
               4, 18);
  // tensor*tensor is refused by the parser at the operator.
  expect_error(with_body("let C = trans(F)*F\nenergy = tr(C)\n"),
               "invalid-expression", 4, 17);
  // On a continuation line.
  expect_error(with_body("energy = tr(F) \\\n   + det(F) \\\n   + 2 3\n"),
               "invalid-expression", 6, 8);
  // Behind a name that stands for a scalar function of F (rewritten for the
  // parser): the column is the one of the document.
  expect_error(with_body("let I1 = tr(F)\nlet J = det(F)\n"
                         "energy = I1*J + I1 J\n"),
               "invalid-expression", 6, 20);
  expect_error(with_body("let I1 = tr(F)\nenergy = I1 + I1*F\n"),
               "invalid-expression", 5, 17);
  // Errors of the expression constructors carry no position of their own.
  expect_error(with_body("energy = tr(inner_product(F, [5], F, [1]))\n"),
               "invalid-expression", 4, 10);
  expect_error(with_body("let a = F + tr(F)\nenergy = tr(F)\n"),
               "invalid-expression", 4, 10);
}

TEST(MatlawDiagnostics, EnergyType) {
  expect_error(with_body("energy = trans(F)\n"), "energy-not-scalar", 4, 10);
  expect_error(with_body("let C = inner_product(trans(F), [2], F, [1])\n"
                         "energy = C\n"),
               "energy-not-scalar", 5, 10);
  expect_error(with_body("parameter a = 1\nenergy = 2*a\n"),
               "energy-independent-of-input", 5, 10);
  expect_error(with_body("energy = tr(identity_tensor(3, 2))\n"),
               "energy-independent-of-input", 4, 10);
  expect_error(with_body("energy = tr(F) - tr(F)\n"),
               "energy-independent-of-input", 4, 10);
}

TEST(MatlawDiagnostics, Warnings) {
  auto const r = parse_matlaw(with_body(
      "parameter a = 1\nparameter unused = 2\nlet J = det(F)\n"
      "let lonely = tr(F)\nlet chained = lonely + 1\n"
      "energy = a*sqrt(J) + J^(1/2) + J^2 + pow(J, -3) + pow(J, a)\n"));
  ASSERT_TRUE(r.ok());
  std::vector<std::string> seen;
  for (auto const &d : r.diagnostics) {
    EXPECT_EQ(d.level, severity::warning);
    seen.push_back(d.code + "@" + std::to_string(d.line) + ":" +
                   std::to_string(d.column));
  }
  EXPECT_EQ(seen, (std::vector<std::string>{
                      "unused-parameter@5:11", "unused-definition@7:5",
                      "unused-definition@8:5", "unguarded-domain@9:12",
                      "unguarded-domain@9:23"}));
}

TEST(MatlawDiagnostics, SeveralErrorsAreReportedInOrder) {
  auto const r = parse_matlaw(with_body(
      "parameter F = 1\nlet a = foo(F)\nlet b = det(F) +\nenergy = zz\n"));
  auto const errors = errors_of(r);
  ASSERT_EQ(errors.size(), 4u);
  EXPECT_EQ(errors[0].code, "shadows-input");
  EXPECT_EQ(errors[1].code, "unknown-function");
  EXPECT_EQ(errors[2].code, "invalid-expression");
  EXPECT_EQ(errors[3].code, "undefined-name");
  EXPECT_EQ(format_diagnostic(errors[0]),
            "<input>:4:11: error: 'F' is the deformation gradient and cannot "
            "be redefined [shadows-input]");
  EXPECT_TRUE(format_diagnostic(errors[3]).starts_with(
      "<input>:7:10: error: 'zz' is neither"));
}

// ─── Limits ─────────────────────────────────────────────────────────────────

TEST(MatlawLimits, InputSize) {
  std::string big = with_body("energy = tr(F)\n");
  big += "#" + std::string(limits::input_bytes, 'x') + "\n";
  auto const r = parse_matlaw(big, "doc.matlaw");
  auto const errors = errors_of(r);
  ASSERT_EQ(errors.size(), 1u);
  EXPECT_EQ(errors[0].code, "input-too-large");
  std::string fits = with_body("energy = tr(F)\n");
  fits += "#" + std::string(limits::input_bytes - fits.size() - 2, 'x') + "\n";
  ASSERT_EQ(fits.size(), limits::input_bytes);
  expect_ok(fits);
}

TEST(MatlawLimits, Counts) {
  std::string body;
  std::string sum = "0";
  for (std::size_t i = 0; i < limits::parameters; ++i) {
    body += "parameter p" + std::to_string(i) + " = 1\n";
    sum += "+p" + std::to_string(i);
  }
  expect_ok(with_body(body + "energy = (" + sum + ")*tr(F)\n"));
  expect_error(with_body(body + "parameter extra = 1\nenergy = tr(F)\n"),
               "too-many-parameters", 4 + limits::parameters, 1);

  body.clear();
  for (std::size_t i = 0; i < limits::definitions; ++i)
    body += "let d" + std::to_string(i) + " = " +
            (i == 0 ? std::string("tr(F)") : "d" + std::to_string(i - 1) + " + 1") +
            "\n";
  expect_ok(with_body(body + "energy = d" +
                      std::to_string(limits::definitions - 1) + "\n"));
  expect_error(with_body(body + "let extra = 1\nenergy = d0\n"),
               "too-many-definitions", 4 + limits::definitions, 1);
}

TEST(MatlawLimits, ExpressionLength) {
  std::string sum = "tr(F)";
  while (sum.size() + 6 <= limits::expression_bytes) sum += "+tr(F)";
  expect_ok(with_body("energy = " + sum + "\n"));
  expect_error(with_body("energy = " + sum + std::string(40, '+') + "tr(F)\n"),
               "expression-too-long", 4, 10);
}

TEST(MatlawLimits, Nesting) {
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

TEST(MatlawLimits, ExpandedDefinitions) {
  // Nesting adds up through definitions.
  auto const nested = [](std::size_t depth, std::string const &inner) {
    return std::string(depth, '(') + inner + std::string(depth, ')');
  };
  std::string const a = "let a = " + nested(60, "tr(F)") + "\n";
  std::string const b = "let b = " + nested(60, "a") + "\n";
  expect_ok(with_body(a + b + "energy = b\n"));
  expect_error(with_body(a + b + "let c = " + nested(10, "b") + "\nenergy = c\n"),
               "law-too-large", 6, 9);

  // Each definition doubles the size of the previous one.
  std::string body = "let d0 = tr(F)\n";
  for (int k = 1; k <= 11; ++k)
    body += "let d" + std::to_string(k) + " = d" + std::to_string(k - 1) + "*d" +
            std::to_string(k - 1) + " + " + std::to_string(k) + "\n";
  expect_error(with_body(body + "energy = d11\n"), "law-too-large", 15, 11);
}

// ─── Writing and round trips ────────────────────────────────────────────────

TEST(MatlawWrite, CanonicalNeoHooke) {
  auto const d =
      expect_ok(read_file("examples/matlaw/neo_hooke.matlaw"));
  EXPECT_EQ(write_matlaw(d),
            "matlaw 1\n"
            "name NeoHooke\n"
            "kinematics finite_strain\n"
            "\n"
            "parameter mu = 4 min 0 doc \"shear modulus\"\n"
            "parameter lambda = 7.5 doc \"first Lame parameter\"\n"
            "\n"
            "let C = inner_product(trans(F), [2], F, [1])\n"
            "let I1 = trace(C)\n"
            "let J = det(F)\n"
            "\n"
            "energy = mu/2*(I1 - 3) - mu*log(J) + lambda/2*pow(log(J), 2)\n");
}

TEST(MatlawWrite, ExamplesRoundTrip) {
  for (auto const *file : example_files) {
    SCOPED_TRACE(file);
    auto const first = expect_ok(read_file(file));
    auto const text = write_matlaw(first);
    auto const second = expect_ok(text);
    EXPECT_EQ(first, second);
    EXPECT_EQ(write_matlaw(second), text);
  }
}

TEST(MatlawWrite, NumbersReadBackExactly) {
  std::mt19937_64 gen(172);
  std::vector<double> values{0.0,    -0.0,   1.0,     0.1,    1e300,
                             -1e-300, 5e-324, 1.7976931348623157e308,
                             1.0 / 3.0, 123456789.125};
  for (int i = 0; i < 2000; ++i) {
    std::uint64_t const bits = gen();
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof v);
    if (std::isfinite(v)) values.push_back(v);
  }
  for (double const v : values) {
    law d;
    d.name = "Law";
    d.kinematics = "finite_strain";
    d.parameters.push_back({"a", v, {}, {}, "", {}});
    d.energy = "a*tr(F)";
    auto const r = parse_matlaw(write_matlaw(d));
    ASSERT_TRUE(r.ok()) << format_number(v);
    double const back = r.document->parameters[0].default_value;
    EXPECT_EQ(std::memcmp(&back, &v, sizeof v), 0) << format_number(v);
  }
}

namespace {

// A valid law of random shape. Names are tracked by what they stand for.
law random_law(std::mt19937 &gen) {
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

} // namespace

TEST(MatlawWrite, RandomLawsRoundTrip) {
  std::mt19937 gen(172);
  for (int i = 0; i < 300; ++i) {
    law const d = random_law(gen);
    std::string const text = write_matlaw(d);
    SCOPED_TRACE(text);
    auto const r = parse_matlaw(text);
    ASSERT_TRUE(r.ok()) << format_diagnostic(errors_of(r).front());
    EXPECT_EQ(*r.document, d);
    EXPECT_EQ(write_matlaw(*r.document), text);
    EXPECT_FALSE(has_errors(validate(d)));
  }
}

TEST(MatlawWrite, EqualityIgnoresPositionsAndSpacing) {
  law a;
  a.name = "Law";
  a.kinematics = "finite_strain";
  a.definitions.push_back({"J", "det(F)", {}});
  a.energy = "J  +\n tr(F)";
  law b = a;
  b.energy = " J + tr(F) ";
  b.energy_position = {3, 4};
  b.definitions[0].position = {9, 9};
  EXPECT_EQ(a, b);
  b.energy = "J+tr(F)";
  EXPECT_FALSE(a == b);
}

// ─── Laws built in code ─────────────────────────────────────────────────────

TEST(MatlawValidate, LawBuiltInCode) {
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

  d.energy = "mu*J";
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

// ─── The recipe ─────────────────────────────────────────────────────────────

TEST(MatlawBuild, ModelOfTheNeoHookeExample) {
  auto const d = expect_ok(read_file("examples/matlaw/neo_hooke.matlaw"));
  auto const built = build_model(d);
  ASSERT_TRUE(built.ok());
  auto const &model = *built.model;
  EXPECT_EQ(model.name(), "NeoHooke");
  ASSERT_EQ(model.parameters().size(), 2u);
  EXPECT_EQ(model.parameters()[0].name, "mu");
  EXPECT_EQ(model.parameters()[0].default_value, 4.0);
  EXPECT_EQ(model.parameters()[0].doc, "shear modulus");
  EXPECT_EQ(model.parameters()[1].name, "lambda");
  ASSERT_EQ(model.inputs().size(), 1u);
  EXPECT_EQ(model.inputs()[0].name, "deformation_gradient");
  EXPECT_EQ(model.inputs()[0].rank, 2u);
  EXPECT_EQ(model.inputs()[0].dim, 3u);
  ASSERT_EQ(model.outputs().size(), 1u);
  EXPECT_EQ(model.outputs()[0].name, "stress");
  ASSERT_EQ(model.tangents().size(), 1u);
  EXPECT_EQ(model.tangents()[0].name, "tangent");
  EXPECT_EQ(model.tangents()[0].of_output, "stress");
  EXPECT_EQ(model.tangents()[0].wrt_input, "deformation_gradient");
  EXPECT_TRUE(NumSimMaterialTarget{}.can_emit(model).has_value());
}

// A law as text and the same energy as a C++ recipe generate the same code.
TEST(MatlawBuild, TextAndRecipeEmitTheSameMaterial) {
  using namespace numsim::cas;
  auto const built = build_model(expect_ok(
      "matlaw 1\nname Same\nkinematics finite_strain\n"
      "parameter mu = 4 doc \"shear modulus\"\nparameter lambda = 7.5\n"
      "let C = inner_product(trans(F), [2], F, [1])\nlet J = det(F)\n"
      "energy = mu*(trace(C) - 3) - mu*log(J) + lambda*pow(log(J), 2)\n"));
  ASSERT_TRUE(built.ok());

  ConstitutiveModel recipe("Same");
  auto mu = recipe.add_parameter("mu", 4.0, "shear modulus");
  auto lambda = recipe.add_parameter("lambda", 7.5);
  auto F = recipe.add_tensor_input("deformation_gradient", 3, 2,
                                   roles::DeformationGradient);
  auto const C = inner_product(trans(F), sequence{2}, F, sequence{1});
  auto const J = det(F);
  auto const psi =
      mu * (trace(C) - 3) - mu * log(J) + lambda * pow(log(J), 2);
  recipe.add_hyperelastic_potential("stress", psi, F, "tangent");

  auto const from_text = NumSimMaterialTarget{}.emit(*built.model);
  auto const from_recipe = NumSimMaterialTarget{}.emit(recipe);
  ASSERT_EQ(from_text.size(), from_recipe.size());
  for (std::size_t i = 0; i < from_text.size(); ++i) {
    EXPECT_EQ(from_text[i].filename, from_recipe[i].filename);
    EXPECT_EQ(from_text[i].contents, from_recipe[i].contents);
  }
}

TEST(MatlawBuild, GenerationIsDeterministic) {
  for (auto const *file : example_files) {
    SCOPED_TRACE(file);
    auto const text = read_file(file);
    auto const first = build_model(expect_ok(text));
    auto const second = build_model(expect_ok(text));
    ASSERT_TRUE(first.ok());
    ASSERT_TRUE(second.ok());
    auto const a = NumSimMaterialTarget{}.emit(*first.model);
    auto const b = NumSimMaterialTarget{}.emit(*second.model);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
      EXPECT_EQ(a[i].contents, b[i].contents);
  }
}

TEST(MatlawBuild, InvalidLawGivesDiagnosticsNotAModel) {
  law d;
  d.name = "Law";
  d.kinematics = "finite_strain";
  d.energy = "tr(F) +";
  auto const built = build_model(d, "from-code");
  EXPECT_FALSE(built.ok());
  ASSERT_EQ(built.diagnostics.size(), 1u);
  EXPECT_EQ(built.diagnostics[0].code, "invalid-expression");
  EXPECT_EQ(built.diagnostics[0].file, "from-code");
}

// ─── Functions ──────────────────────────────────────────────────────────────

TEST(MatlawFunctions, ListIsSortedAndExercised) {
  auto const all = functions();
  EXPECT_TRUE(std::is_sorted(all.begin(), all.end()));
  EXPECT_EQ(std::adjacent_find(all.begin(), all.end()), all.end());
  // tests/matlaw/all_functions.matlaw calls each; the end-to-end gate compiles
  // the material generated from it.
  auto const text = read_file("tests/matlaw/all_functions.matlaw");
  for (auto const name : all)
    EXPECT_NE(text.find(std::string(name) + "("), std::string::npos) << name;
  auto const built = build_model(expect_ok(text));
  ASSERT_TRUE(built.ok());
  EXPECT_NO_THROW((void)NumSimMaterialTarget{}.emit(*built.model));
  ASSERT_EQ(kinematics().size(), 1u);
  EXPECT_EQ(kinematics()[0], "finite_strain");
}

// ─── JSON ───────────────────────────────────────────────────────────────────

TEST(MatlawJson, Strings) {
  EXPECT_EQ(json_string("plain"), "\"plain\"");
  EXPECT_EQ(json_string("a\"b\\c"), "\"a\\\"b\\\\c\"");
  EXPECT_EQ(json_string("tab\tnl\n"), "\"tab\\u0009nl\\u000a\"");
  EXPECT_EQ(json_string("\xC3\xA4"), "\"\xC3\xA4\"");
  EXPECT_EQ(json_string("\xFF\xC3"), "\"\\ufffd\\ufffd\"");
  EXPECT_EQ(json_string(std::string(1, '\0')), "\"\\u0000\"");
}

TEST(MatlawJson, Diagnostics) {
  auto const r = parse_matlaw(with_body("energy = \"x\"\n"), "a \"b\".matlaw");
  EXPECT_EQ(diagnostics_to_json(r.diagnostics),
            "{\n  \"ok\": false,\n  \"diagnostics\": [\n"
            "    {\"severity\": \"error\", \"code\": \"invalid-character\", "
            "\"file\": \"a \\\"b\\\".matlaw\", \"line\": 4, \"column\": 10, "
            "\"message\": \"'\\\"' is not allowed in an expression\"}\n"
            "  ]\n}\n");
  EXPECT_EQ(diagnostics_to_json({}),
            "{\n  \"ok\": true,\n  \"diagnostics\": []\n}\n");
}

// ─── Robustness ─────────────────────────────────────────────────────────────

namespace {

// Whatever the bytes, the reader returns: a law and no error, or errors.
void expect_well_behaved(std::string const &text, bool build) {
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
  if (build) {
    ASSERT_NO_THROW((void)build_model(*r.document));
  }
}

} // namespace

TEST(MatlawRobustness, RandomBytes) {
  std::mt19937 gen(1);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<std::size_t> length(0, 400);
  for (int i = 0; i < 3000; ++i) {
    std::string text(length(gen), '\0');
    for (char &c : text) c = static_cast<char>(byte(gen));
    if (i % 2 == 0) text = "matlaw 1\n" + text;
    expect_well_behaved(text, false);
  }
}

TEST(MatlawRobustness, RandomTokens) {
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
    expect_well_behaved(text, false);
  }
}

TEST(MatlawRobustness, MutatedDocuments) {
  std::vector<std::string> seeds;
  for (auto const *file : example_files) seeds.push_back(read_file(file));
  std::mt19937 gen(3);
  static constexpr std::string_view alphabet =
      "()[],+-*/^=#\"\\ \n\t_.0123456789abcFJCI{}<>!\r";
  std::size_t still_valid = 0;
  for (int i = 0; i < 4000; ++i) {
    std::string text = seeds[static_cast<std::size_t>(i) % seeds.size()];
    std::size_t const edits = 1 + gen() % 4;
    for (std::size_t e = 0; e < edits && !text.empty(); ++e) {
      std::size_t const at = gen() % text.size();
      switch (gen() % 6) {
      case 0: text.erase(at, 1 + gen() % 8); break;
      case 1: text.insert(at, 1, alphabet[gen() % alphabet.size()]); break;
      case 2: text[at] = alphabet[gen() % alphabet.size()]; break;
      case 3: text.insert(at, text.substr(gen() % text.size(), gen() % 40)); break;
      case 4: text.resize(at); break;
      default: text[at] = static_cast<char>(gen() % 256); break;
      }
    }
    bool const build = i % 20 == 0;
    expect_well_behaved(text, build);
    if (parse_matlaw(text).ok()) ++still_valid;
  }
  // Some mutations (in a comment, in spacing) leave a valid law.
  EXPECT_GT(still_valid, 0u);
}

// The deepest law the limits admit still goes through differentiation and
// emission.
TEST(MatlawRobustness, DeepestAdmittedLawGenerates) {
  auto const nested = [](std::string const &open, std::size_t depth,
                         std::string const &inner) {
    std::string e;
    for (std::size_t i = 0; i < depth; ++i) e += open;
    return e + inner + std::string(depth, ')');
  };
  std::string const text =
      with_body("let a = " + nested("sqrt(1+", limits::nesting - 1, "tr(F)") +
                "\nlet b = " +
                nested("log(2+", limits::expanded_nesting - limits::nesting, "a") +
                "\nenergy = b\n");
  auto const built = build_model(expect_ok(text));
  ASSERT_TRUE(built.ok());
  EXPECT_NO_THROW((void)NumSimMaterialTarget{}.emit(*built.model));
}

// Shapes that drive recursion in a parser or in the expression visitors.
TEST(MatlawRobustness, DeepAndLongExpressions) {
  for (std::size_t depth : {limits::nesting - 1, limits::nesting + 1,
                            std::size_t{5000}}) {
    for (std::string const open : {"(", "tr(", "exp(", "-", "inv(", "["}) {
      std::string e;
      for (std::size_t i = 0; i < depth; ++i) e += open;
      e += "F";
      if (open != "-")
        for (std::size_t i = 0; i < depth; ++i) e += open == "[" ? "]" : ")";
      expect_well_behaved(with_body("energy = tr(" + e + ")\n"), false);
      expect_well_behaved(with_body("let a = " + e + "\nenergy = tr(F)\n"),
                          false);
    }
  }
  for (std::string const step :
       {"+tr(F)", "-det(F)", "*dot(F)", "/det(F)", "^2", "+mu*tr(F)"}) {
    std::string e = "tr(F)";
    while (e.size() + step.size() <= limits::expression_bytes) e += step;
    expect_well_behaved(with_body("parameter mu = 1\nenergy = " + e + "\n"),
                        false);
  }
}

} // namespace numsim::codegen::matlaw
