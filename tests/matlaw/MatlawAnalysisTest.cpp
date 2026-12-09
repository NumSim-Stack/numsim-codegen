// Names, references, expressions and limits of a material law.
#include "matlaw_test.h"

#include <numsim_codegen/matlaw/matlaw.h>

#include <cmath>
#include <ctime>
#include <iostream>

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

TEST(MatlawAnalysis, Functions) {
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
  // A function the parser has but the target cannot generate in every use.
  expect_error(with_body("energy = second_invariant(F)\n"),
               "unsupported-function", 4, 10);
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

// A law never divides by a constant zero and never holds a constant that is
// not a finite number.
TEST(MatlawAnalysis, ConstantsAreFinite) {
  auto const energy = [](std::string const &e) {
    return with_body("let z = F - F\nenergy = " + e + "\n");
  };
  expect_error(energy("pow(10, 400)*tr(F)"), "non-finite-constant", 5, 10);
  expect_error(energy("10^400*tr(F)"), "non-finite-constant", 5, 12);
  expect_error(energy("(0/0)*tr(F)"), "division-by-zero", 5, 12);
  expect_error(energy("0*log(0)*tr(F)"), "non-finite-constant", 5, 12);
  expect_error(energy("(1/0 - 1/0)*tr(F)"), "division-by-zero", 5, 12);
  expect_error(energy("tr(F)/0"), "division-by-zero", 5, 15);
  expect_error(energy("tr(F)/(1 - 1)"), "division-by-zero", 5, 15);
  expect_error(energy("pow(0, -1)*tr(F)"), "non-finite-constant", 5, 10);
  expect_error(energy("sqrt(-1)*tr(F)"), "non-finite-constant", 5, 10);
  expect_error(energy("asin(2)*tr(F)"), "non-finite-constant", 5, 10);
  expect_error(energy("exp(1000)*tr(F)"), "non-finite-constant", 5, 10);
  expect_error(energy("1e308*10*tr(F)"), "non-finite-constant", 5, 15);
  // A definition that is a number is that number where it is used.
  expect_error(with_body("let s = 7\nenergy = 7^s^7*tr(F)\n"),
               "non-finite-constant", 5, 11);
  expect_error(with_body("let s = 3 - 3\nlet t = s*2\nenergy = tr(F)/t\n"),
               "division-by-zero", 6, 15);
  expect_error(with_body("let s = 1e200\nenergy = pow(tr(F), s*s)\n"),
               "non-finite-constant", 5, 22);
  expect_error("matlaw 1\nname Law\nkinematics finite_strain\n"
               "let bad = 1/0\nenergy = tr(F)\n",
               "division-by-zero", 4, 12);
  (void)expect_ok(energy("tr(F)/2 + 0*det(F) + pow(2, 0.5)*tr(F) + 0/2"));
}

TEST(MatlawAnalysis, Warnings) {
  auto const r = parse_matlaw(with_body(
      "parameter a = 1\nparameter unused = 2\nlet J = det(F)\n"
      "let lonely = tr(F)\nlet chained = lonely + 1\n"
      "energy = a*sqrt(J) + J^(1/2) + J^2 + pow(J, -3) + pow(J, a) + J^-2 "
      "+ pow(J, 2.0) + J^(4/2) + sqrt(2)*log(3)*pow(2, 0.5)\n"));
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

// Each function the target emits without a domain check is named once, also
// when its argument is an expression of the parameters only.
TEST(MatlawAnalysis, UnguardedFunctions) {
  auto const warned = [](std::string const &body) {
    auto const r = parse_matlaw(with_body("parameter p = 0.5\nparameter q = 2\n" +
                                          body + "\n"));
    EXPECT_TRUE(r.ok()) << body;
    std::vector<std::string> seen;
    for (auto const &d : r.diagnostics)
      if (d.code != "unused-parameter")
        seen.push_back(d.code + ": " +
                     d.message.substr(0, d.message.find(" is generated")));
    return seen;
  };
  for (std::string const f : {"asin", "acos", "atanh", "log", "sqrt"})
    EXPECT_EQ(warned("energy = tr(F)*" + f + "(p*q - 0.9)"),
              (std::vector<std::string>{"unguarded-domain: " + f}));
  EXPECT_EQ(warned("energy = tr(F)*acosh(q*q)"),
            (std::vector<std::string>{"unguarded-domain: acosh"}));
  for (std::string const e : {"tr(F)/p", "tr(F)/(p - q)", "tr(F)*p^-1",
                              "tr(F)*pow(q - p, -2)"})
    EXPECT_EQ(warned("energy = " + e),
              (std::vector<std::string>{
                  "unguarded-domain: a division by an expression of the "
                  "parameters"}))
        << e;
  // A divisor that is a number or depends on F is not the business of this
  // warning.
  for (std::string const e : {"tr(F)/2*p*q", "tr(F)/det(F)*p*q",
                              "tr(F)*(p*q)^2", "pow(det(F), -1)*p*q"})
    EXPECT_TRUE(warned("energy = " + e).empty()) << e;
}

TEST(MatlawAnalysis, SeveralErrorsAreReportedInOrder) {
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

TEST(MatlawAnalysis, ExpressionSize) {
  // tr(F) is four tokens, +tr(F) five.
  auto const sum = [](std::size_t tokens) {
    std::string e = "tr(F)";
    for (std::size_t n = 4; n + 5 <= tokens; n += 5) e += "+tr(F)";
    return e;
  };
  expect_ok(with_body("energy = " + sum(limits::expression_tokens) + "\n"));
  expect_error(with_body("energy = " + sum(limits::expression_tokens + 5) + "\n"),
               "expression-too-long", 4, 10);
  // Bytes count as well: a long number is one token.
  std::string const front = "tr(F)*0.";
  std::string const ones(limits::expression_bytes - front.size(), '1');
  expect_ok(with_body("energy = " + front + ones + "\n"));
  expect_error(with_body("energy = " + front + ones + "1\n"),
               "expression-too-long", 4, 10);

  // All expressions of a document together.
  std::string body;
  std::size_t const each = sum(limits::expression_tokens).size() / 6 * 5 + 4;
  std::size_t total = 0;
  std::size_t lets = 0;
  for (; total + each + 1 <= limits::document_tokens; total += each, ++lets)
    body += "let d" + std::to_string(lets) + " = " +
            sum(limits::expression_tokens) + "\n";
  expect_ok(with_body(body + "energy = d0\n"));
  for (std::size_t i = 0; i < 2; ++i, ++lets)
    body += "let d" + std::to_string(lets) + " = " +
            sum(limits::expression_tokens) + "\n";
  // The first definition that goes over the total is the one named.
  expect_error(with_body(body + "energy = d0\n"), "law-too-large", 4 + lets - 2,
               11);
}

// Checking a law is bounded by its tokens: the documents that took seconds
// are refused before anything is parsed, and the largest ones that pass are
// checked quickly.
TEST(MatlawAnalysis, CheckingIsBounded) {
  auto const chain = [](std::string e, std::string const &step,
                        std::size_t count) {
    for (std::size_t i = 0; i < count; ++i)
      e += step + std::to_string(i + 2);
    return e;
  };
  std::string const tensors = "tr(" + chain("F", "-F/", 2400) + ")";
  expect_error(with_body("energy = " + tensors + "\n"), "expression-too-long",
               4, 10);
  std::string lets;
  for (int i = 0; i < 14; ++i)
    lets += "let d" + std::to_string(i) + " = " + tensors + "\n";
  auto const r = parse_matlaw(with_body(lets + "energy = " + tensors + "\n"));
  EXPECT_FALSE(r.ok());
  for (auto const &d : errors_of(r)) EXPECT_EQ(d.code, "expression-too-long");
  expect_error(with_body("parameter p = 2\nlet a = tr(F)\nenergy = a + " +
                         chain("p", "+p/", 3000) + "\n"),
               "expression-too-long", 6, 10);

  // The same shapes at the limits. The bound is CPU time and generous, so
  // that a sanitizer build passes; an optimized build needs a few percent.
  auto const fits = [](std::string const &start, std::string const &step,
                       std::size_t step_tokens, std::size_t extra) {
    std::string e = start;
    std::size_t n = 1 + extra;
    for (std::size_t i = 0; n + step_tokens <= limits::expression_tokens;
         ++i, n += step_tokens)
      e += step + std::to_string(i + 2);
    return e;
  };
  for (std::string const &e :
       {"tr(" + fits("F", "-F/", 4, 3) + ")", "a + " + fits("p", "+p/", 4, 2),
        "a + " + fits("p", "+p^", 4, 2)}) {
    std::string body = "parameter p = 2\nlet a = tr(F)\n";
    std::size_t const count =
        limits::document_tokens / limits::expression_tokens - 1;
    for (std::size_t i = 0; i < count; ++i)
      body += "let d" + std::to_string(i) + " = " + e + "\n";
    std::clock_t const start = std::clock();
    auto const checked = parse_matlaw(with_body(body + "energy = a\n"));
    double const seconds =
        static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC;
    EXPECT_TRUE(checked.ok());
    EXPECT_LT(seconds, 5.0);
    std::cout << "  checked at the limits in " << seconds << " s\n";
  }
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

TEST(MatlawAnalysis, ExpandedDefinitions) {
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
  std::string body = "parameter p = 1\nlet d0 = p\n";
  for (int k = 1; k <= 13; ++k)
    body += "let d" + std::to_string(k) + " = d" + std::to_string(k - 1) + "*d" +
            std::to_string(k - 1) + " + " + std::to_string(k) + "\n";
  expect_error(with_body(body + "energy = d13*tr(F)\n"), "law-too-large", 17,
               11);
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
    while (e.size() + step.size() <= limits::expression_bytes) e += step;
    expect_well_behaved(with_body("parameter mu = 1\nenergy = " + e + "\n"));
  }
}

} // namespace numsim::codegen::matlaw
