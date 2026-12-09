// The reader of material-law documents: statements, positions, characters
// and continuation lines.
#include "matlaw_test.h"

namespace numsim::codegen::matlaw {

namespace {

using test::errors_of;
using test::header;
using test::with_body;

void expect_error(std::string const &text, std::string_view code,
                  std::size_t line, std::size_t column) {
  test::expect_error(&read_matlaw, text, code, line, column);
}

law expect_ok(std::string const &text) {
  return test::expect_ok(&read_matlaw, text);
}

} // namespace

TEST(MatlawReader, LayoutDoesNotMatter) {
  auto const plain =
      expect_ok(with_body("let J = det(F)\nenergy = 2*J + tr(F)\n"));
  auto const untidy = expect_ok(
      "\xEF\xBB\xBF# comment\r\n\r\n  matlaw   1  # version\r\n"
      "name Law\r\nkinematics\tfinite_strain\r\n\r\n"
      "let J=det( F )   # \"a # b\"\r\n"
      "energy = 2 * J \\\r\n   + tr(F)   # two lines\r\n");
  EXPECT_EQ(plain.definitions[0].name, untidy.definitions[0].name);
  EXPECT_EQ(untidy.definitions[0].expression, "det( F )");
  EXPECT_EQ(untidy.energy, "2 * J + tr(F)");
}

TEST(MatlawReader, PositionsOfStatements) {
  auto const d =
      expect_ok(with_body("\n  let  J = det(F)\nenergy =  2*J\n"));
  EXPECT_EQ(d.name_position.line, 2u);
  EXPECT_EQ(d.name_position.column, 6u);
  EXPECT_EQ(d.kinematics_position.line, 3u);
  EXPECT_EQ(d.kinematics_position.column, 12u);
  EXPECT_EQ(d.definitions[0].position.line, 5u);
  EXPECT_EQ(d.definitions[0].position.column, 8u);
  EXPECT_EQ(d.energy_position.line, 6u);
  EXPECT_EQ(d.energy_position.column, 11u);
}

TEST(MatlawReader, VersionLine) {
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
  expect_error("matlaw 01\n", "malformed-version", 1, 8);
  expect_error("matlaw 00\n", "malformed-version", 1, 8);
}

TEST(MatlawReader, UnknownKey) {
  expect_error(with_body("fibre a0 = 1\nenergy = tr(F)\n"), "unknown-key", 4, 1);
  expect_error(with_body("  Energy = tr(F)\nenergy = tr(F)\n"), "unknown-key", 4,
               3);
  expect_error(with_body("include other.matlaw\nenergy = tr(F)\n"),
               "unknown-key", 4, 1);
  // A key in the wrong case is one mistake, not two.
  expect_error(with_body("Energy = tr(F)\n"), "unknown-key", 4, 1);
}

TEST(MatlawReader, MalformedStatements) {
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
}

TEST(MatlawReader, DuplicateAndOrder) {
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
  expect_error("matlaw 1\nname Law\nlet a = 1\nkinematics finite_strain\n"
               "energy = a*tr(F)\n",
               "statement-order", 4, 1);
  expect_error(with_body("energy = tr(F)\nlet J = det(F)\n"), "statement-order",
               5, 1);
}

TEST(MatlawReader, MissingStatements) {
  expect_error("matlaw 1\nkinematics finite_strain\nenergy = tr(F)\n",
               "missing-statement", 3, 1);
  expect_error("matlaw 1\nname Law\nenergy = tr(F)\n", "missing-statement", 3,
               1);
  expect_error(with_body("let a = 1\n"), "missing-statement", 4, 1);
  auto const r = read_matlaw("matlaw 1\n");
  EXPECT_EQ(errors_of(r).size(), 3u);
}

TEST(MatlawReader, CharactersAndContinuation) {
  expect_error(with_body("energy = tr(F)\x01\n"), "invalid-character", 4, 15);
  expect_error(with_body("energy = tr(F) + \xC3\xA4\n"), "invalid-character", 4,
               18);
  expect_error(with_body(std::string("energy = tr(F)") + '\0' + "\n"),
               "invalid-character", 4, 15);
  expect_error(with_body("energy = tr(F)\x7F\n"), "invalid-character", 4, 15);
  expect_ok(with_body("energy = tr(F) ~\n")); // 0x7E is the last one allowed
  expect_error(with_body("energy = tr(F)\rlet\n"), "invalid-character", 4, 15);
  expect_error(with_body("energy = tr(F) + \\"), "dangling-continuation", 4, 18);
  expect_error(with_body("energy = tr(F) + \\\n"), "dangling-continuation", 4,
               18);
  // Anything goes in a comment.
  expect_ok(with_body(std::string("energy = tr(F) # \xC3\xA4 \x01 ") + '\0' +
                      " \\\n"));
}

TEST(MatlawReader, EmptyExpressions) {
  expect_error(with_body("let x =\nenergy = tr(F)\n"), "empty-expression", 4, 8);
  expect_error(with_body("let x =   # nothing\nenergy = tr(F)\n"),
               "empty-expression", 4, 8);
  expect_error(with_body("energy =\n"), "empty-expression", 4, 9);
}

TEST(MatlawReader, InputSize) {
  std::string big = with_body("energy = tr(F)\n");
  big += "#" + std::string(limits::input_bytes, 'x') + "\n";
  auto const r = read_matlaw(big, "doc.matlaw");
  auto const errors = errors_of(r);
  ASSERT_EQ(errors.size(), 1u);
  EXPECT_EQ(errors[0].code, "input-too-large");
  std::string fits = with_body("energy = tr(F)\n");
  fits += "#" + std::string(limits::input_bytes - fits.size() - 2, 'x') + "\n";
  ASSERT_EQ(fits.size(), limits::input_bytes);
  expect_ok(fits);
}

TEST(MatlawReader, Counts) {
  std::string body;
  for (std::size_t i = 0; i < limits::definitions; ++i)
    body += "let d" + std::to_string(i) + " = tr(F)\n";
  EXPECT_EQ(expect_ok(with_body(body + "energy = d0\n")).definitions.size(),
            limits::definitions);
  expect_error(with_body(body + "let extra = 1\nenergy = d0\n"),
               "too-many-definitions", 4 + limits::definitions, 1);
}

TEST(MatlawReader, JsonDiagnostics) {
  auto const r = read_matlaw(with_body("energi = x\n"), "a \"b\".matlaw");
  EXPECT_EQ(diagnostics_to_json(r.diagnostics),
            "{\n  \"ok\": false,\n  \"diagnostics\": [\n"
            "    {\"severity\": \"error\", \"code\": \"unknown-key\", "
            "\"file\": \"a \\\"b\\\".matlaw\", \"line\": 4, \"column\": 1, "
            "\"message\": \"unknown key 'energi'; this reader knows name, "
            "kinematics, let and energy\"}\n"
            "  ]\n}\n");
  EXPECT_EQ(diagnostics_to_json({}),
            "{\n  \"ok\": true,\n  \"diagnostics\": []\n}\n");
}

namespace {

// Whatever the bytes, the reader returns: a law and no error, or errors.
void expect_well_behaved(std::string const &text) {
  parse_result r;
  ASSERT_NO_THROW(r = read_matlaw(text, "fuzz.matlaw"));
  EXPECT_EQ(r.ok(), !has_errors(r.diagnostics));
  for (auto const &d : r.diagnostics) {
    EXPECT_FALSE(d.code.empty());
    EXPECT_FALSE(d.message.empty());
    EXPECT_EQ(d.file, "fuzz.matlaw");
  }
  ASSERT_NO_THROW((void)diagnostics_to_json(r.diagnostics));
  if (!r.ok()) return;
  std::string const canonical = write_matlaw(*r.document);
  auto const again = read_matlaw(canonical);
  ASSERT_TRUE(again.ok()) << canonical;
  EXPECT_EQ(*again.document, *r.document);
}

} // namespace

TEST(MatlawReader, RandomBytes) {
  std::mt19937 gen(1);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<std::size_t> length(0, 400);
  for (int i = 0; i < 3000; ++i) {
    std::string text(length(gen), '\0');
    for (char &c : text) c = static_cast<char>(byte(gen));
    if (i % 2 == 0) text = "matlaw 1\n" + text;
    expect_well_behaved(text);
  }
}

} // namespace numsim::codegen::matlaw
