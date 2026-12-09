// A material law as data: the canonical writer, numbers, equality, and
// diagnostics as text and JSON.
#include "detail.h"

#include <numsim_codegen/matlaw/document.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace numsim::codegen::matlaw {

TEST(MatlawDocument, CanonicalForm) {
  law d;
  d.name = "NeoHooke";
  d.kinematics = "finite_strain";
  d.parameters.push_back({"mu", 4.0, 0.0, {}, "shear modulus", {}});
  d.parameters.push_back({"lambda", 7.5, {}, 100.0, "", {}});
  d.definitions.push_back({"J", "det(F)", {}});
  d.definitions.push_back({"I1", "  tr( F )\n  +   0 ", {}});
  d.energy = "mu/2*(I1 - 3)\t- mu*log(J)";
  EXPECT_EQ(write_matlaw(d), "matlaw 1\n"
                             "name NeoHooke\n"
                             "kinematics finite_strain\n"
                             "\n"
                             "parameter mu = 4 min 0 doc \"shear modulus\"\n"
                             "parameter lambda = 7.5 max 100\n"
                             "\n"
                             "let J = det(F)\n"
                             "let I1 = tr( F ) + 0\n"
                             "\n"
                             "energy = mu/2*(I1 - 3) - mu*log(J)\n");
  // Without parameters and definitions their groups are left out.
  law bare;
  bare.name = "Bare";
  bare.kinematics = "finite_strain";
  bare.energy = "tr(F)";
  EXPECT_EQ(write_matlaw(bare), "matlaw 1\nname Bare\n"
                                "kinematics finite_strain\n\nenergy = tr(F)\n");
  // The writer has no state: the same law gives the same bytes.
  EXPECT_EQ(write_matlaw(d), write_matlaw(d));
}

TEST(MatlawDocument, Numbers) {
  EXPECT_EQ(format_number(4.0), "4");
  EXPECT_EQ(format_number(7.5), "7.5");
  EXPECT_EQ(format_number(-0.25), "-0.25");
  EXPECT_EQ(format_number(0.1), "0.1");
  EXPECT_EQ(format_number(0.0), "0");
  EXPECT_EQ(format_number(1.0 / 3.0), "0.3333333333333333");
  // The shortest text that is the same double.
  for (double const v : {1e-5, 1e300, 5e-324, 1.7976931348623157e308,
                         123456789.125, -1e-300, 2.5e-7}) {
    std::string const text = format_number(v);
    EXPECT_EQ(std::strtod(text.c_str(), nullptr), v) << text;
    EXPECT_LE(text.size(), 24u) << text;
  }
}

TEST(MatlawDocument, EqualityIgnoresPositionsAndSpacing) {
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
  // Each part of a law counts.
  auto const differs = [&](auto const &change) {
    law c = a;
    change(c);
    return !(a == c);
  };
  EXPECT_TRUE(differs([](law &c) { c.version = 2; }));
  EXPECT_TRUE(differs([](law &c) { c.name = "Other"; }));
  EXPECT_TRUE(differs([](law &c) { c.kinematics = "small_strain"; }));
  EXPECT_TRUE(differs([](law &c) { c.definitions[0].name = "K"; }));
  EXPECT_TRUE(differs([](law &c) { c.definitions[0].expression = "tr(F)"; }));
  EXPECT_TRUE(differs([](law &c) { c.definitions.push_back({"K", "1", {}}); }));
  EXPECT_TRUE(differs([](law &c) { c.definitions.clear(); }));
  EXPECT_TRUE(differs([](law &c) { c.parameters.push_back({"p", 1, {}, {}, "", {}}); }));
  a.parameters.push_back({"p", 1.0, 0.0, 2.0, "text", {}});
  EXPECT_TRUE(differs([](law &c) { c.parameters[0].name = "q"; }));
  EXPECT_TRUE(differs([](law &c) { c.parameters[0].default_value = 1.5; }));
  EXPECT_TRUE(differs([](law &c) { c.parameters[0].min.reset(); }));
  EXPECT_TRUE(differs([](law &c) { c.parameters[0].max = 3.0; }));
  EXPECT_TRUE(differs([](law &c) { c.parameters[0].doc = "other"; }));
  EXPECT_FALSE(differs([](law &c) { c.parameters[0].position = {7, 7}; }));
}

TEST(MatlawDocument, JsonStrings) {
  EXPECT_EQ(detail::json_string("plain"), "\"plain\"");
  EXPECT_EQ(detail::json_string("a\"b\\c"), "\"a\\\"b\\\\c\"");
  EXPECT_EQ(detail::json_string("tab\tnl\n"), "\"tab\\u0009nl\\u000a\"");
  EXPECT_EQ(detail::json_string("\xC3\xA4"), "\"\xC3\xA4\"");
  EXPECT_EQ(detail::json_string("\xFF\xC3"), "\"\\ufffd\\ufffd\"");
  EXPECT_EQ(detail::json_string(std::string(1, '\0')), "\"\\u0000\"");
  // The last control character, the first plain one, and DEL.
  EXPECT_EQ(detail::json_string("\x1F"), "\"\\u001f\"");
  EXPECT_EQ(detail::json_string("\x20"), "\" \"");
  EXPECT_EQ(detail::json_string("\x7E\x7F"), "\"~\\u007f\"");
}

TEST(MatlawDocument, Diagnostics) {
  std::vector<diagnostic> list{
      {severity::warning, "unused-parameter", "a \"b\".matlaw", 4, 11,
       "parameter 'a' is not used"},
      {severity::error, "input-too-large", "law.matlaw", 0, 0, "too large"}};
  EXPECT_EQ(format_diagnostic(list[0]),
            "a \"b\".matlaw:4:11: warning: parameter 'a' is not used "
            "[unused-parameter]");
  // A diagnostic about the whole document has no position.
  EXPECT_EQ(format_diagnostic(list[1]),
            "law.matlaw: error: too large [input-too-large]");
  EXPECT_TRUE(has_errors(list));
  EXPECT_FALSE(has_errors({&list[0], 1}));
  EXPECT_EQ(diagnostics_to_json({&list[0], 1}),
            "{\n  \"ok\": true,\n  \"diagnostics\": [\n"
            "    {\"severity\": \"warning\", \"code\": \"unused-parameter\", "
            "\"file\": \"a \\\"b\\\".matlaw\", \"line\": 4, \"column\": 11, "
            "\"message\": \"parameter 'a' is not used\"}\n"
            "  ]\n}\n");
  EXPECT_NE(diagnostics_to_json(list).find("\"ok\": false"), std::string::npos);
  EXPECT_EQ(diagnostics_to_json({}),
            "{\n  \"ok\": true,\n  \"diagnostics\": []\n}\n");
  // Sorted by position; what has none comes last.
  std::vector<diagnostic> mixed{
      {severity::error, "b", "f", 0, 0, "whole"},
      {severity::error, "c", "f", 7, 2, "later"},
      {severity::warning, "a", "f", 3, 9, "first"},
      {severity::error, "d", "f", 7, 1, "before"}};
  detail::sort_diagnostics(mixed);
  EXPECT_EQ(mixed[0].message, "first");
  EXPECT_EQ(mixed[1].message, "before");
  EXPECT_EQ(mixed[2].message, "later");
  EXPECT_EQ(mixed[3].message, "whole");
}

} // namespace numsim::codegen::matlaw
