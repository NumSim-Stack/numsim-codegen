#ifndef NUMSIM_CODEGEN_MATLAW_MATLAW_H
#define NUMSIM_CODEGEN_MATLAW_MATLAW_H

// Material laws written as text (`.matlaw`, format version 1): reading and
// checking a document; see docs/matlaw.md. This header pulls in neither
// numsim-cas nor the recipe API.

#include <numsim_codegen/matlaw/document.h>

#include <span>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw {

// The input of kinematics `finite_strain` as a law writes it.
inline constexpr std::string_view deformation_gradient_symbol = "F";

// Reads and checks a document: the syntax of every expression, the names and
// functions it uses, its constants and its size. Mistakes come back as
// diagnostics; nothing is thrown for them.
[[nodiscard]] parse_result parse_matlaw(std::string_view text,
                                        std::string_view filename = "<input>");

// Checks a law built in code, with the checks parse_matlaw applies.
[[nodiscard]] std::vector<diagnostic> validate(law const &document);

// Functions an expression may call in format version 1, sorted.
[[nodiscard]] std::span<std::string_view const> functions();

// Kinematics a law may declare in format version 1.
[[nodiscard]] std::span<std::string_view const> kinematics();

} // namespace numsim::codegen::matlaw

#endif // NUMSIM_CODEGEN_MATLAW_MATLAW_H
