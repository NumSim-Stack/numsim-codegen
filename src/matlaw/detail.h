#ifndef NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H
#define NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H

#include <numsim_codegen/matlaw/document.h>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw::detail {

// Whitespace runs collapsed to one space, ends trimmed.
[[nodiscard]] std::string normalize_expression(std::string_view text);

[[nodiscard]] bool is_space(char c);

// `text` as a JSON string literal, quotes included.
[[nodiscard]] std::string json_string(std::string_view text);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_DETAIL_H
