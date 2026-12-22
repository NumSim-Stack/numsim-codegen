#ifndef NUMSIM_CODEGEN_SRC_MATLAW_RATE_EXPRESSION_H
#define NUMSIM_CODEGEN_SRC_MATLAW_RATE_EXPRESSION_H

#include "detail.h"
#include <numsim_codegen/physics_ir/material.h>
#include <map>

namespace numsim::codegen::matlaw::detail {
struct rate_value {
  physics_ir::scalar value;
  std::optional<physics_ir::dimension> units;
  std::optional<physics_ir::scalar> previous;
};
using rate_symbols = std::map<std::string, rate_value, std::less<>>;

[[nodiscard]] std::optional<rate_value>
rate_expression(std::string_view text, source_position start,
                rate_symbols const &symbols, std::size_t &document_tokens,
                sink &out);
} // namespace numsim::codegen::matlaw::detail
#endif
