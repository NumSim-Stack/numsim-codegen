#pragma once

#include <numsim_codegen/matlaw/stateful.h>

namespace numsim_matlaw {
template <typename Range, typename Render>
std::string join(Range const &items, Render render) {
  std::string result;
  for (auto const &item : items) {
    auto field = render(item);
    if (field.empty())
      continue;
    if (!result.empty())
      result += ',';
    result += field;
  }
  return result;
}

std::string inspection_fields(
    numsim::codegen::matlaw::stateful_result const &law,
    numsim::codegen::physics_ir::resolved_integration const &plan,
    std::span<numsim::codegen::physics_ir::derivative_request const> requests);
} // namespace numsim_matlaw
