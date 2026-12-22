#ifndef NUMSIM_CODEGEN_MATLAW_STATEFUL_H
#define NUMSIM_CODEGEN_MATLAW_STATEFUL_H

#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/physics_ir/integration.h>

namespace numsim::codegen::matlaw {
inline constexpr int stateful_format_version = 2;

struct stateful_result {
  std::optional<physics_ir::material_instance> instance;
  std::vector<diagnostic> diagnostics;
  std::map<physics_ir::symbol_id, source_span> sources;
  std::map<physics_ir::symbol_id, std::optional<physics_ir::dimension>> units;
  [[nodiscard]] bool ok() const { return instance.has_value(); }
};

// Read a continuous scalar law. Set instance-specific integration options
// on the returned binding before calling physics_ir::resolve_integration.
[[nodiscard]] stateful_result
bind_stateful(std::string_view text, std::string_view filename = "<input>");
} // namespace numsim::codegen::matlaw
#endif
