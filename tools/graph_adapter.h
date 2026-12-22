#ifndef NUMSIM_MATLAW_GRAPH_ADAPTER_H
#define NUMSIM_MATLAW_GRAPH_ADAPTER_H

#include <string>

#include <numsim_codegen/physics_ir/integration.h>

namespace numsim_matlaw {

// Emit a scalar material whose resolved residual systems run in Materials.
[[nodiscard]] std::string
graph_adapter(numsim::codegen::physics_ir::material_instance const &instance,
    numsim::codegen::physics_ir::rate_inspection const &rates,
              std::string const &ns);

} // namespace numsim_matlaw
#endif
