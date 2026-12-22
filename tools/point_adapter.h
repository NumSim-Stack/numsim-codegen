#ifndef NUMSIM_MATLAW_POINT_ADAPTER_H
#define NUMSIM_MATLAW_POINT_ADAPTER_H

#include <optional>
#include <string>

#include <numsim_codegen/physics_ir/derivatives.h>

namespace numsim_matlaw {

// Emit the Materials graph node for a compiled scalar MatLaw 2 kernel.
[[nodiscard]] std::string point_adapter(
    numsim::codegen::physics_ir::material_instance const &instance,
    std::optional<numsim::codegen::physics_ir::derivative_request> const
        &tangent,
    std::string const &ns);

} // namespace numsim_matlaw
#endif
