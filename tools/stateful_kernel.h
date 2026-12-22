#ifndef NUMSIM_CODEGEN_TOOLS_STATEFUL_KERNEL_H
#define NUMSIM_CODEGEN_TOOLS_STATEFUL_KERNEL_H

#include <numsim_codegen/physics_ir/integration.h>

#include <optional>
#include <string>

namespace numsim_matlaw {

[[nodiscard]] std::string stateful_kernel(
    numsim::codegen::physics_ir::material_instance const &instance,
    numsim::codegen::physics_ir::resolved_integration const &plan,
    std::optional<numsim::codegen::physics_ir::derivative_request> const
        &tangent,
    std::string const &ns);

} // namespace numsim_matlaw

#endif // NUMSIM_CODEGEN_TOOLS_STATEFUL_KERNEL_H
