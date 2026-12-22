#ifndef NUMSIM_MATLAW_POINT_ADAPTER_H
#define NUMSIM_MATLAW_POINT_ADAPTER_H

#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>

#include <numsim_codegen/physics_ir/derivatives.h>

namespace numsim_matlaw {

namespace detail {

// Shared property names and constructor wiring for generated Materials nodes.
void point_constructor_prefix(
    std::ostream &out,
    numsim::codegen::physics_ir::material_instance const &instance,
    std::string const &ns, std::string_view equations_header,
    std::string_view extra_includes = {});
void point_source_helpers(std::ostream &out);
void point_properties(
    std::ostream &out,
    numsim::codegen::physics_ir::material_instance const &instance);

} // namespace detail

// Emit the Materials graph node for a compiled scalar MatLaw 2 kernel.
[[nodiscard]] std::string point_adapter(
    numsim::codegen::physics_ir::material_instance const &instance,
    std::optional<numsim::codegen::physics_ir::derivative_request> const
        &tangent,
    std::string const &ns);

} // namespace numsim_matlaw
#endif
