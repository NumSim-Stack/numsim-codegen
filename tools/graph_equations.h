#ifndef NUMSIM_MATLAW_GRAPH_EQUATIONS_H
#define NUMSIM_MATLAW_GRAPH_EQUATIONS_H

#include <numsim_codegen/physics_ir/integration.h>

#include <string>

namespace numsim_matlaw {

// Generate scalar local equations for the Materials graph. State rows follow
// declaration order, then output rows. Partial columns are inputs followed by
// current states. Committed states and the timestep are held fixed.
// The generated availability mask includes proven-zero partials. An
// unavailable Newton Jacobian entry prevents generation.
std::string
graph_equations(numsim::codegen::physics_ir::material_instance const &instance,
                numsim::codegen::physics_ir::resolved_integration const &plan,
                numsim::codegen::physics_ir::rate_inspection const &lowered,
                std::string const &ns);

} // namespace numsim_matlaw

#endif
