#ifndef NUMSIM_CODEGEN_TARGETS_NUMSIM_MATERIAL_H
#define NUMSIM_CODEGEN_TARGETS_NUMSIM_MATERIAL_H

#include <numsim_codegen/targets/target.h>

namespace numsim::codegen {

// numsim-materials target (graph-coupled / property-graph runtime).
//
// Under the graph-coupled architecture (roadmap D14/D17/D19), the solver,
// time integration, and linear algebra live in numsim-materials. codegen's job
// is to emit a constitutive *material* exposing the constitutive RATE and its
// derivative as properties, plus the JSON wiring; the existing
// `rk_integrator` drives the time stepping (an implicit-residual material drives a
// `local_newton` itself instead).
//
// First increment scope: a recipe with exactly ONE scalar state variable and
// ONE scalar evolution equation `dx/dt = f(x, params)`. Emits a rate-function
// material conforming to the `rk_integrator` contract — `rate` (= f) and
// `rate_derivative` (= ∂f/∂x, via cas::diff) as Local-edge properties, reading
// `x` from the integrator's `state`. The compute() body is filled by the
// existing scalar code emitter; this target adds only the material boilerplate
// + property/parameter mapping + a JSON config. Anything this increment does
// not emit — tensor state and coupled multi-state (needs numsim-materials
// #11/#12), declared outputs/tangents/inputs, and a rate depending on dt or the
// old-state — is REJECTED at emit time with a clear message, never silently
// dropped.
//
// A recipe with no state variable and no equation (elastic, or hyperelastic via
// add_hyperelastic_potential) takes a third, stateless path: tensor outputs
// (stress) and their consistent tangents, filled by one callback from the tensor
// inputs, with no integrator or solver. Every stress-role output needs a tangent.
// Limitation: the generated material declares what it reads but no partial
// derivatives for numsim-materials' derivative planner (like the hand-written
// finite-strain materials, unlike `linear_elasticity`), so it cannot yet stand
// in for `linear_elasticity` in a graph that needs derivative plans.
class NumSimMaterialTarget : public Target {
public:
  [[nodiscard]] auto emit(ConstitutiveModel const &model) const
      -> std::vector<EmittedFile> override;
  // Fast-path rejection of the up-front scope guards (routed per sub-contract
  // exactly like emit(): Mode-B residual scope for residual recipes, the
  // stateless scope for recipes without state, the rk_integrator rate scope
  // otherwise) with the exact emit() message, then the base class's dry run of
  // emit() decides everything else (#137).
  [[nodiscard]] auto can_emit(ConstitutiveModel const &model) const
      -> std::expected<void, std::string> override;
  [[nodiscard]] auto target_name() const -> std::string override;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_TARGETS_NUMSIM_MATERIAL_H
