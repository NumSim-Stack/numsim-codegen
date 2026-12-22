#ifndef NUMSIM_CODEGEN_PHYSICS_IR_INTEGRATION_H
#define NUMSIM_CODEGEN_PHYSICS_IR_INTEGRATION_H

#include <numsim_codegen/physics_ir/derivatives.h>

namespace numsim::codegen::physics_ir {

// Local systems in emission order. Single-state segments are 1x1 systems.
// Explicit updates reference committed history and bypass Newton.
struct rate_inspection {
  std::vector<NewtonSystem> systems;
  std::vector<std::pair<std::string, scalar>> updates;
};

// A snapshot for one binding. The source recipe remains continuous.
struct resolved_integration {
  const std::string instance, history,
      scheme; // "mixed" for heterogeneous rates
  const std::map<std::string, std::string> equation_schemes;
  const std::vector<std::string> required_history;
  const std::optional<NewtonOptions> solver;
  const std::string reduction, constraint;
  const std::map<std::string, double> parameters;
  const std::map<std::string, input_direction> inputs;

  // Self-contained lowering is the plan-aware rate backend. Only unchanged
  // recipes can pass through to a target with its own integration policy.
  [[nodiscard]] std::string emit_compute_function() const;
  [[nodiscard]] rate_inspection inspect_rates() const;
  [[nodiscard]] ConstitutiveModel const &passthrough_model() const &;
  ConstitutiveModel const &passthrough_model() const && = delete;

  // Persist the resolved defaults, separately from the source revision.
  [[nodiscard]] std::string canonical_plan() const;
  [[nodiscard]] std::string kernel_key(std::string_view source_revision,
                                       std::string_view target_revision) const;

private:
  friend resolved_integration resolve_integration(material_instance const &);
  friend derivative_plan plan_derivatives(std::span<material_instance const>,
                                          std::span<derivative_request const>);
  resolved_integration(material_instance const &, std::string,
                       std::vector<std::string>, std::optional<NewtonOptions>,
                       std::map<std::string, double>,
                       std::map<std::string, std::string>);
  ConstitutiveModel model;
};

[[nodiscard]] resolved_integration
resolve_integration(material_instance const &);
} // namespace numsim::codegen::physics_ir
#endif
