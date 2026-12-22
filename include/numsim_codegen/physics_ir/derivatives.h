#ifndef NUMSIM_CODEGEN_PHYSICS_IR_DERIVATIVES_H
#define NUMSIM_CODEGEN_PHYSICS_IR_DERIVATIVES_H

#include <map>
#include <numsim_codegen/physics_ir/material.h>
#include <numsim_codegen/recipe.h>
#include <span>

namespace numsim::codegen::physics_ir {

// A scalar has dimension and rank zero. Directions name pointwise inputs,
// not field variations. Several instances can share the same direction.
struct input_direction {
  std::string name;
  std::size_t dim = 0, rank = 0;
  bool symmetric = false;
  bool operator==(input_direction const &) const = default;
};

struct integration_options {
  std::string scheme{}; // empty resolves from the authored equation kind
  std::optional<NewtonOptions> solver{};
  std::string reduction = "none";
  std::string constraint = "none";
  std::string source{}; // optional file:line or editor equation ID
  // A state name selects its entire current-state dependency component.
  std::map<std::string, std::string> equation_schemes{};
};

struct material_instance {
  std::string id;
  ConstitutiveModel model;
  std::map<std::string, input_direction> inputs;
  std::string history{};
  std::map<std::string, double> parameters{};
  integration_options integration{};
};

enum class derivative_kind { instantaneous, effective };
struct derivative_request {
  std::string instance, output, direction;
  derivative_kind kind = derivative_kind::instantaneous;
};

struct derivative_block {
  derivative_request request;
  std::string local_input, history, scheme;
  expression value;
  bool proven_zero;
};

struct derivative_plan {
  std::vector<derivative_block> blocks;
  // Keys are external direction names and (instance, local name), respectively.
  std::map<std::string, expression> inputs;
  std::map<std::pair<std::string, std::string>, expression> state;
};

// Validate all demands first. Invalid bindings and unavailable derivatives
// throw with context, never returning an incomplete plan or a fallback zero.
[[nodiscard]] derivative_plan
plan_derivatives(std::span<material_instance const> instances,
                 std::span<derivative_request const> requests);

} // namespace numsim::codegen::physics_ir
#endif
