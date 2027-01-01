#ifndef NUMSIM_CODEGEN_PHYSICS_IR_MATERIAL_H
#define NUMSIM_CODEGEN_PHYSICS_IR_MATERIAL_H

#include <numsim_tenscas/numsim_tenscas.h>

#include <array>
#include <compare>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace numsim::codegen::physics_ir {

// Stable across processes and source edits. The group distinguishes named
// definitions (which may have arbitrary names) from material ports.
struct symbol_id {
  std::string scope;
  std::string group;
  std::string name;
  auto operator<=>(symbol_id const &) const = default;
};

using scalar = tenscas::expression_holder<tenscas::scalar_expression>;
using tensor = tenscas::expression_holder<tenscas::tensor_expression>;
using potential = tenscas::expression_holder<tenscas::tensor_to_scalar_expression>;
using expression = std::variant<scalar, tensor, potential>;

// SI exponents (kg, m, s, A, K, mol, cd). Absence means unspecified.
using dimension = std::array<int, 7>;
inline constexpr dimension dimensionless{};
inline constexpr dimension pressure{1, -1, -2};
struct material_units {
  std::optional<dimension> deformation_gradient, energy_density, stress,
      tangent;
};

struct parameter {
  symbol_id id;
  scalar symbol;
  double default_value;
  std::optional<double> min, max;
  std::string doc;
  std::optional<dimension> units;
};

template <class T> struct named_expression {
  symbol_id id;
  T value;
};

// Finite-strain hyperelastic material. Tensor shape and space live on the
// CAS nodes. All holders refer to the same material-local binding.
struct material_definition {
  static constexpr int schema_version = 1;
  material_units units;
  named_expression<tensor> deformation_gradient;
  std::vector<parameter> parameters;
  std::vector<named_expression<expression>> definitions;
  named_expression<potential> energy_density;
};

} // namespace numsim::codegen::physics_ir

#endif
