#ifndef NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H
#define NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H

#include <numsim_codegen/matlaw/matlaw.h>
#include <numsim_codegen/recipe.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw {

// Names of the model of a law with kinematics `finite_strain`.
inline constexpr std::string_view input_name = "deformation_gradient";
inline constexpr std::string_view energy_name = "strain_energy";
inline constexpr std::string_view stress_name = "stress";
inline constexpr std::string_view tangent_name = "tangent";

// The model, and so the generated class and its files, is named
// `matlaw_<law name>`, and a parameter `p_<parameter name>`. With the prefixes
// no name of a law can meet a keyword, a macro, a standard header or a name
// the generated code uses itself.
[[nodiscard]] std::string model_name(std::string_view law_name);
[[nodiscard]] std::string parameter_key(std::string_view parameter_name);

struct build_result {
  std::optional<ConstitutiveModel> model; // set exactly when there is no error
  std::vector<diagnostic> diagnostics;
  [[nodiscard]] bool ok() const { return model.has_value(); }
};

// Turns a law into a recipe: binds F and the parameters, resolves the
// definitions and derives stress P = dPsi/dF and tangent dP/dF from the energy
// (add_hyperelastic_potential). A failure of the differentiation is reported
// with code "generation-failed".
[[nodiscard]] build_result build_model(law const &document,
                                       std::string_view filename = "<law>");

} // namespace numsim::codegen::matlaw

#endif // NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H
