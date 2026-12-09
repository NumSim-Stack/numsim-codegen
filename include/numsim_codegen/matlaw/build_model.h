#ifndef NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H
#define NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H

#include <numsim_codegen/matlaw/matlaw.h>
#include <numsim_codegen/recipe.h>

#include <optional>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw {

struct build_result {
  std::optional<ConstitutiveModel> model; // set exactly when there is no error
  std::vector<diagnostic> diagnostics;
  [[nodiscard]] bool ok() const { return model.has_value(); }
};

// Turns a law into a recipe: binds F and the parameters, resolves the
// definitions and derives stress P = dPsi/dF and tangent dP/dF from the energy
// (add_hyperelastic_potential). The model has the tensor input
// `deformation_gradient`, the output `stress` and the tangent `tangent`.
// A failure of the differentiation is reported with code "generation-failed".
[[nodiscard]] build_result build_model(law const &document,
                                       std::string_view filename = "<law>");

} // namespace numsim::codegen::matlaw

#endif // NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H
