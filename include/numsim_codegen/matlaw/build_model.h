#ifndef NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H
#define NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H

#include <numsim_codegen/matlaw/matlaw.h>
#include <numsim_codegen/physics_ir/material.h>
#include <numsim_codegen/recipe.h>

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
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

struct material_options {
  int schema_version = physics_ir::material_definition::schema_version;
  std::string scope; // empty selects the law name
  physics_ir::material_units units;
};

struct source_span {
  // Half-open byte range. Expression ends are unknown without text.
  source_position begin, end;
};

namespace detail {
class material_builder;
}

// Keep the recipe registrations together with the exact CAS leaves used by
// the analyzer. Only a checked binding can be lowered.
class bound_material {
public:
  [[nodiscard]] physics_ir::material_definition const &definition() const {
    return m_definition;
  }
  [[nodiscard]] build_result lower() const;

private:
  friend class detail::material_builder;
  explicit bound_material(std::string name) : m_model(std::move(name)) {}
  ConstitutiveModel m_model;
  physics_ir::material_definition m_definition;
  std::string m_filename;
};

struct material_result {
  std::optional<bound_material> material;
  std::vector<diagnostic> diagnostics;
  std::map<physics_ir::symbol_id, source_span> sources;
};

[[nodiscard]] material_result
bind_material(law const &document, material_options const &options = {},
              std::string_view filename = "<law>");
[[nodiscard]] material_result
bind_material(std::string_view text, material_options const &options = {},
              std::string_view filename = "<input>");

// Turns a law into a recipe: binds F and the parameters, resolves the
// definitions and derives stress P = dPsi/dF and tangent dP/dF from the energy
// (add_hyperelastic_potential). A failure of the differentiation is reported
// with code "generation-failed".
[[nodiscard]] build_result build_model(law const &document,
                                       std::string_view filename = "<law>");

} // namespace numsim::codegen::matlaw

#endif // NUMSIM_CODEGEN_MATLAW_BUILD_MODEL_H
