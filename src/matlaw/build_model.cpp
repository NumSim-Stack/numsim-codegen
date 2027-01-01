// Translation of a checked material law into a recipe.
#include "analysis.h"
#include "values.h"

#include <numsim_codegen/matlaw/build_model.h>

#include <new>

namespace numsim::codegen::matlaw {

namespace detail {

class material_builder final : public leaf_source {
public:
  material_builder(bound_material &binding, std::string scope)
      : m_binding(binding), m_scope(std::move(scope)) {}

  scalar_h parameter(matlaw::parameter const &p) override {
    auto symbol = m_binding.m_model.add_parameter(parameter_key(p.name),
                                                  p.default_value, p.doc);
    m_binding.m_definition.parameters.push_back({{m_scope, "parameter", p.name},
                                                 symbol,
                                                 p.default_value,
                                                 p.min,
                                                 p.max,
                                                 p.doc,
                                                 std::nullopt});
    return symbol;
  }

  tensor_h input() override {
    auto symbol = m_binding.m_model.add_tensor_input(
        std::string(matlaw::input_name), tensor_dim, tensor_rank,
        roles::DeformationGradient);
    m_binding.m_definition.deformation_gradient = {{m_scope, "input", "F"},
                                                   symbol};
    return symbol;
  }
  std::string_view input_name() const override { return matlaw::input_name; }

  void definition(matlaw::definition const &d, value const &expr) override {
    m_binding.m_definition.definitions.push_back(
        {{m_scope, "definition", d.name}, expr});
  }

  static void bind(law const &doc, origins const *where,
                   material_options const &options, std::string_view filename,
                   sink &out, material_result &result) {
    if (options.schema_version !=
        physics_ir::material_definition::schema_version) {
      out.error("unsupported-schema", doc.name_position,
                "unsupported material schema version " +
                    std::to_string(options.schema_version));
      return;
    }
    bool name_ok = !doc.name.empty();
    for (char const c : doc.name)
      name_ok = name_ok && is_word(c);
    bound_material binding(model_name(name_ok ? doc.name : "law"));
    binding.m_filename = filename;
    material_builder builder(binding,
                             options.scope.empty() ? doc.name : options.scope);
    auto energy = analyze(doc, where, out, &builder);
    if (!energy || out.errors())
      return;

    auto &m = binding.m_definition;
    m.energy_density = {{builder.m_scope, "output", "energy"}, *energy};
    m.units = options.units;
    if (m.units.deformation_gradient &&
        *m.units.deformation_gradient != physics_ir::dimensionless)
      out.error("incompatible-units", doc.kinematics_position,
                "F must be dimensionless");
    auto check_pressure = [&](auto const &unit, std::string_view port) {
      if (unit && *unit != physics_ir::pressure)
        out.error("incompatible-units", doc.energy_position,
                  std::string(port) + " must have pressure dimensions");
    };
    check_pressure(m.units.energy_density, "energy density");
    check_pressure(m.units.stress, "first Piola stress");
    check_pressure(m.units.tangent, "dP/dF");
    if (out.errors())
      return;

    auto token = [](source_position start, std::size_t length) {
      auto end = start;
      if (end.column)
        end.column += length;
      return source_span{start, end};
    };
    auto expression_span = [](source_position start, origin const *bytes) {
      source_position end{};
      if (bytes && !bytes->empty()) {
        end = bytes->back();
        ++end.column;
      }
      return source_span{start, end};
    };
    result.sources[m.deformation_gradient.id] =
        token(doc.kinematics_position, doc.kinematics.size());
    for (std::size_t i = 0; i < m.parameters.size(); ++i)
      result.sources[m.parameters[i].id] =
          token(doc.parameters[i].position, doc.parameters[i].name.size());
    for (std::size_t i = 0; i < m.definitions.size(); ++i)
      result.sources[m.definitions[i].id] =
          expression_span(doc.definitions[i].position,
                          where ? &where->definitions[i] : nullptr);
    result.sources[m.energy_density.id] =
        expression_span(doc.energy_position, where ? &where->energy : nullptr);
    result.material = std::move(binding);
  }

private:
  bound_material &m_binding;
  std::string m_scope;
};

} // namespace detail

namespace {

// Stress and tangent as the target will generate them: every constant a
// finite number, and their size within the limit. Reports the first problem,
// and the first that the defaults of the parameters have as a warning.
bool check_derivatives(ConstitutiveModel const &model,
                       physics_ir::material_definition const &material,
                       detail::sink &out) {
  detail::tensor_h stress;
  for (auto const &o : model.outputs())
    if (o.name == stress_name)
      stress = std::get<detail::tensor_h>(o.expr);
  auto const tangent = tenscas::diff(stress, material.deformation_gradient.value);
  std::vector<std::pair<detail::scalar_h, double>> defaults;
  for (auto const &p : material.parameters)
    defaults.emplace_back(p.symbol, p.default_value);
  detail::value_check values(std::move(defaults),
                             material.deformation_gradient.value);
  bool warned = false;
  for (detail::value const &derived :
       {detail::value(stress), detail::value(tangent)}) {
    if (auto const bad = values.check(derived)) {
      out.error(bad->code, {},
                "in the derived stress or tangent: " + bad->message);
      return false;
    }
    if (auto const &problem = values.default_problem(); problem && !warned) {
      out.warning("unguarded-domain", {},
                  "in the derived stress or tangent: " + *problem);
      warned = true;
    }
  }
  if (values.nodes() > limits::derived_nodes) {
    out.error("law-too-costly", {},
              "stress and tangent have " + std::to_string(values.nodes()) +
                  " distinct operations; the limit is " +
                  std::to_string(limits::derived_nodes));
    return false;
  }
  return true;
}

} // namespace

std::string model_name(std::string_view law_name) {
  return "matlaw_" + std::string(law_name);
}

std::string parameter_key(std::string_view parameter_name) {
  return "p_" + std::string(parameter_name);
}

namespace {
template <class Bind>
material_result checked_binding(std::string_view filename, Bind bind) {
  material_result result;
  detail::sink out{std::string(filename), result.diagnostics};
  try {
    bind(out, result);
  } catch (std::bad_alloc const &) {
    throw;
  } catch (std::exception const &e) {
    out.error("internal-error", {},
              std::string("unexpected failure: ") + e.what());
  }
  return result;
}
} // namespace

material_result bind_material(law const &document,
                              material_options const &options,
                              std::string_view filename) {
  return checked_binding(
      filename, [&](detail::sink &out, material_result &result) {
        detail::material_builder::bind(document, nullptr, options, filename,
                                       out, result);
      });
}

material_result bind_material(std::string_view text,
                              material_options const &options,
                              std::string_view filename) {
  auto binding = checked_binding(
      filename, [&](detail::sink &out, material_result &result) {
        detail::origins where;
        auto doc = detail::read_document(text, out, where);
        if (!out.errors())
          detail::material_builder::bind(doc, &where, options, filename, out,
                                         result);
      });
  detail::sort_diagnostics(binding.diagnostics);
  return binding;
}

build_result bound_material::lower() const {
  build_result result;
  detail::sink out{m_filename, result.diagnostics};
  try {
    auto model = m_model;
    auto const &energy = m_definition.energy_density.value;
    model.add_output(std::string(energy_name), energy,
                     Role{"strain_energy_density", false, false, false, 0});
    model.add_hyperelastic_potential(std::string(stress_name), energy,
                                     m_definition.deformation_gradient.value,
                                     std::string(tangent_name));
    if (check_derivatives(model, m_definition, out))
      result.model = std::move(model);
  } catch (std::bad_alloc const &) {
    throw;
  } catch (std::exception const &e) {
    out.error("generation-failed", {},
              std::string("deriving stress and tangent failed: ") + e.what());
  }
  return result;
}

build_result build_model(law const &document, std::string_view filename) {
  auto binding = bind_material(document, {}, filename);
  if (!binding.material)
    return {std::nullopt, std::move(binding.diagnostics)};
  auto result = binding.material->lower();
  result.diagnostics.insert(result.diagnostics.begin(),
                            binding.diagnostics.begin(),
                            binding.diagnostics.end());
  return result;
}

} // namespace numsim::codegen::matlaw
