// Translation of a checked material law into a recipe.
#include "analysis.h"
#include "values.h"

#include <numsim_codegen/matlaw/build_model.h>

#include <new>

namespace numsim::codegen::matlaw {

namespace {

// Hands out the leaves of a model.
class model_leaves final : public detail::leaf_source {
public:
  explicit model_leaves(ConstitutiveModel &model) : m_model(model) {}

  detail::scalar_h parameter(matlaw::parameter const &p) override {
    auto symbol =
        m_model.add_parameter(parameter_key(p.name), p.default_value, p.doc);
    m_parameters.emplace_back(symbol, p.default_value);
    return symbol;
  }
  detail::tensor_h input() override {
    m_input = m_model.add_tensor_input(std::string(matlaw::input_name),
                                       detail::tensor_dim, detail::tensor_rank,
                                       roles::DeformationGradient);
    return m_input;
  }
  std::string_view input_name() const override { return matlaw::input_name; }

  [[nodiscard]] detail::tensor_h const &bound_input() const { return m_input; }
  [[nodiscard]] std::vector<std::pair<detail::scalar_h, double>> const &
  bound_parameters() const {
    return m_parameters;
  }

private:
  ConstitutiveModel &m_model;
  detail::tensor_h m_input;
  std::vector<std::pair<detail::scalar_h, double>> m_parameters;
};

// Stress and tangent as the target will generate them: every constant a
// finite number, and their size within the limit. Reports the first problem,
// and the first that the defaults of the parameters have as a warning.
bool check_derivatives(ConstitutiveModel const &model, model_leaves const &leaves,
                       detail::sink &out) {
  detail::tensor_h stress;
  for (auto const &o : model.outputs())
    if (o.name == stress_name) stress = std::get<detail::tensor_h>(o.expr);
  auto const tangent = cas::diff(stress, leaves.bound_input());
  detail::value_check values(leaves.bound_parameters(), leaves.bound_input());
  bool warned = false;
  for (detail::value const &derived : {detail::value(stress),
                                      detail::value(tangent)}) {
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

build_result build_model(law const &document, std::string_view filename) {
  build_result result;
  detail::sink out{std::string(filename), result.diagnostics};
  try {
    // A name that is refused is reported by the analysis; the model needs one.
    bool name_ok = !document.name.empty();
    for (char const c : document.name) name_ok = name_ok && detail::is_word(c);
    ConstitutiveModel model(model_name(name_ok ? document.name : "law"));
    model_leaves leaves(model);
    auto const energy = detail::analyze(document, nullptr, out, &leaves);
    if (energy && out.errors() == 0) {
      try {
        model.add_output(std::string(energy_name), *energy,
                         Role{"strain_energy_density", false, false, false, 0});
        model.add_hyperelastic_potential(std::string(stress_name), *energy,
                                         leaves.bound_input(),
                                         std::string(tangent_name));
        if (check_derivatives(model, leaves, out))
          result.model = std::move(model);
      } catch (std::bad_alloc const &) {
        throw; // not a mistake in the law
      } catch (std::exception const &e) {
        out.error("generation-failed", {},
                  std::string("deriving stress and tangent failed: ") +
                      e.what());
      }
    }
  } catch (std::bad_alloc const &) {
    throw; // not a mistake in the law
  } catch (std::exception const &e) {
    out.error("internal-error", {}, std::string("unexpected failure: ") +
                                        e.what());
  }
  return result;
}

} // namespace numsim::codegen::matlaw
