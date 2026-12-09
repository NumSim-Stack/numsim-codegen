// Translation of a checked material law into a recipe.
#include "analysis.h"

#include <numsim_codegen/matlaw/build_model.h>

#include <new>

namespace numsim::codegen::matlaw {

namespace {

// Hands out the leaves of a model.
class model_leaves final : public detail::leaf_source {
public:
  explicit model_leaves(ConstitutiveModel &model) : m_model(model) {}

  detail::scalar_h parameter(matlaw::parameter const &p) override {
    return m_model.add_parameter(parameter_key(p.name), p.default_value, p.doc);
  }
  detail::tensor_h input() override {
    m_input = m_model.add_tensor_input(std::string(matlaw::input_name),
                                       detail::tensor_dim, detail::tensor_rank,
                                       roles::DeformationGradient);
    return m_input;
  }
  std::string_view input_name() const override { return matlaw::input_name; }

  [[nodiscard]] detail::tensor_h const &bound_input() const { return m_input; }

private:
  ConstitutiveModel &m_model;
  detail::tensor_h m_input;
};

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
        model.add_hyperelastic_potential(std::string(stress_name), *energy,
                                         leaves.bound_input(),
                                         std::string(tangent_name));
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
