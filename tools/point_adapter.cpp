#include "point_adapter.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>

#include <numsim_codegen/matlaw/document.h>

namespace numsim_matlaw {
namespace {

double initial_value(numsim::codegen::StateVariable const &state) {
  auto const &expression =
      std::get<numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>>(
          state.initial_value);
  auto const *constant =
      dynamic_cast<numsim::tenscas::scalar_constant const *>(&expression.get());
  if (!constant)
    throw std::invalid_argument(
        "the point target requires a literal initial state");
  return std::get<double>(constant->value().raw());
}

} // namespace

void detail::point_constructor_prefix(
    std::ostream &h,
    numsim::codegen::physics_ir::material_instance const &instance,
    std::string const &ns, std::string_view equations_header,
    std::string_view extra_includes) {
  auto const inputs = instance.model.inputs();
  auto const outputs = instance.model.outputs();
  auto const states = instance.model.state_variables();
  auto time_name = std::string{"time"};
  while (std::ranges::any_of(
      inputs, [&](auto const &input) { return input.name == time_name; }))
    time_name += '_';

  h << R"(#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <utility>
)" << extra_includes
    << R"(
#include <numsim-materials/core/errors.h>
#include <numsim-materials/core/material_base.h>
#include <numsim-materials/core/parameter_helpers.h>

#include ")"
    << equations_header << R"("

namespace )"
    << ns << R"( {

template <typename Traits>
class material final : public numsim::materials::material_base<material<Traits>, Traits> {
public:
  using base = numsim::materials::material_base<material<Traits>, Traits>;
  using value_type = typename base::value_type;
  using input_parameter_controller = typename base::input_parameter_controller;

  static input_parameter_controller parameters() {
    auto params = base::parameters();
)";
  for (auto const &input : inputs)
    h << "    numsim::materials::optional<std::string>(params, \"input_source_"
      << input.name << "\", std::string{\"" << input.name << "::state\"});\n";
  h << "    numsim::materials::optional<std::string>(params, \"time_source\", "
       "std::string{\""
    << time_name << "::state\"});\n";
  h << R"(    return params;
  }

  template <typename... Args>
  explicit material(Args &&...args)
      : base(std::forward<Args>(args)...),
        time_(base::template add_input_history<value_type>(source("time_source"))) {
)";
  for (std::size_t i = 0; i < inputs.size(); ++i)
    h << "    inputs_[" << i << "] = &scalar_input(\"input_source_"
      << inputs[i].name << "\");\n";
  for (std::size_t i = 0; i < outputs.size(); ++i)
    h << "    outputs_[" << i << "] = &base::template add_output<value_type>(\""
      << outputs[i].name << "\");\n";
  for (std::size_t i = 0; i < states.size(); ++i) {
    auto literal =
        numsim::codegen::matlaw::format_number(initial_value(states[i]));
    if (literal.find_first_of(".eE") == std::string::npos)
      literal += ".0";
    h << "    states_[" << i
      << "] = &base::template add_history_output<value_type>(\""
      << states[i].name << "\", static_cast<value_type>(" << literal << "));\n";
  }
}

void detail::point_source_helpers(std::ostream &h) {
  h << R"(
  numsim::materials::connection_source source(std::string const &key) const {
    return numsim::materials::connection_source::parse(
        base::template get_parameter<std::string>(key));
  }

  auto &scalar_input(std::string const &key) {
    auto from = source(key);
    return base::template add_input<value_type>(std::move(from.material),
                                                 std::move(from.property));
  }
)";
}

void detail::point_properties(
    std::ostream &h,
    numsim::codegen::physics_ir::material_instance const &instance) {
  h << "  numsim::materials::input_history<value_type> const &time_;\n"
    << "  std::array<numsim::materials::input_property<value_type> const *, "
    << instance.model.inputs().size() << "> inputs_{};\n"
    << "  std::array<value_type *, " << instance.model.outputs().size()
    << "> outputs_{};\n"
    << "  std::array<numsim::materials::history_property<value_type> *, "
    << instance.model.state_variables().size() << "> states_{};\n";
}

std::string point_adapter(
    numsim::codegen::physics_ir::material_instance const &instance,
    std::optional<numsim::codegen::physics_ir::derivative_request> const
        &tangent,
    std::string const &ns) {
  auto const inputs = instance.model.inputs();
  auto const outputs = instance.model.outputs();
  auto const states = instance.model.state_variables();
  std::ostringstream h;
  detail::point_constructor_prefix(h, instance, ns, "kernel.h");
  h << R"(    auto callback = base::add_callback(&material::compute, outputs_, states_);
    callback.reads(inputs_, time_);
)";
  std::string output_ref, input_ref;
  if (tangent) {
    auto const output = std::ranges::find_if(outputs, [&](auto const &decl) {
      return decl.name == tangent->output;
    });
    auto const input = std::ranges::find_if(inputs, [&](auto const &decl) {
      return instance.inputs.at(decl.name).name == tangent->direction;
    });
    if (output == outputs.end() || input == inputs.end())
      throw std::invalid_argument("the point target requires a local scalar "
                                  "output and input for its tangent");
    output_ref = "*outputs_[" + std::to_string(output - outputs.begin()) + "]";
    input_ref = "*inputs_[" + std::to_string(input - inputs.begin()) + "]";
    h << "    callback.partials(" << output_ref << ", " << input_ref << ");\n";
  }

  h << "  }\n\nprivate:";
  detail::point_source_helpers(h);
  h << "\n  void compute() {\n";
  h << "    std::array<double, " << inputs.size() << "> inputs{};\n"
    << "    std::array<double, " << states.size() << "> committed{}, trial{};\n"
    << "    std::array<double, " << outputs.size() << "> outputs{};\n";
  h << R"(    for (std::size_t i = 0; i < inputs.size(); ++i)
      inputs[i] = static_cast<double>(inputs_[i]->get());
    for (std::size_t i = 0; i < committed.size(); ++i)
      committed[i] = static_cast<double>(states_[i]->old_value());

    auto const dt = static_cast<double>(time_.new_value() - time_.old_value());
    double tangent{};
    try {
      )"
    << ns << R"(::evaluate(inputs, committed, dt, outputs, trial, tangent);
    } catch (std::runtime_error const &error) {
      throw numsim::materials::cutback_error(error.what());
    }

    for (std::size_t i = 0; i < trial.size(); ++i)
      states_[i]->new_value() = static_cast<value_type>(trial[i]);
    for (std::size_t i = 0; i < outputs.size(); ++i)
      *outputs_[i] = static_cast<value_type>(outputs[i]);
)";
  if (tangent)
    h << "    if (base::want_partial(" << output_ref << ", " << input_ref
      << "))\n"
      << "      base::partial(" << output_ref << ", " << input_ref
      << ") = static_cast<value_type>(tangent);\n";
  h << "  }\n\n";
  detail::point_properties(h, instance);
  h << R"(};

} // namespace )"
    << ns << R"(
)";
  return h.str();
}

} // namespace numsim_matlaw
