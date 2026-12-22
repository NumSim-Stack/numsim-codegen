#include "graph_adapter.h"
#include "point_adapter.h"

#include <algorithm>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <numsim_codegen/matlaw/document.h>

namespace numsim_matlaw {
namespace ir = numsim::codegen::physics_ir;

std::string graph_adapter(ir::material_instance const &instance,
                          ir::rate_inspection const &rates,
                          std::string const &ns) {
  auto const states = instance.model.state_variables();
  auto const outputs = instance.model.outputs();
  std::set<std::string> names;
  for (auto const &state : states)
    names.insert(state.name);
  for (auto const &output : outputs)
    names.insert(output.name);
  bool const publish_iterations =
      !rates.systems.empty() && names.insert("iterations").second;

  std::ostringstream h;
  detail::point_constructor_prefix(
      h, instance, ns, "equations.h",
      "#include <cmath>\n#include <stdexcept>\n#include <vector>\n");
  for (std::size_t row = 0; row < states.size(); ++row)
    h << "    current_[" << row
      << "] = &base::template add_input<value_type>(base::name(), \""
      << states[row].name << "\");\n";
  std::vector<std::string> residual_names(states.size());
  for (std::size_t group = 0; group < rates.systems.size(); ++group) {
    auto const &system = rates.systems[group];
    std::vector<std::size_t> unknowns;
    for (auto const &name : system.unknowns) {
      auto const state = std::ranges::find(
          states, name, &numsim::codegen::StateVariable::name);
      if (state == states.end())
        throw std::logic_error("rate system names unknown state '" + name +
                               "'");
      auto const row = static_cast<std::size_t>(state - states.begin());
      unknowns.push_back(row);
      auto residual = "residual_" + name;
      while (!names.insert(residual).second)
        residual += '_';
      residual_names[row] = residual;
      h << "    residuals_[" << row
        << "] = &base::template add_output<value_type>(\"" << residual
        << "\");\n";
    }

    h << "    bind_solver_history(std::array<std::size_t, " << unknowns.size()
      << ">{";
    for (auto row : unknowns)
      h << row << ", ";
    h << "});\n"
         "    // Materials seeds history unknowns from committed values.\n"
         "    base::declare_system(numsim::materials::system_method::newton,\n"
         "                         {";
    for (auto row : unknowns)
      h << "states_[" << row << "], ";
    h << "}, std::vector<value_type>(" << unknowns.size() << "), {\n";
    for (auto row : unknowns)
      h << "        &base::template add_input<value_type>(base::name(), \""
        << residual_names[row] << "\", numsim::materials::EdgeKind::Local),\n";
    h << "    }, tolerance_[" << group << "], max_iterations_[" << group
      << "], reports_[" << group << "]);\n";
  }
  for (std::size_t row = 0; row < states.size() + outputs.size(); ++row)
    h << "    bind_row<" << row << ">();\n";
  if (publish_iterations)
    h << R"(    iterations_ = &base::template add_output<value_type>("iterations");
    auto solved = current_;
    for (std::size_t i = 0; i < state_count; ++i)
      if (!implicit_rows[i])
        solved[i] = nullptr;
    base::add_callback(&material::report_iterations, *iterations_).reads(solved);
)";
  h << "  }\n\nprivate:";
  detail::point_source_helpers(h);
  h << "\n  static constexpr std::size_t input_count = "
    << instance.model.inputs().size() << ";\n"
    << "  static constexpr std::size_t state_count = " << states.size() << ";\n"
    << "  static constexpr std::array<bool, state_count> implicit_rows{";
  for (auto const &name : residual_names)
    h << (name.empty() ? "false, " : "true, ");
  h << R"(};

  template <std::size_t Row>
  auto &row_output() {
    if constexpr (Row >= state_count)
      return *outputs_[Row - state_count];
    else if constexpr (implicit_rows[Row])
      return *residuals_[Row];
    else
      return *states_[Row];
  }

  template <std::size_t Row>
  void bind_row() {
    auto &output = row_output<Row>();
    auto callback = base::add_callback(&material::template compute<Row>, output);

    auto input_reads = inputs_;
    for (std::size_t i = 0; i < input_count; ++i)
      if (!equations::reads[Row][i])
        input_reads[i] = nullptr;
    auto state_reads = current_;
    for (std::size_t i = 0; i < state_count; ++i)
      if (!equations::reads[Row][input_count + i])
        state_reads[i] = nullptr;

    callback.reads(input_reads, state_reads, time_);
    if constexpr (!equations::reads_time[Row])
      callback.independent_of(time_);
    for (std::size_t i = 0; i < input_count; ++i)
      if (auto const *read = input_reads[i])
        declare_partial<Row>(callback, output, *read, i);
    for (std::size_t i = 0; i < state_count; ++i)
      if (auto const *read = state_reads[i])
        declare_partial<Row>(callback, output, *read, input_count + i);
  }

  template <std::size_t Row, typename Callback, typename Output, typename Read>
  static void declare_partial(Callback &callback, Output const &output,
                              Read const &read, std::size_t column) {
    if (equations::nonzero_partials[Row][column])
      callback.partials(output, read);
    else if (equations::available_partials[Row][column])
      callback.independent_of(read);
  }

  template <std::size_t Row>
  void compute() {
    auto const dt = static_cast<double>(time_.new_value() - time_.old_value());
    if (!std::isfinite(dt) || dt <= 0.0)
      throw std::invalid_argument("dt must be finite and positive");

    std::array<double, input_count> inputs{};
    std::array<double, state_count> old{}, current{};
    for (std::size_t i = 0; i < input_count; ++i) {
      if (equations::reads[Row][i]) {
        inputs[i] = static_cast<double>(inputs_[i]->get());
        if (!std::isfinite(inputs[i]))
          throw std::invalid_argument("non-finite input");
      }
    }
    for (std::size_t i = 0; i < state_count; ++i) {
      old[i] = static_cast<double>(states_[i]->old_value());
      if (!std::isfinite(old[i]))
        throw std::invalid_argument("non-finite committed state");
      if (equations::reads[Row][input_count + i])
        current[i] = static_cast<double>(current_[i]->get());
    }

    auto &output = row_output<Row>();
    auto const value = checked_value([&] {
      return equations::evaluate_value(Row, dt, inputs, old, current);
    });
    if constexpr (Row < state_count && implicit_rows[Row]) {
      // The Materials solver checks its residual for convergence and finiteness.
      output = value;
    } else {
      if (!std::isfinite(value))
        throw numsim::materials::cutback_error("non-finite material value");
      if constexpr (Row < state_count)
        output.new_value() = value;
      else
        output = value;
    }

    if (!base::want_partials())
      return;
    auto fill = [&](auto const &read, std::size_t column) {
      if (!base::want_partial(output, read))
        return;
      auto const derivative = checked_value([&] {
        return equations::evaluate_partial(Row, column, dt, inputs, old, current);
      });
      if (!std::isfinite(derivative))
        throw numsim::materials::cutback_error("non-finite material partial");
      base::partial(output, read) = derivative;
    };
    for (std::size_t i = 0; i < input_count; ++i)
      if (equations::nonzero_partials[Row][i])
        fill(*inputs_[i], i);
    for (std::size_t i = 0; i < state_count; ++i)
      if (equations::nonzero_partials[Row][input_count + i])
        fill(*current_[i], input_count + i);
  }

  template <typename Evaluate>
  static value_type checked_value(Evaluate evaluate) {
    try {
      return static_cast<value_type>(evaluate());
    } catch (std::runtime_error const &error) {
      throw numsim::materials::cutback_error(error.what());
    }
  }

)";
  if (!rates.systems.empty())
    h << R"(  // Materials infers writers for callback-less outputs on this node.
  // Keep the storage in the graph while leaving all updates to its system.
  void solver_owned_history() {}

  template <std::size_t N>
  void bind_solver_history(std::array<std::size_t, N> const &unknowns) {
    // Expose the residual system's input paths for graph reachability.
    // The local storage callback contributes zero. Materials folds the residual partials.
    decltype(inputs_) reads{};
    for (auto row : unknowns)
      for (std::size_t i = 0; i < input_count; ++i)
        if (equations::reads[row][i])
          reads[i] = inputs_[i];
    for (auto row : unknowns)
      base::add_callback(&material::solver_owned_history, *states_[row])
          .reads(reads, time_)
          .independent_of(reads, time_);
  }

)";
  if (publish_iterations)
    h << R"(  void report_iterations() {
    value_type iterations{};
    for (auto const &report : reports_)
      iterations += static_cast<value_type>(report.iterations);
    *iterations_ = iterations;
  }

  value_type *iterations_{};
)";
  detail::point_properties(h, instance);
  h << "  std::array<numsim::materials::input_property<value_type> const *, "
       "state_count> current_{};\n"
       "  std::array<value_type *, state_count> residuals_{};\n";
  if (!rates.systems.empty()) {
    h << "  std::array<numsim::materials::system_report, "
      << rates.systems.size() << "> reports_{};\n"
      << "  std::array<value_type, " << rates.systems.size()
      << "> const tolerance_{";
    for (auto const &system : rates.systems)
      h << "static_cast<value_type>("
        << numsim::codegen::matlaw::format_number(system.tol) << "), ";
    h << "};\n  std::array<int, " << rates.systems.size()
      << "> const max_iterations_{";
    for (auto const &system : rates.systems)
      h << system.max_iter << ", ";
    h << "};\n";
  }
  h << "};\n\n} // namespace " << ns << '\n';
  return h.str();
}

} // namespace numsim_matlaw
