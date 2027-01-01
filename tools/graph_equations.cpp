#include "graph_equations.h"

#include <numsim_tenscas/scalar/visitors/scalar_rebuild_visitor.h>
#include <numsim_codegen/code_emit/leaf_collector.h>
#include <numsim_codegen/code_emit/scalar_code_emit.h>

#include <format>
#include <map>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace numsim_matlaw {
namespace {
using namespace numsim::codegen;
namespace tenscas = numsim::tenscas;
namespace ir = numsim::codegen::physics_ir;
using symbols = std::map<std::string, ir::scalar>;

// Canonicalise leaves by name so every scalar in the emitted DAG is either a
// resolved parameter constant or an array slot bound by CodeGenContext.
class bind_symbols final : public tenscas::scalar_rebuild_visitor {
public:
  explicit bind_symbols(symbols const &bindings) : m_bindings(bindings) {}
  using tenscas::scalar_rebuild_visitor::operator();

  void operator()(tenscas::scalar const &value) override {
    auto it = m_bindings.find(value.name());
    if (it == m_bindings.end())
      throw std::logic_error("unbound scalar in graph equations: " +
                             value.name());
    m_result = it->second;
  }

private:
  symbols const &m_bindings;
};

struct equation_partial {
  ir::scalar expression;
  bool newton = false;
  std::string code;
};

struct equation_row {
  std::string name;
  ir::scalar value;
  std::vector<equation_partial> partials;
};

std::string array_element(std::string_view array, std::size_t index) {
  return std::format("{}[{}]", array, index);
}

std::string emit_return(CodeGenContext &context, ir::scalar const &expression) {
  context.reset();
  auto rhs = ScalarCodeEmit(context).apply(expression);
  return context.render_statements("      ") + "      return checked(" + rhs +
         ");\n    }\n";
}

void emit_partial_mask(std::ostream &out, std::vector<equation_row> const &rows,
                       std::size_t column_count, std::string_view name,
                       auto predicate) {
  out << std::format("  static constexpr std::array<std::array<bool, {}>, {}> "
                     "{}{{{{\n",
                     column_count, rows.size(), name);
  for (auto const &row : rows) {
    out << "      {";
    for (auto const &partial : row.partials)
      out << predicate(partial) << ", ";
    out << "},\n";
  }
  out << "  }};\n";
}

} // namespace

std::string graph_equations(ir::material_instance const &instance,
                            ir::resolved_integration const &plan,
                            ir::rate_inspection const &lowered,
                            std::string const &ns) {
  auto const &model = instance.model;
  auto const input_count = model.inputs().size();
  auto const state_count = model.state_variables().size();
  auto const column_count = input_count + state_count;
  auto const row_count = state_count + model.outputs().size();
  symbols bindings(model.scalar_symbol_map().begin(),
                   model.scalar_symbol_map().end());
  for (auto const &[name, value] : plan.parameters)
    bindings.at(name) = tenscas::make_scalar_constant(value);

  CodeGenContext context;
  std::vector<std::string> columns;
  columns.reserve(column_count);
  for (auto const &symbol : model.inputs()) {
    context.register_symbol_scalar(bindings.at(symbol.name),
                                   array_element("inputs", columns.size()));
    columns.push_back(symbol.name);
  }
  std::map<std::string, std::size_t> state_slot;
  for (std::size_t i = 0; i < state_count; ++i) {
    auto const &state = model.state_variables()[i];
    auto const &current = model.symbols()[state.current_symbol_idx].name;
    auto const &old = model.symbols()[state.old_symbol_idx].name;
    context.register_symbol_scalar(bindings.at(current),
                                   array_element("current", i));
    context.register_symbol_scalar(bindings.at(old), array_element("old", i));
    columns.push_back(current);
    state_slot.emplace(state.name, i);
  }
  auto const time =
      std::ranges::find(model.symbols(), true, &SymbolDecl::is_time_step);
  if (time == model.symbols().end())
    throw std::logic_error("missing timestep in graph equations");
  context.register_symbol_scalar(bindings.at(time->name), "dt");

  std::vector<equation_row> rows;
  rows.reserve(row_count);
  for (auto const &state : model.state_variables())
    rows.push_back(
        {state.name, {}, std::vector<equation_partial>(column_count)});
  for (auto const &output : model.outputs())
    rows.push_back({output.name, std::get<ir::scalar>(output.expr),
                    std::vector<equation_partial>(column_count)});

  for (auto const &system : lowered.systems) {
    for (std::size_t i = 0; i < system.unknowns.size(); ++i) {
      auto &row = rows.at(state_slot.at(system.unknowns[i]));
      row.value = system.residuals.at(i);
      for (std::size_t j = 0; j < system.unknowns.size(); ++j) {
        auto &partial =
            row.partials[input_count + state_slot.at(system.unknowns[j])];
        partial.newton = true;
        partial.expression = system.jacobian.at(i).at(j);
      }
    }
  }
  for (auto const &[name, update] : lowered.updates)
    rows.at(state_slot.at(name)).value = update;

  bind_symbols bind(bindings);
  for (auto &row : rows) {
    row.value = bind.apply(row.value);
    LeafCollector leaves;
    leaves.collect_scalar(row.value);
    for (std::size_t column = 0; column < column_count; ++column) {
      auto &partial = row.partials[column];
      auto const &name = columns[column];
      try {
        if (partial.newton)
          partial.expression = bind.apply(partial.expression);
        else if (leaves.scalar_names().contains(name))
          partial.expression = tenscas::diff(row.value, bindings.at(name));
        else
          partial.expression = tenscas::get_scalar_zero();
        if (!partial.expression.is_valid())
          throw std::runtime_error("CAS returned an empty derivative");
        if (!tenscas::is_constant_zero(partial.expression))
          partial.code = emit_return(context, partial.expression);
      } catch (std::runtime_error const &error) {
        if (partial.newton)
          throw std::invalid_argument(std::format(
              "Newton Jacobian for state '{}' with respect to '{}': {}",
              row.name, name, error.what()));
        // The producer can still evaluate its value. Leave this derivative
        // undeclared so the Materials planner diagnoses paths that require it.
        partial.expression = {};
      }
    }
  }

  std::ostringstream out;
  out << R"(#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>

namespace )"
      << ns << R"( {

struct equations {
  // Rows are state equations followed by outputs. Columns are inputs
  // followed by current states, each in declaration order.
  static constexpr std::array<std::array<bool, )"
      << column_count << ">, " << row_count << "> reads{{\n";
  out << std::boolalpha;
  std::vector<bool> reads_time;
  reads_time.reserve(row_count);
  for (auto const &row : rows) {
    LeafCollector leaves;
    leaves.collect_scalar(row.value);
    for (auto const &partial : row.partials)
      leaves.collect_scalar(partial.expression);
    out << "      {";
    for (auto const &name : columns)
      out << leaves.scalar_names().contains(name) << ", ";
    out << "},\n";
    reads_time.push_back(leaves.scalar_names().contains(time->name));
  }
  out << std::format("  }}}};\n  static constexpr std::array<bool, {}> "
                     "reads_time{{",
                     row_count);
  for (bool reads : reads_time)
    out << reads << ", ";
  out << "};\n"
      << "  // An available partial with no emitted expression is a proven "
         "zero.\n";
  emit_partial_mask(
      out, rows, column_count, "available_partials",
      [](auto const &partial) { return partial.expression.is_valid(); });
  emit_partial_mask(out, rows, column_count, "nonzero_partials",
                    [](auto const &partial) { return !partial.code.empty(); });
  out << '\n';

  auto const signature = std::format(
      "[[maybe_unused]] double dt,\n"
      "      [[maybe_unused]] std::array<double, {}> const &inputs,\n"
      "      [[maybe_unused]] std::array<double, {}> const &old,\n"
      "      [[maybe_unused]] std::array<double, {}> const &current",
      input_count, state_count, state_count);
  out << "  static double evaluate_value(std::size_t row, " << signature
      << ") {\n"
      << "    switch (row) {\n";
  for (std::size_t row = 0; row < row_count; ++row) {
    out << "    case " << row << ": {\n";
    out << emit_return(context, rows[row].value);
  }
  out << R"(    default:
      throw std::out_of_range("graph equation row");
    }
  }

  static double evaluate_partial(std::size_t row, std::size_t column, )"
      << signature << ") {\n"
      << std::format("    if (row >= {} || column >= {})\n", row_count,
                     column_count)
      << "      throw std::out_of_range(\"graph equation partial\");\n"
      << "    if (!available_partials[row][column])\n"
      << "      throw std::logic_error(\"graph equation partial "
         "unavailable\");\n"
      << "    switch (row * " << column_count << " + column) {\n";
  for (std::size_t row = 0; row < row_count; ++row) {
    for (std::size_t column = 0; column < column_count; ++column) {
      auto const &code = rows[row].partials[column].code;
      if (code.empty())
        continue;
      out << "    case " << row * column_count + column << ": {\n" << code;
    }
  }
  out << R"(    default:
      return 0.0;
    }
  }

private:
  static double checked(double value) {
    if (!std::isfinite(value))
      throw std::runtime_error("non-finite graph equation value or partial");
    return value;
  }
};

} // namespace )"
      << ns << '\n';
  return out.str();
}

} // namespace numsim_matlaw
