#include "stateful_kernel.h"

#include <numsim_codegen/code_emit/leaf_collector.h>
#include <numsim_codegen/code_emit/scalar_code_emit.h>

#include <format>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace numsim_matlaw {
namespace {
using namespace numsim::codegen;
namespace ir = numsim::codegen::physics_ir;

std::string array_element(std::string_view array, std::size_t index) {
  return std::format("{}[{}]", array, index);
}

std::string double_literal(double value) {
  auto text = std::format("{}", value);
  if (text.find_first_of(".eE") == std::string::npos)
    text += ".0";
  return text;
}

using arguments = std::map<std::string, std::string>;

void emit_tangent(std::ostream &out, ir::material_instance const &instance,
                  ir::derivative_request const &request, arguments const &reads,
                  arguments const &states) {
  if (request.kind != ir::derivative_kind::effective)
    throw std::invalid_argument(
        "stateful kernel requires an effective tangent");
  auto derivative =
      ir::plan_derivatives(std::span(&instance, 1), std::span(&request, 1));
  auto const &value = std::get<ir::scalar>(derivative.blocks.at(0).value);
  LeafCollector leaves;
  leaves.collect_scalar(value);
  auto referenced = leaves.scalar_names();
  auto const alias = [&](ir::expression const &symbol,
                         std::string const &source) {
    auto const &name =
        std::get<ir::scalar>(symbol).get<numsim::tenscas::scalar>().name();
    if (referenced.erase(name))
      out << "  double const " << name << " = " << source << ";\n";
  };
  for (auto const &[local, direction] : instance.inputs)
    alias(derivative.inputs.at(direction.name), reads.at(local));
  for (auto const &[key, symbol] : derivative.state) {
    auto state = states.find(key.second);
    // Current state symbols read the new solution. Old state and dt symbols
    // retain the values used to compute that solution.
    alias(symbol, state == states.end() ? reads.at(key.second) : state->second);
  }
  if (!referenced.empty())
    throw std::logic_error("unbound scalar in effective tangent: " +
                           *referenced.begin());

  CodeGenContext context;
  auto rhs = ScalarCodeEmit(context).apply(value);
  out << context.render_statements() << "  double const value_tangent = " << rhs
      << ";\n";
}
} // namespace

std::string
stateful_kernel(ir::material_instance const &instance,
                ir::resolved_integration const &plan,
                std::optional<ir::derivative_request> const &tangent,
                std::string const &ns) {
  auto const body = plan.emit_compute_function();

  // The resolved plan enables in-function writeback for every rate, including
  // explicit steps. The core renderer exposes those arguments in rate order.
  // Map them to the facade arrays, which use declaration order.
  auto model = instance.model;
  model.enable_local_newton();
  arguments reads, states, outputs;
  std::size_t input_count = 0;
  for (auto const &symbol : model.symbols()) {
    if (symbol.category == SymbolDecl::Category::Input)
      reads.emplace(symbol.name, array_element("inputs", input_count++));
    else if (symbol.is_time_step)
      reads.emplace(symbol.name, "dt");
  }
  for (std::size_t i = 0; i < model.state_variables().size(); ++i) {
    auto const &state = model.state_variables()[i];
    reads.emplace(model.symbols()[state.old_symbol_idx].name,
                  array_element("committed", i));
    states.emplace(state.name, array_element("value_trial", i));
  }
  for (std::size_t i = 0; i < model.outputs().size(); ++i)
    outputs.emplace(model.outputs()[i].name, array_element("value_outputs", i));

  std::ostringstream out;
  out << R"(#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
)";
  if (auto const &la = default_linear_algebra_emitter();
      uses_linear_algebra(body, la)) {
    for (auto const &inc : la.includes())
      out << "#include " << inc << '\n';
  }
  out << R"(
namespace )"
      << ns << R"( {
namespace detail {
// The compute signature retains declarations that may simplify away.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100)
#endif
)" << body
      << R"(#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
} // namespace detail

)";
  out << std::format(
      "inline void evaluate(std::array<double, {}> const &inputs,\n"
      "                     std::array<double, {}> const &committed, double "
      "dt,\n"
      "                     std::array<double, {}> &outputs,\n"
      "                     std::array<double, {}> &trial, double &tangent) "
      "{{\n",
      input_count, states.size(), outputs.size(), states.size());
  out << R"(  if (!std::isfinite(dt) || dt <= 0.0)
    throw std::invalid_argument("dt must be finite and positive");
  for (double value : inputs)
    if (!std::isfinite(value))
      throw std::invalid_argument("non-finite input");
  for (double value : committed)
    if (!std::isfinite(value))
      throw std::invalid_argument("non-finite committed state");
)";
  out << "  std::array<double, " << outputs.size() << "> value_outputs{};\n"
      << "  std::array<double, " << states.size() << "> value_trial{};\n"
      << "  detail::" << model.name() << "_compute(\n";
  bool first = true;
  for (auto const &arg : canonical_arguments(RecipeView{model})) {
    if (!first)
      out << ",\n";
    first = false;
    out << "      ";
    switch (arg.role) {
    case ArgSpec::Role::ScalarInput:
    case ArgSpec::Role::StateOld:
    case ArgSpec::Role::TimeStep:
      out << reads.at(arg.name);
      break;
    case ArgSpec::Role::ScalarParam:
      out << double_literal(plan.parameters.at(arg.name));
      break;
    case ArgSpec::Role::ScalarOutput:
      out << outputs.at(arg.name);
      break;
    case ArgSpec::Role::NewtonStateOut:
      out << states.at(arg.name);
      break;
    default:
      throw std::logic_error("unsupported stateful kernel argument: " +
                             arg.name);
    }
  }
  out << ");\n";
  out << R"(  for (double value : value_trial)
    if (!std::isfinite(value))
      throw std::runtime_error("state update failed: non-finite trial state");
  for (double value : value_outputs)
    if (!std::isfinite(value))
      throw std::runtime_error("non-finite output");
)";
  if (tangent)
    emit_tangent(out, instance, *tangent, reads, states);
  else
    out << "  double const value_tangent = 0.0;\n";
  out << R"(  if (!std::isfinite(value_tangent))
    throw std::runtime_error("non-finite effective tangent");
  outputs = value_outputs;
  trial = value_trial;
  tangent = value_tangent;
}
} // namespace )"
      << ns << R"(
)";
  return out.str();
}

} // namespace numsim_matlaw
