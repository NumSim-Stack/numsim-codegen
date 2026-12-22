#include "inspection.h"
#include "detail.h"
#include "inspection_dag.h"

#include <format>

namespace numsim_matlaw {
namespace {
namespace ir = numsim::codegen::physics_ir;
namespace matlaw = numsim::codegen::matlaw;
using matlaw::detail::json_string;

std::string units(std::optional<ir::dimension> const &dimension) {
  if (!dimension)
    return "null";
  return "[" + join(*dimension, [](int n) { return std::to_string(n); }) + "]";
}

std::string symbols(matlaw::stateful_result const &law) {
  auto result = join(law.sources, [&](auto const &entry) {
    auto const &[id, span] = entry;
    return R"({"name":)" + json_string(id.name) + R"(,"role":)" +
           json_string(id.group) + R"(,"units":)" + units(law.units.at(id)) +
           std::format(R"(,"line":{},"column":{},"end_column":{}}})",
                       span.begin.line, span.begin.column, span.end.column);
  });
  auto const &instance = *law.instance;
  result += R"(,{"name":"dt","role":"time-step","units":[0,0,1,0,0,0,0]})";
  for (auto const &state : instance.model.state_variables()) {
    auto const &old = instance.model.symbols()[state.old_symbol_idx];
    result += R"(,{"name":)" + json_string(old.name) +
              R"(,"role":"committed","state":)" + json_string(state.name) +
              R"(,"units":)" +
              units(law.units.at({instance.id, "state", state.name})) + "}";
  }
  return result;
}

std::string tangent_block(matlaw::stateful_result const &law,
                          ir::derivative_request const &request,
                          inspection_dag &dag) {
  auto const &instance = *law.instance;
  auto const &output = law.units.at({instance.id, "output", request.output});
  auto const &input = law.units.at({instance.id, "input", request.direction});
  std::optional<ir::dimension> dimension;
  if (output && input) {
    dimension = *output;
    for (std::size_t i = 0; i < dimension->size(); ++i)
      (*dimension)[i] -= (*input)[i];
  }
  std::string result = R"({"kind":"effective","output":)" +
                       json_string(request.output) + R"(,"input":)" +
                       json_string(request.direction) + R"(,"units":)" +
                       units(dimension);

  // Keep the remaining blocks inspectable when one valid request cannot
  // be differentiated. Emission still requires the entire request to work.
  try {
    auto derivative =
        ir::plan_derivatives(std::span(&instance, 1), std::span(&request, 1));
    for (auto const &[name, value] : derivative.inputs)
      dag.alias(std::get<ir::scalar>(value), name);
    for (auto const &[id, value] : derivative.state)
      dag.alias(std::get<ir::scalar>(value), id.second);
    auto const &block = derivative.blocks.at(0);
    return result + R"(,"status":)" +
           json_string(block.proven_zero ? "proven-zero" : "available") +
           R"(,"expression":)" +
           std::to_string(dag.add(std::get<ir::scalar>(block.value))) + "}";
  } catch (std::invalid_argument const &e) {
    return result + R"(,"status":"unavailable","expression":null,"reason":)" +
           json_string(e.what()) + "}";
  }
}
} // namespace

std::string
inspection_fields(matlaw::stateful_result const &law,
                  ir::resolved_integration const &plan,
                  std::span<ir::derivative_request const> requests) {
  auto const lowered = plan.inspect_rates();
  inspection_dag dag;
  auto root = [&](ir::scalar const &value) {
    return std::to_string(dag.add(value));
  };
  std::string out =
      R"(,"kind":"stateful-inspection","branch":"smooth-on-domain","tensor_convention":"scalar","held_fixed_history":[)" +
      join(plan.required_history, json_string) + R"(],"symbols":[)" +
      symbols(law) + "]";
  out += R"(,"assumptions":["positive-finite-dt","defined-arithmetic")";
  if (!lowered.systems.empty())
    out += R"(,"converged-implicit-state","nonsingular-local-jacobian")";
  out += "]";
  out +=
      R"(,"systems":[)" +
      join(lowered.systems,
           [&](auto const &system) {
             std::string item =
                 R"({"unknowns":[)" + join(system.unknowns, json_string) + "]";
             item += std::format(R"(,"tolerance":{},"max_iterations":{})",
                                 system.tol, system.max_iter);
             item += R"(,"residuals":[)" + join(system.residuals, root) + "]";
             item += R"(,"jacobian":[)" +
                     join(system.jacobian,
                          [&](auto const &row) {
                            return "[" + join(row, root) + "]";
                          }) +
                     "]}";
             return item;
           }) +
      "]";
  out += R"(,"updates":[)" +
         join(lowered.updates,
              [&](auto const &update) {
                return R"({"state":)" + json_string(update.first) +
                       R"(,"newton":false,"expression":)" +
                       root(update.second) + "}";
              }) +
         "]";
  out += R"(,"tangents":[)" +
         join(requests,
              [&](auto const &request) {
                return tangent_block(law, request, dag);
              }) +
         "]";
  out += R"(,"nodes":)" + dag.json();
  return out;
}
} // namespace numsim_matlaw
