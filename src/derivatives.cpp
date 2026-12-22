#include "physics_ir/effective.h"
#include <numsim_codegen/physics_ir/integration.h>

#include <algorithm>
#include <cmath>
#include <ranges>

namespace numsim::codegen::physics_ir {
namespace {
using category = SymbolDecl::Category;
using key = std::pair<std::string, std::string>;

[[noreturn]] void reject(std::string const &instance,
                         std::string const &reason) {
  throw std::invalid_argument("material instance '" + instance +
                              "': " + reason);
}

expression leaf(ConstitutiveModel const &m, std::string const &name) {
  for (auto const &[n, x] : m.scalar_symbol_map())
    if (n == name)
      return x;
  for (auto const &[n, x] : m.tensor_symbol_map())
    if (n == name)
      return x;
  throw std::logic_error("missing registered CAS leaf " + name);
}

// Length prefixes prevent pairs of arbitrarily named instances/history
// owners from aliasing. Reserve the generated namespace during rebinding.
std::string part(std::string const &s) {
  std::string result = std::to_string(s.size()) + "_";
  constexpr char hex[] = "0123456789abcdef";
  for (auto c : s) {
    auto byte = static_cast<unsigned char>(c);
    result += hex[byte >> 4];
    result += hex[byte & 15];
  }
  return result;
}
expression renamed(expression const &original, std::string const &name) {
  if (auto t = std::get_if<tensor>(&original)) {
    auto x = cas::make_expression<cas::tensor>(name, t->get().dim(),
                                               t->get().rank());
    if (t->get().space())
      x.data()->set_space(*t->get().space());
    return x;
  }
  return cas::make_expression<cas::scalar>(name);
}

struct binding {
  material_instance const &instance;
  resolved_integration resolved;
  std::map<std::string, std::string> local_inputs;
  std::vector<std::pair<expression, expression>> substitutions, parameters;
};

binding bind(material_instance const &i, derivative_plan &plan,
             std::map<std::string, input_direction> &directions) {
  auto const &m = i.model;
  binding b{i, resolve_integration(i), {}, {}, {}};
  for (auto const &s : m.symbols()) {
    if (s.name.starts_with("material_ir_"))
      reject(i.id, "reserved binding prefix in " + s.name);
    auto x = leaf(m, s.name);
    if (s.category == category::Input) {
      auto const &d = i.inputs.at(s.name);
      if (!b.local_inputs.emplace(d.name, s.name).second)
        reject(i.id, "ambiguous direction " + d.name);
      if (directions.emplace(d.name, d).first->second != d)
        reject(i.id, "inconsistent shared direction " + d.name);
      auto &target = plan.inputs
                         .try_emplace(d.name, renamed(x, "material_ir_input_" +
                                                             part(d.name)))
                         .first->second;
      b.substitutions.emplace_back(x, target);
    } else if (s.category == category::Parameter && !s.is_time_step) {
      auto value = b.resolved.parameters.at(s.name);
      b.parameters.emplace_back(
          x, cas::make_expression<cas::scalar_constant>(value));
    } else {
      auto y = renamed(x, "material_ir_state_" + part(i.id) + part(i.history) +
                              part(s.name));
      plan.state.emplace(key{i.id, s.name}, y);
      b.substitutions.emplace_back(x, y);
    }
  }
  return b;
}
} // namespace

derivative_plan plan_derivatives(std::span<material_instance const> instances,
                                 std::span<derivative_request const> requests) {
  derivative_plan plan;
  std::map<std::string, input_direction> directions;
  std::map<std::string, binding> bindings;
  for (auto const &i : instances) {
    if (i.id.empty() || bindings.contains(i.id))
      reject(i.id, "missing or duplicate instance ID");
    bindings.emplace(i.id, bind(i, plan, directions));
  }
  struct demand {
    binding const &bound;
    derivative_request const &request;
    expression output;
    std::string input;
  };
  std::vector<demand> demands;
  for (auto const &r : requests) {
    auto it = bindings.find(r.instance);
    if (it == bindings.end())
      reject(r.instance, "unknown instance");
    auto const &b = it->second;
    auto outputs = b.instance.model.outputs();
    auto o = std::ranges::find(outputs, r.output, &OutputDecl::name);
    if (o == outputs.end())
      reject(r.instance, "unknown output " + r.output);
    auto input = b.local_inputs.find(r.direction);
    if (input == b.local_inputs.end())
      reject(r.instance, "unbound direction " + r.direction);
    if (r.kind != derivative_kind::instantaneous &&
        r.kind != derivative_kind::effective)
      reject(r.instance, "unknown derivative kind");
    // Forward lowering preserves the source outputs in declaration order
    // and appends the updated state. Instantaneous partials always use the
    // source.
    auto const &output =
        r.kind == derivative_kind::effective
            ? b.resolved.model
                  .outputs()[static_cast<std::size_t>(o - outputs.begin())]
            : *o;
    demands.push_back({b, r, output.expr, input->second});
  }
  for (auto const &[b, r, y, name] : demands) {
    auto const &m = b.instance.model;
    auto x = leaf(m, name);
    try {
      auto value = r.kind == derivative_kind::instantaneous
                       ? partial(y, x)
                       : effective(b.resolved.model, y, x, b.parameters);
      for (auto const &[from, to] : b.parameters)
        value = effective_detail::substitute(value, from, to);
      for (auto const &[from, to] : b.substitutions)
        value = effective_detail::substitute(value, from, to);
      plan.blocks.push_back({r, name, b.instance.history, b.resolved.scheme,
                             value, proven_zero(value)});
    } catch (std::bad_alloc const &) {
      throw;
    } catch (std::exception const &e) {
      reject(r.instance,
             r.output + " wrt " + r.direction + " unavailable: " + e.what());
    }
  }
  return plan;
}
} // namespace numsim::codegen::physics_ir
