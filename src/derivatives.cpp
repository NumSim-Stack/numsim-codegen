#include "physics_ir/effective.h"
#include <numsim_codegen/physics_ir/derivatives.h>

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

// The resolved recipe determines the method. Never infer a different
// integration method from a request, or discretize a residual a second time.
std::string scheme(material_instance const &instance) {
  auto const &m = instance.model;
  if (!m.evolution_equations().empty() && !m.residual_equations().empty())
    reject(instance.id, "mixed rate and discrete solves are unavailable");
  if (!m.evolution_equations().empty())
    return "backward-euler";
  if (!m.residual_equations().empty())
    return "discrete-residual";
  if (!m.update_equations().empty())
    return "explicit-update";
  return "stateless";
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
  std::string method;
  std::map<std::string, std::string> local_inputs;
  std::vector<std::pair<expression, expression>> substitutions, parameters;
};

// The ordinary validation pass checks names. A foreign same-name tensor
// with another shape can otherwise differentiate to a false zero. Require
// the registered CAS holders, including inside residuals and updates.
void validate_expressions(material_instance const &i) {
  auto const &m = i.model;
  LeafCollector leaves([&](cas::tensor const &t) {
    for (auto const &[name, x] : m.tensor_symbol_map())
      if (name == t.name() && &x.get() == &t)
        return;
    reject(i.id, "unbound tensor leaf " + t.name());
  });
  auto collect = [&](auto const &v) {
    if (!v.is_valid())
      reject(i.id, "empty expression");
    using V = std::decay_t<decltype(v)>;
    if constexpr (std::is_same_v<V, scalar>)
      leaves.collect_scalar(v);
    else if constexpr (std::is_same_v<V, tensor>)
      leaves.collect_tensor(v);
    else
      leaves.collect_t2s(v);
  };
  for (auto const &o : m.outputs())
    std::visit(collect, o.expr);
  for (auto const &eq : m.residual_equations())
    collect(eq.residual);
  for (auto const &eq : m.update_equations()) {
    std::visit(collect, eq.update);
    auto const &state = m.state_variables()[eq.state_variable_idx];
    if (auto t = std::get_if<tensor>(&eq.update);
        t && (t->get().dim() != state.dim || t->get().rank() != state.rank))
      reject(i.id, "update shape mismatch for " + state.name);
  }
  for (auto const &name : leaves.scalar_names())
    if (std::ranges::none_of(m.scalar_symbol_map(),
                             [&](auto const &p) { return p.first == name; }))
      reject(i.id, "undeclared scalar " + name);
}

binding bind(material_instance const &i, derivative_plan &plan,
             std::map<std::string, input_direction> &directions) {
  auto const &m = i.model;
  m.validate();
  validate_expressions(i);
  if (!m.state_variables().empty() && i.history.empty())
    reject(i.id, "missing history context");
  if (m.inputs().size() != i.inputs.size())
    reject(i.id, "incomplete or extraneous input map");
  binding b{i, scheme(i), {}, {}, {}};
  for (auto const &[name, v] : i.parameters) {
    auto p = std::ranges::find(m.parameters(), name, &SymbolDecl::name);
    if (p == m.parameters().end() || p->is_time_step || !std::isfinite(v))
      reject(i.id, "invalid parameter " + name);
  }
  for (auto const &s : m.symbols()) {
    if (s.name.starts_with("material_ir_"))
      reject(i.id, "reserved binding prefix in " + s.name);
    auto x = leaf(m, s.name);
    if (s.category == category::Input) {
      auto it = i.inputs.find(s.name);
      if (it == i.inputs.end())
        reject(i.id, "unbound input " + s.name);
      auto const &d = it->second;
      if (d.name.empty() || d.dim != s.dim || d.rank != s.rank ||
          d.symmetric != s.role.is_symmetric)
        reject(i.id, "incompatible direction for " + s.name);
      if (auto t = std::get_if<tensor>(&x)) {
        auto const &space = t->get().space();
        if (!d.dim || !d.rank ||
            (space &&
             (!std::holds_alternative<cas::AnyTraceTag>(space->trace) ||
              !(d.symmetric
                    ? std::holds_alternative<cas::Symmetric>(space->perm)
                    : std::holds_alternative<cas::General>(space->perm)))))
          reject(i.id, "unsupported tensor space for " + s.name);
      }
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
      auto it = i.parameters.find(s.name);
      double value =
          it == i.parameters.end() ? s.default_value.value() : it->second;
      if (!std::isfinite(value))
        reject(i.id, "nonfinite parameter " + s.name);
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
    demands.push_back({b, r, o->expr, input->second});
  }
  for (auto const &[b, r, y, name] : demands) {
    auto const &m = b.instance.model;
    auto x = leaf(m, name);
    try {
      auto value = r.kind == derivative_kind::instantaneous
                       ? partial(y, x)
                       : effective(m, y, x, b.parameters);
      for (auto const &[from, to] : b.parameters)
        value = effective_detail::substitute(value, from, to);
      for (auto const &[from, to] : b.substitutions)
        value = effective_detail::substitute(value, from, to);
      plan.blocks.push_back(
          {r, name, b.instance.history, b.method, value, proven_zero(value)});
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
