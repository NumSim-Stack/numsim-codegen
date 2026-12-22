#include <numsim_cas/scalar/visitors/scalar_rebuild_visitor.h>
#include <numsim_codegen/physics_ir/integration.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <set>

namespace numsim::codegen::physics_ir {
namespace {
[[noreturn]] void reject(material_instance const &i,
                         std::string const &reason) {
  auto const &src = i.integration.source;
  throw std::invalid_argument((src.empty() ? i.model.name() : src) +
                              " [instance " + i.id + "]: " + reason);
}

// The ordinary validation pass checks names. A foreign same-name tensor
// with another shape can otherwise differentiate to a false zero. Require
// the registered CAS holders, including inside residuals and updates.
void validate_expressions(material_instance const &i) {
  auto const &m = i.model;
  LeafCollector leaves([&](cas::tensor const &t) {
    for (auto const &[name, x] : m.tensor_symbol_map())
      if (name == t.name() && &x.get() == &t)
        return;
    reject(i, "unbound tensor leaf " + t.name());
  });
  auto collect = [&](auto const &v) {
    if (!v.is_valid())
      reject(i, "empty expression");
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
      reject(i, "update shape mismatch for " + state.name);
  }
  for (auto const &name : leaves.scalar_names())
    if (std::ranges::none_of(m.scalar_symbol_map(),
                             [&](auto const &p) { return p.first == name; }))
      reject(i, "undeclared scalar " + name);
}

void validate_inputs(material_instance const &i) {
  auto const &m = i.model;
  if (m.inputs().size() != i.inputs.size())
    reject(i, "incomplete or extraneous input map");
  std::set<std::string> seen;
  for (auto const &s : m.inputs()) {
    auto it = i.inputs.find(s.name);
    if (it == i.inputs.end())
      reject(i, "unbound input " + s.name);
    auto const &d = it->second;
    if (d.name.empty() || d.dim != s.dim || d.rank != s.rank ||
        d.symmetric != s.role.is_symmetric)
      reject(i, "incompatible direction for " + s.name);
    if (s.kind == SymbolDecl::Kind::Tensor) {
      auto const *t =
          &std::ranges::find_if(m.tensor_symbol_map(), [&](auto const &item) {
             return item.first == s.name;
           })->second;
      auto const &space = t->get().space();
      if (!d.dim || !d.rank ||
          (space &&
           (!std::holds_alternative<cas::AnyTraceTag>(space->trace) ||
            !(d.symmetric
                  ? std::holds_alternative<cas::Symmetric>(space->perm)
                  : std::holds_alternative<cas::General>(space->perm)))))
        reject(i, "unsupported tensor space for " + s.name);
    }
    if (!seen.insert(d.name).second)
      reject(i, "ambiguous direction " + d.name);
  }
}

// CAS rebuild walks nested calls too. Explicit switching requires event
// localization, which is outside the smooth scalar method.
struct smooth_rate final : cas::scalar_rebuild_visitor {
  using cas::scalar_rebuild_visitor::operator();
  void stop() {
    throw std::invalid_argument("forward Euler requires a smooth rate");
  }
  void operator()(cas::scalar_if_then_else const &) override { stop(); }
  void operator()(cas::scalar_abs const &) override { stop(); }
  void operator()(cas::scalar_sign const &) override { stop(); }
  void operator()(cas::scalar_max const &) override { stop(); }
  void operator()(cas::scalar_min const &) override { stop(); }
  void operator()(cas::scalar_eq const &) override { stop(); }
  void operator()(cas::scalar_ne const &) override { stop(); }
  void operator()(cas::scalar_lt const &) override { stop(); }
  void operator()(cas::scalar_gt const &) override { stop(); }
  void operator()(cas::scalar_le const &) override { stop(); }
  void operator()(cas::scalar_ge const &) override { stop(); }
};

// Lower to an ordinary explicit recipe. The existing validation, CSE and
// emission passes then produce the same argument order as the local solve.
ConstitutiveModel forward(material_instance const &i) {
  auto const &m = i.model;
  if (m.state_variables().size() != 1 || !m.update_equations().empty() ||
      !m.tangents().empty())
    reject(i, "forward Euler supports one scalar rate without post-updates or "
              "stress tangents");
  auto const &state = m.state_variables().front();
  auto const &rate = m.evolution_equations().front().rate;
  try {
    (void)smooth_rate{}.apply(rate);
  } catch (std::invalid_argument const &e) {
    reject(i, e.what());
  }
  ConstitutiveModel out(m.name());
  scalar current, previous, dt;
  for (auto const &s : m.symbols()) {
    if (s.kind != SymbolDecl::Kind::Scalar)
      reject(i, "forward Euler requires scalar ports");
    if (s.category == SymbolDecl::Category::StateVariableCurrent) {
      for (auto const &[name, x] : m.scalar_symbol_map())
        if (name == s.name)
          current = x;
    } else if (s.category == SymbolDecl::Category::Parameter) {
      auto x = out.add_parameter(s.name, s.default_value.value(), s.doc);
      if (s.is_time_step)
        dt = x;
    } else {
      auto x = out.add_scalar_input(s.name, s.role);
      if (s.category == SymbolDecl::Category::StateVariableOld)
        previous = x;
    }
  }
  auto next = previous + dt * cas::substitute(rate, current, previous);
  for (auto const &o : m.outputs()) {
    auto y = std::get_if<scalar>(&o.expr);
    if (!y)
      reject(i, "forward Euler requires scalar outputs");
    out.add_output(o.name, cas::substitute(*y, current, next), o.role);
  }
  out.add_output(state.name, next);
  out.validate();
  return out;
}

void append(std::string &key, std::string_view s) {
  key += std::to_string(s.size()) + ":";
  key += s;
}
} // namespace

resolved_integration resolve_integration(material_instance const &i) {
  auto const &m = i.model;
  auto const &o = i.integration;
  if (i.id.empty())
    reject(i, "missing binding ID");
  if (!m.state_variables().empty() && i.history.empty())
    reject(i, "missing committed history");
  if (o.reduction != "none")
    reject(i, "unsupported local reduction " + o.reduction);
  if (o.constraint != "none")
    reject(i, "unsupported local constraint " + o.constraint);
  bool rates = !m.evolution_equations().empty();
  bool discrete = !m.residual_equations().empty();
  if (rates && discrete)
    reject(i, "mixed rate and discrete solves are unavailable");
  if (m.state_variables().size() != m.evolution_equations().size() +
                                        m.residual_equations().size() +
                                        m.update_equations().size())
    reject(i, "every state needs a rate, residual or update");
  std::string method = rates                           ? "backward-euler"
                       : discrete                      ? "discrete-residual"
                       : !m.update_equations().empty() ? "explicit-update"
                                                       : "stateless";
  if (rates && o.scheme == "forward-euler")
    method = o.scheme;
  if (!o.scheme.empty() && o.scheme != method)
    reject(i, "incompatible local scheme " + o.scheme + " for " + method);
  if (rates && std::ranges::none_of(
                   m.symbols(), [](auto const &s) { return s.is_time_step; }))
    reject(i, "rate requires the registered time step dt");
  if (o.solver && method != "backward-euler")
    reject(i, "Newton options require backward Euler");
  validate_expressions(i);
  m.validate();
  validate_inputs(i);
  std::vector<std::string> required_history;
  std::map<std::string, double> parameters;
  std::optional<NewtonOptions> solver;
  for (auto const &sv : m.state_variables())
    required_history.push_back(m.symbols()[sv.old_symbol_idx].name);
  for (auto const &p : m.parameters())
    if (!p.is_time_step)
      parameters.emplace(p.name, p.default_value.value());
  for (auto const &[name, v] : i.parameters) {
    if (!parameters.contains(name))
      reject(i, "unknown parameter " + name);
    parameters.at(name) = v;
  }
  for (auto const &[name, v] : parameters)
    if (!std::isfinite(v))
      reject(i, "nonfinite parameter " + name);
  if (method == "backward-euler") {
    auto opts = o.solver.value_or(m.newton_options());
    if (!std::isfinite(opts.tol) || opts.tol <= 0 || opts.max_iter <= 0 ||
        opts.max_iter == std::numeric_limits<int>::max() ||
        (opts.on_failure != NewtonOptions::OnFailure::NaN &&
         opts.on_failure != NewtonOptions::OnFailure::Throw))
      reject(
          i,
          "invalid local Newton tolerance, iteration limit or failure policy");
    solver = opts;
  }
  auto model = method == "forward-euler" ? forward(i) : m;
  if (solver)
    model.enable_local_newton(*solver);
  return {i,      std::move(method),     std::move(required_history),
          solver, std::move(parameters), std::move(model)};
}

resolved_integration::resolved_integration(material_instance const &i,
                                           std::string method,
                                           std::vector<std::string> required,
                                           std::optional<NewtonOptions> options,
                                           std::map<std::string, double> values,
                                           ConstitutiveModel lowered)
    : instance(i.id), history(i.history), scheme(std::move(method)),
      required_history(std::move(required)), solver(options),
      reduction(i.integration.reduction), constraint(i.integration.constraint),
      parameters(std::move(values)), inputs(i.inputs),
      model(std::move(lowered)) {}

std::string resolved_integration::emit_compute_function() const {
  if (!model.update_equations().empty() || !model.residual_equations().empty())
    throw std::invalid_argument(instance +
                                ": self-contained emission cannot lower "
                                "discrete residuals or post-updates");
  return model.emit_compute_function();
}

ConstitutiveModel const &resolved_integration::passthrough_model() const & {
  if (scheme == "forward-euler" || scheme == "backward-euler")
    throw std::invalid_argument(
        instance + ": rate bindings require the plan-aware compute function");
  return model;
}

std::string resolved_integration::canonical_plan() const {
  std::string key = "local-v1/";
  for (auto const *s : {&instance, &history, &scheme, &reduction, &constraint})
    append(key, *s);
  append(key, std::to_string(required_history.size()));
  for (auto const &name : required_history)
    append(key, name);
  append(key, solver ? std::format("{} {} {}", solver->tol, solver->max_iter,
                                   solver->on_failure ==
                                           NewtonOptions::OnFailure::Throw
                                       ? "throw"
                                       : "nan")
                     : "none");
  append(key, std::to_string(inputs.size()));
  for (auto const &[name, d] : inputs) {
    append(key, name);
    append(key, d.name);
    append(key, std::format("{} {} {}", d.dim, d.rank, d.symmetric));
  }
  for (auto const &[name, value] : parameters) {
    append(key, name);
    append(key, std::format("{}", value));
  }
  return key;
}

std::string
resolved_integration::kernel_key(std::string_view source_revision,
                                 std::string_view target_revision) const {
  if (source_revision.empty() || target_revision.empty())
    throw std::invalid_argument("kernel key needs source and target revisions");
  std::string key;
  append(key, source_revision);
  append(key, target_revision);
  append(key, canonical_plan());
  return key;
}
} // namespace numsim::codegen::physics_ir
