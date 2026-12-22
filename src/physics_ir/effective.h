#ifndef NUMSIM_CODEGEN_PHYSICS_IR_EFFECTIVE_H
#define NUMSIM_CODEGEN_PHYSICS_IR_EFFECTIVE_H

#include "partial.h"
#include <numsim_codegen/recipe.h>

#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace numsim::codegen::physics_ir {
namespace effective_detail {

struct leaf_names {
  std::set<std::string> scalar, tensor;
};

inline auto leaves(expression const &expr) -> leaf_names {
  LeafCollector result;
  std::visit(
      [&](auto const &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, scalar>)
          result.collect_scalar(value);
        else if constexpr (std::is_same_v<T, tensor>)
          result.collect_tensor(value);
        else
          result.collect_t2s(value);
      },
      expr);
  return {result.scalar_names(), result.tensor_names()};
}

inline auto state_symbol(ConstitutiveModel const &model,
                         std::size_t idx) -> expression {
  auto const &state = model.state_variables()[idx];
  auto const &name = model.symbols()[state.current_symbol_idx].name;
  if (state.kind == SymbolDecl::Kind::Scalar) {
    for (auto const &[nm, value] : model.scalar_symbol_map())
      if (nm == name)
        return value;
  } else {
    for (auto const &[nm, value] : model.tensor_symbol_map())
      if (nm == name)
        return value;
  }
  throw std::runtime_error("effective derivative: cannot resolve state '" +
                           name + "'");
}

inline auto substitute(expression const &expr, expression const &from,
                       expression const &to) -> expression {
  return std::visit(
      [](auto const &value, auto const &old,
         auto const &replacement) -> expression {
        using V = std::decay_t<decltype(value)>;
        using O = std::decay_t<decltype(old)>;
        using R = std::decay_t<decltype(replacement)>;
        if constexpr (std::is_same_v<O, R> &&
                      requires { cas::substitute(value, old, replacement); }) {
          return cas::substitute(value, old, replacement);
        } else if constexpr (std::is_same_v<V, scalar> &&
                             std::is_same_v<O, tensor>) {
          // Scalar-domain nodes cannot contain tensor leaves.
          return value;
        } else {
          throw std::runtime_error(
              "effective derivative: unsupported state substitution");
        }
      },
      expr, from, to);
}

inline auto negate(expression const &expr) -> expression {
  return std::visit([](auto const &value) -> expression { return -value; },
                    expr);
}

inline auto add(expression const &lhs, expression const &rhs) -> expression {
  if (proven_zero(lhs))
    return rhs;
  if (proven_zero(rhs))
    return lhs;
  return std::visit(
      [](auto const &a, auto const &b) -> expression {
        using A = std::decay_t<decltype(a)>;
        using B = std::decay_t<decltype(b)>;
        if constexpr (std::is_same_v<A, tensor> == std::is_same_v<B, tensor>)
          return a + b;
        else
          throw std::runtime_error(
              "effective derivative: incompatible derivative sum");
      },
      lhs, rhs);
}

// The intermediate state is scalar: tensor/tensor multiplication therefore
// means an outer product with output axes preceding input axes.
inline auto chain(expression const &lhs, expression const &rhs) -> expression {
  return std::visit(
      [](auto const &a, auto const &b) -> expression {
        using A = std::decay_t<decltype(a)>;
        using B = std::decay_t<decltype(b)>;
        if constexpr (std::is_same_v<A, tensor> && std::is_same_v<B, tensor>)
          return cas::otimes(a, b);
        else if constexpr (requires { a *b; })
          return a * b;
        else
          throw std::runtime_error(
              "effective derivative: unsupported chain product");
      },
      lhs, rhs);
}

inline auto divide(expression const &lhs, expression const &rhs) -> expression {
  if (proven_zero(rhs))
    throw std::runtime_error("effective derivative: singular local Jacobian");
  return std::visit(
      [](auto const &a, auto const &b) -> expression {
        using B = std::decay_t<decltype(b)>;
        if constexpr (!std::is_same_v<B, tensor> && requires { a / b; })
          return a / b;
        else
          throw std::runtime_error(
              "effective derivative: unsupported local Jacobian division");
      },
      lhs, rhs);
}

} // namespace effective_detail

// Differentiate the converged discrete update at fixed committed history.
// EvolutionEquation means backward Euler here; a caller resolving another
// scheme must first replace the rate by its discrete residual or explicit
// UpdateEquation. Scalar local solves are supported when independent. Coupled
// systems and cyclic/forward post-updates fail closed. As with implicit
// differentiation generally, the result applies at regular converged roots.
[[nodiscard]] inline auto
effective(ConstitutiveModel const &model, expression const &output,
          expression const &input,
          std::span<std::pair<expression, expression> const> parameters)
    -> expression {
  using namespace effective_detail;
  if (std::holds_alternative<potential>(input))
    throw std::runtime_error(
        "effective derivative: input must be a scalar or tensor symbol");

  struct solve {
    std::size_t state;
    expression residual;
    expression unknown;
  };
  std::vector<solve> solves;
  for (auto const &eq : model.evolution_equations()) {
    auto be = numsim::codegen::detail::build_backward_euler_residual(
        model, eq, "effective derivative");
    solves.push_back({eq.state_variable_idx, be.residual, be.cur_expr});
  }
  for (auto const &eq : model.residual_equations()) {
    auto unknown = state_symbol(model, eq.state_variable_idx);
    if (!std::holds_alternative<scalar>(unknown))
      throw std::runtime_error(
          "effective derivative: tensor local solves are unsupported");
    solves.push_back({eq.state_variable_idx, eq.residual, std::move(unknown)});
  }

  // Check regularity after binding. A coefficient multiplying the local
  // unknown may vanish for just one parameter set.
  for (auto &s : solves)
    for (auto const &[symbol, value] : parameters)
      s.residual = substitute(s.residual, symbol, value);

  // Post-updates execute after the solve and in declaration order. Fully expand
  // each formula using earlier updates before differentiating the output.
  std::vector<std::pair<expression, expression>> updates;
  for (auto const &eq : model.update_equations()) {
    auto formula =
        std::visit([](auto const &v) -> expression { return v; }, eq.update);
    for (auto const &[symbol, value] : updates)
      formula = substitute(formula, symbol, value);
    auto const names = leaves(formula);
    for (auto const &pending : model.update_equations()) {
      auto const &state = model.state_variables()[pending.state_variable_idx];
      auto const &name = model.symbols()[state.current_symbol_idx].name;
      if (names.scalar.contains(name) || names.tensor.contains(name))
        throw std::runtime_error(
            "effective derivative: cyclic or forward post-update reference '" +
            name + "'");
    }
    updates.emplace_back(state_symbol(model, eq.state_variable_idx),
                         std::move(formula));
  }
  auto expanded = output;
  for (auto const &[symbol, value] : updates)
    expanded = substitute(expanded, symbol, value);

  // A residual may only use solved current states, never post-solve current
  // values or an ungoverned current state. The same guard on the expanded
  // output prevents silently holding an unresolved current state fixed.
  auto validate_current = [&](expression const &expr) {
    auto const names = leaves(expr);
    for (std::size_t i = 0; i < model.state_variables().size(); ++i) {
      auto const &state = model.state_variables()[i];
      auto const &name = model.symbols()[state.current_symbol_idx].name;
      if (!names.scalar.contains(name) && !names.tensor.contains(name))
        continue;
      bool solved = false;
      for (auto const &s : solves)
        if (s.state == i)
          solved = true;
      if (!solved)
        throw std::runtime_error(
            "effective derivative: unresolved current state '" + name + "'");
    }
  };
  validate_current(expanded);
  for (auto const &s : solves)
    validate_current(s.residual);

  // Use structural dependencies, including branch conditions, rather than a
  // zero derivative to recognize coupling (a branch derivative can vanish).
  for (std::size_t i = 0; i < solves.size(); ++i) {
    auto const names = leaves(solves[i].residual);
    for (std::size_t j = 0; j < solves.size(); ++j) {
      if (i == j)
        continue;
      auto const &state = model.state_variables()[solves[j].state];
      auto const &name = model.symbols()[state.current_symbol_idx].name;
      if (names.scalar.contains(name))
        throw std::runtime_error(
            "effective derivative: coupled local solves are unsupported");
    }
  }

  auto result = partial(expanded, input);
  auto const output_names = leaves(expanded);
  for (auto const &s : solves) {
    auto const &state = model.state_variables()[s.state];
    auto const &name = model.symbols()[state.current_symbol_idx].name;
    if (!output_names.scalar.contains(name))
      continue;
    auto jacobian = partial(s.residual, s.unknown);
    if (proven_zero(jacobian))
      throw std::runtime_error(
          "effective derivative: singular local Jacobian for state '" + name +
          "'");
    auto sensitivity = partial(s.residual, input);
    if (proven_zero(sensitivity))
      continue;
    auto output_sensitivity = partial(expanded, s.unknown);
    if (proven_zero(output_sensitivity))
      continue;
    auto state_sensitivity = negate(divide(sensitivity, jacobian));
    result = add(result, chain(output_sensitivity, state_sensitivity));
  }
  return result;
}

} // namespace numsim::codegen::physics_ir
#endif
