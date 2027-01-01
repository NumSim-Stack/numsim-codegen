#include "inspection_dag.h"

#include "detail.h"

#include <numsim_tenscas/scalar/scalar_all.h>

#include <cmath>
#include <complex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace numsim_matlaw {
namespace {
namespace tenscas = numsim::tenscas;
using numsim::codegen::matlaw::format_number;
using numsim::codegen::matlaw::detail::json_string;

constexpr std::size_t max_nodes = 65536;
constexpr std::size_t max_depth = 512;

template <class Node>
constexpr auto node_id = tenscas::get_index<Node, tenscas::scalar_expression>::index;

[[noreturn]] void reject_size() {
  throw std::length_error("inspection expression exceeds the DAG size limit");
}

double real_value(tenscas::scalar_number const &value) {
  return std::visit(
      [](auto const &number) -> double {
        using number_type = std::decay_t<decltype(number)>;
        if constexpr (std::is_same_v<number_type, std::complex<double>>) {
          throw std::invalid_argument("inspection requires real constants");
        } else if constexpr (std::is_same_v<number_type, tenscas::rational_t>) {
          // Use the same double conversion as the generated kernel.
          return static_cast<double>(number.num) /
                 static_cast<double>(number.den);
        } else if constexpr (std::is_same_v<number_type, tenscas::big_exact>) {
          return number.to_double();
        } else {
          return static_cast<double>(number);
        }
      },
      value.raw());
}

} // namespace

void inspection_dag::alias(scalar const &leaf, std::string name) {
  if (!leaf.is_valid() || leaf.get().id() != tenscas::scalar::get_id() ||
      name.empty())
    throw std::invalid_argument("inspection alias requires a named symbol");
  auto const &source = leaf.get<tenscas::scalar>().name();
  // A scalar symbol's CAS identity is its name. Rebuilt derivative trees
  // can refer to the same symbol through different holders.
  if (auto existing = m_aliases.find(source); existing != m_aliases.end()) {
    if (existing->second != name)
      throw std::invalid_argument("conflicting inspection alias for " + source);
    return;
  }
  if (source != name && m_seen_symbols.contains(source))
    throw std::invalid_argument("inspection alias registered after use: " +
                                source);
  m_aliases.emplace(source, std::move(name));
}

std::size_t inspection_dag::add(scalar const &expr) {
  auto const start = m_nodes.size();
  try {
    return visit(expr, 0);
  } catch (std::invalid_argument const &) {
    // An unavailable tangent must leave no orphan nodes or memoized IDs.
    m_visited.clear();
    while (m_nodes.size() > start) {
      m_indices.erase(m_nodes.back());
      m_nodes.pop_back();
    }
    throw;
  }
}

std::size_t inspection_dag::visit(scalar const &expr, std::size_t depth) {
  if (!expr.is_valid())
    throw std::invalid_argument("invalid scalar expression in inspection DAG");
  if (depth >= max_depth)
    throw std::length_error(
        "inspection expression exceeds the DAG depth limit");
  std::shared_ptr<tenscas::scalar_expression const> const key = expr.data();
  if (auto found = m_visited.find(key); found != m_visited.end())
    return found->second;
  if (m_visited.size() >= max_nodes)
    reject_size();

  auto const index = decode(expr, depth + 1);
  if (m_visited.size() >= max_nodes)
    reject_size();
  m_visited.emplace(key, index);
  return index;
}

std::size_t inspection_dag::decode(scalar const &expr,
                                   std::size_t child_depth) {
  switch (expr.get().id()) {
  case node_id<tenscas::scalar>:
    return symbol(expr.get<tenscas::scalar>().name());
  case node_id<tenscas::scalar_zero>:
    return constant(0.0);
  case node_id<tenscas::scalar_one>:
    return constant(1.0);
  case node_id<tenscas::scalar_constant>:
    return constant(real_value(expr.get<tenscas::scalar_constant>().value()));
  case node_id<tenscas::scalar_negative>:
    return operation(
        "neg", {visit(expr.get<tenscas::scalar_negative>().expr(), child_depth)});
  case node_id<tenscas::scalar_pow>: {
    auto const &power = expr.get<tenscas::scalar_pow>();
    return operation("pow", {visit(power.expr_lhs(), child_depth),
                             visit(power.expr_rhs(), child_depth)});
  }
  case node_id<tenscas::scalar_add>:
    return nary(expr.get<tenscas::scalar_add>(), child_depth, "add", 0.0);
  case node_id<tenscas::scalar_mul>:
    return nary(expr.get<tenscas::scalar_mul>(), child_depth, "mul", 1.0);
  case node_id<tenscas::scalar_named_expression>:
    return visit(expr.get<tenscas::scalar_named_expression>().expr(), child_depth);
  default:
    throw std::invalid_argument(
        "unsupported scalar operation in inspection DAG");
  }
}

template <class Node>
std::size_t inspection_dag::nary(Node const &node, std::size_t depth,
                                 std::string_view op, double identity) {
  if (node.size() >= max_nodes)
    reject_size();
  std::vector<std::size_t> args;
  args.reserve(node.size() + 1);
  if (node.coeff().is_valid())
    args.push_back(visit(node.coeff(), depth));
  // The pinned CAS stores terms in expression order. Keep the same
  // coefficient-first operand order used by ScalarCodeEmit.
  for (auto const &term : node.symbol_map_values())
    args.push_back(visit(term, depth));
  if (args.empty())
    return constant(identity);
  return operation(op, args);
}

std::size_t inspection_dag::symbol(std::string const &name) {
  m_seen_symbols.insert(name);
  auto const renamed = m_aliases.find(name);
  auto const &label = renamed == m_aliases.end() ? name : renamed->second;
  return intern(R"({"op":"symbol","name":)" + json_string(label) + "}");
}

std::size_t inspection_dag::constant(double value) {
  if (!std::isfinite(value))
    throw std::invalid_argument("non-finite constant in inspection DAG");
  auto number = format_number(value);
  if (number == "-0")
    number += ".0";
  return intern(R"({"op":"constant","value":)" + number + "}");
}

std::size_t inspection_dag::operation(std::string_view op,
                                      std::vector<std::size_t> const &args) {
  auto node = R"({"op":)" + json_string(op) + R"(,"args":[)";
  bool first = true;
  for (auto arg : args) {
    if (!first)
      node += ',';
    node += std::to_string(arg);
    first = false;
  }
  node += "]}";
  return intern(std::move(node));
}

std::size_t inspection_dag::intern(std::string node) {
  if (auto found = m_indices.find(node); found != m_indices.end())
    return found->second;
  auto const index = m_nodes.size();
  if (index >= max_nodes)
    reject_size();
  m_nodes.push_back(std::move(node));
  try {
    m_indices.emplace(m_nodes.back(), index);
  } catch (...) {
    m_nodes.pop_back();
    throw;
  }
  return index;
}

std::string inspection_dag::json() const {
  std::string result = "[";
  bool first = true;
  for (auto const &node : m_nodes) {
    if (!first)
      result += ',';
    result += node;
    first = false;
  }
  result += ']';
  return result;
}

} // namespace numsim_matlaw
