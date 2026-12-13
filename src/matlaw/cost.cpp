// Estimate of the size of the derivatives of an expression.
#include "cost.h"

#include <array>
#include <optional>
#include <string>

namespace numsim::codegen::matlaw::detail {

namespace {

// u*v: u'v + uv', and u''v + 2u'v' + uv''. The weights are fitted to the
// size of what numsim-cas derives, which shares u'v' with the other terms.
cost product(cost const &a, cost const &b) {
  cost r;
  r.size = a.size + b.size + 1.0;
  r.varies = a.varies || b.varies;
  if (a.varies) {
    r.first += a.first + b.size + 1.0;
    r.second += a.second + b.size + 1.0;
  }
  if (b.varies) {
    r.first += b.first + a.size + 1.0;
    r.second += b.second + a.size + 1.0;
  }
  if (a.varies && b.varies) r.second += a.first + b.first + 1.0;
  return r;
}

// g(u): g'(u) u', and g''(u) u'u' + g'(u) u''. The derivatives of g hold u
// itself, which is generated once; `weight` is what they add to it.
cost composed(cost const &a, double weight) {
  cost r;
  r.size = a.size + 1.0;
  r.varies = a.varies;
  if (a.varies) {
    r.first = a.first + weight + 1.0;
    r.second = a.second + 2.0 * a.first + 2.0 * weight + 2.0;
  }
  return r;
}

cost sum(cost const &a, cost const &b) {
  bool const varies = a.varies || b.varies;
  double const own = varies ? 1.0 : 0.0;
  return {a.size + b.size + 1.0, a.first + b.first + own,
          a.second + b.second + own, varies};
}

// u^e for a constant e: e u^(e-1) u', the chain rule as for a function.
cost power(cost const &base, double exponent) {
  if (exponent == 0.0) return cost{};
  if (exponent == 1.0) return base;
  return composed(base, 1.0);
}

// The text of the tokens [first, last), without the brackets around it.
std::string spelled(std::string_view s, std::vector<token> const &tokens,
                    std::size_t first, std::size_t last) {
  while (last - first >= 2 && is_punct(s, tokens[first], '(') &&
         is_punct(s, tokens[last - 1], ')')) {
    // Only brackets that enclose all of it.
    std::size_t depth = 0;
    bool whole = true;
    for (std::size_t i = first; i + 1 < last && whole; ++i) {
      if (is_punct(s, tokens[i], '(')) ++depth;
      if (is_punct(s, tokens[i], ')')) whole = --depth != 0;
    }
    if (!whole) break;
    ++first;
    --last;
  }
  std::string text;
  for (std::size_t i = first; i < last; ++i) {
    text += spelling(s, tokens[i]);
    text += ' ';
  }
  return text;
}

bool is_linear(std::string_view name) {
  static constexpr std::array<std::string_view, 8> linear{
      "dev", "first_invariant", "skew", "sym", "tr", "trace", "trans", "vol"};
  for (auto const known : linear)
    if (known == name) return true;
  return false;
}

} // namespace

cost estimate_cost(std::string_view s, std::vector<token> const &tokens,
                   syntax_tree const &tree,
                   std::function<cost(std::string_view)> const &name_cost) {
  // Operands come before their operator in `nodes`.
  std::vector<cost> costs(tree.nodes.size());
  // The constant exponent of u^e and pow(u, e).
  auto const constant_exponent = [&](std::size_t i) -> std::optional<double> {
    auto const &n = tree.nodes[i];
    bool const power =
        (n.what == node::kind::binary && n.op == '^') ||
        (n.what == node::kind::call && n.children.size() == 2 &&
         spelling(s, tokens[n.token]) == "pow");
    if (!power) return std::nullopt;
    return tree.nodes[n.children[1]].constant;
  };
  // u^e, also with a negative e: a quotient.
  auto const signed_power = [](cost const &base, double e) {
    return e < 0.0 ? (e == -1.0 ? composed(base, 2.0)
                                : composed(composed(base, 1.0), 2.0))
                   : power(base, e);
  };
  // A chain of * and / as the product of its distinct factors, each to the
  // power it has in the chain: x*x*x costs what x^3 costs.
  auto const product_chain = [&](std::size_t top) {
    std::vector<std::pair<std::string, std::pair<std::size_t, double>>> factors;
    auto const add = [&](std::size_t k, double e) {
      std::string key = spelled(s, tokens, tree.nodes[k].first,
                                tree.nodes[k].last);
      for (auto &f : factors)
        if (f.first == key) {
          f.second.second += e;
          return;
        }
      factors.push_back({std::move(key), {k, e}});
    };
    std::vector<std::pair<std::size_t, double>> open{{top, 1.0}};
    while (!open.empty()) {
      auto const [k, sign] = open.back();
      open.pop_back();
      auto const &n = tree.nodes[k];
      if (n.what == node::kind::binary && (n.op == '*' || n.op == '/')) {
        open.emplace_back(n.children[1], n.op == '/' ? -sign : sign);
        open.emplace_back(n.children[0], sign);
      } else if (auto const e = constant_exponent(k); e && !n.constant) {
        add(n.children[0], sign * *e);
      } else {
        add(k, sign);
      }
    }
    cost all;
    bool first = true;
    for (auto const &[key, f] : factors) {
      if (f.second == 0.0) continue; // x/x
      auto const c = signed_power(costs[f.first], f.second);
      all = first ? c : product(all, c);
      first = false;
    }
    return all;
  };
  for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
    auto const &n = tree.nodes[i];
    auto const child = [&](std::size_t k) -> cost const & {
      return costs[n.children[k]];
    };
    cost &c = costs[i];
    switch (n.what) {
    case node::kind::number:
    case node::kind::index_list:
      break;
    case node::kind::name:
      c = name_cost(spelling(s, tokens[n.token]));
      break;
    case node::kind::negate:
      c = child(0);
      c.size += 1.0;
      break;
    case node::kind::binary:
      if (n.op == '+' || n.op == '-') {
        c = sum(child(0), child(1));
      } else if (n.op == '*' || n.op == '/') {
        c = product_chain(i);
      } else if (auto const e = constant_exponent(i)) {
        c = signed_power(child(0), *e);
      } else {
        // u^v = exp(v log u)
        c = composed(product(child(0), child(1)), 1.0);
      }
      break;
    case node::kind::call: {
      auto const name = spelling(s, tokens[n.token]);
      if (auto const e = constant_exponent(i)) {
        c = signed_power(child(0), *e);
        break;
      }
      cost all; // the arguments together
      all.size = 0.0;
      for (std::size_t k = 0; k < n.children.size(); ++k) {
        all = k == 0 ? child(0)
                     : (name == "inner_product" || name == "dot_product" ||
                                name == "pow"
                            ? product(all, child(k))
                            : sum(all, child(k)));
      }
      if (is_linear(name)) {
        c = all;
        c.size += 1.0;
        // A projection of a tensor is a contraction in each derivative.
        if (c.varies) {
          c.first += 3.0;
          c.second += all.first + 6.0;
        }
      } else if (name == "inner_product" || name == "dot_product") {
        c = all;
      } else {
        // det and inv carry the cofactor, which is larger than the rest, and
        // their second derivatives hold the first one of their argument twice.
        bool const cofactor =
            name == "det" || name == "inv" || name == "third_invariant";
        c = composed(all, cofactor ? 4.0 : 1.0);
        if (cofactor && c.varies) c.second += all.first;
      }
      break;
    }
    }
  }
  return costs.empty() ? cost{} : costs[tree.root];
}

} // namespace numsim::codegen::matlaw::detail
