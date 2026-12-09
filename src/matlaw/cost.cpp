// Estimate of the size of the derivatives of an expression.
#include "cost.h"

#include <array>

namespace numsim::codegen::matlaw::detail {

namespace {

// u*v: u'v + uv', and u''v + 2u'v' + uv''.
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
  if (a.varies && b.varies) r.second += 2.0 * (a.first + b.first + 1.0);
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
      } else if (n.op == '*') {
        c = product(child(0), child(1));
      } else if (n.op == '/') {
        c = product(child(0), composed(child(1), 2.0));
      } else {
        // u^v = exp(v log u)
        c = composed(product(child(0), child(1)), 1.0);
      }
      break;
    case node::kind::call: {
      auto const name = spelling(s, tokens[n.token]);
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
      } else if (name == "inner_product" || name == "dot_product") {
        c = all;
      } else {
        // det and inv carry the cofactor, which is larger than the rest.
        bool const cofactor =
            name == "det" || name == "inv" || name == "third_invariant";
        c = composed(all, cofactor ? 3.0 : 1.0);
      }
      break;
    }
    }
  }
  return costs.empty() ? cost{} : costs[tree.root];
}

} // namespace numsim::codegen::matlaw::detail
