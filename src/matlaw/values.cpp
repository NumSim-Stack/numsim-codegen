// The numbers of a law, judged on its TensCAS trees.
#include "values.h"

#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <new>
#include <random>
#include <ranges>
#include <type_traits>
#include <unordered_map>

namespace numsim::codegen::matlaw::detail {

namespace {

// Values of F at which a divisor that depends on F is probed. Their entries
// are multiples of 3 of moderate size, so that traces, the linear projections
// and products of a few factors are computed exactly: an expression that is
// zero whatever F is comes out as exactly 0. As many again have entries -3, 0
// and 3: there a large term cannot swallow a small one, as a high power of
// det(F) can at the larger values, where a - b + b comes out as 0.
constexpr std::size_t probes = 5;

// The value of a scalar or a tensor; a tensor as its components.
using numbers = std::vector<double>;

bool finite(numbers const &n) {
  return std::ranges::all_of(n, [](double x) { return std::isfinite(x); });
}

std::string number_text(double x) {
  if (std::isnan(x)) return "not a number";
  if (std::isinf(x)) return x > 0 ? "infinite" : "negatively infinite";
  return std::format("{}", x);
}

} // namespace

struct value_check::walker {
  // Points at which an expression is evaluated, one bit each.
  using point_set = std::uint32_t;

  struct info {
    bool input = false;      // depends on F
    bool parameters = false; // depends on a parameter
    // Where an inverse inside meets a singular tensor: the value is not a
    // finite number there, and the subtree is not evaluated.
    point_set singular = 0;
  };

  // One set of values for F and the parameters.
  struct point {
    std::shared_ptr<tenscas::tensor_data_base<double>> f;
    std::vector<double> parameters;
  };

  // m_points: the defaults of the parameters without F; F at the probes with
  // random values of the parameters; F at the probes with their defaults.
  static constexpr point_set defaults = 1U;
  static constexpr point_set random_probes = ((1U << 2 * probes) - 1U) << 1;
  static constexpr point_set default_probes = random_probes << 2 * probes;

  walker(std::vector<std::pair<scalar_h, double>> p, tensor_h f)
      : m_parameters(std::move(p)), m_input(std::move(f)) {
    point at_defaults;
    for (auto const &entry : m_parameters)
      at_defaults.parameters.push_back(entry.second);
    m_points.push_back(at_defaults);
    std::mt19937 gen(20261209U); // fixed: the same law gets the same verdict
    std::uniform_int_distribution<int> entry(-20, 20), small(-1, 1),
        positive(1, 9);
    std::vector<point> with_defaults;
    for (std::size_t k = 0; k < 2 * probes; ++k) {
      point at;
      auto data = std::make_shared<tenscas::tensor_data<double, 3, 2>>();
      for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
          data->data()(i, j) = k < probes ? 3.0 * entry(gen) : 3.0 * small(gen);
      at.f = std::move(data);
      for (std::size_t i = 0; i < m_parameters.size(); ++i)
        at.parameters.push_back(positive(gen));
      with_defaults.push_back({at.f, at_defaults.parameters});
      m_points.push_back(std::move(at));
    }
    m_points.insert(m_points.end(), with_defaults.begin(), with_defaults.end());
  }

  // ─── Evaluation ────────────────────────────────────────────────

  template <class Evaluator> void bind(Evaluator &ev, point const &at) {
    for (std::size_t i = 0; i < m_parameters.size(); ++i) {
      if constexpr (requires { ev.set_scalar(m_parameters[i].first, 0.0); })
        ev.set_scalar(m_parameters[i].first, at.parameters[i]);
      else
        ev.set(m_parameters[i].first, at.parameters[i]);
    }
    if (at.f && m_input.is_valid()) {
      if constexpr (!std::is_same_v<Evaluator, tenscas::scalar_evaluator<double>>)
        ev.set(m_input, at.f);
    }
  }

  numbers evaluate(scalar_h const &e, point const &at) {
    tenscas::scalar_evaluator<double> ev;
    bind(ev, at);
    return {ev.apply(e)};
  }
  numbers evaluate(t2s_h const &e, point const &at) {
    tenscas::tensor_to_scalar_evaluator<double> ev;
    bind(ev, at);
    return {ev.apply(e)};
  }
  numbers evaluate(tensor_h const &e, point const &at) {
    tenscas::tensor_evaluator<double> ev;
    bind(ev, at);
    auto const data = ev.apply(e);
    if (!data) return {std::nan("")};
    std::size_t size = 1;
    for (std::size_t r = 0; r < data->rank(); ++r) size *= data->dim();
    return numbers(data->raw_data(), data->raw_data() + size);
  }

  // The value of `e` at point `k`; not a number where it meets a singular
  // tensor to invert, which is never inverted.
  template <class Holder>
  numbers evaluate(Holder const &e, std::size_t k, point_set singular) {
    if ((singular >> k & 1U) != 0) return {std::nan("")};
    return evaluate(e, m_points[k]);
  }
  template <class Holder> numbers evaluate(Holder const &e, std::size_t k) {
    auto const it = m_seen.find(&e.get());
    return evaluate(e, k, it == m_seen.end() ? 0 : it->second.what.singular);
  }

  // The points of `among` that can hold F: all but the defaults when `e`
  // depends on F.
  static point_set reachable(info const &e, point_set among) {
    return e.input ? among & ~defaults : among;
  }

  // Exactly zero at every one of `among` at which it is evaluated, and at one
  // at least: where it meets a singular tensor to invert it is not.
  template <class Holder> bool zero_at(Holder const &e, point_set among) {
    if (auto const it = m_seen.find(&e.get()); it != m_seen.end())
      among &= ~it->second.what.singular;
    if (among == 0) return false;
    for (std::size_t k = 0; k < m_points.size(); ++k) {
      if ((among >> k & 1U) == 0) continue;
      auto const v = evaluate(e, k);
      if (v.size() != 1 || v[0] != 0.0) return false;
    }
    return true;
  }

  // The points of `among` at which the 3x3 tensor `e` is singular.
  point_set singular_at(tensor_h const &e, point_set among) {
    point_set found = 0;
    for (std::size_t k = 0; k < m_points.size(); ++k) {
      if ((among >> k & 1U) == 0) continue;
      auto const m = evaluate(e, k);
      if (m.size() != 9) continue;
      double const det = m[0] * (m[4] * m[8] - m[5] * m[7]) -
                         m[1] * (m[3] * m[8] - m[5] * m[6]) +
                         m[2] * (m[3] * m[7] - m[4] * m[6]);
      if (det == 0.0) found |= point_set{1} << k;
    }
    return found;
  }

  // ─── The walk ──────────────────────────────────────────────────

  template <class Holder> info walk(Holder const &e) {
    if (!e.is_valid() || m_problem) return {};
    void const *const key = &e.get();
    if (auto const it = m_seen.find(key); it != m_seen.end())
      return it->second.what;
    using expr = std::remove_cvref_t<decltype(e.get())>;
    if constexpr (std::is_same_v<expr, tenscas::scalar_expression>) {
      scalar_visitor v(*this, e);
      e.template get<tenscas::scalar_visitable_t>().accept(v);
    } else if constexpr (std::is_same_v<expr, tenscas::tensor_expression>) {
      tensor_visitor v(*this, e);
      e.template get<tenscas::tensor_visitable_t>().accept(v);
    } else {
      t2s_visitor v(*this, e);
      e.template get<tenscas::tensor_to_scalar_visitable_t>().accept(v);
    }
    info const result = m_last;
    // A walk cut short by a problem has not seen all of the node.
    if (!m_problem) m_seen.emplace(key, seen{result, e});
    return result;
  }

  template <class Node, class Holder>
  void visit(Node const &v, Holder const &self) {
    info here;
    auto const add = [&](auto const &child) {
      auto const i = walk(child);
      here.input = here.input || i.input;
      here.parameters = here.parameters || i.parameters;
      here.singular |= i.singular;
    };
    if constexpr (std::is_same_v<Node, tenscas::scalar>) {
      here.parameters = true;
    } else if constexpr (std::is_same_v<Node, tenscas::tensor>) {
      here.input = true;
    } else {
      if constexpr (requires { v.symbol_map(); }) {
        add(v.coeff());
        for (auto const &child : v.symbol_map() | std::views::values)
          add(child);
      }
      if constexpr (std::is_same_v<Node, tenscas::tensor_mul> ||
                    std::is_same_v<Node, tenscas::simple_outer_product>) {
        for (auto const &child : v.data()) add(child);
      }
      if constexpr (requires { v.expr(); }) add(v.expr());
      if constexpr (requires {
                      v.expr_lhs();
                      v.expr_rhs();
                    }) {
        add(v.expr_lhs());
        add(v.expr_rhs());
      }
      if constexpr (requires { v.expr_cond(); }) {
        add(v.expr_cond());
        add(v.expr_then());
        add(v.expr_else());
      }
      if (!m_problem) here.singular |= inverted_singular(v, here);
    }
    if (!m_problem) judge(v, self, here);
    m_last = here;
  }

  // What a node computes that is not finite, given that its operands are.
  template <class Node, class Holder>
  void judge(Node const &v, Holder const &self, info const &here) {
    if constexpr (std::is_same_v<Node, tenscas::scalar> ||
                  std::is_same_v<Node, tenscas::tensor> ||
                  std::is_same_v<Node, tenscas::scalar_zero> ||
                  std::is_same_v<Node, tenscas::scalar_one> ||
                  std::is_same_v<Node, tenscas::tensor_zero> ||
                  std::is_same_v<Node, tenscas::identity_tensor> ||
                  std::is_same_v<Node, tenscas::tensor_projector> ||
                  std::is_same_v<Node, tenscas::tensor_to_scalar_zero> ||
                  std::is_same_v<Node, tenscas::tensor_to_scalar_one>) {
      return; // a leaf that is finite by construction
    } else {
      if (!here.input && !here.parameters) {
        auto const number = evaluate(self, 0, here.singular);
        if (!finite(number)) m_problem = explain(v, number);
        return;
      }
      if (!here.input) {
        if (!m_default_problem) {
          auto const number = evaluate(self, 0, here.singular);
          if (!finite(number))
            m_default_problem = "with the default values of its parameters, " +
                                explain(v, number).message;
        }
        return;
      }
      probe(v);
    }
  }

  // Where the operand of an inverse, or of a negative power of a tensor, is
  // singular.
  template <class Node>
  point_set inverted_singular(Node const &v, info const &here) {
    if constexpr (std::is_same_v<Node, tenscas::tensor_inv>) {
      return singular_at(v.expr(), reachable(here, m_all));
    } else if constexpr (std::is_same_v<Node, tenscas::tensor_pow>) {
      point_set negative = 0;
      for (std::size_t k = 0; k < m_points.size(); ++k) {
        if ((reachable(here, m_all) >> k & 1U) == 0) continue;
        auto const exponent = evaluate(v.expr_rhs(), k);
        if (exponent.size() == 1 && exponent[0] < 0.0)
          negative |= point_set{1} << k;
      }
      return singular_at(v.expr_lhs(), negative);
    } else {
      return 0;
    }
  }

  // An error when `zero` holds at every probe of F, a warning when it holds
  // at every probe with the parameters at their defaults.
  template <class Zero>
  void refuse_whatever_f(Zero const &zero, std::string_view code,
                         std::string const &message) {
    if (zero(random_probes))
      m_problem = value_problem{code, message};
    else if (!m_default_problem && m_all != (defaults | random_probes) &&
             zero(default_probes))
      m_default_problem = "with the default values of its parameters, " + message;
  }

  // Divisors, logarithms and inverses that depend on F.
  template <class Node> void probe(Node const &v) {
    if constexpr (std::is_same_v<Node, tenscas::tensor_to_scalar_pow>) {
      auto const &exponent = v.expr_rhs();
      auto const e = m_seen.find(&exponent.get());
      if (e == m_seen.end() || e->second.what.input) return;
      auto const number = evaluate(exponent, 0);
      if (number.size() == 1 && number[0] < 0.0)
        refuse_whatever_f(
            [&](point_set among) { return zero_at(v.expr_lhs(), among); },
            "division-by-zero",
            "division by an expression that is zero whatever F is");
    } else if constexpr (std::is_same_v<Node, tenscas::tensor_to_scalar_log>) {
      refuse_whatever_f(
          [&](point_set among) { return zero_at(v.expr(), among); },
          "non-finite-constant",
          "the logarithm of an expression that is zero whatever F is");
    } else if constexpr (std::is_same_v<Node, tenscas::tensor_inv>) {
      refuse_whatever_f(
          [&](point_set among) {
            return singular_at(v.expr(), among) == among;
          },
          "division-by-zero",
          "the inverse of a tensor that is singular whatever F is");
    }
  }

  // Why the value of a node without F is not finite.
  template <class Node>
  value_problem explain(Node const &v, numbers const &result) {
    auto const operand = [&]() -> double {
      if constexpr (requires { v.expr(); }) {
        auto const n = evaluate(v.expr(), 0);
        return n.size() == 1 ? n[0] : std::nan("");
      } else {
        return std::nan("");
      }
    };
    auto const outside = [&](std::string_view function, std::string_view domain) {
      return value_problem{"non-finite-constant",
                           std::format("{}({}) is not a real number: the "
                                       "argument is outside {}",
                                       function, number_text(operand()), domain)};
    };
    using tenscas::scalar_log, tenscas::tensor_to_scalar_log;
    if constexpr (std::is_same_v<Node, tenscas::scalar_log> ||
                  std::is_same_v<Node, tenscas::tensor_to_scalar_log>) {
      if (operand() == 0.0)
        return {"non-finite-constant", "log(0) is not a finite number"};
      return outside("log", "the positive numbers");
    } else if constexpr (std::is_same_v<Node, tenscas::scalar_sqrt> ||
                         std::is_same_v<Node, tenscas::tensor_to_scalar_sqrt>) {
      return outside("sqrt", "the non-negative numbers");
    } else if constexpr (std::is_same_v<Node, tenscas::scalar_asin>) {
      return outside("asin", "[-1, 1]");
    } else if constexpr (std::is_same_v<Node, tenscas::scalar_acos>) {
      return outside("acos", "[-1, 1]");
    } else if constexpr (std::is_same_v<Node, tenscas::scalar_pow> ||
                         std::is_same_v<Node, tenscas::tensor_to_scalar_pow>) {
      auto const base = evaluate(v.expr_lhs(), 0);
      auto const exponent = evaluate(v.expr_rhs(), 0);
      if (base.size() == 1 && exponent.size() == 1) {
        if (base[0] == 0.0 && exponent[0] < 0.0)
          return {"division-by-zero",
                  std::format("division by zero: 0 to the power {}",
                              number_text(exponent[0]))};
        if (base[0] < 0.0 && std::isfinite(exponent[0]) &&
            std::nearbyint(exponent[0]) != exponent[0])
          return {"non-finite-constant",
                  std::format("{} to the power {} is not a real number: a "
                              "negative number has no real non-integer power",
                              number_text(base[0]), number_text(exponent[0]))};
        return {"non-finite-constant",
                std::format("{} to the power {} is {}", number_text(base[0]),
                            number_text(exponent[0]),
                            number_text(result.empty() ? 0.0 : result[0]))};
      }
    } else if constexpr (std::is_same_v<Node, tenscas::scalar_exp> ||
                         std::is_same_v<Node, tenscas::tensor_to_scalar_exp>) {
      return {"non-finite-constant",
              std::format("exp({}) is too large for a double",
                          number_text(operand()))};
    } else if constexpr (std::is_same_v<Node, tenscas::tensor_inv>) {
      return {"division-by-zero", "the inverse of a singular constant tensor"};
    }
    std::string what = "a constant subexpression";
    if (result.size() == 1) what += " is " + number_text(result[0]);
    else what += " has components that are not finite numbers";
    return {"non-finite-constant", what};
  }

  // ─── The visitors: every node of the three domains ────────────

#define NCG_VISIT(T)                                                           \
  void operator()(tenscas::T const &v) override { m_w.visit(v, m_self); }

  struct scalar_visitor final : tenscas::scalar_visitor_const_t {
    scalar_visitor(walker &w, scalar_h const &self) : m_w(w), m_self(self) {}
    NUMSIM_TENSCAS_SCALAR_NODE_LIST(NCG_VISIT, NCG_VISIT)
    walker &m_w;
    scalar_h const &m_self;
  };
  struct tensor_visitor final : tenscas::tensor_visitor_const_t {
    tensor_visitor(walker &w, tensor_h const &self) : m_w(w), m_self(self) {}
    NUMSIM_TENSCAS_TENSOR_NODE_LIST(NCG_VISIT, NCG_VISIT)
    walker &m_w;
    tensor_h const &m_self;
  };
  struct t2s_visitor final : tenscas::tensor_to_scalar_visitor_const_t {
    t2s_visitor(walker &w, t2s_h const &self) : m_w(w), m_self(self) {}
    NUMSIM_TENSCAS_TENSOR_TO_SCALAR_NODE_LIST(NCG_VISIT, NCG_VISIT)
    walker &m_w;
    t2s_h const &m_self;
  };

#undef NCG_VISIT

  std::vector<std::pair<scalar_h, double>> m_parameters;
  tensor_h m_input;
  std::vector<point> m_points;
  // Without parameters the probes at their defaults are the random ones.
  point_set m_all =
      defaults | random_probes | (m_parameters.empty() ? 0U : default_probes);
  // Each node is kept alive while it is known by its address: the tree of a
  // refused expression is freed, and its addresses are taken again.
  struct seen {
    info what;
    value node;
  };
  std::unordered_map<void const *, seen> m_seen;
  info m_last;
  std::optional<value_problem> m_problem;
  std::optional<std::string> m_default_problem;
};

value_check::value_check(std::vector<std::pair<scalar_h, double>> parameters,
                         tensor_h input)
    : m_walker(std::make_unique<walker>(std::move(parameters),
                                        std::move(input))) {}

value_check::~value_check() = default;

std::optional<value_problem> value_check::check(value const &v) {
  auto &w = *m_walker;
  w.m_problem.reset();
  w.m_default_problem.reset();
  std::visit([&](auto const &e) { (void)w.walk(e); }, v);
  return w.m_problem;
}

std::optional<std::string> const &value_check::default_problem() const {
  return m_walker->m_default_problem;
}

std::size_t value_check::nodes() const { return m_walker->m_seen.size(); }

} // namespace numsim::codegen::matlaw::detail
