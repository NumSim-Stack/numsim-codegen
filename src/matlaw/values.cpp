// The numbers of a law, judged on its numsim-cas trees.
#include "values.h"

#include <numsim_cas/scalar/visitors/scalar_evaluator.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#include <array>
#include <cmath>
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
  struct info {
    bool input = false;      // depends on F
    bool parameters = false; // depends on a parameter
  };

  // One set of values for F and the parameters.
  struct point {
    std::shared_ptr<cas::tensor_data_base<double>> f;
    std::vector<double> parameters;
  };

  walker(std::vector<std::pair<scalar_h, double>> p, tensor_h f, bool probe)
      : m_parameters(std::move(p)), m_input(std::move(f)), m_probe(probe) {
    point defaults;
    for (auto const &entry : m_parameters)
      defaults.parameters.push_back(entry.second);
    m_defaults = std::move(defaults);
    if (!m_probe) return;
    std::mt19937 gen(20261209U); // fixed: the same law gets the same verdict
    std::uniform_int_distribution<int> entry(-20, 20), small(-1, 1),
        positive(1, 9);
    for (std::size_t k = 0; k < 2 * probes; ++k) {
      point at;
      auto data = std::make_shared<cas::tensor_data<double, 3, 2>>();
      for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
          data->data()(i, j) = k < probes ? 3.0 * entry(gen) : 3.0 * small(gen);
      at.f = std::move(data);
      for (std::size_t i = 0; i < m_parameters.size(); ++i)
        at.parameters.push_back(positive(gen));
      m_points.push_back(std::move(at));
    }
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
      if constexpr (!std::is_same_v<Evaluator, cas::scalar_evaluator<double>>)
        ev.set(m_input, at.f);
    }
  }

  numbers evaluate(scalar_h const &e, point const &at) {
    cas::scalar_evaluator<double> ev;
    bind(ev, at);
    return {ev.apply(e)};
  }
  numbers evaluate(t2s_h const &e, point const &at) {
    cas::tensor_to_scalar_evaluator<double> ev;
    bind(ev, at);
    return {ev.apply(e)};
  }
  numbers evaluate(tensor_h const &e, point const &at) {
    cas::tensor_evaluator<double> ev;
    bind(ev, at);
    auto const data = ev.apply(e);
    if (!data) return {std::nan("")};
    std::size_t size = 1;
    for (std::size_t r = 0; r < data->rank(); ++r) size *= data->dim();
    return numbers(data->raw_data(), data->raw_data() + size);
  }

  // Exactly zero at every probe of F.
  template <class Holder> bool zero_whatever_f(Holder const &e) {
    for (auto const &at : m_points) {
      auto const v = evaluate(e, at);
      if (v.size() != 1 || v[0] != 0.0) return false;
    }
    return true;
  }

  bool singular_whatever_f(tensor_h const &e) {
    for (auto const &at : m_points) {
      auto const m = evaluate(e, at);
      if (m.size() != 9) return false;
      double const det = m[0] * (m[4] * m[8] - m[5] * m[7]) -
                         m[1] * (m[3] * m[8] - m[5] * m[6]) +
                         m[2] * (m[3] * m[7] - m[4] * m[6]);
      if (det != 0.0) return false;
    }
    return true;
  }

  // ─── The walk ──────────────────────────────────────────────────

  template <class Holder> info walk(Holder const &e) {
    if (!e.is_valid() || m_problem) return {};
    void const *const key = &e.get();
    if (auto const it = m_seen.find(key); it != m_seen.end())
      return it->second.what;
    using expr = std::remove_cvref_t<decltype(e.get())>;
    if constexpr (std::is_same_v<expr, cas::scalar_expression>) {
      scalar_visitor v(*this, e);
      e.template get<cas::scalar_visitable_t>().accept(v);
    } else if constexpr (std::is_same_v<expr, cas::tensor_expression>) {
      tensor_visitor v(*this, e);
      e.template get<cas::tensor_visitable_t>().accept(v);
    } else {
      t2s_visitor v(*this, e);
      e.template get<cas::tensor_to_scalar_visitable_t>().accept(v);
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
    };
    if constexpr (std::is_same_v<Node, cas::scalar>) {
      here.parameters = true;
    } else if constexpr (std::is_same_v<Node, cas::tensor>) {
      here.input = true;
    } else {
      if constexpr (requires { v.symbol_map(); }) {
        add(v.coeff());
        for (auto const &child : v.symbol_map() | std::views::values)
          add(child);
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
    }
    if (!m_problem) judge(v, self, here);
    m_last = here;
  }

  // What a node computes that is not finite, given that its operands are.
  template <class Node, class Holder>
  void judge(Node const &v, Holder const &self, info const &here) {
    if constexpr (std::is_same_v<Node, cas::scalar> ||
                  std::is_same_v<Node, cas::tensor> ||
                  std::is_same_v<Node, cas::scalar_zero> ||
                  std::is_same_v<Node, cas::scalar_one> ||
                  std::is_same_v<Node, cas::tensor_zero> ||
                  std::is_same_v<Node, cas::identity_tensor> ||
                  std::is_same_v<Node, cas::tensor_projector> ||
                  std::is_same_v<Node, cas::tensor_to_scalar_zero> ||
                  std::is_same_v<Node, cas::tensor_to_scalar_one>) {
      return; // a leaf that is finite by construction
    } else {
      if (!here.input && !here.parameters) {
        auto const number = evaluate(self, m_defaults);
        if (!finite(number)) m_problem = explain(v, number);
        return;
      }
      if (!m_probe) return;
      if (!here.input) {
        if (!m_default_problem) {
          auto const number = evaluate(self, m_defaults);
          if (!finite(number))
            m_default_problem = "with the default values of its parameters, " +
                                explain(v, number).message;
        }
        return;
      }
      probe(v);
    }
  }

  // Divisors, logarithms and inverses that depend on F.
  template <class Node> void probe(Node const &v) {
    if constexpr (std::is_same_v<Node, cas::tensor_to_scalar_pow>) {
      auto const &exponent = v.expr_rhs();
      auto const e = m_seen.find(&exponent.get());
      if (e == m_seen.end() || e->second.what.input) return;
      auto const number = evaluate(exponent, m_defaults);
      if (number.size() == 1 && number[0] < 0.0 && zero_whatever_f(v.expr_lhs()))
        m_problem = value_problem{
            "division-by-zero",
            "division by an expression that is zero whatever F is"};
    } else if constexpr (std::is_same_v<Node, cas::tensor_to_scalar_log>) {
      if (zero_whatever_f(v.expr()))
        m_problem = value_problem{
            "non-finite-constant",
            "the logarithm of an expression that is zero whatever F is"};
    } else if constexpr (std::is_same_v<Node, cas::tensor_inv>) {
      if (singular_whatever_f(v.expr()))
        m_problem = value_problem{
            "division-by-zero",
            "the inverse of a tensor that is singular whatever F is"};
    }
  }

  // Why the value of a node without F is not finite.
  template <class Node>
  value_problem explain(Node const &v, numbers const &result) {
    auto const operand = [&]() -> double {
      if constexpr (requires { v.expr(); }) {
        auto const n = evaluate(v.expr(), m_defaults);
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
    using cas::scalar_log, cas::tensor_to_scalar_log;
    if constexpr (std::is_same_v<Node, cas::scalar_log> ||
                  std::is_same_v<Node, cas::tensor_to_scalar_log>) {
      if (operand() == 0.0)
        return {"non-finite-constant", "log(0) is not a finite number"};
      return outside("log", "the positive numbers");
    } else if constexpr (std::is_same_v<Node, cas::scalar_sqrt> ||
                         std::is_same_v<Node, cas::tensor_to_scalar_sqrt>) {
      return outside("sqrt", "the non-negative numbers");
    } else if constexpr (std::is_same_v<Node, cas::scalar_asin>) {
      return outside("asin", "[-1, 1]");
    } else if constexpr (std::is_same_v<Node, cas::scalar_acos>) {
      return outside("acos", "[-1, 1]");
    } else if constexpr (std::is_same_v<Node, cas::scalar_pow> ||
                         std::is_same_v<Node, cas::tensor_to_scalar_pow>) {
      auto const base = evaluate(v.expr_lhs(), m_defaults);
      auto const exponent = evaluate(v.expr_rhs(), m_defaults);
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
    } else if constexpr (std::is_same_v<Node, cas::scalar_exp> ||
                         std::is_same_v<Node, cas::tensor_to_scalar_exp>) {
      return {"non-finite-constant",
              std::format("exp({}) is too large for a double",
                          number_text(operand()))};
    } else if constexpr (std::is_same_v<Node, cas::tensor_inv>) {
      return {"division-by-zero", "the inverse of a singular constant tensor"};
    }
    std::string what = "a constant subexpression";
    if (result.size() == 1) what += " is " + number_text(result[0]);
    else what += " has components that are not finite numbers";
    return {"non-finite-constant", what};
  }

  // ─── The visitors: every node of the three domains ────────────

#define NCG_VISIT(T)                                                           \
  void operator()(cas::T const &v) override { m_w.visit(v, m_self); }

  struct scalar_visitor final : cas::scalar_visitor_const_t {
    scalar_visitor(walker &w, scalar_h const &self) : m_w(w), m_self(self) {}
    NUMSIM_CAS_SCALAR_NODE_LIST(NCG_VISIT, NCG_VISIT)
    walker &m_w;
    scalar_h const &m_self;
  };
  struct tensor_visitor final : cas::tensor_visitor_const_t {
    tensor_visitor(walker &w, tensor_h const &self) : m_w(w), m_self(self) {}
    NUMSIM_CAS_TENSOR_NODE_LIST(NCG_VISIT, NCG_VISIT)
    walker &m_w;
    tensor_h const &m_self;
  };
  struct t2s_visitor final : cas::tensor_to_scalar_visitor_const_t {
    t2s_visitor(walker &w, t2s_h const &self) : m_w(w), m_self(self) {}
    NUMSIM_CAS_TENSOR_TO_SCALAR_NODE_LIST(NCG_VISIT, NCG_VISIT)
    walker &m_w;
    t2s_h const &m_self;
  };

#undef NCG_VISIT

  std::vector<std::pair<scalar_h, double>> m_parameters;
  tensor_h m_input;
  bool m_probe;
  point m_defaults;
  std::vector<point> m_points;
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
                         tensor_h input, bool probe)
    : m_walker(std::make_unique<walker>(std::move(parameters), std::move(input),
                                        probe)) {}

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
