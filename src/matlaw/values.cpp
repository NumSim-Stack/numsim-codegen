// The numbers of a law, judged on its numsim-cas trees.
#include "values.h"

#include <numsim_cas/scalar/visitors/scalar_evaluator.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#include <array>
#include <cmath>
#include <format>
#include <new>
#include <ranges>
#include <type_traits>
#include <unordered_map>

namespace numsim::codegen::matlaw::detail {

namespace {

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
    // An inverse inside meets a singular tensor at the defaults: the value is
    // not a finite number, and the subtree is not evaluated.
    bool singular = false;
  };

  explicit walker(std::vector<std::pair<scalar_h, double>> p)
      : m_parameters(std::move(p)) {}

  // ─── Evaluation, with the parameters at their defaults ────────

  template <class Evaluator> void bind(Evaluator &ev) {
    for (auto const &[symbol, number] : m_parameters) {
      if constexpr (requires { ev.set_scalar(symbol, 0.0); })
        ev.set_scalar(symbol, number);
      else
        ev.set(symbol, number);
    }
  }

  numbers compute(scalar_h const &e) {
    cas::scalar_evaluator<double> ev;
    bind(ev);
    return {ev.apply(e)};
  }
  numbers compute(t2s_h const &e) {
    cas::tensor_to_scalar_evaluator<double> ev;
    bind(ev);
    return {ev.apply(e)};
  }
  numbers compute(tensor_h const &e) {
    cas::tensor_evaluator<double> ev;
    bind(ev);
    auto const data = ev.apply(e);
    if (!data) return {std::nan("")};
    std::size_t size = 1;
    for (std::size_t r = 0; r < data->rank(); ++r) size *= data->dim();
    return numbers(data->raw_data(), data->raw_data() + size);
  }

  // The value of `e`; not a number where it meets a singular tensor to
  // invert, which is never inverted.
  template <class Holder>
  numbers evaluate(Holder const &e, bool singular) {
    if (singular) return {std::nan("")};
    return compute(e);
  }
  template <class Holder> numbers evaluate(Holder const &e) {
    auto const it = m_seen.find(&e.get());
    return evaluate(e, it != m_seen.end() && it->second.what.singular);
  }

  // The 3x3 tensor `e` is singular.
  bool singular(tensor_h const &e) {
    auto const m = evaluate(e);
    if (m.size() != 9) return false;
    double const det = m[0] * (m[4] * m[8] - m[5] * m[7]) -
                       m[1] * (m[3] * m[8] - m[5] * m[6]) +
                       m[2] * (m[3] * m[7] - m[4] * m[6]);
    return det == 0.0;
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
      here.singular = here.singular || i.singular;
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
      if (!m_problem)
        here.singular = here.singular || inverted_singular(v, here);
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
        auto const number = evaluate(self, here.singular);
        if (!finite(number)) m_problem = explain(v, number);
        return;
      }
      if (!here.input) {
        if (!m_default_problem) {
          auto const number = evaluate(self, here.singular);
          if (!finite(number))
            m_default_problem = "with the default values of its parameters, " +
                                explain(v, number).message;
        }
      }
    }
  }

  // The operand of an inverse, or of a negative power of a tensor, that does
  // not depend on F is singular.
  template <class Node> bool inverted_singular(Node const &v, info const &here) {
    if (here.input) return false;
    if constexpr (std::is_same_v<Node, cas::tensor_inv>) {
      return singular(v.expr());
    } else if constexpr (std::is_same_v<Node, cas::tensor_pow>) {
      auto const exponent = evaluate(v.expr_rhs());
      return exponent.size() == 1 && exponent[0] < 0.0 &&
             singular(v.expr_lhs());
    } else {
      return false;
    }
  }

  // Why the value of a node without F is not finite.
  template <class Node>
  value_problem explain(Node const &v, numbers const &result) {
    auto const operand = [&]() -> double {
      if constexpr (requires { v.expr(); }) {
        auto const n = evaluate(v.expr());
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
      auto const base = evaluate(v.expr_lhs());
      auto const exponent = evaluate(v.expr_rhs());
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

value_check::value_check(std::vector<std::pair<scalar_h, double>> parameters)
    : m_walker(std::make_unique<walker>(std::move(parameters))) {}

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

} // namespace numsim::codegen::matlaw::detail
