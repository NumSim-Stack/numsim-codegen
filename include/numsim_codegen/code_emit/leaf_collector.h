#ifndef NUMSIM_CODEGEN_LEAF_COLLECTOR_H
#define NUMSIM_CODEGEN_LEAF_COLLECTOR_H

#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_visitor_typedef.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_if_then_else_scalar.h>
#include <numsim_tenscas/tensor/tensor_if_then_else_t2s.h>
#include <numsim_tenscas/tensor/tensor_visitor_typedef.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_if_then_else.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_visitor_typedef.h>

#include <functional>
#include <ranges>
#include <set>
#include <string>

namespace numsim::codegen {

// Walks an expression DAG and collects the names of all leaf symbol nodes
// (`scalar(name)` and `tensor(name)`). Used by ConstitutiveModel::validate()
// to detect outputs that reference symbols the recipe never declared.
//
// Three sibling visitors share a single output set; cross-domain expressions
// (e.g. tensor containing `trace(eps)` t2s subterm) route through all three
// as needed.
class LeafCollector {
public:
  LeafCollector() = default;
  // Optional validation at each distinct tensor leaf, before name deduplication.
  explicit LeafCollector(std::function<void(tenscas::tensor const &)> check)
      : m_check_tensor(std::move(check)) {}
  void
  collect_scalar(tenscas::expression_holder<tenscas::scalar_expression> const &expr) {
    if (!expr.is_valid() || !m_visited_scalar.insert(&expr.get()).second) {
      return;
    }
    expr.template get<tenscas::scalar_visitable_t>().accept(m_scalar_v);
  }

  void
  collect_tensor(tenscas::expression_holder<tenscas::tensor_expression> const &expr) {
    if (!expr.is_valid() || !m_visited_tensor.insert(&expr.get()).second) {
      return;
    }
    expr.template get<tenscas::tensor_visitable_t>().accept(m_tensor_v);
  }

  void collect_t2s(
      tenscas::expression_holder<tenscas::tensor_to_scalar_expression> const &expr) {
    if (!expr.is_valid() || !m_visited_t2s.insert(&expr.get()).second) {
      return;
    }
    expr.template get<tenscas::tensor_to_scalar_visitable_t>().accept(m_t2s_v);
  }

  [[nodiscard]] auto scalar_names() const -> std::set<std::string> const & {
    return m_scalar_names;
  }

  [[nodiscard]] auto tensor_names() const -> std::set<std::string> const & {
    return m_tensor_names;
  }

private:
  class ScalarV final : public tenscas::scalar_visitor_const_t {
  public:
    explicit ScalarV(LeafCollector &p) : m_p(p) {}
    void operator()(tenscas::scalar const &v) override {
      m_p.m_scalar_names.insert(v.name());
    }
    void operator()(tenscas::scalar_zero const &) override {}
    void operator()(tenscas::scalar_one const &) override {}
    void operator()(tenscas::scalar_constant const &) override {}
    void operator()(tenscas::scalar_add const &v) override {
      if (v.coeff().is_valid())
        m_p.collect_scalar(v.coeff());
      for (auto const &c : v.symbol_map() | std::views::values)
        m_p.collect_scalar(c);
    }
    void operator()(tenscas::scalar_mul const &v) override {
      if (v.coeff().is_valid())
        m_p.collect_scalar(v.coeff());
      for (auto const &c : v.symbol_map() | std::views::values)
        m_p.collect_scalar(c);
    }
    void operator()(tenscas::scalar_pow const &v) override {
      m_p.collect_scalar(v.expr_lhs());
      m_p.collect_scalar(v.expr_rhs());
    }

#define NCG_BINARY_S(T)                                                        \
  void operator()(tenscas::T const &v) override {                                  \
    m_p.collect_scalar(v.expr_lhs());                                          \
    m_p.collect_scalar(v.expr_rhs());                                          \
  }
    NCG_BINARY_S(scalar_lt)
    NCG_BINARY_S(scalar_gt)
    NCG_BINARY_S(scalar_le)
    NCG_BINARY_S(scalar_ge)
    NCG_BINARY_S(scalar_eq)
    NCG_BINARY_S(scalar_ne)
    NCG_BINARY_S(scalar_max)
    NCG_BINARY_S(scalar_min)
#undef NCG_BINARY_S

    void operator()(tenscas::scalar_if_then_else const &v) override {
      m_p.collect_scalar(v.expr_cond());
      m_p.collect_scalar(v.expr_then());
      m_p.collect_scalar(v.expr_else());
    }

#define NCG_UNARY_S(T)                                                         \
  void operator()(tenscas::T const &v) override { m_p.collect_scalar(v.expr()); }
    NCG_UNARY_S(scalar_negative)
    NCG_UNARY_S(scalar_sin)
    NCG_UNARY_S(scalar_cos)
    NCG_UNARY_S(scalar_tan)
    NCG_UNARY_S(scalar_sinh)
    NCG_UNARY_S(scalar_cosh)
    NCG_UNARY_S(scalar_tanh)
    NCG_UNARY_S(scalar_asin)
    NCG_UNARY_S(scalar_acos)
    NCG_UNARY_S(scalar_atan)
    NCG_UNARY_S(scalar_asinh)
    NCG_UNARY_S(scalar_acosh)
    NCG_UNARY_S(scalar_atanh)
    NCG_UNARY_S(scalar_hypot1)
    NCG_UNARY_S(scalar_sqrt)
    NCG_UNARY_S(scalar_log)
    NCG_UNARY_S(scalar_exp)
    NCG_UNARY_S(scalar_sign)
    NCG_UNARY_S(scalar_abs)
    NCG_UNARY_S(scalar_named_expression)
#undef NCG_UNARY_S

  private:
    LeafCollector &m_p;
  };

  class TensorV final : public tenscas::tensor_visitor_const_t {
  public:
    explicit TensorV(LeafCollector &p) : m_p(p) {}
    void operator()(tenscas::tensor const &v) override {
      if (m_p.m_check_tensor) m_p.m_check_tensor(v);
      m_p.m_tensor_names.insert(v.name());
    }
    void operator()(tenscas::tensor_zero const &) override {}
    void operator()(tenscas::identity_tensor const &) override {}
    void operator()(tenscas::levi_civita_tensor const &) override {}
    void operator()(tenscas::tensor_projector const &) override {}
    void operator()(tenscas::tensor_negative const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_add const &v) override {
      if (v.coeff().is_valid())
        m_p.collect_tensor(v.coeff());
      for (auto const &c : v.symbol_map() | std::views::values)
        m_p.collect_tensor(c);
    }
    void operator()(tenscas::tensor_scalar_mul const &v) override {
      m_p.collect_scalar(v.expr_lhs());
      m_p.collect_tensor(v.expr_rhs());
    }
    void operator()(tenscas::tensor_mul const &v) override {
      for (auto const &child : v.data())
        m_p.collect_tensor(child);
    }
    void operator()(tenscas::tensor_pow const &v) override {
      m_p.collect_tensor(v.expr_lhs());
      m_p.collect_scalar(v.expr_rhs());
    }
    void operator()(tenscas::inner_product_wrapper const &v) override {
      m_p.collect_tensor(v.expr_lhs());
      m_p.collect_tensor(v.expr_rhs());
    }
    void operator()(tenscas::permute_indices_wrapper const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::outer_product_wrapper const &v) override {
      m_p.collect_tensor(v.expr_lhs());
      m_p.collect_tensor(v.expr_rhs());
    }
    void operator()(tenscas::simple_outer_product const &v) override {
      for (auto const &child : v.data())
        m_p.collect_tensor(child);
    }
    void operator()(tenscas::tensor_inv const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_with_tensor_mul const &v) override {
      m_p.collect_tensor(v.expr_lhs());
      m_p.collect_t2s(v.expr_rhs());
    }
    void operator()(tenscas::tensor_if_then_else_scalar const &v) override {
      m_p.collect_scalar(v.expr_cond()); // scalar condition
      m_p.collect_tensor(v.expr_then());
      m_p.collect_tensor(v.expr_else());
    }
    void operator()(tenscas::tensor_if_then_else_t2s const &v) override {
      m_p.collect_t2s(v.expr_cond()); // t2s condition (#241)
      m_p.collect_tensor(v.expr_then());
      m_p.collect_tensor(v.expr_else());
    }
    void operator()(tenscas::tensor_cof const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_spectral_guard const &v) override {
      m_p.collect_tensor(v.expr_lhs());
      m_p.collect_tensor(v.expr_rhs());
    }
    // Spectral nodes (#325/#326): the only leaf is the tensor argument.
    void operator()(tenscas::tensor_eigenprojection const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_eigenvector const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_isotropic_function const &v) override {
      m_p.collect_tensor(v.expr());
    }

  private:
    LeafCollector &m_p;
  };

  class T2sV final : public tenscas::tensor_to_scalar_visitor_const_t {
  public:
    explicit T2sV(LeafCollector &p) : m_p(p) {}
    void operator()(tenscas::tensor_to_scalar_zero const &) override {}
    void operator()(tenscas::tensor_to_scalar_one const &) override {}
    void operator()(tenscas::tensor_to_scalar_scalar_wrapper const &v) override {
      m_p.collect_scalar(v.expr());
    }
    void operator()(tenscas::tensor_trace const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_det const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_dot const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_norm const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_negative const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_add const &v) override {
      if (v.coeff().is_valid())
        m_p.collect_t2s(v.coeff());
      for (auto const &c : v.symbol_map() | std::views::values)
        m_p.collect_t2s(c);
    }
    void operator()(tenscas::tensor_to_scalar_mul const &v) override {
      if (v.coeff().is_valid())
        m_p.collect_t2s(v.coeff());
      for (auto const &c : v.symbol_map() | std::views::values)
        m_p.collect_t2s(c);
    }
    void operator()(tenscas::tensor_to_scalar_pow const &v) override {
      m_p.collect_t2s(v.expr_lhs());
      m_p.collect_t2s(v.expr_rhs());
    }
    void operator()(tenscas::tensor_to_scalar_log const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_exp const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_sqrt const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_asinh const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_acosh const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_atanh const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_sinh const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_cosh const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_tanh const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_hypot1 const &v) override {
      m_p.collect_t2s(v.expr());
    }
    void operator()(tenscas::tensor_inner_product_to_scalar const &v) override {
      m_p.collect_tensor(v.expr_lhs());
      m_p.collect_tensor(v.expr_rhs());
    }
    // Spectral scalars (#325/#326): the only leaf is the tensor argument.
    void operator()(tenscas::tensor_to_scalar_eigenvalue const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void
    operator()(tenscas::tensor_to_scalar_divided_difference const &v) override {
      m_p.collect_tensor(v.expr());
    }
    void operator()(tenscas::tensor_to_scalar_if_then_else const &v) override {
      m_p.collect_t2s(v.expr_cond()); // cond is t2s, not scalar
      m_p.collect_t2s(v.expr_then());
      m_p.collect_t2s(v.expr_else());
    }

  private:
    LeafCollector &m_p;
  };

  std::function<void(tenscas::tensor const &)> m_check_tensor;
  std::set<std::string> m_scalar_names;
  std::set<std::string> m_tensor_names;
  std::set<void const *> m_visited_scalar;
  std::set<void const *> m_visited_tensor;
  std::set<void const *> m_visited_t2s;
  ScalarV m_scalar_v{*this};
  TensorV m_tensor_v{*this};
  T2sV m_t2s_v{*this};
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_LEAF_COLLECTOR_H
