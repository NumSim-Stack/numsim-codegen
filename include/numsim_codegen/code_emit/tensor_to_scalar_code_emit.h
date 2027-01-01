#ifndef NUMSIM_CODEGEN_T2S_CODE_EMIT_H
#define NUMSIM_CODEGEN_T2S_CODE_EMIT_H

#include <numsim_codegen/code_emit/codegen_context.h>
#include <numsim_codegen/code_emit/scalar_code_emit.h>
#include <numsim_codegen/code_emit/tensor_code_emit.h>

#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_divided_difference.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_eigenvalue.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_if_then_else.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_visitor_typedef.h>

#include <algorithm>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>

namespace numsim::codegen {

// Codegen visitor for the tensor-to-scalar domain. Emits Real-typed C++
// expressions backed by tmech reductions.
//
// Phase A MVP scope: trace, det, dot, norm, the t2s arithmetic combinators
// (add, mul, negative, pow), exp/log/sqrt, scalar_wrapper.
class TensorToScalarCodeEmit final
    : public tenscas::tensor_to_scalar_visitor_const_t {
public:
  TensorToScalarCodeEmit(CodeGenContext &ctx, ScalarCodeEmit &scalar,
                         TensorCodeEmit &tensor)
      : m_ctx(ctx), m_scalar(scalar), m_tensor(tensor) {}

  auto
  apply(tenscas::expression_holder<tenscas::tensor_to_scalar_expression> const &expr)
      -> std::string {
    if (!expr.is_valid()) {
      return "0.0";
    }
    void const *ptr = &expr.get();
    if (auto *name = m_ctx.find_named(ptr)) {
      m_ctx.read_variable();
      return *name;
    }
    if (auto *hit = m_ctx.find_value(expr)) {
      if (!hit->constant) {
        m_ctx.read_variable();
      }
      return hit->text;
    }
    auto const reads = m_ctx.variable_reads();
    expr.template get<tenscas::tensor_to_scalar_visitable_t>().accept(*this);
    m_ctx.remember_value(expr, m_result, m_ctx.variable_reads() == reads);
    return m_result;
  }

  // ─── Leaf nodes ──────────────────────────────────────────────────

  void operator()(tenscas::tensor_to_scalar_zero const &) override {
    m_result = "0.0";
  }

  void operator()(tenscas::tensor_to_scalar_one const &) override {
    m_result = "1.0";
  }

  void operator()(tenscas::tensor_to_scalar_scalar_wrapper const &v) override {
    m_result = m_scalar.apply(v.expr());
  }

  // Piecewise selection. For this node cond/then/else are ALL
  // tensor-to-scalar (scalar-VALUED), so it is an ordinary scalar ternary —
  // the condition is also t2s (compared `!= 0.0`), not a separate scalar.
  //
  // Shares the EAGER-BRANCH limitation of tensor_if_then_else / the scalar
  // ternary: both branches' temporaries are emitted into the flat preamble and
  // always evaluated; the ternary only selects the result.
  void operator()(tenscas::tensor_to_scalar_if_then_else const &v) override {
    auto cond = apply(v.expr_cond());
    auto then_branch = apply(v.expr_then());
    auto else_branch = apply(v.expr_else());
    m_result = register_temp("(" + wrap_if_compound(cond) + " != 0.0 ? " +
                             wrap_if_compound(then_branch) + " : " +
                             wrap_if_compound(else_branch) + ")");
  }

  // ─── Tensor reductions ───────────────────────────────────────────

  void operator()(tenscas::tensor_trace const &v) override {
    auto inner = m_tensor.apply(v.expr());
    m_result = register_temp("tmech::trace(" + inner + ")");
  }

  void operator()(tenscas::tensor_det const &v) override {
    auto inner = m_tensor.apply(v.expr());
    m_result = register_temp("tmech::det(" + inner + ")");
  }

  void operator()(tenscas::tensor_dot const &v) override {
    auto inner = m_tensor.apply(v.expr());
    m_result = register_temp("tmech::dcontract(" + inner + ", " + inner + ")");
  }

  void operator()(tenscas::tensor_norm const &v) override {
    auto inner = m_tensor.apply(v.expr());
    m_result = register_temp("std::sqrt(tmech::dcontract(" + inner + ", " +
                             inner + "))");
  }

  // ─── Spectral scalars (#325/#326) ────────────────────────────────

  // λ_i(A), the i-th eigenvalue in ascending order — reads the shared
  // decomposition of A (one `spectral_decompose(A)` per distinct A).
  void operator()(tenscas::tensor_to_scalar_eigenvalue const &v) override {
    auto const a = m_tensor.apply(v.expr());
    auto const decomp =
        emit_shared_decomposition(m_ctx, a, v.expr().get().dim());
    m_result = register_temp(decomp + ".eigenvalues[" +
                             std::to_string(v.index()) + "]");
  }

  // Confluent divided differences use tmech's shared numerical implementation,
  // including its coincidence convention and scalar derivative limits.
  void operator()(tenscas::tensor_to_scalar_divided_difference const &v) override {
    auto const &idx = v.indices();
    const auto dim = v.expr().get().dim();
    if (idx.empty()) {
      throw std::runtime_error("TensorToScalarCodeEmit: divided difference "
                               "needs at least one eigenvalue index");
    }
    if (std::any_of(idx.begin(), idx.end(),
                    [dim](std::size_t index) { return index >= dim; })) {
      throw std::runtime_error("TensorToScalarCodeEmit: divided difference "
                               "eigenvalue index exceeds tensor dimension");
    }
    auto const a = m_tensor.apply(v.expr());
    auto const decomp = emit_shared_decomposition(m_ctx, a, dim);
    std::string const function =
        "tmech::isotropic_" + std::string(tenscas::name(v.kind())) + "{}";

    // All indices equal (the diagonal terms of a spectral tangent, and every
    // fully-coincident higher-order term) → f^{(order)}(λ)/order! directly,
    // skipping the sort/recursion/tolerance that divided_difference would run
    // on identical values. Same math, same last bit.
    const bool all_equal =
        std::all_of(idx.begin(), idx.end(),
                    [&](std::size_t i) { return i == idx.front(); });
    if (all_equal) {
      const std::string lam =
          decomp + ".eigenvalues[" + std::to_string(idx.front()) + "]";
      m_result =
          register_temp("tmech::confluent_derivative(" + function + ", " + lam +
                        ", " + std::to_string(idx.size() - 1) + ")");
      return;
    }

    std::string pts = "std::array<double, " + std::to_string(idx.size()) + ">{";
    for (std::size_t j = 0; j < idx.size(); ++j) {
      if (j != 0) {
        pts += ", ";
      }
      pts += decomp + ".eigenvalues[" + std::to_string(idx[j]) + "]";
    }
    pts += "}";
    m_result = register_temp("tmech::confluent_divided_difference(" + function +
                             ", " + pts + ")");
  }

  // ─── Algebraic combinators ───────────────────────────────────────

  void operator()(tenscas::tensor_to_scalar_negative const &v) override {
    auto inner = apply(v.expr());
    // Leading-'-' guard: see ScalarCodeEmit::operator()(scalar_negative)
    // (issue #136) — `-` + `-x` would emit an invalid `--x`.
    if (is_single_token(inner) && !inner.starts_with('-')) {
      m_result = "-" + inner;
    } else {
      m_result = register_temp("-(" + inner + ")");
    }
  }

  void operator()(tenscas::tensor_to_scalar_add const &v) override {
    std::ostringstream os;
    bool first = true;
    if (v.coeff().is_valid()) {
      os << wrap_if_compound(apply(v.coeff()));
      first = false;
    }
    for (auto const &child : v.symbol_map() | std::views::values) {
      auto term = apply(child);
      if (!first) {
        os << " + ";
      }
      os << wrap_if_compound(term);
      first = false;
    }
    if (first) {
      m_result = "0.0";
    } else {
      m_result = register_temp(os.str());
    }
  }

  void operator()(tenscas::tensor_to_scalar_mul const &v) override {
    std::ostringstream os;
    bool first = true;
    if (v.coeff().is_valid()) {
      os << wrap_if_compound(apply(v.coeff()));
      first = false;
    }
    for (auto const &child : v.symbol_map() | std::views::values) {
      auto term = apply(child);
      if (!first) {
        os << " * ";
      }
      os << wrap_if_compound(term);
      first = false;
    }
    if (first) {
      m_result = "1.0";
    } else {
      m_result = register_temp(os.str());
    }
  }

  void operator()(tenscas::tensor_to_scalar_pow const &v) override {
    auto lhs = apply(v.expr_lhs());
    auto rhs = apply(v.expr_rhs());
    m_result = register_temp("std::pow(" + lhs + ", " + rhs + ")");
  }

  void operator()(tenscas::tensor_to_scalar_log const &v) override {
    m_result = register_temp("std::log(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_exp const &v) override {
    m_result = register_temp("std::exp(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_sqrt const &v) override {
    m_result = register_temp("std::sqrt(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_asinh const &v) override {
    m_result = register_temp("std::asinh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_acosh const &v) override {
    m_result = register_temp("std::acosh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_atanh const &v) override {
    m_result = register_temp("std::atanh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_sinh const &v) override {
    m_result = register_temp("std::sinh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_cosh const &v) override {
    m_result = register_temp("std::cosh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_tanh const &v) override {
    m_result = register_temp("std::tanh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_to_scalar_hypot1 const &v) override {
    m_result = register_temp("std::hypot(" + apply(v.expr()) + ", 1.0)");
  }

  // Full contraction of two tensors to a scalar, as the TensCAS evaluator
  // computes it: equal sequences are A_ij B_ij, {1,2}/{2,1} is A_ij B_ji.
  void operator()(tenscas::tensor_inner_product_to_scalar const &v) override {
    auto const &lhs_expr = v.expr_lhs().get();
    auto const &rhs_expr = v.expr_rhs().get();
    const std::size_t rank = lhs_expr.rank();
    if (rank != rhs_expr.rank() || lhs_expr.dim() != rhs_expr.dim() ||
        v.indices_lhs().size() != rank || v.indices_rhs().size() != rank ||
        (rank != 1 && rank != 2)) {
      throw std::runtime_error(
          "TensorToScalarCodeEmit: a contraction to a scalar is emitted for "
          "two tensors of the same dimension and of rank 1 or 2 only (got "
          "rank " +
          std::to_string(rank) + " and rank " +
          std::to_string(rhs_expr.rank()) + ")");
    }
    auto lhs = m_tensor.apply(v.expr_lhs());
    auto rhs = m_tensor.apply(v.expr_rhs());
    if (rank == 1) {
      m_result = register_temp("tmech::dot(" + lhs + ", " + rhs + ")");
    } else if (v.indices_lhs() == v.indices_rhs()) {
      m_result = register_temp("tmech::dcontract(" + lhs + ", " + rhs + ")");
    } else {
      m_result = register_temp("tmech::dcontract(" + lhs + ", tmech::trans(" +
                               rhs + "))");
    }
  }

private:
  auto register_temp(std::string rhs) -> std::string {
    return m_ctx.emit_temporary(std::move(rhs));
  }

  static auto is_single_token(std::string const &s) -> bool {
    return s.find(' ') == std::string::npos && s.find('(') == std::string::npos;
  }

  static auto wrap_if_compound(std::string const &s) -> std::string {
    return is_single_token(s) ? s : "(" + s + ")";
  }

  CodeGenContext &m_ctx;
  ScalarCodeEmit &m_scalar;
  TensorCodeEmit &m_tensor;
  std::string m_result;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_T2S_CODE_EMIT_H
