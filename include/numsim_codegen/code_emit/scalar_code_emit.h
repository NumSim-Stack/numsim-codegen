#ifndef NUMSIM_CODEGEN_SCALAR_CODE_EMIT_H
#define NUMSIM_CODEGEN_SCALAR_CODE_EMIT_H

#include <numsim_codegen/code_emit/codegen_context.h>

#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_visitor_typedef.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <format>
#include <ranges>
#include <sstream>
#include <string>
#include <variant>

namespace numsim::codegen {

// Codegen visitor for the scalar domain. Walks an expression tree and
// returns a C++ expression string (variable name or literal) for the
// visited node. Side-effect: registers new `auto tN = ...;` statements in
// the shared CodeGenContext for non-trivial subexpressions, with value-
// based CSE (structurally equal subtrees share one temporary).
//
// Uses the void-returning visitor pattern (write to m_result, read after
// accept) because TensCAS's visitor_return template is fixed to return
// expression_holder<Base>, not arbitrary types.
class ScalarCodeEmit final : public tenscas::scalar_visitor_const_t {
public:
  explicit ScalarCodeEmit(CodeGenContext &ctx) : m_ctx(ctx) {}

  // Entry point. Returns the C++ expression that evaluates to the value of
  // the input expression. Reuses temporaries from the CSE table when an
  // equal subtree has been emitted already.
  auto apply(tenscas::expression_holder<tenscas::scalar_expression> const &expr)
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
    expr.template get<tenscas::scalar_visitable_t>().accept(*this);
    m_ctx.remember_value(expr, m_result, m_ctx.variable_reads() == reads);
    return m_result;
  }

  // ─── Leaf nodes ──────────────────────────────────────────────────

  void operator()(tenscas::scalar const &v) override {
    m_ctx.read_variable();
    if (auto *name = m_ctx.find_named(&v)) {
      m_result = *name;
    } else {
      m_result = v.name();
    }
  }

  void operator()(tenscas::scalar_zero const &) override { m_result = "0.0"; }
  void operator()(tenscas::scalar_one const &) override { m_result = "1.0"; }

  void operator()(tenscas::scalar_constant const &v) override {
    // std::format("{}", double) is shortest-round-trip (issue #131): a
    // FINITE emitted literal parses back to the EXACT double. Default
    // ostream precision (6 significant digits) silently truncated constants
    // — parameter defaults were already hardened this way in the targets;
    // this is the general path every embedded constant routes through.
    //
    // Non-finite values have no C++ literal spelling (both the old and new
    // formatting produced invalid text like `inf.0`), and a NaN/inf baked
    // into a recipe is a modelling error — reject loudly at emit time, the
    // same policy the targets apply to non-finite parameter DEFAULTS.
    auto reject_nonfinite = [](double d, char const *what) {
      if (!std::isfinite(d)) {
        throw std::runtime_error(std::format(
            "ScalarCodeEmit: scalar_constant with non-finite {} value ({}) "
            "has no valid C++ literal spelling. Non-finite constants in a "
            "recipe are almost always a construction bug upstream.",
            what, d));
      }
    };
    auto [literal, is_compound] = std::visit(
        [&](auto const &val) -> std::pair<std::string, bool> {
          using V = std::decay_t<decltype(val)>;
          if constexpr (std::is_same_v<V, std::complex<double>>) {
            reject_nonfinite(val.real(), "complex real");
            reject_nonfinite(val.imag(), "complex imaginary");
            return {std::format("std::complex<double>({}, {})", val.real(),
                                val.imag()),
                    true};
          } else {
            if constexpr (std::is_same_v<V, tenscas::rational_t>) {
              // Keep the readable quotient when both literals are exact. For
              // larger operands the quotient would round up to three times.
              constexpr std::int64_t exact_limit = std::int64_t{1} << 53;
              if (val.num >= -exact_limit && val.num <= exact_limit &&
                  val.den <= exact_limit) {
                return {std::format("({}.0 / {}.0)", val.num, val.den), true};
              }
            }
            double const number = [&] {
              if constexpr (std::is_same_v<V, tenscas::rational_t> ||
                            std::is_same_v<V, tenscas::big_exact>)
                return val.to_double();
              else
                return static_cast<double>(val);
            }();
            reject_nonfinite(number, "double");
            auto s = std::format("{}", number);
            if (s.find('.') == std::string::npos &&
                s.find('e') == std::string::npos &&
                s.find('E') == std::string::npos) {
              s += ".0";
            }
            return {s, false};
          }
        },
        v.value().raw());

    // Trivial literals (plain doubles) stay inline — they read naturally
    // and the compiler folds duplicates. Compound forms (rational, complex)
    // benefit from a temporary: if the same constant appears twice, we
    // emit the literal once and reference the temp.
    if (is_compound) {
      m_result = register_temp(literal);
    } else {
      m_result = literal;
    }
  }

  // ─── Unary / function nodes ──────────────────────────────────────

  void operator()(tenscas::scalar_negative const &v) override {
    auto inner = apply(v.expr());
    // If the inner result is a single token (named leaf, temp, or literal)
    // emit `-x` inline without allocating a temporary. If it has structure,
    // wrap and register as a temp. A token with a LEADING '-' (a negative
    // literal, reachable via a directly-constructed scalar_constant — issue
    // #136) must be parenthesised: naive concatenation emits `--5.0`.
    if (is_single_token(inner) && !inner.starts_with('-')) {
      m_result = "-" + inner;
    } else {
      m_result = register_temp("-(" + inner + ")");
    }
  }

  void operator()(tenscas::scalar_sign const &v) override {
    m_result = register_temp("std::copysign(1.0, " + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_abs const &v) override {
    m_result = register_temp("std::abs(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_sqrt const &v) override {
    m_result = register_temp("std::sqrt(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_log const &v) override {
    m_result = register_temp("std::log(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_exp const &v) override {
    m_result = register_temp("std::exp(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_sin const &v) override {
    m_result = register_temp("std::sin(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_cos const &v) override {
    m_result = register_temp("std::cos(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_tan const &v) override {
    m_result = register_temp("std::tan(" + apply(v.expr()) + ")");
  }

  // Required by the scalar visitor interface of the updated CAS dependency.
  void operator()(tenscas::scalar_sinh const &v) override {
    m_result = register_temp("std::sinh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_cosh const &v) override {
    m_result = register_temp("std::cosh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_tanh const &v) override {
    m_result = register_temp("std::tanh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_asin const &v) override {
    m_result = register_temp("std::asin(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_acos const &v) override {
    m_result = register_temp("std::acos(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_atan const &v) override {
    m_result = register_temp("std::atan(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_asinh const &v) override {
    m_result = register_temp("std::asinh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_acosh const &v) override {
    m_result = register_temp("std::acosh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_atanh const &v) override {
    m_result = register_temp("std::atanh(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::scalar_hypot1 const &v) override {
    m_result = register_temp("std::hypot(" + apply(v.expr()) + ", 1.0)");
  }

  // ─── Binary nodes ────────────────────────────────────────────────

  void operator()(tenscas::scalar_pow const &v) override {
    auto lhs = apply(v.expr_lhs());
    auto rhs = apply(v.expr_rhs());
    m_result = register_temp("std::pow(" + lhs + ", " + rhs + ")");
  }

  // ─── N-ary nodes ─────────────────────────────────────────────────

  void operator()(tenscas::scalar_add const &v) override {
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

  void operator()(tenscas::scalar_mul const &v) override {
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

  void operator()(tenscas::scalar_named_expression const &v) override {
    // Inline the body — named-expression is a documentation wrapper.
    m_result = apply(v.expr());
  }

  // ─── Comparisons — emit C++ operator, cast to indicator double ───
  //
  // TensCAS comparison nodes evaluate to 1.0 / 0.0 (per scalar_ne.h);
  // emit `static_cast<double>(lhs OP rhs)` to preserve that semantics.

#define NUMSIM_CODEGEN_SCALAR_CMP(T, OP)                                       \
  void operator()(tenscas::T const &v) override {                                  \
    auto lhs = apply(v.expr_lhs());                                            \
    auto rhs = apply(v.expr_rhs());                                            \
    m_result = register_temp("static_cast<double>(" + wrap_if_compound(lhs) +  \
                             " " #OP " " + wrap_if_compound(rhs) + ")");       \
  }

  NUMSIM_CODEGEN_SCALAR_CMP(scalar_lt, <)
  NUMSIM_CODEGEN_SCALAR_CMP(scalar_gt, >)
  NUMSIM_CODEGEN_SCALAR_CMP(scalar_le, <=)
  NUMSIM_CODEGEN_SCALAR_CMP(scalar_ge, >=)
  NUMSIM_CODEGEN_SCALAR_CMP(scalar_eq, ==)
  NUMSIM_CODEGEN_SCALAR_CMP(scalar_ne, !=)

#undef NUMSIM_CODEGEN_SCALAR_CMP

  // ─── Piecewise nodes ─────────────────────────────────────────────

  void operator()(tenscas::scalar_max const &v) override {
    auto lhs = apply(v.expr_lhs());
    auto rhs = apply(v.expr_rhs());
    m_result = register_temp("std::max(" + lhs + ", " + rhs + ")");
  }

  void operator()(tenscas::scalar_min const &v) override {
    auto lhs = apply(v.expr_lhs());
    auto rhs = apply(v.expr_rhs());
    m_result = register_temp("std::min(" + lhs + ", " + rhs + ")");
  }

  void operator()(tenscas::scalar_if_then_else const &v) override {
    auto cond = apply(v.expr_cond());
    auto then_branch = apply(v.expr_then());
    auto else_branch = apply(v.expr_else());
    m_result = register_temp("(" + wrap_if_compound(cond) + " != 0.0 ? " +
                             wrap_if_compound(then_branch) + " : " +
                             wrap_if_compound(else_branch) + ")");
  }

private:
  auto register_temp(std::string rhs) -> std::string {
    return m_ctx.emit_temporary(std::move(rhs));
  }

  // A "single token" is a named leaf (no spaces, no parens) — safe to use
  // unparenthesised as a sub-expression. Anything else has internal
  // structure and needs parens to maintain precedence.
  static auto is_single_token(std::string const &s) -> bool {
    return s.find(' ') == std::string::npos &&
           s.find('(') == std::string::npos;
  }

  // Wrap a sub-expression in parens iff it has internal operators. Keeps
  // generated code readable: `t1 + t2 + t3` rather than `(t1) + (t2) + (t3)`.
  static auto wrap_if_compound(std::string const &s) -> std::string {
    return is_single_token(s) ? s : "(" + s + ")";
  }

  CodeGenContext &m_ctx;
  std::string m_result;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_SCALAR_CODE_EMIT_H
