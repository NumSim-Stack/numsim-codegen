#ifndef NUMSIM_CODEGEN_TENSOR_CODE_EMIT_H
#define NUMSIM_CODEGEN_TENSOR_CODE_EMIT_H

#include <numsim_codegen/code_emit/codegen_context.h>
#include <numsim_codegen/code_emit/scalar_code_emit.h>
#include <numsim_codegen/code_emit/spectral_decompose_emit.h>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/levi_civita_tensor.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_if_then_else_scalar.h>
#include <numsim_tenscas/tensor/tensor_if_then_else_t2s.h>
#include <numsim_tenscas/tensor/tensor_visitor_typedef.h>
#include <numsim_tenscas/tensor/wrappers/tensor_eigenprojection.h>
#include <numsim_tenscas/tensor/wrappers/tensor_eigenvector.h>
#include <numsim_tenscas/tensor/wrappers/tensor_inv.h>
#include <numsim_tenscas/tensor/wrappers/tensor_isotropic_function.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

#include <array>
#include <format>
#include <functional>
#include <optional>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace numsim::codegen {

// Codegen visitor for the tensor domain. Emits tmech-typed C++ expressions.
//
// Scope (Phase A MVP): covers the nodes required for linear elasticity.
// All other node types throw at codegen time. Subsequent issues fill in
// inner_product, basis_change, outer_product, tensor_inv, etc.
class TensorCodeEmit final : public tenscas::tensor_visitor_const_t {
public:
  // Callback bridging into the tensor_to_scalar emitter. Required because
  // the tensor and t2s visitors form a cycle (t2s emit holds a TensorCodeEmit&
  // for sub-tensor expressions; some tensor nodes — namely
  // `tensor_to_scalar_with_tensor_mul` — embed a t2s subterm). Taking the
  // callback at construction time means a TensorCodeEmit cannot be built
  // without it, so the "callback unset" case is a compile error rather
  // than a runtime throw (M3 in issue #48).
  using T2sApply = std::function<std::string(
      tenscas::expression_holder<tenscas::tensor_to_scalar_expression> const &)>;

  TensorCodeEmit(CodeGenContext &ctx, ScalarCodeEmit &scalar, T2sApply t2s)
      : m_ctx(ctx), m_scalar(scalar), m_t2s_apply(std::move(t2s)) {}

  auto apply(tenscas::expression_holder<tenscas::tensor_expression> const &expr)
      -> std::string {
    if (!expr.is_valid()) {
      throw std::runtime_error(
          "TensorCodeEmit::apply called on invalid expression");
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
    expr.template get<tenscas::tensor_visitable_t>().accept(*this);
    m_ctx.remember_value(expr, m_result, m_ctx.variable_reads() == reads,
                         expr.get().dim(), expr.get().rank());
    return m_result;
  }

  // ─── Leaf nodes ──────────────────────────────────────────────────

  void operator()(tenscas::tensor const &v) override {
    m_ctx.read_variable();
    if (auto *name = m_ctx.find_named(&v)) {
      m_result = *name;
    } else {
      m_result = v.name();
    }
  }

  void operator()(tenscas::tensor_zero const &v) override {
    std::ostringstream os;
    os << "tmech::tensor<double, " << v.dim() << ", " << v.rank() << ">{}";
    m_result = register_temp(os.str());
  }

  void operator()(tenscas::identity_tensor const &v) override {
    if (v.rank() == 2) {
      std::ostringstream os;
      os << "tmech::eye<double, " << v.dim() << ", 2>()";
      m_result = register_temp(os.str());
      return;
    }
    if (v.rank() == 4) {
      std::ostringstream os;
      os << "tmech::otimesu(tmech::eye<double, " << v.dim()
         << ", 2>(), tmech::eye<double, " << v.dim() << ", 2>())";
      m_result = register_temp(os.str());
      return;
    }
    throw std::runtime_error(std::format("TensorCodeEmit: identity_tensor of "
                                         "rank {} not supported in Phase A MVP",
                                         v.rank()));
  }

  void operator()(tenscas::levi_civita_tensor const &v) override {
    // tmech::levi_civita<T, Dim> is a leaf; rank == dim. Supported for
    // dim ∈ {2, 3, 4}, matching TensCAS's construction-time validation.
    std::ostringstream os;
    os << "tmech::levi_civita<double, " << v.dim() << ">{}";
    m_result = register_temp(os.str());
  }

  // ─── Algebraic nodes ─────────────────────────────────────────────

  void operator()(tenscas::tensor_negative const &v) override {
    auto inner = apply(v.expr());
    // Leading-'-' guard: see ScalarCodeEmit::operator()(scalar_negative)
    // (issue #136) — `-` + `-x` would emit an invalid `--x`.
    if (is_single_token(inner) && !inner.starts_with('-')) {
      m_result = "-" + inner;
    } else {
      m_result = register_temp("-(" + inner + ")");
    }
  }

  void operator()(tenscas::tensor_add const &v) override {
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
      // Empty tensor_add — emit a zero tensor of matching dim/rank.
      // The simplifier normally collapses this, but a defensive fallback
      // is cheap and avoids the `auto t0 = ;` trap if a future rewrite
      // produces an empty add.
      std::ostringstream zero;
      zero << "tmech::tensor<double, " << v.dim() << ", " << v.rank() << ">{}";
      m_result = register_temp(zero.str());
    } else {
      m_result = register_temp(os.str());
    }
  }

  void operator()(tenscas::tensor_scalar_mul const &v) override {
    auto lhs = m_scalar.apply(v.expr_lhs());
    auto rhs = apply(v.expr_rhs());
    m_result =
        register_temp(wrap_if_compound(lhs) + " * " + wrap_if_compound(rhs));
  }

  // Piecewise tensor selection with a SCALAR condition. The two branches are
  // tmech expression templates of (generally) different types, so a C++
  // ternary needs a common type — materialise both to a concrete
  // `tmech::tensor<double, dim, rank>` (same dim/rank, asserted equal in the
  // node). The condition goes through the scalar emitter.
  //
  // EAGER-BRANCH limitation (shared with scalar_if_then_else): both branches'
  // sub-expression temporaries are emitted into the flat preamble, so BOTH are
  // always evaluated — the ternary only selects the result. A partial function
  // on the untaken branch (e.g. inv() of a tensor singular only there) still
  // computes and may produce NaN/Inf. Total functions are unaffected. A real
  // fix needs branch bodies lowered into a C++ if/else, not a ternary.
  void operator()(tenscas::tensor_if_then_else_scalar const &v) override {
    auto cond = m_scalar.apply(v.expr_cond());
    emit_if_then_else(cond, v.expr_then(), v.expr_else(), v.dim(), v.rank());
  }

  // Same ternary lowering as the scalar-condition sibling, but the condition
  // is a tensor_to_scalar expression (#241) — emitted via the t2s callback.
  void operator()(tenscas::tensor_if_then_else_t2s const &v) override {
    auto cond = m_t2s_apply(v.expr_cond());
    emit_if_then_else(cond, v.expr_then(), v.expr_else(), v.dim(), v.rank());
  }

  // ─── Phase A stubs — node types not yet implemented ─────────────

#define NUMSIM_CODEGEN_TENSOR_STUB(T)                                          \
  void operator()(tenscas::T const &) override {                                   \
    throw std::runtime_error(                                                  \
        "TensorCodeEmit: codegen for " #T                                      \
        " not yet implemented. See numsim-codegen Phase A roadmap.");          \
  }

  // All Phase 1.1 stubs landed — keep the macro for the next batch.

#undef NUMSIM_CODEGEN_TENSOR_STUB

  // ─── Implemented unary nodes ─────────────────────────────────────

  // Recognised rank-4 projector presets at acts_on_rank=2. The
  // (perm, trace) → kind mapping is the single source of truth for both
  // the standalone materialisation (`tensor_projector` emit) and the
  // applied-form short-circuit in `inner_product_wrapper`. M2 (#48).
  enum class ProjectorKind { Unknown, Sym, Skew, Vol, Dev };

  // Classify the (perm, trace) pair of a cas tensor_space against the
  // four currently-supported projector presets.
  static auto
  classify_projector(tenscas::tensor_space const &sp) noexcept -> ProjectorKind {
    if (std::holds_alternative<tenscas::Symmetric>(sp.perm) &&
        std::holds_alternative<tenscas::AnyTraceTag>(sp.trace))
      return ProjectorKind::Sym;
    if (std::holds_alternative<tenscas::Skew>(sp.perm) &&
        std::holds_alternative<tenscas::AnyTraceTag>(sp.trace))
      return ProjectorKind::Skew;
    if (std::holds_alternative<tenscas::Symmetric>(sp.perm) &&
        std::holds_alternative<tenscas::VolumetricTag>(sp.trace))
      return ProjectorKind::Vol;
    if (std::holds_alternative<tenscas::Symmetric>(sp.perm) &&
        std::holds_alternative<tenscas::DeviatoricTag>(sp.trace))
      return ProjectorKind::Dev;
    return ProjectorKind::Unknown;
  }

  // tensor_projector → rank-4 constant projector built from tmech primitives.
  //
  // Scope: `acts_on_rank == 2` (rank-4 projectors on rank-2 tensors). This is
  // the case used by every Phase-A elasticity/plasticity recipe and matches
  // the only presets currently exposed by TensCAS (P_sym/P_skew/P_vol/
  // P_dev/P_harm).
  //
  // We materialise the projector as a constant tensor rather than emitting
  // `tmech::sym(A)` etc. Reason: the cas IR can hand us a bare
  // `tensor_projector` not adjacent to an inner_product (e.g. as the LHS of
  // an outer product, or as the argument to a differentiation). The
  // applied-form short-circuit (`P_sym : A → sym(A)`) belongs in the
  // `inner_product_wrapper` emit when that lands — same place TensCAS's
  // tensor_evaluator does it (tensor_evaluator.h:110).
  //
  // Component formulas (δ is the Kronecker delta, d = dim):
  //   P_sym_{ijkl}  = ½(δ_ik δ_jl + δ_il δ_jk)  = ½(otimesu(I,I) +
  //   otimesl(I,I)) P_skew_{ijkl} = ½(δ_ik δ_jl − δ_il δ_jk)  = ½(otimesu(I,I)
  //   − otimesl(I,I)) P_vol_{ijkl}  = (1/d) δ_ij δ_kl           = (1/d)
  //   otimes(I,I) P_dev_{ijkl}  = P_sym − P_vol
  void operator()(tenscas::tensor_projector const &v) override {
    const auto r = v.acts_on_rank();
    if (r != 2) {
      throw std::runtime_error(std::format(
          "TensorCodeEmit: tensor_projector with acts_on_rank={} is not yet "
          "supported. Only acts_on_rank=2 (rank-4 projectors on rank-2 "
          "tensors) ships now; higher-rank projector emit lands once we "
          "have a recipe that needs it.",
          r));
    }
    const auto d_str = std::to_string(v.dim());
    const std::string eye = "tmech::eye<double, " + d_str + ", 2>()";
    const std::string ou = "tmech::otimesu(" + eye + ", " + eye + ")";
    const std::string ol = "tmech::otimesl(" + eye + ", " + eye + ")";
    const std::string oo = "tmech::otimes(" + eye + ", " + eye + ")";
    // (1.0 / d) keeps the literal a double; integer d in the denominator
    // would silently floor for non-trivial d.
    const std::string inv_d = "(1.0 / " + d_str + ".0)";

    switch (classify_projector(v.space())) {
    case ProjectorKind::Sym:
      m_result = register_temp("0.5 * (" + ou + " + " + ol + ")");
      return;
    case ProjectorKind::Skew:
      m_result = register_temp("0.5 * (" + ou + " - " + ol + ")");
      return;
    case ProjectorKind::Vol:
      m_result = register_temp(inv_d + " * " + oo);
      return;
    case ProjectorKind::Dev:
      m_result = register_temp("0.5 * (" + ou + " + " + ol + ") - " + inv_d +
                               " * " + oo);
      return;
    case ProjectorKind::Unknown:
      break;
    }
    throw std::runtime_error(
        "TensorCodeEmit: tensor_projector with this (perm, trace) "
        "combination is not yet supported. Supported presets at "
        "acts_on_rank=2: P_sym {Symmetric, AnyTrace}, "
        "P_skew {Skew, AnyTrace}, P_vol {Symmetric, Volumetric}, "
        "P_dev {Symmetric, Deviatoric}.");
  }

  // outer_product_wrapper → tmech::outer_product<sequence<...>, sequence<...>>.
  //
  // TensCAS stores contraction/placement sequences 0-based; tmech's
  // template sequence is 1-based, hence the +1 in `tmech_sequence_str`.
  void operator()(tenscas::outer_product_wrapper const &v) override {
    if (auto o = rank2_outer(v)) {
      m_result = register_temp(emit_rank2_outer(*o));
      return;
    }
    auto lhs = apply(v.expr_lhs());
    auto rhs = apply(v.expr_rhs());
    std::ostringstream os;
    os << "tmech::outer_product<" << tmech_sequence_str(v.indices_lhs()) << ", "
       << tmech_sequence_str(v.indices_rhs()) << ">(" << lhs << ", " << rhs
       << ")";
    m_result = register_temp(os.str());
  }

  // simple_outer_product → chained tmech::outer_product calls.
  //
  // The cas node is n-ary with no per-child index control: indices of the
  // result are children's indices concatenated left-to-right. We accumulate
  // left-to-right with rank-based 1-based sequences `<1..r_acc>` × `<r_acc+1
  // ..r_acc+r_child>`. Inlining the nested calls keeps a single `auto tN =
  // …;` line — the compiler's expression-template machinery sees through it.
  void operator()(tenscas::simple_outer_product const &v) override {
    auto const &children = v.data();
    if (children.empty()) {
      // Defensive fallback — simplifier normally collapses an empty product.
      std::ostringstream zero;
      zero << "tmech::tensor<double, " << v.dim() << ", " << v.rank() << ">{}";
      m_result = register_temp(zero.str());
      return;
    }
    if (children.size() == 1) {
      m_result = apply(children.front());
      return;
    }
    if (auto o = rank2_outer(v)) {
      m_result = register_temp(emit_rank2_outer(*o));
      return;
    }
    std::string acc = apply(children.front());
    std::size_t acc_rank = children.front().get().rank();
    for (std::size_t i = 1; i < children.size(); ++i) {
      auto rhs_name = apply(children[i]);
      const std::size_t rhs_rank = children[i].get().rank();
      std::ostringstream os;
      os << "tmech::outer_product<" << contiguous_sequence_str(1, acc_rank)
         << ", " << contiguous_sequence_str(acc_rank + 1, acc_rank + rhs_rank)
         << ">(" << acc << ", " << rhs_name << ")";
      acc = os.str();
      acc_rank += rhs_rank;
    }
    m_result = register_temp(std::move(acc));
  }

  // inner_product_wrapper → tmech::inner_product<sequence<...>, sequence<...>>.
  //
  // Short-circuit: if LHS is a rank-4 P_{sym|skew|vol|dev} projector and the
  // contraction matches the rank-2 application pattern `{3,4} × {1,2}`, emit
  // the equivalent unary tmech op directly. This is the same optimisation
  // TensCAS's tensor_evaluator applies (tensor_evaluator.h:110) — keeps
  // generated code readable and avoids materialising the projector tensor.
  void operator()(tenscas::inner_product_wrapper const &v) override {
    if (auto fn = projector_short_circuit_fn(v)) {
      auto rhs = apply(v.expr_rhs());
      m_result = register_temp(std::string{"tmech::"} + fn + "(" + rhs + ")");
      return;
    }
    auto lhs = apply(v.expr_lhs());
    auto rhs = apply(v.expr_rhs());
    std::ostringstream os;
    os << "tmech::inner_product<" << tmech_sequence_str(v.indices_lhs()) << ", "
       << tmech_sequence_str(v.indices_rhs()) << ">(" << lhs << ", " << rhs
       << ")";
    m_result = register_temp(os.str());
  }

  // tensor_mul → chained single-contraction (matrix-product-style).
  //
  // Cas semantics (per tensor_evaluator.h:196): n-ary, accumulates
  // left-to-right by contracting the last index of the accumulator with the
  // first index of the next child. Result rank = Σranks − 2·(nchildren−1).
  // We mirror that with `tmech::inner_product<sequence<r_acc>, sequence<1>>`.
  //
  // The cas node also carries an optional `coeff()` that the evaluator
  // applies as an element-wise product on the flattened buffer. That's an
  // unusual semantic for `tensor_mul` and no shipping recipe uses it; we
  // throw with a clear pointer rather than guess at the emit shape.
  void operator()(tenscas::tensor_mul const &v) override {
    if (v.coeff().is_valid()) {
      throw std::runtime_error(
          "TensorCodeEmit: tensor_mul with a coeff() (element-wise product on "
          "the flattened buffer) has no clean tmech analogue. If you hit this, "
          "open an issue with the recipe so we can pin down the intended "
          "semantics.");
    }
    auto const &children = v.data();
    if (children.empty()) {
      std::ostringstream zero;
      zero << "tmech::tensor<double, " << v.dim() << ", " << v.rank() << ">{}";
      m_result = register_temp(zero.str());
      return;
    }
    if (children.size() == 1) {
      m_result = apply(children.front());
      return;
    }
    std::string acc = apply(children.front());
    std::size_t acc_rank = children.front().get().rank();
    for (std::size_t i = 1; i < children.size(); ++i) {
      auto rhs_name = apply(children[i]);
      const std::size_t rhs_rank = children[i].get().rank();
      std::ostringstream os;
      os << "tmech::inner_product<tmech::sequence<" << acc_rank
         << ">, tmech::sequence<1>>(" << acc << ", " << rhs_name << ")";
      acc = os.str();
      acc_rank = acc_rank + rhs_rank - 2;
    }
    m_result = register_temp(std::move(acc));
  }

  // tensor_pow → tmech::pow for rank-2 bases. tmech's pow is documented
  // only for second-order tensors; higher-rank bases would need explicit
  // unrolling of `inner_product<sequence<r>, sequence<1>>` repeated N times,
  // which requires a compile-time-known integer exponent. We defer that
  // until a recipe needs it.
  void operator()(tenscas::tensor_pow const &v) override {
    // TensCAS refuses non-rank-2 powers at construction; this is a backstop.
    if (v.rank() != 2) {
      throw std::runtime_error(std::format(
          "TensorCodeEmit: tensor_pow of rank {} is not yet supported. "
          "tmech::pow ships rank-2 only; higher-rank bases require "
          "static-exponent unrolling — not implemented in this phase.",
          v.rank()));
    }
    auto const base = apply(v.expr_lhs());
    auto const exponent = m_scalar.apply(v.expr_rhs());
    auto const dim = std::to_string(v.dim());
    auto const type = "tmech::tensor<double, " + dim + ", 2>";
    // tmech accepts an integral exponent, and its power wrapper expects a
    // positive count. Handle zero and negative powers before calling it.
    m_result = register_temp(
        "[](auto const &base, double exponent) {\n"
        "    if (exponent != std::round(exponent) || exponent < -1e6 || "
        "exponent > 1e6)\n"
        "      throw std::domain_error(\"tensor_pow: exponent must evaluate "
        "to a moderate integer\");\n"
        "    const int power = static_cast<int>(exponent);\n"
        "    const " + type + " matrix(base);\n"
        "    if (power != 0) {\n"
        "      " + type + " powered(tmech::pow(matrix, std::abs(power)));\n"
        "      if (power > 0) return powered;\n"
        "      const double determinant = tmech::det(powered);\n"
        "      if (determinant == 0.0) {\n"
        "        powered.fill(std::numeric_limits<double>::quiet_NaN());\n"
        "        return powered;\n"
        "      }\n"
        "      return " + type + "(tmech::adj(powered) * (1.0 / determinant));\n"
        "    }\n"
        "    for (std::size_t i = 0; i < " + std::to_string(v.dim() * v.dim()) +
        "; ++i) {\n"
        "      if (std::isnan(matrix.raw_data()[i])) {\n"
        "        " + type + " undefined;\n"
        "        undefined.fill(std::numeric_limits<double>::quiet_NaN());\n"
        "        return undefined;\n"
        "      }\n"
        "    }\n"
        "    return " + type + "(tmech::eye<double, " + dim + ", 2>{});\n"
        "  }(" + base + ", " + exponent + ")");
  }

  // permute_indices_wrapper → tmech::basis_change<sequence<...>>(A).
  //
  // The classic special case is transpose (`indices == {2, 1}` for rank-2),
  // but arbitrary permutations of any rank are supported by both sides.
  // cas stores indices 0-based; tmech::basis_change expects 1-based.
  void operator()(tenscas::permute_indices_wrapper const &v) override {
    if (auto o = permuted_rank2_outer(v)) {
      m_result = register_temp(emit_rank2_outer(*o));
      return;
    }
    auto inner = apply(v.expr());
    m_result =
        register_temp("tmech::basis_change<" + tmech_sequence_str(v.indices()) +
                      ">(" + inner + ")");
  }

  // tensor_to_scalar_with_tensor_mul → scalar · tensor.
  //
  // LHS is a tensor; RHS is a tensor_to_scalar (a scalar-valued tensor
  // reduction like trace/det/norm or a composite thereof). The result is
  // a tensor of LHS's shape with every entry multiplied by the scalar.
  //
  // The t2s emitter lives in a separate visitor that already includes this
  // header. We accept the t2s callback at construction time to break the
  // include cycle without leaving room for a runtime "callback unset"
  // case — the constructor signature guarantees the bridge is wired.
  void operator()(tenscas::tensor_to_scalar_with_tensor_mul const &v) override {
    auto lhs = apply(v.expr_lhs());
    auto rhs = m_t2s_apply(v.expr_rhs());
    m_result =
        register_temp(wrap_if_compound(rhs) + " * " + wrap_if_compound(lhs));
  }

  // tensor_inv → tmech::inv(...). Rank-2 only in this phase.
  //
  // For rank ≠ 2 the inverse is well-defined algebraically but tmech's
  // `inv` needs explicit contraction-index sequences (e.g.
  // `tmech::inv<tmech::sequence<1,2>, tmech::sequence<3,4>>(A)` for the
  // natural rank-4 inverse). That index pair is a property of the
  // tensor's algebraic structure and is being added to `tenscas::tensor_inv`
  // upstream — see NumSim-Stack/NumSim-TensCAS#248 (decision: Option A,
  // landing in a future TensCAS release). Once the accessor is
  // available, this emit case reads it and produces the templated
  // `tmech::inv<sequence<...>, sequence<...>>(...)` form; the rank-2
  // path below is unchanged. Local follow-up: #43.
  void operator()(tenscas::tensor_inv const &v) override {
    if (v.rank() != 2) {
      throw std::runtime_error(std::format(
          "TensorCodeEmit: tensor_inv of rank {} is not yet supported. "
          "Use rank-2 tensors, or track NumSim-Stack/NumSim-TensCAS#248 for "
          "rank-4 support landing upstream.",
          v.rank()));
    }
    auto inner = apply(v.expr());
    // wrap_if_compound: today `inner` is always a single token (named symbol
    // or temp from a prior register_temp), so this is a no-op. The wrap
    // future-proofs against any node that starts returning a compound
    // `m_result` (cf. the same pattern in tensor_scalar_mul).
    m_result = register_temp("tmech::inv(" + wrap_if_compound(inner) + ")");
  }

  void operator()(tenscas::tensor_cof const &v) override {
    m_result = register_temp("tmech::cof(" + apply(v.expr()) + ")");
  }

  void operator()(tenscas::tensor_spectral_guard const &v) override {
    auto const decomp = decomposition_of(v.expr_rhs());
    auto const [statements, value] =
        m_ctx.capture_expression([&] { return apply(v.expr_lhs()); });
    auto const type = "tmech::tensor<double, " + std::to_string(v.dim()) +
                      ", " + std::to_string(v.rank()) + ">";
    // A logarithm at the first positive subnormal is adjacent to its pole.
    std::string invalid;
    switch (v.kind()) {
    case tenscas::isotropic_kind::log:
      invalid = "!(eigenvalue > std::numeric_limits<double>::denorm_min())";
      break;
    case tenscas::isotropic_kind::sqrt:
      invalid = "!(eigenvalue > 0.0)";
      break;
    case tenscas::isotropic_kind::exp:
      invalid = "std::isnan(eigenvalue)";
      break;
    }
    m_result = register_temp(
        "[&] {\n"
        "    for (double eigenvalue : " + decomp + ".eigenvalues) {\n"
        "      if (" + invalid + ") {\n"
        "        " + type + " undefined;\n"
        "        undefined.fill(std::numeric_limits<double>::quiet_NaN());\n"
        "        return undefined;\n"
        "      }\n"
        "    }\n" + statements +
        "    return " + type + "(" + value + ");\n  }()");
  }

  // ─── Spectral nodes (#325/#326) ──────────────────────────────────
  // Each reads the shared ascending eigendecomposition of its tensor argument
  // (one `spectral_decompose(A)` per distinct A, interned by argument name).

  // E_i(A) = n_i ⊗ n_i, the i-th eigenprojection (i in ascending eigenvalue
  // order).
  //
  // WELL-POSED ONLY AWAY FROM DEGENERACY. At a repeated eigenvalue the
  // per-index n_i (hence E_i) is an arbitrary choice within the degenerate
  // subspace, so a bare E_i/n_i output there is basis-dependent and can
  // disagree with the evaluator across tmech versions. The FE-safe outputs are the basis-INVARIANT
  // combinations — the isotropic value Σf(λ)E and the tangent
  // Σ[f;λ_i,λ_j]E_i⊙E_j — which is what differentiation actually emits; the
  // sums are well defined at coalescence.
  void operator()(tenscas::tensor_eigenprojection const &v) override {
    auto const vec = eigenvector_ref(v.expr(), v.index());
    m_result = register_temp("tmech::otimes(" + vec + ", " + vec + ")");
  }

  // n_i(A), the i-th eigenvector (rank-1). Same degeneracy caveat as
  // eigenprojection above.
  void operator()(tenscas::tensor_eigenvector const &v) override {
    m_result = register_temp(eigenvector_ref(v.expr(), v.index()));
  }

  // f(A) = Σ_i f(λ_i) E_i, the primal isotropic tensor function value, with
  // E_i = n_i ⊗ n_i. f ∈ {log, exp, sqrt} maps directly to the std function of
  // the same name applied to each eigenvalue.
  void operator()(tenscas::tensor_isotropic_function const &v) override {
    auto const decomp = decomposition_of(v.expr());
    std::string const fn = "std::" + std::string(tenscas::name(v.kind()));
    std::string acc;
    for (std::size_t i = 0; i < v.dim(); ++i) {
      auto const idx = std::to_string(i);
      auto const vi = decomp + ".eigenvectors[" + idx + "]";
      if (i != 0) {
        acc += " + ";
      }
      acc += fn + "(" + decomp + ".eigenvalues[" + idx + "]) * tmech::otimes(" +
             vi + ", " + vi + ")";
    }
    m_result = register_temp(acc);
  }

  // A rank-2 ⊗ rank-2 outer product as one of tmech's named products:
  //   otimes(X, Y) = X_ij Y_kl,  otimesu(X, Y) = X_ik Y_jl,  otimesl(X, Y) = X_il Y_jk.
  // `pos` holds the 0-based result position of lhs_i, lhs_j, rhs_k, rhs_l.
  struct Rank2OuterForm {
    std::string_view fn;        // "otimes", "otimesu" or "otimesl"
    bool swap = false;          // X is the rhs operand
    bool trans_x = false;       // X enters transposed
    bool trans_y = false;       // Y enters transposed
  };

  // Every placement maps: X holds result position 0, its other position
  // picks the product, and an operand whose indices land in descending
  // positions enters transposed.
  static auto rank2_outer_form(std::array<std::size_t, 4> pos)
      -> Rank2OuterForm {
    Rank2OuterForm f;
    if (pos[2] == 0 || pos[3] == 0) {
      f.swap = true;
      std::swap(pos[0], pos[2]);
      std::swap(pos[1], pos[3]);
    }
    f.trans_x = pos[0] > pos[1];
    f.trans_y = pos[2] > pos[3];
    static constexpr std::array<std::string_view, 3> fns{"otimes", "otimesu",
                                                         "otimesl"};
    f.fn = fns[std::max(pos[0], pos[1]) - 1];
    return f;
  }

  // Positions after `basis_change<perm>`: result(i) = T(i[perm...]), so the
  // operand index at position p moves to perm[p].
  static auto permute_positions(std::array<std::size_t, 4> pos,
                                std::vector<std::size_t> const &perm)
      -> std::array<std::size_t, 4> {
    for (auto &p : pos) p = perm[p];
    return pos;
  }

private:
  struct Rank2Outer {
    tenscas::expression_holder<tenscas::tensor_expression> lhs, rhs;
    std::array<std::size_t, 4> pos;
  };

  static auto rank2_outer(tenscas::outer_product_wrapper const &v)
      -> std::optional<Rank2Outer> {
    auto const &il = v.indices_lhs().indices();
    auto const &ir = v.indices_rhs().indices();
    if (il.size() != 2 || ir.size() != 2 || v.expr_lhs().get().rank() != 2 ||
        v.expr_rhs().get().rank() != 2) {
      return std::nullopt;
    }
    return Rank2Outer{v.expr_lhs(), v.expr_rhs(), {il[0], il[1], ir[0], ir[1]}};
  }

  static auto rank2_outer(tenscas::simple_outer_product const &v)
      -> std::optional<Rank2Outer> {
    auto const &c = v.data();
    if (c.size() != 2 || c[0].get().rank() != 2 || c[1].get().rank() != 2) {
      return std::nullopt;
    }
    return Rank2Outer{c[0], c[1], {0, 1, 2, 3}};
  }

  // A rank-4 basis_change of a rank-2 ⊗ rank-2 outer product, folded into it.
  // The rank-4 identity counts as one: it is emitted as otimesu(I, I).
  static auto permuted_rank2_outer(tenscas::permute_indices_wrapper const &v)
      -> std::optional<Rank2Outer> {
    if (v.indices().indices().size() != 4) {
      return std::nullopt;
    }
    std::optional<Rank2Outer> inner;
    if (tenscas::is_same<tenscas::outer_product_wrapper>(v.expr())) {
      inner = rank2_outer(v.expr().template get<tenscas::outer_product_wrapper>());
    } else if (tenscas::is_same<tenscas::simple_outer_product>(v.expr())) {
      inner = rank2_outer(v.expr().template get<tenscas::simple_outer_product>());
    } else if (tenscas::is_same<tenscas::identity_tensor>(v.expr())) {
      auto const I = tenscas::make_expression<tenscas::identity_tensor>(
          v.expr().get().dim(), std::size_t{2});
      inner = Rank2Outer{I, I, {0, 2, 1, 3}};
    }
    if (inner) {
      inner->pos = permute_positions(inner->pos, v.indices().indices());
    }
    return inner;
  }

  auto emit_rank2_outer(Rank2Outer const &o) -> std::string {
    auto const f = rank2_outer_form(o.pos);
    auto lhs = apply(o.lhs);
    auto rhs = apply(o.rhs);
    if (f.swap) {
      std::swap(lhs, rhs);
    }
    auto operand = [](std::string const &s, bool trans) {
      return trans ? "tmech::trans(" + s + ")" : s;
    };
    return "tmech::" + std::string(f.fn) + "(" + operand(lhs, f.trans_x) +
           ", " + operand(rhs, f.trans_y) + ")";
  }

  // Emit (once per argument) the shared decomposition of `arg` and return the
  // temporary's name. All spectral quantities over `arg` reuse it.
  auto
  decomposition_of(tenscas::expression_holder<tenscas::tensor_expression> const &arg)
      -> std::string {
    auto const a = apply(arg);
    return emit_shared_decomposition(m_ctx, a, arg.get().dim());
  }

  // C++ expression for the i-th ascending eigenvector of `arg`.
  auto
  eigenvector_ref(tenscas::expression_holder<tenscas::tensor_expression> const &arg,
                  std::size_t index) -> std::string {
    return decomposition_of(arg) + ".eigenvectors[" + std::to_string(index) +
           "]";
  }

  // Ternary lowering shared by the scalar- and t2s-condition if_then_else.
  void emit_if_then_else(
      std::string const &cond,
      tenscas::expression_holder<tenscas::tensor_expression> const &then_expr,
      tenscas::expression_holder<tenscas::tensor_expression> const &else_expr,
      std::size_t dim, std::size_t rank) {
    auto then_branch = apply(then_expr);
    auto else_branch = apply(else_expr);
    std::string const tt = "tmech::tensor<double, " + std::to_string(dim) +
                           ", " + std::to_string(rank) + ">";
    m_result =
        register_temp("(" + wrap_if_compound(cond) + " != 0.0 ? " + tt + "(" +
                      then_branch + ") : " + tt + "(" + else_branch + "))");
  }

  auto register_temp(std::string rhs) -> std::string {
    return m_ctx.emit_temporary(std::move(rhs));
  }

  static auto is_single_token(std::string const &s) -> bool {
    return s.find(' ') == std::string::npos && s.find('(') == std::string::npos;
  }

  static auto wrap_if_compound(std::string const &s) -> std::string {
    return is_single_token(s) ? s : "(" + s + ")";
  }

  // Render a tenscas::sequence (0-based) as a 1-based tmech::sequence<...>.
  static auto tmech_sequence_str(tenscas::sequence const &s) -> std::string {
    std::ostringstream os;
    os << "tmech::sequence<";
    bool first = true;
    for (auto i : s.indices()) {
      if (!first)
        os << ", ";
      os << (i + 1); // cas stores 0-based; tmech uses 1-based.
      first = false;
    }
    os << ">";
    return os.str();
  }

  // Render `tmech::sequence<lo, lo+1, ..., hi>` (1-based, inclusive).
  static auto contiguous_sequence_str(std::size_t lo,
                                      std::size_t hi) -> std::string {
    std::ostringstream os;
    os << "tmech::sequence<";
    for (std::size_t k = lo; k <= hi; ++k) {
      if (k != lo)
        os << ", ";
      os << k;
    }
    os << ">";
    return os.str();
  }

  // If `v` is `P : A` for a known rank-4 projector preset applied to a
  // rank-2 tensor (`{3,4} × {1,2}` contraction), return the tmech unary
  // function name. Otherwise return nullptr.
  //
  // M2 (#48): the (perm, trace) → kind mapping lives in
  // `classify_projector`; we just map the kind to a unary op name here.
  static auto
  projector_short_circuit_fn(tenscas::inner_product_wrapper const &v) -> const
      char * {
    if (v.indices_lhs() != tenscas::sequence{3, 4} ||
        v.indices_rhs() != tenscas::sequence{1, 2}) {
      return nullptr;
    }
    if (v.expr_rhs().get().rank() != 2) {
      return nullptr;
    }
    if (!tenscas::is_same<tenscas::tensor_projector>(v.expr_lhs())) {
      return nullptr;
    }
    auto const &proj = v.expr_lhs().template get<tenscas::tensor_projector>();
    if (proj.acts_on_rank() != 2) {
      return nullptr;
    }
    switch (classify_projector(proj.space())) {
    case ProjectorKind::Sym:
      return "sym";
    case ProjectorKind::Skew:
      return "skew";
    case ProjectorKind::Vol:
      return "vol";
    case ProjectorKind::Dev:
      return "dev";
    case ProjectorKind::Unknown:
      return nullptr;
    }
    return nullptr; // unreachable but quiets non-exhaustive-switch warnings.
  }

  CodeGenContext &m_ctx;
  ScalarCodeEmit &m_scalar;
  T2sApply m_t2s_apply; // required at construction (M3) — never empty.
  std::string m_result;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_TENSOR_CODE_EMIT_H
