#include <numsim_codegen/code_emit/codegen_context.h>
#include <numsim_codegen/code_emit/scalar_code_emit.h>
#include <numsim_codegen/code_emit/leaf_collector.h>

#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdlib>
#include <limits>

namespace numsim::codegen {

TEST(ScalarCodeEmit, LeafScalarEmitsName) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  ctx.register_symbol_scalar(x, "x");
  EXPECT_EQ(emit.apply(x), "x");
  EXPECT_EQ(ctx.temporary_count(), 0u)
      << "Leaf symbols should not allocate temporaries";
}

TEST(ScalarCodeEmit, ScalarZeroEmitsLiteralWithoutTemporary) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  EXPECT_EQ(emit.apply(tenscas::get_scalar_zero()), "0.0");
  EXPECT_EQ(ctx.temporary_count(), 0u);
}

TEST(ScalarCodeEmit, HypotAndInverseHyperbolicVisitTheirSymbol) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  auto inverse = tenscas::make_expression<tenscas::scalar_asinh>(x);
  auto expr = tenscas::make_expression<tenscas::scalar_hypot1>(inverse);
  LeafCollector leaves;
  leaves.collect_scalar(expr);
  EXPECT_EQ(leaves.scalar_names(), (std::set<std::string>{"x"}));

  emit.apply(expr);
  auto const code = ctx.render_statements();
  EXPECT_NE(code.find("std::asinh(x)"), std::string::npos);
  EXPECT_NE(code.find("std::hypot("), std::string::npos);
}

TEST(ScalarCodeEmit, ArbitraryPrecisionConstantEmitsDoubleLiteral) {
  auto const two_to_62 = tenscas::scalar_number{std::int64_t{1} << 62};
  auto const exact = two_to_62 + two_to_62;
  ASSERT_TRUE(std::holds_alternative<tenscas::big_exact>(exact.raw()));

  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto const literal =
      emit.apply(tenscas::make_expression<tenscas::scalar_constant>(exact));
  EXPECT_DOUBLE_EQ(std::stod(literal), std::ldexp(1.0, 63));
}

TEST(ScalarCodeEmit, RoundsWideRationalOnce) {
  auto const ratio = tenscas::rational_t{
      5403089853090128513LL, 7057914012089522560LL};
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto const literal =
      emit.apply(tenscas::make_expression<tenscas::scalar_constant>(ratio));
  EXPECT_EQ(std::stod(literal), ratio.to_double());

  auto const small = tenscas::rational_t{1, 3};
  emit.apply(tenscas::make_expression<tenscas::scalar_constant>(small));
  EXPECT_NE(ctx.render_statements().find("(1.0 / 3.0)"), std::string::npos);
}

TEST(ScalarCodeEmit, ScalarOneEmitsLiteralWithoutTemporary) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  EXPECT_EQ(emit.apply(tenscas::get_scalar_one()), "1.0");
  EXPECT_EQ(ctx.temporary_count(), 0u);
}

TEST(ScalarCodeEmit, AdditionEmitsTemporaryWithBothChildren) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  auto y = tenscas::make_expression<tenscas::scalar>("y");
  ctx.register_symbol_scalar(x, "x");
  ctx.register_symbol_scalar(y, "y");

  auto result = emit.apply(x + y);
  EXPECT_EQ(result, "t0");
  ASSERT_EQ(ctx.temporary_count(), 1u);
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("x"), std::string::npos) << "got: " << rendered;
  EXPECT_NE(rendered.find("y"), std::string::npos) << "got: " << rendered;
  EXPECT_NE(rendered.find(" + "), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, NestedExpressionCSEsSharedSubterm) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  auto y = tenscas::make_expression<tenscas::scalar>("y");
  ctx.register_symbol_scalar(x, "x");
  ctx.register_symbol_scalar(y, "y");

  // (x + y) * (x + y) — both factors are the same DAG node (the simplifier
  // canonicalises them to a single shared expression via hash).
  auto sum = x + y;
  auto product = sum * sum;

  auto result = emit.apply(product);
  // The shared sum should appear exactly once as a temporary, and the final
  // multiplication should reference it twice.
  auto rendered = ctx.render_statements();
  std::size_t sum_count = 0;
  for (std::size_t pos = 0; (pos = rendered.find(" + ", pos)) != std::string::npos;
       ++pos) {
    ++sum_count;
  }
  EXPECT_EQ(sum_count, 1u) << "Sum should be emitted once. Got:\n"
                          << rendered;
}

TEST(ScalarCodeEmit, FunctionCallsEmitStdEquivalents) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  ctx.register_symbol_scalar(x, "x");

  auto sin_result = emit.apply(sin(x));
  EXPECT_NE(ctx.render_statements().find("std::sin"), std::string::npos);

  ctx.reset();
  emit.apply(tenscas::sqrt(x));
  EXPECT_NE(ctx.render_statements().find("std::sqrt"), std::string::npos);

  ctx.reset();
  emit.apply(tenscas::exp(x));
  EXPECT_NE(ctx.render_statements().find("std::exp"), std::string::npos);
}

TEST(ScalarCodeEmit, ConstantEmitsAsDoubleLiteral) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto five = tenscas::make_expression<tenscas::scalar_constant>(5.0);
  // Constants are not stored as DAG nodes that get temporaries — they're
  // emitted inline.
  auto result = emit.apply(five);
  // Allow either "5" or "5.0" — codegen normalises to a double literal.
  EXPECT_TRUE(result == "5" || result == "5.0") << "got: " << result;
}

// ─── Comparison nodes ─────────────────────────────────────────────────
//
// Each emits `static_cast<double>(lhs OP rhs)` to preserve TensCAS's
// indicator-double semantics (1.0 / 0.0).

namespace {
auto make_two_scalars(CodeGenContext &ctx)
    -> std::pair<tenscas::expression_holder<tenscas::scalar_expression>,
                 tenscas::expression_holder<tenscas::scalar_expression>> {
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  auto y = tenscas::make_expression<tenscas::scalar>("y");
  ctx.register_symbol_scalar(x, "x");
  ctx.register_symbol_scalar(y, "y");
  return {x, y};
}
} // namespace

TEST(ScalarCodeEmit, LessThanEmitsStaticCastDouble) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto [x, y] = make_two_scalars(ctx);
  emit.apply(tenscas::lt(x, y));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("static_cast<double>"), std::string::npos)
      << "got: " << rendered;
  EXPECT_NE(rendered.find(" < "), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, GreaterThanEmitsStaticCastDouble) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto [x, y] = make_two_scalars(ctx);
  emit.apply(tenscas::gt(x, y));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("static_cast<double>"), std::string::npos)
      << "got: " << rendered;
  EXPECT_NE(rendered.find(" > "), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, LessEqualEmitsStaticCastDouble) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto [x, y] = make_two_scalars(ctx);
  emit.apply(tenscas::le(x, y));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("static_cast<double>"), std::string::npos)
      << "got: " << rendered;
  EXPECT_NE(rendered.find(" <= "), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, GreaterEqualEmitsStaticCastDouble) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto [x, y] = make_two_scalars(ctx);
  emit.apply(tenscas::ge(x, y));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("static_cast<double>"), std::string::npos)
      << "got: " << rendered;
  EXPECT_NE(rendered.find(" >= "), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, EqualEmitsStaticCastDouble) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto [x, y] = make_two_scalars(ctx);
  emit.apply(tenscas::eq(x, y));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("static_cast<double>"), std::string::npos)
      << "got: " << rendered;
  EXPECT_NE(rendered.find(" == "), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, NotEqualEmitsStaticCastDouble) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto [x, y] = make_two_scalars(ctx);
  emit.apply(tenscas::ne(x, y));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("static_cast<double>"), std::string::npos)
      << "got: " << rendered;
  EXPECT_NE(rendered.find(" != "), std::string::npos) << "got: " << rendered;
}

// ─── Negation of a leading-minus operand (issue #136) ─────────────────
//
// Reachable TWO ways: (a) direct node construction of a negative literal
// (the same public factory recipe.h uses for leaves), and (b) — found in
// the follow-up review — ORDINARY subtraction: at the current cas pin the
// sub simplifiers lower `0 - rhs` to `make_expression<*_negative>(rhs)`
// with no already-negative check, so `0 - (-x)` builds
// negative(negative(x)). Upstream, cas round-7 (001164d) fixed the scalar
// and t2s domains after our pin; the tensor domain is TensCAS#422. The guard
// stays regardless (defense-in-depth — emitters must not rely on
// simplifier invariants). Naive `-` + `-x` emitted an invalid `--x`.
// Reachability path (b): plain operators, no direct node construction.
TEST(ScalarCodeEmit, ZeroMinusNegativeParenthesizesViaOperators) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  ctx.register_symbol_scalar(x, "x");
  auto expr = tenscas::get_scalar_zero() - (-x); // → negative(negative(x))
  auto result = emit.apply(expr);
  auto rendered = ctx.render_statements();
  EXPECT_EQ(result.find("--"), std::string::npos) << "got: " << result;
  EXPECT_EQ(rendered.find("--"), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, NegationOfNegativeLiteralParenthesizes) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto c = tenscas::make_expression<tenscas::scalar_constant>(-5.0);
  ASSERT_EQ(emit.apply(c), "-5.0"); // sanity: the literal itself
  auto n = tenscas::make_expression<tenscas::scalar_negative>(c);
  auto result = emit.apply(n);
  auto rendered = ctx.render_statements();
  EXPECT_EQ(result.find("--"), std::string::npos) << "got: " << result;
  EXPECT_EQ(rendered.find("--"), std::string::npos) << "got: " << rendered;
  EXPECT_NE(rendered.find("-(-5.0)"), std::string::npos)
      << "got: " << rendered;
}

// ─── Piecewise nodes ──────────────────────────────────────────────────

TEST(ScalarCodeEmit, MaxEmitsStdMax) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto [x, y] = make_two_scalars(ctx);
  emit.apply(tenscas::max(x, y));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("std::max"), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, MinEmitsStdMin) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto [x, y] = make_two_scalars(ctx);
  emit.apply(tenscas::min(x, y));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("std::min"), std::string::npos) << "got: " << rendered;
}

TEST(ScalarCodeEmit, IfThenElseEmitsTernary) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  auto a = tenscas::make_expression<tenscas::scalar>("a");
  auto b = tenscas::make_expression<tenscas::scalar>("b");
  ctx.register_symbol_scalar(x, "x");
  ctx.register_symbol_scalar(a, "a");
  ctx.register_symbol_scalar(b, "b");

  // if_then_else(x, a, b) — the condition is a scalar that's compared != 0.
  emit.apply(tenscas::if_then_else(tenscas::lt(x, tenscas::get_scalar_zero()), a, b));
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find(" != 0.0 ? "), std::string::npos)
      << "got: " << rendered;
  EXPECT_NE(rendered.find(" : "), std::string::npos) << "got: " << rendered;
}

// ─── Literal round-trip (issue #131) ─────────────────────────────────────
//
// The emitted literal must parse back to the EXACT double. The previous
// default-precision ostream formatting truncated to 6 significant digits —
// a silently wrong physics constant in generated code. Values chosen so a
// 6-digit emission fails: full-precision mantissas, 1/3, and a magnitude
// that used to render as 1.23457e+08.
TEST(ScalarCodeEmit, ConstantLiteralRoundTripsExactly) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  for (double v : {0.1234567890123456, 1.0 / 3.0, 123456789.123456,
                   3.141592653589793, 1.0 / 7.0}) {
    auto c = tenscas::make_expression<tenscas::scalar_constant>(v);
    auto const lit = emit.apply(c);
    EXPECT_EQ(std::strtod(lit.c_str(), nullptr), v)
        << "emitted literal '" << lit << "' does not round-trip";
  }
}

// Every spelling the formatter can produce must stay a valid, exact C++
// literal: negative, tiny/huge exponent forms, integral-looking values
// (".0" suffix), -0.0, denormals and the extreme finite values.
TEST(ScalarCodeEmit, ConstantLiteralSpellingsStayValidAndExact) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  for (double v : {-0.1234567890123456, -5.0, 5.0, 1e-10, 1.5e-300, 1e16,
                   1e300, 123456789012345680.0, -0.0,
                   std::numeric_limits<double>::denorm_min(),
                   std::numeric_limits<double>::max(),
                   std::numeric_limits<double>::lowest(),
                   std::numeric_limits<double>::min()}) {
    auto c = tenscas::make_expression<tenscas::scalar_constant>(v);
    auto const lit = emit.apply(c);
    char *end = nullptr;
    auto const parsed = std::strtod(lit.c_str(), &end);
    EXPECT_EQ(*end, '\0') << "trailing junk in '" << lit << "'";
    EXPECT_EQ(parsed, v) << "'" << lit << "' does not round-trip";
    EXPECT_EQ(std::signbit(parsed), std::signbit(v)) << "'" << lit << "'";
    // A C++ floating literal needs a '.', an exponent, or a suffix: a bare
    // integer would change the literal's type (int) in contexts like `/`.
    EXPECT_TRUE(lit.find_first_of(".eE") != std::string::npos)
        << "'" << lit << "' would be an integer literal";
  }
}

// NOTE: the emitter's complex-constant branch cannot be tested at the
// current cas pin — `make_expression<scalar_constant>(std::complex<...>)`
// throws "complex values are not supported" at construction, so the branch
// is defensive dead code. It gets the same std::format + non-finite guard
// treatment so it is correct if cas ever enables complex constants.

// Non-finite constants have no C++ literal spelling — both the old and new
// formatting emitted invalid text (`inf.0` / `nan.0`) silently. Reject
// loudly at emit time instead (same policy as the targets' non-finite
// parameter-default guards).
TEST(ScalarCodeEmit, NonFiniteConstantThrows) {
  CodeGenContext ctx;
  ScalarCodeEmit emit(ctx);
  for (double v : {std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::quiet_NaN()}) {
    auto c = tenscas::make_expression<tenscas::scalar_constant>(v);
    try {
      emit.apply(c); // not [[nodiscard]] — plain discard is warning-free
      ADD_FAILURE() << "expected non-finite constant " << v << " to throw";
    } catch (std::runtime_error const &e) {
      EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos)
          << e.what();
    }
  }
}

} // namespace numsim::codegen

// The coordinated CAS pin adds these unary visitor nodes. Keep emission and
// dependency discovery aligned with the existing scalar function contract.
namespace numsim::codegen {
TEST(ScalarCodeEmit, UpdatedCasHyperbolicVisitorsEmitAndTraverse) {
  auto x = tenscas::make_expression<tenscas::scalar>("x");
  const std::pair<tenscas::expression_holder<tenscas::scalar_expression>, const char *>
      cases[] = {
          {tenscas::sinh(x), "std::sinh(x)"},
          {tenscas::cosh(x), "std::cosh(x)"},
          {tenscas::tanh(x), "std::tanh(x)"},
      };
  for (auto const &[expression, call] : cases) {
    CodeGenContext context;
    ScalarCodeEmit emitter(context);
    context.register_symbol_scalar(x, "x");
    emitter.apply(expression);
    EXPECT_NE(context.render_statements().find(call), std::string::npos);
    LeafCollector leaves;
    leaves.collect_scalar(expression);
    EXPECT_EQ(leaves.scalar_names(), (std::set<std::string>{"x"}));
  }
}
} // namespace numsim::codegen
