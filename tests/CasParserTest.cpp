#include <numsim_codegen/code_emit/codegen_context.h>
#include <numsim_codegen/code_emit/scalar_code_emit.h>

#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_operators.h>

#include <gtest/gtest.h>

namespace numsim::codegen {

// A parsed expression feeds the scalar emitter exactly like a hand-built one.
TEST(CasParser, ParsedScalarEmitsLikeBuiltExpression) {
  tenscas::parser::symbol_table syms;
  auto parsed = tenscas::parser::parse_scalar("x*y + x", syms);
  auto x = syms.get_or_declare_scalar("x");
  auto y = syms.get_or_declare_scalar("y");

  auto emit_code = [&](auto const &expr) {
    CodeGenContext ctx;
    ctx.register_symbol_scalar(x, "x");
    ctx.register_symbol_scalar(y, "y");
    ScalarCodeEmit emit(ctx);
    auto result = emit.apply(expr);
    return ctx.render_statements() + result;
  };
  EXPECT_EQ(emit_code(parsed), emit_code(x * y + x));
}

} // namespace numsim::codegen
