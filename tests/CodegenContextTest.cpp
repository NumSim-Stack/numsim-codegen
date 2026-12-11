#include <numsim_codegen/code_emit/codegen_context.h>

#include <gtest/gtest.h>

namespace numsim::codegen {

TEST(CodegenContext, EmptyContextRendersNoStatements) {
  CodeGenContext ctx;
  EXPECT_EQ(ctx.render_statements(), "");
  EXPECT_EQ(ctx.temporary_count(), 0u);
}

TEST(CodegenContext, EmitTemporaryAllocatesFreshName) {
  CodeGenContext ctx;
  auto name = ctx.emit_temporary("1.0");
  EXPECT_EQ(name, "t0");
  EXPECT_EQ(ctx.temporary_count(), 1u);
}

TEST(CodegenContext, EmitTemporaryAllocatesSequentialNames) {
  CodeGenContext ctx;
  EXPECT_EQ(ctx.emit_temporary("1.0"), "t0");
  EXPECT_EQ(ctx.emit_temporary("2.0"), "t1");
  EXPECT_EQ(ctx.emit_temporary("3.0"), "t2");
}

TEST(CodegenContext, RenderStatementsProducesAutoBindings) {
  CodeGenContext ctx;
  ctx.emit_temporary("1.0 + 2.0");
  ctx.emit_temporary("t0 * t0");
  auto rendered = ctx.render_statements();
  EXPECT_NE(rendered.find("auto t0 = 1.0 + 2.0;"), std::string::npos);
  EXPECT_NE(rendered.find("auto t1 = t0 * t0;"), std::string::npos);
}

TEST(CodegenContext, ResetClearsStatements) {
  CodeGenContext ctx;
  ctx.emit_temporary("1.0");
  EXPECT_EQ(ctx.temporary_count(), 1u);
  ctx.reset();
  EXPECT_EQ(ctx.temporary_count(), 0u);
  EXPECT_EQ(ctx.render_statements(), "");
}

// Issue #8: a user symbol named `t0`/`t1`/… must never be redeclared by a
// generated temporary. reserve_name() makes fresh_name() skip the reserved
// candidates while leaving the numbering of non-colliding temps untouched.
TEST(CodegenContext, FreshNameSkipsReservedNames) {
  CodeGenContext ctx;
  ctx.reserve_name("t1");
  ctx.reserve_name("t2");
  EXPECT_EQ(ctx.emit_temporary("1.0"), "t0");
  EXPECT_EQ(ctx.emit_temporary("2.0"), "t3");
  EXPECT_EQ(ctx.emit_temporary("3.0"), "t4");
}

TEST(CodegenContext, ReservationsSurviveReset) {
  // reset() keeps reservations (like the symbol registrations they guard):
  // the per-block reset() calls inside one emission must not un-reserve the
  // function's declared identifiers.
  CodeGenContext ctx;
  ctx.reserve_name("t0");
  EXPECT_EQ(ctx.emit_temporary("1.0"), "t1");
  ctx.reset();
  EXPECT_EQ(ctx.emit_temporary("2.0"), "t2");
}

TEST(CodegenContext, FullResetClearsReservations) {
  CodeGenContext ctx;
  ctx.reserve_name("t0");
  ctx.full_reset();
  EXPECT_EQ(ctx.emit_temporary("1.0"), "t0");
}

} // namespace numsim::codegen
