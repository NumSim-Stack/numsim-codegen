// Emission of a full contraction of two tensors to a scalar
// (tenscas::tensor_inner_product_to_scalar, written dot_product in a recipe).
// The compiled check is tests/generated/dot_product_check_driver.cpp.

#include <numsim_codegen/code_emit/code_emit_pipeline.h>
#include <numsim_codegen/code_emit/codegen_context.h>

#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace numsim::codegen {

namespace {

std::string emitted(std::size_t rank, tenscas::sequence lhs, tenscas::sequence rhs) {
  CodeGenContext ctx;
  CodeEmitPipeline pipeline(ctx);
  auto A = tenscas::make_expression<tenscas::tensor>("A", 3, rank);
  auto B = tenscas::make_expression<tenscas::tensor>("B", 3, rank);
  ctx.register_symbol_tensor(A, "A");
  ctx.register_symbol_tensor(B, "B");
  auto const name = pipeline.t2s().apply(
      tenscas::dot_product(A, std::move(lhs), B, std::move(rhs)));
  EXPECT_FALSE(name.empty());
  return ctx.render_statements();
}

} // namespace

TEST(DotProductEmit, EqualSequencesAreTheDoubleContraction) {
  for (auto const &text : {emitted(2, {1, 2}, {1, 2}), emitted(2, {2, 1}, {2, 1})}) {
    EXPECT_NE(text.find("tmech::dcontract(A, B)"), std::string::npos) << text;
    EXPECT_EQ(text.find("tmech::trans"), std::string::npos) << text;
  }
}

TEST(DotProductEmit, SwappedSequencesContractWithTheTranspose) {
  for (auto const &text : {emitted(2, {1, 2}, {2, 1}), emitted(2, {2, 1}, {1, 2})})
    EXPECT_NE(text.find("tmech::dcontract(A, tmech::trans(B))"),
              std::string::npos)
        << text;
}

TEST(DotProductEmit, VectorsUseDot) {
  auto const text = emitted(1, {1}, {1});
  EXPECT_NE(text.find("tmech::dot(A, B)"), std::string::npos) << text;
}

// Neither the emitter nor the TensCAS evaluator contracts rank 4 to a
// scalar; the refusal names the ranks.
TEST(DotProductEmit, HigherRanksAreRefused) {
  try {
    (void)emitted(4, {1, 2, 3, 4}, {1, 2, 3, 4});
    FAIL() << "expected the emitter to refuse rank 4";
  } catch (std::runtime_error const &e) {
    EXPECT_NE(std::string(e.what()).find("rank 1 or 2 only (got rank 4"),
              std::string::npos)
        << e.what();
  }
}

// The same node is one temporary however often it is used.
TEST(DotProductEmit, SharedNodeIsEmittedOnce) {
  CodeGenContext ctx;
  CodeEmitPipeline pipeline(ctx);
  auto A = tenscas::make_expression<tenscas::tensor>("A", 3, 2);
  ctx.register_symbol_tensor(A, "A");
  auto const node = tenscas::dot_product(A, {1, 2}, A, {2, 1});
  auto const first = pipeline.t2s().apply(node);
  auto const second = pipeline.t2s().apply(node);
  EXPECT_EQ(first, second);
  auto const text = ctx.render_statements();
  auto const at = text.find("tmech::dcontract");
  ASSERT_NE(at, std::string::npos);
  EXPECT_EQ(text.find("tmech::dcontract", at + 1), std::string::npos) << text;
}

} // namespace numsim::codegen
