#include "matlaw_test.h"
#include "stateful_examples.h"
#include <numsim_codegen/matlaw/stateful.h>

namespace numsim::codegen::matlaw {
namespace {

TEST(StatefulReader, StableIdsAndByteSpans) {
  auto const parsed = bind_stateful(test::relaxation);
  auto const moved =
      bind_stateful("# first\r\n" + std::string(test::relaxation));
  ASSERT_TRUE(parsed.ok());
  ASSERT_TRUE(moved.ok());
  physics_ir::symbol_id const rate{"Relaxation", "rate", "q"};
  auto const span = parsed.sources.at(rate);
  EXPECT_EQ(span.begin.line, 7u);
  EXPECT_EQ(span.begin.column, 1u);
  EXPECT_EQ(span.end.line, 7u);
  EXPECT_EQ(span.end.column,
            1u + std::string_view("rate(q) = (strain - q)/tau").size());
  EXPECT_EQ(moved.sources.at(rate).begin.line, 8u);
  EXPECT_EQ(parsed.units.at(rate), (physics_ir::dimension{0, 0, -1}));
  EXPECT_EQ(parsed.units.at({"Relaxation", "output", "stress"}),
            physics_ir::pressure);
  EXPECT_FALSE(read_matlaw(test::relaxation).ok());
  EXPECT_FALSE(
      bind_stateful(test::read_file("examples/matlaw/neo_hooke.matlaw")).ok());
}

constexpr auto prefix = "matlaw 2\nname Law\nstate scalar x = 1\n";

TEST(StatefulReader, InvalidDocumentsNeverReturnPartialBindings) {
  for (auto const *body :
       {"",
        "state scalar x = 0",
        "rate(y) = 2",
        "rate(x) = old(missing)",
        "input scalar a\nrate(x) = old(a)",
        "rate(x) = old(x + 1)",
        "rate(x) = x_old",
        "rate(x) = dt",
        "rate(x) = x\nrate(x) = 2",
        "rate(x) = x\nresidual(x) = 0",
        "update(x) = 2",
        "rate(x) = x^2",
        "rate(x) = 1 / (1 - 1)",
        "rate(x) = x / 1e-310",
        "rate(x) = (1e308 * x) * 1e308",
        "rate(x) = 1e308 * x * x",
        "input scalar E2BIG\nrate(x) = E2BIG-x",
        "input scalar M_PIf\nrate(x) = M_PIf-x",
        "input scalar SYS_read\nrate(x) = SYS_read-x",
        "input scalar ERANGE\nrate(x) = ERANGE-x",
        "input scalar M_PI\nrate(x) = M_PI-x",
        "input scalar HUGE_VAL\nrate(x) = HUGE_VAL-x",
        "rate(x) = system(x)",
        "rate(x) = x; f()",
        "input tensor F\nrate(x) = 0",
        "rate(x) = 1\nintegration forward-euler",
        "parameter scalar dt = 1\nrate(x) = 0",
        "parameter scalar b = inf\nrate(x) = 0",
        "rate(x) = x\noutput scalar x = x",
        "rate(x) = +",
        "rate(x) =",
        "rate(x) = x\noutput scalar a = x\noutput scalar a = 0"}) {
    SCOPED_TRACE(body);
    auto result = bind_stateful(std::string(prefix) + body, "law.txt");
    EXPECT_FALSE(result.ok());
    EXPECT_TRUE(result.sources.empty());
    EXPECT_TRUE(result.units.empty());
    ASSERT_TRUE(has_errors(result.diagnostics));
    EXPECT_EQ(result.diagnostics.front().file, "law.txt");
    EXPECT_GT(result.diagnostics.front().line, 0u);
  }
  auto bad = bind_stateful(std::string(prefix) + "  rate(x) = x + missing");
  ASSERT_FALSE(bad.ok());
  EXPECT_EQ(bad.diagnostics.front().line, 4u);
  EXPECT_EQ(bad.diagnostics.front().column, 17u);
}

TEST(StatefulReader, FoldedOverflowAndSingularExplicitStep) {
  auto bad = bind_stateful(std::string(prefix) +
                           "rate(x) = x\noutput scalar o = x / 1e-310");
  ASSERT_FALSE(bad.ok());
  EXPECT_EQ(bad.diagnostics.front().line, 5u);
  auto law = bind_stateful(std::string(prefix) + "rate(x) = 1/(x-old(x))");
  ASSERT_TRUE(law.ok());
  law.instance->integration.scheme = "forward-euler";
  EXPECT_THROW((void)physics_ir::resolve_integration(*law.instance),
               std::invalid_argument);
}

TEST(StatefulReader, UnitsAndLimits) {
  auto const begin =
      std::string("matlaw 2\nname Law\nstate scalar x unit 1 = 1\n");
  EXPECT_FALSE(bind_stateful(begin + "rate(x) = old(x)").ok());
  EXPECT_FALSE(bind_stateful(begin + "input scalar u\nrate(x) = u + x").ok());
  EXPECT_FALSE(bind_stateful(begin + "input scalar u\nrate(x) = x - u").ok());
  EXPECT_FALSE(
      bind_stateful(begin + "input scalar u unit Pa\nrate(x) = u - x").ok());
  EXPECT_FALSE(bind_stateful(begin + "input scalar k unit Hz\nrate(x) = "
                                     "-k*x\noutput scalar stress unit Pa = x")
                   .ok());
  auto valid =
      bind_stateful(std::string(prefix) + "rate(x) = -old(x) # note\r\n");
  ASSERT_TRUE(valid.ok());
  EXPECT_FALSE(valid.units.at({"Law", "state", "x"}).has_value());
  EXPECT_FALSE(bind_stateful(std::string(prefix) +
                             "rate(x) = " + std::string(1000, '-') + "x")
                   .ok());
  EXPECT_FALSE(bind_stateful(std::string(limits::input_bytes + 1, ' ')).ok());
}
} // namespace
} // namespace numsim::codegen::matlaw
