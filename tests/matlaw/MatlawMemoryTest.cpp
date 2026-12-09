// Running out of memory anywhere in reading, checking, deriving and emitting a
// law is passed on as std::bad_alloc, never reported as a mistake in the law
// or as a failure of the generation. A test binary of its own: it replaces the
// global allocation functions.
#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/targets/numsim_material.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>
#include <string>

// Allocation that fails on request. GCC takes the replaced pair for a mismatch
// where it inlines them.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
namespace {
std::atomic<long> g_allocations_until_failure{-1};
std::atomic<long> g_allocations{0};
} // namespace

void *operator new(std::size_t size) {
  g_allocations.fetch_add(1);
  if (g_allocations_until_failure.load() >= 0 &&
      g_allocations_until_failure.fetch_sub(1) == 0)
    throw std::bad_alloc();
  if (void *p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

namespace numsim::codegen::matlaw {

namespace {

constexpr char const *law_text =
    "matlaw 1\nname Law\nkinematics finite_strain\n"
    "parameter mu = 4 min 0\nparameter k = 7.5\n"
    "let C = inner_product(trans(F), [2], F, [1])\nlet J = det(F)\n"
    "energy = mu/2*(tr(C) - 3) - mu*log(J) + k/2*pow(log(J), 2)\n";

enum class outcome { done, out_of_memory, refused };

// Reads, checks, derives and emits the law; allocation `fail_at` fails.
outcome run(long fail_at) {
  g_allocations_until_failure.store(fail_at);
  outcome result = outcome::done;
  try {
    auto const parsed = parse_matlaw(law_text, "law.matlaw");
    if (!parsed.ok()) {
      result = outcome::refused;
    } else {
      auto const built = build_model(*parsed.document, "law.matlaw");
      if (!built.ok())
        result = outcome::refused;
      else
        (void)NumSimMaterialTarget{}.emit(*built.model);
    }
  } catch (std::bad_alloc const &) {
    result = outcome::out_of_memory;
  }
  g_allocations_until_failure.store(-1);
  return result;
}

} // namespace

TEST(MatlawMemory, RunningOutIsNeverAMistakeInTheLaw) {
  long const before = g_allocations.load();
  ASSERT_EQ(run(-1), outcome::done);
  long const total = g_allocations.load() - before;
  ASSERT_GT(total, 1000);
  // Every allocation of the first thousand, then a few hundred spread over
  // the rest: reading and checking, deriving, emitting.
  long const stride = std::max(1L, (total - 1000) / 400);
  long tried = 0;
  for (long at = 0; at < total; at += at < 1000 ? 1 : stride, ++tried) {
    auto const result = run(at);
    ASSERT_NE(result, outcome::refused) << "allocation " << at << " of " << total;
  }
  EXPECT_GT(tried, 1000);
  // Nothing is left in a state that changes the next run.
  EXPECT_EQ(run(-1), outcome::done);
}

} // namespace numsim::codegen::matlaw
