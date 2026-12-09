#ifndef NUMSIM_CODEGEN_TESTS_MATLAW_FAILING_NEW_H
#define NUMSIM_CODEGEN_TESTS_MATLAW_FAILING_NEW_H

// Replaces the global allocation functions with ones that fail on request.
// Include it in one translation unit of a test binary. Every unaligned form
// is replaced, so that no allocation of the runtime is freed by the wrong one.

#include <atomic>
#include <cstdlib>
#include <new>

// GCC takes the replaced pairs for a mismatch where it inlines them.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

namespace failing_new {
// The allocation, counted from 0, that fails; -1 for none.
inline std::atomic<long> allocations_until_failure{-1};
inline std::atomic<long> allocations{0};

inline void *allocate(std::size_t size) {
  allocations.fetch_add(1);
  if (allocations_until_failure.load() >= 0 &&
      allocations_until_failure.fetch_sub(1) == 0)
    throw std::bad_alloc();
  if (void *p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}

inline void *allocate(std::size_t size, std::nothrow_t const &) noexcept {
  try {
    return allocate(size);
  } catch (std::bad_alloc const &) {
    return nullptr;
  }
}
} // namespace failing_new

void *operator new(std::size_t size) { return failing_new::allocate(size); }
void *operator new[](std::size_t size) { return failing_new::allocate(size); }
void *operator new(std::size_t size, std::nothrow_t const &t) noexcept {
  return failing_new::allocate(size, t);
}
void *operator new[](std::size_t size, std::nothrow_t const &t) noexcept {
  return failing_new::allocate(size, t);
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
void operator delete(void *p, std::nothrow_t const &) noexcept { std::free(p); }
void operator delete[](void *p, std::nothrow_t const &) noexcept {
  std::free(p);
}

#endif // NUMSIM_CODEGEN_TESTS_MATLAW_FAILING_NEW_H
