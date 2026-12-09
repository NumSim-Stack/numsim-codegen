#ifndef NUMSIM_CODEGEN_TOOLS_LIMITS_H
#define NUMSIM_CODEGEN_TOOLS_LIMITS_H

// Limits numsim_matlaw puts on its own run: wall-clock time and memory.

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#define NUMSIM_MATLAW_HAS_RLIMIT 1
#endif

namespace numsim_matlaw {

// Ends the process with `exit_code` when the time is up. Nothing has been
// written to the output directory by then: the watchdog is disarmed before
// the first file is.
class watchdog {
public:
  // `on_expiry` runs in the watchdog thread right before the process ends.
  watchdog(double seconds, int exit_code, void (*on_expiry)(void *),
           void *context)
      : m_thread([=, this] {
          std::unique_lock lock(m_mutex);
          auto const limit = std::chrono::duration<double>(seconds);
          if (m_done.wait_for(lock, limit, [this] { return m_disarmed; })) return;
          on_expiry(context);
          std::fflush(nullptr);
          std::_Exit(exit_code);
        }) {}

  watchdog(watchdog const &) = delete;
  watchdog &operator=(watchdog const &) = delete;

  ~watchdog() { disarm(); }

  void disarm() {
    {
      std::lock_guard lock(m_mutex);
      m_disarmed = true;
    }
    m_done.notify_all();
    if (m_thread.joinable()) m_thread.join();
  }

private:
  std::mutex m_mutex;
  std::condition_variable m_done;
  bool m_disarmed = false;
  std::thread m_thread; // last: it uses the members above
};

// True when the platform and the build let the tool cap its own memory.
[[nodiscard]] inline bool memory_limit_supported() {
#if defined(NUMSIM_MATLAW_HAS_RLIMIT) && !defined(__SANITIZE_ADDRESS__)
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
  return false;
#endif
#endif
  return true;
#else
  return false;
#endif
}

// Caps the address space of the process; an allocation beyond it fails.
inline void limit_memory(unsigned long megabytes) {
#if defined(NUMSIM_MATLAW_HAS_RLIMIT)
  if (!memory_limit_supported() || megabytes == 0) return;
  rlimit limit{};
  if (getrlimit(RLIMIT_AS, &limit) != 0) return;
  rlim_t const wanted = static_cast<rlim_t>(megabytes) * 1024U * 1024U;
  if (limit.rlim_max != RLIM_INFINITY && wanted > limit.rlim_max) return;
  limit.rlim_cur = wanted;
  (void)setrlimit(RLIMIT_AS, &limit);
#else
  (void)megabytes;
#endif
}

// Takes the cap back, as far as the process may.
inline void lift_memory_limit() {
#if defined(NUMSIM_MATLAW_HAS_RLIMIT)
  rlimit limit{};
  if (getrlimit(RLIMIT_AS, &limit) != 0) return;
  limit.rlim_cur = limit.rlim_max;
  (void)setrlimit(RLIMIT_AS, &limit);
#endif
}

} // namespace numsim_matlaw

#endif // NUMSIM_CODEGEN_TOOLS_LIMITS_H
