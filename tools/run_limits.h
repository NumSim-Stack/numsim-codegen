#ifndef NUMSIM_CODEGEN_TOOLS_RUN_LIMITS_H
#define NUMSIM_CODEGEN_TOOLS_RUN_LIMITS_H

// Limits numsim_matlaw puts on its own run: wall-clock time and memory.

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

#include <string_view>

#if defined(__unix__) || defined(__APPLE__)
#include <csignal>
#include <fcntl.h>
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>
#define NUMSIM_MATLAW_HAS_RLIMIT 1
#elif defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#endif

// RLIMIT_AS is enforced on Linux; macOS accepts it and ignores it.
#if defined(NUMSIM_MATLAW_HAS_RLIMIT) && !defined(__APPLE__)
#define NUMSIM_MATLAW_HAS_AS_LIMIT 1
#endif

namespace numsim_matlaw {

// Plain writes that allocate nothing, for the watchdog thread.
inline constexpr int standard_error = 2;

inline void write_all(int fd, std::string_view text) {
  while (!text.empty()) {
#if defined(_WIN32)
    int const n = ::_write(fd, text.data(), static_cast<unsigned>(text.size()));
#else
    auto const n = ::write(fd, text.data(), text.size());
#endif
    if (n <= 0) return;
    text.remove_prefix(static_cast<std::size_t>(n));
  }
}

// Writes `text` to the file at `path`, replacing what it held.
inline bool replace_file(std::string const &path, std::string_view text) {
#if defined(_WIN32)
  int const fd = ::_open(path.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY,
                         _S_IREAD | _S_IWRITE);
#else
  int const fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                        0666);
#endif
  if (fd < 0) return false;
  write_all(fd, text);
#if defined(_WIN32)
  return ::_close(fd) == 0;
#else
  return ::close(fd) == 0;
#endif
}

// Ends the process with `exit_code` when the time is up. Nothing has been
// written to the output directory by then: the watchdog is disarmed before
// the first file is.
class watchdog {
public:
  // `on_expiry` runs in the watchdog thread right before the process ends; it
  // must not allocate, as the memory limit may be exhausted by then.
  watchdog(double seconds, int exit_code, void (*on_expiry)(void *),
           void *context)
      : m_thread([=, this] {
#if defined(NUMSIM_MATLAW_HAS_RLIMIT)
          // Signals are for the thread that may hold them back.
          sigset_t all;
          sigfillset(&all);
          pthread_sigmask(SIG_BLOCK, &all, nullptr);
#endif
          std::unique_lock lock(m_mutex);
          auto const limit = std::chrono::duration<double>(seconds);
          if (m_done.wait_for(lock, limit, [this] { return m_disarmed; })) return;
          on_expiry(context);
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

// True when the platform and the build let the tool cap its own memory:
// sanitizers reserve address space of their own and break an address cap.
[[nodiscard]] inline bool memory_limit_supported() {
#if !defined(NUMSIM_MATLAW_HAS_AS_LIMIT)
  return false;
#elif defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
  return false;
#else
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer) || __has_feature(hwaddress_sanitizer)
  return false;
#endif
#endif
  return true;
#endif
}

// Caps the address space of the process; an allocation beyond it fails.
class memory_cap {
public:
  // Applies nothing for 0, where the platform has no cap, and for a request
  // above the hard limit of the process.
  explicit memory_cap(unsigned long megabytes) {
#if defined(NUMSIM_MATLAW_HAS_AS_LIMIT)
    if (!memory_limit_supported() || megabytes == 0) return;
    rlimit limit{};
    if (getrlimit(RLIMIT_AS, &limit) != 0) return;
    rlim_t const wanted = static_cast<rlim_t>(megabytes) * 1024U * 1024U;
    if (limit.rlim_max != RLIM_INFINITY && wanted > limit.rlim_max) return;
    m_before = limit.rlim_cur;
    limit.rlim_cur = wanted;
    m_applied = setrlimit(RLIMIT_AS, &limit) == 0;
#else
    (void)megabytes;
#endif
  }

  [[nodiscard]] bool applied() const { return m_applied; }

  // Gives back the soft limit the process had before.
  void lift() {
#if defined(NUMSIM_MATLAW_HAS_AS_LIMIT)
    if (!m_applied) return;
    rlimit limit{};
    if (getrlimit(RLIMIT_AS, &limit) != 0) return;
    limit.rlim_cur = m_before;
    if (setrlimit(RLIMIT_AS, &limit) == 0) m_applied = false;
#endif
  }

private:
#if defined(NUMSIM_MATLAW_HAS_AS_LIMIT)
  rlim_t m_before = 0;
#endif
  bool m_applied = false;
};

} // namespace numsim_matlaw

#endif // NUMSIM_CODEGEN_TOOLS_RUN_LIMITS_H
