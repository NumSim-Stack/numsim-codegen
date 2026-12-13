#include "output.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <optional>
#include <system_error>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace numsim_matlaw {

namespace fs = std::filesystem;

namespace {

// How long a run waits for another run on the same directory.
constexpr auto lock_patience = std::chrono::seconds(30);

// Attempts at a free temporary name before giving up.
constexpr int name_attempts = 100;

std::string lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

// An entry of `directory` that is `name` but for the case of its letters.
std::string case_twin(fs::path const &directory, std::string const &name) {
  std::string const wanted = lower(name);
#if defined(_WIN32)
  std::error_code ec;
  for (fs::directory_iterator it(directory, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::string const entry = it->path().filename().string();
    if (entry != name && lower(entry) == wanted) return entry;
  }
#else
  // Not fs::directory_iterator: libstdc++ ends the program when it runs out
  // of memory there.
  DIR *const d = ::opendir(directory.c_str());
  if (!d) return {};
  std::string found;
  try {
    while (dirent const *e = ::readdir(d)) {
      std::string const entry = e->d_name;
      if (entry != name && lower(entry) == wanted) {
        found = entry;
        break;
      }
    }
  } catch (...) {
    ::closedir(d);
    throw;
  }
  ::closedir(d);
  return found;
#endif
  return {};
}

bool occupied(fs::path const &p) {
  std::error_code ec;
  return fs::exists(fs::symlink_status(p, ec));
}

// Every path is checked before anything is created. `missing` receives the
// directories below `root` to create, outermost first.
std::optional<write_result> inspect(fs::path const &root,
                                    std::vector<output_file> const &files,
                                    bool force, std::vector<fs::path> &missing) {
  std::error_code ec;
  missing.clear();
  if (occupied(root) && !fs::is_directory(root, ec))
    return write_result{write_status::failed,
                        root.string() + " is not a directory"};
  for (auto const &f : files) {
    fs::path directory = root;
    for (auto const &part : f.relative.parent_path()) {
      directory /= part;
      auto const status = fs::symlink_status(directory, ec);
      if (!fs::exists(status)) {
        if (std::find(missing.begin(), missing.end(), directory) ==
            missing.end())
          missing.push_back(directory);
      } else if (fs::is_symlink(status) || !fs::is_directory(status)) {
        // A link below the output directory could lead the write elsewhere.
        return write_result{write_status::failed,
                            directory.string() + " is not a plain directory"};
      }
    }
    fs::path const path = root / f.relative;
    std::string const name = path.filename().string();
    if (auto const twin = case_twin(path.parent_path(), name); !twin.empty())
      return write_result{write_status::exists,
                          (path.parent_path() / twin).string() +
                              " exists and differs from " + name +
                              " only in case"};
    if (occupied(path) && !force)
      return write_result{write_status::exists,
                          path.string() + " exists; pass --force to replace it"};
    if (fs::is_directory(fs::symlink_status(path, ec)))
      return write_result{write_status::failed,
                          path.string() + " is a directory"};
  }
  return std::nullopt;
}

#if defined(_WIN32)

unsigned long process_id() { return GetCurrentProcessId(); }

// Without an advisory lock: runs on one directory are kept apart by the
// moves that never replace a file (without --force).
class directory_lock {
public:
  bool acquire(fs::path const &) { return true; }
};

class signal_hold {
public:
  signal_hold() {} // console signals are not held on Windows
};

enum class create_status { created, taken, failed };

create_status create_file(fs::path const &path, std::string const &contents) {
  HANDLE const h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr,
                               CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE)
    return GetLastError() == ERROR_FILE_EXISTS ||
                   GetLastError() == ERROR_ALREADY_EXISTS
               ? create_status::taken
               : create_status::failed;
  std::size_t done = 0;
  bool ok = true;
  while (ok && done < contents.size()) {
    DWORD const chunk = static_cast<DWORD>(
        std::min<std::size_t>(contents.size() - done, 1U << 30));
    DWORD written = 0;
    ok = WriteFile(h, contents.data() + done, chunk, &written, nullptr) != 0;
    done += written;
  }
  ok = CloseHandle(h) != 0 && ok;
  if (!ok) DeleteFileW(path.c_str());
  return ok ? create_status::created : create_status::failed;
}

enum class move_status { moved, taken, failed };

move_status move_new(fs::path const &from, fs::path const &to) {
  if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_WRITE_THROUGH) != 0)
    return move_status::moved;
  auto const error = GetLastError();
  return error == ERROR_ALREADY_EXISTS || error == ERROR_FILE_EXISTS
             ? move_status::taken
             : move_status::failed;
}

// Keeps the entry at `path` under `backup`; false if that name is taken.
bool keep_aside(fs::path const &path, fs::path const &backup) {
  return MoveFileExW(path.c_str(), backup.c_str(), 0) != 0;
}

#else

unsigned long process_id() { return static_cast<unsigned long>(getpid()); }

// An advisory lock on the output directory, held until destruction.
class directory_lock {
public:
  directory_lock() = default;
  directory_lock(directory_lock const &) = delete;
  directory_lock &operator=(directory_lock const &) = delete;
  ~directory_lock() {
    if (m_fd >= 0) ::close(m_fd); // releases the lock
  }

  // False when the lock cannot be had in time. A directory that cannot be
  // opened for reading, or a file system without locks, is run without one:
  // the moves that never replace a file still keep runs without --force apart.
  bool acquire(fs::path const &directory) {
    auto const deadline = std::chrono::steady_clock::now() + lock_patience;
    for (int attempt = 0; attempt < 5; ++attempt) {
      m_fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
      if (m_fd < 0) return errno == EACCES;
      while (::flock(m_fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == ENOLCK || errno == EOPNOTSUPP || errno == ENOSYS ||
            errno == EINVAL) {
          release();
          return true;
        }
        if ((errno != EWOULDBLOCK && errno != EINTR) ||
            std::chrono::steady_clock::now() > deadline) {
          release();
          return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      // Another run may have removed the directory and made a new one.
      if (names_same_directory(directory)) return true;
      release();
    }
    return false;
  }

private:
  void release() {
    ::close(m_fd);
    m_fd = -1;
  }

  bool names_same_directory(fs::path const &directory) const {
    struct stat held{}, named{};
    return ::fstat(m_fd, &held) == 0 && ::stat(directory.c_str(), &named) == 0 &&
           held.st_dev == named.st_dev && held.st_ino == named.st_ino;
  }

  int m_fd = -1;
};

// Holds back the signals that end a run while files are put in place.
class signal_hold {
public:
  signal_hold() {
    sigset_t held;
    sigemptyset(&held);
    for (int const s : {SIGINT, SIGTERM, SIGHUP, SIGQUIT}) sigaddset(&held, s);
    m_active = pthread_sigmask(SIG_BLOCK, &held, &m_before) == 0;
  }
  signal_hold(signal_hold const &) = delete;
  signal_hold &operator=(signal_hold const &) = delete;
  ~signal_hold() {
    if (m_active) pthread_sigmask(SIG_SETMASK, &m_before, nullptr);
  }

private:
  sigset_t m_before{};
  bool m_active = false;
};

enum class create_status { created, taken, failed };

// A new file: an entry that exists, a link included, is never opened.
create_status create_file(fs::path const &path, std::string const &contents) {
  int const fd = ::open(path.c_str(),
                        O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                        0666);
  if (fd < 0)
    return errno == EEXIST ? create_status::taken : create_status::failed;
  std::size_t done = 0;
  bool ok = true;
  while (ok && done < contents.size()) {
    auto const n = ::write(fd, contents.data() + done, contents.size() - done);
    if (n < 0 && errno == EINTR) continue;
    ok = n > 0;
    if (ok) done += static_cast<std::size_t>(n);
  }
  ok = ::close(fd) == 0 && ok;
  if (!ok) ::unlink(path.c_str());
  return ok ? create_status::created : create_status::failed;
}

enum class move_status { moved, taken, failed };

// Moves `from` to `to` unless `to` exists.
move_status move_new(fs::path const &from, fs::path const &to) {
#if defined(__linux__) && defined(RENAME_NOREPLACE)
  if (::renameat2(AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(),
                  RENAME_NOREPLACE) == 0)
    return move_status::moved;
  if (errno == EEXIST) return move_status::taken;
  if (errno != EINVAL && errno != ENOSYS) return move_status::failed;
#endif
  // A second name for the file, which link() refuses to put over another.
  if (::link(from.c_str(), to.c_str()) != 0)
    return errno == EEXIST ? move_status::taken : move_status::failed;
  ::unlink(from.c_str());
  return move_status::moved;
}

// Keeps the entry at `path` under `backup`; false if that name is taken. A
// second name keeps `path` in place until it is replaced.
bool keep_aside(fs::path const &path, fs::path const &backup) {
  if (::linkat(AT_FDCWD, path.c_str(), AT_FDCWD, backup.c_str(), 0) == 0)
    return true;
  if (errno == EEXIST) return false;
  return ::rename(path.c_str(), backup.c_str()) == 0; // no hard links here
}

#endif

// `.<file>.<process>-<n>.<suffix>` beside `path`.
fs::path beside(fs::path const &path, int n, char const *suffix) {
  return path.parent_path() /
         ("." + path.filename().string() + "." + std::to_string(process_id()) +
          "-" + std::to_string(n) + suffix);
}

// What a run did, to take back. Each step is entered before it is taken and
// marked when it succeeded, so that no allocation stands between a change on
// disk and its record.
struct journal {
  struct entry {
    fs::path path;
    fs::path backup; // what was at `path` before, if anything
    bool done = false;
  };
  std::vector<entry> directories; // created, outermost first
  std::vector<entry> temporaries; // created and not yet moved
  std::vector<entry> files;       // moved into place, in order

  // Never allocates: it may run because memory ran out.
  void take_back() noexcept {
    std::error_code ec;
    for (auto it = files.rbegin(); it != files.rend(); ++it) {
      if (!it->done) continue;
      if (it->backup.empty())
        fs::remove(it->path, ec);
      else
        fs::rename(it->backup, it->path, ec);
    }
    for (auto const &t : temporaries)
      if (t.done) fs::remove(t.path, ec);
    for (auto it = directories.rbegin(); it != directories.rend(); ++it)
      if (it->done) fs::remove(it->path, ec); // only when empty
    files.clear();
    temporaries.clear();
    directories.clear();
  }

  void forget_backups() noexcept {
    std::error_code ec;
    for (auto const &f : files)
      if (f.done && !f.backup.empty()) fs::remove(f.backup, ec);
  }
};

write_result write_locked(fs::path const &root,
                          std::vector<output_file> const &files, bool force,
                          journal &done) {
  std::error_code ec;
  // Another run may have written while this one waited for the lock.
  std::vector<fs::path> missing;
  if (auto problem = inspect(root, files, force, missing)) return *problem;
  for (auto const &directory : missing) {
    auto &d = done.directories.emplace_back(journal::entry{directory, {}, false});
    d.done = fs::create_directory(directory, ec) && !ec;
    if (!d.done)
      return {write_status::failed, "cannot create " + directory.string()};
  }

  // Each file is written to a new temporary beside its place.
  done.temporaries.reserve(files.size());
  for (auto const &f : files) {
    fs::path const path = root / f.relative;
    auto &t = done.temporaries.emplace_back();
    create_status status = create_status::taken;
    for (int n = 0; n < name_attempts && status == create_status::taken; ++n) {
      t.path = beside(path, n, ".tmp");
      status = create_file(t.path, f.contents);
    }
    t.done = status == create_status::created;
    if (!t.done)
      return {write_status::failed,
              "cannot write below " + path.parent_path().string()};
  }

  // Then all are moved into place.
  done.files.reserve(files.size());
  for (std::size_t i = 0; i < files.size(); ++i) {
    auto &f = done.files.emplace_back(
        journal::entry{root / files[i].relative, {}, false});
    auto &temporary = done.temporaries[i];
    if (!force || !occupied(f.path)) {
      auto const status = move_new(temporary.path, f.path);
      if (status == move_status::taken)
        return {write_status::exists,
                f.path.string() + " was written by another run; pass --force "
                                  "to replace it"};
      if (status != move_status::moved)
        return {write_status::failed, "cannot write " + f.path.string()};
      f.done = true;
      temporary.done = false;
      continue;
    }
    for (int n = 0; n < name_attempts && f.backup.empty(); ++n) {
      fs::path candidate = beside(f.path, n, ".old");
      if (!occupied(candidate) && keep_aside(f.path, candidate))
        f.backup = std::move(candidate);
    }
    if (f.backup.empty())
      return {write_status::failed, "cannot replace " + f.path.string()};
    fs::rename(temporary.path, f.path, ec);
    if (ec) {
      // The backup may have taken the place of the file: put it back.
      if (!occupied(f.path))
        fs::rename(f.backup, f.path, ec);
      else
        fs::remove(f.backup, ec);
      return {write_status::failed, "cannot write " + f.path.string()};
    }
    f.done = true;
    temporary.done = false;
  }
  return {};
}

} // namespace

write_result write_outputs(fs::path const &root,
                           std::vector<output_file> const &files, bool force) {
  // Look first: nothing is created before every path is known to be good.
  std::vector<fs::path> missing;
  if (auto problem = inspect(root, files, force, missing)) return *problem;

  // Held while files are changed, not while waiting for the lock.
  std::optional<signal_hold> held{std::in_place};
  journal done;
  directory_lock lock;
  try {
    std::error_code ec;
    if (!occupied(root)) {
      // What is created here is taken back on failure, outermost first.
      std::vector<fs::path> chain;
      for (fs::path p = root; !p.empty() && !occupied(p); p = p.parent_path()) {
        chain.push_back(p);
        if (p == p.parent_path()) break;
      }
      done.directories.reserve(chain.size());
      for (auto it = chain.rbegin(); it != chain.rend(); ++it)
        done.directories.push_back({*it, {}, false});
      for (auto &d : done.directories) {
        // Another run may create it at the same time: then it is not ours.
        d.done = fs::create_directory(d.path, ec);
        if (ec) {
          done.take_back();
          return {write_status::failed, "cannot create " + root.string()};
        }
      }
    }
    held.reset();
    bool const locked = lock.acquire(root);
    held.emplace();
    if (!locked) {
      done.take_back();
      return {write_status::failed,
              "cannot lock " + root.string() + " against other runs"};
    }
    auto result = write_locked(root, files, force, done);
    if (result.status != write_status::ok) {
      done.take_back();
      return result;
    }
    done.forget_backups();
    return result;
  } catch (...) {
    done.take_back();
    throw;
  }
}

} // namespace numsim_matlaw
