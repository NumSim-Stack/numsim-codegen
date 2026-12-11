#include "output.h"

#include <algorithm>
#include <optional>
#include <system_error>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace numsim_matlaw {

namespace fs = std::filesystem;

namespace {

// Attempts at a free temporary name before giving up.
constexpr int name_attempts = 100;

bool occupied(fs::path const &p) {
  std::error_code ec;
  return fs::exists(fs::symlink_status(p, ec));
}

// Every path is checked before anything is created. `missing` receives the
// directories below `root` to create, outermost first.
std::optional<write_result> inspect(fs::path const &root,
                                    std::vector<output_file> const &files,
                                    std::vector<fs::path> &missing) {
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
    if (occupied(path))
      return write_result{write_status::exists, path.string() + " exists"};
    if (fs::is_directory(fs::symlink_status(path, ec)))
      return write_result{write_status::failed,
                          path.string() + " is a directory"};
  }
  return std::nullopt;
}

#if defined(_WIN32)

unsigned long process_id() { return GetCurrentProcessId(); }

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

#else

unsigned long process_id() { return static_cast<unsigned long>(getpid()); }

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
    bool done = false;
  };
  std::vector<entry> directories; // created, outermost first
  std::vector<entry> temporaries; // created and not yet moved
  std::vector<entry> files;       // moved into place, in order

  // Never allocates: it may run because memory ran out.
  void take_back() noexcept {
    std::error_code ec;
    for (auto it = files.rbegin(); it != files.rend(); ++it)
      if (it->done) fs::remove(it->path, ec);
    for (auto const &t : temporaries)
      if (t.done) fs::remove(t.path, ec);
    for (auto it = directories.rbegin(); it != directories.rend(); ++it)
      if (it->done) fs::remove(it->path, ec); // only when empty
    files.clear();
    temporaries.clear();
    directories.clear();
  }
};

write_result write_all(fs::path const &root,
                       std::vector<output_file> const &files, journal &done) {
  std::error_code ec;
  // Another run may have written since the first look.
  std::vector<fs::path> missing;
  if (auto problem = inspect(root, files, missing)) return *problem;
  for (auto const &directory : missing) {
    auto &d = done.directories.emplace_back(journal::entry{directory, false});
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
        journal::entry{root / files[i].relative, false});
    auto &temporary = done.temporaries[i];
    auto const status = move_new(temporary.path, f.path);
    if (status == move_status::taken)
      return {write_status::exists,
              f.path.string() + " was written by another run"};
    if (status != move_status::moved)
      return {write_status::failed, "cannot write " + f.path.string()};
    f.done = true;
    temporary.done = false;
  }
  return {};
}

} // namespace

write_result write_outputs(fs::path const &root,
                           std::vector<output_file> const &files) {
  // Look first: nothing is created before every path is known to be good.
  std::vector<fs::path> missing;
  if (auto problem = inspect(root, files, missing)) return *problem;

  journal done;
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
        done.directories.push_back({*it, false});
      for (auto &d : done.directories) {
        // Another run may create it at the same time: then it is not ours.
        d.done = fs::create_directory(d.path, ec);
        if (ec) {
          done.take_back();
          return {write_status::failed, "cannot create " + root.string()};
        }
      }
    }
    auto result = write_all(root, files, done);
    if (result.status != write_status::ok) done.take_back();
    return result;
  } catch (...) {
    done.take_back();
    throw;
  }
}

} // namespace numsim_matlaw
