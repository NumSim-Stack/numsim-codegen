#include "output.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <system_error>

namespace numsim_matlaw {

namespace fs = std::filesystem;

namespace {

std::string lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

bool write_file(fs::path const &path, std::string const &contents) {
  std::ofstream os(path, std::ios::binary | std::ios::trunc);
  if (!os) return false;
  os.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  os.flush();
  return static_cast<bool>(os);
}

// An entry of `directory` that is `name` but for the case of its letters.
std::string case_twin(fs::path const &directory, std::string const &name) {
  std::error_code ec;
  for (fs::directory_iterator it(directory, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::string const entry = it->path().filename().string();
    if (entry != name && lower(entry) == lower(name)) return entry;
  }
  return {};
}

} // namespace

write_result write_outputs(fs::path const &root,
                           std::vector<output_file> const &files, bool force) {
  std::error_code ec;
  auto const exists = [&](fs::path const &p) {
    return fs::exists(fs::symlink_status(p, ec));
  };

  // Look first: nothing is created before every path is known to be good.
  if (exists(root) && !fs::is_directory(root, ec))
    return {write_status::failed, root.string() + " is not a directory"};
  std::vector<fs::path> missing; // directories to create, outermost first
  for (auto const &f : files) {
    fs::path directory = root;
    for (auto const &part : f.relative.parent_path()) {
      directory /= part;
      auto const status = fs::symlink_status(directory, ec);
      if (!fs::exists(status)) {
        if (std::find(missing.begin(), missing.end(), directory) == missing.end())
          missing.push_back(directory);
      } else if (fs::is_symlink(status) || !fs::is_directory(status)) {
        // A link below the output directory could lead the write elsewhere.
        return {write_status::failed,
                directory.string() + " is not a plain directory"};
      }
    }
    fs::path const path = root / f.relative;
    std::string const name = path.filename().string();
    if (auto const twin = case_twin(path.parent_path(), name); !twin.empty())
      return {write_status::exists,
              (path.parent_path() / twin).string() + " exists and differs from " +
                  name + " only in case"};
    if (exists(path) && !force)
      return {write_status::exists,
              path.string() + " exists; pass --force to replace it"};
    if (fs::is_directory(fs::symlink_status(path, ec)))
      return {write_status::failed, path.string() + " is a directory"};
  }

  std::vector<fs::path> created; // to take back on failure, in order
  std::vector<fs::path> temporaries;
  auto const fail = [&](std::string message) {
    for (auto const &t : temporaries) fs::remove(t, ec);
    for (auto it = created.rbegin(); it != created.rend(); ++it)
      fs::remove(*it, ec);
    return write_result{write_status::failed, std::move(message)};
  };

  if (!exists(root)) {
    // What is created here is taken back on failure.
    fs::path first_missing = root;
    while (first_missing.has_parent_path() &&
           first_missing.parent_path() != first_missing &&
           !exists(first_missing.parent_path()))
      first_missing = first_missing.parent_path();
    fs::create_directories(root, ec);
    if (ec) return fail("cannot create " + root.string() + ": " + ec.message());
    for (fs::path p = root;; p = p.parent_path()) {
      created.insert(created.begin(), p);
      if (p == first_missing) break;
    }
  }
  for (auto const &directory : missing) {
    if (!fs::create_directory(directory, ec) || ec)
      return fail("cannot create " + directory.string());
    created.push_back(directory);
  }

  // Each file is written beside its place and moved there when all are done.
  for (auto const &f : files) {
    fs::path const path = root / f.relative;
    fs::path const temporary =
        path.parent_path() / ("." + path.filename().string() + ".tmp");
    fs::remove(temporary, ec);
    temporaries.push_back(temporary);
    if (!write_file(temporary, f.contents))
      return fail("cannot write below " + path.parent_path().string());
  }
  for (std::size_t i = 0; i < files.size(); ++i) {
    fs::rename(temporaries[i], root / files[i].relative, ec);
    if (ec)
      return fail("cannot write " + (root / files[i].relative).string() + ": " +
                  ec.message());
  }
  return {};
}

} // namespace numsim_matlaw
