// Multi-recipe, multi-target generator driven by the registry in
// `examples/recipe_registry.h`. Iterates every registered recipe and
// emits its source via the target selected on argv.
//
// Usage:
//   ./recipe_registry_gen <out-dir> <target: numsim_material|standalone|moose|calculix>
//
// Exit codes: 0 ok (skips allowed), 1 usage/unknown target, 2 write failure,
// 3 no recipe could be emitted.
//
// Files land under <out-dir>/<install_subdir>/<filename> following the
// target's install convention (e.g. include/materials/<Name>.h for MOOSE).

#include "recipe_registry.h"

#include <numsim_codegen/targets/target_factory.h>

#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

namespace fs = std::filesystem;

namespace {

// Write an emitted file to disk. Returns true on success; on failure
// (directory-create error, file-open error, or write error) prints the
// path + error to stderr and returns false. The caller should propagate
// a non-zero exit code so a missing recipe doesn't go silently to /dev/null.
[[nodiscard]] bool write_file(fs::path const &out_dir,
                              numsim::codegen::EmittedFile const &f) {
  auto path = out_dir;
  if (!f.install_subdir.empty()) path /= f.install_subdir;
  path /= f.filename;

  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  if (ec) {
    std::cerr << "create_directories failed for " << path.parent_path()
              << ": " << ec.message() << "\n";
    return false;
  }

  std::ofstream os(path);
  if (!os) {
    std::cerr << "open failed: " << path << "\n";
    return false;
  }
  os << f.contents;
  if (!os) {
    std::cerr << "write failed: " << path << "\n";
    return false;
  }

  std::cout << "  wrote " << path << "\n";
  return true;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0]
              << " <out-dir> <target: numsim_material|standalone|moose>\n";
    return 1;
  }
  fs::path const out_dir = argv[1];
  std::string const target_kind = argv[2];

  // The library's name-keyed factory (throws on an unknown name).
  std::unique_ptr<numsim::codegen::Target> target;
  try {
    target = numsim::codegen::make_target(target_kind);
  } catch (std::exception const &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }

  int exit_code = 0;
  std::size_t emitted = 0;
  std::size_t skipped = 0;
  for (auto const &entry : numsim::examples::registry()) {
    auto model = entry.build();
    // Capability query BEFORE emit (#137): a recipe outside the target's
    // scope is reported and skipped, so one unsupported recipe cannot abort
    // the rest of the catalogue (#135). Deliberately NO try/catch around
    // emit() — a recipe that passes can_emit but fails to emit is a defect,
    // and the crash keeps this generator useful as a loud smoke check.
    if (auto const supported = target->can_emit(model); !supported) {
      std::cout << entry.name << " -> " << target->target_name()
                << " SKIPPED (" << supported.error() << ")\n";
      ++skipped;
      continue;
    }
    std::cout << entry.name << " -> " << target->target_name() << "\n";
    ++emitted;
    for (auto const &file : target->emit(model)) {
      if (!write_file(out_dir, file)) {
        exit_code = 2;
      }
    }
  }
  // Summary on stdout; exit 3 when NOTHING could be emitted so a CI step
  // cannot mistake an all-skipped run for success (a partial skip is fine).
  std::cout << emitted << " emitted, " << skipped << " skipped\n";
  if (emitted == 0) {
    std::cerr << "no recipe in the catalogue could be emitted via '"
              << target_kind << "'\n";
    return 3;
  }
  return exit_code;
}
