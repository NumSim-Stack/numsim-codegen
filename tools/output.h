#ifndef NUMSIM_CODEGEN_TOOLS_OUTPUT_H
#define NUMSIM_CODEGEN_TOOLS_OUTPUT_H

// Writes the files of one run below a directory: all of them or none, and
// none anywhere else.

#include <filesystem>
#include <string>
#include <vector>

namespace numsim_matlaw {

struct output_file {
  std::filesystem::path relative; // below the output directory
  std::string contents;
};

enum class write_status { ok, exists, failed };

struct write_result {
  write_status status = write_status::ok;
  std::string message; // for exists and failed
};

// `force` replaces files that exist; without it a file that exists, or that
// another run publishes first, is `exists` and nothing is written. A file
// whose name differs from an existing one only in case is refused either way.
//
// Each file is written to a new temporary beside its place and moved there
// when all are complete; a failure, also running out of memory (passed on as
// std::bad_alloc), takes back what the run created and restores what it
// replaced. On POSIX systems runs on one directory take turns (an advisory
// lock on it), and SIGINT, SIGTERM, SIGHUP and SIGQUIT wait until the files
// are in place or taken back.
[[nodiscard]] write_result write_outputs(std::filesystem::path const &root,
                                         std::vector<output_file> const &files,
                                         bool force);

} // namespace numsim_matlaw

#endif // NUMSIM_CODEGEN_TOOLS_OUTPUT_H
