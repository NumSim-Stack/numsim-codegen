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

// `force` replaces files that exist. A file whose name differs from an
// existing one only in case is refused either way.
[[nodiscard]] write_result write_outputs(std::filesystem::path const &root,
                                         std::vector<output_file> const &files,
                                         bool force);

} // namespace numsim_matlaw

#endif // NUMSIM_CODEGEN_TOOLS_OUTPUT_H
