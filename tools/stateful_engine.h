#pragma once

#include "output.h"
#include <numsim_codegen/matlaw/document.h>
#include <optional>

namespace numsim_matlaw {
struct stateful_options {
  bool inspect = false;
  std::optional<std::string> scheme;
  std::vector<std::string> tangents;
  std::vector<std::string> equations;
};

struct stateful_artifact {
  std::vector<numsim::codegen::matlaw::diagnostic> diagnostics;
  std::vector<output_file> files;
};

std::string stateful_capabilities();
stateful_artifact compile_stateful(std::string_view text,
                                   std::string const &file,
                                   std::string const &target,
                                   stateful_options const &options);
} // namespace numsim_matlaw
