#ifndef NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H
#define NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H

#include "detail.h"

namespace numsim::codegen::matlaw::detail {

// The header, the parameters and the declared names of a law. Returns true if
// there is no error.
[[nodiscard]] bool analyze(law const &document, sink &out);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H
