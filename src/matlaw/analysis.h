#ifndef NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H
#define NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H

#include "detail.h"

namespace numsim::codegen::matlaw::detail {

// Names, limits and the shape of every expression of a law. Returns true if
// there is no error. `where` may be null (a law built in code).
[[nodiscard]] bool analyze(law const &document, origins const *where,
                           sink &out);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H
