#ifndef NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H
#define NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H

#include "detail.h"
#include "typing.h"

#include <optional>
#include <string_view>

namespace numsim::codegen::matlaw::detail {

// Where the leaves of the energy come from: the parameters and the input.
class leaf_source {
public:
  virtual ~leaf_source() = default;
  [[nodiscard]] virtual scalar_h parameter(matlaw::parameter const &p) = 0;
  [[nodiscard]] virtual tensor_h input() = 0;
  virtual void definition(matlaw::definition const &, value const &) {}
  [[nodiscard]] virtual std::string_view input_name() const = 0;
};

// Names, limits and every expression of a law. Returns the energy over the
// leaves of `leaves` (plain symbols when null) if there is no error. `where`
// may be null (a law built in code).
[[nodiscard]] std::optional<t2s_h> analyze(law const &document,
                                           origins const *where, sink &out,
                                           leaf_source *leaves);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_ANALYSIS_H
