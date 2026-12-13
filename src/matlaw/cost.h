#ifndef NUMSIM_CODEGEN_SRC_MATLAW_COST_H
#define NUMSIM_CODEGEN_SRC_MATLAW_COST_H

// A coarse estimate of what a law costs to generate: the size of the second
// derivative of its energy, counted in operations on the expression written
// out as a tree. It is a heuristic that errs on the high side: it knows
// neither simplification nor shared subexpressions.

#include "expression.h"

#include <functional>
#include <string_view>
#include <vector>

namespace numsim::codegen::matlaw::detail {

struct cost {
  double size = 1.0;   // of the expression
  double first = 0.0;  // of its derivative with respect to F
  double second = 0.0; // of its second derivative
  bool varies = false; // depends on F
};

// `name_cost` gives the cost of what a name stands for.
[[nodiscard]] cost
estimate_cost(std::string_view s, std::vector<token> const &tokens,
              syntax_tree const &tree,
              std::function<cost(std::string_view)> const &name_cost);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_COST_H
