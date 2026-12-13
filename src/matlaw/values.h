#ifndef NUMSIM_CODEGEN_SRC_MATLAW_VALUES_H
#define NUMSIM_CODEGEN_SRC_MATLAW_VALUES_H

// The numbers a law computes, judged on the numsim-cas trees themselves: what
// the generated code would compute whatever F is must be a finite number. The
// checks on the text see constants as written; numsim-cas reorders, merges and
// cancels afterwards, and only its trees show what is generated.

#include "typing.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace numsim::codegen::matlaw::detail {

struct value_problem {
  std::string_view code; // non-finite-constant or division-by-zero
  std::string message;
};

// Walks numsim-cas trees and evaluates every subtree without F and without a
// parameter. A node met in an earlier call is not walked again, so the trees
// of a law can be checked one expression after the other.
class value_check {
public:
  // `parameters` with their default values, `input` the tensor F. The walk
  // also evaluates what depends on the parameters at their defaults (a
  // warning when that is not finite) and evaluates divisors, logarithms and
  // inverses that depend on F at a few integer-valued F (an error when they
  // are exactly zero at every one of them, a warning when they are so with
  // the parameters at their defaults).
  value_check(std::vector<std::pair<scalar_h, double>> parameters,
              tensor_h input);
  ~value_check();
  value_check(value_check const &) = delete;
  value_check &operator=(value_check const &) = delete;

  // The first problem in `v`, innermost first.
  [[nodiscard]] std::optional<value_problem> check(value const &v);

  // A subexpression of `v` that is not a finite number at the defaults of the
  // parameters, as a message; set by the last check().
  [[nodiscard]] std::optional<std::string> const &default_problem() const;

  // Distinct nodes walked so far.
  [[nodiscard]] std::size_t nodes() const;

private:
  struct walker;
  std::unique_ptr<walker> m_walker;
};

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_VALUES_H
