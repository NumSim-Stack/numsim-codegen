#ifndef NUMSIM_CODEGEN_SRC_MATLAW_TYPING_H
#define NUMSIM_CODEGEN_SRC_MATLAW_TYPING_H

// What the expressions of a law are: scalars, tensors, scalar functions of a
// tensor. The TensCAS parser decides it.

#include "expression.h"

#include <numsim_tenscas/numsim_tenscas.h>

#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace numsim::codegen::matlaw::detail {

using scalar_h = tenscas::expression_holder<tenscas::scalar_expression>;
using tensor_h = tenscas::expression_holder<tenscas::tensor_expression>;
using t2s_h = tenscas::expression_holder<tenscas::tensor_to_scalar_expression>;
using value = std::variant<scalar_h, tensor_h, t2s_h>;

// Every tensor of a version 1 law is 3x3.
inline constexpr std::size_t tensor_dim = 3;
inline constexpr std::size_t tensor_rank = 2;

// True for an expression that is zero whatever its leaves are.
[[nodiscard]] bool is_zero(value const &v);

// A name an expression uses: what it stands for, and a number that names it
// to the parser, which sees no name of a law.
struct bound_name {
  std::string_view name;
  std::size_t id;
  value const *expr;
  bool zero;
};

// Types the expression over `names` (sorted by name, complete) and gives it
// in `out`, or the mistake: wrong operand types and argument counts, a
// division by an expression that is zero, a function of a tensor the target
// cannot generate.
[[nodiscard]] std::optional<lex_error>
type_expression(std::string_view text, std::vector<token> const &tokens,
                syntax_tree const &tree, std::vector<bound_name> const &names,
                value &out);

} // namespace numsim::codegen::matlaw::detail

#endif // NUMSIM_CODEGEN_SRC_MATLAW_TYPING_H
