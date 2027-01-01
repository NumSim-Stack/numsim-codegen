#ifndef NUMSIM_CODEGEN_PHYSICS_IR_PARTIAL_H
#define NUMSIM_CODEGEN_PHYSICS_IR_PARTIAL_H

#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>
#include <numsim_codegen/physics_ir/material.h>

#include <limits>
#include <stdexcept>
#include <type_traits>

namespace numsim::codegen::physics_ir {

// A conservative structural proof, never a numerical tolerance test. CAS
// construction performs cancellation; expressions not reduced to a known zero
// remain potentially nonzero. An empty holder is not a proof of zero.
inline bool proven_zero(expression const &result) {
  return std::visit(
      [](auto const &value) -> bool {
        using T = std::decay_t<decltype(value)>;
        if (!value.is_valid())
          return false;
        if constexpr (std::is_same_v<T, scalar>) {
          auto number = tenscas::get_scalar_number(value);
          return number && *number == tenscas::scalar_number{0};
        } else if constexpr (std::is_same_v<T, tensor>) {
          return tenscas::is_same<tenscas::tensor_zero>(value);
        } else {
          if (tenscas::is_same<tenscas::tensor_to_scalar_zero>(value))
            return true;
          if (tenscas::is_same<tenscas::tensor_to_scalar_scalar_wrapper>(value))
            return proven_zero(expression{
                value.template get<tenscas::tensor_to_scalar_scalar_wrapper>()
                    .expr()});
          return false;
        }
      },
      result);
}

// Partial derivative with all other material ports held fixed. Inputs must be
// independent scalar/tensor symbols. A tensor argument appends its indices to
// the output's indices; a scalar argument leaves the output shape unchanged.
// This includes rank-1 gradient/flux ports as well as rank-2 strain/stress.
inline expression partial(expression const &output, expression const &input) {
  return std::visit(
      [](auto const &value, auto const &arg) -> expression {
        using V = std::decay_t<decltype(value)>;
        using A = std::decay_t<decltype(arg)>;
        if (!value.is_valid())
          throw std::invalid_argument(
              "partial: output is an empty CAS expression");
        if (!arg.is_valid())
          throw std::invalid_argument(
              "partial: input is an empty CAS expression");
        if constexpr (std::is_same_v<A, potential>) {
          throw std::invalid_argument(
              "partial: tensor-to-scalar input is unsupported; expected an "
              "independent scalar or tensor symbol");
        } else {
          if constexpr (std::is_same_v<A, scalar>) {
            if (!tenscas::is_same<tenscas::scalar>(arg))
              throw std::invalid_argument(
                  "partial: scalar input must be an independent scalar symbol");
          } else {
            if (!tenscas::is_same<tenscas::tensor>(arg))
              throw std::invalid_argument(
                  "partial: tensor input must be an independent tensor symbol");
            if (arg.get().dim() == 0 || arg.get().rank() == 0)
              throw std::invalid_argument("partial: tensor input must have "
                                          "positive dimension and rank");
          }
          if constexpr (std::is_same_v<V, tensor>) {
            if (value.get().dim() == 0 || value.get().rank() == 0)
              throw std::invalid_argument("partial: tensor output must have "
                                          "positive dimension and rank");
            if constexpr (std::is_same_v<A, tensor>) {
              if (value.get().dim() != arg.get().dim())
                throw std::invalid_argument(
                    "partial: tensor output and input dimensions differ");
              if (value.get().rank() >
                  std::numeric_limits<std::size_t>::max() - arg.get().rank())
                throw std::invalid_argument(
                    "partial: derivative tensor rank overflows");
            }
          }
          try {
            if constexpr (std::is_same_v<V, scalar> &&
                          std::is_same_v<A, tensor>) {
              // Pure scalar expressions cannot contain tensor dependencies.
              return tenscas::make_expression<tenscas::tensor_zero>(arg.get().dim(),
                                                            arg.get().rank());
            } else {
              auto derivative = tenscas::diff(value, arg);
              if (!derivative.is_valid())
                throw std::invalid_argument(
                    "partial: CAS returned an empty derivative");
              if constexpr (std::is_same_v<std::decay_t<decltype(derivative)>,
                                           tensor>) {
                std::size_t rank = 0, dim = 0;
                if constexpr (std::is_same_v<V, tensor>) {
                  rank = value.get().rank();
                  dim = value.get().dim();
                }
                if constexpr (std::is_same_v<A, tensor>) {
                  rank += arg.get().rank();
                  dim = arg.get().dim();
                }
                if (derivative.get().rank() != rank ||
                    derivative.get().dim() != dim)
                  throw std::invalid_argument(
                      "partial: CAS returned a derivative with an unexpected "
                      "tensor shape");
              }
              return derivative;
            }
          } catch (tenscas::tenscas_error const &error) {
            throw std::invalid_argument(
                std::string("partial: CAS differentiation unsupported: ") +
                error.what());
          }
        }
      },
      output, input);
}

} // namespace numsim::codegen::physics_ir

#endif
