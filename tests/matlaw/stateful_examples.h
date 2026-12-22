#ifndef NUMSIM_CODEGEN_TESTS_STATEFUL_EXAMPLES_H
#define NUMSIM_CODEGEN_TESTS_STATEFUL_EXAMPLES_H

#include <string_view>

namespace numsim::codegen::matlaw::test {
inline constexpr std::string_view relaxation = R"(matlaw 2
name Relaxation
input scalar strain unit 1
parameter scalar tau unit s = 2
parameter scalar E unit Pa = 10
state scalar q unit 1 = 0.125
rate(q) = (strain - q)/tau
output scalar stress unit Pa = E*(strain - q)
)";

inline constexpr std::string_view coupled = R"(matlaw 2
name Coupled
input scalar strain unit 1
parameter scalar tau unit s = 2
state scalar q unit 1 = 0.125
state scalar r unit 1 = 0
state scalar s unit 1 = 0
rate(q) = (strain - q)/tau
rate(r) = (q - r)/tau
rate(s) = (old(q) - s)/tau
output scalar response unit 1 = q + r + s
)";
} // namespace numsim::codegen::matlaw::test
#endif
