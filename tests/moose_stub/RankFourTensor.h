#ifndef NUMSIM_CODEGEN_TESTS_MOOSE_STUB_RANK_FOUR_TENSOR_H
#define NUMSIM_CODEGEN_TESTS_MOOSE_STUB_RANK_FOUR_TENSOR_H

// MOOSE-API stub (#132): RankFourTensor as MOOSE actually shapes it — a
// contiguous `Real _vals[3^4]` indexed row-major as
// `_vals[i*27 + j*9 + k*3 + l]`, reached ONLY through the public element
// accessor `operator()(i, j, k, l)`. No raw-pointer accessor, like the real
// class (see RankTwoTensor.h).

#include "MooseTypes.h"

class RankFourTensor {
public:
  [[nodiscard]] auto operator()(unsigned int i, unsigned int j, unsigned int k,
                                unsigned int l) -> Real & {
    return m_vals[i * 27 + j * 9 + k * 3 + l];
  }
  [[nodiscard]] auto operator()(unsigned int i, unsigned int j, unsigned int k,
                                unsigned int l) const -> Real const & {
    return m_vals[i * 27 + j * 9 + k * 3 + l];
  }

private:
  Real m_vals[3 * 3 * 3 * 3]{};
};

#endif // NUMSIM_CODEGEN_TESTS_MOOSE_STUB_RANK_FOUR_TENSOR_H
