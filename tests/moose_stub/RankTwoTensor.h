#ifndef NUMSIM_CODEGEN_TESTS_MOOSE_STUB_RANK_TWO_TENSOR_H
#define NUMSIM_CODEGEN_TESTS_MOOSE_STUB_RANK_TWO_TENSOR_H

// MOOSE-API stub (#132): RankTwoTensor as MOOSE/libMesh actually shape it —
// a contiguous row-major `Real _coords[3*3]` reached ONLY through the public
// element accessor `operator()(i, j)` (libMesh::TypeTensor). There is
// deliberately NO raw-pointer accessor: the real class has none, so emitted
// code that invented one (e.g. `dataPointer()`) must fail to compile here.

#include "MooseTypes.h"

class RankTwoTensor {
public:
  [[nodiscard]] auto operator()(unsigned int i, unsigned int j) -> Real & {
    return m_coords[i * 3 + j];
  }
  [[nodiscard]] auto operator()(unsigned int i,
                                unsigned int j) const -> Real const & {
    return m_coords[i * 3 + j];
  }

private:
  Real m_coords[3 * 3]{};
};

#endif // NUMSIM_CODEGEN_TESTS_MOOSE_STUB_RANK_TWO_TENSOR_H
