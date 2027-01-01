// Generates materials whose energy holds a full contraction of two tensors
// to a scalar (dot_product) in a product, a power and a logarithm, so that
// its first and second derivative are emitted. The driver compiles them.
#include <numsim_codegen/numsim_codegen.h>
#include <numsim_codegen/targets/standalone_cxx.h>

#include <numsim_tenscas/numsim_tenscas.h>

#include <fstream>
#include <iostream>
#include <string>

namespace {

using namespace numsim::tenscas;
using numsim::codegen::ConstitutiveModel;
using tensor_h = expression_holder<tensor_expression>;
using t2s_h = expression_holder<tensor_to_scalar_expression>;

template <typename Energy>
bool write(std::string const &dir, std::string const &name, Energy energy) {
  ConstitutiveModel model(name);
  auto F = model.add_tensor_input("F", 3, 2,
                                  numsim::codegen::roles::DeformationGradient);
  model.add_hyperelastic_potential("P", energy(F), F, "dP_dF");
  std::ofstream f(dir + "/" + name + ".h");
  for (auto const &e : numsim::codegen::StandaloneCxxTarget{}.emit(model))
    f << e.contents;
  return static_cast<bool>(f);
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: generate_dot_product_check <directory>\n";
    return 2;
  }
  std::string const dir = argv[1];
  bool ok = true;
  // (F:F) tr F and (F:F^T) tr F: the two index orders.
  ok = ok && write(dir, "DotStraight", [](tensor_h const &F) -> t2s_h {
    return dot_product(F, sequence{1, 2}, F, sequence{1, 2}) * trace(F);
  });
  ok = ok && write(dir, "DotSwapped", [](tensor_h const &F) -> t2s_h {
    return dot_product(F, sequence{1, 2}, F, sequence{2, 1}) * trace(F);
  });
  // (C:C)^2 with C = F^T F.
  ok = ok && write(dir, "DotPower", [](tensor_h const &F) -> t2s_h {
    auto const C = inner_product(trans(F), sequence{2}, F, sequence{1});
    return pow(dot_product(C, sequence{1, 2}, C, sequence{1, 2}), 2);
  });
  // log(F_ij (FF)_ji): two different operands, swapped.
  ok = ok && write(dir, "DotLog", [](tensor_h const &F) -> t2s_h {
    auto const FF = inner_product(F, sequence{2}, F, sequence{1});
    return log(dot_product(F, sequence{1, 2}, FF, sequence{2, 1}));
  });
  return ok ? 0 : 1;
}
