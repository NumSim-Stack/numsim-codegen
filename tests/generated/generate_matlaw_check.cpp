// End-to-end gate for the material-law front-end, generator half: the
// compressible Neo-Hooke energy of examples/matlaw/neo_hooke.matlaw written as
// a C++ recipe. The driver compares it with the material numsim_matlaw
// generates from the text.
#include <numsim_codegen/numsim_codegen.h>

#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/sequence.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <fstream>
#include <iostream>

using namespace numsim::cas;
using namespace numsim::codegen;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: generate_matlaw_check <NeoHookeRecipe.h>\n";
    return 2;
  }
  ConstitutiveModel model("NeoHookeRecipe");
  auto mu = model.add_parameter("mu", 4.0);
  auto lambda = model.add_parameter("lambda", 7.5);
  auto F = model.add_tensor_input("deformation_gradient", 3, 2,
                                  roles::DeformationGradient);
  auto const C = inner_product(F, sequence{1}, F, sequence{1}); // F^T F
  auto const lnJ = log(det(F));
  auto const psi =
      0.5 * mu * (trace(C) - 3.0) - mu * lnJ + 0.5 * lambda * lnJ * lnJ;
  model.add_hyperelastic_potential("stress", psi, F, "tangent");

  for (auto const &f : NumSimMaterialTarget{}.emit(model)) {
    if (f.kind != EmittedFile::Kind::Header) continue;
    std::ofstream os(argv[1]);
    os << f.contents;
    return os ? 0 : 1;
  }
  std::cerr << "NumSimMaterialTarget emitted no header\n";
  return 1;
}
