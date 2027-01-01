// End-to-end gate for stateless NumSimMaterialTarget materials — generator half.
//
// Emits three energy-derived materials, a Fourier law and a mixed-rank map (no
// state variable, no equation) and writes their headers to argv[1..5]. The
// companion driver compiles them against the real numsim-materials headers and
// compares the energy-derived ones with the hand-written materials of the same
// name.
//
//   StatelessLinearElastic   psi = K/2 tr(eps)^2 + G dev(eps):dev(eps)
//   StatelessSaintVenant     psi(F) = K/2 tr(E)^2 + G dev(E):dev(E), E = (F^T F - I)/2
//   StatelessNeoHooke        psi(F) = G/2 (tr(F^T F) - 3) - G ln J + lambda/2 (ln J)^2
//   StatelessFourier         q = -k g, rank-1 input and output, rank-2 tangent
//   StatelessMixedRank       v = a F g + b F^T g, tangents w.r.t. g (rank 2,
//                            non-symmetric) and F (rank 3): the index order is
//                            observable
//   StatelessIdentityStress  sigma = (K - 2G/3) tr(eps) I + 2G eps, the strain
//                            named m_c0 like a member of the generated class
#include <numsim_codegen/numsim_codegen.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/sequence.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <fstream>
#include <iostream>

using namespace numsim::tenscas;
using namespace numsim::codegen;

namespace {

bool write_header(ConstitutiveModel const &model, char const *path) {
  for (auto const &f : NumSimMaterialTarget{}.emit(model)) {
    if (f.kind == EmittedFile::Kind::Header) {
      std::ofstream os(path);
      if (!os) {
        std::cerr << "could not open " << path << " for writing\n";
        return false;
      }
      os << f.contents;
      return true;
    }
  }
  std::cerr << "NumSimMaterialTarget emitted no header for " << model.name()
            << "\n";
  return false;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 7) {
    std::cerr << "usage: generate_numsim_stateless_check <linear.h> "
                 "<svk.h> <neohooke.h> <fourier.h> <mixed.h> <identity.h>\n";
    return 2;
  }

  ConstitutiveModel linear("StatelessLinearElastic");
  {
    auto K = linear.add_parameter("K", 10.0);
    auto G = linear.add_parameter("G", 4.0);
    auto eps = linear.add_tensor_input("strain", 3, 2, roles::Strain);
    auto const tr = trace(eps);
    auto const psi = 0.5 * K * tr * tr + G * dot(dev(eps));
    linear.add_hyperelastic_potential("stress", psi, eps, "tangent");
  }

  ConstitutiveModel svk("StatelessSaintVenant");
  {
    auto K = svk.add_parameter("K", 10.0);
    auto G = svk.add_parameter("G", 4.0);
    auto F = svk.add_tensor_input("deformation_gradient", 3, 2,
                                  roles::DeformationGradient);
    auto const I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
    auto const E = 0.5 * (inner_product(F, sequence{1}, F, sequence{1}) - I);
    auto const tr = trace(E);
    auto const psi = 0.5 * K * tr * tr + G * dot(dev(E));
    svk.add_hyperelastic_potential("stress", psi, F, "tangent");
  }

  ConstitutiveModel nh("StatelessNeoHooke");
  {
    auto K = nh.add_parameter("K", 10.0);
    auto G = nh.add_parameter("G", 4.0);
    auto F = nh.add_tensor_input("deformation_gradient", 3, 2,
                                 roles::DeformationGradient);
    auto const lambda = K - (2.0 / 3.0) * G;
    auto const lnJ = log(det(F));
    auto const psi = 0.5 * G * (dot(F) - 3.0) - G * lnJ + 0.5 * lambda * lnJ * lnJ;
    nh.add_hyperelastic_potential("stress", psi, F, "tangent");
  }

  ConstitutiveModel fourier("StatelessFourier");
  {
    auto k = fourier.add_parameter("k", 2.5);
    auto g = fourier.add_tensor_input("temperature_gradient", 3, 1);
    fourier.add_output("heat_flux", -1.0 * k * g);
    fourier.add_algorithmic_tangent("conductivity", "heat_flux",
                                    "temperature_gradient");
  }

  ConstitutiveModel mixed("StatelessMixedRank");
  {
    auto a = mixed.add_parameter("a", 1.7);
    auto F = mixed.add_tensor_input("F", 3, 2);
    auto g = mixed.add_tensor_input("g", 3, 1);
    auto b = mixed.add_parameter("b", -0.6);
    mixed.add_output("v", a * inner_product(F, sequence{2}, g, sequence{1}) +
                              b * inner_product(F, sequence{1}, g, sequence{1}));
    mixed.add_algorithmic_tangent("dv_dg", "v", "g");
    mixed.add_algorithmic_tangent("dv_dF", "v", "F");
  }

  ConstitutiveModel identity("StatelessIdentityStress");
  {
    auto K = identity.add_parameter("K", 10.0);
    auto G = identity.add_parameter("G", 4.0);
    auto eps = identity.add_tensor_input("m_c0", 3, 2, roles::Strain);
    auto const I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
    identity.add_output("stress",
                        (K - (2.0 / 3.0) * G) * trace(eps) * I + 2.0 * G * eps);
    identity.add_algorithmic_tangent("tangent", "stress", "m_c0");
  }

  if (!write_header(linear, argv[1])) return 1;
  if (!write_header(svk, argv[2])) return 1;
  if (!write_header(nh, argv[3])) return 1;
  if (!write_header(fourier, argv[4])) return 1;
  if (!write_header(mixed, argv[5])) return 1;
  if (!write_header(identity, argv[6])) return 1;
  return 0;
}
