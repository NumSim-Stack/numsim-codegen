// End-to-end gate for the material-law front-end, generator half: writes the
// material of every law given, and the compressible Neo-Hooke energy of
// examples/matlaw/neo_hooke.matlaw written as a C++ recipe. The driver
// compiles and compares them.
#include "stateful_examples.h"
#include <numsim_codegen/matlaw/stateful.h>
#include <numsim_codegen/numsim_codegen.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/sequence.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using namespace numsim::tenscas;
using namespace numsim::codegen;

namespace {

bool write_header(ConstitutiveModel const &model, std::string const &directory) {
  for (auto const &f : NumSimMaterialTarget{}.emit(model)) {
    if (f.kind != EmittedFile::Kind::Header) continue;
    std::ofstream os(directory + "/" + f.filename);
    os << f.contents;
    return static_cast<bool>(os);
  }
  std::cerr << "NumSimMaterialTarget emitted no header\n";
  return false;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: generate_matlaw_check <directory> [law.matlaw ...]\n";
    return 2;
  }
  std::string const directory = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::ifstream is(argv[i], std::ios::binary);
    std::ostringstream text;
    text << is.rdbuf();
    auto const parsed = matlaw::parse_matlaw(text.str(), argv[i]);
    for (auto const &d : parsed.diagnostics)
      if (d.level == matlaw::severity::error)
        std::cerr << matlaw::format_diagnostic(d) << "\n";
    if (!is || !parsed.ok()) return 1;
    auto const built = matlaw::build_model(*parsed.document, argv[i]);
    if (!built.ok() || !write_header(*built.model, directory)) return 1;
  }

  std::ofstream rates(directory + "/ScalarRates.h");
  auto emit = [&](std::string_view label, std::string_view source,
                  std::string const &explicit_state) {
    auto parsed = matlaw::bind_stateful(source);
    if (!parsed.ok()) {
      for (auto const &d : parsed.diagnostics)
        std::cerr << matlaw::format_diagnostic(d) << "\n";
      return false;
    }
    if (!explicit_state.empty())
      parsed.instance->integration.equation_schemes[explicit_state] = "forward-euler";
    rates << "namespace " << label << " {\n"
          << physics_ir::resolve_integration(*parsed.instance).emit_compute_function()
          << "\n}\n";
    return static_cast<bool>(rates);
  };
  if (!emit("implicit_rate", matlaw::test::relaxation, "") ||
      !emit("explicit_rate", matlaw::test::relaxation, "q") ||
      !emit("mixed_rates", matlaw::test::coupled, "r"))
    return 1;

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
  return write_header(model, directory) ? 0 : 1;
}
