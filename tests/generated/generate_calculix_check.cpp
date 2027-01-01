// Generator for the CalculiX end-to-end gate; CMake runs it at build time:
//   argv[1] = LinearElastic.h       (StandaloneCxx)
//   argv[2] = LinearElastic_ext.cpp (CalculiXExternal plugin)
//   argv[3] = LinearElasticThrow_ext.cpp (the plugin whose _compute throws)
//   argv[4] = ShadowNames_ext.cpp (parameters named like emitted internals)
// The first two come from the SAME isotropic-elastic recipe.
// calculix_check_driver.cpp FD-verifies the tangent and checks NCG_UMAT against
// an independent oracle; calculix_throw_driver.cpp checks the exception boundary.

#include <numsim_codegen/numsim_codegen.h>
#include <numsim_codegen/targets/calculix_external.h>
#include <numsim_codegen/targets/standalone_cxx.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_trace.h>

#include <fstream>
#include <iostream>
#include <string>

namespace {

// Isotropic linear elasticity, Lamé form. λ is declared before μ: that is the
// order ccx reads *USER MATERIAL, CONSTANTS=2 into MPROPS[0], MPROPS[1].
auto build_linear_elastic() -> numsim::codegen::ConstitutiveModel {
  using namespace numsim::tenscas;
  using namespace numsim::codegen;

  ConstitutiveModel m("LinearElastic");
  auto lambda = m.add_parameter("lambda", 1.0, "First Lame parameter");
  auto mu = m.add_parameter("mu", 0.5, "Shear modulus (second Lame parameter)");
  // roles::Strain makes eps symmetric, so diff yields a minor-symmetric tangent,
  // which is what the stiff packing assumes.
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);

  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto tr = make_expression<tensor_trace>(eps); // t2s
  // λ·(tr(ε)·I): tensor_to_scalar_with_tensor_mul(I, tr) = tr(ε)·I, then ·λ.
  auto vol = lambda * make_expression<tensor_to_scalar_with_tensor_mul>(I, tr);
  auto sigma = vol + 2 * mu * eps;

  m.add_output("stress", sigma, roles::Stress);
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  return m;
}

// Parameters spelled like the names a naive emitter would use for its own
// locals and ABI arguments. Compile-only: it must simply build.
auto build_shadow_names() -> numsim::codegen::ConstitutiveModel {
  using namespace numsim::tenscas;
  using namespace numsim::codegen;

  ConstitutiveModel m("ShadowNames");
  auto mprops = m.add_parameter("mprops", 1.0);
  auto icmd = m.add_parameter("icmd", 1.0);
  auto strain_in = m.add_parameter("strain_in", 1.0);
  auto ncg_like = m.add_parameter("thread_state", 1.0);
  auto tangent_stiff = m.add_parameter("tangent_stiff", 1.0);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress",
               (mprops + icmd + strain_in + ncg_like + tangent_stiff) * eps,
               roles::Stress);
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  return m;
}

auto write_single_file(std::vector<numsim::codegen::EmittedFile> const &files,
                       char const *out_path) -> int {
  if (files.size() != 1) {
    std::cerr << "expected single emitted file, got " << files.size() << "\n";
    return 1;
  }
  std::ofstream out(out_path);
  if (!out) {
    std::cerr << "could not open '" << out_path << "' for writing\n";
    return 1;
  }
  out << files[0].contents;
  return out ? 0 : 1;
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc != 5) {
    std::cerr << "usage: " << argv[0]
              << " <LinearElastic.h> <LinearElastic_ext.cpp>"
                 " <LinearElasticThrow_ext.cpp> <ShadowNames_ext.cpp>\n";
    return 1;
  }

  auto const model = build_linear_elastic();

  if (int rc = write_single_file(
          numsim::codegen::StandaloneCxxTarget{}.emit(model), argv[1]);
      rc != 0) {
    return rc;
  }
  if (int rc = write_single_file(
          numsim::codegen::CalculiXExternalTarget{}.emit(model), argv[2]);
      rc != 0) {
    return rc;
  }

  // The throwing variant: swap the recipe call for one that throws, so the
  // extern "C" boundary's catch-all is exercised by the real emitted entry.
  auto files = numsim::codegen::CalculiXExternalTarget{}.emit(model);
  if (files.size() != 1) return 1;
  auto &src = files[0].contents;
  std::string const call = "\n    LinearElastic_compute(\n";
  auto const at = src.find(call);
  auto const anchor = src.find("namespace {\n");
  if (at == std::string::npos || anchor == std::string::npos) {
    std::cerr << "emitted call site not found; update the throw variant\n";
    return 1;
  }
  src.replace(at, call.size(), "\n    ncg_test_throw(\n");
  src.insert(anchor,
             "#include <stdexcept>\n"
             "template <typename... A> void ncg_test_throw(A &&...) {\n"
             "  throw std::runtime_error(\"injected failure\");\n"
             "}\n");
  if (int rc = write_single_file(files, argv[3]); rc != 0) return rc;

  return write_single_file(
      numsim::codegen::CalculiXExternalTarget{}.emit(build_shadow_names()),
      argv[4]);
}
