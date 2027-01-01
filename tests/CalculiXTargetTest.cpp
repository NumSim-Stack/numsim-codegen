#include <numsim_codegen/numsim_codegen.h>
#include <numsim_codegen/targets/calculix_external.h>
#include <numsim_codegen/targets/target_factory.h>

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_trace.h>

#include <gtest/gtest.h>

namespace numsim::codegen {

namespace {

// Isotropic linear elasticity with its tangent: the supported stateless shape.
auto build_full_elastic(std::string name = "LinearElastic") -> ConstitutiveModel {
  using namespace numsim::tenscas;
  ConstitutiveModel m(std::move(name));
  auto lambda = m.add_parameter("lambda", 1.0);
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto tr = make_expression<tensor_trace>(eps);
  // Name the symbolic operands to make their lifetime explicit to GCC14's
  // optimizer with the updated CAS forwarding operators.
  auto lambda_term =
      lambda * make_expression<tensor_to_scalar_with_tensor_mul>(I, tr);
  auto mu_term = 2 * mu * eps;
  auto sigma = lambda_term + mu_term;
  m.add_output("stress", sigma, roles::Stress);
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  return m;
}

// A non-symmetric F input: abq_std would silently truncate its skew part.
auto build_deformation_gradient_recipe() -> ConstitutiveModel {
  using namespace numsim::tenscas;
  ConstitutiveModel m("DefGrad");
  auto mu = m.add_parameter("mu", 0.5);
  auto F = m.add_tensor_input("F", 3, 2, roles::DeformationGradient);
  m.add_output("stress", 2 * mu * F, roles::Stress);
  m.add_algorithmic_tangent("dstress_dF", "stress", "F");
  return m;
}

} // namespace

// ── Emission ─────────────────────────────────────────────────────────────────

TEST(CalculiXTarget, EmitsSingleSourceFileNamedExt) {
  CalculiXExternalTarget target;
  auto files = target.emit(build_full_elastic());
  ASSERT_EQ(files.size(), 1u);
  EXPECT_EQ(files[0].filename, "LinearElastic_ext.cpp");
  EXPECT_EQ(files[0].kind, EmittedFile::Kind::Source);
  EXPECT_TRUE(files[0].install_subdir.empty());
}

TEST(CalculiXTarget, ExposesNcgUmatAndAbqStdBoundary) {
  CalculiXExternalTarget target;
  auto const files = target.emit(build_full_elastic());
  auto const &src = files[0].contents;
  EXPECT_NE(src.find("extern \"C\" NCG_EXPORT void NCG_UMAT("), std::string::npos)
      << src;
  EXPECT_NE(src.find("LinearElastic_compute("), std::string::npos);
  // abq_std ordering {11,22,33,12,13,23}; no plain voigt, no ×2 engineering shear.
  EXPECT_NE(src.find("tmech::abq_std<3, false>"), std::string::npos);
  EXPECT_EQ(src.find("tmech::voigt<"), std::string::npos);
}

TEST(CalculiXTarget, PacksStiffColumnMajorUpper) {
  CalculiXExternalTarget target;
  auto const files = target.emit(build_full_elastic());
  auto const &src = files[0].contents;
  EXPECT_NE(src.find("ncg_stiff[i + j * (j + 1) / 2]"), std::string::npos);
  EXPECT_NE(src.find("!= 3"), std::string::npos); // icmd stress-only guard
}

// Constants read from MPROPS per call, evaluator stateless: the cache-bug gate.
TEST(CalculiXTarget, ReadsConstantsPerCallNotCached) {
  CalculiXExternalTarget target;
  auto const files = target.emit(build_full_elastic());
  auto const &src = files[0].contents;
  EXPECT_NE(src.find("double const lambda = ncg_mprops[0];"), std::string::npos);
  EXPECT_NE(src.find("thread_local ncg_material const"), std::string::npos);
  EXPECT_EQ(src.find(".emplace(mprops)"), std::string::npos)
      << "constants must not be cached from the first call";
}

// ccx uppercases the deck name and drops '_': "J2_Plastic" -> libJ2PLASTIC.so.
TEST(CalculiXTarget, DeckNameIsUppercasedAlnum) {
  CalculiXExternalTarget target;
  auto const files = target.emit(build_full_elastic("J2_Plastic"));
  auto const &src = files[0].contents;
  EXPECT_NE(src.find("libJ2PLASTIC.so"), std::string::npos) << src;
  EXPECT_NE(src.find("@J2PLASTIC_NCG_UMAT"), std::string::npos) << src;
}

TEST(CalculiXTarget, FactorySelector) {
  auto target = make_target("calculix");
  ASSERT_NE(target, nullptr);
  EXPECT_EQ(target->target_name(), "CalculiXExternal");
}

// ── Scope guards (stateless linear-elastic first cut) ────────────────────────

TEST(CalculiXTarget, RejectsMissingConsistentTangent) {
  using namespace numsim::tenscas;
  CalculiXExternalTarget target;
  ConstitutiveModel m("NoTangent");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress); // no add_algorithmic_tangent
  EXPECT_THROW([[maybe_unused]] auto const discarded = target.emit(m),
               std::runtime_error);
}

TEST(CalculiXTarget, RejectsScalarInput) {
  using namespace numsim::tenscas;
  CalculiXExternalTarget target;
  ConstitutiveModel m("WithScalarInput");
  auto mu = m.add_parameter("mu", 0.5);
  auto T = m.add_scalar_input("T", roles::Temperature);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * (1 + T) * eps, roles::Stress);
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  EXPECT_THROW([[maybe_unused]] auto const discarded = target.emit(m),
               std::runtime_error);
}

TEST(CalculiXTarget, RejectsMultipleTensorInputs) {
  using namespace numsim::tenscas;
  CalculiXExternalTarget target;
  ConstitutiveModel m("TwoTensorInputs");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  auto eps_p = m.add_tensor_input(
      "eps_p", 3, 2,
      Role{.name = "plastic_strain", .is_symmetric = true, .expected_rank = 2});
  m.add_output("stress", 2 * mu * (eps - eps_p), roles::Stress);
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  EXPECT_THROW([[maybe_unused]] auto const discarded = target.emit(m),
               std::runtime_error);
}

TEST(CalculiXTarget, RejectsMultipleTensorOutputs) {
  using namespace numsim::tenscas;
  CalculiXExternalTarget target;
  ConstitutiveModel m("TwoOutputs");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  m.add_output("extra", 3 * mu * eps, roles::Stress); // second rank-2 output
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  EXPECT_THROW([[maybe_unused]] auto const discarded = target.emit(m),
               std::runtime_error);
}

// H3: a non-symmetric input must be rejected, not silently stripped of skew.
TEST(CalculiXTarget, RejectsNonSymmetricTensorInput) {
  CalculiXExternalTarget target;
  EXPECT_THROW([[maybe_unused]] auto const discarded =
                   target.emit(build_deformation_gradient_recipe()),
               std::runtime_error);
}

TEST(CalculiXTarget, RejectsStateVariable) {
  using namespace numsim::tenscas;
  CalculiXExternalTarget target;
  ConstitutiveModel m("WithState");
  auto K = m.add_parameter("K", 1.0);
  auto alpha =
      m.add_scalar_state_variable("alpha", make_expression<scalar_constant>(0.0));
  m.add_scalar_evolution_equation(alpha, K * alpha.current);
  m.enable_local_newton();
  EXPECT_THROW([[maybe_unused]] auto const discarded = target.emit(m),
               std::runtime_error);
}

// A name with no alphanumerics gives an empty library name: throw at emit, not
// inside ccx.
TEST(CalculiXTarget, RejectsEmptyLibraryName) {
  CalculiXExternalTarget target;
  EXPECT_THROW([[maybe_unused]] auto const discarded =
                   target.emit(build_full_elastic("_")),
               std::runtime_error);
}

// The native hook is 3D only: a 2D recipe would be fed 6 components.
TEST(CalculiXTarget, RejectsNon3DRecipe) {
  using namespace numsim::tenscas;
  CalculiXExternalTarget target;
  ConstitutiveModel m("Plane");
  auto mu = m.add_parameter("mu", 0.5);
  auto eps = m.add_tensor_input("eps", 2, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  EXPECT_THROW([[maybe_unused]] auto const discarded = target.emit(m),
               std::runtime_error);
}

// external.c copies LIB into fixed 80-byte buffers without a length check.
TEST(CalculiXTarget, RejectsOverlongLibraryName) {
  CalculiXExternalTarget target;
  EXPECT_THROW([[maybe_unused]] auto const discarded =
                   target.emit(build_full_elastic(std::string(71, 'A'))),
               std::runtime_error);
  EXPECT_NO_THROW([[maybe_unused]] auto const discarded =
                      target.emit(build_full_elastic(std::string(70, 'A'))));
}

// external.c strips `@ABAQUS_` / `@ABAQUSNL_` before splitting LIB_FUNC.
TEST(CalculiXTarget, RejectsLibraryNamesCcxReadsAsInterfacePrefix) {
  CalculiXExternalTarget target;
  for (char const *name : {"Abaqus", "ABAQUS", "abaqus_nl", "AbaqusNL"})
    EXPECT_THROW([[maybe_unused]] auto const discarded =
                     target.emit(build_full_elastic(name)),
                 std::runtime_error)
        << name;
  EXPECT_NO_THROW([[maybe_unused]] auto const discarded =
                      target.emit(build_full_elastic("AbaqusX")));
}

// The emitted internals live under `ncg_`; recipe identifiers must not.
TEST(CalculiXTarget, RejectsReservedPrefixIdentifier) {
  using namespace numsim::tenscas;
  CalculiXExternalTarget target;
  ConstitutiveModel m("Reserved");
  auto p = m.add_parameter("ncg_mprops", 0.5);
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress", 2 * p * eps, roles::Stress);
  m.add_algorithmic_tangent("dstress_deps", "stress", "eps");
  EXPECT_THROW([[maybe_unused]] auto const discarded = target.emit(m),
               std::runtime_error);
}

// The boundary guards must be present in the emitted entry (behaviour is
// exercised by the calculix_check_driver / calculix_throw_driver gates).
TEST(CalculiXTarget, EmitsBoundaryGuards) {
  CalculiXExternalTarget target;
  auto const files = target.emit(build_full_elastic());
  auto const &src = files[0].contents;
  EXPECT_NE(src.find("*IORIEN != 0"), std::string::npos);
  EXPECT_NE(src.find("STRESS[i] -= BETA[i]"), std::string::npos);
  EXPECT_NE(src.find("-static_cast<long long>(*KODE) - 100 != ncg_constants"),
            std::string::npos);
  EXPECT_NE(src.find("extern \"C\" NCG_EXPORT void NCG_UMAT("), std::string::npos);
  EXPECT_NE(src.find("catch (...)"), std::string::npos);
  EXPECT_NE(src.find("*PNEWDT = 0.25"), std::string::npos);
}

} // namespace numsim::codegen
