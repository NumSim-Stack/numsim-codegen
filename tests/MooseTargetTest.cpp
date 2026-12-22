#include <numsim_codegen/numsim_codegen.h>

#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_isotropic_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>

#include <gtest/gtest.h>

namespace numsim::codegen {

namespace {
auto build_linear_elastic_shear() -> ConstitutiveModel {
  ConstitutiveModel m("LinearElasticShear");
  auto mu = m.add_parameter("mu", 0.5, "Shear modulus");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  return m;
}

// Minimal spectral material — stress = log(C) — to exercise the MOOSE target's
// spectral-runtime include wiring without pulling in the full Hencky recipe.
auto build_spectral_stress() -> ConstitutiveModel {
  ConstitutiveModel m("SpectralLog");
  auto C = m.add_tensor_input("C", 3, 2, roles::Strain);
  m.add_output("stress", log(C), roles::Stress);
  return m;
}
} // namespace

TEST(MooseTarget, EmitsTwoFiles) {
  MooseMaterialTarget target;
  auto m = build_linear_elastic_shear();
  auto files = target.emit(m);
  ASSERT_EQ(files.size(), 2u);
  EXPECT_EQ(files[0].filename, "LinearElasticShear.h");
  EXPECT_EQ(files[1].filename, "LinearElasticShear.C");
}

TEST(MooseTarget, HeaderContainsExpectedClassDeclaration) {
  MooseMaterialTarget target;
  auto m = build_linear_elastic_shear();
  auto files = target.emit(m);
  auto const &header = files[0].contents;

  EXPECT_NE(header.find("class LinearElasticShear : public Material"),
            std::string::npos);
  EXPECT_NE(header.find("static InputParameters validParams();"),
            std::string::npos);
  EXPECT_NE(header.find("virtual void computeQpProperties() override;"),
            std::string::npos);
  // Parameter member.
  EXPECT_NE(header.find("Real const _mu;"), std::string::npos);
  // Input member.
  EXPECT_NE(header.find("MaterialProperty<RankTwoTensor> const & _eps;"),
            std::string::npos);
  // Output member.
  EXPECT_NE(header.find("MaterialProperty<RankTwoTensor> & _stress;"),
            std::string::npos);
}

TEST(MooseTarget, SourceRegistersMooseObject) {
  MooseMaterialTarget target("MyApp");
  auto m = build_linear_elastic_shear();
  auto files = target.emit(m);
  auto const &source = files[1].contents;

  EXPECT_NE(source.find("registerMooseObject(\"MyApp\", LinearElasticShear);"),
            std::string::npos)
      << "got:\n"
      << source;
}

TEST(MooseTarget, SourceContainsValidParamsBody) {
  MooseMaterialTarget target;
  auto m = build_linear_elastic_shear();
  auto files = target.emit(m);
  auto const &source = files[1].contents;

  EXPECT_NE(source.find("params.addParam<Real>(\"mu\", 0.5"),
            std::string::npos);
  EXPECT_NE(
      source.find("params.addRequiredParam<MaterialPropertyName>(\"eps\""),
      std::string::npos);
}

TEST(MooseTarget, SourceConstructorInitializesMembers) {
  MooseMaterialTarget target;
  auto m = build_linear_elastic_shear();
  auto files = target.emit(m);
  auto const &source = files[1].contents;

  EXPECT_NE(source.find("_mu(getParam<Real>(\"mu\"))"), std::string::npos);
  EXPECT_NE(source.find("_eps(getMaterialProperty<RankTwoTensor>(\"eps\"))"),
            std::string::npos);
  EXPECT_NE(source.find("_stress(declareProperty<RankTwoTensor>"
                        "(\"LinearElasticShear_stress\"))"),
            std::string::npos)
      << "got:\n"
      << source;
}

TEST(MooseTarget, ComputeQpUsesAdaptorAndCallsLayer2) {
  MooseMaterialTarget target;
  auto m = build_linear_elastic_shear();
  auto files = target.emit(m);
  auto const &source = files[1].contents;

  // tmech::adaptor wraps MOOSE's RankTwoTensor data pointer (read side).
  EXPECT_NE(
      source.find("tmech::adaptor<double const, 3, 2, tmech::full<3>> eps_ad("),
      std::string::npos)
      << "got:\n"
      << source;

  // Layer 2 compute function is called.
  EXPECT_NE(source.find("LinearElasticShear_compute("), std::string::npos);

  // Output adaptor on the write side.
  EXPECT_NE(
      source.find("tmech::adaptor<double, 3, 2, tmech::full<3>> stress_ad("),
      std::string::npos)
      << "got:\n"
      << source;
}

TEST(MooseTarget, RecipeRolesDriveOutputMapping) {
  // The roles::Stress tag should make the corresponding output a
  // RankTwoTensor MaterialProperty named consistently in the generated
  // boilerplate. Test this end-to-end by checking the header members.
  MooseMaterialTarget target;
  auto m = build_linear_elastic_shear();
  auto const *stress_decl = m.find_output_by_role(roles::Stress);
  ASSERT_NE(stress_decl, nullptr);
  EXPECT_EQ(stress_decl->name, "stress");

  auto const *strain_decl = m.find_input_by_role(roles::Strain);
  ASSERT_NE(strain_decl, nullptr);
  EXPECT_EQ(strain_decl->name, "eps");
}

TEST(StandaloneCxxTarget, EmitsSingleHeader) {
  StandaloneCxxTarget target;
  auto m = build_linear_elastic_shear();
  auto files = target.emit(m);
  ASSERT_EQ(files.size(), 1u);
  EXPECT_EQ(files[0].filename, "LinearElasticShear.h");
  EXPECT_NE(files[0].contents.find("LinearElasticShear_compute"),
            std::string::npos);
}

} // namespace numsim::codegen

namespace numsim::codegen {

// Spectral materials call the shared tmech numerical API directly.
TEST(MooseTarget, SpectralSourceUsesTmechDirectly) {
  MooseMaterialTarget target;
  auto files = target.emit(build_spectral_stress());
  std::string source;
  for (auto const &f : files)
    if (f.kind == EmittedFile::Kind::Source)
      source = f.contents;
  ASSERT_FALSE(source.empty());
  EXPECT_EQ(source.find("numsim_codegen/runtime/"), std::string::npos)
      << source;
  EXPECT_NE(source.find("tmech::isotropic_tensor_function("), std::string::npos)
      << source;
  EXPECT_NE(source.find("tmech::isotropic_log{}"), std::string::npos) << source;
  EXPECT_NE(source.find(".decompose_ascending()"), std::string::npos) << source;
  EXPECT_EQ(source.find("isotropic_function_kind"), std::string::npos);
}

// issue #143: app_name is embedded in the generated
// `registerMooseObject("<app_name>", ...)` string literal. A quote or
// backslash would break the literal (malformed generated C++) — reject at
// emit time with the same identifier check the model name uses.
TEST(MooseTarget, RejectsNonIdentifierAppName) {
  auto model = build_linear_elastic_shear();
  // ADD_FAILURE (non-fatal), not FAIL: a regression on an early list entry
  // must not mask checking of the later ones in the same run.
  for (auto const &bad :
       {R"(My"App)", R"(My\App)", "My App", "", "3App", "My;App"}) {
    MooseMaterialTarget target{std::string(bad)};
    try {
      [[maybe_unused]] auto const discarded = target.emit(model);
      ADD_FAILURE() << "expected emit() to reject app_name '" << bad << "'";
    } catch (std::runtime_error const &e) {
      EXPECT_NE(std::string(e.what()).find("app_name"), std::string::npos)
          << e.what();
    }
  }
}

TEST(MooseTarget, ValidAppNameStillEmits) {
  MooseMaterialTarget target{"MooseTestApp"};
  auto files = target.emit(build_linear_elastic_shear());
  bool found = false;
  for (auto const &f : files) {
    if (f.kind == EmittedFile::Kind::Source) {
      EXPECT_NE(f.contents.find("registerMooseObject(\"MooseTestApp\""),
                std::string::npos);
      found = true;
    }
  }
  EXPECT_TRUE(found);
}

// MOOSE's RankTwoTensor (libMesh::TensorValue) / RankFourTensor have no
// raw-pointer accessor: the adaptor boundary must take the address of element
// (0,...,0) through the public operator(), never a `dataPointer()`.
TEST(MooseTarget, TensorBoundaryUsesElementAddressNotDataPointer) {
  MooseMaterialTarget target;
  auto files = target.emit(build_linear_elastic_shear());
  auto const &source = files[1].contents;
  EXPECT_EQ(source.find("dataPointer"), std::string::npos) << source;
  EXPECT_NE(source.find("eps_ad(&_eps[_qp](0, 0))"), std::string::npos)
      << source;
  EXPECT_NE(source.find("stress_ad(&_stress[_qp](0, 0))"), std::string::npos)
      << source;
}

// issue #7: RankTwoTensor is always 3D; a dim-2 recipe must be rejected
// loudly instead of silently miscomputing through the adaptor boundary.
TEST(MooseTarget, RejectsNonThreeDimensionalTensors) {
  ConstitutiveModel m("PlaneStrain2D");
  auto mu = m.add_parameter("mu", 0.5, "Shear modulus");
  auto eps = m.add_tensor_input("eps", 2, 2, roles::Strain);
  m.add_output("stress", 2 * mu * eps, roles::Stress);
  MooseMaterialTarget target;
  try {
    [[maybe_unused]] auto const discarded = target.emit(m);
    ADD_FAILURE() << "expected emit() to reject the dim-2 tensor input";
  } catch (std::runtime_error const &e) {
    std::string const msg = e.what();
    EXPECT_NE(msg.find("dim 2"), std::string::npos) << msg;
    EXPECT_NE(msg.find("LIBMESH_DIM"), std::string::npos) << msg;
  }
}

// issue #10: the storage-layout assumption behind the tmech::adaptor
// boundary must be a compile-time check in the consumer's build.
TEST(MooseTarget, SourceEmitsLayoutStaticAsserts) {
  MooseMaterialTarget target;
  auto files = target.emit(build_linear_elastic_shear());
  auto const &source = files[1].contents;
  EXPECT_NE(source.find("static_assert(sizeof(RankTwoTensor) == 9 * "
                        "sizeof(Real)"),
            std::string::npos)
      << source;
  EXPECT_NE(source.find("static_assert(sizeof(RankFourTensor) == 81 * "
                        "sizeof(Real)"),
            std::string::npos)
      << source;
}

// Neither spectral nor ordinary materials need a Codegen runtime header.
TEST(MooseTarget, NonSpectralSourceOmitsRuntimeHeader) {
  MooseMaterialTarget target;
  auto files = target.emit(build_linear_elastic_shear());
  for (auto const &f : files) {
    if (f.kind == EmittedFile::Kind::Source) {
      EXPECT_EQ(f.contents.find("numsim_codegen/runtime/spectral.h"),
                std::string::npos);
    }
  }
}

// issue #15: a stateful OUTPUT (roles::History or any is_stateful role) was
// previously accepted silently and emitted a plain (non-stateful)
// MaterialProperty write — semantically wrong (no old/new pair, no stateful
// init). emit() must now reject it, symmetric with the stateful-input guard.
TEST(MooseTarget, RejectsStatefulOutput) {
  ConstitutiveModel m("StatefulOut");
  auto eps = m.add_tensor_input("eps", 3, 2, roles::Strain);
  m.add_output("h_new", eps, roles::History); // is_stateful output
  MooseMaterialTarget target;
  try {
    [[maybe_unused]] auto const discarded = target.emit(m);
    FAIL() << "expected emit() to reject the stateful output";
  } catch (std::runtime_error const &e) {
    std::string const msg = e.what();
    EXPECT_NE(msg.find("stateful"), std::string::npos) << msg;
    EXPECT_NE(msg.find("output 'h_new'"), std::string::npos) << msg;
  }
}

} // namespace numsim::codegen
