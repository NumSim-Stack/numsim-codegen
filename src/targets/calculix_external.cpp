#include <numsim_codegen/targets/calculix_external.h>

#include "calculix_boundary.h"

#include <numsim_codegen/recipe.h>

#include <cctype>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace numsim::codegen {

namespace {

// The `calculixptr` typedef from call_external_umat_user.c. Quantities are
// NATIVE: STRAN1=emec (tensorial, {11,22,33,12,13,23}), STRESS=stre,
// DDSDDE=stiff(21), MPROPS=the *USER MATERIAL constants (KODE is ccx's `kode`
// = -100 - #constants, not a count; the typedef calls it NPROPS). Trailing
// `int size` is the amat length, BY VALUE. Only the arguments we use are named.
constexpr char const *kExternalSignature = R"(extern "C" NCG_EXPORT void NCG_UMAT(
    char const *   /*amat*/,   int const *    /*iel*/,    int const *    /*iint*/,
    int const *    KODE,       double const * MPROPS,     double const * STRAN1,
    double const * /*STRAN0*/, double const * BETA,       double const * /*F0*/,
    double const * /*voj*/,    double const * /*F1*/,     double const * /*vj*/,
    int const *    /*ithermal*/, double const * /*TEMP1*/, double const * /*DTIME*/,
    double const * /*time*/,   double const * /*ttime*/,  int const *    icmd,
    int const *    /*ielas*/,  int const *    /*mi*/,     int const *    /*NSTATV*/,
    [[maybe_unused]] double const * STATEV0,
    [[maybe_unused]] double *       STATEV1,
    double *       STRESS,
    double *       DDSDDE,      int const *    IORIEN,    double const * /*pgauss*/,
    double const * /*orab*/,   double *       PNEWDT,    int const *    /*ipkon*/,
    int            /*size*/))";

// The library name ccx parses out of `@<LIB>_NCG_UMAT`: uppercase, alphanumeric
// only. Underscores are dropped so the first `_` splits LIB from FUNC.
// LOSSY — Mat_1, MAT1 and mat1 all map to MAT1, and the .so filename is the only
// namespace (every plugin exports NCG_UMAT), so callers must avoid collisions.
auto library_name(std::string const &model) -> std::string {
  std::string out;
  for (char c : model)
    if (std::isalnum(static_cast<unsigned char>(c)))
      out.push_back(
          static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
  return out;
}

} // namespace

auto CalculiXExternalTarget::emit(ConstitutiveModel const &model) const
    -> std::vector<EmittedFile> {
  std::string const body = model.emit_compute_function(m_la);
  bool const needs_la = body.find(m_la.usage_marker()) != std::string::npos;

  auto const scope =
      detail::scan_calculix_scope(model, "CalculiXExternalTarget");

  auto const lib = library_name(model.name());
  if (lib.empty()) {
    throw std::runtime_error(
        "CalculiXExternalTarget: recipe '" + model.name() +
        "' has no alphanumeric characters in its name, so it maps to an empty "
        "library name (ccx would reject the deck). Rename the model.");
  }
  // external.c copies the name into fixed 80-byte buffers without a length
  // check: "@" + LIB + "_NCG_UMAT" must fit the 80-char material name, and
  // "lib" + LIB + ".so" must fit b[80]. Longer overruns ccx's stack.
  if (lib.size() > 70) {
    throw std::runtime_error(
        "CalculiXExternalTarget: recipe '" + model.name() + "' maps to the "
        "library name '" + lib + "' (" + std::to_string(lib.size()) +
        " characters); ccx copies it into fixed 80-byte buffers unchecked, so "
        "at most 70 are safe. Shorten the model name.");
  }
  // external.c strips an `@ABAQUS_` / `@ABAQUSNL_` prefix BEFORE splitting
  // LIB_FUNC, so these two library names would be parsed as the Abaqus
  // interface with LIB="NCG".
  if (lib == "ABAQUS" || lib == "ABAQUSNL") {
    throw std::runtime_error(
        "CalculiXExternalTarget: recipe '" + model.name() + "' maps to the "
        "library name '" + lib + "', which ccx reads as an interface prefix "
        "(`@" + lib + "_...`), not a library. Rename the model.");
  }
  // The emitted evaluator keeps its own names under an `ncg_` prefix; a recipe
  // identifier there would redeclare them and not compile.
  auto const reject_reserved = [&](std::string const &id) {
    if (id.rfind("ncg_", 0) == 0)
      throw std::runtime_error(
          "CalculiXExternalTarget: recipe '" + model.name() + "' uses the "
          "identifier '" + id + "', but the `ncg_` prefix is reserved for the "
          "emitted CalculiX boundary. Rename it.");
  };
  for (auto const &p : scope.params) {
    reject_reserved(p);
    // The tensor adaptors are declared as `<name>_ad`.
    for (auto const *t : {&scope.strain, &scope.stress, &scope.tangent})
      if (p == t->name + "_ad")
        throw std::runtime_error(
            "CalculiXExternalTarget: recipe '" + model.name() +
            "' has a parameter '" + p + "' that collides with the emitted "
            "adaptor for tensor '" + t->name + "'. Rename it.");
  }
  reject_reserved(scope.strain.name);
  reject_reserved(scope.stress.name);
  reject_reserved(scope.tangent.name);

  std::ostringstream os;
  os << "// Auto-generated by numsim-codegen. Do not edit.\n";
  os << "//\n";
  os << "// CalculiX external behaviour, dlopen'd at runtime. Build as:\n";
  os << "//   g++ -std=c++23 -O2 -fPIC -shared this.cpp -I<tmech/include> -o lib"
     << lib << ".so\n";
  os << "// Deck:  *MATERIAL, NAME=@" << lib << "_NCG_UMAT\n";
  os << "//        *USER MATERIAL, CONSTANTS=" << scope.params.size() << "\n";
  os << "// CONSTANTS must equal the parameter count (" << scope.params.size()
     << "): MPROPS is read positionally; a mismatch terminates the run.\n";
  os << "//\n";
  os << "// Each call reads constants + strain, evaluates, packs stress +\n";
  os << "// tangent. Constants are read FRESH per call: ccx interpolates them by\n";
  os << "// temperature, so they can vary.\n\n";
  os << "#include <tmech/tmech.h>\n";
  os << "#include <cmath>\n";
  os << "#include <cstdio>\n";
  os << "#include <cstdlib>\n\n";
  // ccx dlsym()s the entry, so it must be exported even under
  // -fvisibility=hidden (otherwise: "unable to load function").
  os << "#if defined(_WIN32)\n#define NCG_EXPORT __declspec(dllexport)\n"
        "#else\n#define NCG_EXPORT __attribute__((visibility(\"default\")))\n"
        "#endif\n";
  if (needs_la) {
    for (auto const &inc : m_la.includes()) os << "#include " << inc << "\n";
  }
  os << "\n";
  os << body;
  os << "\n";

  // A per-thread stateless evaluator: no cached constants.
  os << "namespace {\n\n";
  os << "// Stateless, cached per thread (ccx threads the element loop). Holds no\n";
  os << "// constants: they are read from MPROPS each call, since ccx may vary them\n";
  os << "// and one library may serve several *MATERIAL blocks. Internal names carry\n";
  os << "// an `ncg_` prefix so they cannot collide with recipe identifiers.\n";
  os << "constexpr long long ncg_constants = " << scope.params.size() << ";\n\n";
  os << "struct ncg_material {\n";
  os << "  void evaluate([[maybe_unused]] double const *ncg_mprops,\n";
  os << "                double const *ncg_strain_in,\n";
  os << "                double *ncg_stress_out, double *ncg_stiff, int ncg_icmd) const {\n";
  for (std::size_t k = 0; k < scope.params.size(); ++k) {
    os << "    double const " << scope.params[k] << " = ncg_mprops[" << k << "];\n";
  }
  os << "    tmech::adaptor<double const, 3, 2, tmech::abq_std<3, false>> "
     << scope.strain.name << "_ad(ncg_strain_in);\n";
  os << "    tmech::adaptor<double, 3, 2, tmech::abq_std<3, false>> "
     << scope.stress.name << "_ad(ncg_stress_out);\n";
  os << "    double ncg_D6[36];\n";
  os << "    tmech::adaptor<double, 3, 4, tmech::abq_std<3, false>> "
     << scope.tangent.name << "_ad(ncg_D6);\n";
  os << "\n    " << model.name() << "_compute(\n";
  bool first = true;
  for (auto const &a : canonical_arguments(RecipeView{model})) {
    if (!first) os << ",\n";
    first = false;
    switch (a.role) {
    case ArgSpec::Role::ScalarParam:
      os << "        " << a.name;
      break;
    case ArgSpec::Role::TensorInput:
    case ArgSpec::Role::TensorOutput:
    case ArgSpec::Role::TensorTangentOutput:
      os << "        " << a.name << "_ad";
      break;
    case ArgSpec::Role::ScalarInput:
    case ArgSpec::Role::StateOld:
    case ArgSpec::Role::StateCurrentRead:
    case ArgSpec::Role::TimeStep:
    case ArgSpec::Role::ScalarOutput:
    case ArgSpec::Role::NewtonStateOut:
      throw std::runtime_error(
          "CalculiXExternalTarget: internal error — unrejected role reached the "
          "call site for '" + a.name + "'");
    }
  }
  os << ");\n";
  detail::emit_stiff21_packing(os, "ncg_D6", "ncg_stiff", "ncg_icmd", "    ");
  os << "  }\n";
  os << "};\n\n";

  os << "ncg_material const &thread_state() {\n";
  os << "  thread_local ncg_material const evaluator;\n";
  os << "  return evaluator;\n";
  os << "}\n\n";

  // Boundary helpers. No numsim-materials dependency: ccx's own convention for
  // an unrecoverable error is a message and exit(-1) (external.c does the same).
  os << "void ncg_zero(double *stress, double *stiff) noexcept {\n";
  os << "  if (stress) for (int i = 0; i < 6; ++i) stress[i] = 0.0;\n";
  os << "  if (stiff) for (int i = 0; i < 21; ++i) stiff[i] = 0.0;\n";
  os << "}\n\n";
  os << "[[noreturn]] void ncg_fatal(double *stress, double *stiff,\n";
  os << "                            char const *msg) noexcept {\n";
  os << "  ncg_zero(stress, stiff);\n";
  os << "  std::fprintf(stderr,\n";
  os << "               \"numsim CalculiX material '" << model.name()
     << "': %s -- terminating the analysis.\\n\", msg);\n";
  os << "  std::exit(-1);\n";
  os << "}\n\n";
  os << "} // namespace\n\n";

  // The exported entry point. The guards REFUSE what this stateless plugin
  // cannot honour; ielas is not among them: a stateless recipe is a pure
  // strain->stress map, so an elastic iteration changes nothing.
  os << "// STATEV0/STATEV1 are the FULL xstate(nstate_, mi(1), #elements) arrays, not a\n";
  os << "// per-point slice; this stateless entry never touches them.\n";
  os << kExternalSignature << " {\n";
  os << "  // *ORIENTATION: the native hook does not rotate into the material frame\n";
  os << "  // (umat_user.f) -- that is the material's job, and it is not done here.\n";
  os << "  if (*IORIEN != 0)\n";
  os << "    ncg_fatal(STRESS, DDSDDE,\n";
  os << "              \"*ORIENTATION (iorien != 0) is not supported by this external \"\n";
  os << "              \"behaviour\");\n";
  os << "  // *INITIAL CONDITIONS, TYPE=STRESS: ignoring beta would be silently wrong.\n";
  os << "  for (int i = 0; BETA && i < 6; ++i)\n";
  os << "    if (BETA[i] != 0.0)\n";
  os << "      ncg_fatal(STRESS, DDSDDE,\n";
  os << "                \"a nonzero initial stress (*INITIAL CONDITIONS, TYPE=STRESS) \"\n";
  os << "                \"is not supported by this external behaviour\");\n";
  os << "  // MPROPS is read positionally and ccx does not check the count.\n";
  os << "  if (-static_cast<long long>(*KODE) - 100 != ncg_constants)\n";
  os << "    ncg_fatal(STRESS, DDSDDE,\n";
  os << "              \"the *USER MATERIAL constant count does not match the \"\n";
  os << "              \"recipe's " << scope.params.size() << " parameter(s)\");\n";
  os << "  // No exception may cross into C/Fortran: ask ccx for a smaller increment.\n";
  os << "  try {\n";
  os << "    thread_state().evaluate(MPROPS, STRAN1, STRESS, DDSDDE, *icmd);\n";
  os << "  } catch (...) {\n";
  os << "    ncg_zero(STRESS, DDSDDE);\n";
  os << "    std::fprintf(stderr,\n";
  os << "                 \"numsim CalculiX material '" << model.name()
     << "': evaluation failed -- requesting a smaller increment.\\n\");\n";
  os << "    if (PNEWDT) *PNEWDT = 0.25;\n";
  os << "  }\n";
  os << "}\n\n";

  return {EmittedFile{model.name() + "_ext.cpp", os.str(), "",
                      EmittedFile::Kind::Source}};
}

auto CalculiXExternalTarget::target_name() const -> std::string {
  return "CalculiXExternal";
}

} // namespace numsim::codegen
