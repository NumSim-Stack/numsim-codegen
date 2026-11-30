#ifndef NUMSIM_CODEGEN_TARGETS_CALCULIX_EXTERNAL_H
#define NUMSIM_CODEGEN_TARGETS_CALCULIX_EXTERNAL_H

#include <numsim_codegen/code_emit/linear_algebra_emitter.h>
#include <numsim_codegen/targets/target.h>

namespace numsim::codegen {

// CalculiX external-behaviour target: emits a `.cpp` compiling to `lib<MODEL>.so`,
// which ccx dlopens at RUNTIME — build ccx once with
// `-DCALCULIX_EXTERNAL_BEHAVIOURS_SUPPORT -ldl`, then select per material with
// `*MATERIAL, NAME=@<MODEL>_NCG_UMAT` (ccx uppercases, splits `@<LIB>_<FUNC>`,
// dlopens `lib<LIB>.so`, dlsyms `<FUNC>`). No recompile per material.
//
// The hook passes NATIVE quantities under Abaqus-flavoured names — STRAN1=emec
// (tensorial), STRESS=stre, DDSDDE=stiff(21) — so the boundary is a tmech
// `abq_std` adaptor plus the stiff(21) packing in calculix_boundary.h. The
// evaluator is thread_local: ccx runs the element loop multi-threaded.
//
// SCOPE: stateless recipes only — one rank-2 strain in, one rank-2 stress out,
// one rank-4 tangent, scalar parameters (the *USER MATERIAL constants). The
// STATEV round-trip is the numsim-materials-backed follow-up (see #160); ccx
// passes the FULL xstate(nstate_, mi(1), #elements) arrays there, not a
// per-point slice.
//
// INITIAL STRESS (`*INITIAL CONDITIONS, TYPE=STRESS`) is superposed on the
// recipe's stress: stre = law(strain) - beta, where ccx passes
// beta = -(initial stress), as its built-in linear elasticity does (linel.f).
// Its *HYPERELASTIC ignores it (rubber.f), so a hyperelastic recipe differs there.
// A stateful path (#160) cannot add it afterwards: it belongs in the trial stress,
// before the yield check (incplas_lin.f).
//
// REFUSED at run time (message + exit(-1), as ccx itself does): `*ORIENTATION`
// (iorien != 0: the native hook leaves frame rotation to the material; anisotropic
// recipes will need it, see #166) and a `*USER MATERIAL` constant count different
// from the recipe's parameter count. `ielas` is not refused: a stateless recipe is
// a pure strain->stress map. An exception from the recipe call never reaches ccx:
// outputs are zeroed and PNEWDT = 0.25 requests a cutback.
class CalculiXExternalTarget : public Target {
public:
  explicit CalculiXExternalTarget(
      LinearAlgebraEmitter const &la = default_linear_algebra_emitter())
      : m_la(la) {}
  CalculiXExternalTarget(LinearAlgebraEmitter const &&) = delete;
  [[nodiscard]] auto emit(ConstitutiveModel const &model) const
      -> std::vector<EmittedFile> override;
  [[nodiscard]] auto target_name() const -> std::string override;

private:
  LinearAlgebraEmitter const &m_la;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_TARGETS_CALCULIX_EXTERNAL_H
