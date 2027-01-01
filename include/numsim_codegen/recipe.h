#ifndef NUMSIM_CODEGEN_RECIPE_H
#define NUMSIM_CODEGEN_RECIPE_H

#include <numsim_codegen/code_emit/code_emit_pipeline.h>
#include <numsim_codegen/code_emit/codegen_context.h>
#include <numsim_codegen/code_emit/leaf_collector.h>
#include <numsim_codegen/code_emit/linear_algebra_emitter.h>
#include <numsim_codegen/code_emit/scalar_code_emit.h>
#include <numsim_codegen/code_emit/tensor_code_emit.h>
#include <numsim_codegen/code_emit/tensor_to_scalar_code_emit.h>
#include <numsim_codegen/passes/algorithmic_tangent_pass.h>
#include <numsim_codegen/passes/code_emit_pass.h>
#include <numsim_codegen/passes/local_jacobian_pass.h>
#include <numsim_codegen/passes/local_newton_lowering_pass.h>
#include <numsim_codegen/passes/pass.h>
#include <numsim_codegen/passes/pass_manager.h>
#include <numsim_codegen/passes/symbol_validation_pass.h>
#include <numsim_codegen/passes/tensor_space_consistency_pass.h>
#include <numsim_codegen/passes/time_integration_pass.h>
#include <numsim_codegen/recipe_render.h>

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_diff.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_diff.h> // Phase 3b-1: diff(tensor, tensor)
#include <numsim_tenscas/tensor/visitors/tensor_substitution.h> // #108 plastic: substitute σ→s_trial in n
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h> // #108: diff(energy ψ, strain) → stress
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h> // #108 plastic: substitute σ→s_trial in yield f

#include <cstddef>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace numsim::codegen {

// Semantic role describing what an input or output represents in a
// constitutive model. Carries a name (used for documentation and identity
// comparison) plus structured attributes that backends switch on to decide
// how to wire the symbol to the framework — MOOSE's stateful-pair handling
// triggers on `is_stateful`, Abaqus's symmetric-storage encoding triggers
// on `is_symmetric` etc.
//
// The `roles::` namespace below ships a catalogue of common roles. Users
// can construct custom Role values directly (e.g.
//   `Role{.name="phase_field", .is_driving=true, .expected_rank=0}`)
// without library changes — backends route them by attribute, not identity.
//
// Equality is name-based: two Role values with the same name compare equal
// regardless of attribute differences. Constructing a Role that shares its
// name with a `roles::` catalogue entry but carries different attributes
// throws at `add_*` time (see `ConstitutiveModel::validate_role_attributes`)
// — silent attribute mismatch would otherwise mis-route through
// `find_*_by_role`.
//
// `name` is held by value (`std::string`) so users may construct a Role
// from a temporary or a local string without lifetime hazards.
struct Role {
  std::string name;
  bool is_stateful  = false;   // requires old/new pair (state variable)
  bool is_driving   = false;   // primary kinematic/kinetic input
  bool is_symmetric = false;   // symmetric rank-2 tensor
  std::optional<std::size_t> expected_rank = std::nullopt;

  friend auto operator==(Role const &a, Role const &b) -> bool {
    return a.name == b.name;
  }
};

// Catalogue of common roles. Backends recognise these by attribute, not
// identity, so user-defined roles flow through correctly as long as their
// attributes are set appropriately. `inline const` (not `constexpr`)
// because `Role` contains `std::string`, which is not a portable literal
// type — `inline` still gives single-definition-across-TUs.
//
// NOTE: these globals are dynamically initialised (std::string member).
// Calling `ConstitutiveModel::add_*` from another TU's static-init phase
// is unsafe — the catalogue may not yet be constructed. Build recipes
// at runtime (inside `main`, in a function), not at namespace scope as
// `static ConstitutiveModel g_model("...");`. Tracked for hardening if a
// real consumer ever hits the dynamic-init-order trap.
namespace roles {
  inline const Role Strain              {"strain",               false, true,  true,  2};
  inline const Role StrainIncrement     {"strain_increment",     false, true,  true,  2};
  inline const Role DeformationGradient {"deformation_gradient", false, true,  false, 2};
  inline const Role Stress              {"stress",               false, false, true,  2};
  inline const Role FirstPiolaStress    {"first_piola_stress",   false, false, false, 2};
  inline const Role ConsistentTangent   {"consistent_tangent",   false, false, false, 4};
  inline const Role Temperature         {"temperature",          false, true,  false, 0};
  // SUPERSEDED in Phase 2.1 by ConstitutiveModel::add_*_state_variable().
  // The new API replaces "marker-on-input" with first-class StateVariable
  // declarations that carry an initial-value expression, register both
  // `<name>` (current) and `<name>_old` symbols, and let backends route
  // through `Category::StateVariable*` instead of inspecting Role.
  // `roles::History` stays in the catalogue for one release as an alias
  // for existing recipes; new code should use `add_*_state_variable`.
  // `[[deprecated]]` attribute is deferred until Phase 2.6 when backends
  // actually rewire away from this marker.
  inline const Role History             {"history",              true,  false, false};
  inline const Role Dissipation         {"dissipation",          false, false, false, 0};
  inline const Role Other               {"other"};
} // namespace roles

// Declaration of an external symbol (input, parameter). The codegen treats
// inputs and parameters the same on the scalar/tensor level (both are
// read-only) but backends distinguish them — parameters come from MOOSE
// input file via getParam, inputs come from coupled variables / state.
struct SymbolDecl {
  // Phase 2.1: state variables register two distinct symbols per declared
  // variable — a `*Current` for the value the recipe writes (i.e. what
  // Newton iterates) and a `*Old` for the framework-supplied previous-
  // step value (e.g. MOOSE's `getMaterialPropertyOld<>`). Backends
  // switch on this category to wire each correctly:
  //   - StateVariableCurrent → declareProperty (MOOSE) / function out-arg
  //   - StateVariableOld     → getMaterialPropertyOld (MOOSE) / function in-arg
  // Inputs/Parameters are unchanged.
  enum class Category {
    Input,
    Parameter,
    StateVariableCurrent,
    StateVariableOld
  };
  enum class Kind { Scalar, Tensor };

  std::string name;
  Category category;
  Kind kind;
  std::size_t dim = 0;   // tensor only
  std::size_t rank = 0;  // tensor only
  std::optional<double> default_value; // parameter only
  std::string doc;
  Role role = roles::Other;  // semantic tag; Other for parameters
  // Phase 2.6 (issue #77 / PR #78 review #4): set only on the `dt` symbol
  // auto-registered by `ensure_dt_symbol_registered_`. Backends route a
  // time-step symbol specially (MOOSE → framework `_dt`); matching on this
  // flag rather than the name avoids hijacking a user-declared `dt`
  // parameter that isn't the framework timestep.
  bool is_time_step = false;
};

// Phase 2.1: suffix appended to a state variable's name to form the
// paired "old"-value symbol. Lifted to a named constant (M3 in
// REVIEW-pr-58.md) so Phase 2.2's TimeIntegrationPass and Phase 2.6's
// MOOSE wiring reference the same string. Prior to this lift, eight
// hardcoded `"_old"` literals lived across the two add methods —
// brittle contract.
inline constexpr std::string_view state_variable_old_suffix = "_old";

// Phase 2.1: declaration of a state variable — a quantity whose value at
// step n+1 the recipe writes (during Newton iteration on the local
// constitutive system) and whose value at step n the framework supplies
// from storage. The classic plasticity example is the equivalent plastic
// strain α: its evolution `Dt(α) = λ` is solved alongside the stress
// equations, and the value at the start of each step (α_old) comes from
// the previous step's storage.
//
// The codegen wires two distinct symbols per state variable:
//   - `<name>` (the "current" value — what we're solving for)
//   - `<name>_old` (the previous step's value — framework-supplied)
// Both appear in `symbols()` with respective `Category::StateVariableCurrent`
// / `StateVariableOld` so backends can route each to the correct framework
// API (MOOSE `declareProperty` / `getMaterialPropertyOld`).
//
// `initial_value` is the expression evaluated at simulation start (or
// when state is reset). Backends emit a one-shot initialisation routine.
struct StateVariable {
  std::string name;
  SymbolDecl::Kind kind;
  std::size_t dim = 0;   // tensor only
  std::size_t rank = 0;  // tensor only
  std::variant<
      tenscas::expression_holder<tenscas::scalar_expression>,
      tenscas::expression_holder<tenscas::tensor_expression>>
      initial_value;
  std::string doc;

  // Phase 2.1 stronger-fix (architect Q1, REVIEW-pr-58.md): explicit
  // indices into `ConstitutiveModel::symbols()` for the paired
  // SymbolDecl entries. Eliminates Phase 2.2+'s reliance on
  // `name + state_variable_old_suffix` string concat to find the
  // partner symbol — lowering passes just read these.
  std::size_t current_symbol_idx = 0;
  std::size_t old_symbol_idx = 0;
};

// Phase 2.2 (issue #68): the framework-supplied symbol used as the time
// step in the backward-Euler discretization. Auto-registered as a
// scalar parameter when the first evolution equation is added to a
// recipe. Lifted to a named constant so TimeIntegrationPass and any
// future backend wiring (MOOSE `_dt`, standalone driver argument)
// reference the same string.
inline constexpr std::string_view state_time_step_name = "dt";

// Phase 2.2 (issue #68): declaration of a state variable's evolution.
// "α has rate λ" → backward-Euler discretization is the residual
// `(α − α_old)/dt − λ = 0`, which TimeIntegrationPass synthesises as
// a new output expression. Phase 3a (issue #34) will consume that
// residual via a local-Newton lowering; for Phase 2.2 it surfaces as
// a regular output and the user supplies the Newton driver.
//
// Scalar-only in this Phase 2.2 scope — tensor evolutions are common
// in plasticity (rate-form `Dt(ε^p) = ...`) but the Phase 2.2 scope
// caps at scalar to keep the residual-synthesis path narrow. Tensor
// evolutions land in a follow-up once a first consumer surfaces.
//
// `state_variable_idx` is an index into `m_state_variables` (not a
// pointer or reference) — mirrors the index-based PR #58 design that
// survives vector growth from future mutating passes.
namespace physics_ir { struct resolved_integration; }

struct EvolutionEquation {
  std::size_t state_variable_idx;
  tenscas::expression_holder<tenscas::scalar_expression> rate;
  std::string doc;
  // Set only on a resolved copy. The authored rate remains unchanged.
  std::optional<tenscas::expression_holder<tenscas::scalar_expression>> explicit_step{};
  // Resolved implicit plans measure convergence in state units. Direct
  // recipes and externally published residuals retain their rate units.
  bool state_increment_residual = false;
};

// Phase D strain-coupled (verified-reachable 2026-06-15): an IMPLICIT evolution.
// Instead of a rate `dx/dt = f(x)`, the state x is defined by a residual
// `R(x, inputs) = 0` solved by a Newton solver (numsim-materials' local_newton
// on the graph-coupled path). Unlike a rate — which the rk_integrator contract
// forbids from referencing inputs (the integrator owns discretization) — a
// residual is EXPECTED to depend on a tensor strain input (that is the coupling),
// so its expression is `tensor_to_scalar`-typed: a scalar R built from the scalar
// state/params AND tensor inputs (e.g. `x - c*trace(eps)`). This unlocks real
// return-map / plasticity-class models and a strain-coupled consistent tangent
// dσ/dε = ∂σ/∂ε + ∂σ/∂x·(−∂R/∂ε / ∂R/∂x). A state variable carries EITHER a rate
// (EvolutionEquation) OR a residual (this) — never both.
struct ResidualEquation {
  std::size_t state_variable_idx;
  tenscas::expression_holder<tenscas::tensor_to_scalar_expression> residual;
  std::string doc;
};

// #92: an INTERNAL variable set by a post-solve formula rather than solved by the
// Newton residual — e.g. the plastic strain εᵖ.new = εᵖ.old + Δγ·n in a J2 return
// map. Unlike a ResidualEquation (a Newton unknown), the state here is history
// updated after the solve. `update` may be scalar or tensor; both reference the
// solved state(s), any `_old` values, params and inputs. Enables path-dependent
// materials (tensor history) on the scalar-solve Mode-B path.
struct UpdateEquation {
  std::size_t state_variable_idx;
  // INVARIANT: the active alternative matches the state variable's kind — a
  // scalar `update` for a scalar state var, tensor for tensor. Enforced by
  // construction: `add_scalar_update_equation` takes a ScalarStateVariableHandle
  // (→ scalar state) and a scalar expr; the tensor adder is the tensor mirror.
  // The emitter `std::get`s the alternative matching `state_variable_idx`'s kind.
  std::variant<tenscas::expression_holder<tenscas::scalar_expression>,
               tenscas::expression_holder<tenscas::tensor_expression>>
      update;
  std::string doc;
};

// Phase 3a-2 (issue #75): tuning for the in-function Newton solve emitted by
// LocalNewtonLoweringPass — i.e. the SELF-CONTAINED (standalone / MOOSE-local)
// target path. `tol` is the ABSOLUTE residual ∞-norm threshold; `max_iter` is
// the maximum number of Newton UPDATES (the emitted loop additionally checks the
// residual of that final update before deciding failure). Recipe-level for now
// (uniform across all evolution equations); per-equation tuning can be added
// when a real consumer needs it.
//
// SCOPE (issue #85): these options drive ONLY the self-contained emitted loop.
// The graph-coupled NumSimMaterialTarget (Mode B) delegates to numsim-materials'
// `local_newton`, which has its own convergence handling and ignores
// `on_failure` — a residual-equation recipe emitted there is unaffected by this
// struct.
//
// Resolved backward Euler measures the residual in state units. At the
// roundoff floor, a correction below tol that cannot change any iterate
// also counts as convergence. Choose tol for the scale of the state.
struct NewtonOptions {
  // Failure policy (issue #85): what the generated solve does when it fails —
  // the loop exhausts `max_iter` updates without convergence, OR
  // the Newton step is non-finite (singular Jacobian). Without this the loop
  // silently wrote back the last (un-converged) iterate, corrupting the host FE
  // solve with no signal.
  //   NaN   — write a quiet NaN to the failed state variable(s). It propagates
  //           through ordinary arithmetic into outputs derived from the state,
  //           so a host detects a non-finite result (MOOSE cutback-friendly — no
  //           throw in a QP loop). CONTRACT: the host must check the STATE
  //           out-param(s), which are always NaN'd. NaN is NOT guaranteed to
  //           survive a derived output that passes it through `std::fmax`/`fmin`
  //           (IEEE min/max ignore a NaN operand — e.g. a Macaulay bracket /
  //           `max(·,0)` in a return map), so an output alone can read finite.
  //           Use `Throw` when the failure must be unmissable.
  //   Throw — throw std::runtime_error from the generated compute function
  //           (clean for standalone drivers; unsafe inside a MOOSE QP loop).
  // NaN is the default: universally detectable on the state and safe on every
  // backend.
  enum class OnFailure { NaN, Throw };

  double tol = 1e-10;
  int max_iter = 50;
  OnFailure on_failure = OnFailure::NaN;
};

// Declaration of a computed output that the generated function emits.
//
// #142: the expr variant carries a third alternative — a tensor_to_scalar
// expression (e.g. trace(ε), von-Mises √(1.5·dev:dev)). Such an output is
// SCALAR-valued (Kind::Scalar, `double &<name>_out` in the signature); only
// its expression domain differs, so every variant visitor must route it
// through the t2s emitter/collector rather than the scalar one.
struct OutputDecl {
  enum class Kind { Scalar, Tensor };

  std::string name;
  Kind kind;
  std::variant<
      tenscas::expression_holder<tenscas::scalar_expression>,
      tenscas::expression_holder<tenscas::tensor_expression>,
      tenscas::expression_holder<tenscas::tensor_to_scalar_expression>>
      expr;
  std::size_t dim = 0;
  std::size_t rank = 0;
  Role role = roles::Other;
};

// Phase 3b-1 (issue #35): a requested algorithmic (consistent) tangent
// `dσ/dε`. `name` is the rank-4 output the generated function emits;
// `of_output` names the (tensor) stress output to differentiate; `wrt_input`
// names the (tensor) strain input to differentiate against.
// AlgorithmicTangentPass resolves these against the final output/symbol sets
// and synthesises one rank-4 tensor output per spec.
struct TangentSpec {
  std::string name;
  std::string of_output;
  std::string wrt_input;
};

// Forward-declared in a sub-namespace so `ConstitutiveModel`'s
// `friend struct testing_detail::state_variable_alignment_access;`
// resolves. Definition lives only in the test TU (see
// `tests/StateVariableTest.cpp`). PR #66 round-2 review #5.
namespace testing_detail {
struct state_variable_alignment_access;
} // namespace testing_detail

// The constitutive-model registry. Holds declared inputs, parameters,
// outputs, and their semantic role tags. Target-agnostic — the same
// recipe can be emitted as standalone C++, MOOSE Material, Abaqus UMAT,
// etc., by passing it through the appropriate Target backend.
class ConstitutiveModel {
public:
  explicit ConstitutiveModel(std::string name) : m_name(std::move(name)) {
    // Security (PR #78 round-5): the model name flows UNESCAPED into
    // generated C++ — the `<name>_compute` function name, the MOOSE
    // `class <name> : public Material`, `registerMooseObject(...)`, and
    // `declareProperty("<name>_...")` string literals. An invalid name
    // (spaces, `"`, `;`, `)`) is a malformed-output / code-injection
    // vector. SymbolValidationPass already validates *symbol* identifiers;
    // the model name had no such guard. Reject it at construction.
    if (!SymbolValidationPass::is_valid_cxx_identifier(m_name)) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel: model name '{}' is not a valid C++ identifier "
          "(it becomes the generated function/class name). Use a "
          "[A-Za-z_][A-Za-z0-9_]* name that is not a C++ keyword.",
          m_name));
    }
  }

  [[nodiscard]] auto name() const -> std::string const & { return m_name; }

  // ─── Input declarations ─────────────────────────────────────────

  auto add_scalar_input(std::string name, Role role = roles::Other)
      -> tenscas::expression_holder<tenscas::scalar_expression> {
    validate_role_attributes(role);
    assert_symbol_name_available(name); // M1
    auto var = tenscas::make_expression<tenscas::scalar>(name);
    SymbolDecl decl{name, SymbolDecl::Category::Input,
                    SymbolDecl::Kind::Scalar};
    decl.role = std::move(role);
    m_inputs_cache.push_back(decl);            // copy
    m_symbols.push_back(std::move(decl));      // move (no copy)
    m_scalar_symbols.emplace_back(name, var);
    return var;
  }

  auto add_tensor_input(std::string name, std::size_t dim, std::size_t rank,
                        Role role = roles::Other)
      -> tenscas::expression_holder<tenscas::tensor_expression> {
    validate_role_attributes(role);
    assert_symbol_name_available(name); // M1
    auto var = tenscas::make_expression<tenscas::tensor>(name, dim, rank);
    // Phase 3b-1 follow-up (#80 review, math Q3): a symmetric-role rank-2
    // input (e.g. roles::Strain) carries a Symmetric tensor space, so
    // `tenscas::diff` returns the minor-symmetric rank-4 identity (P_sym =
    // ½(I⊗ᵘI + I⊗ˡI)) rather than the bare `δ_ik δ_jl`. This makes consistent
    // tangents `∂σ/∂ε` minor-symmetric (C_ijkl = C_ijlk) — and, for σ = 2μ ε,
    // major-symmetric too — as a stress-strain tangent must be. Plain inputs
    // (roles::Other) stay unconstrained — backward compatible. The space is
    // metadata only (not part of the leaf hash), so non-derivative outputs and
    // CSE are byte-identical.
    //
    // `AnyTraceTag` (no trace constraint) is required: a strain has a non-zero
    // volumetric part, so `DeviatoricTag`/`HarmonicTag` would wrongly project
    // it out of the tangent. The guard is keyed on `is_symmetric && rank==2`,
    // so any symmetric rank-2 role qualifies (roles::Stress too, if ever used
    // as an input) — which is correct, since the space only affects
    // differentiation and those tensors genuinely are symmetric.
    //
    // Propagation: `data()` mutates the shared leaf node, and `tenscas::diff` reads
    // the space from its ARGUMENT handle (the `m_tensor_symbols` copy, shared
    // via the holder's shared_ptr) — NOT from the leaf inside the forward
    // expression. So the "2-arg ctors drop the space" CAS caveat does not
    // affect this path.
    if (role.is_symmetric && rank == 2) {
      var.data()->set_space(
          tenscas::tensor_space{tenscas::Symmetric{}, tenscas::AnyTraceTag{}});
    }
    SymbolDecl decl{name, SymbolDecl::Category::Input,
                    SymbolDecl::Kind::Tensor, dim, rank};
    decl.role = std::move(role);
    m_inputs_cache.push_back(decl);
    m_symbols.push_back(std::move(decl));
    m_tensor_symbols.emplace_back(name, var);
    return var;
  }

  // ─── Parameter declarations ─────────────────────────────────────

  auto add_parameter(std::string name, double default_value,
                     std::string doc = "")
      -> tenscas::expression_holder<tenscas::scalar_expression> {
    assert_symbol_name_available(name); // M1
    auto var = tenscas::make_expression<tenscas::scalar>(name);
    SymbolDecl decl{name, SymbolDecl::Category::Parameter,
                    SymbolDecl::Kind::Scalar};
    decl.default_value = default_value;
    decl.doc = std::move(doc);
    m_parameters_cache.push_back(decl);
    m_symbols.push_back(std::move(decl));
    m_scalar_symbols.emplace_back(name, var);
    return var;
  }

  // ─── State-variable declarations (Phase 2.1) ────────────────────
  //
  // Each `add_*_state_variable` returns a `Handle{current, previous}`.
  // - `current`: the value the recipe writes (Newton iterates on this).
  // - `previous`: the framework-supplied previous-step value, named
  //   `<name>_old`. Use it in evolution equations like
  //   `Dt(α) = (α.current − α.previous) / dt`, lowered by Phase 2.2's
  //   TimeIntegrationPass.
  //
  // Both symbols register in `m_symbols` with Category
  // StateVariableCurrent / StateVariableOld, so they flow through the
  // existing validation pipeline (identifier check, symbol_lookup).

  // PR #69 round-1 #3: `model_token` defends against cross-recipe hijack
  // — a handle whose underlying scalar name happens to collide with a
  // state variable on a different model. Without the token, name-based
  // matching in `add_scalar_evolution_equation` would silently bind to
  // the wrong recipe. The token is set by `add_*_state_variable` to
  // `this` and verified at every Handle-consuming API entry. Manual
  // construction of Handles (legitimate test-only use) sets it to
  // nullptr; consumers reject nullptr with a clear diagnostic.
  struct ScalarStateVariableHandle {
    tenscas::expression_holder<tenscas::scalar_expression> current;
    tenscas::expression_holder<tenscas::scalar_expression> previous;
    ConstitutiveModel const *model_token = nullptr;
  };
  struct TensorStateVariableHandle {
    tenscas::expression_holder<tenscas::tensor_expression> current;
    tenscas::expression_holder<tenscas::tensor_expression> previous;
    ConstitutiveModel const *model_token = nullptr;
  };

  auto add_scalar_state_variable(
      std::string name,
      tenscas::expression_holder<tenscas::scalar_expression> initial_value,
      std::string doc = "") -> ScalarStateVariableHandle {
    auto old_name = name + std::string{state_variable_old_suffix};
    assert_symbol_name_available(name);     // M1
    assert_symbol_name_available(old_name); // M2

    auto current = tenscas::make_expression<tenscas::scalar>(name);
    auto previous = tenscas::make_expression<tenscas::scalar>(old_name);

    SymbolDecl current_decl{name,
                            SymbolDecl::Category::StateVariableCurrent,
                            SymbolDecl::Kind::Scalar};
    current_decl.doc = doc;
    std::size_t const current_idx = m_symbols.size();
    m_symbols.push_back(std::move(current_decl));
    m_scalar_symbols.emplace_back(name, current);

    SymbolDecl old_decl{old_name,
                        SymbolDecl::Category::StateVariableOld,
                        SymbolDecl::Kind::Scalar};
    old_decl.doc = doc;
    std::size_t const old_idx = m_symbols.size();
    m_symbols.push_back(std::move(old_decl));
    m_scalar_symbols.emplace_back(std::move(old_name), previous);

    StateVariable sv{std::move(name), SymbolDecl::Kind::Scalar, 0, 0,
                     std::move(initial_value), std::move(doc),
                     current_idx, old_idx};
    m_state_variables.push_back(std::move(sv));

    return {current, previous, this};
  }

  auto add_tensor_state_variable(
      std::string name, std::size_t dim, std::size_t rank,
      tenscas::expression_holder<tenscas::tensor_expression> initial_value,
      std::string doc = "") -> TensorStateVariableHandle {
    auto old_name = name + std::string{state_variable_old_suffix};
    assert_symbol_name_available(name);     // M1
    assert_symbol_name_available(old_name); // M2

    auto current = tenscas::make_expression<tenscas::tensor>(name, dim, rank);
    auto previous = tenscas::make_expression<tenscas::tensor>(old_name, dim, rank);

    SymbolDecl current_decl{name,
                            SymbolDecl::Category::StateVariableCurrent,
                            SymbolDecl::Kind::Tensor, dim, rank};
    current_decl.doc = doc;
    std::size_t const current_idx = m_symbols.size();
    m_symbols.push_back(std::move(current_decl));
    m_tensor_symbols.emplace_back(name, current);

    SymbolDecl old_decl{old_name,
                        SymbolDecl::Category::StateVariableOld,
                        SymbolDecl::Kind::Tensor, dim, rank};
    old_decl.doc = doc;
    std::size_t const old_idx = m_symbols.size();
    m_symbols.push_back(std::move(old_decl));
    m_tensor_symbols.emplace_back(std::move(old_name), previous);

    StateVariable sv{std::move(name), SymbolDecl::Kind::Tensor, dim, rank,
                     std::move(initial_value), std::move(doc),
                     current_idx, old_idx};
    m_state_variables.push_back(std::move(sv));

    return {current, previous, this};
  }

  // ─── Evolution equations (Phase 2.2, issue #68) ─────────────────
  //
  // Declares that a state variable evolves at a given rate. Backward-
  // Euler lowering is performed by `TimeIntegrationPass`, which
  // synthesises `(<sv> − <sv>_old)/dt − rate` as a new scalar output.
  //
  // The first call to this method auto-registers a `dt` scalar
  // parameter (default value 0.0; the framework supplies the actual
  // time step at runtime). If the user has already declared a symbol
  // named `dt`, that one is reused and no new symbol is registered.

  auto add_scalar_evolution_equation(
      ScalarStateVariableHandle const &state_var,
      tenscas::expression_holder<tenscas::scalar_expression> rate,
      std::string doc = "") -> void {
    auto const found_idx = resolve_scalar_state_var_index_(
        state_var, "add_scalar_evolution_equation");
    auto const &sv_name = m_state_variables[found_idx].name;
    assert_state_var_unbound_(found_idx, sv_name,
                              "add_scalar_evolution_equation");

    // Validate that the rate expression's leaves are all declared
    // symbols on this model (PR #69 round-1 #4). Fail fast in the
    // user's stack frame; otherwise CodeEmitPass surfaces a less-clear
    // leaf-not-in-symbol_lookup error after lowering.
    validate_rate_expression_leaves_(rate, sv_name);

    ensure_dt_symbol_registered_();

    EvolutionEquation eq{found_idx, std::move(rate), std::move(doc)};
    m_evolution_equations.push_back(std::move(eq));
  }

  // Phase D strain-coupled: declare an IMPLICIT residual `R(x, inputs) = 0` for
  // an already-added scalar state variable, solved by a Newton solver. Unlike a
  // rate, the residual MAY (and typically does) reference tensor inputs (strain)
  // — that is the coupling — hence the `tensor_to_scalar`-typed residual. A state
  // variable carries EITHER a rate OR a residual, never both (enforced).
  //
  // Scope (current): the residual is `tensor_to_scalar`-typed, so a purely
  // scalar implicit residual (no tensor dependence) is intentionally NOT
  // expressible here — a strain-independent scalar evolution is the rate path's
  // job (add_scalar_evolution_equation). The residual also cannot reference the
  // framework time step `dt` (it is not auto-registered on this path): the
  // first target is rate-INDEPENDENT (e.g. return-map plasticity); a
  // rate-dependent (viscoplastic) residual needing `dt` is a follow-up. The
  // residual's differentiability (∂R/∂x, ∂R/∂ε) is checked at EMIT time, where
  // a non-differentiable t2s node (e.g. a piecewise if_then_else, TensCAS#241)
  // surfaces a clear cas error.
  auto add_scalar_residual_equation(
      ScalarStateVariableHandle const &state_var,
      tenscas::expression_holder<tenscas::tensor_to_scalar_expression> residual,
      std::string doc = "") -> void {
    auto const found_idx = resolve_scalar_state_var_index_(
        state_var, "add_scalar_residual_equation");
    auto const &sv_name = m_state_variables[found_idx].name;
    assert_state_var_unbound_(found_idx, sv_name,
                              "add_scalar_residual_equation");
    validate_residual_expression_leaves_(residual, sv_name);
    ResidualEquation eq{found_idx, std::move(residual), std::move(doc)};
    m_residual_equations.push_back(std::move(eq));
  }

  // #92: declare an internal variable updated by a post-solve formula (not a
  // Newton unknown). `update` may reference solved states, any `_old` values,
  // params and inputs. Enables path-dependent materials (e.g. J2 plastic strain).
  auto add_scalar_update_equation(
      ScalarStateVariableHandle const &state_var,
      tenscas::expression_holder<tenscas::scalar_expression> update,
      std::string doc = "") -> void {
    auto const idx = resolve_scalar_state_var_index_(
        state_var, "add_scalar_update_equation");
    assert_update_target_free_(idx, "add_scalar_update_equation");
    m_update_equations.push_back(
        UpdateEquation{idx, std::move(update), std::move(doc)});
  }

  auto add_tensor_update_equation(
      TensorStateVariableHandle const &state_var,
      tenscas::expression_holder<tenscas::tensor_expression> update,
      std::string doc = "") -> void {
    auto const idx = resolve_tensor_state_var_index_(
        state_var, "add_tensor_update_equation");
    assert_update_target_free_(idx, "add_tensor_update_equation");
    m_update_equations.push_back(
        UpdateEquation{idx, std::move(update), std::move(doc)});
  }

  [[nodiscard]] auto update_equations() const noexcept
      -> std::span<UpdateEquation const> {
    return m_update_equations;
  }

  // ─── Output declarations ────────────────────────────────────────

  void add_output(std::string name,
                  tenscas::expression_holder<tenscas::scalar_expression> expr,
                  Role role = roles::Other) {
    validate_role_attributes(role);
    assert_output_name_available(name); // PR #78 review #2
    OutputDecl decl{name, OutputDecl::Kind::Scalar, expr, 0, 0,
                    std::move(role)};
    m_outputs.push_back(std::move(decl));
  }

  void add_output(std::string name,
                  tenscas::expression_holder<tenscas::tensor_expression> expr,
                  Role role = roles::Other) {
    validate_role_attributes(role);
    assert_output_name_available(name); // PR #78 review #2
    OutputDecl decl{name, OutputDecl::Kind::Tensor, expr, expr.get().dim(),
                    expr.get().rank(), std::move(role)};
    m_outputs.push_back(std::move(decl));
  }

  // #142: scalar-from-tensor output — a tensor_to_scalar expression such as
  // trace(ε), a dissipation density, or a von-Mises measure. The output is
  // SCALAR-valued (Kind::Scalar, `double &<name>_out` out-parameter); only
  // the expression domain differs from the plain-scalar overload. A role
  // carrying a non-scalar expected_rank (e.g. roles::Stress) is rejected
  // here: this output can never satisfy it, and name-based find_output_by_role
  // would silently mis-route a rank-2 consumer to a scalar.
  void add_output(std::string name,
                  tenscas::expression_holder<tenscas::tensor_to_scalar_expression> expr,
                  Role role = roles::Other) {
    validate_role_attributes(role);
    if (role.expected_rank.has_value() && *role.expected_rank != 0) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': output '{}' is a tensor_to_scalar "
          "expression (scalar-valued) but role '{}' expects rank {}. Use a "
          "rank-0 role (e.g. roles::Dissipation) or roles::Other.",
          m_name, name, role.name, *role.expected_rank));
    }
    assert_output_name_available(name); // PR #78 review #2
    OutputDecl decl{name, OutputDecl::Kind::Scalar, expr, 0, 0,
                    std::move(role)};
    m_outputs.push_back(std::move(decl));
  }

  // Capacity hint ahead of a batch of `add_output` calls (cross-cutting
  // review MAJOR 4). A mutating pass that synthesises one output per
  // evolution equation calls this once before its loop so `m_outputs`
  // doesn't reallocate incrementally. Purely a `reserve` — no semantic
  // effect — but it also guarantees any output span/reference held
  // across the batch stays valid (the hazard the span-invalidation note
  // below warns about). Reserves `additional` slots beyond the current
  // size.
  void reserve_outputs(std::size_t additional) {
    m_outputs.reserve(m_outputs.size() + additional);
  }

  // ─── Layer 2: generic compute function emission ────────────────
  //
  // Emit a target-agnostic C++ function `<name>_compute` taking the declared
  // inputs/parameters and writing outputs to out-parameters. All tensors are
  // tmech-typed. Backends (MOOSE, Abaqus, ...) wrap this function with their
  // framework-specific boundary conversions.

  // Verify that every leaf symbol referenced by any output expression has
  // been declared (via add_*_input or add_parameter). Throws
  // std::runtime_error listing the missing symbols or invalid identifiers.
  // Called automatically from emit_compute_function() but exposed for
  // explicit pre-flight checks. Backed by SymbolValidationPass under the
  // Phase 1.2 pass framework.
  //
  // NOTE on context isolation (issue #48 / M4): this constructs its own
  // independent PassContext. State written to pctx.ctx here is NOT shared
  // with a subsequent emit_compute_function() call (which builds another
  // fresh context). Today this is harmless because SymbolValidationPass
  // does not touch pctx.ctx. A future pass that wants to cache validation
  // artifacts for the emit pipeline must run inside the same
  // emit_compute_function() invocation, not a separate validate() call.
  //
  // **Phase 2.2 note (PR #69 round-1 #8):** `validate()` does NOT run
  // `TimeIntegrationPass`. Evolution-equation correctness — i.e. rate
  // expressions referencing only declared symbols — is enforced at
  // `add_scalar_evolution_equation()` time via
  // `validate_rate_expression_leaves_`, so `validate()` doesn't need to
  // re-walk those expressions. The user-side contract is: build the
  // recipe (add fails fast on bad rates), then call `validate()` for
  // belt-and-suspenders, then `emit_compute_function()`.
  void validate() const {
    PassContext pctx{RecipeView{*this}, CodeGenContext{}, std::nullopt, {}};
    PassManager pm;
    pm.emplace<SymbolValidationPass>();
    pm.emplace<TensorSpaceConsistencyPass>();
    pm.run(pctx);
  }

  // Recipe shapes the self-contained pipeline (emit_compute_function — used by
  // the standalone and MOOSE targets) cannot emit, as the exact reason
  // emit_compute_function throws, or nullopt when the shape is in scope.
  // Used by emit_compute_function as its first check (before any pass runs, so
  // pass diagnostics keep their priority); Target::can_emit sees every other
  // rejection through its dry run of emit().
  [[nodiscard]] auto self_contained_rejection() const
      -> std::optional<std::string> {
    if (!m_residual_equations.empty()) {
      return std::string(
          "ConstitutiveModel::emit_compute_function: implicit residual "
          "equations (add_scalar_residual_equation) are not supported by the "
          "self-contained (standalone / MOOSE) code path — they would be "
          "silently dropped. Strain-coupled residual materials are emitted "
          "only by NumSimMaterialTarget (graph-coupled, Mode B).");
    }
    return std::nullopt;
  }

  // Emit the generic compute function. Does not emit #include directives;
  // backends own the file-level framing (includes, namespacing, registration).
  //
  // Runs the Phase 1.2 pass pipeline: SymbolValidationPass → CodeEmitPass.
  // Future phases (TimeIntegrationPass, AlgorithmicTangentPass, …) plug
  // additional passes into this same pipeline.
  [[nodiscard]] auto emit_compute_function(
      LinearAlgebraEmitter const &la = default_linear_algebra_emitter()) const
      -> std::string {
    // Phase 2.2 (issue #68): TimeIntegrationPass synthesises new
    // outputs via the mutable-RecipeView arm. Working on a copy of
    // `*this` lets us keep `emit_compute_function()` const — the
    // public contract stays "emit produces source, no recipe state
    // change" while the pass's mutation lives only inside this call.
    // ConstitutiveModel is value-typed (vectors + shared_ptr handles)
    // so the copy is cheap relative to the codegen itself.
    // Strain-coupled implicit residuals (add_scalar_residual_equation) have NO
    // emit path on the self-contained (standalone / MOOSE-local) targets: the
    // self-contained pipeline below has no pass that lowers a residual into a
    // Newton solve, so a residual-only recipe would otherwise emit a compute
    // function that silently drops the declared state — a correctness hazard
    // (reject loudly, never drop). Implicit-residual emission lands only on the
    // graph-coupled NumSimMaterialTarget (Mode B: material_ref<local_newton> +
    // solve()); see the roadmap Phase D. Reject here rather than emit a partial
    // function.
    if (auto const reason = self_contained_rejection()) {
      throw std::runtime_error(*reason);
    }
    ConstitutiveModel working_copy = *this;
    PassContext pctx{RecipeView{working_copy}, CodeGenContext{},
                     std::nullopt, {}};
    pctx.linear_algebra = &la; // Phase 3b-2b: per-target dense-solve backend

    PassManager pm;
    pm.emplace<SymbolValidationPass>();
    pm.emplace<TensorSpaceConsistencyPass>();
    // State-variable lowering is registered only when the recipe has
    // evolution equations (the `state_variables_non_empty` precondition
    // would otherwise fail at run() on pure-elasticity recipes). Two
    // mutually-exclusive shapes:
    //   * default — TimeIntegrationPass + LocalJacobianPass emit
    //     `<sv>_residual` / `<sv>_jacobian` as outputs for an external
    //     Newton driver.
    //   * local-newton (issue #75, opt-in via `enable_local_newton`) —
    //     LocalNewtonLoweringPass records an in-function Newton solve;
    //     CodeEmitPass renders the loop and the state variable becomes
    //     a `<sv>_out` parameter instead of R/J outputs.
    if (!m_evolution_equations.empty()) {
      if (m_local_newton) {
        pm.emplace<LocalNewtonLoweringPass>();
      } else {
        pm.emplace<TimeIntegrationPass>();
        pm.emplace<LocalJacobianPass>();
      }
    }
    // Phase 3b-1 (issue #35): consistent-tangent synthesis. Registered AFTER
    // state-variable lowering (so `pctx.newton_segments` — the converged-state
    // seam — is populated) and BEFORE CodeEmitPass (so the synthesised rank-4
    // tangent outputs render in the same sweep). Opt-in via
    // `add_algorithmic_tangent`.
    if (!m_tangents.empty()) {
      pm.emplace<AlgorithmicTangentPass>();
    }
    pm.emplace<CodeEmitPass>();
    pm.run(pctx);
    if (!pctx.compute_function_source) {
      throw std::runtime_error(
          "ConstitutiveModel::emit_compute_function: pass pipeline finished "
          "without populating compute_function_source. Did CodeEmitPass run?");
    }
    return std::move(*pctx.compute_function_source);
  }

  // ─── Read-only accessors for backends ───────────────────────────

  [[nodiscard]] auto symbols() const noexcept
      -> std::span<SymbolDecl const> {
    return m_symbols;
  }

  [[nodiscard]] auto outputs() const noexcept
      -> std::span<OutputDecl const> {
    return m_outputs;
  }

  // Helpers for backends to find specific roles.
  [[nodiscard]] auto find_input_by_role(Role const &role) const
      -> SymbolDecl const * {
    for (auto const &s : m_symbols) {
      if (s.category == SymbolDecl::Category::Input && s.role == role) {
        return &s;
      }
    }
    return nullptr;
  }

  [[nodiscard]] auto find_output_by_role(Role const &role) const
      -> OutputDecl const * {
    for (auto const &o : m_outputs) {
      if (o.role == role) {
        return &o;
      }
    }
    return nullptr;
  }

  // Cached views maintained incrementally by the add_* methods — avoids
  // an O(N) filter on every call. Backends typically call these multiple
  // times per emit.
  //
  // **Span invalidation warning:** these accessors return a non-owning
  // span over `m_*_cache`, which is a `std::vector` that grows via
  // `push_back` inside `add_*`. Any caller that stores a span across a
  // subsequent `add_*` call risks the underlying vector reallocating —
  // the span's pointer-plus-size capture is then stale. The hazard
  // doesn't exist in Phase 1.2 passes (model construction is complete
  // before passes run), but Phase 2 mutating passes that synthesise
  // symbols mid-pipeline must re-acquire the span after every mutation.
  // Don't store a long-lived span across mutations.
  [[nodiscard]] auto parameters() const noexcept
      -> std::span<SymbolDecl const> {
    return m_parameters_cache;
  }

  [[nodiscard]] auto inputs() const noexcept
      -> std::span<SymbolDecl const> {
    return m_inputs_cache;
  }

  // Phase 2.1: state-variable declarations. Each entry is a single
  // StateVariable; the corresponding "current" and "_old" SymbolDecl
  // entries live in `m_symbols` (categories StateVariableCurrent /
  // StateVariableOld). Empty for recipes without internal state (e.g.
  // pure elasticity).
  [[nodiscard]] auto state_variables() const noexcept
      -> std::span<StateVariable const> {
    return m_state_variables;
  }

  // Phase 2.2 (issue #68): evolution-equation declarations. Empty for
  // recipes without rate-form constitutive equations. Consumed by
  // TimeIntegrationPass to synthesise the discrete residual outputs.
  [[nodiscard]] auto evolution_equations() const noexcept
      -> std::span<EvolutionEquation const> {
    return m_evolution_equations;
  }

  [[nodiscard]] auto residual_equations() const noexcept
      -> std::span<ResidualEquation const> {
    return m_residual_equations;
  }

  // Phase 3a-2 (issue #75): opt into in-function local Newton solving.
  // When enabled (and the recipe has evolution equations),
  // `emit_compute_function` registers `LocalNewtonLoweringPass` instead
  // of the residual/Jacobian-output passes (TimeIntegration + LocalJacobian):
  // the generated function solves each scalar state variable internally
  // and exposes it as a `<sv>_out` parameter, rather than emitting
  // `<sv>_residual` / `<sv>_jacobian` outputs for an external driver.
  // Default OFF — recipes keep the external-driver (R/J-output) shape
  // unless they ask for the solve.
  void enable_local_newton(NewtonOptions opts = {}) {
    m_local_newton = true;
    m_newton_options = opts;
  }
  [[nodiscard]] auto local_newton_enabled() const noexcept -> bool {
    return m_local_newton;
  }
  [[nodiscard]] auto newton_options() const noexcept -> NewtonOptions {
    return m_newton_options;
  }

  // ─── Algorithmic tangent (Phase 3b-1, issue #35) ────────────────
  //
  // Request a consistent tangent `dσ/dε` emitted as a rank-4 tensor output
  // `name`. `of_output` must name a tensor output (added via add_output);
  // `wrt_input` a tensor input (added via add_tensor_input). Existence and
  // rank are checked at emit time by AlgorithmicTangentPass, where the full
  // output set is final. Opt-in: a recipe with no tangent specs runs no
  // tangent pass (mirrors enable_local_newton). The emitted output is tagged
  // `roles::ConsistentTangent`.
  void add_algorithmic_tangent(std::string name, std::string of_output,
                               std::string wrt_input) {
    // Security (PR #82 round-3): the tangent name flows UNESCAPED into the
    // generated function signature as `<name>_out`. SymbolValidationPass
    // identifier-checks declared symbols/outputs, but it runs BEFORE
    // AlgorithmicTangentPass materialises the tangent output — so the tangent
    // name would otherwise never be validated. An invalid name (`;`, spaces,
    // `)`) is a malformed-output / code-injection vector. Reject it here, at
    // the API, mirroring the model-name guard in the constructor.
    if (!SymbolValidationPass::is_valid_cxx_identifier(name)) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': algorithmic-tangent name '{}' is not a "
          "valid C++ identifier (it becomes the generated `<name>_out` "
          "parameter). Use a [A-Za-z_][A-Za-z0-9_]* name that is not a C++ "
          "keyword.",
          m_name, name));
    }
    assert_output_name_available(name); // reserve vs outputs + symbols
    for (auto const &t : m_tangents) {
      if (t.name == name) {
        throw std::runtime_error(
            "ConstitutiveModel::add_algorithmic_tangent: a tangent named '" +
            name + "' was already requested.");
      }
    }
    m_tangents.push_back(
        {std::move(name), std::move(of_output), std::move(wrt_input)});
  }

  // #108 material-compiler front-end: derive a hyperelastic material from its
  // energy potential ψ instead of writing the stress by hand. Registers the
  // stress output (∂ψ/∂ε) and the consistent tangent (∂²ψ/∂ε² = ∂stress/∂ε),
  // both via tenscas::diff — the AceGen "differentiate the potential" paradigm.
  //
  //   `stress_name`  — name of the emitted stress (roles::Stress for a symmetric
  //                    input, roles::FirstPiolaStress otherwise).
  //   `energy`       — the scalar strain-energy density ψ (a tensor-to-scalar
  //                    expression built from `strain` + parameters).
  //   `strain`       — the strain input to differentiate against. MUST be a
  //                    registered input leaf (the handle from add_tensor_input),
  //                    not a derived measure, and `energy` must depend on it —
  //                    both are checked, loudly. Its name is recovered from the
  //                    handle so the stress and tangent differentiate w.r.t. the
  //                    SAME leaf (no separate, desyncable name argument).
  //   `tangent_name` — name of the emitted rank-4 consistent tangent.
  //
  // The derived tangent inherits its symmetry from `strain`: a symmetric
  // (roles::Strain) leaf gives the minor-symmetric tangent; a non-symmetric leaf
  // (roles::DeformationGradient) does not. The human writes only ψ; stress and
  // tangent are derived. This is the front-end slice of #108 (hyperelastic); the
  // plastic return-map front-end and the compile-time reduction pass are separate,
  // LATER slices — and note this helper eagerly derives-and-discards ψ (it stores
  // only the results), so those slices need a STORED-potential representation, not
  // an extension of this eager pattern.
  void add_hyperelastic_potential(
      std::string stress_name,
      tenscas::expression_holder<tenscas::tensor_to_scalar_expression> const &energy,
      tenscas::expression_holder<tenscas::tensor_expression> const &strain,
      std::string tangent_name) {
    // Recover the strain input's registered name by node identity — deriving it
    // from the handle (rather than taking a second string) makes the stress diff
    // and the tangent diff use the same leaf by construction.
    std::string strain_name;
    SymbolDecl const *input = nullptr;
    for (auto const &sym : m_tensor_symbols) {
      if (sym.second.data().get() == strain.data().get()) {
        strain_name = sym.first;
        // m_tensor_symbols also holds state-variable current/_old handles, which
        // are NOT valid strains; require Category::Input specifically.
        for (auto const &in : m_inputs_cache)
          if (in.name == strain_name) {
            input = &in;
            break;
          }
        break;
      }
    }
    if (!input) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': add_hyperelastic_potential's `strain` must be "
          "a registered tensor INPUT (the handle returned by add_tensor_input) — "
          "not a state variable or a derived expression.",
          m_name));
    }
    // The energy must at least mention the strain leaf, else ∂ψ/∂ε ≡ 0 emits an
    // inert zero stress and tangent. This is a leaf-PRESENCE check (it does not
    // catch a pathological energy where the strain appears but cancels to a zero
    // gradient); it rejects the common "built ψ from the wrong input" mistake
    // loudly rather than shipping a silently-null material.
    LeafCollector lc;
    lc.collect_t2s(energy);
    bool depends = false;
    for (auto const &leaf : lc.tensor_names())
      if (leaf == strain_name) {
        depends = true;
        break;
      }
    if (!depends) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': the strain-energy passed to "
          "add_hyperelastic_potential does not depend on strain '{}'; ∂ψ/∂{} "
          "would be identically zero (an inert stress and tangent).",
          m_name, strain_name, strain_name));
    }
    auto stress = tenscas::diff(energy, strain); // σ = ∂ψ/∂ε
    add_output(stress_name, std::move(stress),
               input->role.is_symmetric ? roles::Stress : roles::FirstPiolaStress);
    // add_algorithmic_tangent validates AFTER add_output has committed; roll the
    // stress output back on throw so a bad tangent_name leaves the model unchanged
    // (strong exception guarantee) instead of half-registered.
    try {
      add_algorithmic_tangent(std::move(tangent_name), std::move(stress_name),
                              std::move(strain_name)); // ∂σ/∂ε = ∂²ψ/∂ε²
    } catch (...) {
      m_outputs.pop_back();
      throw;
    }
  }

  // J2 radial-return front-end (#108, isotropic + associative + von-Mises).
  //
  // The author writes PHYSICS only:
  //   `plastic_multiplier` — the scalar state variable Δγ (Newton unknown),
  //                          from add_scalar_state_variable.
  //   `trial_stress`       — the elastic-predictor stress s_trial(ε) (e.g.
  //                          2G·dev(ε)); a tensor expression in the strain
  //                          input.
  //   `stress_symbol`      — a BARE stress-placeholder tensor leaf used only
  //                          to write the yield function. It must NOT be a
  //                          registered input (it is substituted out of every
  //                          emitted expression; a registered leaf would emit
  //                          as an unused parameter). Recovered by name for the
  //                          differentiation + a leak check.
  //   `yield`              — the yield function f(σ, Δγ) written against
  //                          `stress_symbol` (and, via the hardening law, the
  //                          state Δγ). E.g. f = ‖dev σ‖ − (σy + H·Δγ).
  //   `return_coeff`       — the return coefficient c (2G for J2).
  //
  // and the helper DERIVES the associative radial return, reproducing the
  // hand-written J2 return-map from physics:
  //   n(σ)    = ∂f/∂σ                             (associative flow direction)
  //   n_trial = n(σ)│_{σ = s_trial}               (radial return: n is constant
  //                                                along the return path)
  //   R(Δγ)   = f(s_trial, Δγ) − c·Δγ             (scalar consistency residual)
  //   σ       = s_trial − c·Δγ·n_trial            (return-mapped stress output)
  //   ∂σ/∂ε                                        (consistent tangent, wired via
  //                                                add_algorithmic_tangent)
  //
  // ⚠ CONTRACT — this is J2 radial return, NOT a general "any yield" reducer.
  // The reduction `R = f(s_trial) − c·Δγ` and `σ = s_trial − c·Δγ·n` are exact
  // ONLY when the flow direction `n = ∂f/∂σ` is a UNIT DEVIATOR that stays fixed
  // along the return path — i.e. an isotropic, associative, von-Mises yield
  // written with the `‖dev σ‖` measure, and `return_coeff` chosen to match
  // (`2G` for that measure). The caller owns this — it is NOT auto-checked,
  // because a symbolic unit-deviator test is unsound in cas (trace(dev X) does
  // not fold to zero; a numeric probe would bloat this public header). Passing
  // a yield that violates it produces a SILENTLY WRONG material that a self-FD
  // tangent check cannot detect (the tangent is consistent with the wrong
  // stress by construction). Specifically UNSUPPORTED — will mis-emit with no
  // error:
  //   * pressure-dependent yields (Drucker-Prager `+α·tr σ`): n not deviatoric;
  //   * the equivalent-stress form `f = √(3/2)·‖dev σ‖ − σy`: ‖n‖ = √(3/2) ≠ 1,
  //     so no single `return_coeff` makes both R and σ correct — use `‖dev σ‖`;
  //   * kinematic hardening / back-stress (evolving n): reduction assumes n_trial
  //     frozen at trial (P3 below rejects the second tensor input it would need).
  // The guards that ARE enforced: `stress_symbol` is a bare rank-2 leaf of
  // `trial_stress`'s dimension, and the yield references no registered tensor
  // symbol (input or tensor state variable) besides it (rejects back-stress and
  // second-measure coupling).
  //
  // The strain input (the tangent's `wrt_input`) is recovered as the unique
  // registered tensor input appearing in `trial_stress`.
  //
  // SCOPE (MVP): the plastic branch only — no elastic/plastic KKT switch
  // (deferred, gated on cas piecewise #241) and no εᵖ tensor history. Also note
  // `n = dev σ/‖dev σ‖` is singular (0/0 → NaN) at a purely volumetric trial
  // state; the loading must have a non-zero deviatoric trial stress. There is
  // no elastic/plastic KKT switch in the recipe: on a step whose trial state is
  // INSIDE the yield surface (f(s_trial) < 0) the generated material clamps
  // Δγ to 0, so the stress is the elastic one, and NumSimMaterialTarget emits
  // the consistent tangent with its implicit coupling term gated on the
  // accepted increment being a root of R (not clamped), i.e. the elastic
  // tangent there. This is the exact shape of the `J2Return` golden; the
  // front-end derives it.
  void add_j2_radial_return(
      ScalarStateVariableHandle const &plastic_multiplier,
      tenscas::expression_holder<tenscas::tensor_expression> const &trial_stress,
      tenscas::expression_holder<tenscas::tensor_expression> const &stress_symbol,
      tenscas::expression_holder<tenscas::tensor_to_scalar_expression> const &yield,
      tenscas::expression_holder<tenscas::scalar_expression> const &return_coeff,
      std::string stress_name,
      std::string tangent_name) {
    // (1) The plastic-multiplier handle must belong to this model.
    [[maybe_unused]] auto const pm_idx = resolve_scalar_state_var_index_(
        plastic_multiplier, "add_j2_radial_return");

    // (2) Recover the placeholder leaf's name — it must be a single bare tensor
    // LEAF, checked structurally. (`collect_tensor` only gathers leaf NAMES, so
    // `2*sigma` / `dev(sigma)` would pass a name-count test; cas then
    // differentiates / substitutes w.r.t. a non-leaf and silently derives
    // `n == 0`, i.e. a stress with no return correction.)
    auto const *ph_leaf =
        stress_symbol.is_valid()
            ? dynamic_cast<tenscas::tensor const *>(stress_symbol.data().get())
            : nullptr;
    if (ph_leaf == nullptr) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': add_j2_radial_return's `stress_symbol` "
          "must be a single bare tensor leaf (e.g. "
          "tenscas::make_expression<tenscas::tensor>(\"sigma\", dim, 2)) used only to "
          "write the yield function — not a compound expression.",
          m_name));
    }
    std::string const sigma_name = ph_leaf->name();
    // The placeholder is substituted by the trial stress, so it must be a rank-2
    // tensor of the same dimension (else the derived flow direction mixes
    // dimensions and the emitted material is ill-formed).
    if (!trial_stress.is_valid() || ph_leaf->rank() != 2 ||
        trial_stress.get().rank() != 2 ||
        ph_leaf->dim() != trial_stress.get().dim()) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': add_j2_radial_return's `stress_symbol` "
          "'{}' (dim {}, rank {}) must be a rank-2 tensor of the same dimension "
          "as `trial_stress` (dim {}, rank {}).",
          m_name, sigma_name, ph_leaf->dim(), ph_leaf->rank(),
          trial_stress.get().dim(), trial_stress.get().rank()));
    }

    // The placeholder must be a bare leaf, NOT a registered symbol: it is
    // substituted out of every emitted expression, so a registered leaf would
    // survive only as an unused function parameter. `m_tensor_symbols` (not just
    // the inputs) so a tensor state variable's current/_old handle is caught too.
    for (auto const &[nm, unused_handle] : m_tensor_symbols) {
      if (nm == sigma_name) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': add_j2_radial_return's `stress_symbol` "
            "('{}') is a registered tensor symbol. The stress placeholder must be "
            "a bare cas leaf (never add_tensor_input'd) — it is substituted out of "
            "the residual and stress, and a registered leaf would emit as an "
            "unused parameter.",
            m_name, sigma_name));
      }
    }

    // (3) The yield must depend on the placeholder, else ∂f/∂σ ≡ 0 (an inert
    // zero flow direction and a degenerate elastic 'return').
    LeafCollector fy;
    fy.collect_t2s(yield);
    bool yield_depends = false;
    for (auto const &leaf : fy.tensor_names())
      if (leaf == sigma_name) {
        yield_depends = true;
        break;
      }
    if (!yield_depends) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': the yield function passed to "
          "add_j2_radial_return does not depend on the stress placeholder "
          "'{}'; ∂f/∂σ would be identically zero (no plastic flow). Write the "
          "yield in terms of `stress_symbol`.",
          m_name, sigma_name));
    }

    // (3b) The yield must reference NO registered tensor symbol — only the bare
    // stress placeholder (plus scalars: Δγ, params). A registered tensor leaf in
    // the yield (an input OR a tensor state variable's current/_old handle) means
    // a back-stress / second tensor measure (kinematic hardening, a second
    // strain), whose coupling the frozen-`n_trial` radial-return reduction does
    // not capture and which the single-`wrt_input` tangent would silently omit.
    // Reject it loudly rather than emit a wrong material. (The strain enters
    // legitimately only through `trial_stress`, never the yield.)
    for (auto const &leaf : fy.tensor_names()) {
      if (leaf == sigma_name) continue;
      for (auto const &[nm, unused_handle] : m_tensor_symbols) {
        if (nm == leaf) {
          throw std::runtime_error(std::format(
              "ConstitutiveModel '{}': the yield passed to add_j2_radial_return "
              "references registered tensor symbol '{}' besides the stress "
              "placeholder '{}'. J2 radial return supports only an isotropic "
              "yield f(σ, Δγ) — a back-stress or second tensor measure (kinematic "
              "hardening, a second strain) is not reducible this way and its "
              "coupling would be dropped from the consistent tangent.",
              m_name, leaf, sigma_name));
        }
      }
    }

    // (4) Recover the strain input: the unique registered tensor input that the
    // trial stress depends on (the tangent differentiates σ w.r.t. it).
    LeafCollector ts;
    ts.collect_tensor(trial_stress);
    std::string strain_name;
    for (auto const &leaf : ts.tensor_names()) {
      for (auto const &in : m_inputs_cache) {
        if (in.name == leaf) {
          if (!strain_name.empty() && strain_name != leaf) {
            throw std::runtime_error(std::format(
                "ConstitutiveModel '{}': add_j2_radial_return could not "
                "identify a unique strain input — `trial_stress` depends on more "
                "than one registered tensor input ('{}' and '{}'). The MVP "
                "supports a single strain measure.",
                m_name, strain_name, leaf));
          }
          strain_name = leaf;
        }
      }
    }
    if (strain_name.empty()) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': add_j2_radial_return's `trial_stress` "
          "references no registered tensor input — the consistent tangent has "
          "nothing to differentiate against. Build the trial stress from an "
          "add_tensor_input strain leaf.",
          m_name));
    }

    // (5) Derive the return map. n = ∂f/∂σ; evaluate n and f at the trial state
    // by substituting the placeholder with the trial stress.
    auto n = tenscas::diff(yield, stress_symbol);              // ∂f/∂σ (tensor)
    auto f_trial = tenscas::substitute(yield, stress_symbol, trial_stress); // t2s
    auto n_trial = tenscas::substitute(n, stress_symbol, trial_stress);     // tensor
    auto dg = plastic_multiplier.current;
    auto residual = f_trial - return_coeff * dg;           // R(Δγ) = f(s_trial)−c·Δγ
    auto stress = trial_stress - (return_coeff * dg) * n_trial; // σ = s_trial−c·Δγ·n

    // (6) Commit. Order: residual → stress output → tangent, with rollback so a
    // late failure (bad tangent name, collision) leaves the model unchanged
    // (strong exception guarantee). Each add_* validates fully before it
    // mutates, so at any throw point exactly the earlier-committed pieces are
    // present — the pops are unconditional (matching add_hyperelastic_potential).
    add_scalar_residual_equation(plastic_multiplier, std::move(residual),
                                 "J2 consistency residual (derived)");
    try {
      add_output(stress_name, std::move(stress), roles::Stress);
      try {
        add_algorithmic_tangent(std::move(tangent_name), std::move(stress_name),
                                std::move(strain_name)); // ∂σ/∂ε
      } catch (...) {
        m_outputs.pop_back();
        throw;
      }
    } catch (...) {
      m_residual_equations.pop_back();
      throw;
    }
  }

  [[nodiscard]] auto algorithmic_tangent_enabled() const noexcept -> bool {
    return !m_tangents.empty();
  }
  [[nodiscard]] auto tangents() const noexcept
      -> std::span<TangentSpec const> {
    return m_tangents;
  }

  // Symbol → expression maps. Exposed for the Phase 1.2 pass framework so
  // a CodeEmitPass can register them with a CodeGenContext without having
  // to re-derive them from `symbols()` (which loses the expression handle).
  [[nodiscard]] auto scalar_symbol_map() const noexcept -> auto const & {
    return m_scalar_symbols;
  }

  [[nodiscard]] auto tensor_symbol_map() const noexcept -> auto const & {
    return m_tensor_symbols;
  }

private:
  friend struct physics_ir::resolved_integration;

  // ─── Test-only friends ──────────────────────────────────────────
  //
  // PR #66 round-2 review #5: grants negative-path tests in `tests/`
  // controlled write access to `m_symbols` and `m_state_variables` so
  // they can simulate the corruption shapes Phase 2.2+ mutating passes
  // might produce. Placed under the `private:` label (rather than the
  // public block) so a reader scanning the class layout doesn't mistake
  // the line for a public-API affordance.
  //
  // Lives in the `testing_detail::` sub-namespace — both as a marker
  // ("if you're writing production code and naming this, you've taken
  // a wrong turn") and to keep the friend's reachable surface narrow
  // from production-namespace TUs.
  //
  // The struct is declared here but never defined inside
  // `numsim::codegen`; tests provide the only definition (see
  // `tests/StateVariableTest.cpp`). Keeping the surface to a single
  // friend struct means a single ODR slot in the test binary; if a
  // future test TU needs the same access, factor the definition to a
  // shared `tests/internal/` header rather than redefining it.
  friend struct testing_detail::state_variable_alignment_access;
  // Phase 2.1 (M1+M2 in REVIEW-pr-58.md): reject a duplicate symbol
  // name at add time, with a clear pipeline-misconfiguration message.
  // Two collision modes this catches:
  //   1. Calling `add_*("foo", ...)` twice (direct shadow).
  //   2. Adding an input named `<name>_old` followed by adding a state
  //      variable named `<name>` (the auto-generated `_old` symbol
  //      collides with the prior input). Or the reverse order.
  // Both produced silent corruption pre-fix: duplicate SymbolDecl
  // entries that `unordered_map::emplace` masked in the lookup but
  // survived in `m_symbols` and the symbol maps, leading to
  // uncompilable generated code or wrong-decl resolution.
  void assert_symbol_name_available(std::string_view name) const {
    for (auto const &existing : m_symbols) {
      if (existing.name == name) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': symbol name '{}' is already declared. "
            "Pick a unique name. (If you tried to add a state variable, "
            "remember that the auto-generated `<name>{}` paired symbol is "
            "also reserved — do not separately declare an input or "
            "parameter with that suffix.)",
            m_name, name, state_variable_old_suffix));
      }
    }
    // Symmetric with assert_output_name_available (PR #78 round-2): a
    // symbol must also not clash with an already-declared output, else a
    // state var / output declared in EITHER order collides on the MOOSE
    // property name `<Model>_<name>` + the `_<name>` member.
    for (auto const &o : m_outputs) {
      if (o.name == name) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': name '{}' is already declared as an "
            "output; a symbol (parameter / input / state variable) cannot "
            "reuse it. Backends derive member + MOOSE property names from "
            "both.",
            m_name, name));
      }
    }
  }

  // PR #78 review #2: an output's name must not clash with a symbol (param,
  // input, or state variable) or another output — backends derive both
  // C++ member names and MOOSE property names (`<Model>_<name>`) from these,
  // so a clash produces a duplicate-property / redefinition in generated
  // code. e.g. a state variable `alpha` + an output `alpha` would both emit
  // `declareProperty<Real>("<Model>_alpha")`.
  void assert_output_name_available(std::string_view name) const {
    for (auto const &s : m_symbols) {
      if (s.name == name) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': output name '{}' clashes with an "
            "existing symbol (parameter / input / state variable). Backends "
            "derive member + MOOSE property names from both; pick a unique "
            "output name.",
            m_name, name));
      }
    }
    for (auto const &o : m_outputs) {
      if (o.name == name) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': output '{}' is already declared.",
            m_name, name));
      }
    }
    // NOTE (PR #82 review): tangent-request names are intentionally NOT scanned
    // here. AlgorithmicTangentPass materializes the tangent via add_output(<the
    // tangent name>), which must be allowed. A user add_output colliding with a
    // tangent name is instead caught at emit (the pass's add_output throws
    // "output already declared"); a tangent colliding with an existing output is
    // caught at request time by add_algorithmic_tangent's own check.
  }

  // Reject a user-defined Role that shares a name with a `roles::` catalogue
  // entry but carries different attribute values. Name-only equality means
  // such a mismatch would otherwise silently mis-route through
  // find_*_by_role and confuse backends. Called from every `add_*` so the
  // error surfaces at the offending call, not at emit time.
  static void validate_role_attributes(Role const &r) {
    auto check = [&](Role const &canon, char const *constant_name) {
      if (r.name != canon.name) return;
      if (r.is_stateful   != canon.is_stateful
       || r.is_driving    != canon.is_driving
       || r.is_symmetric  != canon.is_symmetric
       || r.expected_rank != canon.expected_rank) {
        throw std::runtime_error(std::format(
            "Role '{}' shares its name with predefined {} but carries "
            "different attribute values. Either use the predefined constant "
            "directly, or pick a different name for the custom role.",
            r.name, constant_name));
      }
    };
    check(roles::Strain,              "roles::Strain");
    check(roles::StrainIncrement,     "roles::StrainIncrement");
    check(roles::DeformationGradient, "roles::DeformationGradient");
    check(roles::Stress,              "roles::Stress");
    check(roles::FirstPiolaStress,    "roles::FirstPiolaStress");
    check(roles::ConsistentTangent,   "roles::ConsistentTangent");
    check(roles::Temperature,         "roles::Temperature");
    check(roles::History,             "roles::History");
    check(roles::Dissipation,         "roles::Dissipation");
    check(roles::Other,               "roles::Other");
  }

  // Phase 2.2 (issue #68): auto-register a `dt` scalar parameter on
  // the first add_*_evolution_equation call. If the user has already
  // declared a symbol named `dt`, reuse it — don't throw on the name
  // collision the way `assert_symbol_name_available` would.
  //
  // Default value is NaN (PR #69 round-1 #2): the framework MUST
  // supply the actual time step at runtime. A forgotten dt wiring then
  // propagates NaN through `(α − α_old)/dt − rate`, which is loudly
  // visible in any Newton residual check or numeric inspection. A
  // default of 0.0 would silently produce Inf/-Inf, harder to triage.
  void ensure_dt_symbol_registered_() {
    for (auto const &s : m_symbols) {
      if (s.name == state_time_step_name) return;
    }
    add_parameter(std::string{state_time_step_name},
                  std::numeric_limits<double>::quiet_NaN(),
                  "time step (framework-supplied; auto-registered "
                  "by the first add_*_evolution_equation call). "
                  "Default is NaN — the framework must overwrite it.");
    // Mark the auto-registered symbol as the time step (PR #78 review #4):
    // backends route it specially (MOOSE → `_dt`). add_parameter pushed
    // the decl to both m_symbols and m_parameters_cache.
    m_symbols.back().is_time_step = true;
    m_parameters_cache.back().is_time_step = true;
  }

  // Resolve a ScalarStateVariableHandle to its index in m_state_variables,
  // with the cross-recipe-hijack + bare-leaf defenses (PR #69 round-1 #3).
  // `caller` names the public method for the diagnostic. Shared by
  // add_scalar_evolution_equation and add_scalar_residual_equation.
  [[nodiscard]] auto resolve_scalar_state_var_index_(
      ScalarStateVariableHandle const &state_var, std::string_view caller) const
      -> std::size_t {
    if (state_var.model_token == nullptr) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': {} handle has no model token. Handles must "
          "come from add_scalar_state_variable on this model — "
          "manually-constructed handles are not accepted.",
          m_name, caller));
    }
    if (state_var.model_token != this) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': {} handle came from a different "
          "ConstitutiveModel (handle.model_token = {}, this = {}). Each handle "
          "is bound to the recipe that created it; cross-recipe use would "
          "silently bind by name and discretise the wrong state variable.",
          m_name, caller, static_cast<void const *>(state_var.model_token),
          static_cast<void const *>(this)));
    }
    auto const *typed =
        dynamic_cast<tenscas::scalar const *>(state_var.current.data().get());
    if (!typed) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': {} handle's `current` is not a bare scalar "
          "leaf symbol. Handles must come from add_scalar_state_variable — you "
          "cannot synthesise one from a compound expression like `K * alpha`.",
          m_name, caller));
    }
    auto const &sv_name = typed->name();
    for (std::size_t i = 0; i < m_state_variables.size(); ++i) {
      if (m_state_variables[i].kind == SymbolDecl::Kind::Scalar &&
          m_state_variables[i].name == sv_name) {
        return i;
      }
    }
    std::string registered;
    for (auto const &sv : m_state_variables) {
      if (sv.kind == SymbolDecl::Kind::Scalar) {
        if (!registered.empty()) registered += ", ";
        registered += sv.name;
      }
    }
    throw std::runtime_error(std::format(
        "ConstitutiveModel '{}': {} handle names scalar state variable '{}' but "
        "no such state variable is registered on this model. Did the handle "
        "come from a different ConstitutiveModel, or was the state variable "
        "added with add_tensor_state_variable instead? Registered scalar state "
        "variables: [{}].",
        m_name, caller, sv_name, registered));
  }

  // #92: tensor analogue of resolve_scalar_state_var_index_ (same token safety).
  [[nodiscard]] auto resolve_tensor_state_var_index_(
      TensorStateVariableHandle const &state_var, std::string_view caller) const
      -> std::size_t {
    if (state_var.model_token == nullptr || state_var.model_token != this) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': {} handle has no/foreign model token — "
          "handles must come from add_tensor_state_variable on this model.",
          m_name, caller));
    }
    auto const *typed =
        dynamic_cast<tenscas::tensor const *>(state_var.current.data().get());
    if (!typed) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': {} handle's `current` is not a bare tensor "
          "leaf symbol.",
          m_name, caller));
    }
    auto const &sv_name = typed->name();
    for (std::size_t i = 0; i < m_state_variables.size(); ++i) {
      if (m_state_variables[i].kind == SymbolDecl::Kind::Tensor &&
          m_state_variables[i].name == sv_name) {
        return i;
      }
    }
    throw std::runtime_error(std::format(
        "ConstitutiveModel '{}': {} handle names tensor state variable '{}' but "
        "no such tensor state variable is registered on this model.",
        m_name, caller, sv_name));
  }

  // #92: a state variable is EITHER solved (residual) OR updated post-solve
  // (update equation), and carries at most one update equation. Reject at the
  // API (fail-early) rather than only at emit. (The reverse — a residual added
  // AFTER an update on the same state — is caught at emit by the target's
  // scope guard.)
  void assert_update_target_free_(std::size_t idx,
                                  std::string_view caller) const {
    for (auto const &u : m_update_equations) {
      if (u.state_variable_idx == idx) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': {} — internal variable '{}' already has an "
            "update equation.",
            m_name, caller, m_state_variables[idx].name));
      }
    }
    for (auto const &r : m_residual_equations) {
      if (r.state_variable_idx == idx) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': {} — state variable '{}' is solved by a "
            "residual; it cannot also be an internal variable (update equation).",
            m_name, caller, m_state_variables[idx].name));
      }
    }
  }

  // A scalar state variable carries EXACTLY ONE evolution mechanism — a rate
  // (EvolutionEquation) or an implicit residual (ResidualEquation). Reject a
  // second binding rather than emitting a contradictory material.
  void assert_state_var_unbound_(std::size_t idx, std::string_view sv_name,
                                 std::string_view caller) const {
    for (auto const &e : m_evolution_equations) {
      if (e.state_variable_idx == idx) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': {} — state variable '{}' already has a "
            "rate evolution equation; a state variable carries at most one "
            "rate or residual.",
            m_name, caller, sv_name));
      }
    }
    for (auto const &r : m_residual_equations) {
      if (r.state_variable_idx == idx) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': {} — state variable '{}' already has an "
            "implicit residual equation; a state variable carries at most one "
            "rate or residual.",
            m_name, caller, sv_name));
      }
    }
  }

  // Like validate_rate_expression_leaves_ but for a t2s residual: every leaf
  // (scalar AND tensor) must be a declared symbol, and the state must itself
  // appear (else ∂R/∂x ≡ 0 — a singular Newton Jacobian).
  void validate_residual_expression_leaves_(
      tenscas::expression_holder<tenscas::tensor_to_scalar_expression> const &residual,
      std::string_view sv_name) const {
    LeafCollector lc;
    lc.collect_t2s(residual);
    std::vector<std::string> missing;
    for (auto const &leaf_name : lc.scalar_names()) {
      bool found = false;
      for (auto const &[name, _] : m_scalar_symbols)
        if (name == leaf_name) { found = true; break; }
      if (!found) missing.push_back("scalar '" + leaf_name + "'");
    }
    for (auto const &leaf_name : lc.tensor_names()) {
      bool found = false;
      for (auto const &[name, _] : m_tensor_symbols)
        if (name == leaf_name) { found = true; break; }
      if (!found) missing.push_back("tensor '" + leaf_name + "'");
    }
    if (!missing.empty()) {
      std::string msg = std::format(
          "ConstitutiveModel '{}': add_scalar_residual_equation residual for "
          "state variable '{}' references undeclared symbol(s):",
          m_name, sv_name);
      for (auto const &m : missing) msg += std::format("\n  - {}", m);
      msg += "\nCall add_scalar_input / add_tensor_input / add_parameter before "
             "referencing a symbol in a residual.";
      throw std::runtime_error(msg);
    }
    if (!lc.scalar_names().contains(std::string(sv_name))) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': add_scalar_residual_equation residual for "
          "state variable '{}' does not reference its own state — the residual "
          "must depend on '{}' (else ∂R/∂{} ≡ 0, a singular Newton Jacobian).",
          m_name, sv_name, sv_name, sv_name));
    }
  }

  // PR #69 round-1 #4: validate that the leaves of a rate expression
  // are all registered symbols on this model. Called from
  // `add_scalar_evolution_equation` to fail fast in the user's stack
  // frame, rather than letting the bug surface from CodeEmitPass after
  // TimeIntegrationPass has synthesised an output referencing the
  // undeclared leaf. Mirrors the leaf-validity check in
  // SymbolValidationPass::run but anchored at the recipe-build call.
  void validate_rate_expression_leaves_(
      tenscas::expression_holder<tenscas::scalar_expression> const &rate,
      std::string_view sv_name) const {
    LeafCollector lc;
    lc.collect_scalar(rate);
    std::vector<std::string> missing;
    for (auto const &leaf_name : lc.scalar_names()) {
      bool found = false;
      for (auto const &[name, _] : m_scalar_symbols) {
        if (name == leaf_name) { found = true; break; }
      }
      if (!found) missing.push_back("scalar '" + leaf_name + "'");
    }
    for (auto const &leaf_name : lc.tensor_names()) {
      bool found = false;
      for (auto const &[name, _] : m_tensor_symbols) {
        if (name == leaf_name) { found = true; break; }
      }
      if (!found) missing.push_back("tensor '" + leaf_name + "'");
    }
    if (!missing.empty()) {
      std::string msg = std::format(
          "ConstitutiveModel '{}': add_scalar_evolution_equation rate "
          "expression for state variable '{}' references undeclared "
          "symbol(s):",
          m_name, sv_name);
      for (auto const &m : missing) {
        msg += std::format("\n  - {}", m);
      }
      msg += "\nCall add_scalar_input / add_tensor_input / add_parameter "
             "before referencing a symbol in a rate expression.";
      throw std::runtime_error(msg);
    }
  }

  std::string m_name;
  std::vector<SymbolDecl> m_symbols;
  std::vector<SymbolDecl> m_parameters_cache;
  std::vector<SymbolDecl> m_inputs_cache;
  std::vector<OutputDecl> m_outputs;
  std::vector<StateVariable> m_state_variables; // Phase 2.1
  std::vector<EvolutionEquation> m_evolution_equations; // Phase 2.2
  std::vector<UpdateEquation> m_update_equations;       // #92 internal-var updates
  std::vector<ResidualEquation> m_residual_equations;   // Phase D strain-coupled
  bool m_local_newton = false;          // Phase 3a-2 (issue #75)
  NewtonOptions m_newton_options{};     // Phase 3a-2 (issue #75)
  std::vector<TangentSpec> m_tangents;  // Phase 3b-1 (issue #35)

  std::vector<
      std::pair<std::string, tenscas::expression_holder<tenscas::scalar_expression>>>
      m_scalar_symbols;
  std::vector<
      std::pair<std::string, tenscas::expression_holder<tenscas::tensor_expression>>>
      m_tensor_symbols;
};

// ─── RecipeView delegate bodies ──────────────────────────────────────
//
// Declared in passes/recipe_view.h; defined here because ConstitutiveModel
// must be complete to instantiate the delegations.
//
// P1: each delegate visits through the variant to get a `const
// ConstitutiveModel *` (the non-const arm decays to const for read
// access). The lambda is `inline` and the visit body is one line —
// optimisers should fold it to the same code as the pre-P1 direct
// pointer dereference.

// **`detail::` namespace policy.** Implementation
// helpers that aren't part of the public recipe-builder API live under
// `numsim::codegen::detail::`. This file currently has multiple
// `namespace detail { ... }` blocks (here, in the rendering helpers
// section, and in the pass-internal block near TIP/LJP) — they merge
// at the language level. **Promote** a `detail::` block to
// `include/numsim_codegen/passes/internal/<topic>.h` when it exceeds
// ~75 LOC OR introduces a non-trivial type. Without the threshold,
// `recipe.h` drifts unboundedly as Phase 3a-2 / Phase 4 helpers land.
namespace detail {
inline auto recipe_view_const_ptr(
    std::variant<ConstitutiveModel const *, ConstitutiveModel *> const &v)
    noexcept -> ConstitutiveModel const * {
  return std::visit(
      [](auto const *p) -> ConstitutiveModel const * { return p; }, v);
}
} // namespace detail

inline auto RecipeView::name() const -> std::string const & {
  return detail::recipe_view_const_ptr(m_model)->name();
}

inline auto RecipeView::symbols() const noexcept
    -> std::span<SymbolDecl const> {
  return detail::recipe_view_const_ptr(m_model)->symbols();
}

inline auto RecipeView::outputs() const noexcept
    -> std::span<OutputDecl const> {
  return detail::recipe_view_const_ptr(m_model)->outputs();
}

inline auto RecipeView::state_variables() const noexcept
    -> std::span<StateVariable const> {
  return detail::recipe_view_const_ptr(m_model)->state_variables();
}

inline auto RecipeView::evolution_equations() const noexcept
    -> std::span<EvolutionEquation const> {
  return detail::recipe_view_const_ptr(m_model)->evolution_equations();
}

inline auto RecipeView::scalar_symbol_map() const -> ScalarSymbolMap const & {
  return detail::recipe_view_const_ptr(m_model)->scalar_symbol_map();
}

inline auto RecipeView::tensor_symbol_map() const -> TensorSymbolMap const & {
  return detail::recipe_view_const_ptr(m_model)->tensor_symbol_map();
}

// ─── PassContext symbol-lookup helpers ───────────────────────────────
//
// Declared in passes/pass.h; defined here because SymbolDecl::Kind is
// only complete after the ConstitutiveModel class body. The lookup
// values are `std::size_t` indices into `model.symbols()` (post-C1
// fixup — see REVIEW-pr-57.md); these helpers resolve the index
// through the model and apply the kind discriminator in one place.

[[nodiscard]] inline auto find_tensor_symbol(PassContext const &pctx,
                                             std::string const &name) noexcept
    -> std::expected<SymbolDecl const *, LookupError> {
  auto const it = pctx.symbol_lookup.find(name);
  if (it == pctx.symbol_lookup.end()) {
    return std::unexpected(LookupError::NotFound);
  }
  auto const &symbols = pctx.model.symbols();
  if (it->second >= symbols.size()) {
    // Defensive: shouldn't happen if SymbolValidationPass populated
    // the lookup correctly. Treat as NotFound — a stale index is
    // semantically equivalent to "no longer findable."
    return std::unexpected(LookupError::NotFound);
  }
  auto const &decl = symbols[it->second];
  if (decl.kind != SymbolDecl::Kind::Tensor) {
    return std::unexpected(LookupError::WrongKind);
  }
  return &decl;
}

[[nodiscard]] inline auto find_state_variable_by_name(
    PassContext const &pctx, std::string_view name) noexcept
    -> StateVariable const * {
  for (auto const &sv : pctx.model.state_variables()) {
    if (sv.name == name) {
      return &sv;
    }
  }
  return nullptr;
}

// Phase 2.2 prep (issue #59 / REVIEW-pr-58.md m1 + PR #66 review):
// verify the structural alignment between `model.state_variables()` and
// `model.symbols()`. Throws `std::runtime_error` naming the specific
// mismatch — silent corruption is worse than a loud throw.
//
// Today no public `ConstitutiveModel` API can produce a violation
// because `add_*_state_variable` writes both vectors atomically. The
// check earns its keep when Phase 2.2+ mutating passes start touching
// `m_state_variables` / `m_symbols` independently — at that point this
// function lives inside `SymbolValidationPass`, so any pipeline that
// registers `SymbolValidationPass` re-verifies the invariant on every
// run. Phase 2.2 mutating passes can re-run the pass (or a derived
// `StructuralIntegrityPass` that calls this) to re-check between
// mutations.
//
// **Bypass caveat:** a caller that constructs a `PassManager` and
// omits `SymbolValidationPass` skips the check entirely. The framework
// has no enforcement against that today; the convention is that any
// pipeline that emits code or mutates state variables registers
// `SymbolValidationPass` first. `ConstitutiveModel::validate()` and
// `::emit_compute_function()` both do so.
//
// TODO(phase-2.2): this scaffolding fault-injects the assertion arms
// (see the friend-poison tests in `tests/StateVariableTest.cpp`). When
// the first mutating pass lands, mutator-driven integration tests
// (apply mutator → assert throws) will be added alongside this corpus,
// not replace it — the fault-injection harness covers the assertion
// arms; the integration tests cover the mutator-to-arm wiring.
inline void verify_state_variable_symbol_alignment(RecipeView model) {
  // Hoisted out of the lambda body (PR #66 round-3 #6): the span is
  // identical across all `check()` invocations within a single call
  // — fetching once makes that explicit and removes a redundant copy
  // per state variable.
  auto const symbols = model.symbols();
  auto check = [&](std::size_t idx, std::string_view expected_name,
                   SymbolDecl::Category expected_cat,
                   StateVariable const &sv, char const *which) {
    if (idx >= symbols.size()) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': StateVariable '{}' carries {} index "
          "{} which is out of bounds for symbols() (size {}). State "
          "variable / symbol vectors are out of sync.",
          model.name(), sv.name, which, idx, symbols.size()));
    }
    auto const &s = symbols[idx];
    if (s.name != expected_name) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': StateVariable '{}' {} index points "
          "to SymbolDecl named '{}'; expected '{}' (derived from "
          "StateVariable.name). The symbols() entry has been renamed or "
          "the indices have shifted.",
          model.name(), sv.name, which, s.name, expected_name));
    }
    if (s.category != expected_cat) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': StateVariable '{}' {} symbol has "
          "wrong Category (expected={}, got={}). State variable / symbol "
          "vectors are out of sync.",
          model.name(), sv.name, which,
          static_cast<int>(expected_cat),
          static_cast<int>(s.category)));
    }
    if (s.kind != sv.kind) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': StateVariable '{}' {} symbol has Kind "
          "mismatched against the state-variable record (expected={}, "
          "got={}).",
          model.name(), sv.name, which,
          static_cast<int>(sv.kind),
          static_cast<int>(s.kind)));
    }
    if (sv.kind == SymbolDecl::Kind::Tensor &&
        (s.dim != sv.dim || s.rank != sv.rank)) {
      throw std::runtime_error(std::format(
          "ConstitutiveModel '{}': StateVariable '{}' {} symbol has "
          "dim/rank ({}, {}) mismatched against the state-variable "
          "record ({}, {}).",
          model.name(), sv.name, which, s.dim, s.rank, sv.dim, sv.rank));
    }
  };
  for (auto const &sv : model.state_variables()) {
    check(sv.current_symbol_idx, sv.name,
          SymbolDecl::Category::StateVariableCurrent, sv, "current");
    auto const old_name =
        std::string{sv.name} + std::string{state_variable_old_suffix};
    check(sv.old_symbol_idx, old_name,
          SymbolDecl::Category::StateVariableOld, sv, "old");
  }
}

// ─── Function-frame rendering (free functions) ───────────────────────
//
// These render the surrounding function frame after the body statements
// have been emitted into the CodeGenContext. They were ConstitutiveModel
// methods pre-1.2-M5; promoted to free functions so any future emit pass
// (TangentEmitPass, MoosePropertyEmitPass, StateVarEmitPass,
// AbaqusEmitPass, …) can call them without needing to be friended on
// ConstitutiveModel. Declaration lives in recipe_render.h for the public
// API surface; definitions are inline here to stay header-only.

namespace detail {

inline auto param_decl(SymbolDecl const &s, int &tmpl_counter) -> std::string {
  std::ostringstream os;
  if (s.kind == SymbolDecl::Kind::Scalar) {
    os << "double const " << s.name;
  } else {
    // Tensor parameters are templates over a tensor-like type so the
    // caller can pass a `tmech::tensor<...>`, a `tmech::adaptor<...>`,
    // or any other `tmech::tensor_base<Derived>` without forcing a
    // copy. This is what makes the MOOSE boundary zero-copy.
    os << "T" << tmpl_counter++ << " const &" << s.name;
  }
  return os.str();
}

inline auto output_decl(OutputDecl const &o, int &tmpl_counter) -> std::string {
  std::ostringstream os;
  if (o.kind == OutputDecl::Kind::Scalar) {
    os << "double &" << o.name << "_out";
  } else {
    os << "T" << tmpl_counter++ << " &" << o.name << "_out";
  }
  return os.str();
}

// Count how many tensor parameters / outputs need template params.
inline auto tensor_arg_count(RecipeView model) -> int {
  int n = 0;
  for (auto const &s : model.symbols()) {
    if (s.kind == SymbolDecl::Kind::Tensor)
      ++n;
  }
  for (auto const &o : model.outputs()) {
    if (o.kind == OutputDecl::Kind::Tensor)
      ++n;
  }
  return n;
}

// Issue #8: every identifier the generated compute function declares or
// references verbatim — symbol names (inputs, parameters, state variables
// including their `_old` entries, dt), output names plus their `<name>_out`
// out-params, and tangent names (which materialise as tangent out-params
// whether or not AlgorithmicTangentPass has run yet). Generated identifiers
// must skip these: a scalar input named `t0` would otherwise be REDECLARED
// by the first CSE temporary, and a tensor input named `T0` would SHADOW
// its own template parameter.
inline auto emission_reserved_names(RecipeView model) -> std::set<std::string> {
  std::set<std::string> names;
  for (auto const &s : model.symbols()) {
    names.insert(s.name);
  }
  for (auto const &o : model.outputs()) {
    names.insert(o.name);
    names.insert(o.name + "_out");
  }
  for (auto const &t : model.raw_model().tangents()) {
    names.insert(t.name);
    names.insert(t.name + "_out");
  }
  return names;
}

// Mangle `seed` (by appending `_`) until none of `seed + "_" + suffix` collides
// with a reserved identifier — so the solve's scaffolding locals (`<p>_R`,
// `<p>_iter`, `<p>_converged`, …) are guaranteed unique in the emitted scope.
// Shared by the scalar-segment and coupled-system loops (issue #85 closes the
// scalar-path gap: PR #83 had mangled only the coupled path).
inline auto collision_free_prefix(std::string seed,
                                  std::set<std::string> const &reserved,
                                  std::vector<std::string> const &suffixes)
    -> std::string {
  auto collides = [&](std::string const &pre) {
    for (auto const &s : suffixes)
      if (reserved.contains(pre + "_" + s)) return true;
    return false;
  };
  while (collides(seed))
    seed += "_";
  return seed;
}

// issue #85: emit the post-loop failure action for a local Newton solve. Runs
// after the loop, keyed on the `converged_flag` the loop sets true only on a
// successful convergence check. On failure (max-iter exhausted or a singular
// Jacobian broke the loop early) either throw, or poison every solved unknown
// with a quiet NaN so the value propagates into all derived outputs and the
// host detects a non-finite result. `descriptor` names the solve for the throw
// message. Requires <cmath>/<limits> (NaN) and <stdexcept> (throw) in the
// emitted TU — the self-contained targets include them.
inline void emit_newton_failure_policy(std::ostream &os,
                                       std::string const &converged_flag,
                                       std::vector<std::string> const &unknowns,
                                       bool throw_on_failure,
                                       std::string const &model_name,
                                       std::string const &descriptor) {
  os << "  if (!" << converged_flag << ") {\n";
  if (throw_on_failure) {
    os << "    throw std::runtime_error(\"" << model_name
       << ": local Newton for " << descriptor
       << " did not converge (residual above tol after max_iter, or a "
          "singular Jacobian).\");\n";
  } else {
    for (auto const &u : unknowns) {
      os << "    " << u << " = std::numeric_limits<double>::quiet_NaN();\n";
    }
  }
  os << "  }\n";
}

} // namespace detail

// Phase 2.6 (issue #77): the single source of truth for the generated
// function's parameter order. Both `render_compute_function` (signature)
// and every backend call-site iterate this so they cannot drift. See
// `ArgSpec` in recipe_render.h for the role → declaration / MOOSE-argument
// mapping.
inline auto canonical_arguments(RecipeView model) -> std::vector<ArgSpec> {
  auto const &m = model.raw_model();

  // State variables solved in-function (local-Newton) become out-params,
  // not inputs (issue #60): the function returns the converged value.
  std::set<std::string> newton_owned;
  if (m.local_newton_enabled()) {
    for (auto const &eq : m.evolution_equations()) {
      newton_owned.insert(
          m.symbols()[m.state_variables()[eq.state_variable_idx]
                          .current_symbol_idx]
              .name);
    }
  }

  std::vector<ArgSpec> args;
  for (auto const &s : m.symbols()) {
    if (newton_owned.contains(s.name)) {
      continue; // emitted as NewtonStateOut below
    }
    // Classify by CATEGORY first, then kind (PR #78 review #1) — so a
    // tensor that is a state variable / time step isn't mis-read as a
    // tensor input. Tensor state variables are out of Phase 2.x scope;
    // fail loudly rather than silently emit scalar wiring for them.
    ArgSpec::Role role;
    if (s.is_time_step) {
      role = ArgSpec::Role::TimeStep;
    } else if (s.category == SymbolDecl::Category::StateVariableOld) {
      if (s.kind == SymbolDecl::Kind::Tensor) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': tensor state variable '{}' is not "
            "supported yet (scalar state variables only).",
            m.name(), s.name));
      }
      role = ArgSpec::Role::StateOld;
    } else if (s.category == SymbolDecl::Category::StateVariableCurrent) {
      if (s.kind == SymbolDecl::Kind::Tensor) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': tensor state variable '{}' is not "
            "supported yet (scalar state variables only).",
            m.name(), s.name));
      }
      role = ArgSpec::Role::StateCurrentRead; // non-Newton current
    } else if (s.category == SymbolDecl::Category::Parameter) {
      if (s.kind == SymbolDecl::Kind::Tensor) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': tensor parameter '{}' is not "
            "supported (parameters are scalar).",
            m.name(), s.name));
      }
      role = ArgSpec::Role::ScalarParam;
    } else { // Category::Input
      role = s.kind == SymbolDecl::Kind::Tensor ? ArgSpec::Role::TensorInput
                                                : ArgSpec::Role::ScalarInput;
    }
    args.push_back({s.name, role, s.dim, s.rank});
  }
  for (auto const &o : m.outputs()) {
    // Phase 5 (issue #37): preserve the consistent-tangent IDENTITY through the
    // ArgSpec projection. A roles::ConsistentTangent rank-4 output becomes
    // TensorTangentOutput so a backend can route it to its framework tangent
    // slot (MOOSE `_Jacobian_mult[_qp]`) instead of a freshly declared output;
    // without this the role is dropped here and the tangent is indistinguishable
    // from a user rank-4 output (PR #80 round-2 API finding). Scalar outputs and
    // non-tangent tensor outputs are unchanged.
    auto const role =
        o.kind == OutputDecl::Kind::Tensor
            ? (o.role == roles::ConsistentTangent
                   ? ArgSpec::Role::TensorTangentOutput
                   : ArgSpec::Role::TensorOutput)
            : ArgSpec::Role::ScalarOutput;
    args.push_back({o.name, role, o.dim, o.rank});
  }
  // Phase 5 (issue #37): consistent tangents are requested via
  // `add_algorithmic_tangent` and only materialise as OutputDecls when
  // AlgorithmicTangentPass runs — inside emit_compute_function's working copy.
  // A backend calling canonical_arguments on the PRE-pass model would miss
  // them, so its call-site would drift from the generated signature (the arity
  // hazard issue #77 exists to prevent). Derive them STRUCTURALLY from the
  // requests here — mirroring Newton out-params — and dedup against any tangent
  // OutputDecl the pass already appended, so the arg list is byte-identical
  // whether or not the pass has run. The tangent is rank-4; its dim comes from
  // the differentiated output.
  for (auto const &t : m.tangents()) {
    bool already = false;
    for (auto const &a : args) {
      if (a.name == t.name) { already = true; break; }
    }
    if (already) continue;
    std::size_t dim = 0;
    for (auto const &o : m.outputs()) {
      if (o.name == t.of_output) { dim = o.dim; break; }
    }
    args.push_back({t.name, ArgSpec::Role::TensorTangentOutput, dim, 4});
  }
  // In-function-solved state variables, in evolution-equation order (the
  // same order render_compute_function emits the loops + writebacks).
  if (m.local_newton_enabled()) {
    for (auto const &eq : m.evolution_equations()) {
      auto const &name =
          m.symbols()[m.state_variables()[eq.state_variable_idx]
                          .current_symbol_idx]
              .name;
      args.push_back({name, ArgSpec::Role::NewtonStateOut, 0, 0});
    }
  }
  return args;
}

// Phase 3b-2b (issue #35): does this recipe produce a COUPLED local-Newton
// system (≥2 evolution equations whose rates reference each other's current
// state variable)? Such a group is solved as one dense N×N Newton system. This
// is a recipe-level QUERY (used by tests). Coupling enters only through the rate
// (the discrete residual `(x−x_old)/dt − rate` adds no cross-references), so the
// rate-scan here matches LocalNewtonLoweringPass's residual-scan grouping for
// user-authored coupling.
//
// NOTE (PR #83 round-2 #4): the backends do NOT use this to decide the
// `<Eigen/Dense>` include — they gate on whether the EMITTED code actually uses
// `Eigen::`, which cannot drift from a re-derived predicate (e.g. if a future
// pass synthesizes coupling that isn't visible as a user rate, like a Phase
// 3b-2a Fischer-Burmeister multiplier).
[[nodiscard]] inline auto has_coupled_local_newton(ConstitutiveModel const &m)
    -> bool {
  if (!m.local_newton_enabled()) {
    return false;
  }
  auto const &eqs = m.evolution_equations();
  auto const &svs = m.state_variables();
  std::vector<std::string> names;
  names.reserve(eqs.size());
  for (auto const &eq : eqs) {
    names.push_back(m.symbols()[svs[eq.state_variable_idx].current_symbol_idx]
                        .name);
  }
  for (std::size_t i = 0; i < eqs.size(); ++i) {
    LeafCollector lc;
    lc.collect_scalar(eqs[i].rate);
    auto const &leaves = lc.scalar_names();
    for (std::size_t j = 0; j < eqs.size(); ++j) {
      if (i != j && leaves.contains(names[j])) {
        return true;
      }
    }
  }
  return false;
}

inline auto render_compute_function(
    RecipeView model, CodeGenContext const &ctx,
    std::vector<std::string> const &output_rhs,
    std::vector<RenderedNewtonSegment> const &newton,
    std::vector<RenderedNewtonSystem> const &newton_systems,
    LinearAlgebraEmitter const &la) -> std::string {
  std::ostringstream os;

  os << "// Auto-generated by numsim-codegen. Do not edit.\n";
  os << "// Model: " << model.name() << "\n\n";

  // Every identifier the recipe declares (issue #8) — template parameter
  // names below and the coupled-Newton solve-locals further down must not
  // collide with any of them.
  auto const declared_ids = detail::emission_reserved_names(model);

  // Template parameter list: one T<n> per tensor argument so the caller
  // can pass any tmech::tensor_base subclass (tensor, adaptor, expression
  // template) without forcing a materialised copy. Candidates colliding
  // with a declared identifier are skipped (issue #8): `template <typename
  // T0>(T0 const &T0)` would shadow the template parameter with the
  // argument. Skipping only on collision keeps the T-numbering of every
  // collision-free recipe byte-identical.
  int const n_tmpl = detail::tensor_arg_count(model);
  std::vector<std::string> tmpl_names;
  tmpl_names.reserve(static_cast<std::size_t>(n_tmpl));
  for (int i = 0; static_cast<int>(tmpl_names.size()) < n_tmpl; ++i) {
    auto candidate = "T" + std::to_string(i);
    if (!declared_ids.contains(candidate)) {
      tmpl_names.push_back(std::move(candidate));
    }
  }
  if (n_tmpl > 0) {
    os << "template <";
    for (int i = 0; i < n_tmpl; ++i) {
      if (i > 0)
        os << ", ";
      os << "typename " << tmpl_names[static_cast<std::size_t>(i)];
    }
    os << ">\n";
  }
  os << "inline void " << model.name() << "_compute(\n";

  // issue #79: reject colliding parameter names on the POST-synthesis argument
  // list — the single sound point to do so. The lowering passes synthesise
  // outputs (`<sv>_residual` / `<sv>_jacobian`) and the renderer appends `_out`
  // to every output / solved-state parameter, so the final identifier of a
  // parameter is only knowable here, after passes have run. A user declaration
  // that renders to the same identifier as another parameter (e.g. an input
  // `x_out` vs the out-param for an output `x`; an input `<sv>_residual_out`
  // vs the out-param for the synthesised `<sv>_residual`; a tangent `t` whose
  // `t_out` aliases an input) would otherwise emit duplicate parameters —
  // ill-formed C++ that only fails at the downstream compile. Checking the
  // rendered identifiers (not guessed suffixes on the pristine recipe) is
  // complete and free of false positives: it fires exactly when two parameters
  // would share a name, whatever lowering path produced them.
  {
    auto arg_identifier = [](ArgSpec const &a) -> std::string {
      switch (a.role) {
      case ArgSpec::Role::TensorOutput:
      case ArgSpec::Role::TensorTangentOutput:
      case ArgSpec::Role::ScalarOutput:
      case ArgSpec::Role::NewtonStateOut:
        return a.name + "_out";
      case ArgSpec::Role::TensorInput:
      case ArgSpec::Role::ScalarParam:
      case ArgSpec::Role::ScalarInput:
      case ArgSpec::Role::StateOld:
      case ArgSpec::Role::StateCurrentRead:
      case ArgSpec::Role::TimeStep:
        return a.name;
      }
      return a.name; // unreachable; all roles enumerated above
    };
    std::set<std::string> seen;
    for (auto const &a : canonical_arguments(model)) {
      auto id = arg_identifier(a);
      if (!seen.insert(id).second) {
        throw std::runtime_error(std::format(
            "ConstitutiveModel '{}': generated compute function would emit two "
            "parameters named '{}'. This happens when a user symbol/output "
            "renders to the same identifier as another parameter — most often a "
            "declared name colliding with a generated out-parameter (`<name>_out`) "
            "or with a synthesised residual/Jacobian output (`<state>_residual` / "
            "`<state>_jacobian`). Rename the offending symbol, output, or state "
            "variable.",
            model.name(), id));
      }
    }
  }

  // Signature built from the canonical argument list (issue #77) — the
  // exact order backends must reproduce in their call-sites.
  std::size_t tmpl_counter = 0;
  bool first = true;
  for (auto const &a : canonical_arguments(model)) {
    if (!first) {
      os << ",\n";
    }
    first = false;
    os << "    ";
    // Every role enumerated explicitly (PR #78 review #5): no `default:`,
    // so adding an ArgSpec::Role is a -Wswitch compile warning here.
    switch (a.role) {
    case ArgSpec::Role::TensorInput:
      os << tmpl_names[tmpl_counter++] << " const &" << a.name;
      break;
    case ArgSpec::Role::TensorOutput:
    case ArgSpec::Role::TensorTangentOutput:
      // Identical in the target-agnostic signature — a rank-4 out-param. The
      // tangent-vs-ordinary distinction is a backend call-site concern (Phase 5).
      os << tmpl_names[tmpl_counter++] << " &" << a.name << "_out";
      break;
    case ArgSpec::Role::ScalarOutput:
    case ArgSpec::Role::NewtonStateOut:
      os << "double &" << a.name << "_out";
      break;
    case ArgSpec::Role::ScalarParam:
    case ArgSpec::Role::ScalarInput:
    case ArgSpec::Role::StateOld:
    case ArgSpec::Role::StateCurrentRead:
    case ArgSpec::Role::TimeStep:
      os << "double const " << a.name;
      break;
    }
  }
  os << ") {\n";

  // Newton iteration segments first — they declare + solve the local
  // state-variable iterates that downstream output expressions reference.
  //
  // The iterate keeps the state-variable name `<sv>` (output expressions
  // reference it), but the solve's scaffolding locals use a collision-free
  // prefix `<p>` (issue #85: PR #83 mangled only the coupled path, leaving
  // `<sv>_R`/`_J`/`_iter`/`_converged` able to redeclare a like-named symbol).
  std::vector<std::string> const scalar_suffixes{"R", "J", "d", "iter",
                                                 "converged"};
  for (auto const &seg : newton) {
    auto const &sv = seg.state_var_name;
    auto const p =
        detail::collision_free_prefix(sv, declared_ids, scalar_suffixes);
    os << "  double " << sv << " = " << sv << "_old;\n";
    // issue #85: track convergence so a max-iter exhaustion or a singular
    // Jacobian is detected rather than silently writing the last iterate.
    os << "  bool " << p << "_converged = false;\n";
    // `<= max_iter` so the residual of the FINAL (max_iter-th) update is checked
    // before the loop exits — a solve that converges on its last allowed update
    // must be recognised, not falsely NaN'd. The update itself is still capped
    // at max_iter (the `== max_iter` guard below), so `max_iter` is the update
    // budget.
    os << "  for (int " << p << "_iter = 0; " << p << "_iter <= "
       << seg.max_iter << "; ++" << p << "_iter) {\n";
    os << seg.loop_local_decls; // already 4-indented, trailing newline
    os << "    double " << p << "_R = " << seg.residual_rhs << ";\n";
    os << "    double " << p << "_J = " << seg.jacobian_rhs << ";\n";
    // Shortest-round-trip (like every other emitted double, #131): the
    // default ostream precision would truncate a user tolerance to 6 digits.
    os << "    if (std::abs(" << p << "_R) < " << std::format("{}", seg.tol)
       << ") {\n      " << p << "_converged = true;\n      break;\n    }\n";
    os << "    if (" << p << "_iter == " << seg.max_iter
       << ") {\n      break;\n    }\n";
    // A singular / ill-scaled Jacobian makes the update non-finite; stop rather
    // than propagate inf/nan. (A near-singular-but-finite step is not caught
    // here — it either fails to converge within max_iter, or, like any
    // Newton-without-globalization, may reach a spurious root; that is inherent,
    // not introduced by this guard.)
    os << "    double " << p << "_d = " << p << "_R / " << p << "_J;\n";
    os << "    if (!std::isfinite(" << p << "_d)) {\n      break;\n    }\n";
    // Stiff rates can amplify rounding in the residual. Once a finite
    // sub-tolerance correction cannot change the iterate, another pass
    // repeats the same residual exactly.
    os << "    if (std::isfinite(" << p << "_J) && std::abs(" << p
       << "_d) < " << std::format("{}", seg.tol) << " && " << sv << " - "
       << p << "_d == " << sv << ") {\n      " << p
       << "_converged = true;\n      break;\n    }\n";
    os << "    " << sv << " -= " << p << "_d;\n";
    os << "  }\n";
    detail::emit_newton_failure_policy(
        os, p + "_converged", {sv}, seg.throw_on_failure, model.name(),
        "state variable '" + sv + "'");
  }

  // Phase 3b-2b: coupled N×N Newton systems. render owns the library-AGNOSTIC
  // loop frame (iterate decls, the for-loop, loop-local CSE, writeback); the
  // dense `J·Δx = R` solve body is delegated to the LinearAlgebraEmitter (Eigen
  // today — injected per-target). The backend emits the emitter's include(s)
  // when the recipe has a coupled system.
  //
  // Solve-locals (`<p>_iter` + the emitter's `local_suffixes()`) must collide
  // with NOTHING in scope. PR #83 review: using the first unknown verbatim was a
  // bug — unknowns `{a, a_r}` would emit both `double a_r =` (iterate) and the
  // solver's `a_r` vector. So derive a prefix collision-free against every
  // in-scope identifier (all symbols incl. each `<sv>_old`, every output +
  // `<out>_out`), checking the loop counter + every emitter suffix.
  if (!newton_systems.empty()) {
    auto suffixes = la.local_suffixes();
    suffixes.emplace_back("iter");      // render's loop counter
    suffixes.emplace_back("converged"); // issue #85 convergence flag
    // Same declared-identifier set as the template-parameter skip above
    // (issue #8 unified the enumerations into emission_reserved_names).
    auto const &reserved_ids = declared_ids;
    for (auto const &sys : newton_systems) {
      auto const p =
          detail::collision_free_prefix(sys.unknowns[0], reserved_ids, suffixes);
      for (auto const &u : sys.unknowns) {
        os << "  double " << u << " = " << u << "_old;\n";
      }
      os << "  bool " << p << "_converged = false;\n"; // issue #85
      // `<= max_iter`: the residual of the final update is checked before exit
      // (see the scalar path); emit_newton_step caps the update at max_iter.
      os << "  for (int " << p << "_iter = 0; " << p << "_iter <= "
         << sys.max_iter << "; ++" << p << "_iter) {\n";
      os << sys.loop_local_decls; // shared CSE temps (4-indented)
      la.emit_newton_step(os, p, sys.unknowns, sys.residual_rhs,
                          sys.jacobian_rhs, sys.tol, p + "_converged",
                          p + "_iter", sys.max_iter);
      os << "  }\n";
      std::string desc = "coupled system {";
      for (std::size_t i = 0; i < sys.unknowns.size(); ++i)
        desc += (i ? ", " : "") + sys.unknowns[i];
      desc += "}";
      detail::emit_newton_failure_policy(os, p + "_converged", sys.unknowns,
                                         sys.throw_on_failure, model.name(),
                                         desc);
    }
  }

  os << ctx.render_statements();

  for (std::size_t i = 0; i < model.outputs().size(); ++i) {
    os << "  " << model.outputs()[i].name << "_out = " << output_rhs[i]
       << ";\n";
  }

  for (auto const &eq : model.evolution_equations()) {
    if (eq.explicit_step) {
      auto const &name = model.state_variables()[eq.state_variable_idx].name;
      os << "  " << name << "_out = " << name << ";\n";
    }
  }
  // Write converged state-variable values back to their out-params.
  for (auto const &seg : newton) {
    os << "  " << seg.state_var_name << "_out = " << seg.state_var_name
       << ";\n";
  }
  for (auto const &sys : newton_systems) {
    for (auto const &u : sys.unknowns) {
      os << "  " << u << "_out = " << u << ";\n";
    }
  }

  os << "}\n";
  return os.str();
}

} // namespace numsim::codegen

// Inline pass run() definitions + the backward-Euler residual helper live
// in internal impl headers, included here AFTER ConstitutiveModel and the
// RecipeView delegates are complete (the bodies call their accessors). This
// keeps recipe.h focused on the IR + builder surface while preserving the
// "include recipe.h, get the whole framework" contract.
#include <numsim_codegen/passes/internal/pass_bodies.h>

#endif // NUMSIM_CODEGEN_RECIPE_H
