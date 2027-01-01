#include <numsim_codegen/targets/numsim_material.h>

#include <numsim_codegen/code_emit/code_emit_pipeline.h>
#include <numsim_codegen/code_emit/codegen_context.h>
#include <numsim_codegen/code_emit/constant_pool.h>
#include <numsim_codegen/code_emit/leaf_collector.h>
#include <numsim_codegen/passes/internal/algorithmic_tangent.h>
#include <numsim_codegen/recipe.h>

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/scalar/scalar_constant.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <cmath>
#include <expected>
#include <format>
#include <functional>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::codegen {

namespace {

// ── numsim-materials contract surface ──────────────────────────────────────
// The property/parameter names and include this target emits against. They
// live in the numsim-materials repo with no compile-time link, so a drift only
// surfaces at the downstream compile. Hoisted here so that drift is a one-line
// change and the magic strings have a single home. Validated against
// numsim-materials `materials/curing_rate.h` + `solvers/rk_integrator.h`.
namespace contract {
constexpr char const *rate_property = "rate";
constexpr char const *rate_derivative_property = "rate_derivative";
constexpr char const *state_property = "state";
constexpr char const *integrator_source_param = "integrator_source";
constexpr char const *material_base_include =
    "numsim-materials/core/material_base.h";
// Mode-B (strain-coupled implicit residual) contract surface. The material
// holds a material_ref<local_newton> and drives the Newton loop itself via
// solve(eval). Validated against numsim-materials `materials/j2_plasticity.h` +
// `solvers/local_newton.h`.
constexpr char const *solver_source_param = "solver_source";
constexpr char const *local_newton_include =
    "numsim-materials/solvers/local_newton.h";
constexpr char const *material_ref_include =
    "numsim-materials/core/material_ref.h";
} // namespace contract

// A recipe symbol whose name equals one of the emitted fixed members would
// produce a duplicate member / duplicate ctor initializer in the generated
// material (uncompilable). Reject at emit time. Note `state_property` ("state")
// is intentionally NOT reserved: it is only an edge-property KEY string, never
// an emitted C++ member name (the state member is `m_<state>`), so a recipe
// whose state/parameter is literally named `state` is legitimate.
bool is_reserved_name(std::string const &n) {
  return n == contract::rate_property ||
         n == contract::rate_derivative_property ||
         n == contract::integrator_source_param;
}

// Round-trip-exact double formatting for emitted C++ / JSON. `std::format("{}")`
// uses the shortest representation that round-trips (charconv), unlike a bare
// `ostream <<` which truncates to ~6 significant figures.
std::string fmt(double v) { return std::format("{}", v); }

// The tmech tensor type a rank-`rank`, `dim`-D property uses — matching the
// numsim-materials graph's `tmech::tensor<value_type, Dim, Rank>`. The recipe's
// `dim` must equal the consuming Traits::Dim (property types are matched by
// dynamic_cast at wire time); recipes are 3-D today, as is the default policy.
std::string tensor_cxx_type(std::size_t dim, std::size_t rank) {
  return "tmech::tensor<value_type, " + std::to_string(dim) + ", " +
         std::to_string(rank) + ">";
}

// Values that read no symbol live in one static object per generated class,
// so every material object shares them; a nested type named unlike any symbol
// or output holds them. Parameters are symbols: set_parameter can change them.
class MaterialConstants {
public:
  explicit MaterialConstants(ConstitutiveModel const &model)
      : m_type(type_name(model)), m_pool(m_type + "::get().") {}

  auto pool() -> ConstantPool & { return m_pool; }

  // Before the namespace: the macro the nested type is declared with. GCC
  // merges a static instance of the same material across all shared libraries
  // of a process (STB_GNU_UNIQUE); hidden keeps one instance per library.
  void emit_prologue(std::ostream &h) const {
    if (m_pool.members().empty())
      return;
    h << "#ifndef NUMSIM_CODEGEN_HIDDEN\n"
      << "#if defined(__GNUC__) || defined(__clang__)\n"
      << "#define NUMSIM_CODEGEN_HIDDEN "
         "__attribute__((visibility(\"hidden\")))\n"
      << "#else\n"
      << "#define NUMSIM_CODEGEN_HIDDEN\n"
      << "#endif\n"
      << "#endif\n\n";
  }

  void emit(std::ostream &h) const {
    if (m_pool.members().empty())
      return;
    h << "  struct NUMSIM_CODEGEN_HIDDEN " << m_type << " {\n";
    for (auto const &c : m_pool.members()) {
      h << "    "
        << (c.rank == 0 ? "value_type" : tensor_cxx_type(c.dim, c.rank)) << " "
        << c.name << " = " << c.rhs << ";\n";
    }
    h << "    static auto get() -> " << m_type << " const & {\n"
      << "      static " << m_type << " const instance{};\n"
      << "      return instance;\n"
      << "    }\n"
      << "  };\n";
  }

private:
  static auto type_name(ConstitutiveModel const &model) -> std::string {
    auto const reserved = detail::emission_reserved_names(RecipeView{model});
    std::string name = "constants";
    while (reserved.contains(name))
      name += "_";
    return name;
  }

  std::string m_type;
  ConstantPool m_pool;
};

// ── Helpers shared by the rate, residual and stateless emission paths ──────
// The paths consume the same collected shapes and emit the same boilerplate;
// keeping them in ONE place means a hardening fix cannot land in one path and
// silently miss a sibling.

// Declared symbols split into (decls, name-set) — the shape every path binds.
struct CollectedSymbols {
  std::vector<SymbolDecl> decls;
  std::set<std::string> names;
};

// Scalar parameters the emitted expressions may reference, skipping the
// framework time step: the integrator/solver owns discretization, so neither a
// rate material nor a (rate-independent) residual material ever sees `dt`.
CollectedSymbols collect_scalar_params(ConstitutiveModel const &model) {
  CollectedSymbols out;
  for (auto const &p : model.parameters()) {
    if (p.is_time_step || p.kind != SymbolDecl::Kind::Scalar) continue;
    out.decls.push_back(p);
    out.names.insert(p.name);
  }
  return out;
}

// Tensor inputs (e.g. strain): each is wired from a producer material via a
// Global-edge input_property, read by the property name `<input-name>` (the
// producer must publish a property of that name), with a `<name>_source`
// string parameter naming the producer. The scope guards already rejected
// scalar inputs on every path.
CollectedSymbols collect_tensor_inputs(ConstitutiveModel const &model) {
  CollectedSymbols out;
  for (auto const &in : model.inputs()) {
    out.decls.push_back(in);
    out.names.insert(in.name);
  }
  return out;
}

// A non-finite default would emit `value_type{nan}`/`{inf}` (no such C++
// literal) and an invalid JSON number — reject rather than emit broken code.
void reject_non_finite_default(SymbolDecl const &p) {
  if (p.default_value.has_value() && !std::isfinite(*p.default_value)) {
    throw std::runtime_error(
        "NumSimMaterialTarget: parameter '" + p.name +
        "' has a non-finite default (" + fmt(*p.default_value) +
        "); cannot emit as a C++ literal or JSON number.");
  }
}

// parameters() schema: every scalar parameter (default → set_default, else
// is_required), the path's fixed source parameter (`solver_source` /
// `integrator_source`; none when empty), and one required `<input>_source` per
// tensor input.
void emit_parameters_schema(std::ostream &h,
                            std::vector<SymbolDecl> const &params,
                            std::vector<SymbolDecl> const &tensor_inputs,
                            std::optional<std::string_view> source_param) {
  h << "  static input_parameter_controller parameters() {\n";
  h << "    input_parameter_controller para{base::parameters()};\n";
  for (auto const &p : params) {
    if (p.default_value.has_value()) {
      h << "    para.template insert<value_type>(\"" << p.name
        << "\").template add<numsim_core::set_default>(value_type{"
        << fmt(*p.default_value) << "});\n";
    } else {
      // Defensive: `add_parameter` always sets a default, so this is currently
      // unreachable via the public API. Kept (with the JSON-omission sibling
      // in the config emission) for the day a no-default/required-parameter
      // API lands.
      h << "    para.template insert<value_type>(\"" << p.name
        << "\").template add<numsim_core::is_required>();\n";
    }
  }
  if (source_param) {
    h << "    para.template insert<std::string>(\"" << *source_param << "\")\n";
    h << "        .template add<numsim_core::is_required>();\n";
  }
  for (auto const &ti : tensor_inputs) {
    h << "    para.template insert<std::string>(\"" << ti.name << "_source\")\n";
    h << "        .template add<numsim_core::is_required>();\n";
  }
  h << "    return para;\n";
  h << "  }\n\n";
}

// Class opening common to every path: template header, CRTP base, aliases.
void emit_class_preamble(std::ostream &h, std::string const &cls) {
  h << "template <typename Traits>\n";
  h << "class " << cls << " final\n";
  h << "    : public numsim::materials::material_base<" << cls
    << "<Traits>, Traits> {\n";
  h << "public:\n";
  h << "  using base = numsim::materials::material_base<" << cls
    << "<Traits>, Traits>;\n";
  h << "  using value_type = typename base::value_type;\n";
  h << "  using input_parameter_controller =\n"
       "      typename base::input_parameter_controller;\n";
}

void emit_class_footer(std::ostream &h) {
  h << "};\n\n";
  h << "} // namespace numsim::materials::generated\n";
}

// Constructor initialisers, one per member, without the separator that follows.
void emit_output_init(std::ostream &h, std::string const &name,
                      std::string const &type) {
  h << "        m_out_" << name << "(base::template add_output<" << type
    << ">(\n";
  h << "            \"" << name << "\"))";
}

void emit_param_init(std::ostream &h, SymbolDecl const &p) {
  h << "        m_" << p.name << "(base::template get_parameter<value_type>(\""
    << p.name << "\"))";
}

void emit_source_init(std::ostream &h, SymbolDecl const &ti) {
  h << "        m_" << ti.name << "_source(\n";
  h << "            base::template get_parameter<std::string>(\"" << ti.name
    << "_source\"))";
}

// Tensor input on a Global edge, read by property name = input name.
void emit_input_init(std::ostream &h, SymbolDecl const &ti) {
  h << "        m_" << ti.name << "(base::template add_input<"
    << tensor_cxx_type(ti.dim, ti.rank) << ">(\n";
  h << "            m_" << ti.name << "_source, \"" << ti.name << "\",\n";
  h << "            numsim::materials::EdgeKind::Global))";
}

void emit_output_member(std::ostream &h, std::string const &name,
                        std::string const &type) {
  h << "  " << type << "& m_out_" << name << ";\n";
}

// [[maybe_unused]]: a parameter no expression references is still stored (it
// stays in the schema/JSON); suppress -Wunused-private-field in a -Werror
// consumer build.
void emit_param_member(std::ostream &h, SymbolDecl const &p) {
  h << "  [[maybe_unused]] const value_type& m_" << p.name << ";\n";
}

void emit_source_member(std::ostream &h, SymbolDecl const &ti) {
  h << "  const std::string& m_" << ti.name << "_source;\n";
}

void emit_input_member(std::ostream &h, SymbolDecl const &ti) {
  h << "  const numsim::materials::input_property<"
    << tensor_cxx_type(ti.dim, ti.rank) << ",\n";
  h << "      numsim::materials::property_traits>& m_" << ti.name << ";\n";
}

// Keep domain failures from entering the material graph or its time integrator.
void emit_finiteness_check(std::ostream &h, std::string const &value,
                           std::string const &name, bool tensor) {
  h << "    if (!";
  if (tensor) {
    h << "std::all_of(" << value << ".raw_data(), " << value
      << ".raw_data() + " << value << ".size(), "
         "[](auto component) { return std::isfinite(component); })";
  } else {
    h << "std::isfinite(" << value << ")";
  }
  h << ")\n"
    << "      throw numsim::materials::cutback_error(\"" << name
    << " is non-finite; check the material domain\");\n";
}

// compute()-local bindings of the tensor inputs, named like the recipe symbol.
void emit_input_bindings(std::ostream &h,
                         std::vector<SymbolDecl> const &tensor_inputs) {
  for (auto const &ti : tensor_inputs) {
    h << "    [[maybe_unused]] const auto& " << ti.name << " = m_" << ti.name
      << ".get();\n";
    if (ti.role == roles::DeformationGradient && ti.dim >= 2 && ti.dim <= 6) {
      h << "    if (![](auto J) { return std::isfinite(J) && J > 0; }"
           "(tmech::det(" << ti.name << ")))\n"
        << "      throw numsim::materials::cutback_error(\"" << ti.name
        << ": det F must be positive and finite\");\n";
    }
  }
}

// Closes the JSON material entry: placeholder producers for the tensor inputs
// and a value for every parameter that has a default (a required parameter
// must be supplied by the user, not faked with 0).
void emit_json_instance_tail(std::ostream &j,
                             std::vector<SymbolDecl> const &tensor_inputs,
                             std::vector<SymbolDecl> const &params) {
  for (auto const &ti : tensor_inputs)
    j << ",\n      \"" << ti.name << "_source\": \"" << ti.name << "_producer\"";
  for (auto const &p : params) {
    if (p.default_value.has_value())
      j << ",\n      \"" << p.name << "\": " << fmt(*p.default_value);
  }
  j << " }\n";
  j << "  ]\n";
  j << "}\n";
}

// Emit-context setup: reserved names (so a symbol named like a CSE temporary
// is never redeclared), parameters as their `m_<name>` member, every other
// scalar and every tensor under its bare name.
void register_scalar_symbols(CodeGenContext &c, ConstitutiveModel const &model,
                             std::set<std::string> const &param_names,
                             std::set<std::string> const &reserved_names) {
  for (auto const &n : reserved_names) c.reserve_name(n);
  for (auto const &[name, expr] : model.scalar_symbol_map()) {
    c.register_symbol_scalar(expr,
                             param_names.contains(name) ? "m_" + name : name);
  }
}

void register_tensor_symbols(CodeGenContext &c,
                             ConstitutiveModel const &model) {
  for (auto const &[name, expr] : model.tensor_symbol_map())
    c.register_symbol_tensor(expr, name);
}

// Which leaves a path binds, and how a rejection ends ("which is not ...").
struct LeafRule {
  std::function<bool(std::string const &)> accepts;
  std::string rejection;
};

// Every scalar and tensor leaf of `lc` must be bound; the first that is not is
// reported against `what` (e.g. "tensor output 'stress'") rather than emitted
// as an unbound identifier.
void check_leaves(std::string const &what, LeafCollector const &lc,
                  LeafRule const &scalars, LeafRule const &tensors) {
  for (auto const &n : lc.scalar_names()) {
    if (!scalars.accepts(n)) {
      throw std::runtime_error("NumSimMaterialTarget: " + what +
                               " references scalar '" + n + "', " +
                               scalars.rejection);
    }
  }
  for (auto const &n : lc.tensor_names()) {
    if (!tensors.accepts(n)) {
      throw std::runtime_error("NumSimMaterialTarget: " + what +
                               " references tensor '" + n + "', " +
                               tensors.rejection);
    }
  }
}

// The graph only packs tensors of the ranks for which it has derivative layouts.
bool unsymmetric_output(OutputDecl const &output) {
  return output.kind == OutputDecl::Kind::Tensor &&
         (output.rank == 2 || output.rank == 4) && !output.role.is_symmetric;
}

void emit_unsymmetric_output(std::ostream &h, std::string const &name) {
  h << "    base::unsymmetric_output(m_out_" << name << ");\n";
}

// Constructor-body binding of one callback to the members it fills and the input
// members it reads (numsim-materials' add_callback(...).reads(...)).
void emit_callback_binding(std::ostream &h, std::string const &cls,
                           std::string const &callback,
                           std::vector<std::string> const &filled,
                           std::vector<std::string> const &reads,
                           std::set<std::pair<std::string, std::string>> const &partials = {}) {
  h << "    base::add_callback(&" << cls << "::" << callback;
  for (auto const &m : filled) h << ",\n                       " << m;
  h << ")\n        .reads(";
  for (std::size_t i = 0; i < reads.size(); ++i)
    h << (i == 0 ? "" : ", ") << reads[i];
  h << ")";
  for (auto const &[output, input] : partials)
    h << "\n        .partials(m_out_" << output << ", m_" << input << ")";
  h << ";\n";
}

// Emitted-member uniqueness guard: every generated `m_<base>` member basename
// must be distinct, else the class gets duplicate members / initializers
// (uncompilable). The recipe enforces symbol-name uniqueness, but the emitter
// SYNTHESIZES extra names (fixed members, `out_<output>`, `<input>_source`)
// that a recipe symbol can still collide with. Every path claims its names
// through this one guard so the hazard's message cannot drift.
class MemberUniquenessGuard {
public:
  void claim(std::string const &base) {
    if (!m_bases.insert(base).second) {
      throw std::runtime_error(
          "NumSimMaterialTarget: emitted member 'm_" + base +
          "' would be duplicated — a recipe symbol collides with a synthesized "
          "member name; rename the offending state/parameter/input/output.");
    }
  }

private:
  std::set<std::string> m_bases;
};

// The stress output, strain input, output dimension and tangent rank (output
// rank + input rank) a tangent specification resolves to. The scope guards
// verified both exist; a miss here means guard and emitter drifted apart,
// reported rather than passed on to tenscas::diff.
struct TangentOperands {
  tenscas::expression_holder<tenscas::tensor_expression> stress, strain;
  std::size_t dim = 0, rank = 0;
  bool unsymmetric = false;
  bool second_order_pair = false;
};

TangentOperands resolve_tangent_operands(ConstitutiveModel const &model,
                                         TangentSpec const &t) {
  TangentOperands r;
  for (auto const &o : model.outputs()) {
    if (o.name == t.of_output && o.kind == OutputDecl::Kind::Tensor) {
      r.stress = std::get<tenscas::expression_holder<tenscas::tensor_expression>>(o.expr);
      r.dim = o.dim;
      r.rank = o.rank;
      r.unsymmetric = !o.role.is_symmetric;
      r.second_order_pair = o.rank == 2;
    }
  }
  for (auto const &in : model.inputs()) {
    if (in.name == t.wrt_input) {
      r.rank += in.rank;
      r.unsymmetric |= !in.role.is_symmetric;
      r.second_order_pair &= in.rank == 2;
    }
  }
  for (auto const &[name, h] : model.tensor_symbol_map()) {
    if (name == t.wrt_input) r.strain = h;
  }
  if (!r.stress.is_valid() || !r.strain.is_valid()) {
    throw std::runtime_error(
        "NumSimMaterialTarget: tangent '" + t.name +
        "' could not resolve its stress output / strain input handle.");
  }
  return r;
}

// A tangent's output and input must share the tensor dimension; shared by every
// path so the wording cannot drift.
std::string tangent_dimension_mismatch(TangentSpec const &t,
                                       OutputDecl const &output,
                                       SymbolDecl const &input) {
  return "NumSimMaterialTarget: consistent tangent '" + t.name + "': output '" +
         t.of_output + "' (dim " + std::to_string(output.dim) + ") and input '" +
         t.wrt_input + "' (dim " + std::to_string(input.dim) +
         ") have different tensor dimensions.";
}

// Every tangent must differentiate a declared tensor output w.r.t. a declared
// tensor input of the same dimension. Shared by the rate and stateless scopes.
std::optional<std::string>
tangent_scope_rejection(ConstitutiveModel const &model) {
  for (auto const &t : model.tangents()) {
    OutputDecl const *of = nullptr;
    for (auto const &o : model.outputs())
      if (o.name == t.of_output && o.kind == OutputDecl::Kind::Tensor) of = &o;
    if (of == nullptr) {
      return "NumSimMaterialTarget: tangent '" + t.name + "' differentiates '" +
             t.of_output + "', which is not a declared tensor output (stress).";
    }
    SymbolDecl const *wrt = nullptr;
    for (auto const &in : model.inputs())
      if (in.name == t.wrt_input && in.kind == SymbolDecl::Kind::Tensor) wrt = &in;
    if (wrt == nullptr) {
      return "NumSimMaterialTarget: tangent '" + t.name +
             "' differentiates w.r.t. '" + t.wrt_input +
             "', which is not a declared tensor input (strain).";
    }
    if (wrt->dim != of->dim) return tangent_dimension_mismatch(t, *of, *wrt);
  }
  return std::nullopt;
}

// Tensor inputs (e.g. strain) ARE wired (Global-edge input_property); scalar
// inputs are a separate small follow-up — reject those loudly for now.
std::optional<std::string>
tensor_input_scope_rejection(ConstitutiveModel const &model) {
  for (auto const &in : model.inputs()) {
    if (in.kind != SymbolDecl::Kind::Tensor) {
      return "NumSimMaterialTarget: scalar input '" + in.name +
             "' is not yet wired into the material — a Phase B follow-up "
             "(tensor inputs like strain ARE supported).";
    }
  }
  return std::nullopt;
}

// First-increment scope: exactly one scalar state variable + one scalar
// evolution equation `dx/dt = f(x, params)`, and NOTHING this increment can't
// emit. Rejecting (rather than silently emitting a partial material) is the
// whole contract — a code generator that quietly drops a declared output is a
// correctness hazard. Returns the first rejection reason — thrown by emit(),
// reported by can_emit() (one message, two transports, #137) — or nullopt
// when the recipe shape is in scope.
std::optional<std::string>
rate_scope_rejection(ConstitutiveModel const &model) {
  auto const svs = model.state_variables();
  auto const eqs = model.evolution_equations();
  if (svs.size() != 1 || eqs.size() != 1) {
    return "NumSimMaterialTarget: first increment supports exactly one scalar "
           "state variable with one scalar evolution equation (the "
           "rk_integrator rate contract). Coupled / multi-state systems need "
           "the numsim-materials vector solver (numsim-materials#12).";
  }
  if (svs[0].kind != SymbolDecl::Kind::Scalar) {
    // Defensive: unreachable through the public API today (evolution equations
    // are scalar-only — add_scalar_evolution_equation binds only scalar state),
    // so a tensor state has no equation and is caught above. Kept for the day a
    // tensor-evolution API lands; until then this branch cannot fire.
    return "NumSimMaterialTarget: tensor-valued state is not yet supported "
           "(needs Mandel + the vector solver, numsim-materials#11/#12).";
  }
  // Outputs (scalar AND tensor, e.g. stress = f(state, strain)) are emitted as
  // properties with their own update callbacks. Only tensor INTERNAL STATE is
  // still blocked (Mandel + vector solver) — a tensor stress from a scalar state
  // needs neither, so it is supported here.
  // Algorithmic/consistent tangents dσ/dε ARE emitted (Phase D) as tensor
  // properties (rank σ + ε, rank 4 for a rank-2 pair) via tenscas::diff. In THIS
  // target's scope the rate cannot depend on strain (rate-leaf guard), so the
  // integrated state is independent of the current strain (dx/dε ≡ 0) and
  // dσ/dε = ∂σ/∂ε exactly — no J⁻¹ solve / no rank-4 inverse, just
  // diff(stress, strain). Validate each spec resolves.
  if (auto reason = tangent_scope_rejection(model)) return reason;
  return tensor_input_scope_rejection(model);
}

// ── Mode-B strain-coupled residual emission ────────────────────────────────
// A recipe defined by an implicit residual R(x, ε)=0 (add_scalar_residual_
// equation) is lowered to a numsim-materials material that holds a
// material_ref<local_newton> and drives the Newton loop itself in ONE
// compute() (bound to the stress output — the always-pulled driver):
//
//   compute() {
//     auto eval = [&](value_type dz) {                  // trial x = x_old + dz
//       value_type x = m_x.old_value() + dz;
//       return std::pair{ R(x, ε), dR/dx(x, ε) };       // both t2s → scalar
//     };
//     auto sol = m_solver.get().solve(eval);             // throws if !converged
//     value_type dz = std::max(sol.x, 0);                // see the clamp note
//     m_x.new_value() = m_x.old_value() + dz;
//     m_out_stress = σ(x, ε); ...                        // every output, post-solve
//   }
//
// This is the robust Mode B (small_strain_plasticity's pattern): one compute()
// owns solve + state-apply + every output, so there is NO Local-edge ordering
// fragility (contrast a Mode-A material exposing residual/jacobian PROPERTIES,
// where the solve-vs-apply order rides on hash order). The consistent tangent
// dσ/dε is a follow-up (PR 2b) — tangents are rejected here.
//
// ⚠ The emitted compute() CLAMPS the solved increment with std::max(x, 0) — a
// plasticity convention (a plastic-multiplier increment is physically ≥0);
// local_newton itself does not clamp. A generated residual material therefore
// correctly models only states whose solved INCREMENT is non-negative; on the
// elastic branch (unclamped root < 0) the state is 0 and the consistent tangent
// drops its implicit coupling term (ncg_at_root in compute()). Negative-increment
// physics needs a recipe-level opt-out of the clamp.
// ── Scope validation (residual contract) ──
// Exactly ONE scalar Newton unknown (the residual's state). Any OTHER state
// variable must be an INTERNAL variable — set by a post-solve update equation,
// not solved. This is the #92 path: a scalar solve (no vector solver / Mandel)
// with tensor/scalar HISTORY (e.g. J2 plastic strain εᵖ) carried across steps.
// Returns the first rejection reason — thrown by emit_residual_material,
// reported by can_emit (one message, two transports, #137) — or nullopt.
std::optional<std::string>
residual_scope_rejection(ConstitutiveModel const &model) {
  auto const reqs = model.residual_equations();
  auto const svs = model.state_variables();
  auto const ueqs = model.update_equations();
  if (reqs.size() != 1) {
    return "NumSimMaterialTarget: a residual material needs exactly one "
           "residual equation (one scalar Newton unknown). Coupled "
           "multi-unknown return maps need the numsim-materials vector solver "
           "(numsim-materials#12).";
  }
  {
    std::size_t const newton_idx = reqs[0].state_variable_idx;
    std::set<std::size_t> updated;
    for (auto const &ue : ueqs) {
      if (ue.state_variable_idx == newton_idx) {
        return "NumSimMaterialTarget: the Newton state '" +
               svs[newton_idx].name +
               "' has both a residual and an update equation — a state is "
               "either solved (residual) or updated post-solve (internal "
               "variable), not both.";
      }
      if (!updated.insert(ue.state_variable_idx).second) {
        return "NumSimMaterialTarget: internal variable '" +
               svs[ue.state_variable_idx].name +
               "' has more than one update equation.";
      }
    }
    for (std::size_t i = 0; i < svs.size(); ++i) {
      if (i == newton_idx || updated.contains(i)) continue;
      return "NumSimMaterialTarget: state variable '" + svs[i].name +
             "' is neither the Newton unknown (a residual) nor an internal "
             "variable (an update equation). Add one via "
             "add_scalar/tensor_update_equation, or remove it.";
    }
  }
  if (!model.evolution_equations().empty()) {
    // Unreachable through the public API (a state carries a rate XOR a residual,
    // enforced by the recipe), but a residual recipe must never also carry a
    // rate — guard against a future API that could mix them.
    return "NumSimMaterialTarget: a residual recipe must not also declare "
           "rate (evolution) equations — the state is defined by the residual "
           "alone.";
  }
  for (auto const &in : model.inputs()) {
    if (in.kind != SymbolDecl::Kind::Tensor) {
      return "NumSimMaterialTarget: scalar input '" + in.name +
             "' is not yet wired into a residual material — a follow-up "
             "(tensor inputs like strain ARE supported).";
    }
  }
  if (model.outputs().empty()) {
    return "NumSimMaterialTarget: a residual material needs at least one "
           "output (e.g. stress) to anchor compute() — the output's pull "
           "drives the Newton solve. A state-only solve has no consumer.";
  }
  return std::nullopt;
}

std::vector<EmittedFile> emit_residual_material(ConstitutiveModel const &model) {
  if (auto const reason = residual_scope_rejection(model)) {
    throw std::runtime_error(*reason);
  }
  auto const reqs = model.residual_equations();
  auto const svs = model.state_variables();
  auto const ueqs = model.update_equations();

  auto const &req = reqs[0];
  auto const &sv = svs[req.state_variable_idx];
  auto const &cur_name = model.symbols()[sv.current_symbol_idx].name;

  // Scalar parameters the residual / outputs may reference + the wired tensor
  // inputs (shared collectors, #139).
  auto const [params, param_names] = collect_scalar_params(model);
  auto const [tensor_inputs, tensor_input_names] = collect_tensor_inputs(model);

  // #92: internal variables (state vars set by a post-solve update equation).
  // Each carries its own history (scalar or tensor); their `_old` value is bound
  // as a local and referenced by the residual/outputs/updates; their `_new` is
  // set post-solve. `<name>` (current) is NOT bound — only `<name>_old`.
  struct InternalVar {
    std::string name;      // current bare name (add_history_output key + member)
    std::string old_name;  // "<name>_old" — the bound local
    bool is_tensor = false;
    std::size_t dim = 0, rank = 0;
    UpdateEquation const *eq = nullptr;
  };
  std::vector<InternalVar> internals;
  std::set<std::string> internal_names;                       // current names
  std::set<std::string> internal_scalar_old, internal_tensor_old; // bound _old
  for (auto const &ue : ueqs) {
    auto const &isv = svs[ue.state_variable_idx];
    bool const is_tensor = isv.kind == SymbolDecl::Kind::Tensor;
    std::string const old_name =
        isv.name + std::string{state_variable_old_suffix};
    internals.push_back(
        {isv.name, old_name, is_tensor, isv.dim, isv.rank, &ue});
    internal_names.insert(isv.name);
    (is_tensor ? internal_tensor_old : internal_scalar_old).insert(old_name);
  }
  std::string const cur_old_name =
      cur_name + std::string{state_variable_old_suffix};

  // Reserved-name guard. A residual material emits the fixed member `m_solver`
  // (the material_ref), the schema key `solver_source`, and the compute()-local
  // identifiers `eval`, `residual`, `jacobian`. A recipe symbol that renders to
  // one of these bare names would produce a duplicate member / redeclared local
  // (uncompilable). Applied to the state, parameters AND tensor inputs — all
  // three render to bare identifiers in compute() (params are m_-prefixed in
  // expressions, but `solver_source`/`solver` would still collide with the
  // member/schema, so params are checked too).
  auto is_reserved_residual = [](std::string const &n) {
    return n == contract::solver_source_param || n == "solver" || n == "eval" ||
           n == "residual" || n == "jacobian" || n.starts_with("ncg_");
  };
  auto reject_reserved = [&](std::string const &n, char const *what) {
    if (is_reserved_residual(n)) {
      throw std::runtime_error(
          std::string("NumSimMaterialTarget: ") + what + " '" + n +
          "' collides with an emitted member / local "
          "(solver/solver_source/eval/residual/jacobian/ncg_*); rename it.");
    }
  };
  reject_reserved(cur_name, "state variable name");
  for (auto const &p : params) {
    reject_reserved(p.name, "parameter name");
    reject_non_finite_default(p);
  }
  // The Newton increment is a compute()-local named `d<state>`; a tensor input
  // OR an internal variable's `_old` local (also bare compute()-locals) named
  // the same would redeclare it.
  std::string const increment_local = "d" + cur_name;
  auto reject_increment_collision = [&](std::string const &n,
                                        char const *what) {
    if (n == increment_local) {
      throw std::runtime_error(
          std::string("NumSimMaterialTarget: ") + what + " '" + n +
          "' collides with the synthesized Newton-increment local '" +
          increment_local + "'; rename it or the state.");
    }
  };
  for (auto const &in : tensor_inputs) {
    reject_reserved(in.name, "tensor input name");
    reject_increment_collision(in.name, "tensor input");
  }
  // #92: internal-variable names reach compute() as `m_<name>` (member) and
  // `<name>_old` (bare local). Guard both against reserved emit-locals and the
  // increment local — same hazards as the state/inputs above.
  for (auto const &iv : internals) {
    reject_reserved(iv.name, "internal-variable name");
    reject_increment_collision(iv.old_name, "internal-variable previous local");
  }
  reject_increment_collision(cur_old_name, "state previous local");

  // Resolve the current-state scalar holder — the diff variable for ∂R/∂x.
  tenscas::expression_holder<tenscas::scalar_expression> cur_expr;
  for (auto const &[name, h] : model.scalar_symbol_map()) {
    if (name == cur_name) cur_expr = h;
  }
  if (!cur_expr.is_valid()) {
    throw std::runtime_error(
        "NumSimMaterialTarget: cannot resolve the current-state scalar handle "
        "for '" + sv.name + "' — state/symbol vectors out of sync.");
  }

  // Register scalar symbols (state→local bare name, params→m_<name>) and tensor
  // symbols (input→local bare name) into an emit context. Shared by the residual
  // /jacobian render and reused (fresh contexts) per output. Declared names are
  // reserved so a symbol named like a CSE temporary (`t0`, …) is never
  // redeclared by the generated locals (issue #8).
  auto const reserved_names =
      detail::emission_reserved_names(RecipeView{model});
  auto register_all = [&](CodeGenContext &c) {
    register_scalar_symbols(c, model, param_names, reserved_names);
    register_tensor_symbols(c, model);
  };

  // Leaf-guard predicates: a scalar leaf must be the Newton state (current), its
  // `_old`, a parameter, or an internal variable's scalar `_old`; a tensor leaf
  // must be a declared tensor input or an internal variable's tensor `_old`. All
  // of these are bound as locals in compute() (#92 binds the `_old` values); a
  // reference to anything else would emit an unbound identifier. Reused for the
  // residual, the outputs, and the update equations.
  auto bound_scalar = [&](std::string const &n) {
    return n == cur_name || n == cur_old_name || param_names.contains(n) ||
           internal_scalar_old.contains(n);
  };
  auto bound_tensor = [&](std::string const &n) {
    return tensor_input_names.contains(n) || internal_tensor_old.contains(n);
  };
  LeafRule const residual_tensor_rule{
      bound_tensor,
      "which is not a declared tensor input or an internal variable's "
      "previous value."};
  {
    LeafCollector rlc;
    rlc.collect_t2s(req.residual);
    check_leaves("the residual", rlc,
                 {bound_scalar, "which is not the state '" + cur_name +
                                    "', its previous value, a parameter, or "
                                    "an internal variable's previous value."},
                 residual_tensor_rule);
  }

  // Residual R and jacobian ∂R/∂x rendered with one shared CSE block (both live
  // inside the eval lambda, so the state local and any tensor-input local they
  // reference are in scope there).
  CodeGenContext rc;
  CodeEmitPipeline rp(rc);
  register_all(rc);
  rc.reset();
  MaterialConstants constants(model);
  auto res_rhs = rp.t2s().apply(req.residual);
  auto jac_rhs = rp.t2s().apply(tenscas::diff(req.residual, cur_expr));
  {
    auto const renames = constants.pool().hoist(rc);
    res_rhs = ConstantPool::rename(res_rhs, renames);
    jac_rhs = ConstantPool::rename(jac_rhs, renames);
  }
  auto const eval_decls = rc.render_statements("      "); // inside the lambda

  // Outputs, internal updates and tangents share one post-solve block: they
  // are all written by compute() after the solve, so equal subexpressions are
  // emitted once for all of them.
  rc.reset();
  struct EmittedOutput {
    std::string name, rhs;
    bool is_tensor = false;
    std::size_t dim = 0, rank = 0;
    // Consistent tangent only: the implicit-function coupling term
    // ∂σ/∂z ⊗ dz/dε, applied ONLY when the accepted increment is a root of R
    // (see `ncg_at_root` in compute()). Empty = no gating.
    std::string coupling_rhs;
    bool unsymmetric = false;
  };
  bool has_coupled_tangent = false;
  std::vector<EmittedOutput> outputs;
  for (auto const &o : model.outputs()) {
    if (is_reserved_residual(o.name) || o.name == cur_name ||
        param_names.contains(o.name) || tensor_input_names.contains(o.name) ||
        internal_names.contains(o.name)) {
      throw std::runtime_error(
          "NumSimMaterialTarget: output name '" + o.name +
          "' collides with an emitted member, the state, a parameter, a "
          "tensor input, or an internal variable; rename it.");
    }
    // #142: tensor_to_scalar outputs are Kind::Scalar but hold the t2s
    // variant alternative — the scalar arm below would std::get the wrong
    // alternative. Their leaf-scoping + JSON property wiring on this target
    // is not implemented yet; reject loudly rather than emit a partial
    // material (never bad_variant_access, never silent drop).
    if (std::holds_alternative<
            tenscas::expression_holder<tenscas::tensor_to_scalar_expression>>(
            o.expr)) {
      throw std::runtime_error(
          "NumSimMaterialTarget: output '" + o.name +
          "' is a tensor_to_scalar expression, which this target does not "
          "support yet. Use the standalone / MOOSE targets for "
          "scalar-from-tensor outputs (#142).");
    }
    if (o.kind == OutputDecl::Kind::Scalar) {
      auto const &oexpr =
          std::get<tenscas::expression_holder<tenscas::scalar_expression>>(o.expr);
      LeafCollector olc;
      olc.collect_scalar(oexpr);
      for (auto const &n : olc.scalar_names()) {
        if (!bound_scalar(n)) {
          throw std::runtime_error(
              "NumSimMaterialTarget: scalar output '" + o.name +
              "' references '" + n +
              "', which is not the state, its previous value, a parameter, or "
              "an internal variable's previous value.");
        }
      }
      outputs.push_back({o.name, rp.scalar().apply(oexpr), false, 0, 0});
    } else {
      auto const &oexpr =
          std::get<tenscas::expression_holder<tenscas::tensor_expression>>(o.expr);
      LeafCollector olc;
      olc.collect_tensor(oexpr);
      check_leaves("tensor output '" + o.name + "'", olc,
                   {bound_scalar,
                    "which is not the state, its previous value, a parameter, "
                    "or an internal variable's previous value."},
                   residual_tensor_rule);
      outputs.push_back(
          {o.name, rp.tensor().apply(oexpr), true, o.dim, o.rank, {},
           unsymmetric_output(o)});
    }
  }

  // ── Internal-variable post-solve updates (#92) ──
  // Each internal variable's `_new` value is set from its update expression
  // (referencing the converged Newton state, any `_old` values, params, inputs).
  struct EmittedUpdate {
    std::string name, rhs;
    bool is_tensor = false;
  };
  std::vector<EmittedUpdate> internal_updates;
  for (auto const &iv : internals) {
    std::string rhs;
    if (iv.is_tensor) {
      auto const &uexpr =
          std::get<tenscas::expression_holder<tenscas::tensor_expression>>(
              iv.eq->update);
      LeafCollector ulc;
      ulc.collect_tensor(uexpr);
      for (auto const &n : ulc.scalar_names())
        if (!bound_scalar(n))
          throw std::runtime_error("NumSimMaterialTarget: update of '" +
                                   iv.name + "' references unbound scalar '" +
                                   n + "'.");
      for (auto const &n : ulc.tensor_names())
        if (!bound_tensor(n))
          throw std::runtime_error("NumSimMaterialTarget: update of '" +
                                   iv.name + "' references unbound tensor '" +
                                   n + "'.");
      rhs = rp.tensor().apply(uexpr);
    } else {
      auto const &uexpr =
          std::get<tenscas::expression_holder<tenscas::scalar_expression>>(
              iv.eq->update);
      LeafCollector ulc;
      ulc.collect_scalar(uexpr);
      for (auto const &n : ulc.scalar_names())
        if (!bound_scalar(n))
          throw std::runtime_error("NumSimMaterialTarget: update of '" +
                                   iv.name + "' references unbound scalar '" +
                                   n + "'.");
      rhs = rp.scalar().apply(uexpr);
    }
    internal_updates.push_back({iv.name, rhs, iv.is_tensor});
  }

  // ── Consistent tangent(s) dσ/dε (strain-coupled, Mode B) ──
  // For a requested tangent of a stress output σ w.r.t. a strain input ε:
  //   dσ/dε = ∂σ/∂ε + ∂σ/∂z ⊗ dz/dε ,   dz/dε = −∂R/∂ε / ∂R/∂z
  // where z is the scalar Newton state. ∂R/∂z is the scalar jacobian (a scalar —
  // NO matrix inverse, since the state is scalar), so the whole tangent is a
  // rank-4 tensor EXPRESSION in (z, ε, params). It is emitted as an extra
  // post-solve output, evaluated at the converged z exactly like the stress
  // (and, like every output, bound to &compute). ∂σ/∂z is taken through the
  // detail::diff_tensor_wrt_scalar seam (TensCAS#275).
  for (auto const &t : model.tangents()) {
    // of_output must be an emitted TENSOR output (the stress).
    OutputDecl const *src = nullptr;
    for (auto const &o : model.outputs()) {
      if (o.name == t.of_output) {
        src = &o;
        break;
      }
    }
    if (src == nullptr) {
      throw std::runtime_error(
          "NumSimMaterialTarget: consistent tangent '" + t.name +
          "' references output '" + t.of_output +
          "', which is not a declared output.");
    }
    if (src->kind != OutputDecl::Kind::Tensor) {
      throw std::runtime_error(
          "NumSimMaterialTarget: consistent tangent '" + t.name +
          "' differentiates output '" + t.of_output +
          "', which is scalar — dσ/dε requires a tensor (stress) output.");
    }
    // wrt_input must be a declared tensor input (the strain), and share σ's dim.
    SymbolDecl const *arg = nullptr;
    for (auto const &ti : tensor_inputs) {
      if (ti.name == t.wrt_input) {
        arg = &ti;
        break;
      }
    }
    if (arg == nullptr) {
      throw std::runtime_error(
          "NumSimMaterialTarget: consistent tangent '" + t.name +
          "' differentiates w.r.t. '" + t.wrt_input +
          "', which is not a declared tensor input.");
    }
    if (arg->dim != src->dim) {
      throw std::runtime_error(tangent_dimension_mismatch(t, *src, *arg));
    }
    // The tangent output name shares the same collision surface as any output.
    if (is_reserved_residual(t.name) || t.name == cur_name ||
        param_names.contains(t.name) || tensor_input_names.contains(t.name) ||
        internal_names.contains(t.name)) {
      throw std::runtime_error(
          "NumSimMaterialTarget: consistent-tangent name '" + t.name +
          "' collides with an emitted member, the state, a parameter, or a "
          "tensor input; rename it.");
    }
    for (auto const &o : outputs) {
      if (o.name == t.name) {
        throw std::runtime_error(
            "NumSimMaterialTarget: consistent-tangent name '" + t.name +
            "' collides with output '" + o.name + "'; rename it.");
      }
    }

    // Resolve σ and ε expression handles.
    auto const &sigma =
        std::get<tenscas::expression_holder<tenscas::tensor_expression>>(src->expr);
    tenscas::expression_holder<tenscas::tensor_expression> eps;
    for (auto const &[name, h] : model.tensor_symbol_map()) {
      if (name == t.wrt_input) eps = h;
    }
    if (!eps.is_valid()) {
      throw std::runtime_error(
          "NumSimMaterialTarget: cannot resolve the tensor-input handle for '" +
          t.wrt_input + "' — input/symbol maps out of sync.");
    }

    // dσ/dε = ∂σ/∂ε + otimes(∂σ/∂z, (−1/∂R/∂z)·∂R/∂ε).
    auto const dsig_deps = tenscas::diff(sigma, eps);                     // rank-4
    auto const dsig_dz = detail::diff_tensor_wrt_scalar(sigma, cur_expr); // rank-2
    auto const dR_deps = tenscas::diff(req.residual, eps);               // rank-2
    auto const dR_dz = tenscas::diff(req.residual, cur_expr);            // scalar
    auto const neg1 = tenscas::make_expression<tenscas::scalar_constant>(-1.0);
    auto const dz_deps = (neg1 / dR_dz) * dR_deps;                   // rank-2
    // The coupling term is gated at runtime (clamped non-root => dz/dε = 0).
    auto const coupling = tenscas::otimes(dsig_dz, dz_deps);             // rank-4

    auto const explicit_rhs = rp.tensor().apply(dsig_deps);
    auto const coupling_rhs = rp.tensor().apply(coupling);
    // dim from the operands (checked equal); rank = rank(σ) + rank(ε).
    auto const rank = src->rank + arg->rank;
    outputs.push_back({t.name, explicit_rhs, true, src->dim, rank, coupling_rhs,
                       (rank == 2 || rank == 4) &&
                           (!src->role.is_symmetric || !arg->role.is_symmetric)});
    has_coupled_tangent = true;
  }
  {
    auto const renames = constants.pool().hoist(rc);
    for (auto &o : outputs) {
      o.rhs = ConstantPool::rename(o.rhs, renames);
      o.coupling_rhs = ConstantPool::rename(o.coupling_rhs, renames);
    }
    for (auto &u : internal_updates)
      u.rhs = ConstantPool::rename(u.rhs, renames);
  }
  auto const post_solve_decls = rc.render_statements("    ");

  // Emitted-member uniqueness guard (same hazard as the rate path: synthesized
  // member names can collide with recipe symbols).
  {
    MemberUniquenessGuard guard;
    guard.claim("solver"); // the fixed material_ref member m_solver
    guard.claim(cur_name);
    for (auto const &iv : internals) guard.claim(iv.name); // internal-var histories
    for (auto const &p : params) guard.claim(p.name);
    for (auto const &o : outputs) guard.claim("out_" + o.name);
    for (auto const &ti : tensor_inputs) {
      guard.claim(ti.name);
      guard.claim(ti.name + "_source");
    }
  }

  auto const &cls = model.name();
  auto const &driver = outputs.front().name; // compute() is bound to this output

  // ── Material header ──
  std::ostringstream h;
  h << "// Auto-generated by numsim-codegen (NumSimMaterialTarget). Do not "
       "edit.\n";
  h << "// Strain-coupled residual material for recipe \"" << cls
    << "\": state " << cur_name << " solves R(" << cur_name
    << ", inputs) = 0\n";
  h << "// (implicit, Mode B). Holds a material_ref<local_newton> and drives "
       "the\n";
  h << "// Newton loop in compute() (bound to the '" << driver
    << "' output); the\n";
  h << "// converged state then feeds every output.\n";
  h << "//\n";
  h << "// CONTRACT: pull the '" << driver
    << "' output to drive the solve. compute()\n";
  h << "// clamps the increment to >= 0 (a plasticity convention), so a state "
       "whose\n";
  h << "// unclamped root is negative (elastic branch) does not change. The\n";
  h << "// STRESS then is the explicit elastic one; the\n";
  h << "// CONSISTENT TANGENT (if emitted) adds the implicit coupling term only "
       "where\n";
  h << "// the accepted increment is a root of R (was not clamped); on a\n";
  h << "// clamped non-root it is the explicit dsigma/deps alone.\n";
  h << "#pragma once\n";
  h << "#include \"" << contract::material_base_include << "\"\n";
  h << "#include \"" << contract::local_newton_include << "\"\n";
  h << "#include \"" << contract::material_ref_include << "\"\n";
  h << "#include <tmech/tmech.h>\n";
  h << "#include \"numsim-materials/core/errors.h\"\n";
  h << "#include <algorithm>\n#include <cmath>\n#include <limits>\n#include <stdexcept>\n#include <utility>\n\n";
  constants.emit_prologue(h);
  h << "namespace numsim::materials::generated {\n\n";
  emit_class_preamble(h, cls);
  h << "  using solver_type = numsim::materials::local_newton<Traits>;\n\n";

  // Constructor.
  h << "  template <typename... Args>\n";
  h << "  explicit " << cls << "(Args&&... args)\n";
  h << "      : base(std::forward<Args>(args)...),\n";
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    auto const &o = outputs[i];
    std::string const ty =
        o.is_tensor ? tensor_cxx_type(o.dim, o.rank) : "value_type";
    emit_output_init(h, o.name, ty);
    h << ",\n";
  }
  h << "        m_" << cur_name
    << "(base::template add_history_output<value_type>(\"" << cur_name
    << "\")),\n";
  for (auto const &iv : internals) { // #92 internal-variable histories
    std::string const ty =
        iv.is_tensor ? tensor_cxx_type(iv.dim, iv.rank) : "value_type";
    h << "        m_" << iv.name << "(base::template add_history_output<" << ty
      << ">(\"" << iv.name << "\")),\n";
  }
  for (auto const &p : params) {
    emit_param_init(h, p);
    h << ",\n";
  }
  h << "        m_solver(base::template add_material_ref<solver_type>(\n";
  h << "            base::template get_parameter<std::string>(\""
    << contract::solver_source_param << "\")))";
  if (tensor_inputs.empty()) {
    h << " {\n";
  } else {
    h << ",\n";
    for (std::size_t i = 0; i < tensor_inputs.size(); ++i) {
      auto const &ti = tensor_inputs[i];
      h << "        m_" << ti.name << "(base::template add_input<"
        << tensor_cxx_type(ti.dim, ti.rank) << ">(\n";
      h << "            base::template get_parameter<std::string>(\"" << ti.name
        << "_source\"),\n";
      h << "            \"" << ti.name
        << "\", numsim::materials::EdgeKind::Global))"
        << (i + 1 < tensor_inputs.size() ? ",\n" : " {\n");
    }
  }
  // ONE callback fills every output and history: pulling any of them drives the
  // solve. Its outputs include history, so the engine never treats it as constant.
  {
    std::vector<std::string> filled, reads;
    for (auto const &o : outputs) filled.push_back("m_out_" + o.name);
    filled.push_back("m_" + cur_name);
    for (auto const &iv : internals) filled.push_back("m_" + iv.name);
    for (auto const &ti : tensor_inputs) reads.push_back("m_" + ti.name);
    emit_callback_binding(h, cls, "compute", filled, reads);
    for (auto const &o : outputs)
      if (o.unsymmetric) emit_unsymmetric_output(h, o.name);
  }
  h << "  }\n\n";

  // parameters() schema (shared writer, #139)
  emit_parameters_schema(h, params, tensor_inputs,
                         contract::solver_source_param);

  // compute()
  h << "  // Solves R(" << cur_name << ", inputs)=0 for the increment via\n";
  h << "  // local_newton::solve(), applies the state, then computes every "
       "output.\n";
  h << "  void compute() {\n";
  emit_input_bindings(h, tensor_inputs);
  // #92: bind the previous-step values. `<state>_old` and every internal
  // variable's `_old` are captured by the eval lambda (residual may reference
  // them) AND used post-solve (outputs + updates).
  h << "    [[maybe_unused]] const value_type " << cur_old_name << " = m_"
    << cur_name << ".old_value();\n";
  for (auto const &iv : internals) {
    if (iv.is_tensor)
      h << "    [[maybe_unused]] const auto& " << iv.old_name << " = m_"
        << iv.name << ".old_value();\n";
    else
      h << "    [[maybe_unused]] const value_type " << iv.old_name << " = m_"
        << iv.name << ".old_value();\n";
  }
  h << "    auto eval = [&](value_type d" << cur_name
    << ") -> std::pair<value_type, value_type> {\n";
  h << "      const value_type " << cur_name << " = m_" << cur_name
    << ".old_value() + d" << cur_name << ";\n";
  if (!eval_decls.empty()) h << eval_decls;
  h << "      const value_type residual = " << res_rhs << ";\n";
  h << "      const value_type jacobian = " << jac_rhs << ";\n";
  h << "      return {residual, jacobian};\n";
  h << "    };\n";
  h << "    const auto ncg_solution = m_solver.get().solve(eval);\n";
  // Reject loudly if the Newton solve did not converge: every output (stress AND
  // the consistent tangent) is evaluated at this state, so a non-converged root
  // would silently feed a wrong stress / wrong stiffness into the graph.
  h << "    if (!ncg_solution.converged)\n";
  h << "      throw numsim::materials::cutback_error(\"" << cls
    << "::compute: local_newton did not converge solving R(" << cur_name
    << ", inputs)=0; stress/tangent would be evaluated at a non-root state.\");\n";
  h << "    const value_type d" << cur_name
    << " = std::max(ncg_solution.x, value_type{0});\n";
  if (has_coupled_tangent) {
    // The clamp makes the accepted increment a non-root of R where the unclamped
    // root is negative (elastic branch). The consistent tangent's implicit
    // coupling dz/dε = −(∂R/∂ε)/(∂R/∂z) holds only where R = 0 at the accepted
    // increment (implicit function theorem); on a clamped non-root the state does
    // not react to ε (dz/dε = 0) and the tangent is the explicit ∂σ/∂ε. solve()
    // starts at 0 and returns at once if R(0) is within tolerance, hence a
    // legitimate root at 0 is never seen as clamped.
    h << "    const bool ncg_at_root = !(ncg_solution.x < value_type{0});\n";
  }
  h << "    m_" << cur_name << ".new_value() = m_" << cur_name
    << ".old_value() + d" << cur_name << ";\n";
  h << "    [[maybe_unused]] const value_type " << cur_name << " = m_"
    << cur_name << ".new_value();\n";
  emit_finiteness_check(h, cur_name, cur_name, false);
  // #92: internal-variable updates (post-solve), after the shared temporaries
  // of every output. NOTE: outputs/residual/tangent can reference ONLY an
  // internal variable's `_old` value (bound above), never its post-update value
  // — there is no binding for `<iv>` current. This is LOAD-BEARING for the
  // consistent tangent: tenscas::diff(σ, ε) and tenscas::diff(R, ε) hold `<iv>_old` fixed
  // (it is a distinct symbol, history from the previous step), which is exactly
  // the algorithmic tangent. Exposing the post-update value to outputs would make
  // it strain-dependent and silently drop the ∂σ/∂εᵖ·dεᵖ/dε term — do NOT relax
  // the bound_scalar/bound_tensor sets to include internal-variable currents.
  h << post_solve_decls;
  for (auto const &u : internal_updates) {
    auto const value = "m_" + u.name + ".new_value()";
    h << "    " << value << " = " << u.rhs << ";\n";
    emit_finiteness_check(h, value, u.name, u.is_tensor);
  }
  for (auto const &o : outputs) {
    if (o.coupling_rhs.empty()) {
      h << "    m_out_" << o.name << " = " << o.rhs << ";\n";
    } else {
      h << "    if (ncg_at_root) {\n";
      h << "      m_out_" << o.name << " = " << o.rhs << " + " << o.coupling_rhs
        << ";\n";
      h << "    } else {\n";
      h << "      m_out_" << o.name << " = " << o.rhs << ";\n";
      h << "    }\n";
    }
    emit_finiteness_check(h, "m_out_" + o.name, o.name, o.is_tensor);
  }
  h << "  }\n\n";

  // members
  h << "private:\n";
  for (auto const &o : outputs) {
    emit_output_member(
        h, o.name, o.is_tensor ? tensor_cxx_type(o.dim, o.rank) : "value_type");
  }
  h << "  numsim_core::history_property<value_type>& m_" << cur_name << ";\n";
  for (auto const &iv : internals) { // #92 internal-variable histories
    std::string const ty =
        iv.is_tensor ? tensor_cxx_type(iv.dim, iv.rank) : "value_type";
    h << "  numsim_core::history_property<" << ty << ">& m_" << iv.name
      << ";\n";
  }
  for (auto const &p : params) emit_param_member(h, p);
  h << "  numsim::materials::material_ref<solver_type, Traits>& m_solver;\n";
  for (auto const &ti : tensor_inputs) emit_input_member(h, ti);
  constants.emit(h);
  emit_class_footer(h);

  // ── JSON config scaffold ──
  std::ostringstream j;
  j << "{\n";
  j << "  \"_comment\": \"SCAFFOLD generated by numsim-codegen. The "
       "local_newton solver is driven by the material, which owns the Newton "
       "residual. The '*_source' values are "
       "PLACEHOLDER producer names; a material publishing a property of the "
       "matching name/type must exist in the graph. The 'type' names must be "
       "registered in the material factory.\",\n";
  j << "  \"materials\": [\n";
  j << "    { \"name\": \"solver\", \"type\": \"local_newton\",\n";
  j << "      \"tolerance\": 1e-12, \"max_iter\": 50 },\n";
  j << "    { \"name\": \"" << cls << "\", \"type\": \"" << cls << "\",\n";
  j << "      \"" << contract::solver_source_param << "\": \"solver\"";
  emit_json_instance_tail(j, tensor_inputs, params);

  return {
      EmittedFile{cls + ".h", h.str(), "include/materials",
                  EmittedFile::Kind::Header},
      EmittedFile{cls + ".config.json", j.str(), "", EmittedFile::Kind::Other},
  };
}

// ── Stateless (elastic / hyperelastic) emission ────────────────────────────
// A recipe with no state variable and no equations: tensor outputs (stress) as a
// pure function of tensor inputs and parameters, plus their consistent tangents.
// Emitted as numsim-materials' hand-written elastic materials are declared: one
// callback fills every output from the inputs; there is no integrator or solver.

bool is_stateless(ConstitutiveModel const &model) {
  return model.state_variables().empty() &&
         model.evolution_equations().empty() &&
         model.update_equations().empty() &&
         model.residual_equations().empty();
}

std::optional<std::string>
stateless_scope_rejection(ConstitutiveModel const &model) {
  constexpr char const *ways_out =
      "otherwise declare exactly one scalar state variable with one scalar "
      "evolution equation (the rk_integrator rate contract) or a residual "
      "equation (the residual contract).";
  if (model.outputs().empty()) {
    return std::string("NumSimMaterialTarget: a recipe without state needs a "
                       "tensor output; ") +
           ways_out;
  }
  for (auto const &o : model.outputs()) {
    if (o.kind != OutputDecl::Kind::Tensor &&
        o.role.name != "strain_energy_density") {
      return "NumSimMaterialTarget: output '" + o.name +
             "' must be a tensor or a scalar with role strain_energy_density; "
             "a recipe without state emits stress, tangents and strain energy.";
    }
  }
  // Old/new state belongs to the state-variable API, not to a role.
  for (auto const &in : model.inputs()) {
    if (in.role.is_stateful) {
      return "NumSimMaterialTarget: stateful role '" + in.role.name +
             "' on input '" + in.name +
             "' needs a state variable (old/new pair); a recipe without state "
             "cannot carry one.";
    }
  }
  for (auto const &o : model.outputs()) {
    if (o.role.is_stateful) {
      return "NumSimMaterialTarget: stateful role '" + o.role.name +
             "' on output '" + o.name +
             "' needs a state variable (old/new pair); a recipe without state "
             "cannot carry one.";
    }
  }
  // A stress without a tangent is not a complete material for the graph.
  for (auto const &o : model.outputs()) {
    if (o.role != roles::Stress && o.role != roles::FirstPiolaStress) continue;
    bool has_tangent = false;
    for (auto const &t : model.tangents())
      if (t.of_output == o.name) has_tangent = true;
    if (!has_tangent) {
      return "NumSimMaterialTarget: stress output '" + o.name +
             "' has no consistent tangent; a recipe without state needs one "
             "for every stress output (add_algorithmic_tangent), " + ways_out;
    }
  }
  if (auto reason = tangent_scope_rejection(model)) return reason;
  return tensor_input_scope_rejection(model);
}

std::vector<EmittedFile> emit_stateless_material(ConstitutiveModel const &model) {
  auto const [params, param_names] = collect_scalar_params(model);
  auto const [tensor_inputs, tensor_input_names] = collect_tensor_inputs(model);
  for (auto const &p : params) reject_non_finite_default(p);

  // Every tensor leaf must be a declared input and every scalar leaf a
  // parameter, else the callback would reference an unbound identifier.
  LeafRule const scalar_rule{
      [&](std::string const &n) { return param_names.contains(n); },
      "which is not a parameter."};
  LeafRule const tensor_rule{
      [&](std::string const &n) { return tensor_input_names.contains(n); },
      "which is not a declared tensor input."};

  struct StatelessOutput {
    std::string name;
    tenscas::expression_holder<tenscas::tensor_expression> expr;
    std::size_t dim = 0, rank = 0;
    bool unsymmetric = false;
  };
  std::vector<OutputDecl const *> scalar_outputs;
  std::vector<StatelessOutput> outputs;
  for (auto const &o : model.outputs()) {
    if (o.kind == OutputDecl::Kind::Scalar) {
      LeafCollector lc;
      if (auto const *e = std::get_if<tenscas::expression_holder<tenscas::tensor_to_scalar_expression>>(&o.expr))
        lc.collect_t2s(*e);
      else lc.collect_scalar(std::get<tenscas::expression_holder<tenscas::scalar_expression>>(o.expr));
      check_leaves("output '" + o.name + "'", lc, scalar_rule, tensor_rule);
      scalar_outputs.push_back(&o);
      continue;
    }
    auto const &e =
        std::get<tenscas::expression_holder<tenscas::tensor_expression>>(o.expr);
    LeafCollector lc;
    lc.collect_tensor(e);
    check_leaves("output '" + o.name + "'", lc, scalar_rule, tensor_rule);
    outputs.push_back({o.name, e, o.dim, o.rank, unsymmetric_output(o)});
  }
  std::set<std::pair<std::string, std::string>> partials;
  std::vector<std::pair<TangentSpec const *, std::size_t>> partial_values;
  for (auto const &t : model.tangents()) {
    auto const op = resolve_tangent_operands(model, t);
    // Graph partials for the finite-strain law share its emitted full tangent.
    if (op.second_order_pair && op.unsymmetric &&
        partials.emplace(t.of_output, t.wrt_input).second)
      partial_values.emplace_back(&t, outputs.size());
    outputs.push_back(
        {t.name, tenscas::diff(op.stress, op.strain), op.dim, op.rank,
         (op.rank == 2 || op.rank == 4) && op.unsymmetric});
  }

  {
    MemberUniquenessGuard guard;
    for (auto const &p : params) guard.claim(p.name);
    for (auto const &o : outputs) guard.claim("out_" + o.name);
    for (auto const *o : scalar_outputs) guard.claim("out_" + o->name);
    for (auto const &ti : tensor_inputs) {
      guard.claim(ti.name);
      guard.claim(ti.name + "_source");
    }
  }

  // One shared emit context: stress and tangent reuse common subexpressions.
  CodeGenContext ctx;
  CodeEmitPipeline pipeline(ctx);
  register_scalar_symbols(ctx, model, param_names,
                          detail::emission_reserved_names(RecipeView{model}));
  register_tensor_symbols(ctx, model);
  ctx.reset();
  std::vector<std::string> rhs;
  for (auto const &o : outputs) rhs.push_back(pipeline.tensor().apply(o.expr));
  std::vector<std::string> scalar_rhs;
  for (auto const *o : scalar_outputs) {
    if (auto const *e = std::get_if<tenscas::expression_holder<tenscas::tensor_to_scalar_expression>>(&o->expr))
      scalar_rhs.push_back(pipeline.t2s().apply(*e));
    else scalar_rhs.push_back(pipeline.scalar().apply(std::get<tenscas::expression_holder<tenscas::scalar_expression>>(o->expr)));
  }
  MaterialConstants constants(model);
  auto const renames = constants.pool().hoist(ctx);
  for (auto &r : rhs)
    r = ConstantPool::rename(r, renames);
  for (auto &r : scalar_rhs) r = ConstantPool::rename(r, renames);
  auto const decls = ctx.render_statements("    ");

  auto const &cls = model.name();
  std::ostringstream h;
  h << "// Auto-generated by numsim-codegen (NumSimMaterialTarget). Do not "
       "edit.\n";
  h << "// Stateless material for recipe \"" << cls
    << "\": outputs are functions of the inputs and parameters.\n";
  h << "#pragma once\n";
  h << "#include \"" << contract::material_base_include << "\"\n";
  h << "#include <tmech/tmech.h>\n";
  h << "#include \"numsim-materials/core/errors.h\"\n";
  h << "#include <algorithm>\n#include <cmath>\n#include <limits>\n#include <stdexcept>\n#include <utility>\n\n";
  constants.emit_prologue(h);
  h << "namespace numsim::materials::generated {\n\n";
  emit_class_preamble(h, cls);
  h << "\n";

  // Member-declaration order (below) matches the initialisation order; each
  // input wires against its `<name>_source` member, initialised just before it.
  h << "  template <typename... Args>\n";
  h << "  explicit " << cls << "(Args&&... args)\n";
  h << "      : base(std::forward<Args>(args)...)";
  for (auto const &o : outputs) {
    h << ",\n";
    emit_output_init(h, o.name, tensor_cxx_type(o.dim, o.rank));
  }
  for (auto const *o : scalar_outputs) {
    h << ",\n";
    emit_output_init(h, o->name, "double");
  }
  for (auto const &p : params) {
    h << ",\n";
    emit_param_init(h, p);
  }
  for (auto const &ti : tensor_inputs) {
    h << ",\n";
    emit_source_init(h, ti);
    h << ",\n";
    emit_input_init(h, ti);
  }
  h << " {\n";
  std::vector<std::string> filled, reads;
  for (auto const &o : outputs) filled.push_back("m_out_" + o.name);
  for (auto const *o : scalar_outputs) filled.push_back("m_out_" + o->name);
  for (auto const &ti : tensor_inputs) reads.push_back("m_" + ti.name);
  emit_callback_binding(h, cls, "compute", filled, reads, partials);
  for (auto const &o : outputs)
    if (o.unsymmetric) emit_unsymmetric_output(h, o.name);
  h << "  }\n\n";

  emit_parameters_schema(h, params, tensor_inputs, std::nullopt);

  h << "  void compute() {\n";
  emit_input_bindings(h, tensor_inputs);
  if (!decls.empty()) h << decls;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    auto const name = "m_out_" + outputs[i].name;
    h << "    " << name << " = " << rhs[i] << ";\n";
    emit_finiteness_check(h, name, outputs[i].name, true);
  }
  for (std::size_t i = 0; i < scalar_outputs.size(); ++i) {
    auto const name = "m_out_" + scalar_outputs[i]->name;
    h << "    " << name << " = " << scalar_rhs[i] << ";\n";
    emit_finiteness_check(h, name, scalar_outputs[i]->name, false);
  }
  if (!partial_values.empty()) {
    h << "    if (base::want_partials()) {\n";
    for (auto const &[tangent, index] : partial_values)
      h << "      base::partial(m_out_" << tangent->of_output << ", m_"
        << tangent->wrt_input << ") = m_out_" << outputs[index].name << ";\n";
    h << "    }\n";
  }
  h << "  }\n\n";

  h << "private:\n";
  for (auto const &o : outputs)
    emit_output_member(h, o.name, tensor_cxx_type(o.dim, o.rank));
  for (auto const *o : scalar_outputs) emit_output_member(h, o->name, "double");
  for (auto const &p : params) emit_param_member(h, p);
  for (auto const &ti : tensor_inputs) {
    emit_source_member(h, ti);
    emit_input_member(h, ti);
  }
  constants.emit(h);
  emit_class_footer(h);

  std::ostringstream j;
  j << "{\n";
  j << "  \"_comment\": \"SCAFFOLD generated by numsim-codegen. The '<input>_"
       "source' values are PLACEHOLDERS naming the material that publishes the "
       "input property; the 'type' name must be registered in the material "
       "factory before create_from_json can instantiate it.\",\n";
  j << "  \"materials\": [\n";
  j << "    { \"name\": \"" << cls << "\", \"type\": \"" << cls << "\"";
  emit_json_instance_tail(j, tensor_inputs, params);

  return {
      EmittedFile{cls + ".h", h.str(), "include/materials",
                  EmittedFile::Kind::Header},
      EmittedFile{cls + ".config.json", j.str(), "", EmittedFile::Kind::Other},
  };
}

} // namespace

auto NumSimMaterialTarget::can_emit(ConstitutiveModel const &model) const
    -> std::expected<void, std::string> {
  // Route exactly like emit(): residual recipes are judged against the Mode-B
  // scope, recipes without state against the stateless scope, everything else
  // against the rate (rk_integrator) scope. Those shape
  // guards reject cheaply; emit-time validation (reserved-name / member
  // collisions, unbound expression leaves, non-finite defaults) is decided by
  // the base class's dry run of emit().
  auto reason = !model.residual_equations().empty()
                    ? residual_scope_rejection(model)
                : is_stateless(model) ? stateless_scope_rejection(model)
                                      : rate_scope_rejection(model);
  if (reason) {
    return std::unexpected(std::move(*reason));
  }
  return Target::can_emit(model);
}

auto NumSimMaterialTarget::emit(ConstitutiveModel const &model) const
    -> std::vector<EmittedFile> {
  // Strain-coupled implicit-residual recipes take the Mode-B path, recipes
  // without state the stateless path; the rate (rk_integrator) path below
  // handles the rest. Routing here (before the rate-scope guard) keeps each
  // path's scope validation self-contained.
  if (!model.residual_equations().empty()) {
    return emit_residual_material(model);
  }
  if (is_stateless(model)) {
    if (auto const reason = stateless_scope_rejection(model))
      throw std::runtime_error(*reason);
    return emit_stateless_material(model);
  }
  if (auto const reason = rate_scope_rejection(model)) {
    throw std::runtime_error(*reason);
  }

  auto const &sv = model.state_variables()[0];
  auto const &eq = model.evolution_equations()[0];
  auto const &cur_name = model.symbols()[sv.current_symbol_idx].name;

  // Scalar parameters the rate may reference + the wired tensor inputs
  // (shared collectors, #139 — the rate-scope guard already rejected scalar
  // inputs).
  auto const [params, param_names] = collect_scalar_params(model);
  auto const [tensor_inputs, tensor_input_names] = collect_tensor_inputs(model);

  // Reserved-name guard: a state/parameter named like an emitted fixed member
  // (`rate`, `rate_derivative`, `integrator_source`) would collide.
  if (is_reserved_name(cur_name)) {
    throw std::runtime_error(
        "NumSimMaterialTarget: state variable name '" + cur_name +
        "' collides with an emitted member; rename it.");
  }
  for (auto const &p : params) {
    if (is_reserved_name(p.name)) {
      throw std::runtime_error(
          "NumSimMaterialTarget: parameter name '" + p.name +
          "' collides with an emitted member (rate/rate_derivative/"
          "integrator_source); rename it.");
    }
    reject_non_finite_default(p);
  }

  // Rate-leaf guard: every scalar symbol the rate references must be the state
  // or a parameter, else compute() would emit an unbound identifier. This
  // catches a rate that (wrongly for the rate contract) uses `dt`, the `_old`
  // state, or an input — converting a confusing downstream compile error into a
  // clear emit-time message.
  {
    LeafCollector lc;
    lc.collect_scalar(eq.rate);
    for (auto const &n : lc.scalar_names()) {
      if (n != cur_name && !param_names.contains(n)) {
        throw std::runtime_error(
            "NumSimMaterialTarget: the rate expression references '" + n +
            "', which is neither the state '" + cur_name +
            "' nor a parameter. A rate function f(x, params) cannot depend on "
            "dt, the previous-step state, or inputs (the integrator owns "
            "discretization).");
      }
    }
  }

  // Resolve the current-state scalar holder (the diff variable), mirroring
  // detail::build_backward_euler_residual's single symbol-map walk.
  tenscas::expression_holder<tenscas::scalar_expression> cur_expr;
  for (auto const &[name, h] : model.scalar_symbol_map()) {
    if (name == cur_name) cur_expr = h;
  }
  if (!cur_expr.is_valid()) {
    throw std::runtime_error(
        "NumSimMaterialTarget: cannot resolve the current-state scalar handle "
        "for '" + sv.name + "' — state/symbol vectors out of sync.");
  }

  // Render `rate = f` and `rate_derivative = ∂f/∂x` with one shared CSE block.
  // Emit-name mapping: the state current → a local (bare `cur_name`, bound from
  // m_<state>.get()); parameters → their member `m_<name>`; the rate-leaf guard
  // above guarantees nothing else can appear.
  // Declared names are reserved in every emit context here so a symbol named
  // like a CSE temporary (`t0`, …) is never redeclared (issue #8).
  auto const reserved_names =
      detail::emission_reserved_names(RecipeView{model});
  CodeGenContext ctx;
  CodeEmitPipeline pipeline(ctx);
  register_scalar_symbols(ctx, model, param_names, reserved_names);
  ctx.reset(); // clear CSE + statements; keep symbol registrations + counter
  // Constants of every callback below share one static object.
  MaterialConstants constants(model);
  auto const hoisted = [&](CodeGenContext &c, std::string const &rhs) {
    return ConstantPool::rename(rhs, constants.pool().hoist(c));
  };
  auto rate_rhs = pipeline.scalar().apply(eq.rate);
  auto drate_rhs = pipeline.scalar().apply(tenscas::diff(eq.rate, cur_expr));
  {
    auto const renames = constants.pool().hoist(ctx);
    rate_rhs = ConstantPool::rename(rate_rhs, renames);
    drate_rhs = ConstantPool::rename(drate_rhs, renames);
  }
  auto const decls = ctx.render_statements("    ");

  // Register the scalar symbols (state→local, params→m_<name>) into a fresh
  // emit context — shared by every per-output render below.
  auto register_scalars = [&](CodeGenContext &c) {
    register_scalar_symbols(c, model, param_names, reserved_names);
  };

  // Outputs become their own `<name>` property + `update_<name>()` callback,
  // rendered in a FRESH context each so the CSE temp-counter restarts per
  // callback. Scalar outputs read state+params; tensor outputs additionally read
  // tensor inputs (e.g. stress = g(state, strain)).
  struct EmittedOutput {
    std::string name, decls, rhs;
    bool is_tensor = false;
    std::size_t dim = 0, rank = 0;
    bool unsymmetric = false;
  };
  std::vector<EmittedOutput> outputs;
  for (auto const &o : model.outputs()) {
    // Name-collision guard (common): the output member `m_out_<name>` / property
    // key must not clash with a fixed member, the state, a parameter, or a
    // tensor input.
    if (is_reserved_name(o.name) || o.name == cur_name ||
        param_names.contains(o.name) || tensor_input_names.contains(o.name)) {
      throw std::runtime_error(
          "NumSimMaterialTarget: output name '" + o.name +
          "' collides with an emitted member, the state, a parameter, or a "
          "tensor input; rename it.");
    }

    // #142: see the residual-path guard — a tensor_to_scalar output is
    // Kind::Scalar but holds the t2s alternative; reject loudly rather than
    // bad_variant_access in the scalar arm below.
    if (std::holds_alternative<
            tenscas::expression_holder<tenscas::tensor_to_scalar_expression>>(
            o.expr)) {
      throw std::runtime_error(
          "NumSimMaterialTarget: output '" + o.name +
          "' is a tensor_to_scalar expression, which this target does not "
          "support yet. Use the standalone / MOOSE targets for "
          "scalar-from-tensor outputs (#142).");
    }

    CodeGenContext oc;
    CodeEmitPipeline op(oc);
    register_scalars(oc);

    if (o.kind == OutputDecl::Kind::Scalar) {
      auto const &oexpr =
          std::get<tenscas::expression_holder<tenscas::scalar_expression>>(o.expr);
      LeafCollector olc;
      olc.collect_scalar(oexpr);
      for (auto const &n : olc.scalar_names()) {
        if (n != cur_name && !param_names.contains(n)) {
          throw std::runtime_error(
              "NumSimMaterialTarget: scalar output '" + o.name +
              "' references '" + n + "', which is neither the state '" +
              cur_name + "' nor a parameter.");
        }
      }
      oc.reset();
      auto const orhs = hoisted(oc, op.scalar().apply(oexpr));
      outputs.push_back({o.name, oc.render_statements("    "), orhs, false, 0, 0});
    } else {
      auto const &oexpr =
          std::get<tenscas::expression_holder<tenscas::tensor_expression>>(o.expr);
      // Tensor-output leaf guard: scalar leaves (coefficients like α) must be
      // the state or a parameter; tensor leaves must be declared tensor inputs.
      LeafCollector olc;
      olc.collect_tensor(oexpr);
      check_leaves("tensor output '" + o.name + "'", olc,
                   {[&](std::string const &n) {
                      return n == cur_name || param_names.contains(n);
                    },
                    "which is neither the state '" + cur_name +
                        "' nor a parameter."},
                   {[&](std::string const &n) {
                      return tensor_input_names.contains(n);
                    },
                    "which is not a declared tensor input."});
      // Register tensor inputs by their bare local name (bound in the callback
      // from m_<name>.get()).
      register_tensor_symbols(oc, model);
      oc.reset();
      auto const orhs = hoisted(oc, op.tensor().apply(oexpr));
      outputs.push_back(
          {o.name, oc.render_statements("    "), orhs, true, o.dim, o.rank,
           unsymmetric_output(o)});
    }
  }

  // Consistent tangents dσ/dε: a tensor property of rank (σ + ε) =
  // tenscas::diff(stress, strain). Folded into `outputs` as tensor outputs, so the
  // ctor/callback/member emission below handles them uniformly. The strain's
  // roles::Strain symmetric space makes diff return the minor-symmetric rank-4
  // identity (P_sym), so the tangent is minor-symmetric as a stress-strain
  // tangent must be.
  for (auto const &t : model.tangents()) {
    auto const op = resolve_tangent_operands(model, t);
    auto const tangent_expr = tenscas::diff(op.stress, op.strain); // ∂σ/∂ε

    CodeGenContext tc;
    CodeEmitPipeline tp(tc);
    register_scalars(tc);
    register_tensor_symbols(tc, model);
    tc.reset();
    auto const trhs = hoisted(tc, tp.tensor().apply(tangent_expr));
    outputs.push_back(
        {t.name, tc.render_statements("    "), trhs, true, op.dim, op.rank,
         (op.rank == 2 || op.rank == 4) && op.unsymmetric});
  }

  bool has_tensor = !tensor_inputs.empty();
  for (auto const &o : outputs)
    if (o.is_tensor) has_tensor = true;

  // Comprehensive emitted-member uniqueness guard: `rate`, `rate_derivative`,
  // `integrator_source`, `out_<output>`, `<input>_source` are all synthesized
  // names a recipe symbol can still collide with (a tensor input literally
  // named "rate"; an input "strain" alongside a parameter "strain_source"; an
  // input named "integrator" whose "_source" param clashes with the fixed
  // integrator_source). (The is_reserved_name checks above still fire first
  // for state/parameter cases, giving a more specific message.)
  {
    MemberUniquenessGuard guard;
    guard.claim(contract::rate_property);
    guard.claim(contract::rate_derivative_property);
    guard.claim(contract::integrator_source_param);
    guard.claim(cur_name);
    for (auto const &p : params) guard.claim(p.name);
    for (auto const &o : outputs) guard.claim("out_" + o.name);
    for (auto const &ti : tensor_inputs) {
      guard.claim(ti.name);
      guard.claim(ti.name + "_source");
    }
  }

  auto const &cls = model.name();

  // ── Material header ────────────────────────────────────────────────
  std::ostringstream h;
  h << "// Auto-generated by numsim-codegen (NumSimMaterialTarget). Do not "
       "edit.\n";
  h << "// Rate-function material for recipe \"" << cls << "\": d" << cur_name
    << "/dt = f(" << cur_name << ").\n";
  h << "// Conforms to the numsim-materials rk_integrator contract: exposes\n";
  h << "// `" << contract::rate_property << "` (= f) and `"
    << contract::rate_derivative_property << "` (= df/d" << cur_name
    << ") as Local-edge\n";
  h << "// properties; reads " << cur_name << " from the integrator's `"
    << contract::state_property << "`.\n";
  h << "#pragma once\n";
  h << "#include \"" << contract::material_base_include << "\"\n";
  if (has_tensor) h << "#include <tmech/tmech.h>\n";
  h << "#include \"numsim-materials/core/errors.h\"\n";
  h << "#include <algorithm>\n#include <cmath>\n#include <limits>\n#include <stdexcept>\n#include <utility>\n\n";
  constants.emit_prologue(h);
  h << "namespace numsim::materials::generated {\n\n";
  emit_class_preamble(h, cls);
  h << "\n";

  // Constructor. Member-declaration order (below) matches the initialization
  // order; m_<state>'s add_input depends on m_integrator_source, which is
  // declared/initialized first — keep that ordering invariant.
  h << "  template <typename... Args>\n";
  h << "  explicit " << cls << "(Args&&... args)\n";
  h << "      : base(std::forward<Args>(args)...),\n";
  h << "        m_rate(base::template add_output<value_type>(\n";
  h << "            \"" << contract::rate_property << "\")),\n";
  h << "        m_rate_derivative(\n";
  h << "            base::template add_output<value_type>(\""
    << contract::rate_derivative_property << "\")),\n";
  for (auto const &o : outputs) {
    emit_output_init(
        h, o.name, o.is_tensor ? tensor_cxx_type(o.dim, o.rank) : "value_type");
    h << ",\n";
  }
  for (auto const &p : params) {
    emit_param_init(h, p);
    h << ",\n";
  }
  h << "        m_integrator_source(\n";
  h << "            base::template get_parameter<std::string>(\""
    << contract::integrator_source_param << "\")),\n";
  // Tensor-input source-name params (declared/initialized before the input
  // members that wire against them).
  for (auto const &ti : tensor_inputs) {
    emit_source_init(h, ti);
    h << ",\n";
  }
  // The integrator state input (Local edge).
  h << "        m_" << cur_name << "(base::template add_input<value_type>(\n";
  h << "            m_integrator_source, \"" << contract::state_property
    << "\",\n";
  h << "            numsim::materials::EdgeKind::Local))";
  if (tensor_inputs.empty()) {
    h << " {\n";
  } else {
    h << ",\n";
    // Tensor inputs (Global edge), read by property name = input name.
    for (std::size_t i = 0; i < tensor_inputs.size(); ++i) {
      emit_input_init(h, tensor_inputs[i]);
      h << (i + 1 < tensor_inputs.size() ? ",\n" : " {\n");
    }
  }
  // Reads follow the locals each callback binds: the rate and scalar outputs read
  // the state only, a tensor output the tensor inputs too.
  emit_callback_binding(h, cls, "compute", {"m_rate", "m_rate_derivative"},
                        {"m_" + cur_name});
  for (auto const &o : outputs) {
    std::vector<std::string> reads{"m_" + cur_name};
    if (o.is_tensor)
      for (auto const &ti : tensor_inputs) reads.push_back("m_" + ti.name);
    emit_callback_binding(h, cls, "update_" + o.name, {"m_out_" + o.name}, reads);
    if (o.unsymmetric) emit_unsymmetric_output(h, o.name);
  }
  h << "  }\n\n";

  // parameters() schema (shared writer, #139)
  emit_parameters_schema(h, params, tensor_inputs,
                         contract::integrator_source_param);

  // compute()
  h << "  // " << contract::rate_property << " = f(" << cur_name << "); "
    << contract::rate_derivative_property << " = df/d" << cur_name
    << " (tenscas::diff).\n";
  h << "  void compute() {\n";
  // [[maybe_unused]]: a state-independent rate (e.g. dx/dt = const) never reads
  // the state local — keep the binding uniform but suppress -Wunused-variable in
  // a -Werror consumer build.
  h << "    [[maybe_unused]] const auto " << cur_name << " = m_" << cur_name
    << ".get();\n";
  if (!decls.empty()) h << decls;
  h << "    m_rate = " << rate_rhs << ";\n";
  h << "    m_rate_derivative = " << drate_rhs << ";\n";
  emit_finiteness_check(h, "m_rate", "rate", false);
  emit_finiteness_check(h, "m_rate_derivative", "rate_derivative", false);
  h << "  }\n\n";

  // One update callback per output (pulled independently by consumers). A tensor
  // output additionally binds the tensor-input locals it may reference.
  for (auto const &o : outputs) {
    h << "  // " << o.name << " = g(" << cur_name
      << (o.is_tensor ? ", inputs, params) [tensor].\n" : ", params).\n");
    h << "  void update_" << o.name << "() {\n";
    h << "    [[maybe_unused]] const auto " << cur_name << " = m_" << cur_name
      << ".get();\n";
    if (o.is_tensor) emit_input_bindings(h, tensor_inputs);
    if (!o.decls.empty()) h << o.decls;
    h << "    m_out_" << o.name << " = " << o.rhs << ";\n";
    emit_finiteness_check(h, "m_out_" + o.name, o.name, o.is_tensor);
    h << "  }\n\n";
  }

  // members
  h << "private:\n";
  h << "  value_type& m_rate;\n";
  h << "  value_type& m_rate_derivative;\n";
  for (auto const &o : outputs) {
    emit_output_member(
        h, o.name, o.is_tensor ? tensor_cxx_type(o.dim, o.rank) : "value_type");
  }
  for (auto const &p : params) emit_param_member(h, p);
  h << "  const std::string& m_integrator_source;\n";
  for (auto const &ti : tensor_inputs) emit_source_member(h, ti);
  h << "  const numsim::materials::input_property<value_type,\n";
  h << "      numsim::materials::property_traits>& m_" << cur_name << ";\n";
  for (auto const &ti : tensor_inputs) emit_input_member(h, ti);
  constants.emit(h);
  emit_class_footer(h);

  // ── JSON config (a SCAFFOLD — placeholder integration policy) ──────
  std::ostringstream j;
  j << "{\n";
  j << "  \"_comment\": \"SCAFFOLD generated by numsim-codegen. step_size and "
       "tableau are PLACEHOLDERS — set them for your problem. The 'type' names "
       "must be registered in the material factory before create_from_json "
       "can instantiate them.\",\n";
  j << "  \"materials\": [\n";
  j << "    { \"name\": \"integrator\", \"type\": \"rk_integrator\",\n";
  j << "      \"function\": \"" << cls << "\",\n";
  j << "      \"step_size\": 0.01, \"tableau\": \"implicit_euler\",\n";
  j << "      \"tolerance\": 1e-12, \"max_iter\": 50 },\n";
  j << "    { \"name\": \"" << cls << "\", \"type\": \"" << cls << "\",\n";
  j << "      \"" << contract::integrator_source_param << "\": \"integrator\"";
  emit_json_instance_tail(j, tensor_inputs, params);

  return {
      EmittedFile{cls + ".h", h.str(), "include/materials",
                  EmittedFile::Kind::Header},
      EmittedFile{cls + ".config.json", j.str(), "", EmittedFile::Kind::Other},
  };
}

auto NumSimMaterialTarget::target_name() const -> std::string {
  return "NumSimMaterial";
}

} // namespace numsim::codegen
