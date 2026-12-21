# Scope — MOOSE Hencky material via numsim-codegen (spectral stress + tangent)

> Historical implementation scope. The spectral-runtime proposal below has
> been superseded by direct tmech calls; see [current runtime contract](README.md#status).


## Goal
Generate a **Hencky (logarithmic-strain) hyperelastic material** end to end from a
numsim-codegen recipe: the stress is a spectral tensor function of the strain and
the consistent tangent is its exact derivative. This is the constitutive demo for
the CMAME case study (numsim-cas+codegen vs AceGen) and rides on the spectral
lowering from PR #107 (numsim-codegen #105) / numsim-cas #326.

**Acceptance:** the Hencky recipe generates via both the StandaloneCxx and MOOSE
targets; the standalone form compiles (tmech only, no Codegen or CAS runtime
headers) and its stress AND consistent tangent match finite
differences at ~100 deformation states including near-undeformed `C ≈ I`.

---

## Key finding from the source audit — this is SMALL
Two facts collapse most of the anticipated work:

1. **The explicit consistent tangent already works.**
   `ConstitutiveModel::add_algorithmic_tangent(name, of_output, wrt_input)`
   emits `∂σ/∂ε` via `cas::diff(tensor, tensor)` (Phase 3b-1, `elastic_tangent.cpp`).
   For Hencky, `add_algorithmic_tangent("dstress_dC", "stress", "C")` differentiates
   a stress that depends on `C` through `log(C)` → the symbolic spectral tangent →
   which **now lowers** (PR #107). No new pass, no `AlgorithmicTangentPass` change.

2. **A Hencky material is therefore "just a recipe"** — an explicit tensor output
   plus a tangent request. No state variables, no local Newton.

So the ONLY genuine codegen gap is the include wiring below.

---

## Resolved runtime boundary (Slice 1)
Generated spectral materials use the shared tmech API directly:

```cpp
auto decomposition = tmech::eigen_decomposition(tmech::sym(A)).decompose_ascending();
// Divided differences use tmech::confluent_divided_difference and
// tmech::confluent_derivative with isotropic_log{}, isotropic_exp{},
// or isotropic_sqrt{} function objects.
```

Standalone and MOOSE output include `<tmech/tmech.h>` and standard headers.
There is no Codegen runtime header or spectral include gate. Consumers no longer
need numsim-codegen's include directory to compile generated spectral materials.

---

## Slice 2: the Hencky recipe
A new example + registry entry. Formulation (unambiguous):
- input `C` — right Cauchy–Green, symmetric rank-2, SPD (the driving strain).
- parameters `lambda`, `mu` (Lamé).
- Hencky strain `E = ½ log(C)` (uses the isotropic `log`).
- Hencky stress `H = λ tr(E) I + 2μ E = ½λ tr(log C) I + μ log C`.
- `add_output("H", H, roles::Stress)`.
- `add_algorithmic_tangent("dH_dC", "H", "C")`.

Exercises the full surface: isotropic `log` (spectral value), `trace` (t2s),
identity, `t2s × I` (`tensor_to_scalar_with_tensor_mul`), scalar·tensor, add — and
the tangent differentiates through `log(C)` into eigenvalue / eigenprojection /
divided-difference nodes.

## Slice 3: numerical e2e gate
Reuse the slice-5 spectral pattern: generate the Hencky material via
StandaloneCxx, compile it (tmech only), and FD-verify:
- `dstress/dC : δC` vs central finite differences of `stress(C)` along `δC`,
- at distinct-eigenvalue C, a coalesced-pair C, and **C ≈ I** (near-undeformed —
  the FE-critical state where the divided-difference guard must stay finite).
- plus a string-assert (`MooseTargetTest` style) that the MOOSE `.h/.C` emit has
  the expected structure and direct tmech spectral calls.

FD is reliable here (stress is smooth in C; unlike the tangent-at-exact-degeneracy
pitfall, we FD the stress, whose derivative the tangent *is*).

## Slice 4 (separate, env-dependent): real MOOSE packaging + demo
The generated MOOSE `Material` subclass (computeQpProperties, getParam, coupled
strain, RankTwo/RankFour ↔ tmech adaptors) — the string-level emit is in scope
here, but compiling/running inside an actual MOOSE app needs a MOOSE build and is
tracked as the case-study integration, likely outside this branch.

## Slice 5 (paper): AceGen comparison
Same Hencky model in AceGen; compare generated-code size, derivation effort, and
robustness at coalescence. Methods-paper deliverable, downstream of Slice 4.

---

## Out of scope / risks
- **Kinematic wrapping.** We emit `H(C)` and `dH/dC`; the finite-strain
  push-forward to MOOSE's spatial tangent (and the F→C map) is a modeling wrapper
  documented separately, not a codegen concern. The e2e verifies `dH/dC` against
  FD of `H(C)` — self-consistent regardless of the wrapping.
- **`C ≈ I` vs exact `C = I`.** At exact `C = I` all eigenvalues coincide and the
  tangent is the invariant `I_sym` (already proven in #107's e2e). Near `C = I`
  (tiny distinct eigenvalues) is the harder FD case — include it explicitly.
- **tmech-version invariant** (from #107) applies: the material's tmech must match
  what codegen targeted.
