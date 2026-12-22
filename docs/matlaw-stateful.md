# Continuous scalar laws (MatLaw 2)

The C++ library reads a continuous model and returns a material instance.
Use `numsim_matlaw --stateful` to check a model, inspect its equations or emit C++ headers.
Without this flag the CLI uses the [MatLaw 1](matlaw.md) interface.

```text
matlaw 2
name Relaxation
input scalar strain unit 1
parameter scalar tau unit s = 2
parameter scalar E unit Pa = 10
state scalar q unit 1 = 0.125
rate(q) = (strain - q)/tau
output scalar stress unit Pa = E*(strain - q)
```

Include `<numsim_codegen/matlaw/stateful.h>` and link `numsim::codegen_matlaw`.
With `using namespace numsim::codegen`, a caller can select a scheme for a
specific instance.

```cpp
auto law = matlaw::bind_stateful(text, "relaxation.matlaw");
if (!law.ok())
  throw std::invalid_argument(matlaw::format_diagnostic(law.diagnostics.front()));
auto &instance = *law.instance;
instance.integration.equation_schemes["q"] = "forward-euler";
auto plan = physics_ir::resolve_integration(instance);
auto code = plan.emit_compute_function();
```

The default is backward Euler. A current-state reference connects equations
into a group sharing one scheme. For example, adding a state `r` with
`rate(r) = (q - r)/tau` makes the selection for `q` apply to both rates.
Using `old(q)` reads committed history and leaves the schemes independent.
Conflicting or unknown selections fail during resolution. Outputs read the
updated state unless they use `old`. The caller supplies committed state and
the time step and decides when to commit the returned values.

## Input rules

- Write one statement per line in printable ASCII with spaces or tabs.
  A `#` starts a comment. Blank lines are ignored.
- Start with the version and law name. Declare inputs, parameters and at
  least one state before any equations. Parameter defaults and initial
  states are finite numeric literals. Give every state exactly one rate.
- Use distinct identifiers of up to 64 characters beginning with a letter.
  C++ keywords, generated storage names and the names `dt`, `rate` and
  `old` are reserved. To avoid standard macros, include a lowercase
  letter before the first underscore or the end of the name. A single
  capital optionally followed by digits (such as `E` or `E1`) is allowed.
- Expressions can use declared inputs, parameters, states, numeric literals,
  parentheses, unary minus, `+`, `-`, `*`, `/` and `old(state)`. Output names
  cannot be used as inputs. Tensor expressions, residuals, discrete updates,
  integration directives and arbitrary function calls are unsupported.
- Optional units are `1`, `s`, `Hz` and `Pa`. Omission leaves dimensions
  unknown. Expression literals are dimensionless. Sums require like units,
  rates have state units divided by seconds and outputs must match their
  declared dimensions whenever the dimensions can be determined.
- Limits are 256 KiB, 512 declarations and equations, 32 states and 256
  parameters. Each expression allows 16 KiB, 500 tokens and nesting to 64
  levels. All expressions together may use up to 5,000 tokens.

The result indexes source spans and dimensions by law, kind and local name.
For example, the rate ID is `{"Relaxation", "rate", "q"}` even after moving
the equation. Spans use one-based byte columns and exclude the end position,
leading indentation, trailing whitespace and comments. An invalid document
returns diagnostics without a partial binding. Binding checks the default
kernel through the existing compiler. Runtime domains still depend on the
supplied values, for example a positive relaxation time.

## Command-line interface

Save the example above as `relaxation.matlaw`. Query capabilities separately
from checking a law. Both check and generation lower the requested plan,
including the optional effective tangent. Only generation writes headers.
Neither command invokes a native compiler or runs user code.

```sh
numsim_matlaw --stateful --describe
numsim_matlaw --stateful relaxation.matlaw --check --tangent stress:strain \
  --diagnostics-json diagnostics.json
numsim_matlaw --stateful relaxation.matlaw --out build/relaxation \
  --target material-point --scheme backward-euler --tangent stress:strain
numsim_matlaw --stateful tests/matlaw/mixed.matlaw --check \
  --equation r=forward-euler
```

- `--scheme` sets the default for this binding. Repeat `--equation STATE=METHOD`
  for independent groups. A choice applies to every equation in the same
  current-state dependency group. In the mixed example, q and r use forward
  Euler and s uses backward Euler.
- `--tangent OUTPUT:INPUT` requests one effective scalar derivative at fixed
  committed history. On the default `material-point` target the derivative planner
  rejects unavailable blocks, including unsupported coupled solves. Omitting it leaves the derivative
  unregistered. No alternative method or target is selected on failure.
- Pass `-` for stdin. The CLI shares v1's input, watchdog, memory and
  per-file output limits, exit codes, structured diagnostics and `--force`
  publication rules. Use a separate diagnostics path outside the artifacts.
  A nonzero exit indicates failure. Treat stdout as a result only on success.

### Solving inside NumSim Materials

```sh
numsim_matlaw --stateful tests/matlaw/coupled.matlaw --target material-graph \
  --tangent stress:strain --out build/coupled
```

Choose `material-graph` to let the Materials property engine solve for state
and differentiate through the converged system. The generated `point.h` has
the same material class and input bindings as the default target. It registers
each implicit group's unknowns, residuals, tolerance and iteration budget with
Materials. Explicit equations update directly from committed history. The
generated `equations.h` contains the local values and CAS partials. It has no
Newton loop. Both targets use the same resolved integration plan.

For a residual R(q, e) and stress S(q, e), the graph solves R = 0 and obtains
dq/de from R_q dq/de = −R_e. It then accumulates S_e + S_q dq/de and any
downstream derivatives. Old state and the time increment are fixed. To request
this derivative, register it before evaluating the material point, for example
`point.derivative<double>("law::stress", "strain")`. The graph declares
available local partials and marks proven zeros as independent. A missing
Newton Jacobian entry prevents generation. Other unavailable partials stay
undeclared so Materials can reject requests on those paths while retaining
unrelated outputs. The optional CLI tangent names the requested block in
the manifest. Materials checks its availability when the host requests it.
The manifest identifies this provider with `"derivative_provider":"materials"`.
Inspection describes symbolic expressions available at compile time. A coupled
effective tangent can be unavailable symbolically and still be computable
by the Materials graph.

The two solvers can make different cutback decisions near roundoff. Materials
requires a converged residual. The standalone solver can also stop when the
Newton correction is below tolerance and too small to change the state.
For example, the relaxation fixture with a time step of 1e12 can require
substeps in Materials. The adapter preserves the configured residual tolerance.

For an implicit state `q`, read `law::residual_q` after evaluation. Generated
residual names append underscores as needed to avoid collisions. An implicit
model also publishes the sum of Newton updates as `law::iterations` unless
the law already uses that name. Read it with `property_columns` or map it to
`point.iterations` in `material_report --history` (Materials #335 or later).
The host retains responsibility for committing
or rejecting a trial, retrying failed steps and restoring checkpoints.
See the [compiled graph examples](../tests/matlaw/graph_driver.cpp).

### Artifact contract, schema 1

Successful check and generation print the same JSON manifest to stdout.
Generation saves it as `manifest.json` beside `point.h` and either `kernel.h`
(default) or `equations.h` (Materials graph).
Use a separate output directory per target. With `--force`, the publisher
replaces only files in the new bundle. A header from another target can
remain in a reused directory. Use the manifest’s `files` list when packaging
the result.

The manifest records the compiler and format versions, target, namespace,
ordered inputs, bound parameter values, ordered states with initial values
and history names, outputs, time-step requirement, optional tangent and
resolved methods. Equation IDs and byte spans refer to the rate declarations.
The [inspection report](#inspect-the-discrete-equations) shares these binding fields.

The source fingerprint covers the exact input bytes. The plan fingerprint
covers the compiler's canonical resolved plan. The kernel key also includes
the compiler version, target revision, requested derivative and both emitted
headers. These FNV-1a fingerprints are cache identifiers only. Hosts must
also account for their C++ toolchain and dependency versions.

Use the namespace specified by the manifest. Different law or plan variants
can be included together. The standalone `kernel.h` entry point is

```cpp
void evaluate(std::array<double, Ninputs> const &inputs,
              std::array<double, Nstates> const &committed, double dt,
              std::array<double, Noutputs> &outputs,
              std::array<double, Nstates> &trial, double &tangent);
```

Use declaration order and separate output buffers. Pass finite values and a
positive finite time increment. A failed trial throws before writing results.
Ignore the tangent slot when the manifest's tangent is null. The host chooses
whether to commit the trial. Coupled implicit solves require Eigen. Resolved
backward Euler checks the residual in state units, `q - old(q) - dt*rate`.
This keeps the absolute tolerance independent of the time unit. At the
roundoff floor a finite correction below tolerance also counts as convergence
if it cannot change any stored state value. Direct C++ recipes and externally
reported rate residuals retain their original units.

For the NumSim Materials scalar graph, include `point.h` and register
`material<Traits>` from the generated namespace. Connect each
`input_source_<name>` to a scalar property (default `<name>::state`).
Connect `time_source` to a scalar history carrying old and new times
(default `time::state`, or `time_::state` if an input is named `time`).
State and output properties use the declared names. Use `material_point`
to evaluate, then `accept()` or `reset()`. A failed numerical solve raises
`cutback_error` so the host can reset and retry a smaller step. See
[the compiled graph test](../tests/matlaw/point_driver.cpp) for wiring and
replay. Tensor stress control and plasticity models are outside this scalar
target.

## Inspect the discrete equations

```sh
numsim_matlaw --stateful relaxation.matlaw --inspect --tangent stress:strain
numsim_matlaw --stateful tests/matlaw/mixed.matlaw --inspect \
  --equation r=forward-euler --tangent response:strain
```

Use `--inspect` on its own in place of `--check` or `--out`. It prints one
JSON document to stdout and publishes no files. The same execution limits,
diagnostics and integration selections apply. The capabilities query
advertises the inspection schema version and tangent request limit.

For the example above, backward Euler solves
`R = q - q_old - dt*(strain - q)/tau = 0` with Jacobian `1 + dt/tau`.
Forward Euler returns `q_old + dt*(strain - q_old)/tau` directly. Holding
history fixed, the stress tangents are `E*tau/(tau+dt)` and `E*(1-dt/tau)`,
respectively. The report carries the compiler's expressions so clients
can choose how to render them.

### Reading schema 1

- Check `kind` for `stateful-inspection` and `schema_version` for 1. Match
  `source_fingerprint` and `plan_fingerprint` to the artifact manifest.
  For caching include the compiler version, target, schema and ordered
  tangent requests too. Inspection does not produce an artifact key.
- `equations` maps each state to its stable rate ID, source span and method.
  `symbols` gives each declaration's role, name, span and SI dimension
  exponents in kg, m, s, A, K, mol, cd order. A null dimension is unknown.
  The generated committed
  symbols and time step have no source span. Old and trial states share
  units. The time step `dt` is in seconds.
- `nodes` is a shared expression graph. Roots and operands are zero-based
  indices. Operands always precede their users. A `constant` has a numeric
  `value`, a `symbol` has a `name`, and the operations `neg`, `pow`, `add`
  and `mul` have an ordered array of indices in `args`. Negation is unary,
  power takes base then exponent, and addition and multiplication are n-ary.
  Resolve symbols from inputs, bound parameter values, current state, the
  committed names in `held_fixed_history`, and `dt`.
- Each entry of `systems` describes one Newton solve. The ordered
  `unknowns` index both the `residuals` vector and the columns of the
  row-major `jacobian`. Entry `[i][j]` differentiates residual i with respect
  to unknown j. A residual has the units of its state and a Jacobian entry
  has row units divided by column units. `updates` gives the explicit steps
  as state names and expression roots with `newton: false`. An all-explicit
  plan has an empty `systems` array.
- Repeat `--tangent OUTPUT:INPUT` up to 32 times for inspection. Each block
  reports an effective derivative with committed history, other inputs,
  parameters and time step held fixed. Evaluate it at the converged trial.
  `available` and `proven-zero` carry expression roots. `unavailable` carries
  a null expression and a reason, for example when implicit coupling is
  unsupported by the derivative planner. Unknown ports fail the request.
  Generation still accepts one supported block only.
- The `assumptions` list records the domain of validity of the scalar
  `smooth-on-domain` branch. Implicit tangents require a converged state
  and a nonsingular local Jacobian. Inspection is symbolic and cannot
  confirm these conditions at runtime. Unsupported switches
  such as `abs` produce a `nonsmooth-branch` diagnostic. J₂ plasticity and
  tensor branches await compiler support.

C++ callers can use `resolved_integration::inspect_rates()` to obtain the
same Newton systems and explicit updates as CAS expressions. Use
`physics_ir::plan_derivatives` for effective derivative requests.
