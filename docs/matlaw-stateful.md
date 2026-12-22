# Continuous scalar laws (MatLaw 2)

The C++ library reads a continuous model and returns a material instance.
Use `numsim_matlaw --stateful` to check a model or emit C++ headers.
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
  committed history. The derivative planner rejects unavailable blocks,
  including unsupported coupled solves. Omitting it leaves the derivative
  unregistered. No alternative method or target is selected on failure.
- Pass `-` for stdin. The CLI shares v1's input, watchdog, memory and
  per-file output limits, exit codes, structured diagnostics and `--force`
  publication rules. Use a separate diagnostics path outside the artifacts.
  A nonzero exit indicates failure. Treat stdout as a result only on success.

### Artifact contract, schema 1

Successful check and generation print the same JSON manifest to stdout.
Generation also saves it as `manifest.json` beside `kernel.h` and `point.h`.
The manifest records the compiler and format versions, target, namespace,
ordered inputs, bound parameter values, ordered states with initial values
and history names, outputs, time-step requirement, optional tangent and
resolved methods. Equation IDs and byte spans refer to the rate declarations.
Symbolic residual and Jacobian inspection is tracked separately in #241.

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
