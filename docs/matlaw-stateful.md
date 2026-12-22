# Continuous scalar laws (MatLaw 2)

The C++ library reads a continuous model and returns a material instance.
The [MatLaw 1](matlaw.md) reader and the `numsim_matlaw` CLI still accept
version 1 only. CLI support for stateful models is tracked in #248.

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
  `old` are reserved. To avoid standard macros, avoid names starting with
  a capital and underscore or containing no lowercase letters. A single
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
