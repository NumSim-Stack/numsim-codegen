# Material-law documents (`.matlaw`), format version 1

For continuous scalar state equations see [MatLaw 2](matlaw-stateful.md).

A material-law document states a hyperelastic law as text: its parameters and
its strain-energy density as a function of the deformation gradient.
`numsim_matlaw` reads it, derives stress and tangent symbolically and writes a
numsim-materials material. Nothing is compiled or run by the tool, and a law
cannot name files, environment variables or code.

- [Example](#example)
- [Document structure](#document-structure)
- [Expressions](#expressions)
- [Meaning](#meaning)
- [Limits](#limits)
- [Diagnostics](#diagnostics)
- [The tool](#the-tool)
- [The library](#the-library)
- [Examples](#examples)
- [Later versions](#later-versions)

## Example

```
# Compressible Neo-Hooke solid:
#   W = mu/2 (I1 - 3) - mu ln J + lambda/2 (ln J)^2
matlaw 1

name       NeoHooke
kinematics finite_strain

parameter mu     = 4    min 0  doc "shear modulus"
parameter lambda = 7.5         doc "first Lame parameter"

let C  = inner_product(trans(F), [2], F, [1])   # right Cauchy-Green tensor
let I1 = trace(C)
let J  = det(F)

energy = mu/2*(I1 - 3) - mu*log(J) + lambda/2*pow(log(J), 2)
```

```
numsim_matlaw neo_hooke.matlaw --target numsim_material --out generated
```

writes `generated/include/numsim_matlaw/matlaw_NeoHooke.h`,
`generated/matlaw_NeoHooke.config.json` and
`generated/matlaw_NeoHooke.law.json`. With `generated/include` on the include
path the material is

```cpp
#include "numsim_matlaw/matlaw_NeoHooke.h"
// numsim::materials::generated::matlaw_NeoHooke<Traits>, parameters "p_mu", "p_lambda"
```

## Document structure

A document is printable ASCII text (bytes 0x20 to 0x7E, tab, line feed, an
optional carriage return before a line feed, an optional UTF-8 byte-order mark
at the start). A `#` outside a double-quoted text starts a comment that runs to
the end of the line; a comment may hold any bytes. A line that ends in `\`
(before its comment, if any) continues on the next line; the break counts as
one space. Blank lines are ignored.

Each remaining line, with its continuations, is one statement. The statements
come in this order:

```
document   = version name-and-kinematics { parameter } { definition } energy
version    = "matlaw" integer                  ; first statement, "matlaw 1"
name       = "name" identifier                 ; once
kinematics = "kinematics" identifier           ; once; "finite_strain"
parameter  = "parameter" identifier "=" number { attribute }
attribute  = "min" number | "max" number | "doc" string     ; each at most once
definition = "let" identifier "=" expression
energy     = "energy" "=" expression           ; once, last statement

identifier = letter { letter | digit | "_" }
number     = [ "+" | "-" ] ( digits [ "." [ digits ] ] | "." digits )
             [ ( "e" | "E" ) [ "+" | "-" ] digits ]
string     = '"' { printable ASCII except '"' and '\' } '"'
```

`name` and `kinematics` may come in either order. A key that is not listed is
an error, as is a statement out of order. The version line decides what the
rest of the document may hold; a reader refuses a version it does not know.
The version is written without leading zeros. A `doc` text ends on the line it
starts on: a `\` does not continue it.

### Names

An identifier starts with a letter, has letters, digits and `_`, at most 64
characters, and no `__`. One namespace holds `F`, the parameters and the
definitions. A name is refused when it is

- `F` or a function name of the format (`det`, `pow`, ..., and
  `second_invariant`),
- already taken: a definition cannot redefine a definition, a parameter or
  `F`.

Every other identifier is a valid name, also a C++ keyword (`double`,
`class`), a macro (`NULL`, `EOF`, `linux`), the name of a standard header
(`stdio`) or of a device (`con`, `nul`): no name of a law is used as written
in the generated code or in a file name. The generated names carry a prefix:

| In the law | Generated |
|---|---|
| `name NeoHooke` | class `matlaw_NeoHooke`, files `matlaw_NeoHooke.*` |
| `parameter mu` | parameter key `p_mu` (in the material and its configuration) |
| a definition | no name of its own: it is written out where it is used |

A caller finds both names in `matlaw_<Name>.law.json` (`class`, and `key` of
each parameter).

### Parameters

`parameter mu = 4 min 0 max 100 doc "shear modulus"` declares a scalar material
parameter with its default value. `min` and `max` are optional inclusive
bounds: the default must lie inside them, and they are recorded for the caller
(`<Name>.law.json`); the generated material does not enforce them. `doc` is an
optional description of at most 256 characters. A number is a double: one
outside its range, `nan` and `inf` are not numbers.

### Canonical form

`write_matlaw` (and `--print-canonical`) writes a law in one fixed form: no
comments, one statement per line, one space between the parts, a blank line
between the groups, expressions with single spaces where the source had runs of
blanks or a line break, numbers of parameters in the shortest form that reads
back to the same double (`1e-05`; every form it writes is one the reader
takes). Expressions are kept as written, numbers included. Reading the
canonical form gives the same law, and writing it again gives the same bytes.

## Expressions

The grammar of an expression, with what binds tighter further down:

```
expression = product { ( "+" | "-" ) product }      ; left to right
product    = unary { ( "*" | "/" ) unary }          ; left to right
unary      = "-" unary | power
power      = primary [ "^" unary ]                  ; right to left
primary    = number | name | call | "(" expression ")"
call       = name "(" argument { "," argument } ")"
argument   = expression | "[" integer { "," integer } "]"
number     = ( digits [ "." [ digits ] ] | "." digits )
             [ ( "e" | "E" ) [ "+" | "-" ] digits ]
```

| Written | Means | Value |
|---|---|---|
| `-a^2` | `-(a^2)` | `-2^2` is -4 |
| `2^3^2` | `2^(3^2)` | 512 |
| `2^-1` | `2^(-1)` | 0.5 |
| `a^-b^2` | `a^(-(b^2))` | |
| `a/b/c` | `(a/b)/c` | `8/4/2` is 1 |
| `a/b*c` | `(a/b)*c` | `8/4*2` is 4 |
| `a - b - c` | `(a - b) - c` | |
| `2/3` | the real number 2/3 | `7/2` is 3.5 |
| `a - -b`, `--a` | `a - (-b)`, `a` | |

Division is always real division; there is no integer division. There is no
unary `+`: `+a` and `2*+a` are errors. A number is written as in a parameter,
without a sign: `1`, `2.5`, `2.`, `.5`, `1e-3`, `2.5E+2`. The tests pin the
table above in numbers, so a version 1 document keeps its meaning with every
later reader.

Operands:

| Form | Meaning |
|---|---|
| `F` | the deformation gradient, a 3x3 tensor |
| a parameter, an earlier definition | its value |
| `+ - * /`, unary `-`, `( )` | arithmetic; scalar with scalar, scalar with tensor, tensor `+`/`-` tensor |
| `a^b`, `pow(a, b)` | power of a scalar-valued `a` |
| `[1, 2]` | index list, only as an argument of `inner_product` and `dot_product` |

There is no product of two tensors with `*`: write
`inner_product(A, [2], B, [1])` for `A B`.

Functions. An argument is a *tensor* (3x3), a *scalar* (a number, or any
expression of numbers, parameters and scalar definitions and functions, also
one that depends on `F`), or a *plain scalar* (a scalar that does not depend
on `F`):

| Function | Arguments | Result |
|---|---|---|
| `trans(A)`, `inv(A)`, `sym(A)`, `skew(A)`, `dev(A)`, `vol(A)` | tensor | tensor |
| `inner_product(A, [i], B, [j])` | tensor, one index, tensor, one index | tensor: `A` and `B` contracted over index `i` of `A` and `j` of `B` |
| `identity_tensor(3, 2)` | exactly these numbers | the 3x3 identity |
| `tr(A)`, `trace(A)`, `first_invariant(A)` | tensor | scalar, `tr A` |
| `det(A)`, `third_invariant(A)` | tensor | scalar, `det A` |
| `norm(A)` | tensor | scalar, `sqrt(A:A)` |
| `dot(A)` | tensor | scalar, `A:A` |
| `dot_product(A, [i, j], B, [k, l])` | tensor, two indices, tensor, two indices | scalar: `[1, 2], [1, 2]` is `A:B`, `[1, 2], [2, 1]` is `A:B^T` |
| `log(x)`, `exp(x)`, `sqrt(x)` | scalar | scalar |
| `pow(x, y)` | scalar, plain scalar | scalar |
| `sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh log10 abs sign` | plain scalar | scalar |
| `min(x, y)`, `max(x, y)` | plain scalars | scalar |

Index lists count from 1. The functions of a plain scalar are refused with an
argument that depends on `F`.

Constants are checked while the law is read. A division by a constant zero or
by an expression that is zero whatever `F` is (`x/0`, `x/(a - a)`,
`1/det(F - F)`), and a constant that is not a finite number (`pow(10, 400)`,
`log(0)`, `sqrt(-1)`) are errors with their position, wherever they stand in
the expression: also in `0*log(0)*tr(F)`. A definition that is a number
counts as that number where it is used: after `let n = 400`, `pow(10, n)` is
refused like `pow(10, 400)`.

Not in version 1, although the parser knows some of them: comparison operators
and conditionals, `{ }`, tensors of another rank or dimension, the outer
product, eigenvalue functions, `log`/`exp`/`sqrt` of a tensor, and
`second_invariant` (write `(pow(tr(A), 2) - tr(inner_product(A, [2], A, [1])))/2`).

## Meaning

`kinematics finite_strain` fixes the input and the outputs:

| | Symbol | In the generated material |
|---|---|---|
| input | `F`, deformation gradient, 3x3 | input property `deformation_gradient` |
| stress | `P = dW/dF`, first Piola-Kirchhoff | output property `stress` |
| tangent | `A = dP/dF = d2W/dFdF`, rank 4 | output property `tangent` |

Definitions are evaluated in document order. A definition may use `F`, the
parameters and the definitions above it; using one that follows is an error
(`forward-reference`). A definition is a tensor, a scalar function of `F`, or a
plain scalar, whichever its expression is. The energy must be scalar-valued and
must depend on `F`: `tr(F) - tr(F)` and `0*tr(F)` are refused
(`energy-independent-of-input`).

A definition is a name for its expression, nothing more: the law means what it
means with every definition written out. An unused definition or parameter is
a warning; an unused parameter is still a parameter of the material.

`log`, `log10`, `sqrt`, `asin`, `acos`, `acosh`, `atanh`, a power with an
exponent that is not an integer number, and a division by an expression of the
parameters can produce NaN or infinity outside their domains. The reader
warns once per such function (`unguarded-domain`). The numsim-materials
target requests a cutback if a generated value is non-finite or if the
deformation gradient has a nonpositive determinant. `x^-2` and
`pow(x, 2.0)` have integer exponents. A divisor that depends on `F` is not
reported, unless it is zero whatever `F` is (below).

Every number the law computes is checked as numsim-cas computes it, after it
has brought constants together: a constant that is not a finite number is an
error (`non-finite-constant`, `division-by-zero`), also when it only appears
once the definitions are written out (`let a = tr(F) - tr(F) + 1000`, then
`exp(a)`). A divisor, the argument of a logarithm and a tensor to invert that
are zero, or singular, whatever `F` is are errors as well (`tr(F)/tr(dev(F))`,
`log(tr(skew(F)))`). These are found by evaluating them at a few
deformation gradients with integer entries, where such an expression comes out
as exactly zero; an expression that is zero only at some `F` is not refused.
The probes find what is zero as a polynomial in the entries of `F`; an
identity through a root, a norm or an inverse (`norm(F)^2 - dot(F)`,
`det(F)*det(inv(F)) - 1`) is not found, and a value that underflows to zero is
taken for zero (`log(exp(-1000*dot(F)))`). What the parameters compute at
their default values is a warning (`unguarded-domain`): `tr(F)/p` with
`p = 0`, `asin(p)` with `p = 2`, and a divisor that is zero whatever `F` is
with the parameters at their defaults, `tr(F)/((p - 1)*dot(F))` with `p = 1`.
The derived stress and tangent are checked in the same way when they are
derived, the defaults of the parameters included: the derivative of `c^x`
holds `log(c)`, that of `sqrt(tr(skew(F))^2)` divides by zero, and that of
`sqrt(p*dot(F))` with `p = 0` is a warning.

## Limits

Of a law:

| Limit | Value |
|---|---|
| document size | 262144 bytes |
| parameters | 256 |
| definitions | 256 |
| length of a name | 64 characters |
| length of a `doc` text | 256 characters |
| length of one expression | 16384 bytes and 500 tokens |
| all expressions of a document together | 5000 tokens |
| nesting of one expression | 64 levels |
| nesting with the definitions written out | 128 levels |
| size with the definitions written out | 20000 tokens |
| estimated cost of stress and tangent | 50000 |
| distinct operations of the derived stress and tangent | 100000 |

A token is a number, a name, an operator, a bracket or a comma. A nesting
level is a bracket, a run of unary minus signs or a chain of `^`.

The token limits bound the time of reading and checking: the work of the
parser grows with the square of the length of a sum, so a document at the
limits is checked in a fraction of a second, and one beyond them is refused
without being parsed (`expression-too-long`, `law-too-large`).

The cost limit bounds generation. Differentiating a product of `n` factors
that depend on `F` twice gives code that grows with `n^2`; a chain of
definitions that each multiply the one before with itself doubles it at every
step. Before anything is differentiated the reader estimates the size of the
second derivative from the expression as written: the product rule for `*`
and `/`, the chain rule for functions and powers, sums for `+` and `-`, a
contraction for each projection (`dev`, `sym`, `skew`, `vol`, `trans`, `tr`)
of a tensor that depends on `F`, with every definition counted where it is
used. Repeated factors are a power: `x*x*x` costs what `x^3` costs. A law over
the limit is refused (`law-too-costly`). The weights are fitted to what
numsim-cas derives for products, quotients, powers, chains of inverses inside
projections and sums of determinants: the estimate is between one and six
times the number of distinct operations of the derived stress and tangent. It
knows nothing of what simplification removes, so it can refuse a law that
would have been small (a product of 37 factors is refused, one of 36 is not).
Laws in use are far below it: the examples have an estimate of 140 to 700.

The derived stress and tangent themselves are bounded as well: a law whose
stress and tangent have more than 100000 distinct operations is refused with
`law-too-costly` after they are derived, by the library as by the tool. It is
a backstop: no law that passes the estimate reaches it (the largest product
that passes, 36 factors, gives a header of about 90 KB).

`numsim_matlaw` adds limits of its own run, each with an option:

| Limit | Default | Option | When reached |
|---|---|---|---|
| size of one generated file | 262144 bytes | `--max-output-bytes N` | `law-too-costly`, exit 2, nothing written |
| time of the run | 60 seconds | `--time-limit SECONDS` | `time-limit`, exit 3, nothing written |
| memory of the run | 2048 MB | `--memory-limit MEGABYTES` | `memory-limit`, exit 3, nothing written |

A value of 0 lifts a limit; `--time-limit` takes a finite number. No law that
passes the cost estimate comes near the default size. The size is checked
before any file is written, by `--check` as by `--out`. The limit covers the
files the target emits (the header and the configuration);
`matlaw_<Name>.law.json` is not counted, its size follows the number of
parameters. It is there because the compile time of generated code grows faster
than its size. The time limit is a watchdog inside the tool: it ends the
process, and it stops counting when writing begins, also while the run waits
for another one on the same directory, so a run never ends with part of its
output. The memory limit is the address space of the process (`setrlimit`) on
Linux; on macOS and Windows, and in a build with a sanitizer, it is not
enforced and `--describe` reports it as `null`. A run that runs out of memory
without a cap is reported as `memory-limit` as well. The library has no such
limits: a program that calls it on documents it did not write sets its own.

## Diagnostics

A diagnostic has a severity (`error` or `warning`), a code, the file, a
1-based line and column (0 when it concerns the whole document) and a message.
On standard error it reads

```
law.matlaw:12:9: error: 'I3' is neither F, a parameter nor a definition [undefined-name]
```

A position inside an expression is the position in the document, also across
continuation lines. A law with an error is not generated; warnings do not stop
generation.

| Code | Reported when |
|---|---|
| `input-too-large` | the document is larger than 262144 bytes |
| `time-limit`, `memory-limit` | the run of `numsim_matlaw` reached its time limit, or its memory limit or the memory of the system |
| `output-failed` | an output file could not be written, or its path is not a plain path below `--out` |
| `invalid-character` | a byte outside printable ASCII outside a comment; a character an expression cannot hold (`{`, `<`, `"`, ...) |
| `dangling-continuation` | the last line ends in `\` |
| `missing-version` | the first statement is not `matlaw` |
| `malformed-version` | the version is not an integer, or has a leading zero |
| `unsupported-version` | the version is not 1 |
| `unknown-key` | a statement starts with a key the version does not have |
| `malformed-statement` | a statement does not have its form (missing `=`, unknown attribute, ...) |
| `duplicate-statement` | `matlaw`, `name`, `kinematics` or `energy` given twice |
| `statement-order` | a statement out of order, or after `energy` |
| `missing-statement` | no `name`, `kinematics` or `energy` |
| `invalid-number` | not a number, or outside the range of a double |
| `unterminated-string` | a `doc` text without closing quote on its line |
| `invalid-doc` | a `doc` text too long or with characters it cannot hold |
| `invalid-bounds` | `min` above `max`, or the default outside its bounds |
| `invalid-name` | a name that is not an identifier of the format |
| `reserved-name` | a parameter or definition named like a function of the format |
| `duplicate-name` | a parameter or definition name given twice |
| `shadows-input` | a parameter or definition named `F` |
| `shadows-parameter` | a definition named like a parameter |
| `unsupported-kinematics` | `kinematics` is not `finite_strain` |
| `empty-expression` | `let` or `energy` without expression |
| `expression-too-long` | an expression exceeds its limit of bytes or tokens |
| `nesting-too-deep` | an expression exceeds its nesting limit |
| `law-too-large` | the expressions together, or the law with its definitions written out, exceed their limits |
| `law-too-costly` | the estimated cost of stress and tangent, their size once derived, or the size of a generated file exceeds its limit |
| `division-by-zero` | a division by a constant zero or by an expression that is zero whatever `F` is; a negative power of such an expression; the inverse of a tensor that is singular whatever `F` is; also in the derived stress and tangent |
| `non-finite-constant` | a constant sub-expression that is not a finite number, as written or as numsim-cas computes it, also in the derived stress and tangent; the logarithm of an expression that is zero |
| `too-many-parameters`, `too-many-definitions` | more than 256 parameters or definitions |
| `unknown-function` | a call of a name that is not a function of the version |
| `unsupported-function` | a function that cannot be generated: `log`, `exp`, `sqrt` of a tensor, `second_invariant` |
| `unsupported-tensor` | a tensor that is not 3x3: another `identity_tensor`, a definition of another rank |
| `undefined-name` | a name that is neither `F`, a parameter nor a definition |
| `forward-reference` | a definition used before its `let`, or in its own `let` |
| `invalid-expression` | a syntax error (unbalanced brackets, a missing operand or operator, a unary `+`, an index list outside a call), wrong operand types or argument counts |
| `energy-not-scalar` | the energy is a tensor |
| `energy-independent-of-input` | the energy does not depend on `F`; not reported when the law has another error |
| `generation-failed` | deriving stress and tangent failed, for a law that passed the checks: `det(skew(F))` has no derivative the generator can write; `--check` reports it as well |
| `internal-error` | an unexpected failure; please report it |
| `unused-parameter` (warning) | a parameter the energy does not use |
| `unused-definition` (warning) | a definition the energy does not use |
| `unguarded-domain` (warning) | `log`, `log10`, `sqrt`, `asin`, `acos`, `acosh`, `atanh`, a non-integer power or a division by an expression of the parameters is used; the default values of the parameters are outside a domain |

## The tool

```
numsim_matlaw LAW.matlaw --out DIR [--target numsim_material] [--force]
              [--max-output-bytes N] [common options]
numsim_matlaw LAW.matlaw --check [--max-output-bytes N] [common options]
numsim_matlaw LAW.matlaw --print-canonical [common options]
numsim_matlaw --describe
numsim_matlaw --help | --version

common options: [--diagnostics-json FILE] [--time-limit SECONDS]
                [--memory-limit MEGABYTES]
```

`LAW.matlaw` may be `-` for standard input.

| Option | Effect |
|---|---|
| `--out DIR` | generate into `DIR` (created when missing) |
| `--target T` | the target; `numsim_material` is the only one and the default |
| `--force` | replace output files that exist; without it they are an error and nothing is written |
| `--check` | check the law, derive stress and tangent and generate the material in memory, with the limits of `--out`; writes nothing |
| `--max-output-bytes N`, `--time-limit SECONDS`, `--memory-limit MEGABYTES` | see [Limits](#limits) |
| `--print-canonical` | print the canonical form on standard output |
| `--diagnostics-json FILE` | also write the diagnostics as JSON to `FILE` |
| `--describe` | print as JSON: tool and format versions, targets, output names, kinematics, functions, limits, defaults, exit codes |

| Exit code | Meaning |
|---|---|
| 0 | done |
| 1 | usage: bad arguments, unreadable input, output exists without `--force`, or differs from an output file only in case (also with `--force`) |
| 2 | the law is invalid or too costly; diagnostics on standard error |
| 3 | internal or generation error: the target failed, a file could not be written, the time or memory limit was reached (also with `--check`) |

Diagnostics go to standard error, one per line. On success standard output
holds one line of JSON:

```
{"ok": true, "law": "NeoHooke", "target": "numsim_material", "class": "matlaw_NeoHooke", "files": ["include/numsim_matlaw/matlaw_NeoHooke.h", "matlaw_NeoHooke.config.json", "matlaw_NeoHooke.law.json"], "warnings": 1}
```

and for `--check`

```
{"ok": true, "law": "NeoHooke", "parameters": 2, "definitions": 3, "warnings": 1}
```

The diagnostics file holds every diagnostic of the run, whatever its exit
code: those of the law, and a failure of the generation, of the output or of
a limit (`generation-failed`, `output-failed`, `law-too-costly`, `time-limit`,
`memory-limit`):

```
{"ok": false, "diagnostics": [{"severity": "error", "code": "undefined-name", "file": "law.matlaw", "line": 4, "column": 10, "message": "..."}]}
```

Output files, all below `--out`:

| File | Content |
|---|---|
| `include/numsim_matlaw/matlaw_<Name>.h` | the material, `numsim::materials::generated::matlaw_<Name>`; include it as `"numsim_matlaw/matlaw_<Name>.h"` with `<out>/include` on the include path |
| `matlaw_<Name>.config.json` | an input-file entry for the material with the default parameters, keyed `p_<parameter>` |
| `matlaw_<Name>.law.json` | format version, name, class, kinematics, target, property names, and the parameters with key, default, bounds and description |

No file is named by the law alone, and the header sits in a directory of its
own, so a law named `stdio` or `con` meets neither a standard header nor a
device name.

The tool writes nowhere else, and all or nothing. Before anything is created
every path is checked: a directory below `--out` that is a symbolic link or
not a directory is an error (exit 3), as is an existing file that differs from
an output file only in the case of its letters (exit 1, also with `--force`).
The files are written under new temporary names beside their places
(`.<file>.<process>-<n>.tmp`, never an existing name, never through a link) and
moved into place when all are complete. Without `--force` a move never replaces
a file, so a file that another run wrote in the meantime is kept and the run
ends with exit 1. With `--force` the files that were there are kept aside until
all are in place. A run that fails, also for lack of memory, takes back what it
did: the files it put in place, those it replaced, the temporaries and the
directories it created. An existing symbolic link in the place of an output
file is replaced with `--force`, never written through. A run killed while it
writes (`SIGKILL`, the out-of-memory killer) can leave temporaries (`.tmp`) and,
with `--force`, kept-aside files (`.old`) behind, and with `--force` a set of
files that is partly replaced; temporaries and kept-aside files are never taken
for output and can be removed.

Runs on the same `--out` take turns: on Linux and macOS each holds a lock on
the directory (`flock`) while it writes, and waits up to 30 seconds for another
one; after that it ends with exit 3 (`output-failed`) and writes nothing. A
directory that cannot be read, or a file system without locks, is used without
the lock. While they write they also hold back `SIGINT`, `SIGTERM`, `SIGHUP`
and `SIGQUIT`: such a signal ends the run once its files are all in place;
while it waits for the lock, a signal ends it at once. On Windows the files are
created and moved without replacing as well, but there is neither a lock nor
held signals: two runs with `--force` at the same time can mix their files, and
a run ended with Ctrl+C can leave some. The output has no time stamp, host name
or path, so the same law gives the same bytes.

## The library

The front-end is the library `numsim::codegen_matlaw`, built with
`NUMSIM_CODEGEN_BUILD_MATLAW`. The option is on when numsim-codegen is the
top-level project and off when it is part of another build; it turns
`NUMSIM_CODEGEN_BUILD_CAS_PARSER` on, which fetches PEGTL.

```cpp
#include <numsim_codegen/matlaw/build_model.h>   // includes matlaw.h

namespace numsim::codegen::matlaw {
parse_result read_matlaw(std::string_view text, std::string_view filename = "<input>");   // document.h
parse_result parse_matlaw(std::string_view text, std::string_view filename = "<input>");
std::vector<diagnostic> validate(law const &document);
std::string write_matlaw(law const &document);
build_result build_model(law const &document, std::string_view filename = "<law>");
}
```

`read_matlaw` reads the statements of a document without looking into its
expressions; `parse_matlaw` reads and checks all of it. `parse_result::document`
is set when there is no error, `diagnostics` holds errors and warnings in
document order. `validate` checks a `law` built in code. `build_model` returns
the `ConstitutiveModel` with stress and tangent derived
(`add_hyperelastic_potential`), ready for a target's `emit`; the model is named
`model_name(law.name)` and its parameters `parameter_key(name)`. None of them
throws for a mistake in a law; running out of memory is passed on as
`std::bad_alloc`.

Generated finite-strain materials require numsim-materials with unsymmetric
output support (commit `5dc9ef0` or later). Stress is the first Piola tensor
and the tangent retains all components of `dP_ij/dF_kl`. A graph source
publishing `F` declares it as an unsymmetric output so derivatives may seed
all nine entries. Rebuild material plugins against the consuming kit, which
uses plugin interface version 2 for this contract.

## Material interface for compiler clients

| Entry point | Responsibility |
| --- | --- |
| `read_matlaw`, `write_matlaw` | Read statements and persist canonical v1 source, including defaults, bounds and documentation. |
| `parse_matlaw`, `validate` | Resolve names, check types, limits and domains using the MatLaw analyzer and CAS. |
| `matlaw::bind_material` | Run that analyzer with registered recipe leaves and expose a checked `physics_ir::material_definition` from `<numsim_codegen/physics_ir/material.h>`. |
| `bound_material::lower()` | Add the energy and call `ConstitutiveModel::add_hyperelastic_potential` to derive first Piola stress and request the consistent tangent. |
| `build_model(law, filename)` | Existing convenience API that binds and lowers, returning diagnostics from both stages. |
| `ConstitutiveModel` and targets | Direct C++ recipes register inputs, parameters, state and outputs. The [existing passes](workflow.md) validate symbols and tensor spaces, derive tangents and emit code. |

For a client that needs resolved expressions before emission, include
`<numsim_codegen/matlaw/build_model.h>` and link the MatLaw library.

```cpp
numsim::codegen::matlaw::material_options options;
options.scope = "matrix";
auto result = numsim::codegen::matlaw::bind_material(text, options, filename);
// Report result.diagnostics, including warnings on success.
if (result.material) {
  auto const &definition = result.material->definition();
  auto const &F = definition.deformation_gradient;
  auto const &span = result.sources.at(F.id);
  auto built = result.material->lower(); // check built.diagnostics before emission
}
```

Material schema 1 represents finite-strain hyperelasticity. Consumers such
as the future forms frontend (#228) can use the typed definition directly.
The ID is the tuple (scope, group, name). Scope defaults to the law name.
Groups are `input` (F), `parameter`, `definition` and `output` (energy).
Ordered definitions retain the analyzer's scalar, tensor or tensor-to-scalar
CAS holders. The holders preserve tensor spaces and share the recipe's leaves.
IDs identify symbols, not revisions. CAS names remain local to each recipe,
so use the pointwise derivative planner below to combine bound blocks.
The generated names stay unchanged.

Source locations are separate from IDs. Text bindings give half-open byte
ranges for the kinematics token, parameter names, definitions from name
through expression, and the energy expression. Binding a parsed `law` keeps
its recorded positions. Missing expression ends have zero coordinates.
Round-trip through canonical MatLaw and reapply any caller options when
binding again. The file format has no unit or scope annotations.

Unspecified dimensions stay unknown, including all v1 parameters. Callers
may supply SI exponents for the material ports. F is dimensionless, and
energy per reference volume, P and dP/dF have pressure dimensions. The
adapter checks these declarations without guessing units from parameter
names or converting values. Incompatible dimensions and unsupported schema
versions fail binding with `incompatible-units` and `unsupported-schema`.
MatLaw file versions continue to use the reader's own version check.

### Pointwise material derivatives

Include `<numsim_codegen/physics_ir/derivatives.h>` and link
`numsim::codegen`. Pass a resolved recipe from `bound_material::lower()` or
a direct C++ recipe. For example, given the Neo-Hooke fixture's recipe:

```cpp
namespace ir = numsim::codegen::physics_ir;
ir::material_instance matrix{"matrix", recipe, {{"deformation_gradient", {"F", 3, 2}}}};
auto particle = matrix;
particle.id = "particle";
particle.parameters["p_mu"] = 8.0;
std::array bindings{matrix, particle};
std::array requests{
    ir::derivative_request{"matrix", "stress", "F", ir::derivative_kind::effective},
    ir::derivative_request{"particle", "stress", "F", ir::derivative_kind::effective}};
auto plan = ir::plan_derivatives(bindings, requests);
```

Instance IDs distinguish recipes even when their display names coincide.
Map each local input exactly once to an external name and shape (dimension,
rank, symmetric flag). Scalars use zero dimension and rank. A direction
names the input axes of a derivative block. Field variations, contractions
with trial functions and assembly belong to the consumer. Identical external
names share a CAS input across instances. Within a recipe the mapping must
be one-to-one. The planner reserves the `material_ir_` symbol prefix.

The planner runs recipe symbol and tensor-space validation and resolves the
whole request list before differentiation. Blocks preserve request order,
local input, history, method and derivative kind. Evaluate them with the
CAS leaves from `plan.inputs` and `plan.state`. State keys include instance ID
and local symbol name. Supply a history owner for stateful models, the
converged current values, committed old values and the time step when used.
Parameter overrides and recipe defaults are constants in these blocks.
Each call owns its bindings and has no shared derivative cache.

- Instantaneous partials hold all state fixed.
- Effective derivatives expand ordered post-updates and apply the implicit
  function theorem to independent scalar solves at a regular converged root,
  with committed history fixed. Rates follow the selected local
  method below. Discrete residuals and explicit update recipes bypass
  discretization. No branch selection is performed here.
- A structural zero retains its shape. An invalid request or unavailable
  derivative throws before returning a plan. Coupled local solves, cyclic
  updates and mixed rate/residual systems are unsupported. The caller must
  check convergence, branch validity and numerical nonsingularity at runtime.

The legacy `AlgorithmicTangentPass` resolves a tensor output and a registered
tensor input, excludes history variables and assigns the consistent tangent
role used by stress backends. Those checks remain specific to that API.
Mixed scalar, vector and tensor requests instead use CAS differentiation on
the registered holders without inserting stress-role outputs in the recipe.
The Mode B backend retains its own runtime gate for clamped non-root steps.

### Local time integration

For a new stateful C++ recipe, declare the continuous rate once with
`add_scalar_evolution_equation`. Choose how to advance it on each
`material_instance`. Include `<numsim_codegen/physics_ir/integration.h>`
and link `numsim::codegen`.

```cpp
namespace ir = numsim::codegen::physics_ir;
numsim::codegen::ConstitutiveModel law("Decay");
auto k = law.add_parameter("k", 1.7);
auto x = law.add_scalar_state_variable(
    "x", numsim::cas::make_expression<numsim::cas::scalar_constant>(1.0));
law.add_scalar_evolution_equation(x, -k * x.current);

ir::material_instance a{"matrix", law, {}, "point-0"};
auto b = a;
b.id = "particle";
b.integration.scheme = "forward-euler";
auto implicit_step = ir::resolve_integration(a);
auto explicit_step = ir::resolve_integration(b);
auto code = explicit_step.emit_compute_function();
```

Both kernels take `k, x_old, dt, x_out`. The caller supplies parameter values
from the snapshot, committed history and a positive time step. Compile
different bindings of the same law in separate namespaces. The local
method is independent of the global field time scheme.

| Authored equations | Resolved behavior |
| --- | --- |
| Continuous scalar rate | Backward Euler by default. The existing Newton pass solves the implicit residual. For decay the result is `x_old / (1 + k*dt)`. |
| Smooth scalar rate with `forward-euler` | Substitute committed state into the rate, advance explicitly and evaluate outputs at the new state. Decay gives `(1 - k*dt)*x_old`. No Newton loop. |
| Discrete residual or explicit update | Preserve the authored equations. Requesting an Euler scheme is an error. |
| Stateless MatLaw v1 | No history or solver. Existing target emission is unchanged. |

For multiple scalar rates, set the instance default with `scheme` and
override individual equations by state name. For example, for
`dx/dt = y`, `dy/dt = 2x` and `dz/dt = -0.7z`:

```cpp
binding.integration.scheme = "backward-euler";
binding.integration.equation_schemes["x"] = "forward-euler";
auto plan = ir::resolve_integration(binding);
// plan.scheme == "mixed"
// plan.equation_schemes contains x and y forward, z backward.
```

The compiler groups rates using the local Newton dependency rule.
A reference to another **current** state joins the two equations, even for
a one-way dependency. This rule applies transitively. Reading another
state's committed history leaves the equations independent. An override
on any group member selects the entire group. Unknown state names and
conflicting overrides within a group are errors. Equivalent selections
resolve to the same per-equation map and cache key.

All groups share the same step size. Forward Euler evaluates every rate
in a group from the same committed snapshot. Backward Euler uses the
existing scalar or coupled Newton solve, with shared solver settings.
A fully explicit plan rejects Newton settings. Effective derivatives use
the same explicit steps and independent implicit solves. A derivative
that requires a coupled implicit solve remains unavailable.

Forward Euler supports smooth scalar rates without post-updates.
Switching expressions in explicit rates are rejected.
The caller is responsible for a stable time step and valid function
domains. Set `integration.source` to an equation ID or file location for
diagnostics. Reduction and constraint choices currently support only
`none`. Radial return is a separate reduction. Existing J₂ recipes keep
their discrete residuals, active branch logic and graph solver.

Use `emit_compute_function()` for self-contained Euler kernels. Discrete
residuals and post-updates require their existing backend. Only unchanged
recipes expose `passthrough_model()`. This prevents a target that owns its
own time integration from silently replacing a selected method or solver.
For backward Euler, `integration.solver` overrides the recipe's Newton
settings (default absolute tolerance 1e-10, 50 iterations, NaN on failure).
The derivative planner uses the same resolution for effective blocks.
Instantaneous partials always use the source equations.

Persist `canonical_plan()` alongside the authored source. It includes the
resolved defaults, input mapping, instance, history owner and requirements,
per-equation methods, parameter values and solver settings. Use
`kernel_key(source_revision, target_revision)` for cache lookup, supplying
the immutable source fingerprint and target/compiler revision. The key
uses length-prefixed components and excludes diagnostic locations.
Changing the local scheme leaves the source untouched and selects a
different key. Codegen does not own a persistent kernel cache.

### Trial state, acceptance and restart

For a standalone kernel, the caller owns the committed history for each
material instance and material point. The binding's history identifier names
that storage. It does not allocate or share a buffer.

1. Read the last accepted values in `required_history` order. Pass them and a
   positive `dt` to the kernel and write all outputs to separate trial storage.
   Keep the same committed values for every iteration, retry and tangent
   perturbation of this step.
2. Invalidate the previous candidate for that point before evaluation. Discard
   a rejected trial, a thrown solve or any nonfinite result. A failed trial
   must never leave an older candidate eligible for acceptance.
3. Accept at most once. Match the instance, point, kernel key and current trial
   generation before advancing committed history. Advance the generation on
   edits and resets too, even when switching back to a previously used scheme.
   A cache key identifies code, not a particular evaluation.
4. Checkpoint accepted values, binding options, source and target revisions
   and the resolved plan identity. Reconstruct the binding, resolve it again
   and compare keys before continuing. Start without pending candidates and
   prevent reuse of trial identities from before the restart.

For an effective tangent check, rerun the entire step at both perturbed
inputs from the same committed state and time step. Compare the response
difference quotient with the planned derivative at the unperturbed solution.
Do not advance history between these evaluations. A backend with its own
commit and revert operations retains ownership of those operations.

## Examples

`examples/matlaw/` holds the three laws below. When numsim-materials is at
hand (a checkout beside numsim-codegen, or
`-DNUMSIM_CODEGEN_FETCH_MATERIALS=ON`), the test suite generates each, compiles
it and checks its tangent against differences of its stress.

Compressible Neo-Hooke solid: see [Example](#example).

Mooney-Rivlin solid with a volumetric penalty:

```
# Mooney-Rivlin solid in the isochoric invariants, with a volumetric penalty:
#   W = c10 (I1bar - 3) + c01 (I2bar - 3) + kappa/2 (J - 1)^2
matlaw 1

name       MooneyRivlin
kinematics finite_strain

parameter c10   = 0.4   min 0  doc "first Mooney-Rivlin constant"
parameter c01   = 0.1   min 0  doc "second Mooney-Rivlin constant"
parameter kappa = 50    min 0  doc "bulk modulus of the penalty"

let C     = inner_product(trans(F), [2], F, [1])
let I1    = trace(C)
let I2    = (pow(I1, 2) - dot(C))/2             # dot(C) = C:C = tr(C*C)
let J     = det(F)
let I1bar = pow(J, -2/3)*I1
let I2bar = pow(J, -4/3)*I2

energy = c10*(I1bar - 3) + c01*(I2bar - 3) + kappa/2*pow(J - 1, 2)
```

Yeoh solid with a volumetric penalty:

```
# Yeoh solid in the isochoric first invariant, with a volumetric penalty:
#   W = c1 (I1bar - 3) + c2 (I1bar - 3)^2 + c3 (I1bar - 3)^3 + kappa/2 (J - 1)^2
matlaw 1

name       Yeoh
kinematics finite_strain

parameter c1    = 0.5    min 0
parameter c2    = -0.05
parameter c3    = 0.01
parameter kappa = 100    min 0  doc "bulk modulus of the penalty"

let C     = inner_product(trans(F), [2], F, [1])
let J     = det(F)
let I1bar = pow(J, -2/3)*trace(C)

energy = c1*(I1bar - 3) + c2*pow(I1bar - 3, 2) \
       + c3*pow(I1bar - 3, 3) + kappa/2*pow(J - 1, 2)
```

## Later versions

Version 1 is deliberately small. What is planned fits the same structure
without changing the meaning of a version 1 document:

- further values of `kinematics` (small strain), each with its own input
  symbol and outputs;
- further statements, for structural tensors and internal variables, under a
  higher version number. Unknown keys are errors in version 1 so that such a
  document is refused by an old reader and not half-read;
- further functions. A function name is reserved as soon as the format has it,
  which is why a new function needs a new version;
- precedence and associativity stay as they are in every version.

Generated finite-strain materials expose `strain_energy`, a scalar `double`
property with role `strain_energy_density`. It evaluates the declared energy
expression with the same current deformation gradient and parameter bindings
used to derive first Piola stress and its tangent. Energy is per reference
volume. The language does not assign physical units: energy density and stress
units follow the user's consistent parameter and energy expression convention.

The capabilities and per-law manifest advertise `strain_energy`,
`strain_energy_role`, and `strain_energy_convention: "reference_volume"`.
Consumers must treat energy as unavailable when these fields are absent in
older kits; stress and tangent property names remain unchanged.
