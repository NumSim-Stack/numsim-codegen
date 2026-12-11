# Material-law documents (`.matlaw`), format version 1

A material-law document states a hyperelastic law as text: its parameters and
its strain-energy density as a function of the deformation gradient.
This document describes the format. A law cannot name files, environment
variables or code.

- [Example](#example)
- [Document structure](#document-structure)
- [Expressions](#expressions)
- [Meaning](#meaning)
- [Limits](#limits)
- [Diagnostics](#diagnostics)
- [The library](#the-library)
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

An expression is the rest of its statement; it is kept as text, with runs of
blanks and line breaks as one space.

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

### Parameters

`parameter mu = 4 min 0 max 100 doc "shear modulus"` declares a scalar material
parameter with its default value. `min` and `max` are optional inclusive
bounds: the default must lie inside them. `doc` is an optional description of
at most 256 characters. A number is a double: one outside its range, `nan` and
`inf` are not numbers.

### Canonical form

`write_matlaw` writes a law in one fixed form: no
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
parameters are generated without a domain check: outside the domain the
material returns NaN or an infinity, it does not report an error. The reader
says so once per such function (`unguarded-domain`). `x^-2` and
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

A token is a number, a name, an operator, a bracket or a comma. A nesting
level is a bracket, a run of unary minus signs or a chain of `^`.

The token limits bound the time of reading and checking: the work of the
parser grows with the square of the length of a sum, so a document at the
limits is checked in a fraction of a second, and one beyond them is refused
without being parsed (`expression-too-long`, `law-too-large`).

## Diagnostics

A diagnostic has a severity (`error` or `warning`), a code, the file, a
1-based line and column (0 when it concerns the whole document) and a message.
On standard error it reads

```
law.matlaw:12:9: error: 'I3' is neither F, a parameter nor a definition [undefined-name]
```

A position inside an expression is the position in the document, also across
continuation lines.

| Code | Reported when |
|---|---|
| `input-too-large` | the document is larger than 262144 bytes |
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
| `division-by-zero` | a division by a constant zero or by an expression that is zero whatever `F` is; a negative power of such an expression; the inverse of a tensor that is singular whatever `F` is |
| `non-finite-constant` | a constant sub-expression that is not a finite number, as written or as numsim-cas computes it; the logarithm of an expression that is zero |
| `too-many-parameters`, `too-many-definitions` | more than 256 parameters or definitions |
| `unknown-function` | a call of a name that is not a function of the version |
| `unsupported-function` | a function that cannot be generated: `log`, `exp`, `sqrt` of a tensor, `second_invariant` |
| `unsupported-tensor` | a tensor that is not 3x3: another `identity_tensor`, a definition of another rank |
| `undefined-name` | a name that is neither `F`, a parameter nor a definition |
| `forward-reference` | a definition used before its `let`, or in its own `let` |
| `invalid-expression` | a syntax error (unbalanced brackets, a missing operand or operator, a unary `+`, an index list outside a call), wrong operand types or argument counts |
| `energy-not-scalar` | the energy is a tensor |
| `energy-independent-of-input` | the energy does not depend on `F`; not reported when the law has another error |
| `internal-error` | an unexpected failure; please report it |
| `unused-parameter` (warning) | a parameter the energy does not use |
| `unused-definition` (warning) | a definition the energy does not use |
| `unguarded-domain` (warning) | `log`, `log10`, `sqrt`, `asin`, `acos`, `acosh`, `atanh`, a non-integer power or a division by an expression of the parameters is used; the default values of the parameters are outside a domain |

## The library

The front-end is the library `numsim::codegen_matlaw`, built with
`NUMSIM_CODEGEN_BUILD_MATLAW`. The option is on when numsim-codegen is the
top-level project and off when it is part of another build; it turns
`NUMSIM_CODEGEN_BUILD_CAS_PARSER` on, which fetches PEGTL.

```cpp
#include <numsim_codegen/matlaw/matlaw.h>

namespace numsim::codegen::matlaw {
parse_result read_matlaw(std::string_view text, std::string_view filename = "<input>");   // document.h
parse_result parse_matlaw(std::string_view text, std::string_view filename = "<input>");
std::vector<diagnostic> validate(law const &document);
std::string write_matlaw(law const &document);
}
```

`read_matlaw` reads the statements of a document without looking into its
expressions; `parse_matlaw` reads and checks all of it. `parse_result::document`
is set when there is no error, `diagnostics` holds errors and warnings in
document order. `validate` checks a `law` built in code. None of them throws
for a mistake in a law; running out of memory is passed on as
`std::bad_alloc`.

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
