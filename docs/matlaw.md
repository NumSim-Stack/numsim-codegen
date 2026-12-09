# Material-law documents (`.matlaw`), format version 1

A material-law document states a hyperelastic law as text: its
strain-energy density as a function of the deformation gradient. This document
describes the format as far as the reader of this version reads it: the
statements of a document; parameters and the expressions themselves follow. A
law cannot name files, environment variables or code.

- [Example](#example)
- [Document structure](#document-structure)
- [Diagnostics](#diagnostics)
- [The library](#the-library)
- [Later versions](#later-versions)

## Example

```
# Compressible Neo-Hooke solid with mu = 4, lambda = 7.5:
#   W = mu/2 (I1 - 3) - mu ln J + lambda/2 (ln J)^2
matlaw 1

name       NeoHooke
kinematics finite_strain

let C  = inner_product(trans(F), [2], F, [1])   # right Cauchy-Green tensor
let I1 = trace(C)
let J  = det(F)

energy = 2*(I1 - 3) - 4*log(J) + 3.75*pow(log(J), 2)
```

## Document structure

A document is printable ASCII text (bytes 0x20 to 0x7E, tab, line feed, an
optional carriage return before a line feed, an optional UTF-8 byte-order mark
at the start). A `#` starts a comment that runs to the end of the line; a
comment may hold any bytes. A line that ends in `\` (before its comment, if
any) continues on the next line; the break counts as one space. Blank lines
are ignored.

Each remaining line, with its continuations, is one statement. The statements
come in this order:

```
document   = version name-and-kinematics { definition } energy
version    = "matlaw" integer                  ; first statement, "matlaw 1"
name       = "name" identifier                 ; once
kinematics = "kinematics" identifier           ; once; "finite_strain"
definition = "let" identifier "=" expression
energy     = "energy" "=" expression           ; once, last statement

identifier = letter { letter | digit | "_" }
```

An expression is the rest of its statement; it is kept as text, with runs of
blanks and line breaks as one space.

`name` and `kinematics` may come in either order. A key that is not listed is
an error, as is a statement out of order. The version line decides what the
rest of the document may hold; a reader refuses a version it does not know.
The version is written without leading zeros.

### Canonical form

`write_matlaw` writes a law in one fixed form: no
comments, one statement per line, one space between the parts, a blank line
between the groups, expressions with single spaces where the source had runs of
blanks or a line break. Expressions are kept as written, numbers included. Reading the
canonical form gives the same law, and writing it again gives the same bytes.

## Diagnostics

A diagnostic has a severity (`error`), a code, the file, a 1-based line and
column (0 when it concerns the whole document) and a message. On standard
error it reads

```
law.matlaw:12:1: error: unknown key 'energi'; this reader knows name, kinematics, let and energy [unknown-key]
```

| Code | Reported when |
|---|---|
| `input-too-large` | the document is larger than 262144 bytes |
| `invalid-character` | a byte outside printable ASCII outside a comment |
| `dangling-continuation` | the last line ends in `\` |
| `missing-version` | the first statement is not `matlaw` |
| `malformed-version` | the version is not an integer, or has a leading zero |
| `unsupported-version` | the version is not 1 |
| `unknown-key` | a statement starts with a key the version does not have |
| `malformed-statement` | a statement does not have its form (missing `=`, a name that is not an identifier, ...) |
| `duplicate-statement` | `matlaw`, `name`, `kinematics` or `energy` given twice |
| `statement-order` | a statement out of order, or after `energy` |
| `missing-statement` | no `name`, `kinematics` or `energy` |
| `empty-expression` | `let` or `energy` without expression |
| `too-many-definitions` | more than 256 definitions |

## The library

The front-end is the library `numsim::codegen_matlaw`, built with
`NUMSIM_CODEGEN_BUILD_MATLAW`. The option is on when numsim-codegen is the
top-level project and off when it is part of another build.

```cpp

namespace numsim::codegen::matlaw {
parse_result read_matlaw(std::string_view text, std::string_view filename = "<input>");   // document.h
std::string write_matlaw(law const &document);
}
```

`read_matlaw` reads the statements of a document without looking into its
expressions. `parse_result::document` is set when there is no error,
`diagnostics` holds the errors in document order. Nothing is thrown
for a mistake in a law.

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
