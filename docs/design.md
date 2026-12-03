# Design

epistat-bindings puts the epistat crates behind one Python package and one R
package that make the same calls through the same Rust code. A study declares
its design in a specification file, and the packages read it and pass it on.

## Layout

| path | what |
| --- | --- |
| `crates/epistat-bindings` | the core: the specification reader, the reading of typed columns from Arrow, the crossing through the C data interface, and the coarse calls |
| `python` | the PyO3 crate and the Python package `epistat`, built with maturin, with no runtime dependency |
| `r/epistat` | the R package `epistat`, with its extendr crate in `src/rust` |
| `compare` | the check that Python and R give the same bits on the same frames |

The core holds everything that decides a number or a message. The PyO3 and
extendr crates only move pointers and strings, and raise the core's errors in
their language. Each exports the same two functions: one that reads a
specification and one that runs a call.

Considered and rejected: separate bindings per language over the method
crates, which is what the R prototype was and what would put the adaptation
code in two places; and frames inside epistat-register, which keeps its rule
of plain slices.

## Coarse calls

A call is named by the estimand `kind` of the specification, takes a whole
frame and a table of parameters, and returns one frame. `estimate(kind,
frame, params)` is the one entry point, and a new estimator is a new kind in
the core, not a new exported function. The typed functions of each package,
such as `risk_difference`, are a few lines that build the parameters.

The parameters cross as TOML text. Python and R each write it from their own
values, and the core reads it once, with the same checks and messages for
both. Numbers are written so that they read back as the same double: Python's
shortest round-trip form and R's 17 significant digits.

Considered and rejected: one exported function per estimator, whose count
grows with the methods; and parameters converted from R lists and Python
dicts by serde adapters in each crate, which would be two conversions that
can differ, for example on whether an R vector of length one is a value or an
array.

## How a frame crosses

Arrow is the interface on both sides, and neither package depends on a frame
library. A frame enters through the Arrow C data interface: in Python, any
object of the Arrow PyCapsule interface, with `__arrow_c_stream__` or, for a
single batch, `__arrow_c_array__`, which Polars, pyarrow, pandas and DuckDB
objects all have; in R, a data frame or any object `nanoarrow` turns into a
stream. The core takes over the buffers without copying. A column of the type
the estimator reads is borrowed. A column of another type is converted only
when every value converts exactly, such as whole numbers held as doubles in R
or 64-bit integers in Polars. A stream of several batches is joined into one,
which copies.

The result leaves the same way. Python receives an `ArrowFrame`, an object of
the same PyCapsule interface that the caller hands to the library it uses,
`polars.DataFrame(result)` or `pyarrow.table(result)`; each import shares the
result's buffers. R receives a data frame, converted by `nanoarrow` from the
result stream. The Python package has no runtime dependency; the R package
imports `nanoarrow` and `jsonlite`, both small and without system libraries.

The import and export are the only unsafe code, in one module of the core.

Considered and rejected:

- Polars as the Python interface, taking and returning Polars frames. It ties
  every caller to one library and its release cycle, and R has no Polars.
- pyarrow as a hard dependency. It is a large wheel, and the PyCapsule
  interface gives the same zero-copy exchange without it.
- `pyo3-arrow` and `arrow-extendr`, which provide the capsule handling but pin
  their own Arrow and binding versions, for about 100 lines written here.
- The R `arrow` package instead of `nanoarrow`. It needs the Arrow C++
  library, which `nanoarrow` does not.

## Errors and missing values

An error has a kind and a message. The kinds are a specification that is not
valid, input that a call refuses, and something not done yet. Python raises
`SpecError`, `InputError` or `UnsupportedError`. R raises a condition of class
`epistat_spec_error`, `epistat_input_error` or `epistat_unsupported_error`,
each also `epistat_error`. A specification error starts with the dotted path
of its key, and an input error names the column and, for a value, the row.

Missing input is refused, not dropped or filled. A null in a column read by a
call is an error naming the column and its first null row. A value that is
undefined in the result, such as a risk difference past the last time both
arms are observed, is null in Arrow, which is `None` in the Python libraries and `NA` in R.
NaN is never used to mean undefined.

## The specification

The schema ships with this repository, and each study's instance lives with
the study. The reader parses TOML into typed values, refuses unknown keys and
values outside a closed vocabulary, checks the references between tables,
and checks each arm by applying its changes and reading the result as a
specification of its own. Outcome builders and estimand kinds each take their
own options and refuse others.

`[spec] version` is `"MAJOR"` or `"MAJOR.MINOR"`. A minor version adds keys
and a major version may remove or change them. A reader reads one major
version up to the minor version it knows, and refuses a later minor version
rather than ignoring keys it does not know, and refuses a key in a file that
declares a minor version older than the key. Version 0.1 added two keys.
`headline = true` on an estimand declares it a headline estimand, which an
arm's `estimands = "headline"` runs. `[builders.<group>.<name>]` sets a
builder's options for the whole study, and an outcome's own option overrides
it for that outcome, so a rule the study applies everywhere is written once
and an arm can change it with one key. The schema is the Rust types;
a JSON Schema for editors can be generated from them when someone needs one.

## Python and R identical

Both packages hand the same Arrow columns and the same parameter text to the
same function of the core, so they run the same arithmetic. `compare/` checks
this on generated register-shaped frames of up to 100,000 rows: every column
of every result, the bootstrap draws included, must be equal bit for bit, with
inputs and results passed as Arrow IPC streams so that no number goes through
text. The packages' own tests cover each language's conversions, such as R
factors keeping their level order and doubles holding whole numbers.

Both builds use the stable toolchain the epistat crates require, and Rust
does not fuse multiplications and additions on its own, so the optimisation
settings of the two builds do not move a number.
