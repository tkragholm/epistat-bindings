# epistat-bindings

Python and R packages over the [epistat](https://github.com/tkragholm/epistat)
crates. Each estimator is one call, a whole frame in and one frame out, and
both packages make it through the same Rust code, so the same frame gives the
same numbers in Python and R. Frames cross as Arrow: the Python package takes
any object of the Arrow PyCapsule interface and depends on no frame library,
and the R package takes a data frame. The packages also read and check a study
specification, a TOML file that declares a study's design.

Each package exports the same few functions: `estimate(kind, frames,
params)` runs an estimator, `kinds()` lists them, `describe(kind)` gives an
estimator's frames, columns, parameters and result, and `read_spec` and
`plan` read a specification and list the calls it implies. `docs/design.md`
sets out the design.

## Python

```sh
cd python && maturin develop --release
```

```python
import polars as pl
import epistat

frame = pl.read_parquet("cohort.parquet")  # time, event, exposed, family
params = {"ages": [25, 30], "replicates": 500, "seed": 1, "by": ["sex"]}
result = epistat.estimate("risk_difference", frame, params)
pl.DataFrame(result)  # or pyarrow.table(result)
epistat.describe("risk_difference")["params"]  # what it takes
spec = epistat.read_spec("spec.toml")
for call in epistat.plan("spec.toml"):  # the calls the specification implies
    print(call["estimand"], call["kind"], call["params"])
```

## R

```sh
R CMD INSTALL r/epistat
```

That installs from a checkout and resolves the Rust dependencies from the
network. The package needs rustc 1.100 or newer, and on Windows the
`x86_64-pc-windows-gnu` target (`rustup target add x86_64-pc-windows-gnu`).

The CRAN source package carries the core crate and every Rust dependency, so
that it builds offline. Build it with

```sh
r/tools/build-tarball.sh   # writes r/dist/epistat_<version>.tar.gz
R CMD check --as-cran r/dist/epistat_*.tar.gz
```

The script needs network, `rsync`, `xz` and Python 3, and `--verify` also
builds the trimmed dependency sources offline before packing. A dependency
added to the core crate is picked up without further changes; the package's
`DESCRIPTION` has to name the crate's `rust-version` in `SystemRequirements`.

```r
library(epistat)
estimate("risk_difference", frame,
         list(ages = c(25, 30), replicates = 500, seed = 1, by = "sex"))
spec <- read_spec("spec.toml")
calls <- plan("spec.toml")
```

## Checks

```sh
cargo test -p epistat-bindings
pytest python/tests
Rscript -e 'testthat::test_local("r/epistat")'
python compare/python_r.py   # Python and R, bit for bit
tools/check-new-kind.sh      # a new estimator takes a module and a registry line
```

## Licence

MIT or Apache-2.0, at your option.
