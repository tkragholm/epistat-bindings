# epistat

Epidemiological estimators from the [epistat](https://github.com/tkragholm/epistat)
Rust crates. Each estimator is one call: whole frames in and one frame out.
A frame is any object of the Arrow PyCapsule interface, such as a Polars,
pyarrow or DuckDB frame, and the package depends on no frame library. The R
package of the same name makes the same calls through the same Rust code.

```python
import polars as pl
import epistat

epistat.kinds()                       # the estimators
epistat.describe("risk_difference")   # its frames, columns, parameters and result

frame = pl.read_parquet("cohort.parquet")  # time, event, exposed, family
params = {"ages": [25, 30], "replicates": 500, "seed": 1, "by": ["sex"]}
result = pl.DataFrame(epistat.estimate("risk_difference", frame, params))
```

`read_spec` reads a study specification, a TOML file that declares a study's
design, and `plan` lists the calls it implies, each ready for `estimate`.

Source, documentation and the R package:
<https://github.com/tkragholm/epistat-bindings>. MIT or Apache-2.0, at your
option.
