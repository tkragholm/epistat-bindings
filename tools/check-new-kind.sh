#!/bin/sh
# Adds an estimator the way a new one is added, a module and a line in the
# registry, and checks that nothing else had to change: the crate's tests
# find it described, planned and run, and the packages reach it unchanged.
# Run from a clean checkout; it leaves the two changes in place.
set -eu
cd "$(dirname "$0")/.."

if [ -n "$(git status --porcelain)" ]; then
    echo "check-new-kind: the checkout has changes; run it on a clean one" >&2
    exit 1
fi

cat > crates/epistat-bindings/src/probe_mean.rs <<'EOF'
//! A probe estimator: the mean of a column, with no bootstrap.

use arrow_array::RecordBatch;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::estimator::{
    Column, Convention, Estimator, Frames, Input, LongRow, LongRows, ROWS, Type,
};
use crate::frame;

/// The parameters.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The column averaged.
    pub value: String,
}

/// The estimator `probe_mean`.
pub struct ProbeMean;

impl Estimator for ProbeMean {
    const KIND: &'static str = "probe_mean";
    const SUMMARY: &'static str = "The mean of a column.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[Column::required("<value>", Type::Double)],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("value", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("n", Type::Integer),
        Column::required("draws", Type::Doubles),
    ];
    const CONVENTION: Convention = Convention::Long;
    type Params = Params;

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        let values = frame::f64s(frames.rows()?, &params.value)?;
        if values.is_empty() {
            return Err(Error::input("no rows"));
        }
        let n = values.len();
        let mut rows = LongRows::new(&["value"], &["n"]);
        rows.push(LongRow {
            identity: vec![Some(params.value.clone())],
            estimate: Some(values.iter().sum::<f64>() / n as f64),
            counts: vec![i64::try_from(n).ok()],
            ..LongRow::default()
        });
        Ok(rows.finish())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Float64Array, RecordBatch};

    #[test]
    fn the_probe_runs_through_the_registry() {
        let batch = RecordBatch::try_from_iter([(
            "x",
            Arc::new(Float64Array::from(vec![1.0, 2.0, 6.0])) as _,
        )])
        .unwrap();
        let result = crate::call("probe_mean", &batch, "value = \"x\"").unwrap();
        assert_eq!(result.num_rows(), 1);
        assert!(crate::KINDS.contains(&"probe_mean"));
        assert_eq!(crate::describe("probe_mean").unwrap().params[0].name, "value");
    }
}
EOF

sed -i.bak 's/^    combine: \[Combine\],$/&\
    probe_mean: [ProbeMean],/' crates/epistat-bindings/src/lib.rs
rm crates/epistat-bindings/src/lib.rs.bak

changed=$(git status --porcelain | wc -l | tr -d ' ')
if [ "$changed" != 2 ]; then
    git status --porcelain
    echo "check-new-kind: adding a kind changed $changed files, not 2" >&2
    exit 1
fi
cargo test -p epistat-bindings --lib probe_mean
cargo test -p epistat-bindings --test registry
echo "check-new-kind: a new kind took a module and one line in the registry"
