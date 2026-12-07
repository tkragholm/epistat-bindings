//! Estimates per person restated as totals over a number of people, and per
//! unit of that number, such as a birth cohort.
//!
//! A risk difference of 0.02 among 5,000 people is 100 people, and over ten
//! birth cohorts 10 a year. The estimate and the limits of its interval are
//! each multiplied by the number of people and divided by the number of units.
//! Without `people` the estimate is taken to be a total already, as a call of
//! [`crate::totals`] gives it. Both numbers are held fixed, and a positive
//! factor keeps the order of the draws, so the limits stay the percentiles they
//! were. The sign is the estimate's. The totals restate the contrast and
//! attribute nothing to the exposure beyond it.
//!
//! # The frame
//!
//! The result of an earlier call with a number of people joined to each row, or
//! any frame with these columns:
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `estimate`, `lower`, `upper` | double | the estimate per person and its limits; a null is undefined |
//! | the `people` column | double or integer, with `people` | the number of people of the row, not negative |
//! | the `units` column | double or integer, with `units` | the number of units those people make up, positive |
//! | each of `keep` | any | passed on, such as the age of the row or its number of events |
//!
//! # The result
//!
//! One row per row of the frame, in its order: the columns of `keep`,
//! `estimate`, `lower` and `upper` as they were, `people` and `units`, then
//! `total`, `total_lower` and `total_upper`, and `per_unit`,
//! `per_unit_lower` and `per_unit_upper`. `people` is null without the
//! parameter, and so are `units` and the numbers per unit. A value is null
//! where the number it restates is.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::descriptives::distinct;
use crate::error::{Error, Result};
use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type, read_params};
use crate::frame;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The column of the number of people each estimate is multiplied by; none
    /// for estimates that are totals.
    pub people: Option<String>,
    /// The column of the number of units, such as birth cohorts, the total is
    /// divided by.
    pub units: Option<String>,
    /// The columns passed on as they are, to name the rows and to judge them.
    #[serde(default)]
    pub keep: Vec<String>,
}

/// The columns the call itself writes.
const WRITTEN: [&str; 11] = [
    "estimate",
    "lower",
    "upper",
    "people",
    "units",
    "total",
    "total_lower",
    "total_upper",
    "per_unit",
    "per_unit_lower",
    "per_unit_upper",
];

/// The estimator `rescale`.
pub struct Rescale;

impl Estimator for Rescale {
    const KIND: &'static str = "rescale";
    const SUMMARY: &'static str = "Estimates per person restated as totals over a number of \
        people, and per unit such as a birth cohort.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per estimate",
        columns: &[
            Column::required("estimate", Type::Double),
            Column::required("lower", Type::Double),
            Column::required("upper", Type::Double),
            Column::required("<people>", Type::Number),
            Column::required("<units>", Type::Number),
            Column::required("<keep>", Type::Any),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::optional("<keep>", Type::Any),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("people", Type::Double),
        Column::required("units", Type::Double),
        Column::required("total", Type::Double),
        Column::required("total_lower", Type::Double),
        Column::required("total_upper", Type::Double),
        Column::required("per_unit", Type::Double),
        Column::required("per_unit_lower", Type::Double),
        Column::required("per_unit_upper", Type::Double),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        if params.people.is_none() && params.units.is_none() {
            return Err(Error::input(
                "parameters people and units: name at least one of the two",
            ));
        }
        distinct("keep", &params.keep)?;
        if let Some(name) = params.keep.iter().find(|n| WRITTEN.contains(&n.as_str())) {
            return Err(Error::input(format!(
                "parameter keep: {name} is a column of the result itself"
            )));
        }
        Ok(params)
    }

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}

/// The numbers of a column, each refused unless `allowed`.
fn numbers(
    batch: &RecordBatch,
    name: &str,
    allowed: fn(f64) -> bool,
    rule: &str,
) -> Result<Vec<f64>> {
    let values = frame::f64s(batch, name)?.into_owned();
    match values.iter().position(|&v| !v.is_finite() || !allowed(v)) {
        Some(row) => Err(Error::input(format!(
            "column {name}: {} in row {row} is not {rule}",
            values[row]
        ))),
        None => Ok(values),
    }
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a column of the wrong type, a number of people that is negative, null or
/// not finite, and a number of units that is not positive.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let people = match &params.people {
        Some(name) => Some(numbers(batch, name, |n| n >= 0.0, "a number of people")?),
        None => None,
    };
    let units = match &params.units {
        Some(name) => Some(numbers(batch, name, |n| n > 0.0, "positive")?),
        None => None,
    };
    let estimates = [
        ("estimate", "total", "per_unit"),
        ("lower", "total_lower", "per_unit_lower"),
        ("upper", "total_upper", "per_unit_upper"),
    ];
    let mut columns: Vec<(&str, ArrayRef)> = params
        .keep
        .iter()
        .map(|name| Ok((name.as_str(), Arc::clone(frame::column(batch, name)?))))
        .collect::<Result<_>>()?;
    let mut totals: Vec<(&str, ArrayRef)> = Vec::new();
    let mut per_unit: Vec<(&str, ArrayRef)> = Vec::new();
    for (name, total_name, unit_name) in estimates {
        let given = frame::observed_f64s(batch, name)?;
        let total: Vec<Option<f64>> = match &people {
            Some(people) => given
                .iter()
                .zip(people)
                .map(|(value, n)| value.map(|v| v * n))
                .collect(),
            None => given.clone(),
        };
        let each = match &units {
            Some(units) => total
                .iter()
                .zip(units)
                .map(|(total, n)| total.map(|t| t / n))
                .collect(),
            None => vec![None; total.len()],
        };
        columns.push((name, frame::optional_f64s(given)));
        totals.push((total_name, frame::optional_f64s(total)));
        per_unit.push((unit_name, frame::optional_f64s(each)));
    }
    for (name, values) in [("people", people), ("units", units)] {
        let values = values.map_or_else(
            || vec![None; batch.num_rows()],
            |values| values.into_iter().map(Some).collect(),
        );
        columns.push((name, frame::optional_f64s(values)));
    }
    columns.extend(totals);
    columns.extend(per_unit);
    RecordBatch::try_from_iter_with_nullable(
        columns
            .into_iter()
            .map(|(name, array)| (name, array, true)),
    )
    .map_err(|error| Error::input(error.to_string()))
}
