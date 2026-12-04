//! E-values of risk ratios: the smallest strength of association, on the
//! risk ratio scale, that an unmeasured confounder would need with both the
//! exposure and the outcome to move a ratio, or the limit of its interval
//! nearer one, to one.
//!
//! The E-value of a ratio is that of
//! [`epistat_epi::evalue::evalues`] for a risk ratio and the null of one:
//! `RR + sqrt(RR (RR - 1))` for a ratio of one or more, and the same of
//! `1 / RR` below one. The E-value of the interval is 1 when the interval
//! holds one, and otherwise that of the limit nearer one. A percentile
//! interval of bootstrap draws need not hold its own estimate, which
//! `evalues` refuses, so each limit is passed to it on its own.
//!
//! With the arms' incidences, `exposed` and `comparator`, a row also gives
//! the ratio of their complements, `(1 - exposed) / (1 - comparator)`, the
//! risk ratio of not having the outcome, and its E-value. For a common
//! outcome the two ratios describe the same contrast with very different
//! E-values.
//!
//! # The frame
//!
//! The result of a [`crate::risk_ratio`] call, or any frame with its columns:
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `ratio` | double | the risk ratio, exposed over comparator |
//! | `ratio_lower`, `ratio_upper` | double | the limits of its interval |
//! | `exposed`, `comparator` | double, optional | each arm's incidence |
//! | `age` | double, with `ages` | the age of the row |
//! | `axis`, `level` | any, optional | the cell of the row, passed on |
//!
//! A null in these columns is an estimate that is undefined, as a risk ratio
//! call writes it, and gives a null E-value.
//!
//! # The result
//!
//! One row per row of the frame, or per row at one of `ages` when given, in
//! the frame's order: `axis` and `level` when the frame has them, `age` when
//! it has it, `ratio`, `ratio_lower`, `ratio_upper`, `e_value`,
//! `e_value_limit` (of the limit nearer one), and with `exposed` and
//! `comparator` also `complement_ratio` and `e_value_complement`.
//!
//! - `e_value` is null where the ratio is null or not positive.
//! - `e_value_limit` is null where a limit is null, or the limit nearer one
//!   is not positive.
//! - `complement_ratio` is null where an incidence is null or the
//!   comparator's is one or more.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch, UInt32Array};
use epistat_core::{Estimate, Scale};
use epistat_epi::evalue::{EffectMeasure, evalues};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The ages whose rows are kept; every row when empty.
    #[serde(default)]
    pub ages: Vec<f64>,
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown key, and an age that is not
    /// finite.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        if let Some(age) = params.ages.iter().find(|a| !a.is_finite()) {
            return Err(Error::input(format!("parameter ages: {age} is not finite")));
        }
        Ok(params)
    }
}

/// The E-value of risk ratio `ratio` for the null, `None` where it is not
/// finite and positive.
#[must_use]
pub fn e_value(ratio: f64) -> Option<f64> {
    let estimate = Estimate::point(ratio).with_scale(Scale::Log);
    evalues(&estimate, EffectMeasure::RiskRatio, 1.0)
        .ok()
        .map(|e| e.estimate)
}

/// The E-value of the interval from `lower` to `upper`: 1 when it holds one,
/// and otherwise the E-value of the limit nearer one.
#[must_use]
pub fn e_value_limit(lower: f64, upper: f64) -> Option<f64> {
    if !(lower.is_finite() && upper.is_finite()) {
        return None;
    }
    if lower <= 1.0 && 1.0 <= upper {
        return Some(1.0);
    }
    e_value(if lower > 1.0 { lower } else { upper })
}

/// The ratio of the complements of two incidences, `None` unless the
/// comparator's is below one.
#[must_use]
pub fn complement_ratio(exposed: f64, comparator: f64) -> Option<f64> {
    (comparator < 1.0).then(|| (1.0 - exposed) / (1.0 - comparator))
}

/// A column of doubles where a null is an undefined estimate.
fn estimates(batch: &RecordBatch, name: &str) -> Result<Vec<Option<f64>>> {
    frame::observed_f64s(batch, name)
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a column of the wrong type, and `ages` without an `age` column.
///
/// # Panics
///
/// Never: the rows of a frame are numbered by `u32`.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let ratio = estimates(batch, "ratio")?;
    let lower = estimates(batch, "ratio_lower")?;
    let upper = estimates(batch, "ratio_upper")?;
    let arms = match (
        batch.column_by_name("exposed"),
        batch.column_by_name("comparator"),
    ) {
        (Some(_), Some(_)) => Some((
            estimates(batch, "exposed")?,
            estimates(batch, "comparator")?,
        )),
        _ => None,
    };
    let age = match batch.column_by_name("age") {
        Some(_) => Some(frame::f64s(batch, "age")?.into_owned()),
        None if params.ages.is_empty() => None,
        None => {
            return Err(Error::input(
                "parameter ages: the frame has no column age to read them in",
            ));
        }
    };
    let keep: Vec<usize> = (0..batch.num_rows())
        .filter(|&r| {
            params.ages.is_empty()
                || age
                    .as_ref()
                    .is_some_and(|age| params.ages.contains(&age[r]))
        })
        .collect();
    let pick =
        |values: &[Option<f64>]| -> Vec<Option<f64>> { keep.iter().map(|&r| values[r]).collect() };
    let mut columns: Vec<(&str, ArrayRef)> = Vec::new();
    let indices = UInt32Array::from(
        keep.iter()
            .map(|&r| u32::try_from(r).expect("rows of a frame fit in u32"))
            .collect::<Vec<_>>(),
    );
    for name in ["axis", "level"] {
        if let Some(column) = batch.column_by_name(name) {
            let taken = arrow_select::take::take(column.as_ref(), &indices, None)
                .map_err(|error| Error::input(format!("column {name}: {error}")))?;
            columns.push((name, taken));
        }
    }
    if let Some(age) = &age {
        columns.push((
            "age",
            Arc::new(Float64Array::from(
                keep.iter().map(|&r| age[r]).collect::<Vec<_>>(),
            )),
        ));
    }
    let (ratio, lower, upper) = (pick(&ratio), pick(&lower), pick(&upper));
    let e = ratio.iter().map(|r| r.and_then(e_value)).collect();
    let limit = lower
        .iter()
        .zip(&upper)
        .map(|(l, u)| l.zip(*u).and_then(|(l, u)| e_value_limit(l, u)))
        .collect();
    columns.push(("ratio", frame::optional_f64s(ratio)));
    columns.push(("ratio_lower", frame::optional_f64s(lower)));
    columns.push(("ratio_upper", frame::optional_f64s(upper)));
    columns.push(("e_value", frame::optional_f64s(e)));
    columns.push(("e_value_limit", frame::optional_f64s(limit)));
    if let Some((exposed, comparator)) = arms {
        let complement: Vec<Option<f64>> = pick(&exposed)
            .into_iter()
            .zip(pick(&comparator))
            .map(|(e, c)| e.zip(c).and_then(|(e, c)| complement_ratio(e, c)))
            .collect();
        let e_complement = complement.iter().map(|r| r.and_then(e_value)).collect();
        columns.push(("complement_ratio", frame::optional_f64s(complement)));
        columns.push(("e_value_complement", frame::optional_f64s(e_complement)));
    }
    if columns.is_empty() {
        return Err(Error::input("the frame has no column to read"));
    }
    Ok(RecordBatch::try_from_iter(columns).expect("columns of one length"))
}

/// The estimator `e_value`.
pub struct EValue;

impl Estimator for EValue {
    const KIND: &'static str = "e_value";
    const SUMMARY: &'static str = "E-values of risk ratios and of the limits of their intervals.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per risk ratio, as a risk_ratio call returns them",
        columns: &[
            Column::required("ratio", Type::Double),
            Column::required("ratio_lower", Type::Double),
            Column::required("ratio_upper", Type::Double),
            Column::optional("exposed", Type::Double),
            Column::optional("comparator", Type::Double),
            Column::optional("age", Type::Double),
            Column::optional("axis", Type::Any),
            Column::optional("level", Type::Any),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::optional("axis", Type::Any),
        Column::optional("level", Type::Any),
        Column::optional("age", Type::Double),
        Column::required("ratio", Type::Double),
        Column::required("ratio_lower", Type::Double),
        Column::required("ratio_upper", Type::Double),
        Column::required("e_value", Type::Double),
        Column::required("e_value_limit", Type::Double),
        Column::optional("complement_ratio", Type::Double),
        Column::optional("e_value_complement", Type::Double),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
