//! The risk difference in cumulative incidence by the Aalen-Johansen
//! estimator, exposed minus comparator, for the whole frame and each level of
//! each subgroup axis, with a clustered bootstrap.
//!
//! The estimate and the draws are those of
//! [`epistat_survival::aalen_johansen::cell_risk_differences`] under
//! [`Draw::Shared`]: in each replicate one weight per cluster of the whole
//! frame is drawn and applied to every cell, so the draws of different cells
//! depend on each other through the clusters they share, as a contrast
//! between cells needs.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `time` | double | time of exit, by event or censoring, from a common origin |
//! | `event` | integer | cause of exit, 0 for censoring |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer | the cluster of the bootstrap, a code from 0 |
//! | each `by` column | integer, Boolean, text or factor | a subgroup axis |
//!
//! The cluster codes are used as given: the bootstrap draws one weight per
//! code, so relabelling the clusters changes the draws.
//!
//! # The result
//!
//! One row per cell and age: the whole frame first, as axis and level
//! `overall`, then each level of each `by` column in the column's order. The
//! columns are `axis`, `level`, `age`, `estimate`, `lower`, `upper`,
//! `horizon`, and `draws` when asked for.
//!
//! - `estimate` is null past the cell's horizon, and at every age when an arm
//!   of the cell has no row or no row has the cause.
//! - `horizon` is the last time both arms are observed, infinite when both
//!   arms end in an event, and null when an arm has no row.
//! - `lower` and `upper` are the percentile interval of the draws, type 7 of
//!   Hyndman and Fan, at `level`. They are null where the estimate is, and
//!   with fewer than three replicates, a minimum that keeps one or two draws
//!   from passing for an interval.
//! - `draws` holds the replicates' differences, null for a cell whose arm is
//!   empty under the bootstrap's rule.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, CaseWeights, Level, Seed};
use epistat_inference::interval::{Percentile, percentile};
use epistat_survival::SurvData;
use epistat_survival::aalen_johansen::{
    BootstrapOptions, CellRiskDifference, Draw, RowWindows, cell_risk_differences,
};
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::frame;

/// The axis and level of the cell that is the whole frame.
pub const OVERALL: &str = "overall";

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The times at which the incidence is read, in the order wanted.
    pub ages: Vec<f64>,
    /// The cause whose incidence is estimated; every other positive code is
    /// a competing event.
    pub cause: u32,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draws: an integer, or a string of digits for a
    /// seed above what a TOML integer holds.
    #[serde(deserialize_with = "seed")]
    pub seed: u64,
    /// The coverage of the interval, such as 0.95.
    pub level: f64,
    /// The subgroup axes, columns of the frame.
    #[serde(default)]
    pub by: Vec<String>,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no age, an age that is not finite, a cause of 0, a
    /// level outside (0, 1), a `by` column named twice or named `overall`.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        params.check()?;
        Ok(params)
    }

    fn check(&self) -> Result<()> {
        if self.ages.is_empty() {
            return Err(Error::input("parameter ages: names no age"));
        }
        if let Some(age) = self.ages.iter().find(|a| !a.is_finite()) {
            return Err(Error::input(format!("parameter ages: {age} is not finite")));
        }
        if self.cause == 0 {
            return Err(Error::input(
                "parameter cause: 0 is censoring; the cause is a positive code",
            ));
        }
        Level::confidence(self.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        for (i, axis) in self.by.iter().enumerate() {
            if axis == OVERALL {
                return Err(Error::input(format!(
                    "parameter by: \"{OVERALL}\" names the whole frame and cannot be a column"
                )));
            }
            if self.by[..i].contains(axis) {
                return Err(Error::input(format!(
                    "parameter by: \"{axis}\" is named twice"
                )));
            }
        }
        Ok(())
    }
}

fn seed<'de, D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<u64, D::Error> {
    struct Seed;
    impl serde::de::Visitor<'_> for Seed {
        type Value = u64;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a seed from 0 to 2^64 - 1, as an integer or a string of digits")
        }

        fn visit_i64<E: serde::de::Error>(self, value: i64) -> std::result::Result<u64, E> {
            u64::try_from(value)
                .map_err(|_| E::invalid_value(serde::de::Unexpected::Signed(value), &self))
        }

        fn visit_u64<E: serde::de::Error>(self, value: u64) -> std::result::Result<u64, E> {
            Ok(value)
        }

        fn visit_str<E: serde::de::Error>(self, value: &str) -> std::result::Result<u64, E> {
            value
                .parse()
                .map_err(|_| E::invalid_value(serde::de::Unexpected::Str(value), &self))
        }
    }
    deserializer.deserialize_any(Seed)
}

/// The cells of the call: their labels and their rows as windows.
struct Cells {
    axis: Vec<String>,
    level: Vec<String>,
    rows: Vec<u32>,
    offsets: Vec<u32>,
}

fn cells(batch: &RecordBatch, by: &[String]) -> Result<Cells> {
    let n = u32::try_from(batch.num_rows())
        .map_err(|_| Error::input("the frame has more rows than 2^32 - 1"))?;
    let mut out = Cells {
        axis: vec![OVERALL.to_owned()],
        level: vec![OVERALL.to_owned()],
        rows: (0..n).collect(),
        offsets: vec![0, n],
    };
    for axis in by {
        let levels = frame::levels(batch, axis)?;
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); levels.labels.len()];
        for (row, &code) in (0..n).zip(&levels.codes) {
            members[code as usize].push(row);
        }
        for (label, rows) in levels.labels.into_iter().zip(members) {
            out.axis.push(axis.clone());
            out.level.push(label);
            out.rows.extend(rows);
            let end = u32::try_from(out.rows.len())
                .map_err(|_| Error::input("the cells hold more rows than 2^32 - 1 together"))?;
            out.offsets.push(end);
        }
    }
    Ok(out)
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], and data that
/// [`cell_risk_differences`] refuses: a negative event code, a time or weight
/// that is not finite, a negative weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let time = frame::f64s(batch, "time")?;
    let event = frame::i32s(batch, "event")?;
    let weight = match batch.column_by_name("weight") {
        Some(_) => Some(frame::f64s(batch, "weight")?),
        None => None,
    };
    let exposed = frame::bools(batch, "exposed")?;
    let family = frame::u32s(batch, "family")?;
    let n_codes = event
        .iter()
        .filter_map(|&code| u32::try_from(code).ok())
        .max()
        .unwrap_or(0)
        .max(params.cause);
    let mut builder = SurvData::builder(&time, &event)
        .n_codes(n_codes)
        .cluster(&family);
    if let Some(weight) = &weight {
        builder = builder
            .case_weights(CaseWeights::new(weight).map_err(|e| Error::input(e.to_string()))?);
    }
    let data = builder.build()?;
    let cells = cells(batch, &params.by)?;
    let windows = RowWindows::new(cells.rows, cells.offsets, batch.num_rows(), "cell")?;
    let results = cell_risk_differences(
        &data,
        &exposed,
        &windows,
        Bootstrap::new(params.replicates as usize, Seed(params.seed)),
        &params.ages,
        params.cause,
        &BootstrapOptions::new(Draw::Shared),
    )?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    Ok(table(
        &cells.axis,
        &cells.level,
        &params.ages,
        &results,
        level,
        params.draws,
    ))
}

/// The percentile interval of `draws`, or nulls when it is undefined.
fn interval(draws: &[f64], level: Level) -> (Option<f64>, Option<f64>) {
    if draws.len() < 3 {
        return (None, None);
    }
    match percentile(&mut draws.to_vec(), level, Percentile::Type7) {
        Ok(interval) => (interval.lower, interval.upper),
        Err(_) => (None, None),
    }
}

fn table(
    cell_axes: &[String],
    cell_levels: &[String],
    points: &[f64],
    results: &[CellRiskDifference],
    level: Level,
    with_draws: bool,
) -> RecordBatch {
    let rows = results.len() * points.len();
    let mut axis = Vec::with_capacity(rows);
    let mut level_out = Vec::with_capacity(rows);
    let mut age = Vec::with_capacity(rows);
    let mut estimate = Vec::with_capacity(rows);
    let mut lower = Vec::with_capacity(rows);
    let mut upper = Vec::with_capacity(rows);
    let mut horizon = Vec::with_capacity(rows);
    let mut draws = ListBuilder::new(Float64Builder::new());
    for (cell, result) in results.iter().enumerate() {
        for (a, &at) in points.iter().enumerate() {
            axis.push(cell_axes[cell].as_str());
            level_out.push(cell_levels[cell].as_str());
            age.push(at);
            let point = result.estimates[a];
            estimate.push(point);
            horizon.push(result.horizon);
            let replicates = result.draws.get(a).map(Vec::as_slice);
            let (low, high) = match (point, replicates) {
                (Some(_), Some(values)) => interval(values, level),
                _ => (None, None),
            };
            lower.push(low);
            upper.push(high);
            if with_draws {
                match replicates {
                    Some(values) => {
                        draws.values().append_slice(values);
                        draws.append(true);
                    }
                    None => draws.append(false),
                }
            }
        }
    }
    let mut columns: Vec<(&str, ArrayRef)> = vec![
        ("axis", Arc::new(StringArray::from(axis))),
        ("level", Arc::new(StringArray::from(level_out))),
        ("age", Arc::new(Float64Array::from(age))),
        ("estimate", frame::optional_f64s(estimate)),
        ("lower", frame::optional_f64s(lower)),
        ("upper", frame::optional_f64s(upper)),
        ("horizon", frame::optional_f64s(horizon)),
    ];
    if with_draws {
        columns.push(("draws", Arc::new(draws.finish())));
    }
    RecordBatch::try_from_iter(columns).expect("columns of one length")
}
