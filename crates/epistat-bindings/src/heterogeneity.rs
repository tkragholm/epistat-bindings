//! Whether the exposure effect differs between two levels of one axis, on
//! the difference and the ratio scale, with a clustered bootstrap whose one
//! draw serves both levels.
//!
//! At each age the estimands are the difference of the levels' risk
//! differences, `RD_low - RD_high`, and the ratio of their risk ratios,
//! `RR_low / RR_high`, where `RD = F_E - F_C` and `RR = F_E / F_C` with each
//! arm's Aalen-Johansen cumulative incidence in the level. The cells of the
//! two levels are formed as those of [`crate::risk_difference`], with
//! `stratum` for a standardised comparison, and the arms' incidences, their
//! horizon and their draws are those of [`crate::risk_ratio`] under the
//! shared draw: one weight per cluster of the whole frame in each replicate,
//! read in both levels. The contrasts of a replicate are formed from that
//! replicate's four incidences with
//! [`epistat_inference::bootstrap::Replicated`], so the levels and the two
//! scales share their draws.
//!
//! # Seeds
//!
//! The draw is seeded with `seed`, or with `slice` by the seed of the slice
//! under the root `seed` by the rule of [`crate::seed`].
//!
//! # The frame
//!
//! That of [`crate::risk_difference`], with the `axis` column and, with
//! `stratum`, the stratum columns.
//!
//! # The result
//!
//! One row per age, in the order of `ages`: `age`, then for the scale
//! `difference` the levels' risk differences `low_difference` and
//! `high_difference`, their difference `difference` with `difference_lower`,
//! `difference_upper` and `difference_p_value`, and for the scale `ratio`
//! the levels' risk ratios `low_ratio` and `high_ratio` with their
//! intervals, their ratio `ratio` with `ratio_lower`, `ratio_upper` and
//! `ratio_p_value`; then `horizon`, the smaller of the levels' horizons, and
//! `replicates`, the replicates in which both levels are drawn. With `draws`
//! the defined draws of the difference and the ratio follow in
//! `difference_draws` and `ratio_draws`.
//!
//! - A level's estimates are null past its horizon, and every estimate of the
//!   row is null where an arm of either level is.
//! - A risk ratio is undefined where the comparator's incidence is not
//!   positive, and the ratio of ratios where the high level's ratio is not.
//!   A replicate in which a ratio is undefined is left out of its draws.
//! - Each interval is the percentile interval of the defined draws, type 7
//!   of Hyndman and Fan, at `level`, null where its estimate is and with
//!   fewer than three draws.
//! - A p-value is the two-sided bootstrap p-value of
//!   [`epistat_inference::bootstrap::p_value`]: of no difference for the
//!   difference, of a ratio of one for the ratio. It is null where its
//!   estimate is.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch};
use epistat_core::Level;
use epistat_inference::bootstrap::{Replicated, p_value};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::{self, Cells, Draw, interval};
use crate::risk_ratio::{CellArms, cell_arms};

/// A scale of the comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    Difference,
    Ratio,
}

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The times at which the incidences are read, in the order wanted.
    pub ages: Vec<f64>,
    /// The cause whose incidence is estimated.
    #[serde(default = "crate::estimator::default_cause")]
    pub cause: u32,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draw: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the intervals, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seed the draw takes.
    pub slice: Option<String>,
    /// The axis, a column of the frame.
    pub axis: String,
    /// The level whose effect comes first in each comparison.
    pub low: String,
    /// The level it is compared with.
    pub high: String,
    /// The scales of the comparison; both when absent.
    #[serde(default = "both")]
    pub scales: Vec<Scale>,
    /// The strata of a standardised comparison.
    #[serde(default)]
    pub stratum: Vec<String>,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
}

fn both() -> Vec<Scale> {
    vec![Scale::Difference, Scale::Ratio]
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no age, an age that is not finite, a cause of 0, a
    /// level outside (0, 1), the same level twice, and no scale or one
    /// named twice.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        params.arm_params()?;
        if params.low == params.high {
            return Err(Error::input(format!(
                "parameter high: \"{}\" is also the low level",
                params.high
            )));
        }
        if params.scales.is_empty() {
            return Err(Error::input("parameter scales: names no scale"));
        }
        if params.scales.len() == 2 && params.scales[0] == params.scales[1] {
            return Err(Error::input("parameter scales: a scale is named twice"));
        }
        Ok(params)
    }

    /// The parameters of the arms' incidences, as the risk ratio reads them.
    fn arm_params(&self) -> Result<risk_difference::Params> {
        let text = toml::Table::from_iter([
            (
                "ages".to_owned(),
                toml::Value::Array(self.ages.iter().map(|&a| a.into()).collect()),
            ),
            ("cause".to_owned(), i64::from(self.cause).into()),
            ("replicates".to_owned(), i64::from(self.replicates).into()),
            ("seed".to_owned(), self.seed.to_string().into()),
            ("level".to_owned(), self.level.into()),
            (
                "by".to_owned(),
                toml::Value::Array(vec![self.axis.clone().into()]),
            ),
            ("overall".to_owned(), false.into()),
            ("draw".to_owned(), "shared".into()),
        ]);
        let mut params = risk_difference::Params::from_toml(&text.to_string())?;
        params.slice.clone_from(&self.slice);
        params.stratum.clone_from(&self.stratum);
        Ok(params)
    }
}

/// The cells of the low and the high level, in that order. A level the frame
/// does not have is an empty cell.
fn two_levels(batch: &RecordBatch, params: &Params) -> Result<Cells> {
    let all = risk_difference::cells(
        batch,
        std::slice::from_ref(&params.axis),
        false,
        &params.stratum,
    )?;
    let mut out = Cells {
        axis: Vec::new(),
        level: Vec::new(),
        rows: Vec::new(),
        offsets: vec![0],
    };
    for wanted in [&params.low, &params.high] {
        if let Some(c) = all.level.iter().position(|level| level == wanted) {
            out.rows
                .extend_from_slice(&all.rows[all.offsets[c] as usize..all.offsets[c + 1] as usize]);
        }
        out.axis.push(params.axis.clone());
        out.level.push(wanted.clone());
        out.offsets
            .push(u32::try_from(out.rows.len()).expect("the cells are rows of the frame"));
    }
    Ok(out)
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], and data the
/// estimator refuses, as for [`crate::risk_ratio`].
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let ratio_params = params.arm_params()?;
    debug_assert_eq!(ratio_params.draw, Draw::Shared);
    let cells = two_levels(batch, params)?;
    let present = (0..2).all(|c| cells.offsets[c + 1] > cells.offsets[c]);
    let arms = if present {
        cell_arms(batch, &ratio_params, &cells)?
    } else {
        Vec::new()
    };
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    Ok(table(params, &arms, level))
}

/// A level's incidences at age `a` as estimates with their draws.
fn incidences(arms: &CellArms, a: usize) -> (Replicated, Replicated) {
    let as_draws = |values: Option<&Vec<f64>>| -> Vec<Option<f64>> {
        values.map_or_else(Vec::new, |v| v.iter().copied().map(Some).collect())
    };
    let at_age = arms.draws.get(a);
    (
        Replicated::new(arms.exposed[a], as_draws(at_age.map(|d| &d.0))),
        Replicated::new(arms.comparator[a], as_draws(at_age.map(|d| &d.1))),
    )
}

/// The point, interval and p-value of `estimate` against `null`, null where
/// its point is; and its defined draws.
fn summary(estimate: &Replicated, null: f64, level: Level) -> ([Option<f64>; 4], Option<Vec<f64>>) {
    let Some(point) = estimate.point() else {
        return ([None; 4], None);
    };
    let draws: Vec<f64> = estimate.defined().collect();
    let (low, high) = interval(&draws, level);
    ([Some(point), low, high, p_value(&draws, null)], Some(draws))
}

fn append(builder: &mut ListBuilder<Float64Builder>, draws: Option<Vec<f64>>) {
    match draws {
        Some(values) => {
            builder.values().append_slice(&values);
            builder.append(true);
        }
        None => builder.append(false),
    }
}

const DIFFERENCE: [&str; 6] = [
    "low_difference",
    "high_difference",
    "difference",
    "difference_lower",
    "difference_upper",
    "difference_p_value",
];

const RATIO: [&str; 10] = [
    "low_ratio",
    "low_ratio_lower",
    "low_ratio_upper",
    "high_ratio",
    "high_ratio_lower",
    "high_ratio_upper",
    "ratio",
    "ratio_lower",
    "ratio_upper",
    "ratio_p_value",
];

fn table(params: &Params, arms: &[CellArms], level: Level) -> RecordBatch {
    let n = params.ages.len();
    let mut difference: [Vec<Option<f64>>; 6] = Default::default();
    let mut ratio: [Vec<Option<f64>>; 10] = Default::default();
    let mut horizon = Vec::with_capacity(n);
    let mut replicates = Vec::with_capacity(n);
    let mut difference_draws = ListBuilder::new(Float64Builder::new());
    let mut ratio_draws = ListBuilder::new(Float64Builder::new());
    for a in 0..n {
        let Some([low, high]) = (!arms.is_empty()).then(|| [&arms[0], &arms[1]]) else {
            for column in difference.iter_mut().chain(ratio.iter_mut()) {
                column.push(None);
            }
            horizon.push(None);
            replicates.push(None);
            append(&mut difference_draws, None);
            append(&mut ratio_draws, None);
            continue;
        };
        horizon.push(low.horizon.zip(high.horizon).map(|(l, h)| l.min(h)));
        let (low_exposed, low_comparator) = incidences(low, a);
        let (high_exposed, high_comparator) = incidences(high, a);
        let all = [
            &low_exposed,
            &low_comparator,
            &high_exposed,
            &high_comparator,
        ];
        let defined = all.iter().all(|estimate| estimate.point().is_some());
        let pair = "the draws of one bootstrap";
        let low_gap = low_exposed.difference(&low_comparator).expect(pair);
        let high_gap = high_exposed.difference(&high_comparator).expect(pair);
        let gap = low_gap.difference(&high_gap).expect(pair);
        let low_relative = low_exposed.ratio(&low_comparator).expect(pair);
        let high_relative = high_exposed.ratio(&high_comparator).expect(pair);
        let relative = low_relative.ratio(&high_relative).expect(pair);
        let keep = |estimate: Replicated| {
            if defined {
                estimate
            } else {
                Replicated::new(None, estimate.draws().to_vec())
            }
        };
        let (gap, low_gap, high_gap) = (keep(gap), keep(low_gap), keep(high_gap));
        let (relative, low_relative, high_relative) =
            (keep(relative), keep(low_relative), keep(high_relative));
        replicates.push(
            (!low.draws.is_empty() && !high.draws.is_empty())
                .then(|| i64::try_from(gap.defined().count()).unwrap_or(i64::MAX)),
        );
        let (gap_summary, gap_draws) = summary(&gap, 0.0, level);
        for (slot, value) in difference.iter_mut().zip([
            low_gap.point(),
            high_gap.point(),
            gap_summary[0],
            gap_summary[1],
            gap_summary[2],
            gap_summary[3],
        ]) {
            slot.push(value);
        }
        let (low_summary, _) = summary(&low_relative, 1.0, level);
        let (high_summary, _) = summary(&high_relative, 1.0, level);
        let (relative_summary, relative_draws) = summary(&relative, 1.0, level);
        for (slot, value) in ratio.iter_mut().zip([
            low_summary[0],
            low_summary[1],
            low_summary[2],
            high_summary[0],
            high_summary[1],
            high_summary[2],
            relative_summary[0],
            relative_summary[1],
            relative_summary[2],
            relative_summary[3],
        ]) {
            slot.push(value);
        }
        append(&mut difference_draws, gap_draws);
        append(&mut ratio_draws, relative_draws);
    }
    let mut columns: Vec<(&str, ArrayRef)> =
        vec![("age", Arc::new(Float64Array::from(params.ages.clone())))];
    if params.scales.contains(&Scale::Difference) {
        for (name, values) in DIFFERENCE.into_iter().zip(difference) {
            columns.push((name, frame::optional_f64s(values)));
        }
    }
    if params.scales.contains(&Scale::Ratio) {
        for (name, values) in RATIO.into_iter().zip(ratio) {
            columns.push((name, frame::optional_f64s(values)));
        }
    }
    columns.push(("horizon", frame::optional_f64s(horizon)));
    columns.push(("replicates", Arc::new(Int64Array::from(replicates))));
    if params.draws {
        if params.scales.contains(&Scale::Difference) {
            columns.push(("difference_draws", Arc::new(difference_draws.finish())));
        }
        if params.scales.contains(&Scale::Ratio) {
            columns.push(("ratio_draws", Arc::new(ratio_draws.finish())));
        }
    }
    RecordBatch::try_from_iter(columns).expect("columns of one length")
}

/// The estimator `heterogeneity`.
pub struct Heterogeneity;

impl Estimator for Heterogeneity {
    const KIND: &'static str = "heterogeneity";
    const SUMMARY: &'static str = "The contrast of two levels of a subgroup axis, on the difference and ratio scales, under one draw both levels share, with bootstrap p-values.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("time", Type::Double),
            Column::required("event", Type::Integer),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::required("<axis>", Type::Level),
            Column::optional("<stratum>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("age", Type::Double),
        Column::optional("low_difference", Type::Double),
        Column::optional("high_difference", Type::Double),
        Column::optional("difference", Type::Double),
        Column::optional("difference_lower", Type::Double),
        Column::optional("difference_upper", Type::Double),
        Column::optional("difference_p_value", Type::Double),
        Column::optional("low_ratio", Type::Double),
        Column::optional("low_ratio_lower", Type::Double),
        Column::optional("low_ratio_upper", Type::Double),
        Column::optional("high_ratio", Type::Double),
        Column::optional("high_ratio_lower", Type::Double),
        Column::optional("high_ratio_upper", Type::Double),
        Column::optional("ratio", Type::Double),
        Column::optional("ratio_lower", Type::Double),
        Column::optional("ratio_upper", Type::Double),
        Column::optional("ratio_p_value", Type::Double),
        Column::required("horizon", Type::Double),
        Column::required("replicates", Type::Integer),
        Column::optional("difference_draws", Type::Doubles),
        Column::optional("ratio_draws", Type::Doubles),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
