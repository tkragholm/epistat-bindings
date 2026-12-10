//! The risk difference of a standardised comparison under a clustered
//! bootstrap that holds the design weights fixed and under one that
//! recomputes them in every replicate, from the same draws.
//!
//! Under standardisation a comparator in stratum `s` weighs
//! `n_E(s) / n_C(s)`, a ratio of counts estimated from the same data. Each
//! replicate draws one weight `g` per cluster and reads two differences: with
//! each row's weight times `g`, and with the stratum weights recomputed from
//! the `g`-weighted counts, an exposed row weighing `g` and a comparator
//! `g n_E(s) / n_C(s)`. The draws are those of
//! [`epistat_survival::aalen_johansen::stratum_weight_bootstrap`], and the
//! estimate that of [`crate::risk_difference`] on the whole frame.
//!
//! # Seeds
//!
//! The draw is seeded with `seed`, or with the seed of `slice` under the root
//! `seed` by the rule of [`crate::seed`]. Replicate `r` takes
//! `epistat_rng::replicate_seed` of that seed and `r`.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `time` | double | time of exit, by event or censoring, from a common origin |
//! | `event` | integer | cause of exit, 0 for censoring |
//! | `weight` | double, optional | the design weight; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of the bootstrap: a code from 0, or a label |
//! | each `stratum` column | integer, Boolean, text or factor | the strata the weights were built on |
//!
//! # The result
//!
//! One row per age, in the order given: `age`, `estimate`, `horizon`, then
//! `fixed_lower`, `fixed_upper` and `fixed_se` with the weights fixed, and
//! `recomputed_lower`, `recomputed_upper` and `recomputed_se` with them
//! recomputed, and `replicates`. With `draws` the replicates' differences
//! follow in `fixed_draws` and `recomputed_draws`.
//!
//! - `estimate` and `horizon` are those of the risk difference call: null
//!   past the horizon, and at every age when no row has the cause.
//! - An age's interval and standard deviation read the replicates in which
//!   both differences are defined, and `replicates` counts them.
//! - The bounds are the percentile interval, type 7 of Hyndman and Fan, at
//!   `level`, and the standard deviation divides by the replicates less one.
//!   Both are null where the estimate is, and the bounds with fewer than
//!   three replicates.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch};
use epistat_core::{Bootstrap, CaseWeights, Level, Seed};
use epistat_stats::moments::{Divisor, mean_sd};
use epistat_survival::aalen_johansen::{CellRiskDifference, Draw};
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aalen_johansen::{
    BootstrapOptions, RowWindows, StratumWeightOptions, cell_risk_differences,
    stratum_weight_bootstrap,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The decimals each term of the stratum counts is rounded to before the
/// terms are added exactly.
pub const PLACES: u32 = 15;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The ages at which the difference is read.
    pub ages: Vec<f64>,
    /// The cause whose incidence is compared.
    #[serde(default = "crate::estimator::default_cause")]
    pub cause: u32,
    /// Bootstrap replicates.
    pub replicates: u32,
    /// The root seed of the draw: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the interval, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seed the draw takes.
    pub slice: Option<String>,
    /// The columns of the strata the weights were built on.
    pub stratum: Vec<String>,
    /// The decimals of the terms of the stratum counts, at most 22.
    #[serde(default = "places")]
    pub places: u32,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
}

const fn places() -> u32 {
    PLACES
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no age, an age that is not finite, cause 0, no
    /// stratum column, a level outside (0, 1).
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        if params.ages.is_empty() {
            return Err(Error::input("parameter ages: names no age"));
        }
        if let Some(age) = params.ages.iter().find(|a| !a.is_finite()) {
            return Err(Error::input(format!("parameter ages: {age} is not finite")));
        }
        if params.cause == 0 {
            return Err(Error::input("parameter cause: 0 is censoring, not a cause"));
        }
        if params.stratum.is_empty() {
            return Err(Error::input("parameter stratum: names no column"));
        }
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        Ok(params)
    }
}

/// The risk difference of the whole frame at each age, with its horizon.
fn point(data: &SurvData<'_>, exposed: &[bool], params: &Params) -> Result<CellRiskDifference> {
    let n = u32::try_from(data.n_rows())
        .map_err(|_| Error::input("the frame has more rows than 2^32 - 1"))?;
    let whole = RowWindows::new((0..n).collect(), vec![0, n], data.n_rows(), "frame")?;
    Ok(cell_risk_differences(
        data,
        exposed,
        &whole,
        Bootstrap::new(0, Seed(params.seed)),
        &params.ages,
        params.cause,
        &BootstrapOptions::new(Draw::Shared),
    )?
    .pop()
    .expect("one window gives one cell"))
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], an arm with no
/// row, and data the estimators refuse: a negative event code, a time or
/// weight that is not finite, a negative weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let time = frame::f64s(batch, "time")?;
    let event = frame::i32s(batch, "event")?;
    let weight = match batch.column_by_name("weight") {
        Some(_) => Some(frame::f64s(batch, "weight")?),
        None => None,
    };
    let exposed = frame::bools(batch, "exposed")?;
    let family = frame::clusters(batch, "family")?;
    let stratum = frame::strata(batch, &params.stratum)?;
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
            .weights(CaseWeights::new(weight)?);
    }
    let data = builder.build()?;

    let point = point(&data, &exposed, params)?;

    let seed = match &params.slice {
        Some(slice) => slice_seed(params.seed, slice, 0),
        None => params.seed,
    };
    let replicates = params.replicates as usize;
    let drawn = stratum_weight_bootstrap(
        &data,
        &exposed,
        &stratum,
        &params.ages,
        params.cause,
        Bootstrap::new(replicates, Seed(seed)),
        &StratumWeightOptions::new(params.places),
    )?;

    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let ages = params.ages.len();
    let mut out = Out::default();
    for (a, &age) in params.ages.iter().enumerate() {
        let (fixed, recomputed): (Vec<f64>, Vec<f64>) = (0..replicates)
            .filter_map(|r| {
                let i = r * ages + a;
                Some((drawn.fixed()[i]?, drawn.recomputed()[i]?))
            })
            .unzip();
        let estimate = point.estimates()[a];
        out.age.push(age);
        out.estimate.push(estimate);
        out.horizon.push(point.horizon());
        out.replicates
            .push(i64::try_from(fixed.len()).unwrap_or(i64::MAX));
        for (values, bounds, se) in [
            (&fixed, &mut out.fixed, &mut out.fixed_se),
            (&recomputed, &mut out.recomputed, &mut out.recomputed_se),
        ] {
            let defined = estimate.is_some();
            bounds.push(if defined {
                interval(values, level)
            } else {
                (None, None)
            });
            se.push(
                defined
                    .then(|| mean_sd(values, Divisor::NMinusOne).map(|(_, sd)| sd))
                    .flatten(),
            );
        }
        out.fixed_draws.push(fixed);
        out.recomputed_draws.push(recomputed);
    }
    Ok(out.finish(params.draws))
}

#[derive(Default)]
struct Out {
    age: Vec<f64>,
    estimate: Vec<Option<f64>>,
    horizon: Vec<Option<f64>>,
    fixed: Vec<(Option<f64>, Option<f64>)>,
    fixed_se: Vec<Option<f64>>,
    recomputed: Vec<(Option<f64>, Option<f64>)>,
    recomputed_se: Vec<Option<f64>>,
    replicates: Vec<i64>,
    fixed_draws: Vec<Vec<f64>>,
    recomputed_draws: Vec<Vec<f64>>,
}

impl Out {
    fn finish(self, with_draws: bool) -> RecordBatch {
        let split = |bounds: &[(Option<f64>, Option<f64>)]| {
            (
                frame::optional_f64s(bounds.iter().map(|b| b.0).collect()),
                frame::optional_f64s(bounds.iter().map(|b| b.1).collect()),
            )
        };
        let (fixed_lower, fixed_upper) = split(&self.fixed);
        let (recomputed_lower, recomputed_upper) = split(&self.recomputed);
        let mut columns: Vec<(&str, ArrayRef)> = vec![
            ("age", Arc::new(Float64Array::from(self.age))),
            ("estimate", frame::optional_f64s(self.estimate)),
            ("horizon", frame::optional_f64s(self.horizon)),
            ("fixed_lower", fixed_lower),
            ("fixed_upper", fixed_upper),
            ("fixed_se", frame::optional_f64s(self.fixed_se)),
            ("recomputed_lower", recomputed_lower),
            ("recomputed_upper", recomputed_upper),
            ("recomputed_se", frame::optional_f64s(self.recomputed_se)),
            ("replicates", Arc::new(Int64Array::from(self.replicates))),
        ];
        if with_draws {
            for (name, lists) in [
                ("fixed_draws", &self.fixed_draws),
                ("recomputed_draws", &self.recomputed_draws),
            ] {
                let mut draws = ListBuilder::new(Float64Builder::new());
                for values in lists {
                    draws.values().append_slice(values);
                    draws.append(true);
                }
                columns.push((name, Arc::new(draws.finish())));
            }
        }
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The estimator `weights_recomputed`.
pub struct WeightsRecomputed;

impl Estimator for WeightsRecomputed {
    const KIND: &'static str = "weights_recomputed";
    const SUMMARY: &'static str = "The risk difference under the standardised design, with intervals from the bootstrap with fixed weights and with weights recomputed in each replicate.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("time", Type::Double),
            Column::required("event", Type::Integer),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::required("<stratum>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("age", Type::Double),
        Column::required("estimate", Type::Double),
        Column::required("horizon", Type::Double),
        Column::required("fixed_lower", Type::Double),
        Column::required("fixed_upper", Type::Double),
        Column::required("fixed_se", Type::Double),
        Column::required("recomputed_lower", Type::Double),
        Column::required("recomputed_upper", Type::Double),
        Column::required("recomputed_se", Type::Double),
        Column::required("replicates", Type::Integer),
        Column::optional("fixed_draws", Type::Doubles),
        Column::optional("recomputed_draws", Type::Doubles),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
