//! Risk differences corrected for exposure that was missed, with the error of
//! the sensitivity in the limits.
//!
//! The exposure is recorded with sensitivity `Se` and no false positives, and
//! the comparators are those not recorded as exposed, so they hold the exposed
//! that were missed and the observed difference is pulled towards zero. With
//! `p` the share recorded as exposed, the true share is `p / Se` and the true
//! difference the observed one times `(1 - p) / (1 - p / Se)`, defined while
//! `p / Se` is below 1. It is assumed that the exposed who are missed have the
//! risk of those who are found.
//!
//! # Algorithm
//!
//! `corrected` is the observed difference times the factor at one sensitivity,
//! [`epistat_epi::bias::missed_exposure`]. Its limits are the percentiles of
//! [`epistat_epi::bias::probabilistic_missed_exposure`]: each draw takes one of
//! the row's `sensitivities` with equal probability, shifts the observed
//! difference by a normal error with the standard error of the observed
//! interval, its width over twice the normal quantile of `level`, and
//! corrects the sum. A draw whose `p / Se` is 1 or more has no correction and
//! is discarded, and the limits are then conditional on a sensitivity above
//! `p`.
//!
//! Draw `r` of every row reads the same stream, so the rows of a call, and the
//! calls of an estimand, differ by what they correct and not by the draws.
//!
//! # The frame
//!
//! The result of an earlier call with a sensitivity and a prevalence joined to
//! each row, or any frame with these columns:
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `estimate`, `lower`, `upper` | double | the observed difference and the limits of its interval at `level` |
//! | `prevalence` | double | the share of the source population recorded as exposed, in `[0, 1)` |
//! | `sensitivity` | double, optional | the sensitivity of the point, in `(0, 1]`; the median of `sensitivities` without the column |
//! | `sensitivities` | list of doubles | a sample of the sensitivity, such as bootstrap replicates, each in `(0, 1]`; a null in the list is left out |
//! | each of `keep` | any | passed on, such as the age of the row |
//!
//! A null is a value that is undefined, and so is what is computed from it.
//!
//! # The result
//!
//! One row per row of the frame, in its order: the columns of `keep`,
//! `estimate`, `lower`, `upper`, `prevalence`, `sensitivity`,
//! `implied_prevalence` (`p / Se`), `inflation` (the factor), `corrected`,
//! `corrected_lower`, `corrected_upper`, `replicates` (the draws with a
//! correction) and `discarded` (those without).
//!
//! `inflation` and `corrected` are null where `implied_prevalence` is 1 or
//! more. The limits are null with fewer than three draws that have a
//! correction. `replicates` and `discarded` are 0 where nothing is drawn: in a
//! row without an observed interval, a prevalence or a sample.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use epistat_core::{Bootstrap, Estimate, Level, Probability, Seed};
use epistat_epi::bias::{
    ExposureRecord, ProbOptions, missed_exposure, probabilistic_missed_exposure,
};
use epistat_stats::dist::normal;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::descriptives::distinct;
use crate::error::{Error, Result};
use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type, read_params};
use crate::frame;

/// The fewest draws a percentile interval is read from.
const FEWEST: usize = 3;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The draws behind the limits, at least one.
    pub replicates: u32,
    /// The seed of the draws, the same for every row: an integer, or a string
    /// of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the observed intervals and of the corrected ones, such
    /// as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The columns passed on as they are, to name the rows and to judge them.
    #[serde(default)]
    pub keep: Vec<String>,
}

/// The columns the call itself writes.
const WRITTEN: [&str; 12] = [
    "estimate",
    "lower",
    "upper",
    "prevalence",
    "sensitivity",
    "implied_prevalence",
    "inflation",
    "corrected",
    "corrected_lower",
    "corrected_upper",
    "replicates",
    "discarded",
];

/// The estimator `missed_exposure`.
pub struct MissedExposure;

impl Estimator for MissedExposure {
    const KIND: &'static str = "missed_exposure";
    const SUMMARY: &'static str = "Risk differences corrected for exposure missed with an \
        estimated sensitivity, with the error of the sensitivity in the limits.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per risk difference and sensitivity",
        columns: &[
            Column::required("estimate", Type::Double),
            Column::required("lower", Type::Double),
            Column::required("upper", Type::Double),
            Column::required("prevalence", Type::Double),
            Column::optional("sensitivity", Type::Double),
            Column::required("sensitivities", Type::Doubles),
            Column::required("<keep>", Type::Any),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::optional("<keep>", Type::Any),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("prevalence", Type::Double),
        Column::required("sensitivity", Type::Double),
        Column::required("implied_prevalence", Type::Double),
        Column::required("inflation", Type::Double),
        Column::required("corrected", Type::Double),
        Column::required("corrected_lower", Type::Double),
        Column::required("corrected_upper", Type::Double),
        Column::required("replicates", Type::Integer),
        Column::required("discarded", Type::Integer),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        if params.replicates == 0 {
            return Err(Error::input(
                "parameter replicates: the limits need at least one draw",
            ));
        }
        level(&params)?;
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

fn level(params: &Params) -> Result<Level> {
    Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))
}

/// Refuses the first defined value of column `name` that is not `allowed`.
fn check(
    name: &str,
    values: &[Option<f64>],
    allowed: fn(f64) -> bool,
    domain: &str,
) -> Result<()> {
    match values.iter().position(|v| v.is_some_and(|v| !allowed(v))) {
        Some(row) => Err(Error::input(format!(
            "column {name}: {} in row {row} is not in {domain}",
            values[row].unwrap_or(f64::NAN)
        ))),
        None => Ok(()),
    }
}

/// What the call computes of one row.
#[derive(Debug, Clone, Copy, Default)]
struct Outcome {
    implied_prevalence: Option<f64>,
    inflation: Option<f64>,
    corrected: Option<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    replicates: usize,
    discarded: usize,
}

/// Corrects the difference `observed` at `sensitivity`, with limits over the
/// draws from `sample`.
fn correct(
    observed: Option<&Estimate>,
    prevalence: Option<f64>,
    sensitivity: Option<f64>,
    sample: &[f64],
    options: &ProbOptions,
) -> Result<Outcome> {
    let mut out = Outcome::default();
    let Some(prevalence) = prevalence else {
        return Ok(out);
    };
    let prevalence = Probability::new(prevalence)?;
    if let Some(sensitivity) = sensitivity {
        let point = missed_exposure(ExposureRecord {
            prevalence,
            sensitivity: Probability::new(sensitivity)?,
        })?;
        out.implied_prevalence = Some(point.implied_prevalence);
        out.inflation = point.inflation;
        out.corrected = observed.and_then(|o| point.correct(o.estimate));
    }
    let Some(observed) = observed.filter(|o| o.se.is_some() && !sample.is_empty()) else {
        return Ok(out);
    };
    match probabilistic_missed_exposure(observed, prevalence, sample, options) {
        Ok(drawn) => {
            out.replicates = drawn.simulated.n_draws_used();
            out.discarded = drawn.simulated.n_discarded();
            if let Some(total) = drawn.simulated.adjusted_total()
                && out.replicates >= FEWEST
            {
                (out.lower, out.upper) = (total.lower(), total.upper());
            }
        }
        // The sample has no sensitivity above the prevalence among its draws.
        Err(epistat_epi::Error::NoValidDraws { discarded }) => out.discarded = discarded,
        Err(error) => return Err(error.into()),
    }
    Ok(out)
}

/// The median of `sample`, between the middle two of an even number.
fn median(sample: &[f64]) -> Option<f64> {
    let mut sorted = sample.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    epistat_stats::quantile::type7(&sorted, 0.5)
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a column of the wrong type, limits in the wrong order, a prevalence
/// outside `[0, 1)` and a sensitivity outside `(0, 1]`.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let level = level(params)?;
    let estimate = frame::observed_f64s(batch, "estimate")?;
    let lower = frame::observed_f64s(batch, "lower")?;
    let upper = frame::observed_f64s(batch, "upper")?;
    let prevalence = frame::observed_f64s(batch, "prevalence")?;
    check("prevalence", &prevalence, |p| (0.0..1.0).contains(&p), "[0, 1)")?;
    let in_range = |se: f64| se > 0.0 && se <= 1.0;
    let sensitivity = match batch.column_by_name("sensitivity") {
        Some(_) => {
            let values = frame::observed_f64s(batch, "sensitivity")?;
            check("sensitivity", &values, in_range, "(0, 1]")?;
            Some(values)
        }
        None => None,
    };
    let samples: Vec<Vec<f64>> = frame::double_lists(batch, "sensitivities")?
        .into_iter()
        .map(|sample| sample.into_iter().flatten().flatten().collect())
        .collect();
    if let Some((row, value)) = samples
        .iter()
        .enumerate()
        .find_map(|(row, s)| s.iter().find(|&&se| !in_range(se)).map(|&se| (row, se)))
    {
        return Err(Error::input(format!(
            "column sensitivities: {value} in row {row} is not in (0, 1]"
        )));
    }
    let sensitivity =
        sensitivity.unwrap_or_else(|| samples.iter().map(|sample| median(sample)).collect());
    let options = ProbOptions::new(Bootstrap::new(
        params.replicates as usize,
        Seed(params.seed),
    ))
    .random_error(true)
    .level(level);
    let width = 2.0 * normal::quantile(level.upper_probability());
    let mut rows = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let se = lower[row].zip(upper[row]).map(|(l, u)| (u - l) / width);
        if se.is_some_and(|se| se < 0.0) {
            return Err(Error::input(format!(
                "columns lower and upper: the lower limit in row {row} is above the upper"
            )));
        }
        let observed = estimate[row].map(|value| Estimate::point(value).with_se(se));
        rows.push(correct(
            observed.as_ref(),
            prevalence[row],
            sensitivity[row],
            &samples[row],
            &options,
        )?);
    }

    let of = |value: fn(&Outcome) -> Option<f64>| -> ArrayRef {
        frame::optional_f64s(rows.iter().map(value).collect())
    };
    let count = |value: fn(&Outcome) -> usize| -> ArrayRef {
        Arc::new(Int64Array::from_iter(
            rows.iter().map(|row| i64::try_from(value(row)).ok()),
        ))
    };
    let mut columns: Vec<(&str, ArrayRef)> = params
        .keep
        .iter()
        .map(|name| Ok((name.as_str(), Arc::clone(frame::column(batch, name)?))))
        .collect::<Result<_>>()?;
    columns.extend([
        ("estimate", frame::optional_f64s(estimate)),
        ("lower", frame::optional_f64s(lower)),
        ("upper", frame::optional_f64s(upper)),
        ("prevalence", frame::optional_f64s(prevalence)),
        ("sensitivity", frame::optional_f64s(sensitivity)),
        ("implied_prevalence", of(|row| row.implied_prevalence)),
        ("inflation", of(|row| row.inflation)),
        ("corrected", of(|row| row.corrected)),
        ("corrected_lower", of(|row| row.lower)),
        ("corrected_upper", of(|row| row.upper)),
        ("replicates", count(|row| row.replicates)),
        ("discarded", count(|row| row.discarded)),
    ]);
    RecordBatch::try_from_iter_with_nullable(
        columns.into_iter().map(|(name, array)| (name, array, true)),
    )
    .map_err(|error| Error::input(error.to_string()))
}
