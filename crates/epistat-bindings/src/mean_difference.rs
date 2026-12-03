//! The difference between the arms in weighted means and weighted quantiles
//! of one or more values at each of several ages, with their sum over the
//! ages, under the fractional random weight cluster bootstrap.
//!
//! A window is the rows whose `age` is one of `ages`. For each value column
//! and each window the call gives the weighted mean among the exposed minus
//! that among the comparators, and, for each of `quantiles`, the same
//! difference in weighted quantiles. With `cumulative` it also gives, per
//! value, the mean differences summed over the windows in which both arms
//! have a mean: a total per person over those ages.
//!
//! # Estimates and draws
//!
//! A mean is the weighted mean of the rows with an observed value and a
//! positive weight, each term summed in fixed point as
//! [`epistat_stats::weighted::try_mean`] does, so it does not depend on the
//! order of the rows. A quantile is the first sorted value whose cumulative
//! weight reaches the probability times the total, as
//! [`epistat_stats::quantile::weighted_quantiles`] finds it with
//! [`QuantileSearch::Tolerant`].
//!
//! The draws are those of [`epistat_inference::bootstrap::weighted`]: a
//! replicate gives each cluster an independent `Exp(1)` weight scaled so the
//! weights sum to the number of clusters, and multiplies each row's weight
//! by its cluster's. Every statistic of a call reads the same replicate
//! weights, so the draws of the ages, the statistics and the values are
//! dependent as their estimates are. The sum's estimate is the compensated
//! sum of [`epistat_stats::sum::compensated`] of the ages' estimates, and its
//! draws are the plain sums of their draws in the order of the ages. A draw is undefined where an arm of the window has no
//! positive weight; the sum's draw is undefined where any of its terms is.
//! The clusters are numbered by their codes, `0` to one less than the
//! number of clusters, and a code no row carries still takes a weight.
//!
//! # Seeds
//!
//! The base seed is `seed`, or with `slice` the seed of the slice under the
//! root `seed` by the rule of [`crate::seed`]. Replicate `r` is seeded with
//! `epistat_rng::replicate_seed(base, r)`.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | each of `values` | double, integer or Boolean | the value averaged; a null marks a value that is not observed |
//! | `age` | double or integer | the window of the row; rows at other ages are in no window |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer | the cluster of the bootstrap, a code from 0 |
//!
//! A row whose value is not observed enters no statistic of that value, and
//! its cluster still takes part in the draw.
//!
//! # The result
//!
//! For each value, in the order given, and each age at which both arms have
//! a row with an observed value: a row for the mean and one for each
//! quantile whose estimate is defined in both arms; then, with `cumulative`,
//! the sum. The columns are `value`, `statistic` (`"mean"`, `"quantile"` or
//! `"cumulative_mean"`), `probability` (of a quantile), `age` (null on the
//! sum), `n_exposed` and `n_comparator` (the rows with an observed value in
//! each arm, null on the sum), `exposed` and `comparator` (each arm's
//! statistic, null on the sum), `estimate` (exposed minus comparator),
//! `lower` and `upper` (the percentile interval, type 7 of Hyndman and Fan
//! at `level`, of the defined draws, null with fewer than three),
//! `replicates` (the defined draws) and `ages` (the ages the sum covers,
//! null on the other rows). With `draws` the defined draws follow in
//! `draws`.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use epistat_core::{CaseWeights, InputError, Level};
use epistat_inference::bootstrap::Replicated;
use epistat_inference::bootstrap::weighted::{self, ArmRows};
use epistat_rng::replicate_seed;
use epistat_stats::quantile::{QuantileSearch, WeightedRule, weighted_quantiles};
use epistat_stats::sum::compensated;
use epistat_stats::weighted::try_mean;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The value columns.
    pub values: Vec<String>,
    /// The ages, each a window.
    pub ages: Vec<f64>,
    /// The probabilities of the quantiles, each in [0, 1].
    #[serde(default)]
    pub quantiles: Vec<f64>,
    /// Whether to sum the mean differences over the ages.
    #[serde(default)]
    pub cumulative: bool,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draws: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the intervals, such as 0.95.
    pub level: f64,
    /// The slice whose seed the draws take.
    pub slice: Option<String>,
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
    /// out of its domain: no value column or one named twice, no age, an age
    /// that is not finite or is named twice, a probability outside [0, 1],
    /// a level outside (0, 1).
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        if params.values.is_empty() {
            return Err(Error::input("parameter values: names no column"));
        }
        for (i, name) in params.values.iter().enumerate() {
            if params.values[..i].contains(name) {
                return Err(Error::input(format!(
                    "parameter values: \"{name}\" is named twice"
                )));
            }
        }
        if params.ages.is_empty() {
            return Err(Error::input("parameter ages: names no age"));
        }
        for (i, age) in params.ages.iter().enumerate() {
            if !age.is_finite() {
                return Err(Error::input(format!("parameter ages: {age} is not finite")));
            }
            if params.ages[..i].contains(age) {
                return Err(Error::input(format!(
                    "parameter ages: {age} is named twice"
                )));
            }
        }
        if let Some(p) = params.quantiles.iter().find(|p| !(0.0..=1.0).contains(*p)) {
            return Err(Error::input(format!(
                "parameter quantiles: {p} is not in [0, 1]"
            )));
        }
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        Ok(params)
    }

    /// The seeds of the replicates.
    pub(crate) fn replicate_seeds(&self) -> Vec<u64> {
        let base = match &self.slice {
            Some(slice) => slice_seed(self.seed, slice, 0),
            None => self.seed,
        };
        (0..u64::from(self.replicates))
            .map(|r| replicate_seed(base, r))
            .collect()
    }
}

fn input(error: impl std::fmt::Display) -> Error {
    Error::input(error.to_string())
}

/// The weighted mean of the rows with a positive weight, `None` without one.
pub(crate) fn mean(values: &[f64], weights: Option<&[f64]>) -> Result<Option<f64>> {
    let (x, w): (Vec<f64>, Vec<f64>) = match weights {
        Some(weights) => values
            .iter()
            .zip(weights)
            .filter(|(_, w)| **w > 0.0)
            .map(|(x, w)| (*x, *w))
            .unzip(),
        None => (values.to_vec(), Vec::new()),
    };
    let weights = match weights {
        Some(_) => Some(CaseWeights::new(&w).map_err(input)?),
        None => None,
    };
    match try_mean(&x, weights) {
        Ok(value) => Ok(Some(value)),
        Err(epistat_stats::Error::Input(InputError::Empty { .. })) => Ok(None),
        Err(error) => Err(input(format!("a weighted mean: {error}"))),
    }
}

/// The value column `name`, refused where an observed value is not finite.
pub(crate) fn observed(batch: &RecordBatch, name: &str) -> Result<Vec<Option<f64>>> {
    let values = frame::observed_f64s(batch, name)?;
    if let Some(row) = values
        .iter()
        .position(|v| v.is_some_and(|v| !v.is_finite()))
    {
        return Err(Error::input(format!(
            "column {name}: row {row} is not finite"
        )));
    }
    Ok(values)
}

/// One arm's observed values and weights in a window.
#[derive(Default)]
struct Arm {
    values: Vec<f64>,
    weights: Vec<f64>,
}

impl Arm {
    fn mean(&self, weighted: bool) -> Result<Option<f64>> {
        mean(&self.values, weighted.then_some(self.weights.as_slice()))
    }

    fn quantiles(&self, probabilities: &[f64], weighted: bool) -> Result<Vec<Option<f64>>> {
        let values: Vec<Option<f64>> = self.values.iter().copied().map(Some).collect();
        let weights: Vec<Option<f64>> = self.weights.iter().copied().map(Some).collect();
        weighted_quantiles(
            &values,
            weighted.then_some(weights.as_slice()),
            probabilities,
            WeightedRule::InverseCdf(QuantileSearch::Tolerant),
        )
        .map_err(input)
    }
}

#[derive(Default)]
struct Out {
    value: Vec<String>,
    statistic: Vec<&'static str>,
    numbers: [Vec<Option<f64>>; 7],
    counts: [Vec<Option<i64>>; 4],
    draws: Option<ListBuilder<Float64Builder>>,
}

impl Out {
    #[expect(clippy::too_many_arguments, reason = "one row of the result")]
    fn push(
        &mut self,
        value: &str,
        statistic: &'static str,
        probability: Option<f64>,
        age: Option<f64>,
        arms: Option<(f64, f64, usize, usize)>,
        estimate: f64,
        draws: &[f64],
        level: Level,
        ages: Option<usize>,
    ) {
        let (low, high) = interval(draws, level);
        let count = |n: usize| i64::try_from(n).unwrap_or(i64::MAX);
        self.value.push(value.to_owned());
        self.statistic.push(statistic);
        for (slot, v) in self.numbers.iter_mut().zip([
            probability,
            age,
            arms.map(|a| a.0),
            arms.map(|a| a.1),
            Some(estimate),
            low,
            high,
        ]) {
            slot.push(v);
        }
        for (slot, v) in self.counts.iter_mut().zip([
            arms.map(|a| count(a.2)),
            arms.map(|a| count(a.3)),
            Some(count(draws.len())),
            ages.map(count),
        ]) {
            slot.push(v);
        }
        if let Some(builder) = &mut self.draws {
            builder.values().append_slice(draws);
            builder.append(true);
        }
    }

    fn finish(self) -> RecordBatch {
        let [
            probability,
            age,
            exposed,
            comparator,
            estimate,
            lower,
            upper,
        ] = self.numbers;
        let [n_exposed, n_comparator, replicates, ages] = self.counts;
        let mut columns: Vec<(&str, ArrayRef)> = vec![
            ("value", Arc::new(StringArray::from(self.value))),
            ("statistic", Arc::new(StringArray::from(self.statistic))),
            ("probability", frame::optional_f64s(probability)),
            ("age", frame::optional_f64s(age)),
            ("n_exposed", Arc::new(Int64Array::from(n_exposed))),
            ("n_comparator", Arc::new(Int64Array::from(n_comparator))),
            ("exposed", frame::optional_f64s(exposed)),
            ("comparator", frame::optional_f64s(comparator)),
            ("estimate", frame::optional_f64s(estimate)),
            ("lower", frame::optional_f64s(lower)),
            ("upper", frame::optional_f64s(upper)),
            ("replicates", Arc::new(Int64Array::from(replicates))),
            ("ages", Arc::new(Int64Array::from(ages))),
        ];
        if let Some(mut builder) = self.draws {
            columns.push(("draws", Arc::new(builder.finish())));
        }
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The columns every weighted call reads besides its values.
pub(crate) struct Rows {
    pub weight: Vec<f64>,
    pub weighted: bool,
    pub exposed: Vec<bool>,
    pub family: Vec<u32>,
}

impl Rows {
    /// Reads `weight`, `exposed` and `family` from `batch`.
    pub(crate) fn read(batch: &RecordBatch) -> Result<Self> {
        let (weight, weighted) = match batch.column_by_name("weight") {
            Some(_) => {
                let weight = frame::f64s(batch, "weight")?.into_owned();
                CaseWeights::new(&weight)
                    .map_err(|error| Error::input(format!("column weight: {error}")))?;
                (weight, true)
            }
            None => (vec![1.0; batch.num_rows()], false),
        };
        Ok(Self {
            weight,
            weighted,
            exposed: frame::bools(batch, "exposed")?,
            family: frame::u32s(batch, "family")?.into_owned(),
        })
    }

    pub(crate) fn arms(&self) -> Result<ArmRows<'_>> {
        ArmRows::new(&self.weight, &self.family, &self.exposed).map_err(input)
    }
}

/// The rows of each of `ages`, in row order.
pub(crate) fn windows(age: &[f64], ages: &[f64]) -> Result<Vec<Vec<u32>>> {
    if u32::try_from(age.len()).is_err() {
        return Err(Error::input(
            "the frame has more rows than a window can index",
        ));
    }
    #[expect(
        clippy::float_cmp,
        clippy::cast_possible_truncation,
        reason = "an age names its window exactly, and the rows fit in u32"
    )]
    let windows = ages
        .iter()
        .map(|&a| {
            (0..age.len())
                .filter(|&r| age[r] == a)
                .map(|r| r as u32)
                .collect()
        })
        .collect();
    Ok(windows)
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value or weight
/// that is not finite, and a negative weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let rows = Rows::read(batch)?;
    let age = frame::f64s(batch, "age")?;
    let values = params
        .values
        .iter()
        .map(|name| observed(batch, name))
        .collect::<Result<Vec<_>>>()?;
    let windows = windows(&age, &params.ages)?;
    let window_slices: Vec<&[u32]> = windows.iter().map(Vec::as_slice).collect();
    let filled: Vec<Vec<f64>> = values
        .iter()
        .map(|v| v.iter().map(|v| v.unwrap_or(f64::NAN)).collect())
        .collect();
    let seeds = params.replicate_seeds();
    let level = Level::confidence(params.level).map_err(input)?;
    let arm_rows = rows.arms()?;
    let means = weighted::mean_differences(
        &arm_rows,
        &filled.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        &window_slices,
        &seeds,
    )
    .map_err(input)?;
    let mut out = Out {
        draws: params
            .draws
            .then(|| ListBuilder::new(Float64Builder::new())),
        ..Out::default()
    };
    for (k, name) in params.values.iter().enumerate() {
        let quantiles = if params.quantiles.is_empty() {
            Vec::new()
        } else {
            weighted::quantile_differences(
                &arm_rows,
                &filled[k],
                &window_slices,
                &params.quantiles,
                &seeds,
                QuantileSearch::Tolerant,
            )
            .map_err(input)?
        };
        let mut summed: Vec<&Replicated> = Vec::new();
        let mut terms: Vec<f64> = Vec::new();
        for (s, (&at, window)) in params.ages.iter().zip(&windows).enumerate() {
            let mut arms: [Arm; 2] = Default::default();
            for &r in window {
                let r = r as usize;
                if let Some(v) = values[k][r] {
                    let arm = &mut arms[usize::from(rows.exposed[r])];
                    arm.values.push(v);
                    arm.weights.push(rows.weight[r]);
                }
            }
            let [comparator, exposed] = &arms;
            let n = (exposed.values.len(), comparator.values.len());
            if n.0 == 0 || n.1 == 0 {
                continue;
            }
            let statistic = &means[k * windows.len() + s];
            if let (Some(e), Some(c)) = (
                exposed.mean(rows.weighted)?,
                comparator.mean(rows.weighted)?,
            ) {
                let draws: Vec<f64> = statistic.defined().collect();
                out.push(
                    name,
                    "mean",
                    None,
                    Some(at),
                    Some((e, c, n.0, n.1)),
                    e - c,
                    &draws,
                    level,
                    None,
                );
                summed.push(statistic);
                terms.push(e - c);
            }
            if params.quantiles.is_empty() {
                continue;
            }
            let on = exposed.quantiles(&params.quantiles, rows.weighted)?;
            let off = comparator.quantiles(&params.quantiles, rows.weighted)?;
            for (j, &p) in params.quantiles.iter().enumerate() {
                if let (Some(e), Some(c)) = (on[j], off[j]) {
                    let draws: Vec<f64> = quantiles[s][j].defined().collect();
                    out.push(
                        name,
                        "quantile",
                        Some(p),
                        Some(at),
                        Some((e, c, n.0, n.1)),
                        e - c,
                        &draws,
                        level,
                        None,
                    );
                }
            }
        }
        if params.cumulative && !summed.is_empty() {
            let draws: Vec<f64> = (0..seeds.len())
                .filter_map(|r| {
                    summed
                        .iter()
                        .try_fold(0.0_f64, |acc, statistic| Some(acc + statistic.draws()[r]?))
                })
                .collect();
            out.push(
                name,
                "cumulative_mean",
                None,
                None,
                None,
                compensated(terms.iter().copied()),
                &draws,
                level,
                Some(summed.len()),
            );
        }
    }
    Ok(out.finish())
}
