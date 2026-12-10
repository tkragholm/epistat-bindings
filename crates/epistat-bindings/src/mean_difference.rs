//! The difference between the arms in weighted means and weighted quantiles
//! of one or more values, in the whole frame and each level of a subgroup
//! axis, at each of several ages, with their sum over the ages, under the
//! fractional random weight cluster bootstrap.
//!
//! A cell is the whole frame or a level of a `by` column, formed as the
//! cells of [`crate::risk_difference`] are, with `stratum` for a
//! standardised comparison. A window is the rows of a cell whose `age` is one
//! of `ages`, or the cell's rows when `ages` is empty. For each value column
//! and each window the call gives the weighted mean among the exposed minus
//! that among the comparators, and, for each of `quantiles`, the same
//! difference in weighted quantiles. With `cumulative` it also gives, per
//! value and cell, the mean differences summed over the ages at which both
//! arms have a mean: a total per person over those ages.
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
//! draws are the plain sums of their draws in the order of the ages. A draw
//! is undefined where an arm of the window has no positive weight; the sum's
//! draw is undefined where any of its terms is. The cells share the draw:
//! one weight per cluster of the whole frame in each replicate.
//! The clusters are numbered by their codes, `0` to one less than the
//! number of clusters, and a code no row carries still takes a weight.
//! Labels are numbered by [`frame::clusters`], so they leave no code unused.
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
//! | `age` | double or integer, with `ages` only | the window of the row; rows at other ages are in no window |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of the bootstrap: a code from 0, or a label |
//! | each `by` column | integer, Boolean, text or factor | a subgroup axis |
//! | each `stratum` column | integer, Boolean, text or factor | a stratum key of a standardised comparison |
//!
//! A row whose value is not observed enters no statistic of that value, and
//! its cluster still takes part in the draw.
//!
//! # The result
//!
//! For each value, in the order given, each cell, the whole frame first and
//! then each level of each `by` column, and each age at which both arms have
//! a row with an observed value: a row for the mean and one for each
//! quantile whose estimate is defined in both arms; then, with `cumulative`,
//! the cell's sum. The columns are `axis` and `level` (`"overall"` for the
//! whole frame), `value`, `statistic` (`"mean"`, `"quantile"` or
//! `"cumulative_mean"`), `probability` (of a quantile), `age` (null on the
//! sum and without `ages`), `n_exposed` and `n_comparator` (the rows with an
//! observed value in each arm, null on the sum), `exposed` and `comparator`
//! (each arm's statistic, null on the sum), `estimate` (exposed minus
//! comparator), `lower` and `upper` (the percentile interval, type 7 of
//! Hyndman and Fan at `level`, of the defined draws, null with fewer than
//! three), `replicates` (the defined draws) and `ages` (the ages the sum
//! covers, null on the other rows). With `draws` the defined draws follow in
//! `draws`.
//!
//! # The parts of a mean difference
//!
//! With `margins`, naming an amount `y`, the call also splits the mean
//! difference of `y` into the part from the share of people with any of it
//! and the part from the amount among those with some. The frame holds the
//! two value columns the split reads, both among `values`: `<y>_zero`, 1
//! where `y` is 0 or less and 0 elsewhere, and `<y>_positive`, `y` where it
//! is above 0 and null elsewhere. With `p_a` the share with any in arm `a`,
//! one minus the mean of `<y>_zero`, and `m_a` the mean of `<y>_positive`,
//! the mean is `p_a m_a` and the difference splits as
//!
//! ```text
//! p_E m_E - p_C m_C = (p_E - p_C) m_C + p_E (m_E - m_C)
//! ```
//!
//! into the extensive part, the gap if the exposed who have some had the
//! comparators' mean, and the intensive part, the further gap among those
//! who have some. The identity holds for an amount that is not negative.
//! The parts are computed from the rows of the two means, as the mean
//! difference of `<y>_zero` times `-m_C` and that of `<y>_positive` times
//! `1 - z_E`, `z_E` being the exposed mean of `<y>_zero`. They have no draws
//! of their own: each interval is that of the mean difference the part
//! scales, multiplied by the factor at its estimate, with the bounds in
//! order, so it leaves out the uncertainty of the factor. `replicates` is
//! that row's.
//!
//! The parts follow the rows of the values, per cell in the order of the
//! cells and per age, the extensive before the intensive: `value` is `y`,
//! `statistic` is `"extensive"` or `"intensive"`, `n_exposed` and
//! `n_comparator` are those of `<y>_zero`, and `probability`, `exposed`,
//! `comparator`, `ages` and `draws` are null. A window where either mean is
//! undefined has no parts.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use epistat_core::{CaseWeights, Classify, InputError, Level, Seed};
use epistat_inference::bootstrap::Replicated;
use epistat_inference::bootstrap::weighted::{self, ArmRows};
use epistat_rng::replicate_seed;
use epistat_stats::quantile::{QuantileSearch, WeightedRule, weighted_quantiles};
use epistat_stats::sum::compensated;
use epistat_stats::weighted::try_mean;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::{cells, interval};
use crate::seed::slice_seed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The value columns.
    pub values: Vec<String>,
    /// The ages, each a window of each cell; none for a window per cell.
    #[serde(default)]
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
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seed the draws take.
    pub slice: Option<String>,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
    /// The subgroup axes, columns of the frame.
    #[serde(default)]
    pub by: Vec<String>,
    /// Whether the whole frame is a cell of the result.
    #[serde(default = "yes")]
    pub overall: bool,
    /// The strata of a standardised comparison, as for
    /// [`crate::risk_difference`].
    #[serde(default)]
    pub stratum: Vec<String>,
    /// The amount whose mean difference is split into its parts; see the
    /// module documentation.
    pub margins: Option<String>,
}

const fn yes() -> bool {
    true
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no value column or one named twice, an age that is
    /// not finite or is named twice, `cumulative` without an age, a
    /// probability outside [0, 1], a level outside (0, 1), a `by` column
    /// named twice or named `overall`, and no cell.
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
        if params.cumulative && params.ages.is_empty() {
            return Err(Error::input(
                "parameter cumulative: sums over ages, and ages names none",
            ));
        }
        for (i, axis) in params.by.iter().enumerate() {
            if axis == crate::risk_difference::OVERALL {
                return Err(Error::input(
                    "parameter by: \"overall\" names the whole frame and cannot be a column",
                ));
            }
            if params.by[..i].contains(axis) {
                return Err(Error::input(format!(
                    "parameter by: \"{axis}\" is named twice"
                )));
            }
        }
        if !params.overall && params.by.is_empty() {
            return Err(Error::input(
                "parameter overall: without the whole frame and with no by column there is no cell",
            ));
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
            .map_err(|error| Error::classified_in("parameter level", &error))?;
        if let Some(amount) = &params.margins {
            for column in [format!("{amount}_zero"), format!("{amount}_positive")] {
                if !params.values.contains(&column) {
                    return Err(Error::input(format!(
                        "parameter margins: the parts of {amount} read the value {column}, \
                         which values does not name"
                    )));
                }
            }
        }
        Ok(params)
    }

    /// The seeds of the replicates.
    pub(crate) fn replicate_seeds(&self) -> Vec<Seed> {
        let base = Seed(match &self.slice {
            Some(slice) => slice_seed(self.seed, slice, 0),
            None => self.seed,
        });
        (0..u64::from(self.replicates))
            .map(|r| replicate_seed(base, r))
            .collect()
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "used as a map_err adapter, which passes the error by value"
)]
fn input(error: impl Classify) -> Error {
    Error::classified(&error)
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
        Err(error) => Err(Error::classified_in("a weighted mean", &error)),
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

/// A mean row of the result, as a part reads it.
struct MeanRow {
    age: Option<f64>,
    exposed: f64,
    comparator: f64,
    estimate: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    replicates: i64,
    n: (Option<i64>, Option<i64>),
}

#[derive(Default)]
struct Out {
    /// The axis and level of the cell whose rows are pushed.
    cell: (String, String),
    axis: Vec<String>,
    level: Vec<String>,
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
        self.axis.push(self.cell.0.clone());
        self.level.push(self.cell.1.clone());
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

    /// A part of a mean difference: `row`'s estimate and interval times
    /// `factor`, with the counts of `counts`.
    fn push_part(
        &mut self,
        value: &str,
        statistic: &'static str,
        row: &MeanRow,
        factor: f64,
        counts: (Option<i64>, Option<i64>),
    ) {
        let (low, high) = match (row.lower, row.upper) {
            (Some(low), Some(high)) => {
                let (low, high) = (low * factor, high * factor);
                (Some(low.min(high)), Some(low.max(high)))
            }
            _ => (None, None),
        };
        self.axis.push(self.cell.0.clone());
        self.level.push(self.cell.1.clone());
        self.value.push(value.to_owned());
        self.statistic.push(statistic);
        for (slot, v) in self.numbers.iter_mut().zip([
            None,
            row.age,
            None,
            None,
            Some(row.estimate * factor),
            low,
            high,
        ]) {
            slot.push(v);
        }
        for (slot, v) in
            self.counts
                .iter_mut()
                .zip([counts.0, counts.1, Some(row.replicates), None])
        {
            slot.push(v);
        }
        if let Some(builder) = &mut self.draws {
            builder.append(false);
        }
    }

    /// The mean row of `value` in the current cell at `age`, if the result
    /// has one.
    fn mean_row(&self, value: &str, age: Option<f64>) -> Option<MeanRow> {
        let [_, ages, exposed, comparator, estimate, lower, upper] = &self.numbers;
        let [n_exposed, n_comparator, replicates, _] = &self.counts;
        let i = (0..self.value.len()).find(|&i| {
            self.axis[i] == self.cell.0
                && self.level[i] == self.cell.1
                && self.value[i] == value
                && self.statistic[i] == "mean"
                && ages[i] == age
        })?;
        Some(MeanRow {
            age: ages[i],
            exposed: exposed[i]?,
            comparator: comparator[i]?,
            estimate: estimate[i]?,
            lower: lower[i],
            upper: upper[i],
            replicates: replicates[i]?,
            n: (n_exposed[i], n_comparator[i]),
        })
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
            ("axis", Arc::new(StringArray::from(self.axis))),
            ("level", Arc::new(StringArray::from(self.level))),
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
                    .map_err(|error| Error::classified_in("column weight", &error))?;
                (weight, true)
            }
            None => (vec![1.0; batch.num_rows()], false),
        };
        Ok(Self {
            weight,
            weighted,
            exposed: frame::bools(batch, "exposed")?,
            family: frame::clusters(batch, "family")?.into_owned(),
        })
    }

    pub(crate) fn arms(&self) -> Result<ArmRows<'_>> {
        ArmRows::new(&self.weight, &self.family, &self.exposed).map_err(input)
    }
}

/// The rows of `rows` at each of `ages`, in the order of `rows`.
#[expect(clippy::float_cmp, reason = "an age names its window exactly")]
fn windows_of(rows: &[u32], age: &[f64], ages: &[f64]) -> Vec<Vec<u32>> {
    ages.iter()
        .map(|&a| {
            rows.iter()
                .copied()
                .filter(|&r| age[r as usize] == a)
                .collect()
        })
        .collect()
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value or weight
/// that is not finite, and a negative weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let rows = Rows::read(batch)?;
    let values = params
        .values
        .iter()
        .map(|name| observed(batch, name))
        .collect::<Result<Vec<_>>>()?;
    let cells = cells(batch, &params.by, params.overall, &params.stratum)?;
    let n_cells = cells.axis.len();
    let cell_rows =
        |c: usize| &cells.rows[cells.offsets[c] as usize..cells.offsets[c + 1] as usize];
    // The windows cell by cell: one per age, or the cell's rows without ages.
    let points: Vec<Option<f64>> = if params.ages.is_empty() {
        vec![None]
    } else {
        params.ages.iter().copied().map(Some).collect()
    };
    let windows: Vec<Vec<u32>> = if params.ages.is_empty() {
        (0..n_cells).map(|c| cell_rows(c).to_vec()).collect()
    } else {
        let age = frame::f64s(batch, "age")?;
        (0..n_cells)
            .flat_map(|c| windows_of(cell_rows(c), &age, &params.ages))
            .collect()
    };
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
        for c in 0..n_cells {
            out.cell = (cells.axis[c].clone(), cells.level[c].clone());
            let mut summed: Vec<&Replicated> = Vec::new();
            let mut terms: Vec<f64> = Vec::new();
            for (a, &at) in points.iter().enumerate() {
                let s = c * points.len() + a;
                let mut arms: [Arm; 2] = Default::default();
                for &r in &windows[s] {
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
                        at,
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
                            at,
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
    }
    if let Some(amount) = &params.margins {
        let (zero, positive) = (format!("{amount}_zero"), format!("{amount}_positive"));
        for c in 0..n_cells {
            out.cell = (cells.axis[c].clone(), cells.level[c].clone());
            for &at in &points {
                let (Some(z), Some(m)) = (out.mean_row(&zero, at), out.mean_row(&positive, at))
                else {
                    continue;
                };
                out.push_part(amount, "extensive", &z, -m.comparator, z.n);
                out.push_part(amount, "intensive", &m, 1.0 - z.exposed, z.n);
            }
        }
    }
    Ok(out.finish())
}

/// The estimator `mean_difference`.
pub struct MeanDifference;

impl Estimator for MeanDifference {
    const KIND: &'static str = "mean_difference";
    const SUMMARY: &'static str = "Weighted means and quantiles of values in each arm and their differences, overall and per subgroup level, at each age, with a clustered bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person, or per person and age with ages",
        columns: &[
            Column::required("<values>", Type::Number),
            Column::optional("age", Type::Number),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::optional("<by>", Type::Level),
            Column::optional("<stratum>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("axis", Type::Text),
        Column::required("level", Type::Text),
        Column::required("value", Type::Text),
        Column::required("statistic", Type::Text),
        Column::required("probability", Type::Double),
        Column::required("age", Type::Double),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("exposed", Type::Double),
        Column::required("comparator", Type::Double),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("replicates", Type::Integer),
        Column::required("ages", Type::Integer),
        Column::optional("draws", Type::Doubles),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
