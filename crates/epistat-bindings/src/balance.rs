//! The balance of covariates between two arms, in one sample or several on a
//! common scale.
//!
//! The call compares the exposed with the comparators of each sample, such as
//! the population before matching and the matched cohort, on
//!
//! - a value, a number or an indicator, by its mean;
//! - a category, by the share of each arm at each of its levels, the mean of
//!   the level's indicator.
//!
//! # Algorithm
//!
//! With `m_e` and `m_c` the weighted means of the two arms of a sample, over
//! the people in whom the covariate is observed, and `v_e` and `v_c` the sample
//! variances of the arms of the reference sample, unweighted,
//!
//! ```text
//! sd  = sqrt((v_e + v_c) / 2),
//! smd = (m_e - m_c) / sd,
//! ```
//!
//! [`epistat_epi::balance::smd`]. The reference sample gives every sample the
//! same `sd`, so that a difference between samples is one of the means and not
//! of how much the covariate varies after matching or weighting (reference 1). The variance ratio is that of
//! the arms of the sample itself, with its weights as reliability weights,
//! [`epistat_stats::weighted::try_variance`].
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `exposed` | Boolean, or integer 0 and 1 | the arm |
//! | each of `values` | double, integer or Boolean | the value; a null is not observed, and others are finite |
//! | each of `categories` | integer, Boolean, text or factor | the level; a null is not observed, or is the level `null_level` |
//! | `sample` | integer, Boolean, text or factor | the sample of the row; no nulls |
//! | `weight` | double or integer | the weight, finite and not negative; no nulls |
//!
//! Each row is one person of one sample. A person in two samples is in two
//! rows.
//!
//! # The result
//!
//! Per sample, in the order of its levels, one row per value and one per level
//! of each category, in the order the parameters name them. The levels are
//! those of the whole frame, so every sample has the same rows.
//!
//! | column | meaning |
//! | --- | --- |
//! | `sample` | the sample; null without `sample` |
//! | `variable`, `level` | the value or category, and the level of a category |
//! | `levels` | the number of levels of a category |
//! | `people_exposed`, `people_comparator` | the people of each arm |
//! | `n_exposed`, `n_comparator` | those in whom the covariate is observed |
//! | `exposed_mean`, `comparator_mean` | the weighted means; null without a person with a positive weight |
//! | `exposed_variance`, `comparator_variance` | the weighted variances; null with fewer than two people with a positive weight |
//! | `sd` | the denominator of the difference; null when an arm of the reference has fewer than two people |
//! | `smd` | the standardised mean difference, exposed less comparator; null without both means or when `sd` is null or 0 |
//! | `variance_ratio` | the exposed variance over the comparator variance; null when the second is 0 |
//!
//! A category with more than `max_levels` levels is not split: each sample has
//! one row of it, with `levels` and the people and no `level`, mean or
//! difference.
//!
//! # References
//!
//! 1. Stuart EA. Matching methods for causal inference: a review and a look
//!    forward. Statistical Science 2010;25:1-21.

use std::borrow::Cow;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use epistat_core::{CaseWeights, InputError};
use epistat_epi::balance::{Moments, smd, variance_ratio};
use epistat_stats::weighted::try_variance;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::descriptives::{category, distinct};
use crate::error::{Error, Result};
use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type, read_params};
use crate::frame::{self, Levels, optional_f64s};
use crate::mean_difference::{mean, observed};

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The columns compared by their mean.
    #[serde(default)]
    pub values: Vec<String>,
    /// The grouping columns whose levels are compared by their shares.
    #[serde(default)]
    pub categories: Vec<String>,
    /// The level a null in a category is counted as; without it a null is in
    /// no level and no denominator.
    pub null_level: Option<String>,
    /// The most levels a category is split into; without it every category is
    /// split.
    pub max_levels: Option<usize>,
    /// The column of the samples; none for one sample.
    pub sample: Option<String>,
    /// The sample whose variances scale the differences of every sample,
    /// required with `sample`.
    pub reference: Option<String>,
    /// The column of the weights of the means; none weighs everyone alike. The
    /// variances of the reference take no weights.
    pub weight: Option<String>,
}

/// The estimator `balance`.
pub struct Balance;

impl Estimator for Balance {
    const KIND: &'static str = "balance";
    const SUMMARY: &'static str =
        "Standardised mean differences and variance ratios of covariates between two arms.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person and sample",
        columns: &[
            Column::required("exposed", Type::Boolean),
            Column::required("<values>", Type::Number),
            Column::required("<categories>", Type::Level),
            Column::required("<sample>", Type::Level),
            Column::required("<weight>", Type::Double),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("sample", Type::Text),
        Column::required("variable", Type::Text),
        Column::required("level", Type::Text),
        Column::required("levels", Type::Integer),
        Column::required("people_exposed", Type::Integer),
        Column::required("people_comparator", Type::Integer),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("exposed_mean", Type::Double),
        Column::required("comparator_mean", Type::Double),
        Column::required("exposed_variance", Type::Double),
        Column::required("comparator_variance", Type::Double),
        Column::required("sd", Type::Double),
        Column::required("smd", Type::Double),
        Column::required("variance_ratio", Type::Double),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        let named: Vec<String> = params
            .values
            .iter()
            .chain(&params.categories)
            .cloned()
            .collect();
        distinct("values and categories", &named)?;
        if named.is_empty() {
            return Err(Error::input(
                "parameters values and categories: name at least one covariate",
            ));
        }
        if params.sample.is_some() != params.reference.is_some() {
            return Err(Error::input(
                "parameters sample and reference: give both or neither",
            ));
        }
        Ok(params)
    }

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}

/// The exposed and the comparators.
type Arms<T> = [T; 2];

/// The people of an arm in whom a covariate is observed.
#[derive(Default)]
struct Observed {
    values: Vec<f64>,
    weights: Vec<f64>,
}

/// The variance of `values`, `None` when they have none.
fn variance(values: &[f64], weights: Option<&[f64]>) -> Result<Option<f64>> {
    let weights = match weights {
        Some(weights) => {
            Some(CaseWeights::new(weights).map_err(|e| Error::input(e.to_string()))?)
        }
        None => None,
    };
    match try_variance(values, weights) {
        Ok(variance) => Ok(Some(variance)),
        Err(
            epistat_stats::Error::Input(InputError::Empty { .. })
            | epistat_stats::Error::NonPositiveDivisor { .. },
        ) => Ok(None),
        Err(error) => Err(Error::input(format!("a variance: {error}"))),
    }
}

/// One row of the result.
#[derive(Default)]
struct Row {
    sample: usize,
    variable: String,
    level: Option<String>,
    levels: Option<usize>,
    people: Arms<usize>,
    n: Arms<Option<usize>>,
    means: Arms<Option<f64>>,
    variances: Arms<Option<f64>>,
    sd: Option<f64>,
    smd: Option<f64>,
}

/// The people of the frame: the arm, sample and weight of each row.
struct People<'a> {
    exposed: Vec<bool>,
    samples: Levels,
    reference: usize,
    weight: Option<Cow<'a, [f64]>>,
}

impl People<'_> {
    fn arm(&self, row: usize) -> usize {
        usize::from(!self.exposed[row])
    }

    /// The people of each arm of each sample.
    fn sizes(&self) -> Vec<Arms<usize>> {
        let mut sizes = vec![[0; 2]; self.samples.labels.len()];
        for (row, &sample) in self.samples.codes.iter().enumerate() {
            sizes[sample as usize][self.arm(row)] += 1;
        }
        sizes
    }

    /// One covariate in every sample, `value` giving its value in a row.
    fn compare(&self, value: impl Fn(usize) -> Option<f64>) -> Result<Vec<Row>> {
        let mut samples: Vec<Arms<Observed>> = Vec::new();
        samples.resize_with(self.samples.labels.len(), Default::default);
        for (row, &sample) in self.samples.codes.iter().enumerate() {
            let Some(x) = value(row) else { continue };
            let arm = &mut samples[sample as usize][self.arm(row)];
            arm.values.push(x);
            if let Some(weight) = &self.weight {
                arm.weights.push(weight[row]);
            }
        }
        let scale = match samples.get(self.reference) {
            Some([e, c]) => variance(&e.values, None)?.zip(variance(&c.values, None)?),
            None => None,
        };
        samples
            .iter()
            .enumerate()
            .map(|(sample, arms)| {
                let mut row = Row {
                    sample,
                    sd: scale.map(|(e, c)| f64::midpoint(e, c).sqrt()),
                    ..Row::default()
                };
                for (i, arm) in arms.iter().enumerate() {
                    let weights = self.weight.as_ref().map(|_| arm.weights.as_slice());
                    row.n[i] = Some(arm.values.len());
                    row.means[i] = mean(&arm.values, weights)?;
                    row.variances[i] = variance(&arm.values, weights)?;
                }
                if let ([Some(e), Some(c)], Some((v_e, v_c))) = (row.means, scale) {
                    let moments = |mean, variance| Moments { mean, variance };
                    row.smd = smd(moments(e, v_e), moments(c, v_c));
                }
                Ok(row)
            })
            .collect()
    }
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value that is
/// not finite, a weight that is negative or not finite, a category with the
/// level `null_level` names, and a `reference` that is no sample of the frame.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let exposed = frame::bools(batch, "exposed")?;
    let samples = match &params.sample {
        Some(name) => frame::levels(batch, name)?,
        None => Levels {
            codes: vec![0; exposed.len()],
            labels: vec![String::new()],
        },
    };
    let reference = match (&params.sample, &params.reference) {
        (Some(name), Some(reference)) => samples
            .labels
            .iter()
            .position(|label| label == reference)
            .ok_or_else(|| {
                Error::input(format!(
                    "parameter reference: column {name} has no sample \"{reference}\""
                ))
            })?,
        _ => 0,
    };
    let weight = match &params.weight {
        Some(name) => {
            let weight = frame::f64s(batch, name)?;
            CaseWeights::new(&weight)
                .map_err(|error| Error::input(format!("column {name}: {error}")))?;
            Some(weight)
        }
        None => None,
    };
    let people = People {
        exposed,
        samples,
        reference,
        weight,
    };

    let mut rows: Vec<Row> = Vec::new();
    for name in &params.values {
        let values = observed(batch, name)?;
        rows.extend(people.compare(|row| values[row])?.into_iter().map(|row| Row {
            variable: name.clone(),
            ..row
        }));
    }
    for name in &params.categories {
        let category = category(batch, name, params.null_level.as_deref())?;
        let present: Vec<(u32, &String)> = (0..)
            .zip(&category.labels)
            .filter(|(code, _)| category.codes.contains(&Some(*code)))
            .collect();
        let levels = Some(present.len());
        if params.max_levels.is_some_and(|most| present.len() > most) {
            rows.extend((0..people.samples.labels.len()).map(|sample| Row {
                sample,
                variable: name.clone(),
                levels,
                ..Row::default()
            }));
            continue;
        }
        for (code, label) in present {
            let indicator =
                |row: usize| category.codes[row].map(|at| f64::from(u8::from(at == code)));
            rows.extend(people.compare(indicator)?.into_iter().map(|row| Row {
                variable: name.clone(),
                level: Some(label.clone()),
                levels,
                ..row
            }));
        }
    }
    // Stable, so each sample keeps the order of the parameters.
    rows.sort_by_key(|row| row.sample);
    let sizes = people.sizes();
    for row in &mut rows {
        row.people = sizes[row.sample];
    }
    let labels = params.sample.as_ref().map(|_| &people.samples.labels);
    Ok(table(&rows, labels))
}

/// The result frame of `rows`, with the labels of the samples.
fn table(rows: &[Row], samples: Option<&Vec<String>>) -> RecordBatch {
    let count = |value: fn(&Row) -> Option<usize>| -> ArrayRef {
        Arc::new(
            rows.iter()
                .map(|row| value(row).and_then(|n| i64::try_from(n).ok()))
                .collect::<Int64Array>(),
        )
    };
    let double = |value: fn(&Row) -> Option<f64>| -> ArrayRef {
        optional_f64s(rows.iter().map(value).collect())
    };
    let sample: StringArray = rows
        .iter()
        .map(|row| samples.map(|labels| labels[row.sample].as_str()))
        .collect();
    let variable: StringArray = rows.iter().map(|row| Some(row.variable.as_str())).collect();
    let level: StringArray = rows.iter().map(|row| row.level.as_deref()).collect();
    let columns: [(&str, ArrayRef); 15] = [
        ("sample", Arc::new(sample)),
        ("variable", Arc::new(variable)),
        ("level", Arc::new(level)),
        ("levels", count(|row| row.levels)),
        ("people_exposed", count(|row| Some(row.people[0]))),
        ("people_comparator", count(|row| Some(row.people[1]))),
        ("n_exposed", count(|row| row.n[0])),
        ("n_comparator", count(|row| row.n[1])),
        ("exposed_mean", double(|row| row.means[0])),
        ("comparator_mean", double(|row| row.means[1])),
        ("exposed_variance", double(|row| row.variances[0])),
        ("comparator_variance", double(|row| row.variances[1])),
        ("sd", double(|row| row.sd)),
        ("smd", double(|row| row.smd)),
        (
            "variance_ratio",
            double(|row| {
                let [e, c] = row.variances;
                variance_ratio(e?, c?)
            }),
        ),
    ];
    RecordBatch::try_from_iter_with_nullable(
        columns
            .into_iter()
            .map(|(name, array)| (name, array, true)),
    )
    .expect("columns of one length")
}
