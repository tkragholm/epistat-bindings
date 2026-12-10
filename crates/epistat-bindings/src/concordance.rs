//! The agreement of classifications with a reference, and the outcome gap
//! between the reference cases a classification misses and those it finds,
//! each with a pairs cluster bootstrap.
//!
//! Two calls. `concordance` gives the 2 x 2 table of each classification
//! against the reference, with sensitivity, specificity, the predictive
//! values and Cohen's kappa, for all rows and for each group of a grouping
//! column; the tables and their draws are those of
//! [`epistat_epi::agreement::cluster_bootstrap`]. `outcome_gap` gives, for
//! each classification, the mean outcome among the reference cases it
//! misses minus that among those it finds; the difference and its draws are
//! those of [`epistat_inference::bootstrap::cluster_mean_difference`]. A
//! typical use is a register look-back: the reference is the case status
//! from the complete history and each classification the status from a
//! history cut to a shorter window.
//!
//! # Draws
//!
//! A replicate draws as many clusters as there are, with replacement. The
//! clusters are the distinct `family` codes of the rows bootstrapped,
//! numbered in the order of the codes, so relabelling them changes the
//! draws.
//!
//! - `concordance`: each slice, all rows or the rows of one group, is its own
//!   bootstrap over its own clusters, and every classification of a slice
//!   shares its draws.
//! - `outcome_gap`: each classification is its own bootstrap over every
//!   cluster of the frame.
//!
//! # Seeds
//!
//! With `slice`, a bootstrap is seeded with the seed of its own slice under
//! the root `seed`, by the rule of [`crate::seed`]: `{slice}:overall` for all
//! rows and `{slice}:{level}` for a group under `concordance`, and
//! `{slice}:{classification}` under `outcome_gap`. Without it, bootstrap `b`,
//! counted from 0 in the order of the result, is seeded with
//! `epistat_rng::replicate_seed(seed, b)`.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `reference` | Boolean | the reference classification |
//! | each of `classifications` | Boolean | a classification compared with it |
//! | `family` | integer or text | the cluster of the bootstrap |
//! | `by` | integer, Boolean, text or factor, optional | the groups of `concordance`; a null puts the row in no group |
//! | `outcome` | Boolean or double | for `outcome_gap`; a null marks an outcome that is not observed |
//!
//! # The result of `concordance`
//!
//! For each slice with a reference case, all rows first as level `overall`
//! and then each group in the order of its levels, one row per
//! classification in the order given: `level`, `classification`, the cells
//! `true_positives`, `false_negatives`, `false_positives` and
//! `true_negatives`, then `sensitivity`, `specificity`,
//! `positive_predictive_value`, `negative_predictive_value` and `kappa`,
//! each null where its denominator is zero (kappa also where the reference
//! has one class), and `sensitivity_lower`, `sensitivity_upper`,
//! `kappa_lower` and `kappa_upper`, the percentile intervals, type 7 of
//! Hyndman and Fan at `level`, of the replicates in which each is defined,
//! null with fewer than three. With `min_sensitivity` or `min_kappa`,
//! `adequate` follows: whether the sensitivity and kappa are at least those
//! thresholds, false where a measure checked is null. With `draws` the
//! replicates of the intervals follow in `sensitivity_draws` and
//! `kappa_draws`.
//!
//! # The result of `outcome_gap`
//!
//! Only reference cases with an observed outcome enter. For each
//! classification that misses one such case and finds another, in the order
//! given: `classification`, `n_missed` and `n_found`, `missed` and `found`
//! (the mean outcome of each), `estimate` (`missed - found`), `lower` and
//! `upper`, the percentile interval of the replicates in which both groups
//! are drawn, null with fewer than three, and `replicates`, their number.
//! With `draws` they follow in `draws`.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, Classify, Level, Seed};
use epistat_epi::agreement::{Classification, cluster_bootstrap};
use epistat_inference::bootstrap::cluster_mean_difference;
use epistat_rng::replicate_seed;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::{OVERALL, interval};
use crate::seed::slice_seed;

/// The parameters of both calls.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The classifications compared with the reference, columns of the frame.
    pub classifications: Vec<String>,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draws: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the intervals, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seeds the draws take, see the module documentation.
    pub slice: Option<String>,
    /// The grouping column of `concordance`.
    pub by: Option<String>,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
    /// The least sensitivity at which `concordance` calls a classification
    /// adequate.
    pub min_sensitivity: Option<f64>,
    /// The least kappa at which `concordance` calls a classification
    /// adequate.
    pub min_kappa: Option<f64>,
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, no
    /// classification or one named twice, a level outside (0, 1), a
    /// sensitivity threshold outside [0, 1] and a kappa threshold outside
    /// [-1, 1].
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        if params.classifications.is_empty() {
            return Err(Error::input("parameter classifications: names no column"));
        }
        for (i, name) in params.classifications.iter().enumerate() {
            if params.classifications[..i].contains(name) {
                return Err(Error::input(format!(
                    "parameter classifications: \"{name}\" is named twice"
                )));
            }
        }
        Level::confidence(params.level)
            .map_err(|error| Error::classified_in("parameter level", &error))?;
        for (name, threshold, low) in [
            ("min_sensitivity", params.min_sensitivity, 0.0),
            ("min_kappa", params.min_kappa, -1.0),
        ] {
            if let Some(value) = threshold
                && !(low..=1.0).contains(&value)
            {
                return Err(Error::input(format!(
                    "parameter {name}: {value} is not a number from {low} to 1"
                )));
            }
        }
        Ok(params)
    }

    /// Whether `concordance` writes the `adequate` column.
    fn checks_adequacy(&self) -> bool {
        self.min_sensitivity.is_some() || self.min_kappa.is_some()
    }

    /// Whether `value` is at least `threshold`, true without a threshold and
    /// false for a null value.
    fn at_least(threshold: Option<f64>, value: Option<f64>) -> bool {
        threshold.is_none_or(|least| value.is_some_and(|value| value >= least))
    }

    fn confidence(&self) -> Result<Level> {
        Level::confidence(self.level)
            .map_err(|error| Error::classified_in("parameter level", &error))
    }

    /// The base seed of bootstrap `b`, named `name` in a slice.
    fn seed_of(&self, b: usize, name: &str) -> u64 {
        match &self.slice {
            Some(slice) => slice_seed(self.seed, &format!("{slice}:{name}"), 0),
            None => replicate_seed(Seed(self.seed), b as u64).value(),
        }
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "used as a map_err adapter, which passes the error by value"
)]
fn input(error: impl Classify) -> Error {
    Error::classified(&error)
}

fn int(value: f64) -> i64 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the cells count rows, whole numbers far below 2^53"
    )]
    let whole = value as i64;
    whole
}

#[derive(Default)]
struct Agreement {
    level: Vec<String>,
    classification: Vec<String>,
    cells: [Vec<i64>; 4],
    measures: [Vec<Option<f64>>; 9],
    adequate: Vec<bool>,
    draws: [ListBuilder<Float64Builder>; 2],
}

/// Runs `concordance` on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`].
#[expect(
    clippy::missing_panics_doc,
    reason = "the columns are built to one length"
)]
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let reference = frame::bools(batch, "reference")?;
    let classifications = params
        .classifications
        .iter()
        .map(|name| frame::bools(batch, name))
        .collect::<Result<Vec<_>>>()?;
    let family = frame::clusters(batch, "family")?;
    let n = reference.len();
    let mut slices: Vec<(String, Vec<usize>)> = vec![(OVERALL.to_owned(), (0..n).collect())];
    if let Some(by) = &params.by {
        let (codes, labels) = frame::group_levels(batch, by)?;
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); labels.len()];
        for (row, code) in codes.iter().enumerate() {
            if let Some(code) = code {
                members[*code as usize].push(row);
            }
        }
        slices.extend(labels.into_iter().zip(members));
    }
    let level = params.confidence()?;
    let mut out = Agreement::default();
    for (b, (name, rows)) in slices.iter().enumerate() {
        if !rows.iter().any(|&row| reference[row]) {
            continue;
        }
        let labels: Vec<u32> = rows.iter().map(|&row| family[row]).collect();
        let truth: Vec<bool> = rows.iter().map(|&row| reference[row]).collect();
        let picked: Vec<Vec<bool>> = classifications
            .iter()
            .map(|column| rows.iter().map(|&row| column[row]).collect())
            .collect();
        let views: Vec<&[bool]> = picked.iter().map(Vec::as_slice).collect();
        let tables = cluster_bootstrap(
            &labels,
            &truth,
            &views,
            Bootstrap::new(params.replicates as usize, Seed(params.seed_of(b, name))),
        )
        .map_err(input)?;
        for (classification, tables) in params.classifications.iter().zip(tables) {
            let sensitivity = tables.draws(Classification::sensitivity);
            let kappa = tables.draws(Classification::cohens_kappa);
            let table = tables.point();
            out.level.push(name.clone());
            out.classification.push(classification.clone());
            for (slot, cell) in out.cells.iter_mut().zip([
                table.true_positives,
                table.false_negatives,
                table.false_positives,
                table.true_negatives,
            ]) {
                slot.push(int(cell));
            }
            let (sensitivity_low, sensitivity_high) = interval(&sensitivity, level);
            let (kappa_low, kappa_high) = interval(&kappa, level);
            out.adequate.push(
                Params::at_least(params.min_sensitivity, table.sensitivity())
                    && Params::at_least(params.min_kappa, table.cohens_kappa()),
            );
            for (slot, value) in out.measures.iter_mut().zip([
                table.sensitivity(),
                table.specificity(),
                table.positive_predictive_value(),
                table.negative_predictive_value(),
                table.cohens_kappa(),
                sensitivity_low,
                sensitivity_high,
                kappa_low,
                kappa_high,
            ]) {
                slot.push(value);
            }
            if params.draws {
                for (builder, values) in out.draws.iter_mut().zip([&sensitivity, &kappa]) {
                    builder.values().append_slice(values);
                    builder.append(true);
                }
            }
        }
    }
    let mut columns: Vec<(&str, ArrayRef)> = vec![
        ("level", Arc::new(StringArray::from(out.level))),
        (
            "classification",
            Arc::new(StringArray::from(out.classification)),
        ),
    ];
    for (name, values) in [
        "true_positives",
        "false_negatives",
        "false_positives",
        "true_negatives",
    ]
    .into_iter()
    .zip(out.cells)
    {
        columns.push((name, Arc::new(Int64Array::from(values))));
    }
    for (name, values) in [
        "sensitivity",
        "specificity",
        "positive_predictive_value",
        "negative_predictive_value",
        "kappa",
        "sensitivity_lower",
        "sensitivity_upper",
        "kappa_lower",
        "kappa_upper",
    ]
    .into_iter()
    .zip(out.measures)
    {
        columns.push((name, frame::optional_f64s(values)));
    }
    if params.checks_adequacy() {
        columns.push(("adequate", Arc::new(BooleanArray::from(out.adequate))));
    }
    if params.draws {
        for (name, mut builder) in ["sensitivity_draws", "kappa_draws"]
            .into_iter()
            .zip(out.draws)
        {
            columns.push((name, Arc::new(builder.finish())));
        }
    }
    Ok(RecordBatch::try_from_iter(columns).expect("columns of one length"))
}

/// Runs `outcome_gap` on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], and an outcome
/// that is not finite.
#[expect(
    clippy::missing_panics_doc,
    reason = "the columns are built to one length"
)]
pub fn run_gap(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    if params.by.is_some() {
        return Err(Error::input(
            "parameter by: the outcome gap is computed over all reference cases",
        ));
    }
    if params.checks_adequacy() {
        return Err(Error::input(
            "parameters min_sensitivity and min_kappa: the outcome gap has no adequacy",
        ));
    }
    let reference = frame::bools(batch, "reference")?;
    let classifications = params
        .classifications
        .iter()
        .map(|name| frame::bools(batch, name))
        .collect::<Result<Vec<_>>>()?;
    let family = frame::clusters(batch, "family")?;
    let outcome = frame::observed_f64s(batch, "outcome")?;
    let value: Vec<f64> = outcome.iter().map(|v| v.unwrap_or(0.0)).collect();
    let level = params.confidence()?;
    let mut name = Vec::new();
    let mut counts: [Vec<i64>; 3] = Default::default();
    let mut values: [Vec<Option<f64>>; 5] = Default::default();
    let mut draws = ListBuilder::new(Float64Builder::new());
    for (b, (classification, column)) in params
        .classifications
        .iter()
        .zip(&classifications)
        .enumerate()
    {
        // The first group is the cases the classification misses, the second
        // those it finds.
        let group: Vec<Option<bool>> = (0..reference.len())
            .map(|row| (reference[row] && outcome[row].is_some()).then(|| !column[row]))
            .collect();
        let missed = group.iter().filter(|g| **g == Some(true)).count();
        let found = group.iter().filter(|g| **g == Some(false)).count();
        if missed == 0 || found == 0 {
            continue;
        }
        let gap = cluster_mean_difference(
            &family,
            &value,
            &group,
            Bootstrap::new(
                params.replicates as usize,
                Seed(params.seed_of(b, classification)),
            ),
        )
        .map_err(input)?;
        let defined: Vec<f64> = gap.difference.defined().collect();
        let [Some(missed_mean), Some(found_mean)] = gap.means else {
            continue;
        };
        let (low, high) = interval(&defined, level);
        name.push(classification.clone());
        counts[0].push(i64::try_from(missed).unwrap_or(i64::MAX));
        counts[1].push(i64::try_from(found).unwrap_or(i64::MAX));
        counts[2].push(i64::try_from(defined.len()).unwrap_or(i64::MAX));
        for (slot, v) in values.iter_mut().zip([
            Some(missed_mean),
            Some(found_mean),
            Some(missed_mean - found_mean),
            low,
            high,
        ]) {
            slot.push(v);
        }
        if params.draws {
            draws.values().append_slice(&defined);
            draws.append(true);
        }
    }
    let [n_missed, n_found, replicates] = counts;
    let [missed, found, estimate, lower, upper] = values;
    let mut columns: Vec<(&str, ArrayRef)> = vec![
        ("classification", Arc::new(StringArray::from(name))),
        ("n_missed", Arc::new(Int64Array::from(n_missed))),
        ("n_found", Arc::new(Int64Array::from(n_found))),
        ("missed", frame::optional_f64s(missed)),
        ("found", frame::optional_f64s(found)),
        ("estimate", frame::optional_f64s(estimate)),
        ("lower", frame::optional_f64s(lower)),
        ("upper", frame::optional_f64s(upper)),
        ("replicates", Arc::new(Int64Array::from(replicates))),
    ];
    if params.draws {
        columns.push(("draws", Arc::new(draws.finish())));
    }
    Ok(RecordBatch::try_from_iter(columns).expect("columns of one length"))
}

/// The estimator `concordance`.
pub struct Concordance;

impl Estimator for Concordance {
    const KIND: &'static str = "concordance";
    const SUMMARY: &'static str = "The agreement of classifications with a reference, overall and per group, with a pairs cluster bootstrap of the sensitivity and kappa.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("reference", Type::Boolean),
            Column::required("<classifications>", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::optional("<by>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("level", Type::Text),
        Column::required("classification", Type::Text),
        Column::required("true_positives", Type::Integer),
        Column::required("false_negatives", Type::Integer),
        Column::required("false_positives", Type::Integer),
        Column::required("true_negatives", Type::Integer),
        Column::required("sensitivity", Type::Double),
        Column::required("specificity", Type::Double),
        Column::required("positive_predictive_value", Type::Double),
        Column::required("negative_predictive_value", Type::Double),
        Column::required("kappa", Type::Double),
        Column::required("sensitivity_lower", Type::Double),
        Column::required("sensitivity_upper", Type::Double),
        Column::required("kappa_lower", Type::Double),
        Column::required("kappa_upper", Type::Double),
        Column::optional("adequate", Type::Boolean),
        Column::optional("sensitivity_draws", Type::Doubles),
        Column::optional("kappa_draws", Type::Doubles),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
/// The estimator `outcome_gap`.
pub struct OutcomeGap;

impl Estimator for OutcomeGap {
    const KIND: &'static str = "outcome_gap";
    const SUMMARY: &'static str = "The difference in mean outcome between the reference cases a classification misses and those it finds, with a pairs cluster bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("reference", Type::Boolean),
            Column::required("<classifications>", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::required("outcome", Type::Number),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("classification", Type::Text),
        Column::required("n_missed", Type::Integer),
        Column::required("n_found", Type::Integer),
        Column::required("missed", Type::Double),
        Column::required("found", Type::Double),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("replicates", Type::Integer),
        Column::optional("draws", Type::Doubles),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run_gap(frames.rows()?, params)
    }
}
