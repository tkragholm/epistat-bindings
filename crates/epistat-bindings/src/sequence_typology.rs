//! A typology of people's sequences of states, the share of each type in
//! each arm with the pairs cluster bootstrap of the difference, and the
//! checks of the typology: its stability under refits with random family
//! weights, its silhouette against null models, its fit at other numbers of
//! types, a refit under another distance, and its agreement with another
//! partition of the same people.
//!
//! The method is [`epistat_sequences::typology_report`], whose
//! documentation gives it in full. The people are collapsed to their
//! distinct sequences with fixed-point summed weights, sorted heaviest
//! first, and fitted into `k` types by k-medoids under `distance` with the
//! costs derived from the weights. The share of an arm in a type is its
//! weight in the type over its total weight, in percent. The share bootstrap
//! resamples families with the typology fixed; the stability check gives the
//! families random weights, refits at each number of types asked for and
//! compares each refit with the fit under the full weights.
//!
//! # The checks
//!
//! - Null models, after Studer's parametric bootstrap. For each number of
//!   types in `null_types` and each null model of
//!   [`epistat_sequences::NullModel`] (state independence, first-order
//!   Markov, randomised sequencing, randomised duration), each replicate
//!   draws one null sequence per row of the frame, in row order and with the
//!   row's weight, collapses the null to its distinct sequences, derives the
//!   distance's costs from them and fits, by
//!   [`epistat_sequences::null_silhouettes`]. A replicate whose null has
//!   fewer distinct sequences than types, or no silhouette, is degenerate.
//!   The observed silhouette is that of the distinct sequences fitted at the
//!   same number of types. Over the `R` replicates that are not degenerate,
//!   the mean is their compensated sum ([`epistat_stats::sum::compensated`],
//!   the order of Python's `sum`) over `R`, the standard deviation the square
//!   root of the compensated sum of squared deviations over `R - 1`, and the
//!   p-value `(1 + #{null >= observed}) / (1 + R)`.
//! - Fit quality. At each number of types in `quality_types` the distinct
//!   sequences are fitted as for the typology, and the row gives the
//!   silhouette and the smallest type's weight over the total weight, the
//!   total being the compensated sum of the types' weights in type order.
//! - Another distance. With `sensitivity_distance` the distinct sequences
//!   are fitted at `k` under that distance, and compared with the typology
//!   by [`epistat_sequences::partition_agreement`] over the distinct
//!   sequences in the order fitted, weighted by their summed weights.
//! - Another partition. With a `reference` column, the people with a
//!   reference are tabulated by reference and type, each cell the
//!   fixed-point sum of their weights, and the cells, in the order of
//!   reference and then type, are compared by
//!   [`epistat_sequences::partition_agreement`] with the reference first.
//!   The reference may be the types of a fit of other sequences of the same
//!   people, such as a longer window, read from that call's `assignment`
//!   rows.
//!
//! # The frame
//!
//! One row per person.
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `sequence` | text | one character per position, each character a state; every sequence has the same length |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of both bootstraps |
//! | `reference` | integer or text, optional | another partition of the people; null for a person outside it |
//!
//! The states are the characters that occur, in the order of their code
//! points. The families drawn are those of the frame, in the order of their
//! codes. The reference's labels are taken in their sorted order.
//!
//! # Number of types
//!
//! `k` is lowered to the number of distinct sequences when it exceeds it.
//! The stability is checked at `stability_types`, and the null models are
//! fitted at `null_types`; either, when empty, means `k - 1` (at least 2),
//! `k` and `k + 1`. A number of types above the number of distinct
//! sequences is skipped in every check.
//!
//! # Seeds
//!
//! The fit's restarts, and every refit's, draw from `seed` itself. The share
//! bootstrap's base seed is that of `slice` under `seed` by the rule of
//! [`crate::seed`], or `seed` without a slice, and replicate `r` draws from
//! `epistat_rng::replicate_seed(base, r)`. Stability replicate `r` draws its
//! family weights from the seed of `stability_slice` under `seed` with
//! replicate number `r`. The null models' base seed is that of `null_slice`
//! under `seed`, or `seed` without one, and null replicate `r` of every
//! model and number of types draws its null and seeds its fit with
//! `epistat_rng::replicate_seed(base, r)`.
//!
//! # The result
//!
//! Rows of up to seven parts, marked by `part`, in this order. A column that
//! does not belong to a part is null there.
//!
//! - `type`, one per type: `type` (from 0), `medoid` (the sequence of the
//!   type's medoid), `weight` (the summed weight of the type),
//!   `exposed_weight` and `comparator_weight`, `exposed_share` and
//!   `comparator_share` (percent), `difference`, `lower` and `upper` (the
//!   percentile interval of the share bootstrap, type 7 of Hyndman and Fan
//!   at `level`, over the replicates in which the difference is defined,
//!   null with fewer than three), `replicates`, and the fit's `k`,
//!   `silhouette` (null where undefined), `iterations` and `converged`.
//! - `stability`, one per number of types checked: `k`, `replicates` (those
//!   with a defined index), `degenerate`, `mean_adjusted_rand`,
//!   `min_adjusted_rand` and `mean_share_agreeing`.
//! - `null`, one per number of types and null model: `k`, `null_model`,
//!   `silhouette` (the observed), `null_mean`, `null_sd`, `null_max`,
//!   `p_value`, `replicates` (those not degenerate), `degenerate` and
//!   `exceeds_every_replicate`. The statistics are null without a replicate,
//!   the standard deviation also with one, and the p-value and the
//!   comparison when the observed silhouette is undefined.
//! - `quality`, one per number of types: `k`, `silhouette`,
//!   `smallest_share` (a fraction, null without weight), `iterations` and
//!   `converged`.
//! - `distance`, one with `sensitivity_distance`: `k`, `distance`,
//!   `silhouette`, `iterations`, `converged`, `distinct_sequences`,
//!   `adjusted_rand` and `share_agreeing`.
//! - `agreement`, one with a `reference` column: `adjusted_rand`,
//!   `share_agreeing` and `people`, the rows with a reference. Both measures
//!   are null where undefined, as when no row has a reference.
//! - `assignment`, one per row of the frame when `assignments` is true:
//!   `row` (from 0) and `type`.
//!
//! No rows when there are fewer than two distinct sequences.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, Level, Seed};
use epistat_sequences::typology::Validation;
use epistat_sequences::{
    Agreement, Distance, FitSettings, NullModel, People, SequenceSet, Typology, fit_typology,
    null_silhouettes, partition_agreement, typology_report,
};
use epistat_stats::sum::compensated;
use epistat_stats::sum::decimal::FixedPoint;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The number of types.
    pub k: u32,
    /// The distance: `hamming`, `dhd` (dynamic Hamming) or `om` (optimal
    /// matching).
    pub distance: String,
    /// Replicates of the share bootstrap; 0 for none.
    pub replicates: u32,
    /// The root seed: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the intervals, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seed the share bootstrap takes.
    pub slice: Option<String>,
    /// Replicates of the stability check; 0 for none.
    #[serde(default)]
    pub stability_replicates: u32,
    /// The slice whose seeds the stability replicates take.
    #[serde(default = "stability_slice")]
    pub stability_slice: String,
    /// The numbers of types whose stability is checked.
    #[serde(default)]
    pub stability_types: Vec<u32>,
    /// Replicates of each null model; 0 for none.
    #[serde(default)]
    pub null_replicates: u32,
    /// The numbers of types the null models are fitted at.
    #[serde(default)]
    pub null_types: Vec<u32>,
    /// The slice whose seed the null models take; the root seed without one.
    pub null_slice: Option<String>,
    /// The numbers of types whose fit quality is reported.
    #[serde(default)]
    pub quality_types: Vec<u32>,
    /// A second distance to refit the typology under.
    pub sensitivity_distance: Option<String>,
    /// Whether the result gives each row's type.
    #[serde(default)]
    pub assignments: bool,
    /// The restarts of each fit.
    #[serde(default = "restarts")]
    pub restarts: u32,
    /// The cap on the iterations of each restart.
    #[serde(default = "max_iterations")]
    pub max_iterations: u32,
    /// The decimals of the fixed-point sums of weights.
    #[serde(default = "places")]
    pub places: u32,
}

fn stability_slice() -> String {
    "typology_stability".to_owned()
}

const fn restarts() -> u32 {
    10
}

const fn max_iterations() -> u32 {
    25
}

const fn places() -> u32 {
    15
}

/// The names of the null models, in the order of [`NullModel::ALL`].
const NULL_MODELS: [&str; 4] = [
    "state_independence",
    "first_order_markov",
    "randomised_sequencing",
    "randomised_duration",
];

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: fewer than two types, an unknown distance, no
    /// restart or iteration, a check of fewer than two types, a level
    /// outside (0, 1) and places above 22.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        if params.k < 2 {
            return Err(Error::input(
                "parameter k: a typology has two types or more",
            ));
        }
        for (key, name) in [
            ("distance", Some(&params.distance)),
            ("sensitivity_distance", params.sensitivity_distance.as_ref()),
        ] {
            if let Some(name) = name {
                Distance::named(name).map_err(|_| {
                    Error::input(format!(
                        "parameter {key}: \"{name}\" is not hamming, dhd or om"
                    ))
                })?;
            }
        }
        if params.restarts == 0 || params.max_iterations == 0 {
            return Err(Error::input(
                "parameter restarts and max_iterations: each must be 1 or more",
            ));
        }
        for (key, types) in [
            ("stability_types", &params.stability_types),
            ("null_types", &params.null_types),
            ("quality_types", &params.quality_types),
        ] {
            if let Some(k) = types.iter().find(|&&k| k < 2) {
                return Err(Error::input(format!(
                    "parameter {key}: {k} is fewer than two types"
                )));
            }
        }
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        FixedPoint::new(params.places)
            .map_err(|error| Error::input(format!("parameter places: {error}")))?;
        Ok(params)
    }
}

fn count(n: usize) -> i64 {
    i64::try_from(n).expect("counts fit an i64")
}

fn index(i: usize) -> u32 {
    u32::try_from(i).expect("positions fit a u32")
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "used as a map_err adapter, which passes the error by value"
)]
fn input(error: epistat_sequences::Error) -> Error {
    Error::input(error.to_string())
}

/// The numbers of types asked for, or `k - 1` (at least 2), `k` and
/// `k + 1` when none are.
fn types_or_neighbours(asked: &[u32], k: usize) -> Vec<usize> {
    if asked.is_empty() {
        [k.saturating_sub(1).max(2), k, k + 1]
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        asked.iter().map(|&t| t as usize).collect()
    }
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], sequences of
/// different lengths or of more than 256 states, a weight that is negative
/// or not finite, and the errors of [`typology_report`].
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let sequences = frame::levels(batch, "sequence")?;
    let weight = match batch.column_by_name("weight") {
        Some(_) => frame::f64s(batch, "weight")?.into_owned(),
        None => vec![1.0; batch.num_rows()],
    };
    let exposed = frame::bools(batch, "exposed")?;
    let family = frame::clusters(batch, "family")?;
    let reference = match batch.column_by_name("reference") {
        Some(_) => Some(frame::group_levels(batch, "reference")?.0),
        None => None,
    };
    let used: BTreeSet<usize> = sequences.codes.iter().map(|&c| c as usize).collect();
    if used.len() < 2 {
        return Ok(Table::default().finish());
    }
    let labels: Vec<Vec<char>> = sequences
        .labels
        .iter()
        .map(|label| label.chars().collect())
        .collect();
    let length = labels[0].len();
    if let Some(other) = used.iter().find(|&&c| labels[c].len() != length) {
        return Err(Error::input(format!(
            "column sequence: \"{}\" has {} positions where another has {length}",
            sequences.labels[*other],
            labels[*other].len()
        )));
    }
    let states: Vec<char> = used
        .iter()
        .flat_map(|&c| labels[c].iter().copied())
        .collect::<BTreeSet<char>>()
        .into_iter()
        .collect();
    if states.len() > 256 || length == 0 {
        return Err(Error::input(format!(
            "column sequence: {} states in sequences of {length} positions; a sequence needs a \
             position and at most 256 states",
            states.len()
        )));
    }
    let rank = |c: char| u8::try_from(states.binary_search(&c).unwrap_or_default()).unwrap_or(0);
    let encoded: Vec<u8> = sequences
        .codes
        .iter()
        .flat_map(|&code| labels[code as usize].iter().map(|&c| rank(c)))
        .collect();
    let mut codes: Vec<u32> = family.to_vec();
    codes.sort_unstable();
    codes.dedup();
    let cluster: Vec<u32> = family
        .iter()
        .map(|&f| index(codes.partition_point(|&c| c < f)))
        .collect();

    let set = SequenceSet::new(&encoded, length, states.len(), None).map_err(input)?;
    let people = People::new(&set, &weight, &cluster, &exposed).map_err(input)?;
    let k = (params.k as usize).min(used.len());
    let distance = Distance::named(&params.distance).map_err(input)?;
    let settings = FitSettings {
        restarts: params.restarts as usize,
        max_iterations: params.max_iterations as usize,
        ..FitSettings::new(distance, k)
    };
    let share_seed = match &params.slice {
        Some(slice) => slice_seed(params.seed, slice, 0),
        None => params.seed,
    };
    let sums = FixedPoint::new(params.places)
        .map_err(|error| Error::input(format!("parameter places: {error}")))?;
    let validation = Validation {
        shares: Bootstrap::new(params.replicates as usize, Seed(share_seed)),
        stability: (0..u64::from(params.stability_replicates))
            .map(|r| Seed(slice_seed(params.seed, &params.stability_slice, r)))
            .collect(),
        stability_types: types_or_neighbours(&params.stability_types, k),
        ..Validation::new(sums)
    };
    let report =
        typology_report(&people, &settings, Seed(params.seed), &validation).map_err(input)?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;

    let mut table = Table::default();
    let attempt = &report.typology.attempt;
    for (t, share) in report.shares.iter().enumerate() {
        let medoid = report.distinct[attempt.medoids[t] as usize] as usize;
        let medoid: String = labels[sequences.codes[medoid] as usize].iter().collect();
        let draws: Vec<f64> = share.draws.iter().flatten().copied().collect();
        let (lower, upper) = interval(&draws, level);
        let row = table.row("type");
        row.type_ = Some(count(t));
        row.medoid = Some(medoid);
        row.weight = Some(report.weight_by_type[t]);
        row.exposed_weight = Some(share.weight[0]);
        row.comparator_weight = Some(share.weight[1]);
        row.exposed_share = share.share[0];
        row.comparator_share = share.share[1];
        row.difference = share.difference;
        row.lower = lower;
        row.upper = upper;
        row.replicates = Some(count(draws.len()));
        row.k = Some(count(k));
        row.silhouette = report.typology.silhouette;
        row.iterations = Some(count(attempt.iterations));
        row.converged = Some(attempt.converged);
    }
    for entry in &report.stability {
        let row = table.row("stability");
        row.replicates = Some(count(entry.replicates));
        row.k = Some(count(entry.k));
        row.degenerate = Some(count(entry.degenerate));
        row.mean_rand = entry.mean_adjusted_rand;
        row.min_rand = entry.min_adjusted_rand;
        row.mean_agreeing = entry.mean_share_agreeing;
    }

    // The distinct sequences in the order the typology fitted them, which
    // every refit fits again.
    let distinct: Vec<u8> = report
        .distinct
        .iter()
        .flat_map(|&person| set.at(person as usize).iter().copied())
        .collect();
    let fitted = SequenceSet::new(&distinct, length, states.len(), None).map_err(input)?;
    let mut fits = Refits {
        fitted: &fitted,
        weights: &report.weights,
        settings: &settings,
        seed: Seed(params.seed),
        by_k: BTreeMap::from([(k, report.typology.clone())]),
    };
    if params.null_replicates > 0 {
        let null_seed = match &params.null_slice {
            Some(slice) => slice_seed(params.seed, slice, 0),
            None => params.seed,
        };
        let bootstrap = Bootstrap::new(params.null_replicates as usize, Seed(null_seed));
        for t in types_or_neighbours(&params.null_types, k) {
            if t > used.len() {
                continue;
            }
            let observed = fits.at(t)?.silhouette;
            let at = FitSettings {
                k: t,
                ..settings.clone()
            };
            for (model, name) in NullModel::ALL.into_iter().zip(NULL_MODELS) {
                let drawn =
                    null_silhouettes(&set, &weight, model, &at, bootstrap).map_err(input)?;
                let summary = NullSummary::of(&drawn, observed);
                let row = table.row("null");
                row.k = Some(count(t));
                row.null_model = Some(name);
                row.silhouette = observed;
                row.null_mean = summary.mean;
                row.null_sd = summary.sd;
                row.null_max = summary.max;
                row.p_value = summary.p_value;
                row.replicates = Some(count(summary.replicates));
                row.degenerate = Some(count(drawn.len() - summary.replicates));
                row.exceeds = summary.exceeds;
            }
        }
    }
    for &t in &params.quality_types {
        let t = t as usize;
        if t > used.len() {
            continue;
        }
        let (silhouette, iterations, converged) = {
            let fit = fits.at(t)?;
            (
                fit.silhouette,
                fit.attempt.iterations,
                fit.attempt.converged,
            )
        };
        let by_type = fits.weight_by_type(t);
        let total = compensated(by_type.iter().copied());
        let smallest = by_type.iter().copied().fold(f64::INFINITY, f64::min);
        let row = table.row("quality");
        row.k = Some(count(t));
        row.silhouette = silhouette;
        row.smallest_share = (total > 0.0).then(|| smallest / total);
        row.iterations = Some(count(iterations));
        row.converged = Some(converged);
    }
    if let Some(name) = &params.sensitivity_distance {
        let other = FitSettings {
            distance: Distance::named(name).map_err(input)?,
            ..settings.clone()
        };
        let refit =
            fit_typology(&fitted, &report.weights, &other, Seed(params.seed)).map_err(input)?;
        let agreement = partition_agreement(
            &report.typology.attempt.labels,
            &refit.attempt.labels,
            &report.weights,
        )
        .map_err(input)?;
        let row = table.row("distance");
        row.k = Some(count(k));
        row.distance = Some(other.distance.name());
        row.silhouette = refit.silhouette;
        row.iterations = Some(count(refit.attempt.iterations));
        row.converged = Some(refit.attempt.converged);
        row.distinct = Some(count(report.weights.len()));
        row.adjusted_rand = agreement.adjusted_rand;
        row.share_agreeing = agreement.share_agreeing;
    }
    if let Some(reference) = &reference {
        let (agreement, people) = against_reference(reference, &report.types, &weight, sums)?;
        let row = table.row("agreement");
        row.adjusted_rand = agreement.adjusted_rand;
        row.share_agreeing = agreement.share_agreeing;
        row.people = Some(count(people));
    }
    if params.assignments {
        for (r, &t) in report.types.iter().enumerate() {
            let row = table.row("assignment");
            row.row = Some(count(r));
            row.type_ = Some(i64::from(t));
        }
    }
    Ok(table.finish())
}

/// The fits of the distinct sequences at each number of types, each made
/// once.
struct Refits<'a> {
    /// The distinct sequences, in the order the typology fitted them.
    fitted: &'a SequenceSet<'a>,
    weights: &'a [f64],
    settings: &'a FitSettings,
    seed: Seed,
    by_k: BTreeMap<usize, Typology>,
}

impl Refits<'_> {
    fn at(&mut self, k: usize) -> Result<&Typology> {
        if !self.by_k.contains_key(&k) {
            let at = FitSettings {
                k,
                ..self.settings.clone()
            };
            let fit = fit_typology(self.fitted, self.weights, &at, self.seed).map_err(input)?;
            self.by_k.insert(k, fit);
        }
        Ok(&self.by_k[&k])
    }

    /// The summed weight of each type of the fit at `k`, added in the order
    /// fitted.
    fn weight_by_type(&self, k: usize) -> Vec<f64> {
        let mut by_type = vec![0.0; k];
        for (&weight, &label) in self.weights.iter().zip(&self.by_k[&k].attempt.labels) {
            by_type[label as usize] += weight;
        }
        by_type
    }
}

/// The summary of one null model's silhouettes against the observed one.
struct NullSummary {
    replicates: usize,
    mean: Option<f64>,
    sd: Option<f64>,
    max: Option<f64>,
    p_value: Option<f64>,
    exceeds: Option<bool>,
}

impl NullSummary {
    fn of(drawn: &[Option<f64>], observed: Option<f64>) -> Self {
        let values: Vec<f64> = drawn.iter().flatten().copied().collect();
        let n = values.len();
        if n == 0 {
            return Self {
                replicates: 0,
                mean: None,
                sd: None,
                max: None,
                p_value: None,
                exceeds: None,
            };
        }
        let mean = compensated(values.iter().copied()) / n as f64;
        let sd = (n > 1).then(|| {
            let squares = compensated(values.iter().map(|&v| (v - mean) * (v - mean)));
            (squares / (n - 1) as f64).sqrt()
        });
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let at_least = |observed: f64| values.iter().filter(|&&v| v >= observed).count();
        Self {
            replicates: n,
            mean: Some(mean),
            sd,
            max: Some(max),
            p_value: observed.map(|o| (1 + at_least(o)) as f64 / (1 + n) as f64),
            exceeds: observed.map(|o| o > max),
        }
    }
}

/// The agreement of the types with the reference over the rows that have
/// one, and the number of those rows.
fn against_reference(
    reference: &[Option<u32>],
    types: &[u32],
    weight: &[f64],
    sums: FixedPoint,
) -> Result<(Agreement, usize)> {
    let sum = |error: epistat_stats::Error| Error::input(format!("column weight: {error}"));
    let mut cells: BTreeMap<(u32, u32), i128> = BTreeMap::new();
    let mut people = 0;
    for ((&reference, &t), &w) in reference.iter().zip(types).zip(weight) {
        if let Some(reference) = reference {
            people += 1;
            sums.add(cells.entry((reference, t)).or_insert(0), w)
                .map_err(sum)?;
        }
    }
    let (mut first, mut second, mut weights) = (vec![], vec![], vec![]);
    for ((a, b), total) in cells {
        first.push(a);
        second.push(b);
        weights.push(sums.value(total).map_err(sum)?);
    }
    let agreement = partition_agreement(&first, &second, &weights).map_err(input)?;
    Ok((agreement, people))
}

/// One row of the result; a value its part does not have stays `None`.
#[derive(Default)]
struct Entry {
    part: &'static str,
    type_: Option<i64>,
    medoid: Option<String>,
    weight: Option<f64>,
    exposed_weight: Option<f64>,
    comparator_weight: Option<f64>,
    exposed_share: Option<f64>,
    comparator_share: Option<f64>,
    difference: Option<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    replicates: Option<i64>,
    k: Option<i64>,
    silhouette: Option<f64>,
    iterations: Option<i64>,
    converged: Option<bool>,
    degenerate: Option<i64>,
    mean_rand: Option<f64>,
    min_rand: Option<f64>,
    mean_agreeing: Option<f64>,
    null_model: Option<&'static str>,
    null_mean: Option<f64>,
    null_sd: Option<f64>,
    null_max: Option<f64>,
    p_value: Option<f64>,
    exceeds: Option<bool>,
    smallest_share: Option<f64>,
    distance: Option<&'static str>,
    distinct: Option<i64>,
    adjusted_rand: Option<f64>,
    share_agreeing: Option<f64>,
    people: Option<i64>,
    row: Option<i64>,
}

#[derive(Default)]
struct Table {
    rows: Vec<Entry>,
}

impl Table {
    fn row(&mut self, part: &'static str) -> &mut Entry {
        self.rows.push(Entry {
            part,
            ..Entry::default()
        });
        self.rows.last_mut().expect("a row was pushed")
    }

    fn finish(self) -> RecordBatch {
        let rows = &self.rows;
        let ints = |f: fn(&Entry) -> Option<i64>| -> ArrayRef {
            Arc::new(Int64Array::from(rows.iter().map(f).collect::<Vec<_>>()))
        };
        let doubles =
            |f: fn(&Entry) -> Option<f64>| frame::optional_f64s(rows.iter().map(f).collect());
        let flags = |f: fn(&Entry) -> Option<bool>| -> ArrayRef {
            Arc::new(BooleanArray::from(rows.iter().map(f).collect::<Vec<_>>()))
        };
        let texts = |f: fn(&Entry) -> Option<&str>| -> ArrayRef {
            Arc::new(StringArray::from(rows.iter().map(f).collect::<Vec<_>>()))
        };
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("part", texts(|r| Some(r.part))),
            ("type", ints(|r| r.type_)),
            ("medoid", texts(|r| r.medoid.as_deref())),
            ("weight", doubles(|r| r.weight)),
            ("exposed_weight", doubles(|r| r.exposed_weight)),
            ("comparator_weight", doubles(|r| r.comparator_weight)),
            ("exposed_share", doubles(|r| r.exposed_share)),
            ("comparator_share", doubles(|r| r.comparator_share)),
            ("difference", doubles(|r| r.difference)),
            ("lower", doubles(|r| r.lower)),
            ("upper", doubles(|r| r.upper)),
            ("replicates", ints(|r| r.replicates)),
            ("k", ints(|r| r.k)),
            ("silhouette", doubles(|r| r.silhouette)),
            ("iterations", ints(|r| r.iterations)),
            ("converged", flags(|r| r.converged)),
            ("degenerate", ints(|r| r.degenerate)),
            ("mean_adjusted_rand", doubles(|r| r.mean_rand)),
            ("min_adjusted_rand", doubles(|r| r.min_rand)),
            ("mean_share_agreeing", doubles(|r| r.mean_agreeing)),
            ("null_model", texts(|r| r.null_model)),
            ("null_mean", doubles(|r| r.null_mean)),
            ("null_sd", doubles(|r| r.null_sd)),
            ("null_max", doubles(|r| r.null_max)),
            ("p_value", doubles(|r| r.p_value)),
            ("exceeds_every_replicate", flags(|r| r.exceeds)),
            ("smallest_share", doubles(|r| r.smallest_share)),
            ("distance", texts(|r| r.distance)),
            ("distinct_sequences", ints(|r| r.distinct)),
            ("adjusted_rand", doubles(|r| r.adjusted_rand)),
            ("share_agreeing", doubles(|r| r.share_agreeing)),
            ("people", ints(|r| r.people)),
            ("row", ints(|r| r.row)),
        ];
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The estimator `sequence_typology`.
pub struct SequenceTypology;

impl Estimator for SequenceTypology {
    const KIND: &'static str = "sequence_typology";
    const SUMMARY: &'static str = "A typology of state sequences by k-medoids, the arms' shares of each type with a clustered bootstrap, and the checks of the typology.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("sequence", Type::Text),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::optional("reference", Type::Cluster),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("part", Type::Text),
        Column::required("type", Type::Integer),
        Column::required("medoid", Type::Text),
        Column::required("weight", Type::Double),
        Column::required("exposed_weight", Type::Double),
        Column::required("comparator_weight", Type::Double),
        Column::required("exposed_share", Type::Double),
        Column::required("comparator_share", Type::Double),
        Column::required("difference", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("replicates", Type::Integer),
        Column::required("k", Type::Integer),
        Column::required("silhouette", Type::Double),
        Column::required("iterations", Type::Integer),
        Column::required("converged", Type::Boolean),
        Column::required("degenerate", Type::Integer),
        Column::required("mean_adjusted_rand", Type::Double),
        Column::required("min_adjusted_rand", Type::Double),
        Column::required("mean_share_agreeing", Type::Double),
        Column::required("null_model", Type::Text),
        Column::required("null_mean", Type::Double),
        Column::required("null_sd", Type::Double),
        Column::required("null_max", Type::Double),
        Column::required("p_value", Type::Double),
        Column::required("exceeds_every_replicate", Type::Boolean),
        Column::required("smallest_share", Type::Double),
        Column::required("distance", Type::Text),
        Column::required("distinct_sequences", Type::Integer),
        Column::required("adjusted_rand", Type::Double),
        Column::required("share_agreeing", Type::Double),
        Column::required("people", Type::Integer),
        Column::required("row", Type::Integer),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
