//! A typology of people's sequences of states, the share of each type in
//! each arm with the pairs cluster bootstrap of the difference, and the
//! stability of the typology under refits with random family weights.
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
//!
//! The states are the characters that occur, in the order of their code
//! points. The families drawn are those of the frame, in the order of their
//! codes.
//!
//! # Number of types
//!
//! `k` is lowered to the number of distinct sequences when it exceeds it.
//! The stability is checked at `stability_types`, or when that is empty at
//! `k - 1` (at least 2), `k` and `k + 1`, skipping any above the number of
//! distinct sequences.
//!
//! # Seeds
//!
//! The fit's restarts draw from `seed` itself. The share bootstrap's base
//! seed is that of `slice` under `seed` by the rule of [`crate::seed`], or
//! `seed` without a slice, and replicate `r` draws from
//! `epistat_rng::replicate_seed(base, r)`. Stability replicate `r` draws its
//! family weights from the seed of `stability_slice` under `seed` with
//! replicate number `r`.
//!
//! # The result
//!
//! Rows of two parts. `type` rows, one per type: `type` (from 0),
//! `medoid` (the sequence of the type's medoid), `weight` (the summed
//! weight of the type), `exposed_weight` and `comparator_weight`,
//! `exposed_share` and `comparator_share` (percent), `difference`, `lower`
//! and `upper` (the percentile interval of the share bootstrap, type 7 of
//! Hyndman and Fan at `level`, over the replicates in which the difference
//! is defined, null with fewer than three), `replicates`, and the fit's `k`,
//! `silhouette` (null where undefined), `iterations` and `converged`. Then
//! `stability` rows, one per number of types checked: `k`, `replicates`
//! (those with a defined index), `degenerate`, `mean_adjusted_rand`,
//! `min_adjusted_rand` and `mean_share_agreeing`. A column that does not
//! belong to a part is null there. No rows when there are fewer than two
//! distinct sequences.

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, Level, Seed};
use epistat_sequences::typology::Validation;
use epistat_sequences::{Distance, FitSettings, People, SequenceSet, typology_report};
use epistat_stats::sum::decimal::FixedPoint;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize)]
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

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: fewer than two types, an unknown distance, no
    /// restart or iteration, a stability check of fewer than two types, a
    /// level outside (0, 1) and places above 22.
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
        Distance::named(&params.distance).map_err(|_| {
            Error::input(format!(
                "parameter distance: \"{}\" is not hamming, dhd or om",
                params.distance
            ))
        })?;
        if params.restarts == 0 || params.max_iterations == 0 {
            return Err(Error::input(
                "parameter restarts and max_iterations: each must be 1 or more",
            ));
        }
        if let Some(k) = params.stability_types.iter().find(|&&k| k < 2) {
            return Err(Error::input(format!(
                "parameter stability_types: {k} is fewer than two types"
            )));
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

    let input = |error: epistat_sequences::Error| Error::input(error.to_string());
    let set = SequenceSet::new(&encoded, length, states.len(), None).map_err(input)?;
    let people = People::new(&set, &weight, &cluster, &exposed).map_err(input)?;
    let k = (params.k as usize).min(used.len());
    let distance = Distance::named(&params.distance).map_err(input)?;
    let settings = FitSettings {
        restarts: params.restarts as usize,
        max_iterations: params.max_iterations as usize,
        ..FitSettings::new(distance, k)
    };
    let stability_types: Vec<usize> = if params.stability_types.is_empty() {
        [k.saturating_sub(1).max(2), k, k + 1]
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        params.stability_types.iter().map(|&t| t as usize).collect()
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
        stability_types,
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
        table.part.push("type");
        table.type_.push(Some(count(t)));
        table.medoid.push(Some(medoid));
        table.weight.push(Some(report.weight_by_type[t]));
        table.exposed_weight.push(Some(share.weight[0]));
        table.comparator_weight.push(Some(share.weight[1]));
        table.exposed_share.push(share.share[0]);
        table.comparator_share.push(share.share[1]);
        table.difference.push(share.difference);
        table.lower.push(lower);
        table.upper.push(upper);
        table.replicates.push(Some(count(draws.len())));
        table.k.push(Some(count(k)));
        table.silhouette.push(report.typology.silhouette);
        table.iterations.push(Some(count(attempt.iterations)));
        table.converged.push(Some(attempt.converged));
        table.degenerate.push(None);
        table.mean_rand.push(None);
        table.min_rand.push(None);
        table.mean_agreeing.push(None);
    }
    for entry in &report.stability {
        table.part.push("stability");
        table.type_.push(None);
        table.medoid.push(None);
        for column in [
            &mut table.weight,
            &mut table.exposed_weight,
            &mut table.comparator_weight,
            &mut table.exposed_share,
            &mut table.comparator_share,
            &mut table.difference,
            &mut table.lower,
            &mut table.upper,
            &mut table.silhouette,
        ] {
            column.push(None);
        }
        table.replicates.push(Some(count(entry.replicates)));
        table.k.push(Some(count(entry.k)));
        table.iterations.push(None);
        table.converged.push(None);
        table.degenerate.push(Some(count(entry.degenerate)));
        table.mean_rand.push(entry.mean_adjusted_rand);
        table.min_rand.push(entry.min_adjusted_rand);
        table.mean_agreeing.push(entry.mean_share_agreeing);
    }
    Ok(table.finish())
}

#[derive(Default)]
struct Table {
    part: Vec<&'static str>,
    type_: Vec<Option<i64>>,
    medoid: Vec<Option<String>>,
    weight: Vec<Option<f64>>,
    exposed_weight: Vec<Option<f64>>,
    comparator_weight: Vec<Option<f64>>,
    exposed_share: Vec<Option<f64>>,
    comparator_share: Vec<Option<f64>>,
    difference: Vec<Option<f64>>,
    lower: Vec<Option<f64>>,
    upper: Vec<Option<f64>>,
    replicates: Vec<Option<i64>>,
    k: Vec<Option<i64>>,
    silhouette: Vec<Option<f64>>,
    iterations: Vec<Option<i64>>,
    converged: Vec<Option<bool>>,
    degenerate: Vec<Option<i64>>,
    mean_rand: Vec<Option<f64>>,
    min_rand: Vec<Option<f64>>,
    mean_agreeing: Vec<Option<f64>>,
}

impl Table {
    fn finish(self) -> RecordBatch {
        let ints = |values: Vec<Option<i64>>| -> ArrayRef { Arc::new(Int64Array::from(values)) };
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("part", Arc::new(StringArray::from(self.part))),
            ("type", ints(self.type_)),
            ("medoid", Arc::new(StringArray::from(self.medoid))),
            ("weight", frame::optional_f64s(self.weight)),
            ("exposed_weight", frame::optional_f64s(self.exposed_weight)),
            (
                "comparator_weight",
                frame::optional_f64s(self.comparator_weight),
            ),
            ("exposed_share", frame::optional_f64s(self.exposed_share)),
            (
                "comparator_share",
                frame::optional_f64s(self.comparator_share),
            ),
            ("difference", frame::optional_f64s(self.difference)),
            ("lower", frame::optional_f64s(self.lower)),
            ("upper", frame::optional_f64s(self.upper)),
            ("replicates", ints(self.replicates)),
            ("k", ints(self.k)),
            ("silhouette", frame::optional_f64s(self.silhouette)),
            ("iterations", ints(self.iterations)),
            ("converged", Arc::new(BooleanArray::from(self.converged))),
            ("degenerate", ints(self.degenerate)),
            ("mean_adjusted_rand", frame::optional_f64s(self.mean_rand)),
            ("min_adjusted_rand", frame::optional_f64s(self.min_rand)),
            (
                "mean_share_agreeing",
                frame::optional_f64s(self.mean_agreeing),
            ),
        ];
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}
