//! The Kitagawa decomposition of the gap between the arms in a weighted mean,
//! by the levels of an intermediate variable, with the pairs cluster
//! bootstrap of its parts.
//!
//! With `p_E(l)` and `p_C(l)` the weighted shares of the exposed and the
//! comparators at level `l`, and `m_E(l)` and `m_C(l)` their weighted means,
//! the gap `sum p_E m_E - sum p_C m_C` splits, over the levels both arms
//! hold, into a composition part and a rate part, once at the comparators'
//! means as reference,
//!
//! ```text
//! composition = sum (p_E - p_C) m_C,      rate = sum p_E (m_E - m_C),
//! ```
//!
//! and once at the exposed means, `sum (p_E - p_C) m_E` and
//! `sum p_C (m_E - m_C)`. The levels one arm holds alone are what remains,
//! `unmatched`, so the three parts add to the gap. The decomposition is
//! [`epistat_epi::decomposition::kitagawa_totals`] and its bootstrap
//! [`epistat_epi::decomposition::kitagawa_cluster_bootstrap`]: each replicate
//! draws the clusters with replacement, sums their totals and decomposes
//! them, so the gap and both splits of a replicate come from one draw.
//!
//! # Sums
//!
//! The weight and the weighted value of each arm and level at the point are
//! fixed-point sums to `places` decimals ([`FixedPoint`]), so they do not
//! depend on the order of the rows. The totals of each cluster are the
//! correctly rounded sums of its rows' weights and weighted values in each
//! arm and level ([`epistat_stats::sum::exact_by_group`]), as Python's
//! `math.fsum` gives them, so they do not depend on the order of the rows
//! either.
//!
//! # The frame
//!
//! One row per person.
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `value` (the parameter) | double, integer or Boolean | the value averaged; a null marks a value that is not observed |
//! | `by` (the parameter) | integer, Boolean, text or factor | the level of the intermediate variable; a null is no level |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of the bootstrap: a code from 0, or a label |
//!
//! A row without an observed value or a level, or with a weight of 0, enters
//! no total. The clusters drawn are those of the rows that do, in the order
//! of their codes; a cluster with no such row is not drawn.
//!
//! # Seeds
//!
//! The base seed is `seed`, or with `slice` the seed of the slice under the
//! root `seed` by the rule of [`crate::seed`]. Replicate `r` draws from
//! `epistat_rng::replicate_seed(base, r)`.
//!
//! # The result
//!
//! Two rows, `reference` `comparator` and then `exposed`, with `gap`,
//! `composition`, `rate`, `unmatched`, `composition_share`, `levels` and
//! `unmatched_levels` (the levels both arms hold and those one arm holds),
//! `n_exposed` and `n_comparator` (the rows with a value and a level in each
//! arm), `dropped` (the rows without one of them, in either arm), the
//! percentile intervals `gap_lower` to `rate_upper` (type 7 of
//! Hyndman and Fan at `level`, of the replicates with a decomposition, null
//! with fewer than three) and `replicates` (those replicates).
//! `composition_share` is the composition part over the gap, null where the
//! gap is 0 or at most `cancellation` times `|composition| + |rate|`. No row
//! when the decomposition is undefined: an arm without weight, or a term that
//! is not finite.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, Classify, Concept, Level, Seed};
use epistat_epi::decomposition::{
    LevelDecomposition, LevelSplit, LevelTotals, composition_share, kitagawa_cluster_bootstrap,
    kitagawa_totals,
};
use epistat_stats::sum::decimal::FixedPoint;
use epistat_stats::sum::exact_by_group;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::mean_difference::{Rows, observed};
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The value column.
    pub value: String,
    /// The column of the intermediate variable's levels.
    pub by: String,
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
    /// How small the gap may be, relative to `|composition| + |rate|`,
    /// before the composition share is withheld.
    #[serde(default = "cancellation")]
    pub cancellation: f64,
    /// The decimals of the fixed-point sums at the point.
    #[serde(default = "places")]
    pub places: u32,
}

const fn cancellation() -> f64 {
    0.01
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
    /// out of its domain: a level outside (0, 1), a cancellation that is
    /// negative or not finite, and places above 22.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        if !(params.cancellation.is_finite() && params.cancellation >= 0.0) {
            return Err(Error::input(format!(
                "parameter cancellation: {} is not a finite number of 0 or more",
                params.cancellation
            )));
        }
        FixedPoint::new(params.places)
            .map_err(|error| Error::input(format!("parameter places: {error}")))?;
        Ok(params)
    }
}

/// The four totals of each level, as [`LevelTotals`] reads them.
struct Totals {
    weights: Vec<f64>,
    sums: Vec<f64>,
    reference_weights: Vec<f64>,
    reference_sums: Vec<f64>,
}

impl Totals {
    fn view(&self) -> LevelTotals<'_> {
        LevelTotals {
            weights: &self.weights,
            weighted_sums: &self.sums,
            reference_weights: &self.reference_weights,
            reference_weighted_sums: &self.reference_sums,
        }
    }
}

/// One split of a decomposition, read from it.
type Split = fn(&LevelDecomposition) -> &LevelSplit;

fn count(n: usize) -> i64 {
    i64::try_from(n).expect("counts fit an i64")
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value that is
/// not finite, a fixed-point total out of range, and per-cluster totals the
/// bootstrap refuses.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let values = observed(batch, &params.value)?;
    let (levels, labels) = frame::group_levels(batch, &params.by)?;
    let rows = Rows::read(batch)?;
    let sums = FixedPoint::new(params.places)
        .map_err(|error| Error::input(format!("parameter places: {error}")))?;
    let n_levels = labels.len();

    // Per level and arm the fixed-point totals of the point, the exposed
    // first; then the rows that enter them.
    let mut point = vec![[[0_i128; 2]; 2]; n_levels];
    let mut counts = [0_i64; 2];
    let mut dropped = 0_i64;
    let mut used = Vec::new();
    let overflow =
        |error: epistat_stats::Error| Error::input(format!("a fixed-point total: {error}"));
    for row in 0..batch.num_rows() {
        let (Some(value), Some(level)) = (values[row], levels[row]) else {
            dropped += 1;
            continue;
        };
        let arm = usize::from(!rows.exposed[row]);
        counts[arm] += 1;
        let weight = rows.weight[row];
        if weight <= 0.0 {
            continue;
        }
        let product = weight * value;
        let cell = &mut point[level as usize];
        sums.add(&mut cell[arm][0], weight).map_err(overflow)?;
        sums.add(&mut cell[arm][1], product).map_err(overflow)?;
        used.push((row, level as usize, arm, weight, product));
    }
    // The clusters are those of the rows used, numbered in the order of their
    // codes. Each cell's total in a cluster is the correctly rounded sum over
    // the cluster's rows in the cell.
    let mut codes: Vec<u32> = used.iter().map(|u| rows.family[u.0]).collect();
    codes.sort_unstable();
    codes.dedup();
    let cluster_of: Vec<u32> = used
        .iter()
        .map(|u| {
            // At most `u32::MAX + 1` distinct codes, so the position fits.
            let at = codes.partition_point(|&c| c < rows.family[u.0]);
            u32::try_from(at).unwrap_or(u32::MAX)
        })
        .collect();
    // Column `4 l + 2 a + p` holds part `p` (weight, weighted value) of arm
    // `a` at level `l`.
    let columns = exact_by_group(&cluster_of, codes.len(), 4 * n_levels, |i, out| {
        let (_, level, arm, weight, product) = used[i];
        out.fill(0.0);
        out[4 * level + 2 * arm] = weight;
        out[4 * level + 2 * arm + 1] = product;
    })
    .map_err(|error| Error::input(format!("a per-cluster total: {error}")))?;
    let mut columns = columns.into_iter();
    let mut by_cluster: Vec<[[Vec<f64>; 2]; 2]> = Vec::with_capacity(n_levels);
    while let (Some(w), Some(s), Some(rw), Some(rs)) = (
        columns.next(),
        columns.next(),
        columns.next(),
        columns.next(),
    ) {
        by_cluster.push([[w, s], [rw, rs]]);
    }
    let read = |level: usize, arm: usize, part: usize| sums.value(point[level][arm][part]);
    let totals = Totals {
        weights: (0..n_levels)
            .map(|l| read(l, 0, 0))
            .collect::<std::result::Result<_, _>>()
            .map_err(overflow)?,
        sums: (0..n_levels)
            .map(|l| read(l, 0, 1))
            .collect::<std::result::Result<_, _>>()
            .map_err(overflow)?,
        reference_weights: (0..n_levels)
            .map(|l| read(l, 1, 0))
            .collect::<std::result::Result<_, _>>()
            .map_err(overflow)?,
        reference_sums: (0..n_levels)
            .map(|l| read(l, 1, 1))
            .collect::<std::result::Result<_, _>>()
            .map_err(overflow)?,
    };
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let mut table = Table::default();
    if n_levels == 0 {
        return Ok(table.finish());
    }
    let decomposition = match kitagawa_totals(totals.view()) {
        Ok(decomposition) => decomposition,
        Err(error) if error.code() == Concept::Undefined => return Ok(table.finish()),
        Err(error) => return Err(error.into()),
    };
    let replicates: Vec<Option<LevelDecomposition>> = if params.replicates > 0 {
        let views: Vec<LevelTotals<'_>> = by_cluster
            .iter()
            .map(|[exposed, comparator]| LevelTotals {
                weights: &exposed[0],
                weighted_sums: &exposed[1],
                reference_weights: &comparator[0],
                reference_weighted_sums: &comparator[1],
            })
            .collect();
        let base = match &params.slice {
            Some(slice) => slice_seed(params.seed, slice, 0),
            None => params.seed,
        };
        kitagawa_cluster_bootstrap(
            totals.view(),
            &views,
            Bootstrap::new(params.replicates as usize, Seed(base)),
        )?
        .replicates
    } else {
        Vec::new()
    };
    let defined = replicates.iter().flatten().count();
    let splits: [(&str, Split); 2] = [
        ("comparator", LevelDecomposition::at_reference_rates),
        ("exposed", LevelDecomposition::at_own_rates),
    ];
    for (reference, pick) in splits {
        let split = pick(&decomposition);
        let limits = |of: &dyn Fn(&LevelDecomposition) -> f64| {
            let draws: Vec<f64> = replicates.iter().flatten().map(of).collect();
            interval(&draws, level)
        };
        table.reference.push(reference);
        table.gap.push(Some(decomposition.gap()));
        table.composition.push(Some(split.composition));
        table.rate.push(Some(split.rate));
        table.unmatched.push(Some(split.unmatched));
        table.share.push(composition_share(
            decomposition.gap(),
            split,
            params.cancellation,
        ));
        table.levels.push(count(decomposition.shared()));
        table
            .unmatched_levels
            .push(count(decomposition.unmatched()));
        table.n_exposed.push(counts[0]);
        table.n_comparator.push(counts[1]);
        table.dropped.push(dropped);
        table.gap_limits.push(limits(&LevelDecomposition::gap));
        table
            .composition_limits
            .push(limits(&|d| pick(d).composition));
        table.rate_limits.push(limits(&|d| pick(d).rate));
        table.replicates.push(count(defined));
    }
    Ok(table.finish())
}

#[derive(Default)]
struct Table {
    reference: Vec<&'static str>,
    gap: Vec<Option<f64>>,
    composition: Vec<Option<f64>>,
    rate: Vec<Option<f64>>,
    unmatched: Vec<Option<f64>>,
    share: Vec<Option<f64>>,
    levels: Vec<i64>,
    unmatched_levels: Vec<i64>,
    n_exposed: Vec<i64>,
    n_comparator: Vec<i64>,
    dropped: Vec<i64>,
    gap_limits: Vec<(Option<f64>, Option<f64>)>,
    composition_limits: Vec<(Option<f64>, Option<f64>)>,
    rate_limits: Vec<(Option<f64>, Option<f64>)>,
    replicates: Vec<i64>,
}

impl Table {
    fn finish(self) -> RecordBatch {
        let lower = |limits: &[(Option<f64>, Option<f64>)]| {
            frame::optional_f64s(limits.iter().map(|l| l.0).collect())
        };
        let upper = |limits: &[(Option<f64>, Option<f64>)]| {
            frame::optional_f64s(limits.iter().map(|l| l.1).collect())
        };
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("reference", Arc::new(StringArray::from(self.reference))),
            ("gap", frame::optional_f64s(self.gap)),
            ("composition", frame::optional_f64s(self.composition)),
            ("rate", frame::optional_f64s(self.rate)),
            ("unmatched", frame::optional_f64s(self.unmatched)),
            ("composition_share", frame::optional_f64s(self.share)),
            ("levels", Arc::new(Int64Array::from(self.levels))),
            (
                "unmatched_levels",
                Arc::new(Int64Array::from(self.unmatched_levels)),
            ),
            ("n_exposed", Arc::new(Int64Array::from(self.n_exposed))),
            (
                "n_comparator",
                Arc::new(Int64Array::from(self.n_comparator)),
            ),
            ("dropped", Arc::new(Int64Array::from(self.dropped))),
            ("gap_lower", lower(&self.gap_limits)),
            ("gap_upper", upper(&self.gap_limits)),
            ("composition_lower", lower(&self.composition_limits)),
            ("composition_upper", upper(&self.composition_limits)),
            ("rate_lower", lower(&self.rate_limits)),
            ("rate_upper", upper(&self.rate_limits)),
            ("replicates", Arc::new(Int64Array::from(self.replicates))),
        ];
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The estimator `kitagawa`.
pub struct Kitagawa;

impl Estimator for Kitagawa {
    const KIND: &'static str = "kitagawa";
    const SUMMARY: &'static str = "The Kitagawa decomposition of the gap between the arms in a weighted mean into composition, rate and unmatched parts, with a pairs cluster bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("<value>", Type::Number),
            Column::required("<by>", Type::Level),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("reference", Type::Text),
        Column::required("gap", Type::Double),
        Column::required("composition", Type::Double),
        Column::required("rate", Type::Double),
        Column::required("unmatched", Type::Double),
        Column::required("composition_share", Type::Double),
        Column::required("levels", Type::Integer),
        Column::required("unmatched_levels", Type::Integer),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("dropped", Type::Integer),
        Column::required("gap_lower", Type::Double),
        Column::required("gap_upper", Type::Double),
        Column::required("composition_lower", Type::Double),
        Column::required("composition_upper", Type::Double),
        Column::required("rate_lower", Type::Double),
        Column::required("rate_upper", Type::Double),
        Column::required("replicates", Type::Integer),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
