//! Totals of columns over people, and one total as a share of another, under
//! the pairs cluster bootstrap.
//!
//! Some statements are about a sum and not a mean: how many more of the
//! exposed have an outcome than their comparison predicts, which part of that
//! excess one group of them carries, which part of everyone with the outcome
//! is exposed. Each is a sum of terms the caller forms, or a quotient of two.
//!
//! # An excess and its parts
//!
//! For exposed people with outcome `y` and comparators with weight `w`, the
//! excess is the total of a column holding `y` for an exposed person and
//! `-w y` for a comparator. For the part of a group `g`, the column holds `y`
//! for the exposed of `g`, `-w y p` for a comparator in whose stratum a share
//! `p` of the exposed belong to `g`, and a null for everyone else. The columns
//! of groups that divide the exposed add to that of all of them, and a share
//! of two such totals is the part of the excess the group carries.
//!
//! # Estimates and draws
//!
//! A total is the correctly rounded sum of the observed values of its column.
//! A replicate draws as many clusters as the frame has, with replacement, and
//! counts a cluster's sum as often as it was drawn, by
//! [`epistat_inference::bootstrap::cluster_totals`]. Every total of a call
//! reads the same draws, and a share is formed replicate by replicate by
//! [`epistat_inference::bootstrap::Replicated::share`], undefined where the
//! second total is 0. Weights in the terms are held fixed. The interval is the
//! percentile interval, type 7 of Hyndman and Fan at `level`, of the defined
//! draws, null with fewer than three.
//!
//! The base seed is `seed`, or with `slice` the seed of the slice under the
//! root `seed` by the rule of [`crate::seed`], and replicate `r` is seeded
//! with `epistat_rng::replicate_seed(base, r)`.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | each of `values` | double, integer or Boolean | the term of the row; a null marks a row outside the total |
//! | `exposed` | Boolean | the arm, read for the counts |
//! | `family` | integer or text | the cluster of the bootstrap: a code from 0, or a label |
//!
//! A row outside every total keeps its cluster in the draw.
//!
//! # The result
//!
//! In the long convention of [`crate::estimator`]: the totals in the order of
//! `values`, with `part` `total`, then the shares in their order, with `part`
//! `share`, each named in `value`. `n_exposed` and `n_comparator` are the rows
//! of each arm in the total, and `n_nonzero_exposed` and
//! `n_nonzero_comparator` those whose term is not 0, so the people with an
//! outcome of 0 or 1. They are null on a share. `replicates` is the number of
//! defined draws, and `draws` holds them with `draws = true`.

use arrow_array::RecordBatch;
use epistat_core::{Bootstrap, Level, Seed};
use epistat_inference::bootstrap::{Replicated, cluster_totals};
use epistat_stats::sum::{exact, exact_by_group};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::descriptives::distinct;
use crate::error::{Error, Result};
use crate::estimator::{
    Column, Convention, Estimator, Frames, Input, LongRow, LongRows, ROWS, Type, read_params,
};
use crate::frame;
use crate::mean_difference::observed;
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The columns summed.
    pub values: Vec<String>,
    /// Totals as shares of other totals.
    #[serde(default)]
    pub shares: Vec<Share>,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draws: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The slice whose seed the draws take.
    pub slice: Option<String>,
    /// The coverage of the intervals, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
}

/// One total as a share of another.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Share {
    /// The name of the share in the result.
    pub key: String,
    /// The two columns of `values`: the total, and the one it is a share of.
    pub of: [String; 2],
}

/// The estimator `totals`.
pub struct Totals;

impl Estimator for Totals {
    const KIND: &'static str = "totals";
    const SUMMARY: &'static str = "Totals of columns over people, and totals as shares of other \
        totals, under the pairs cluster bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("<values>", Type::Number),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("part", Type::Text),
        Column::required("value", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("n_nonzero_exposed", Type::Integer),
        Column::required("n_nonzero_comparator", Type::Integer),
        Column::required("replicates", Type::Integer),
        Column::required("draws", Type::Doubles),
    ];
    const CONVENTION: Convention = Convention::Long;
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        if params.values.is_empty() {
            return Err(Error::input("parameter values: names no column"));
        }
        distinct("values", &params.values)?;
        let keys: Vec<String> = params.shares.iter().map(|share| share.key.clone()).collect();
        distinct("shares", &keys)?;
        for (i, share) in params.shares.iter().enumerate() {
            if let Some(unknown) = share.of.iter().find(|name| !params.values.contains(name)) {
                return Err(Error::input(format!(
                    "parameter shares[{i}]: \"{unknown}\" is not one of values"
                )));
            }
        }
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        Ok(params)
    }

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], and a value that is
/// not finite.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let exposed = frame::bools(batch, "exposed")?;
    let family = frame::clusters(batch, "family")?;
    let columns: Vec<Vec<Option<f64>>> = params
        .values
        .iter()
        .map(|name| observed(batch, name))
        .collect::<Result<_>>()?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let totals = totals(&columns, &family, params)?;

    let mut out = LongRows::new(
        &["part", "value"],
        &[
            "n_exposed",
            "n_comparator",
            "n_nonzero_exposed",
            "n_nonzero_comparator",
            "replicates",
        ],
    );
    let mut push = |part: &str, value: &str, total: &Replicated, counts: [Option<i64>; 4]| {
        let defined: Vec<f64> = total.defined().collect();
        let (lower, upper) = match total.point() {
            Some(_) => interval(&defined, level),
            None => (None, None),
        };
        let mut all = counts.to_vec();
        all.push(i64::try_from(defined.len()).ok());
        out.push(LongRow {
            identity: vec![Some(part.to_owned()), Some(value.to_owned())],
            estimate: total.point(),
            lower,
            upper,
            counts: all,
            draws: (params.draws && !total.draws().is_empty()).then(|| total.draws().to_vec()),
        });
    };
    for ((name, column), total) in params.values.iter().zip(&columns).zip(&totals) {
        let count = |arm: bool, keep: fn(f64) -> bool| {
            let in_total = column.iter().zip(&exposed);
            let n = in_total
                .filter(|&(term, &exposed)| exposed == arm && term.is_some_and(keep))
                .count();
            i64::try_from(n).ok()
        };
        let counts = [
            count(true, |_| true),
            count(false, |_| true),
            count(true, |term| term != 0.0),
            count(false, |term| term != 0.0),
        ];
        push("total", name, total, counts);
    }
    for share in &params.shares {
        let [part, whole] = share.of.each_ref().map(|name| {
            params
                .values
                .iter()
                .position(|value| value == name)
                .map_or_else(Replicated::undefined, |at| totals[at].clone())
        });
        let value = part
            .share(&whole)
            .map_err(|error| Error::input(error.to_string()))?;
        push("share", &share.key, &value, [None; 4]);
    }
    Ok(out.finish())
}

/// The total of each column, with its draws over the clusters of `family`.
fn totals(
    columns: &[Vec<Option<f64>>],
    family: &[u32],
    params: &Params,
) -> Result<Vec<Replicated>> {
    let clusters = family.iter().max().map_or(0, |&last| last as usize + 1);
    let term = |column: &[Option<f64>], row: usize| column[row].unwrap_or(0.0);
    let sums = exact_by_group(family, clusters, columns.len(), |row, out| {
        for (slot, column) in out.iter_mut().zip(columns) {
            *slot = term(column, row);
        }
    })
    .map_err(|error| Error::input(error.to_string()))?;
    let base = params
        .slice
        .as_ref()
        .map_or(params.seed, |slice| slice_seed(params.seed, slice, 0));
    let views: Vec<&[f64]> = sums.iter().map(Vec::as_slice).collect();
    let resampled = cluster_totals(
        &views,
        Bootstrap::new(params.replicates as usize, Seed(base)),
    )
    .map_err(|error| Error::input(error.to_string()))?;
    Ok(columns
        .iter()
        .enumerate()
        .map(|(c, column)| {
            let draws = resampled.chunks(columns.len()).map(|row| Some(row[c])).collect();
            Replicated::new(Some(exact(column.iter().copied().flatten())), draws)
        })
        .collect())
}
