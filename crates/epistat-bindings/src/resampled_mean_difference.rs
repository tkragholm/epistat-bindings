//! The difference of two groups' weighted means, under the cluster bootstrap
//! that resamples whole clusters with replacement.
//!
//! The weights are held fixed. [`crate::mean_difference`] and
//! [`crate::mean_contrasts`] draw a weight for each cluster instead, so every
//! cluster takes part in every replicate. Here a replicate draws as many
//! clusters as there are and counts each as often as it is drawn, the pairs
//! cluster bootstrap, so a group with few clusters can be absent from a
//! replicate.
//!
//! # Estimates and draws
//!
//! Both are those of
//! [`epistat_inference::bootstrap::cluster_weighted_mean_difference`]: a
//! group's mean is `sum w y / sum w` over its rows with an observed value,
//! from correctly rounded sums, so the order of the rows does not matter. A
//! replicate's difference is undefined where a group's total weight is not
//! positive. The interval is the percentile interval, type 7 of Hyndman and
//! Fan at `level`, of the defined draws, null with fewer than three.
//!
//! # Seeds
//!
//! The base seed is `seed`, or with `slice` the seed of the slice under the
//! root `seed` by the rule of [`crate::seed`], and replicate `r` is seeded
//! with `epistat_rng::replicate_seed(base, r)`. The clusters are numbered in
//! the order of their codes, and labels in the order they first appear, by
//! [`frame::clusters`].
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | the `value` column | double, integer or Boolean | the value averaged; a null marks a value that is not observed |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the group: the first where true, the second where false |
//! | `family` | integer or text | the cluster of the bootstrap: a code, or a label |
//!
//! A row whose value is not observed is in neither group, and its cluster
//! still takes part in the draw.
//!
//! # The result
//!
//! In the long convention of [`crate::estimator`], three rows by
//! `statistic`: `difference`, the exposed mean minus the comparator mean
//! with its interval and draws, then `exposed` and `comparator`, each
//! group's mean, with no interval or draws. The counts are repeated on the
//! three rows: `n_exposed` and `n_comparator`, the rows with an observed
//! value in each group, `clusters_exposed` and `clusters_comparator`, the
//! clusters those rows are in, and `replicates`, the defined draws. `draws`
//! holds the draws of the difference with `draws = true`.

use std::collections::HashSet;

use arrow_array::RecordBatch;
use epistat_core::{Bootstrap, Level, Seed};
use epistat_inference::bootstrap::cluster_weighted_mean_difference;
use schemars::JsonSchema;
use serde::Deserialize;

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
    /// The value column.
    pub value: String,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draws: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The slice whose seed the draws take.
    pub slice: Option<String>,
    /// The coverage of the interval, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
}

/// The estimator `resampled_mean_difference`.
pub struct ResampledMeanDifference;

impl Estimator for ResampledMeanDifference {
    const KIND: &'static str = "resampled_mean_difference";
    const SUMMARY: &'static str = "The difference of two groups' weighted means, with a bootstrap \
        that resamples whole clusters.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("<value>", Type::Number),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("value", Type::Text),
        Column::required("statistic", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("clusters_exposed", Type::Integer),
        Column::required("clusters_comparator", Type::Integer),
        Column::required("replicates", Type::Integer),
        Column::required("draws", Type::Doubles),
    ];
    const CONVENTION: Convention = Convention::Long;
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        confidence(&params)?;
        Ok(params)
    }

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}

fn confidence(params: &Params) -> Result<Level> {
    Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value or weight
/// that is not finite, and a negative weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let values = observed(batch, &params.value)?;
    let exposed = frame::bools(batch, "exposed")?;
    let family = frame::clusters(batch, "family")?;
    let weight = if batch.column_by_name("weight").is_some() {
        frame::f64s(batch, "weight")?.into_owned()
    } else {
        vec![1.0; batch.num_rows()]
    };
    if let Some(w) = weight.iter().find(|w| !w.is_finite() || **w < 0.0) {
        return Err(Error::input(format!(
            "column weight: {w} is not finite or is negative"
        )));
    }
    let group: Vec<Option<bool>> = values
        .iter()
        .zip(&exposed)
        .map(|(value, &first)| value.is_some().then_some(first))
        .collect();
    let value: Vec<f64> = values.iter().map(|v| v.unwrap_or(0.0)).collect();
    let base = match &params.slice {
        Some(slice) => slice_seed(params.seed, slice, 0),
        None => params.seed,
    };
    let found = cluster_weighted_mean_difference(
        &family,
        &value,
        &weight,
        &group,
        Bootstrap::new(params.replicates as usize, Seed(base)),
    )
    .map_err(|error| Error::input(error.to_string()))?;

    let clusters = |first: bool| {
        family
            .iter()
            .zip(&group)
            .filter(|(_, g)| **g == Some(first))
            .map(|(label, _)| label)
            .collect::<HashSet<_>>()
            .len()
    };
    let draws: Vec<f64> = found.difference.defined().collect();
    let counts: Vec<Option<i64>> = [
        found.n[0],
        found.n[1],
        clusters(true),
        clusters(false),
        draws.len(),
    ]
    .into_iter()
    .map(|n| i64::try_from(n).ok())
    .collect();
    let (lower, upper) = match found.difference.point() {
        Some(_) => interval(&draws, confidence(params)?),
        None => (None, None),
    };
    let mut out = LongRows::new(
        &["value", "statistic"],
        &[
            "n_exposed",
            "n_comparator",
            "clusters_exposed",
            "clusters_comparator",
            "replicates",
        ],
    );
    let identity = |statistic: &str| vec![Some(params.value.clone()), Some(statistic.to_owned())];
    out.push(LongRow {
        identity: identity("difference"),
        estimate: found.difference.point(),
        lower,
        upper,
        counts: counts.clone(),
        draws: (params.draws && !found.difference.draws().is_empty())
            .then(|| found.difference.draws().to_vec()),
    });
    for (statistic, mean) in [("exposed", found.means[0]), ("comparator", found.means[1])] {
        out.push(LongRow {
            identity: identity(statistic),
            estimate: mean,
            counts: counts.clone(),
            ..LongRow::default()
        });
    }
    Ok(out.finish())
}
