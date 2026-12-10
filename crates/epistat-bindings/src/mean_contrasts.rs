//! Weighted means and shares of two arms over windows of rows, their sums
//! over pools of windows and the contrasts of two windows, under the
//! fractional random weight cluster bootstrap.
//!
//! A window is the rows whose `window` column, `age` by default, lies in a
//! closed range, such as one age or a band of ages; a row may be in several
//! windows, and the windows keep the order of the rows. Without windows the
//! call has one, `all`, of every row. For each value and window the call
//! gives the weighted mean among the exposed, that among the comparators and
//! their difference. A value is a column, or with `category` the indicator
//! of each of `levels`, so that the means are the shares of the levels.
//!
//! # Estimates and draws
//!
//! The means and draws are those of
//! [`epistat_inference::bootstrap::weighted::exact_mean_contrasts`]: an
//! arm's mean is the quotient of the correctly rounded sums of `w y` and of
//! `w` over its rows with an observed value and a positive weight, and a
//! replicate gives each cluster an independent `Exp(1)` weight scaled so the
//! weights sum to the number of clusters. Every statistic of a call reads the
//! same replicate weights, so the shares of the levels of one arm sum to one
//! in every replicate. A pool sums each arm's means over its windows, by
//! [`epistat_inference::bootstrap::weighted::pooled_contrast`], and a
//! contrast is the difference of two windows' differences, replicate by
//! replicate. The interval is the percentile interval, type 7 of Hyndman and
//! Fan at `level`, of the defined draws, null with fewer than three.
//!
//! # Seeds
//!
//! With `seeding = "base"`, the default, the base seed is `seed`, or with
//! `slice` the seed of the slice under the root `seed` by the rule of
//! [`crate::seed`], and replicate `r` is seeded with
//! `epistat_rng::replicate_seed(base, r)`. With `seeding = "slice"`
//! replicate `r` takes the seed of the slice for replicate `r` itself.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | each of `values` | double, integer or Boolean | the value averaged; a null marks a value that is not observed |
//! | `category` | integer, Boolean, text or factor, with `levels` | the level of the row; a null marks a row with none, and a level not among `levels` counts in every share's denominator |
//! | the `window` column | double or integer, with `windows` | the value the windows select on |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of the bootstrap: a code from 0, or a label |
//! | the `unit` column | integer or text, with `unit` | whom the row is of, when one person has several rows in a window: a code from 0, or a label |
//!
//! A row whose value is not observed enters no statistic of that value, and
//! its cluster still takes part in the draw. A row whose weight is 0 counts
//! among the observed rows and enters no mean.
//!
//! # The result
//!
//! In the long convention of [`crate::estimator`]. For each value in order,
//! or each level: each window, then each pool, then each contrast, as
//! `part` says, each with three rows by `statistic`: `difference`, the
//! exposed mean minus the comparator mean with its interval and draws, then
//! `exposed` and `comparator`, each arm's mean, or for a pool its sum of
//! means, with no interval or draws. A contrast has only its `difference`.
//! The counts are those of the window, repeated on its three rows:
//! `n_exposed` and `n_comparator`, the rows with an observed value in each
//! arm, the smallest among a pool's windows; `n_usable_exposed` and
//! `n_usable_comparator`, those with a positive weight too, and
//! `n_nonzero_exposed` and `n_nonzero_comparator`, those whose value is not
//! zero, null on a pool; `n_units_exposed` and `n_units_comparator`, the
//! distinct units among the observed rows of a window, null without `unit` and
//! on a pool; and `replicates`, the defined draws of the
//! difference, on every row. A contrast's counts other than `replicates` are
//! null. `draws` holds the draws of a `difference` row with `draws = true`.

use std::collections::HashSet;

use arrow_array::RecordBatch;
use epistat_core::{Level, Seed};
use epistat_inference::bootstrap::Replicated;
use epistat_inference::bootstrap::weighted::{
    MeanContrast, exact_mean_contrasts, pooled_contrast,
};
use epistat_rng::replicate_seed;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::estimator::{
    Column, Convention, Estimator, Frames, Input, LongRow, LongRows, ROWS, Type, read_params,
};
use crate::frame;
use crate::mean_difference::{Rows, observed};
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The value columns; empty with `category`.
    #[serde(default)]
    pub values: Vec<String>,
    /// The column whose levels' shares are the values, in place of `values`.
    pub category: Option<String>,
    /// The levels of `category` reported, each the mean of its indicator.
    #[serde(default)]
    pub levels: Vec<String>,
    /// The column the windows select on.
    #[serde(default = "age")]
    pub window: String,
    /// The windows; none for one window of every row, named `all`.
    #[serde(default)]
    pub windows: Vec<Window>,
    /// Sums of each arm's means over several windows.
    #[serde(default)]
    pub pools: Vec<Pool>,
    /// Differences of two windows' differences.
    #[serde(default)]
    pub contrasts: Vec<Contrast>,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draws: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The slice whose seed the draws take.
    pub slice: Option<String>,
    /// The column of the units whose number each window also gives, such as the
    /// people behind the years of life the rows are.
    pub unit: Option<String>,
    /// How each replicate's seed comes from the slice.
    #[serde(default)]
    pub seeding: Seeding,
    /// The coverage of the intervals, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
}

/// One window: the rows whose window column lies from `from` to `to`.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Window {
    /// The name of the window in the result.
    pub key: String,
    /// The smallest value of the window column in the window.
    pub from: f64,
    /// The largest; `from` when not given.
    pub to: Option<f64>,
}

/// A sum over windows.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    /// The name of the pool in the result.
    pub key: String,
    /// The windows summed, by key.
    pub of: Vec<String>,
}

/// A difference of two windows' differences, the first minus the second.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Contrast {
    /// The name of the contrast in the result.
    pub key: String,
    /// The two windows, by key.
    pub of: Vec<String>,
}

/// How each replicate's seed comes from the slice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Seeding {
    /// Replicate `r` draws from `replicate_seed(base, r)`.
    #[default]
    Base,
    /// Replicate `r` draws from the slice's seed for replicate `r`.
    Slice,
}

fn age() -> String {
    "age".to_owned()
}

/// The name of the one window of a call without windows.
const ALL: &str = "all";

impl Params {
    fn names(&self) -> Vec<String> {
        if self.category.is_some() {
            self.levels.clone()
        } else {
            self.values.clone()
        }
    }

    fn window_keys(&self) -> Vec<&str> {
        if self.windows.is_empty() {
            vec![ALL]
        } else {
            self.windows.iter().map(|w| w.key.as_str()).collect()
        }
    }

    fn replicate_seeds(&self) -> Vec<Seed> {
        let n = u64::from(self.replicates);
        match (self.seeding, &self.slice) {
            (Seeding::Slice, Some(slice)) => (0..n)
                .map(|r| Seed(slice_seed(self.seed, slice, r)))
                .collect(),
            (Seeding::Base, Some(slice)) => {
                let base = Seed(slice_seed(self.seed, slice, 0));
                (0..n).map(|r| replicate_seed(base, r)).collect()
            }
            (_, None) => (0..n).map(|r| replicate_seed(Seed(self.seed), r)).collect(),
        }
    }
}

fn duplicate<'a>(names: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let mut seen = std::collections::HashSet::new();
    names.into_iter().find(|name| !seen.insert(*name))
}

fn check(params: &Params) -> Result<()> {
    match (&params.category, params.values.is_empty()) {
        (Some(_), false) => {
            return Err(Error::input(
                "parameter category: gives the values as levels, so values must be empty",
            ));
        }
        (Some(_), true) if params.levels.is_empty() => {
            return Err(Error::input("parameter levels: names no level of category"));
        }
        (None, true) => return Err(Error::input("parameter values: names no column")),
        (None, false) if !params.levels.is_empty() => {
            return Err(Error::input("parameter levels: needs category"));
        }
        _ => {}
    }
    let names = params.names();
    if let Some(name) = duplicate(names.iter().map(String::as_str)) {
        return Err(Error::input(format!(
            "parameter {}: \"{name}\" is named twice",
            if params.category.is_some() { "levels" } else { "values" }
        )));
    }
    for w in &params.windows {
        let to = w.to.unwrap_or(w.from);
        if !w.from.is_finite() || !to.is_finite() || to < w.from {
            return Err(Error::input(format!(
                "parameter windows ({}): from {} to {to} is not a range",
                w.key, w.from
            )));
        }
    }
    let keys = params.window_keys();
    let parts = keys
        .iter()
        .copied()
        .chain(params.pools.iter().map(|p| p.key.as_str()))
        .chain(params.contrasts.iter().map(|c| c.key.as_str()));
    if let Some(key) = duplicate(parts) {
        return Err(Error::input(format!(
            "the key \"{key}\" names two windows, pools or contrasts"
        )));
    }
    for (what, key, of) in params
        .pools
        .iter()
        .map(|p| ("pools", &p.key, &p.of))
        .chain(params.contrasts.iter().map(|c| ("contrasts", &c.key, &c.of)))
    {
        if what == "contrasts" && of.len() != 2 {
            return Err(Error::input(format!(
                "parameter contrasts ({key}): of names {} windows, not two",
                of.len()
            )));
        }
        if of.is_empty() {
            return Err(Error::input(format!(
                "parameter pools ({key}): of names no window"
            )));
        }
        if let Some(missing) = of.iter().find(|w| !keys.contains(&w.as_str())) {
            return Err(Error::input(format!(
                "parameter {what} ({key}): no window is named \"{missing}\""
            )));
        }
    }
    if params.seeding == Seeding::Slice && params.slice.is_none() {
        return Err(Error::input(
            "parameter seeding: \"slice\" seeds each replicate from the slice, and slice is not given",
        ));
    }
    Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    Ok(())
}

/// The value columns, each NaN where the value is not observed.
fn value_columns(batch: &RecordBatch, params: &Params) -> Result<Vec<Vec<f64>>> {
    let Some(category) = &params.category else {
        return params
            .values
            .iter()
            .map(|name| Ok(observed(batch, name)?.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect()))
            .collect();
    };
    let (codes, labels) = frame::group_levels(batch, category)?;
    // The position among `levels` of each label of the column, if any.
    let reported: Vec<Option<usize>> = labels
        .iter()
        .map(|label| params.levels.iter().position(|level| level == label))
        .collect();
    Ok((0..params.levels.len())
        .map(|level| {
            codes
                .iter()
                .map(|code| match code {
                    None => f64::NAN,
                    Some(c) => f64::from(u8::from(reported[*c as usize] == Some(level))),
                })
                .collect()
        })
        .collect())
}

/// The rows of each window, in the order of the frame.
fn windows(batch: &RecordBatch, params: &Params) -> Result<Vec<Vec<u32>>> {
    let n = u32::try_from(batch.num_rows())
        .map_err(|_| Error::input("the frame has more rows than a window can index"))?;
    if params.windows.is_empty() {
        return Ok(vec![(0..n).collect()]);
    }
    let at = frame::f64s(batch, &params.window)?;
    Ok(params
        .windows
        .iter()
        .map(|w| {
            let to = w.to.unwrap_or(w.from);
            (0..n)
                .filter(|&r| (w.from..=to).contains(&at[r as usize]))
                .collect()
        })
        .collect())
}

/// The distinct units of each arm with an observed value, per value column and
/// window, or no number without `unit`.
fn unit_counts(
    batch: &RecordBatch,
    params: &Params,
    exposed: &[bool],
    columns: &[Vec<f64>],
    windows: &[Vec<u32>],
) -> Result<Vec<[Option<i64>; 2]>> {
    let Some(name) = &params.unit else {
        return Ok(vec![[None; 2]; columns.len() * windows.len()]);
    };
    let units = frame::clusters(batch, name)?;
    let of = |column: &Vec<f64>| -> Vec<[Option<i64>; 2]> {
        let distinct = |rows: &Vec<u32>| {
            let mut seen: [HashSet<u32>; 2] = Default::default();
            for row in rows.iter().map(|&row| row as usize) {
                if !column[row].is_nan() {
                    seen[usize::from(!exposed[row])].insert(units[row]);
                }
            }
            seen.map(|units| count(units.len()))
        };
        windows.iter().map(distinct).collect()
    };
    // The levels of a category are observed in the same rows.
    if params.category.is_some() {
        let first = columns.first().map_or_default(of);
        return Ok(first.repeat(columns.len()));
    }
    Ok(columns.iter().flat_map(of).collect())
}

fn count(n: usize) -> Option<i64> {
    i64::try_from(n).ok()
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value or weight
/// that is not finite, and a negative weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let rows = Rows::read(batch)?;
    let columns = value_columns(batch, params)?;
    let windows = windows(batch, params)?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let seeds = params.replicate_seeds();
    let arm_rows = rows.arms()?;
    let views: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let window_views: Vec<&[u32]> = windows.iter().map(Vec::as_slice).collect();
    let statistics = exact_mean_contrasts(&arm_rows, &views, &window_views, &seeds)
        .map_err(|error| Error::input(error.to_string()))?;
    let units = unit_counts(batch, params, &rows.exposed, &columns, &windows)?;
    let keys = params.window_keys();
    let position = |key: &str| keys.iter().position(|k| *k == key).unwrap_or(0);
    let names = params.names();
    let n_windows = windows.len();
    let mut out = LongRows::new(
        &["value", "part", "window", "statistic"],
        &[
            "n_exposed",
            "n_comparator",
            "n_usable_exposed",
            "n_usable_comparator",
            "n_nonzero_exposed",
            "n_nonzero_comparator",
            "n_units_exposed",
            "n_units_comparator",
            "replicates",
        ],
    );
    let with_draws = params.draws;
    let mut push = |value: &str,
                    part: &str,
                    key: &str,
                    difference: &Replicated,
                    arms: Option<[Option<f64>; 2]>,
                    counts: [Option<i64>; 6],
                    units: [Option<i64>; 2]| {
        let defined: Vec<f64> = difference.defined().collect();
        let (lower, upper) = match difference.point() {
            Some(_) => interval(&defined, level),
            None => (None, None),
        };
        let replicates = count(defined.len());
        let identity = |statistic: &str| {
            vec![
                Some(value.to_owned()),
                Some(part.to_owned()),
                Some(key.to_owned()),
                Some(statistic.to_owned()),
            ]
        };
        let mut all_counts = counts.to_vec();
        all_counts.extend(units);
        all_counts.push(replicates);
        out.push(LongRow {
            identity: identity("difference"),
            estimate: difference.point(),
            lower,
            upper,
            counts: all_counts.clone(),
            draws: (with_draws && !difference.draws().is_empty())
                .then(|| difference.draws().to_vec()),
        });
        if let Some(arms) = arms {
            for (statistic, mean) in [("exposed", arms[0]), ("comparator", arms[1])] {
                out.push(LongRow {
                    identity: identity(statistic),
                    estimate: mean,
                    lower: None,
                    upper: None,
                    counts: all_counts.clone(),
                    draws: None,
                });
            }
        }
    };
    for (v, value) in names.iter().enumerate() {
        let of = |w: usize| -> &MeanContrast { &statistics[v * n_windows + w] };
        for (w, key) in keys.iter().enumerate() {
            let s = of(w);
            let [e, c] = s.arms;
            push(
                value,
                "window",
                key,
                &s.difference,
                Some([e.mean, c.mean]),
                [
                    count(e.observed),
                    count(c.observed),
                    count(e.usable),
                    count(c.usable),
                    count(e.nonzero),
                    count(c.nonzero),
                ],
                units[v * n_windows + w],
            );
        }
        for pool in &params.pools {
            let members: Vec<&MeanContrast> = pool.of.iter().map(|k| of(position(k))).collect();
            let pooled =
                pooled_contrast(&members).map_err(|error| Error::input(error.to_string()))?;
            push(
                value,
                "pool",
                &pool.key,
                &pooled.difference,
                Some(pooled.sums),
                [
                    count(pooled.observed[0]),
                    count(pooled.observed[1]),
                    None,
                    None,
                    None,
                    None,
                ],
                [None; 2],
            );
        }
        for contrast in &params.contrasts {
            let difference = of(position(&contrast.of[0]))
                .difference
                .difference(&of(position(&contrast.of[1])).difference)
                .map_err(|error| Error::input(error.to_string()))?;
            push(value, "contrast", &contrast.key, &difference, None, [None; 6], [None; 2]);
        }
    }
    Ok(out.finish())
}

/// The estimator `mean_contrasts`.
pub struct MeanContrasts;

impl Estimator for MeanContrasts {
    const KIND: &'static str = "mean_contrasts";
    const SUMMARY: &'static str = "Weighted means or shares of two arms in windows of rows, with \
        their difference, sums over pools of windows and contrasts of two windows, under a \
        clustered bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per observation, such as a person at an age",
        columns: &[
            Column::optional("<values>", Type::Number),
            Column::optional("<category>", Type::Level),
            Column::optional("<window>", Type::Number),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::required("<unit>", Type::Cluster),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("value", Type::Text),
        Column::required("part", Type::Text),
        Column::required("window", Type::Text),
        Column::required("statistic", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("n_usable_exposed", Type::Integer),
        Column::required("n_usable_comparator", Type::Integer),
        Column::required("n_nonzero_exposed", Type::Integer),
        Column::required("n_nonzero_comparator", Type::Integer),
        Column::required("n_units_exposed", Type::Integer),
        Column::required("n_units_comparator", Type::Integer),
        Column::required("replicates", Type::Integer),
        Column::required("draws", Type::Doubles),
    ];
    const CONVENTION: Convention = Convention::Long;
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        check(&params)?;
        Ok(params)
    }

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
