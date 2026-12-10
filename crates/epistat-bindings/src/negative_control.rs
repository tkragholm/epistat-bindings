//! The difference between the arms in a mean, per level of an axis and
//! standardised to a reference mix of the levels, for a comparison whose
//! result is known in advance, such as a negative control.
//!
//! The method is
//! [`epistat_inference::bootstrap::standardised::mean_differences`], whose
//! documentation gives it in full. Each level is a window: its exposed and
//! the comparators in the strata its exposed occupy. In each window the
//! difference of the weighted arm means is formed with fixed-point sums.
//! A pool of levels averages the differences of its levels with the shares
//! of the reference mix, renormalised over the levels whose difference is
//! defined, and a contrast is the difference of two pools. One draw of
//! fractional random family weights serves every window, pool and contrast.
//!
//! # Weights
//!
//! The call weights the rows itself, over the rows with an observed value in
//! the strata that hold both arms: a comparator in stratum `s` weighs
//! `n_E(s) / n_C(s)`, and an exposed person at level `L` weighs
//! `n_E(s) / n_E,L(s)`, so that every level's exposed have the stratum
//! distribution of all the exposed. A `weight` column is not read.
//!
//! # The frame
//!
//! One row per person.
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `value` (the parameter) | double, integer or Boolean | the value compared; a null leaves the person out |
//! | `by` (the parameter) | integer, Boolean, text or factor | the level of an exposed person; a null is no level |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of the bootstrap |
//! | each of `stratum` | integer, Boolean, text or factor | the strata the arms are compared within; with none, one stratum |
//!
//! The rows are read in the order of the frame. The families drawn are those
//! of the rows used, in the order of their codes.
//!
//! # Seeds
//!
//! The base seed is `seed`, or with `slice` the seed of the slice under the
//! root `seed` by the rule of [`crate::seed`]. Replicate `r` draws the family
//! weights from `epistat_rng::replicate_seed(base, r)`.
//!
//! # The result
//!
//! Rows of three kinds, in this order:
//!
//! - `level`: one per level whose difference is defined at the point, in the
//!   order of the levels, with `exposed` and `comparator` (the arm means),
//!   the counts of the window's arms, and `reference_share` (the level's
//!   share over the levels with a difference);
//! - `pool`: `standardised` over every level, then each of `pools`, with the
//!   exposed of their levels and the comparators of their windows each
//!   counted once; `standardised` has `unsupported_share`, the share of the
//!   reference mix in levels without a difference, and a pool its
//!   `reference_share` among the levels with one and its
//!   `unsupported_share`, the share of its own levels' mix that is missing;
//! - `contrast`: one per `contrasts`, the first pool minus the second.
//!
//! Each row has `scope`, `kind`, `difference` with `lower` and `upper` (the
//! percentile interval, type 7 of Hyndman and Fan at `level`, of the
//! replicates in which it is defined, null with fewer than three or without
//! a point) and `replicates`. No rows when no level has a defined
//! difference, or when the rows used hold only one arm.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use epistat_core::{Level, Seed};
use epistat_inference::bootstrap::Replicated;
use epistat_inference::bootstrap::standardised::{Mix, mean_differences};
use epistat_inference::bootstrap::weighted::ArmRows;
use epistat_rng::replicate_seed;
use epistat_stats::sum::compensated;
use epistat_stats::sum::decimal::FixedPoint;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The name of the pool over every level.
pub const STANDARDISED: &str = "standardised";

/// A pool of levels.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    /// The name of the pool, its row's scope.
    pub name: String,
    /// The levels it averages over.
    pub levels: Vec<String>,
}

/// The difference of two pools.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Contrast {
    /// The name of the contrast, its row's scope.
    pub name: String,
    /// The pool whose difference comes first.
    pub first: String,
    /// The pool subtracted from it.
    pub second: String,
}

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The value column.
    pub value: String,
    /// The column of the levels.
    pub by: String,
    /// The columns of the strata.
    #[serde(default)]
    pub stratum: Vec<String>,
    /// The share of each level in the reference mix; a level not named has
    /// share 0.
    #[serde(default)]
    pub shares: BTreeMap<String, f64>,
    /// The pools besides `standardised`, in the order of their rows.
    #[serde(default)]
    pub pools: Vec<Pool>,
    /// The contrasts of two pools.
    #[serde(default)]
    pub contrasts: Vec<Contrast>,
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
    /// The decimals of the fixed-point sums.
    #[serde(default = "places")]
    pub places: u32,
}

const fn places() -> u32 {
    6
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: a share that is negative or not finite, a pool
    /// named twice or `standardised`, a pool without levels, a contrast of a
    /// pool that is not declared, a stratum column named twice, a level
    /// outside (0, 1) and places above 22.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        if let Some((level, share)) = params
            .shares
            .iter()
            .find(|(_, s)| !(s.is_finite() && **s >= 0.0))
        {
            return Err(Error::input(format!(
                "parameter shares: the share of \"{level}\", {share}, is not a finite number of 0 or more"
            )));
        }
        let mut names = vec![STANDARDISED];
        for pool in &params.pools {
            if names.contains(&pool.name.as_str()) {
                return Err(Error::input(format!(
                    "parameter pools: \"{}\" is named twice or is the pool of every level",
                    pool.name
                )));
            }
            if pool.levels.is_empty() {
                return Err(Error::input(format!(
                    "parameter pools: \"{}\" names no level",
                    pool.name
                )));
            }
            names.push(&pool.name);
        }
        for contrast in &params.contrasts {
            for pool in [&contrast.first, &contrast.second] {
                if !names.contains(&pool.as_str()) {
                    return Err(Error::input(format!(
                        "parameter contrasts: \"{pool}\" of \"{}\" is not a pool",
                        contrast.name
                    )));
                }
            }
        }
        for (i, key) in params.stratum.iter().enumerate() {
            if params.stratum[..i].contains(key) {
                return Err(Error::input(format!(
                    "parameter stratum: \"{key}\" is named twice"
                )));
            }
        }
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        FixedPoint::new(params.places)
            .map_err(|error| Error::input(format!("parameter places: {error}")))?;
        Ok(params)
    }

    fn share(&self, label: &str) -> f64 {
        self.shares.get(label).copied().unwrap_or(0.0)
    }
}

/// A position or code as the windows hold it.
fn index(i: usize) -> u32 {
    u32::try_from(i).expect("positions fit a u32")
}

fn count(n: usize) -> i64 {
    i64::try_from(n).expect("counts fit an i64")
}

#[expect(
    clippy::cast_precision_loss,
    reason = "counts of people are far below 2^53"
)]
fn ratio(a: usize, b: usize) -> f64 {
    a as f64 / b as f64
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value that is
/// not finite, and a fixed-point total out of range.
#[expect(
    clippy::too_many_lines,
    reason = "the weights, the windows and the three kinds of row read best in sequence"
)]
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let value = crate::mean_difference::observed(batch, &params.value)?;
    let exposed = frame::bools(batch, "exposed")?;
    let family = frame::clusters(batch, "family")?;
    let stratum = frame::strata(batch, &params.stratum)?;
    let (level, labels) = frame::group_levels(batch, &params.by)?;
    let empty = || Ok(Table::default().finish());

    // The rows with a value, then those in strata holding both arms.
    let observed: Vec<usize> = (0..batch.num_rows())
        .filter(|&r| value[r].is_some())
        .collect();
    let mut arms = BTreeMap::<u32, [usize; 2]>::new();
    for &r in &observed {
        arms.entry(stratum[r]).or_default()[usize::from(!exposed[r])] += 1;
    }
    let rows: Vec<usize> = observed
        .into_iter()
        .filter(|&r| arms[&stratum[r]].iter().all(|&n| n > 0))
        .collect();
    if rows.is_empty() {
        return empty();
    }

    // The weights: comparators n_E(s) / n_C(s), the exposed n_E(s) / n_E,L(s).
    let mut at_level = BTreeMap::<(u32, Option<u32>), usize>::new();
    for &r in rows.iter().filter(|&&r| exposed[r]) {
        *at_level.entry((stratum[r], level[r])).or_default() += 1;
    }
    let weight: Vec<f64> = rows
        .iter()
        .map(|&r| {
            let [n_exposed, n_comparator] = arms[&stratum[r]];
            if exposed[r] {
                ratio(n_exposed, at_level[&(stratum[r], level[r])])
            } else {
                ratio(n_exposed, n_comparator)
            }
        })
        .collect();
    let arm: Vec<bool> = rows.iter().map(|&r| exposed[r]).collect();
    let mut codes: Vec<u32> = rows.iter().map(|&r| family[r]).collect();
    codes.sort_unstable();
    codes.dedup();
    let cluster: Vec<u32> = rows
        .iter()
        .map(|&r| {
            let at = codes.partition_point(|&c| c < family[r]);
            index(at)
        })
        .collect();
    let values: Vec<f64> = rows.iter().map(|&r| value[r].unwrap_or_default()).collect();

    // The windows: per level with an exposed person, its exposed and the
    // comparators in the strata they occupy, in row order.
    let mut cells: Vec<(usize, Vec<u32>)> = Vec::new();
    for code in 0..labels.len() {
        let code = index(code);
        let occupied: std::collections::BTreeSet<u32> = rows
            .iter()
            .filter(|&&r| exposed[r] && level[r] == Some(code))
            .map(|&r| stratum[r])
            .collect();
        if occupied.is_empty() {
            continue;
        }
        let window: Vec<u32> = rows
            .iter()
            .enumerate()
            .filter(|&(_, &r)| {
                if exposed[r] {
                    level[r] == Some(code)
                } else {
                    occupied.contains(&stratum[r])
                }
            })
            .map(|(i, _)| index(i))
            .collect();
        cells.push((code as usize, window));
    }
    if cells.is_empty() {
        return empty();
    }
    let shares: Vec<f64> = cells
        .iter()
        .map(|(code, _)| params.share(&labels[*code]))
        .collect();
    let in_pool = |pool: &Pool| -> Vec<usize> {
        (0..cells.len())
            .filter(|&i| pool.levels.contains(&labels[cells[i].0]))
            .collect()
    };
    let mut pool_names: Vec<&str> = vec![STANDARDISED];
    let mut pools: Vec<Vec<usize>> = vec![(0..cells.len()).collect()];
    for pool in &params.pools {
        pool_names.push(&pool.name);
        pools.push(in_pool(pool));
    }
    let pool_index = |name: &str| pool_names.iter().position(|n| *n == name);
    let contrasts: Vec<(usize, usize)> = params
        .contrasts
        .iter()
        .filter_map(|c| Some((pool_index(&c.first)?, pool_index(&c.second)?)))
        .collect();
    let pool_views: Vec<&[usize]> = pools.iter().map(Vec::as_slice).collect();
    let mix =
        Mix::new(&shares, &pool_views, &contrasts).map_err(|e| Error::input(e.to_string()))?;
    let window_views: Vec<&[u32]> = cells.iter().map(|(_, w)| w.as_slice()).collect();
    let arm_rows =
        ArmRows::new(&weight, &cluster, &arm).map_err(|e| Error::input(e.to_string()))?;
    let base = Seed(match &params.slice {
        Some(slice) => slice_seed(params.seed, slice, 0),
        None => params.seed,
    });
    let seeds: Vec<Seed> = (0..u64::from(params.replicates))
        .map(|r| replicate_seed(base, r))
        .collect();
    let sums = FixedPoint::new(params.places)
        .map_err(|error| Error::input(format!("parameter places: {error}")))?;
    let result = mean_differences(&arm_rows, &values, &window_views, &mix, sums, &seeds)
        .map_err(|e| Error::input(e.to_string()))?;

    // The levels with a difference at the point.
    let supported: Vec<usize> = (0..cells.len())
        .filter(|&i| {
            let w = &result.windows[i];
            w.difference.point().is_some() && w.means.iter().all(Option::is_some)
        })
        .collect();
    if supported.is_empty() {
        return empty();
    }
    let level_ci = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let limits = |estimate: &Replicated| {
        if estimate.point().is_none() {
            return ((None, None), 0);
        }
        let draws: Vec<f64> = estimate.defined().collect();
        (interval(&draws, level_ci), draws.len())
    };
    let arm_counts = |window: &[u32]| {
        let exposed = window.iter().filter(|&&i| arm[i as usize]).count();
        [exposed, window.len() - exposed]
    };
    let total = compensated(supported.iter().map(|&i| shares[i]));
    let mut table = Table::default();
    for &i in &supported {
        let window = &result.windows[i];
        let [e, c] = window.means;
        let ((lower, upper), n) = limits(&window.difference);
        let [n_exposed, n_comparator] = arm_counts(&cells[i].1);
        table.push(Row {
            scope: labels[cells[i].0].clone(),
            kind: "level",
            difference: e.zip(c).map(|(e, c)| e - c),
            lower,
            upper,
            exposed: e,
            comparator: c,
            n_exposed: count(n_exposed),
            n_comparator: count(n_comparator),
            reference_share: (total > 0.0).then(|| shares[i] / total),
            unsupported_share: None,
            replicates: count(n),
        });
    }
    let members = |pool: usize| -> Vec<usize> {
        pools[pool]
            .iter()
            .copied()
            .filter(|i| supported.contains(i))
            .collect()
    };
    let exposed_in = |members: &[usize]| -> i64 {
        members
            .iter()
            .map(|&i| count(arm_counts(&cells[i].1)[0]))
            .sum()
    };
    let comparators_in = |members: &[usize]| -> i64 {
        let rows: std::collections::BTreeSet<u32> = members
            .iter()
            .flat_map(|&i| cells[i].1.iter().copied())
            .filter(|&i| !arm[i as usize])
            .collect();
        count(rows.len())
    };
    for (p, estimate) in result.pools.iter().enumerate() {
        let held = members(p);
        let ((lower, upper), n) = limits(estimate);
        let (reference_share, unsupported_share, n_comparator) = if p == 0 {
            let unsupported = (!params.shares.is_empty()).then(|| (1.0 - total).max(0.0));
            (
                None,
                unsupported,
                count(arm.iter().filter(|&&e| !e).count()),
            )
        } else {
            let pool = &params.pools[p - 1];
            let held_share = compensated(held.iter().map(|&i| shares[i]));
            let whole = compensated(pool.levels.iter().map(|l| params.share(l)));
            (
                (total > 0.0).then(|| held_share / total),
                (whole > 0.0).then(|| (1.0 - held_share / whole).max(0.0)),
                comparators_in(&held),
            )
        };
        table.push(Row {
            scope: pool_names[p].to_owned(),
            kind: "pool",
            difference: estimate.point(),
            lower,
            upper,
            exposed: None,
            comparator: None,
            n_exposed: exposed_in(&held),
            n_comparator,
            reference_share,
            unsupported_share,
            replicates: count(n),
        });
    }
    for ((contrast, estimate), &(first, second)) in params
        .contrasts
        .iter()
        .zip(&result.contrasts)
        .zip(&contrasts)
    {
        let held: Vec<usize> = members(first).into_iter().chain(members(second)).collect();
        let ((lower, upper), n) = limits(estimate);
        table.push(Row {
            scope: contrast.name.clone(),
            kind: "contrast",
            difference: estimate.point(),
            lower,
            upper,
            exposed: None,
            comparator: None,
            n_exposed: exposed_in(&held),
            n_comparator: comparators_in(&held),
            reference_share: None,
            unsupported_share: None,
            replicates: count(n),
        });
    }
    Ok(table.finish())
}

struct Row {
    scope: String,
    kind: &'static str,
    difference: Option<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    exposed: Option<f64>,
    comparator: Option<f64>,
    n_exposed: i64,
    n_comparator: i64,
    reference_share: Option<f64>,
    unsupported_share: Option<f64>,
    replicates: i64,
}

#[derive(Default)]
struct Table {
    rows: Vec<Row>,
}

impl Table {
    fn push(&mut self, row: Row) {
        self.rows.push(row);
    }

    fn finish(self) -> RecordBatch {
        let rows = &self.rows;
        let floats =
            |pick: fn(&Row) -> Option<f64>| frame::optional_f64s(rows.iter().map(pick).collect());
        let ints = |pick: fn(&Row) -> i64| -> ArrayRef {
            Arc::new(Int64Array::from(rows.iter().map(pick).collect::<Vec<_>>()))
        };
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "scope",
                Arc::new(StringArray::from(
                    rows.iter().map(|r| r.scope.as_str()).collect::<Vec<_>>(),
                )),
            ),
            (
                "kind",
                Arc::new(StringArray::from(
                    rows.iter().map(|r| r.kind).collect::<Vec<_>>(),
                )),
            ),
            ("difference", floats(|r| r.difference)),
            ("lower", floats(|r| r.lower)),
            ("upper", floats(|r| r.upper)),
            ("exposed", floats(|r| r.exposed)),
            ("comparator", floats(|r| r.comparator)),
            ("n_exposed", ints(|r| r.n_exposed)),
            ("n_comparator", ints(|r| r.n_comparator)),
            ("reference_share", floats(|r| r.reference_share)),
            ("unsupported_share", floats(|r| r.unsupported_share)),
            ("replicates", ints(|r| r.replicates)),
        ];
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The estimator `negative_control`.
pub struct NegativeControl;

impl Estimator for NegativeControl {
    const KIND: &'static str = "negative_control";
    const SUMMARY: &'static str = "Differences in a negative control value between the arms within strata, per level, pooled and contrasted, with a family bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("<value>", Type::Number),
            Column::required("<by>", Type::Level),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::optional("<stratum>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("scope", Type::Text),
        Column::required("kind", Type::Text),
        Column::required("difference", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("exposed", Type::Double),
        Column::required("comparator", Type::Double),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("reference_share", Type::Double),
        Column::required("unsupported_share", Type::Double),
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
