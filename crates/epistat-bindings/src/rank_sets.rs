//! Joint confidence sets for the ranks of the levels of an axis by their
//! risk differences, with each level's percentile interval and empirical
//! Bayes estimate.
//!
//! The levels are the cells of the `axis` column, as in
//! [`crate::risk_difference`] with `by = [axis]`, including the cells of a
//! standardised comparison with `stratum`. Their risk differences and draws
//! are those of the risk difference call under the shared draw: every
//! replicate draws one weight per cluster of the whole frame and applies it
//! to every level, so the levels' draws are dependent as their estimates
//! are, which joint sets need. The sets, intervals and shrinkage are those of
//! [`epistat_inference::ranks::ranking`]: rank 1 is the lowest difference.
//!
//! # Seeds
//!
//! The draw is seeded with `seed`, or with the seed of `slice` under the root
//! `seed` by the rule of [`crate::seed`].
//!
//! # The frame
//!
//! That of [`crate::risk_difference`], with the `axis` column and, with
//! `stratum`, its columns.
//!
//! # The result
//!
//! At each age, one row per level whose estimate is defined and that has a
//! draw in every replicate, in the order of the levels, when there are at
//! least two such levels and three replicates; no row otherwise. The columns
//! are `level`, `age`, `estimate`, `lower` and `upper` (the percentile
//! interval of the level's draws, type 7 of Hyndman and Fan, at `level`),
//! `shrunk` (the empirical Bayes estimate, null when a level's draws do not
//! vary), `rank`, `rank_low` and `rank_high` (the rank and its joint set),
//! `groups` (the levels ranked at the age), `critical` (the critical value of
//! the joint set), and the unweighted counts of the level's cell:
//! `n_exposed`, `n_comparator`, and `events_exposed` and `events_comparator`,
//! the rows with the cause at or before the age.
//!
//! [`run_prevalence`] ranks the levels by a weighted mean difference, such as
//! the share in a state at one age, instead of the risk difference.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, CaseWeights, Level, Seed};
use epistat_inference::ranks::ranking;
use epistat_survival::aalen_johansen::Draw;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aalen_johansen::{
    BootstrapOptions, RowWindows, cell_risk_differences,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::cells;
use crate::seed::slice_seed;

/// The fewest replicates of a ranking.
const MIN_REPLICATES: u32 = 3;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The ages at which the levels are ranked.
    pub ages: Vec<f64>,
    /// The cause whose incidence is compared.
    #[serde(default = "crate::estimator::default_cause")]
    pub cause: u32,
    /// Bootstrap replicates.
    pub replicates: u32,
    /// The root seed of the draw: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the sets and the intervals, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seed the draw takes.
    pub slice: Option<String>,
    /// The column whose levels are ranked.
    pub axis: String,
    /// The strata of a standardised comparison, see
    /// [`crate::risk_difference`].
    #[serde(default)]
    pub stratum: Vec<String>,
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no age, an age that is not finite, cause 0, a level
    /// outside (0, 1).
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        if params.ages.is_empty() {
            return Err(Error::input("parameter ages: names no age"));
        }
        if let Some(age) = params.ages.iter().find(|a| !a.is_finite()) {
            return Err(Error::input(format!("parameter ages: {age} is not finite")));
        }
        if params.cause == 0 {
            return Err(Error::input("parameter cause: 0 is censoring, not a cause"));
        }
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        Ok(params)
    }
}

/// The unweighted rows and events of a cell's two arms by an age.
#[derive(Clone, Copy, Default)]
struct Counts {
    n_exposed: i64,
    n_comparator: i64,
    events_exposed: i64,
    events_comparator: i64,
}

#[derive(Default)]
struct Out {
    level: Vec<String>,
    age: Vec<f64>,
    estimate: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    shrunk: Vec<Option<f64>>,
    rank: Vec<i64>,
    rank_low: Vec<i64>,
    rank_high: Vec<i64>,
    groups: Vec<i64>,
    critical: Vec<f64>,
    counts: Vec<Counts>,
}

fn int(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], data the
/// estimator refuses, as for [`crate::risk_difference`], and draws whose
/// interval is not finite.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let time = frame::f64s(batch, "time")?;
    let event = frame::i32s(batch, "event")?;
    let weight = match batch.column_by_name("weight") {
        Some(_) => Some(frame::f64s(batch, "weight")?),
        None => None,
    };
    let exposed = frame::bools(batch, "exposed")?;
    let family = frame::clusters(batch, "family")?;
    let n_codes = event
        .iter()
        .filter_map(|&code| u32::try_from(code).ok())
        .max()
        .unwrap_or(0)
        .max(params.cause);
    let mut builder = SurvData::builder(&time, &event)
        .n_codes(n_codes)
        .cluster(&family);
    if let Some(weight) = &weight {
        builder = builder
            .weights(CaseWeights::new(weight)?);
    }
    let data = builder.build()?;
    let cells = cells(
        batch,
        std::slice::from_ref(&params.axis),
        false,
        &params.stratum,
    )?;
    let seed = match &params.slice {
        Some(slice) => slice_seed(params.seed, slice, 0),
        None => params.seed,
    };
    let windows = RowWindows::new(
        cells.rows.clone(),
        cells.offsets.clone(),
        batch.num_rows(),
        "level",
    )?;
    let per_cell = cell_risk_differences(
        &data,
        &exposed,
        &windows,
        Bootstrap::new(params.replicates as usize, Seed(seed)),
        &params.ages,
        params.cause,
        &BootstrapOptions::new(Draw::Shared),
    )?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let cause = i32::try_from(params.cause)
        .map_err(|_| Error::input("parameter cause: above the largest event code"))?;

    let mut out = Out::default();
    if params.replicates >= MIN_REPLICATES {
        for (a, &age) in params.ages.iter().enumerate() {
            let entries: Vec<(usize, f64, &[f64])> = per_cell
                .iter()
                .enumerate()
                .filter_map(|(c, cell)| {
                    let estimate = cell.estimates()[a]?;
                    (!cell.draws().is_empty()).then(|| (c, estimate, cell.draws()[a].as_slice()))
                })
                .collect();
            if entries.len() < 2 {
                continue;
            }
            let theta: Vec<f64> = entries.iter().map(|e| e.1).collect();
            let draws: Vec<&[f64]> = entries.iter().map(|e| e.2).collect();
            let (critical, rows) = ranking(&theta, &draws, level)
                .map_err(|error| Error::input(format!("the ranking: {error}")))?;
            for (&(c, estimate, _), row) in entries.iter().zip(rows) {
                let members = &cells.rows[cells.offsets[c] as usize..cells.offsets[c + 1] as usize];
                let mut counts = Counts::default();
                for &r in members {
                    let r = r as usize;
                    let happened = i64::from(event[r] == cause && time[r] <= age);
                    if exposed[r] {
                        counts.n_exposed += 1;
                        counts.events_exposed += happened;
                    } else {
                        counts.n_comparator += 1;
                        counts.events_comparator += happened;
                    }
                }
                out.level.push(cells.level[c].clone());
                out.age.push(age);
                out.estimate.push(estimate);
                out.lower.push(row.interval.0);
                out.upper.push(row.interval.1);
                out.shrunk.push(row.shrunk);
                out.rank.push(int(row.set.rank));
                out.rank_low.push(int(row.set.low));
                out.rank_high.push(int(row.set.high));
                out.groups.push(int(entries.len()));
                out.critical.push(critical);
                out.counts.push(counts);
            }
        }
    }
    Ok(out.finish())
}

impl Out {
    /// The columns of the ranking, without the age and the counts.
    fn ranked(&self) -> Vec<(&'static str, ArrayRef)> {
        let floats = |values: &[f64]| -> ArrayRef { Arc::new(Float64Array::from(values.to_vec())) };
        let ints = |values: &[i64]| -> ArrayRef { Arc::new(Int64Array::from(values.to_vec())) };
        vec![
            ("level", Arc::new(StringArray::from(self.level.clone()))),
            ("estimate", floats(&self.estimate)),
            ("lower", floats(&self.lower)),
            ("upper", floats(&self.upper)),
            ("shrunk", frame::optional_f64s(self.shrunk.clone())),
            ("rank", ints(&self.rank)),
            ("rank_low", ints(&self.rank_low)),
            ("rank_high", ints(&self.rank_high)),
            ("groups", ints(&self.groups)),
            ("critical", floats(&self.critical)),
        ]
    }

    fn finish(self) -> RecordBatch {
        let count = |pick: fn(&Counts) -> i64| -> ArrayRef {
            Arc::new(Int64Array::from(
                self.counts.iter().map(pick).collect::<Vec<_>>(),
            ))
        };
        let mut columns = self.ranked();
        columns.insert(1, ("age", Arc::new(Float64Array::from(self.age.clone()))));
        columns.extend([
            ("n_exposed", count(|c| c.n_exposed)),
            ("n_comparator", count(|c| c.n_comparator)),
            ("events_exposed", count(|c| c.events_exposed)),
            ("events_comparator", count(|c| c.events_comparator)),
        ]);
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The parameters of `prevalence_rank_sets`.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrevalenceParams {
    /// The value column whose weighted mean is compared, such as a 0 or 1
    /// indicator of a state at one age.
    pub value: String,
    /// Bootstrap replicates.
    pub replicates: u32,
    /// The root seed of the draw: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the sets and the intervals, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seed the draw takes.
    pub slice: Option<String>,
    /// The column whose levels are ranked.
    pub axis: String,
    /// The strata of a standardised comparison, see
    /// [`crate::risk_difference`].
    #[serde(default)]
    pub stratum: Vec<String>,
}

impl PrevalenceParams {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a level
    /// outside (0, 1).
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        Ok(params)
    }
}

/// Runs `prevalence_rank_sets` on `batch`: the levels of `axis` ranked by
/// the difference between the arms in the weighted mean of `value`.
///
/// The cells are those of [`run`]. Each level's difference and draws are
/// those of [`crate::mean_difference`] with the level's cell as its window,
/// all levels under one draw: every replicate gives each cluster of the
/// frame one fractional random weight. A level is ranked when both arms have
/// a mean and its difference is defined in every replicate. The result is
/// that of [`run`] without `age`, and with `sum_exposed` and
/// `sum_comparator`, the unweighted sums of the observed values, in place of
/// the events. `n_exposed` and `n_comparator` count the rows with an
/// observed value.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`] and
/// [`crate::mean_difference`], and draws whose interval is not finite.
#[expect(
    clippy::missing_panics_doc,
    reason = "the columns are built to one length"
)]
pub fn run_prevalence(batch: &RecordBatch, params: &PrevalenceParams) -> Result<RecordBatch> {
    use crate::mean_difference::{Rows, mean, observed};
    use epistat_inference::bootstrap::weighted::mean_differences;

    let rows = Rows::read(batch)?;
    let value = observed(batch, &params.value)?;
    let cells = cells(
        batch,
        std::slice::from_ref(&params.axis),
        false,
        &params.stratum,
    )?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let n_cells = cells.offsets.len() - 1;
    let members = |c: usize| &cells.rows[cells.offsets[c] as usize..cells.offsets[c + 1] as usize];
    let mut entries: Vec<(usize, f64, Vec<f64>, Tally)> = Vec::new();
    if params.replicates >= MIN_REPLICATES && n_cells >= 2 {
        let base = match &params.slice {
            Some(slice) => slice_seed(params.seed, slice, 0),
            None => params.seed,
        };
        let seeds: Vec<Seed> = (0..u64::from(params.replicates))
            .map(|r| epistat_rng::replicate_seed(Seed(base), r))
            .collect();
        let filled: Vec<f64> = value.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        let windows: Vec<&[u32]> = (0..n_cells).map(members).collect();
        let per_cell = mean_differences(&rows.arms()?, &[&filled], &windows, &seeds)
            .map_err(|error| Error::input(error.to_string()))?;
        for (c, statistic) in per_cell.iter().enumerate() {
            let mut arms: [(Vec<f64>, Vec<f64>); 2] = Default::default();
            let mut tally = Tally::default();
            for &r in members(c) {
                let r = r as usize;
                let Some(v) = value[r] else { continue };
                let arm = usize::from(rows.exposed[r]);
                arms[arm].0.push(v);
                arms[arm].1.push(rows.weight[r]);
                tally.n[arm] += 1;
                tally.sum[arm] += v;
            }
            let [(off_values, off_weights), (on_values, on_weights)] = &arms;
            let draws: Vec<f64> = statistic.defined().collect();
            if let (Some(e), Some(c_mean)) = (
                mean(on_values, Some(on_weights))?,
                mean(off_values, Some(off_weights))?,
            ) && draws.len() == seeds.len()
            {
                entries.push((c, e - c_mean, draws, tally));
            }
        }
    }
    let mut out = Out::default();
    let mut tallies: Vec<Tally> = Vec::new();
    if entries.len() >= 2 {
        let theta: Vec<f64> = entries.iter().map(|e| e.1).collect();
        let draws: Vec<&[f64]> = entries.iter().map(|e| e.2.as_slice()).collect();
        let (critical, ranked) = ranking(&theta, &draws, level)
            .map_err(|error| Error::input(format!("the ranking: {error}")))?;
        for (entry, row) in entries.iter().zip(ranked) {
            out.level.push(cells.level[entry.0].clone());
            out.estimate.push(entry.1);
            out.lower.push(row.interval.0);
            out.upper.push(row.interval.1);
            out.shrunk.push(row.shrunk);
            out.rank.push(int(row.set.rank));
            out.rank_low.push(int(row.set.low));
            out.rank_high.push(int(row.set.high));
            out.groups.push(int(entries.len()));
            out.critical.push(critical);
            tallies.push(entry.3);
        }
    }
    let count = |pick: fn(&Tally) -> usize| -> ArrayRef {
        Arc::new(Int64Array::from(
            tallies.iter().map(|t| int(pick(t))).collect::<Vec<_>>(),
        ))
    };
    let sum = |pick: fn(&Tally) -> f64| -> ArrayRef {
        Arc::new(Float64Array::from(
            tallies.iter().map(pick).collect::<Vec<_>>(),
        ))
    };
    let mut columns = out.ranked();
    columns.extend([
        ("n_exposed", count(|t| t.n[1])),
        ("n_comparator", count(|t| t.n[0])),
        ("sum_exposed", sum(|t| t.sum[1])),
        ("sum_comparator", sum(|t| t.sum[0])),
    ]);
    Ok(RecordBatch::try_from_iter(columns).expect("columns of one length"))
}

/// The unweighted rows with an observed value and their sum, comparator
/// first.
#[derive(Clone, Copy, Default)]
struct Tally {
    n: [usize; 2],
    sum: [f64; 2],
}

/// The estimator `rank_sets`.
pub struct RankSets;

impl Estimator for RankSets {
    const KIND: &'static str = "rank_sets";
    const SUMMARY: &'static str = "The levels of a subgroup axis ranked by their risk differences, with each level's interval, empirical Bayes estimate and joint rank set.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("time", Type::Double),
            Column::required("event", Type::Integer),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::required("<axis>", Type::Level),
            Column::optional("<stratum>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("level", Type::Text),
        Column::required("age", Type::Double),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("shrunk", Type::Double),
        Column::required("rank", Type::Integer),
        Column::required("rank_low", Type::Integer),
        Column::required("rank_high", Type::Integer),
        Column::required("groups", Type::Integer),
        Column::required("critical", Type::Double),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("events_exposed", Type::Integer),
        Column::required("events_comparator", Type::Integer),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
/// The estimator `prevalence_rank_sets`.
pub struct PrevalenceRankSets;

impl Estimator for PrevalenceRankSets {
    const KIND: &'static str = "prevalence_rank_sets";
    const SUMMARY: &'static str = "The levels of a subgroup axis ranked by a weighted mean difference, such as the share in a state at one age, with intervals and joint rank sets.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("<value>", Type::Number),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::required("<axis>", Type::Level),
            Column::optional("<stratum>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("level", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("shrunk", Type::Double),
        Column::required("rank", Type::Integer),
        Column::required("rank_low", Type::Integer),
        Column::required("rank_high", Type::Integer),
        Column::required("groups", Type::Integer),
        Column::required("critical", Type::Double),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("sum_exposed", Type::Double),
        Column::required("sum_comparator", Type::Double),
    ];
    type Params = PrevalenceParams;

    fn params(text: &str) -> Result<Self::Params> {
        PrevalenceParams::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run_prevalence(frames.rows()?, params)
    }
}
