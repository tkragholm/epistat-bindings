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

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, CaseWeights, Level, Seed};
use epistat_inference::ranks::ranking;
use epistat_survival::SurvData;
use epistat_survival::aalen_johansen::{BootstrapOptions, Draw, RowWindows, cell_risk_differences};
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::cells;
use crate::seed::slice_seed;

/// The fewest replicates of a ranking.
const MIN_REPLICATES: u32 = 3;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The ages at which the levels are ranked.
    pub ages: Vec<f64>,
    /// The cause whose incidence is compared.
    pub cause: u32,
    /// Bootstrap replicates.
    pub replicates: u32,
    /// The root seed of the draw: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the sets and the intervals, such as 0.95.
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
    let family = frame::u32s(batch, "family")?;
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
            .case_weights(CaseWeights::new(weight).map_err(|e| Error::input(e.to_string()))?);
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
                    let estimate = cell.estimates[a]?;
                    (!cell.draws.is_empty()).then(|| (c, estimate, cell.draws[a].as_slice()))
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
    fn finish(self) -> RecordBatch {
        let count = |pick: fn(&Counts) -> i64| -> ArrayRef {
            Arc::new(Int64Array::from(
                self.counts.iter().map(pick).collect::<Vec<_>>(),
            ))
        };
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("level", Arc::new(StringArray::from(self.level.clone()))),
            ("age", Arc::new(Float64Array::from(self.age.clone()))),
            (
                "estimate",
                Arc::new(Float64Array::from(self.estimate.clone())),
            ),
            ("lower", Arc::new(Float64Array::from(self.lower.clone()))),
            ("upper", Arc::new(Float64Array::from(self.upper.clone()))),
            ("shrunk", frame::optional_f64s(self.shrunk.clone())),
            ("rank", Arc::new(Int64Array::from(self.rank.clone()))),
            (
                "rank_low",
                Arc::new(Int64Array::from(self.rank_low.clone())),
            ),
            (
                "rank_high",
                Arc::new(Int64Array::from(self.rank_high.clone())),
            ),
            ("groups", Arc::new(Int64Array::from(self.groups.clone()))),
            (
                "critical",
                Arc::new(Float64Array::from(self.critical.clone())),
            ),
            ("n_exposed", count(|c| c.n_exposed)),
            ("n_comparator", count(|c| c.n_comparator)),
            ("events_exposed", count(|c| c.events_exposed)),
            ("events_comparator", count(|c| c.events_comparator)),
        ];
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}
