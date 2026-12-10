//! The risk difference in cumulative incidence by the Aalen-Johansen
//! estimator, exposed minus comparator, for the whole frame and each level of
//! each subgroup axis, with a clustered bootstrap.
//!
//! The estimate and the draws are those of
//! [`epistat_survival::aalen_johansen::cell_risk_differences`], formed from
//! the two arms of [`cell_incidences`]. The draw is one of two:
//!
//! - `shared`, the default: in each replicate one weight per cluster of the
//!   whole frame is drawn and applied to every cell, so the draws of
//!   different cells depend on each other through the clusters they share, as
//!   a contrast between cells needs.
//! - `per_cell`: each cell is its own analysis. Its rows are taken out of the
//!   frame, and its weights are drawn over its own clusters from its own
//!   seed, so its draws do not depend on the other cells.
//!
//! # Seeds
//!
//! Without `slice`, `seed` is the root seed: under `shared` it seeds the one
//! draw, and under `per_cell` cell `c`, counted from 0 in the order of the
//! result, is seeded with `epistat_rng::replicate_seed(seed, c)`.
//!
//! With `slice`, the seeds are named by the rule of [`crate::seed`], with
//! `seed` as the root. Under `shared` the draw is seeded with the seed of
//! `slice`. Under `per_cell` each cell is seeded with the seed of its own
//! slice: `slice` with `{axis}` replaced by the cell's axis, followed by `:`
//! and the cell's level. The whole frame is axis and level `all` in a slice.
//! A slice with `{level}` in it is the whole name: the level replaces it and
//! is not added at the end. A slice without `{axis}` names the cells of one
//! `by` column at most, since two columns can share a level.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `time` | double | time of exit, by event or censoring, from a common origin |
//! | `event` | integer | cause of exit, 0 for censoring |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of the bootstrap: a code from 0, or a label |
//! | each `by` column | integer, Boolean, text or factor | a subgroup axis |
//! | each `stratum` column | integer, Boolean, text or factor | a stratum key of a standardised comparison, with `stratum` only |
//!
//! Integer cluster codes are used as given, and labels are numbered in the
//! order they first appear in the frame's rows, by [`frame::clusters`]. The
//! bootstrap draws one weight per code, so recoding the clusters changes the
//! draws.
//!
//! # Cells of a standardised comparison
//!
//! Without `stratum` the cells of a `by` column are its levels over all rows.
//! With `stratum`, the stratum keys of a standardised comparison, the cell of
//! a level holds the exposed at that level and every comparator in the
//! strata those exposed occupy, so a comparator serves every level present
//! in its stratum and cells overlap. The levels are then those of the
//! exposed, and the column is not read on comparator rows, which may be
//! null. The weights are the caller's: under this rule a comparator keeps
//! one weight in every cell.
//!
//! # The result
//!
//! One row per cell and age: the whole frame first, as axis and level
//! `overall`, then each level of each `by` column in the column's order. The
//! columns are `axis`, `level`, `age`, `estimate`, `lower`, `upper`,
//! `horizon`, `exposed`, `comparator`, `n_exposed`, `n_comparator`,
//! `events_exposed`, `events_comparator`, `replicates`, and `draws` when asked
//! for.
//!
//! - `estimate` is null past the cell's horizon, and at every age when an arm
//!   of the cell has no row or no row has the cause.
//! - `horizon` is the last time both arms are observed, infinite when both
//!   arms end in an event, and null when an arm has no row.
//! - `lower` and `upper` are the percentile interval of the draws, type 7 of
//!   Hyndman and Fan, at `level`. They are null where the estimate is, and
//!   with fewer than three replicates, a minimum that keeps one or two draws
//!   from passing for an interval.
//! - `exposed` and `comparator` are the two arms' incidences, null where the
//!   estimate is.
//! - `n_exposed` and `n_comparator` are the rows of each arm of the cell, and
//!   `events_exposed` and `events_comparator` those with the cause at or
//!   before the age. Both count rows, not weights.
//! - `replicates` is the number of draws, 0 for a cell whose arm is empty
//!   under the bootstrap's rule.
//! - `draws` holds the replicates' differences, null for such a cell.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, CaseWeights, Level, Seed};
use epistat_inference::interval::{Percentile, percentile};
use epistat_rng::replicate_seed;
use epistat_survival::aalen_johansen::{CellIncidence, Draw as Drawn};
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aalen_johansen::{BootstrapOptions, RowWindows, cell_incidences};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::seed::slice_seed;

/// The axis and level of the cell that is the whole frame.
pub const OVERALL: &str = "overall";

/// The axis and level of the whole frame in a slice.
pub const ALL: &str = "all";

/// How the cluster weights of a replicate are drawn for the cells.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Draw {
    /// One weight per cluster of the whole frame, read in every cell.
    #[default]
    Shared,
    /// Each cell on its own rows, with weights over its own clusters.
    PerCell,
}

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The times at which the incidence is read, in the order wanted.
    pub ages: Vec<f64>,
    /// The cause whose incidence is estimated; every other positive code is
    /// a competing event.
    #[serde(default = "crate::estimator::default_cause")]
    pub cause: u32,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draws: an integer, or a string of digits for a
    /// seed above what a TOML integer holds.
    #[serde(deserialize_with = "seed")]
    pub seed: u64,
    /// The coverage of the interval, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The subgroup axes, columns of the frame.
    #[serde(default)]
    pub by: Vec<String>,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
    /// How the cluster weights are drawn for the cells.
    #[serde(default)]
    pub draw: Draw,
    /// The slice whose seeds the draws take, see the module documentation.
    pub slice: Option<String>,
    /// Whether the whole frame is a cell of the result.
    #[serde(default = "yes")]
    pub overall: bool,
    /// The strata of a standardised comparison. When given, the cell of a
    /// level holds its exposed and the comparators in the strata they occupy.
    #[serde(default)]
    pub stratum: Vec<String>,
}

const fn yes() -> bool {
    true
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no age, an age that is not finite, a cause of 0, a
    /// level outside (0, 1), a `by` column named twice or named `overall`, no
    /// cell, and a per-cell slice without `{axis}` over several `by` columns.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        params.check()?;
        Ok(params)
    }

    fn check(&self) -> Result<()> {
        if self.ages.is_empty() {
            return Err(Error::input("parameter ages: names no age"));
        }
        if let Some(age) = self.ages.iter().find(|a| !a.is_finite()) {
            return Err(Error::input(format!("parameter ages: {age} is not finite")));
        }
        if self.cause == 0 {
            return Err(Error::input(
                "parameter cause: 0 is censoring; the cause is a positive code",
            ));
        }
        Level::confidence(self.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        for (i, axis) in self.by.iter().enumerate() {
            if axis == OVERALL {
                return Err(Error::input(format!(
                    "parameter by: \"{OVERALL}\" names the whole frame and cannot be a column"
                )));
            }
            if self.by[..i].contains(axis) {
                return Err(Error::input(format!(
                    "parameter by: \"{axis}\" is named twice"
                )));
            }
        }
        if !self.overall && self.by.is_empty() {
            return Err(Error::input(
                "parameter overall: without the whole frame and with no by column there is no cell",
            ));
        }
        if let Some(slice) = &self.slice
            && self.draw == Draw::PerCell
            && !slice.contains("{axis}")
            && self.by.len() > 1
        {
            return Err(Error::input(
                "parameter slice: the cells of several by columns can share a level, so a \
                 per-cell slice over them names the axis with {axis}",
            ));
        }
        Ok(())
    }
}

pub(crate) fn seed<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<u64, D::Error> {
    struct Seed;
    impl serde::de::Visitor<'_> for Seed {
        type Value = u64;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a seed from 0 to 2^64 - 1, as an integer or a string of digits")
        }

        fn visit_i64<E: serde::de::Error>(self, value: i64) -> std::result::Result<u64, E> {
            u64::try_from(value)
                .map_err(|_| E::invalid_value(serde::de::Unexpected::Signed(value), &self))
        }

        fn visit_u64<E: serde::de::Error>(self, value: u64) -> std::result::Result<u64, E> {
            Ok(value)
        }

        fn visit_str<E: serde::de::Error>(self, value: &str) -> std::result::Result<u64, E> {
            value
                .parse()
                .map_err(|_| E::invalid_value(serde::de::Unexpected::Str(value), &self))
        }
    }
    deserializer.deserialize_any(Seed)
}

/// The cells of the call: their labels and their rows as windows.
pub(crate) struct Cells {
    pub(crate) axis: Vec<String>,
    pub(crate) level: Vec<String>,
    pub(crate) rows: Vec<u32>,
    pub(crate) offsets: Vec<u32>,
}

pub(crate) fn cells(
    batch: &RecordBatch,
    by: &[String],
    overall: bool,
    stratum: &[String],
) -> Result<Cells> {
    let n = u32::try_from(batch.num_rows())
        .map_err(|_| Error::input("the frame has more rows than 2^32 - 1"))?;
    let mut out = Cells {
        axis: Vec::new(),
        level: Vec::new(),
        rows: Vec::new(),
        offsets: vec![0],
    };
    if overall {
        out.axis.push(OVERALL.to_owned());
        out.level.push(OVERALL.to_owned());
        out.rows.extend(0..n);
        out.offsets.push(n);
    }
    let standardised = if stratum.is_empty() {
        None
    } else {
        Some((
            frame::bools(batch, "exposed")?,
            frame::strata(batch, stratum)?,
        ))
    };
    for axis in by {
        let (labels, members) = match &standardised {
            None => {
                let levels = frame::levels(batch, axis)?;
                let mut members: Vec<Vec<u32>> = vec![Vec::new(); levels.labels.len()];
                for (row, &code) in (0..n).zip(&levels.codes) {
                    members[code as usize].push(row);
                }
                (levels.labels, members)
            }
            Some((exposed, strata)) => standardised_members(batch, axis, exposed, strata)?,
        };
        for (label, rows) in labels.into_iter().zip(members) {
            out.axis.push(axis.clone());
            out.level.push(label);
            out.rows.extend(rows);
            let end = u32::try_from(out.rows.len())
                .map_err(|_| Error::input("the cells hold more rows than 2^32 - 1 together"))?;
            out.offsets.push(end);
        }
    }
    Ok(out)
}

/// The levels of `axis` among the exposed, and the rows of each: its exposed
/// and the comparators in the strata they occupy, in the frame's order.
fn standardised_members(
    batch: &RecordBatch,
    axis: &str,
    exposed: &[bool],
    strata: &[u32],
) -> Result<(Vec<String>, Vec<Vec<u32>>)> {
    let levels = frame::levels_of(batch, axis, exposed)?;
    let n_strata = strata.iter().max().map_or(0, |&s| s as usize + 1);
    let mut occupied = vec![vec![false; n_strata]; levels.labels.len()];
    let mut codes = levels.codes.iter();
    for (row, &is_exposed) in exposed.iter().enumerate() {
        if is_exposed {
            let code = *codes.next().expect("one code per exposed row");
            occupied[code as usize][strata[row] as usize] = true;
        }
    }
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); levels.labels.len()];
    let mut codes = levels.codes.iter();
    for (row, &is_exposed) in exposed.iter().enumerate() {
        let index = u32::try_from(row).expect("rows are numbered by u32");
        if is_exposed {
            let code = *codes.next().expect("one code per exposed row");
            members[code as usize].push(index);
        } else {
            for (level, strata_of_level) in occupied.iter().enumerate() {
                if strata_of_level[strata[row] as usize] {
                    members[level].push(index);
                }
            }
        }
    }
    Ok((levels.labels, members))
}

/// The columns of the call, for the cells drawn one at a time.
struct Columns<'a> {
    time: &'a [f64],
    event: &'a [i32],
    weight: Option<&'a [f64]>,
    exposed: &'a [bool],
    family: &'a [u32],
    n_codes: u32,
}

/// The slice of cell `c`: `slice` with `{axis}` replaced by the cell's axis,
/// then `:` and its level, or with the level in place of `{level}`; the whole
/// frame is `all` in both.
pub(crate) fn cell_slice(slice: &str, cells: &Cells, c: usize) -> String {
    let (axis, level) = if cells.axis[c] == OVERALL {
        (ALL, ALL)
    } else {
        (cells.axis[c].as_str(), cells.level[c].as_str())
    };
    let slice = slice.replace("{axis}", axis);
    if slice.contains("{level}") {
        slice.replace("{level}", level)
    } else {
        format!("{slice}:{level}")
    }
}

/// One cell under the per-cell draw: its rows taken out of the frame, in the
/// frame's order, and bootstrapped as a frame of their own.
fn one_cell(
    columns: &Columns<'_>,
    rows: &[u32],
    seed: u64,
    params: &Params,
) -> Result<CellIncidence> {
    let pick = |values: &[f64]| -> Vec<f64> { rows.iter().map(|&r| values[r as usize]).collect() };
    let time = pick(columns.time);
    let event: Vec<i32> = rows.iter().map(|&r| columns.event[r as usize]).collect();
    let family: Vec<u32> = rows.iter().map(|&r| columns.family[r as usize]).collect();
    let exposed: Vec<bool> = rows.iter().map(|&r| columns.exposed[r as usize]).collect();
    let weight = columns.weight.map(pick);
    let mut builder = SurvData::builder(&time, &event)
        .n_codes(columns.n_codes)
        .cluster(&family);
    if let Some(weight) = &weight {
        builder = builder
            .weights(CaseWeights::new(weight)?);
    }
    let data = builder.build()?;
    let n = u32::try_from(rows.len()).expect("a cell is rows of the frame");
    let window = RowWindows::new((0..n).collect(), vec![0, n], rows.len(), "cell")?;
    let mut result = cell_incidences(
        &data,
        &exposed,
        &window,
        Bootstrap::new(params.replicates as usize, Seed(seed)),
        &params.ages,
        params.cause,
        &BootstrapOptions::new(Drawn::PerCell),
    )?;
    Ok(result.pop().expect("one window gives one cell"))
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], and data that
/// [`cell_incidences`] refuses: a negative event code, a time or weight
/// that is not finite, a negative weight.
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
    let cells = cells(batch, &params.by, params.overall, &params.stratum)?;
    let results = match params.draw {
        Draw::Shared => {
            let seed = match &params.slice {
                Some(slice) => slice_seed(params.seed, slice, 0),
                None => params.seed,
            };
            let windows = RowWindows::new(
                cells.rows.clone(),
                cells.offsets.clone(),
                batch.num_rows(),
                "cell",
            )?;
            cell_incidences(
                &data,
                &exposed,
                &windows,
                Bootstrap::new(params.replicates as usize, Seed(seed)),
                &params.ages,
                params.cause,
                &BootstrapOptions::new(Drawn::Shared),
            )?
        }
        Draw::PerCell => {
            let columns = Columns {
                time: &time,
                event: &event,
                weight: weight.as_deref(),
                exposed: &exposed,
                family: &family,
                n_codes,
            };
            (0..cells.axis.len())
                .map(|c| {
                    let rows =
                        &cells.rows[cells.offsets[c] as usize..cells.offsets[c + 1] as usize];
                    let seed = match &params.slice {
                        Some(slice) => slice_seed(params.seed, &cell_slice(slice, &cells, c), 0),
                        None => replicate_seed(Seed(params.seed), c as u64).value(),
                    };
                    one_cell(&columns, rows, seed, params)
                })
                .collect::<Result<Vec<_>>>()?
        }
    };
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let counts: Vec<Counts> = (0..cells.axis.len())
        .map(|c| {
            let rows = &cells.rows[cells.offsets[c] as usize..cells.offsets[c + 1] as usize];
            Counts::of(rows, &time, &event, &exposed, params)
        })
        .collect();
    Ok(table(&cells, params, &results, &counts, level))
}

/// The rows of each arm of one cell, the exposed first, and those with the
/// cause at or before each age.
struct Counts {
    rows: [i64; 2],
    events: Vec<[i64; 2]>,
}

impl Counts {
    fn of(rows: &[u32], time: &[f64], event: &[i32], exposed: &[bool], params: &Params) -> Self {
        let mut out = Self {
            rows: [0; 2],
            events: vec![[0; 2]; params.ages.len()],
        };
        for &row in rows {
            let row = row as usize;
            let arm = usize::from(!exposed[row]);
            out.rows[arm] += 1;
            if u32::try_from(event[row]).is_ok_and(|code| code == params.cause) {
                for (count, &age) in out.events.iter_mut().zip(&params.ages) {
                    count[arm] += i64::from(time[row] <= age);
                }
            }
        }
        out
    }
}

/// The percentile interval of `draws`, or nulls when it is undefined.
pub(crate) fn interval(draws: &[f64], level: Level) -> (Option<f64>, Option<f64>) {
    if draws.len() < 3 {
        return (None, None);
    }
    match percentile(&mut draws.to_vec(), level, Percentile::Type7) {
        Ok(interval) => (interval.lower, interval.upper),
        Err(_) => (None, None),
    }
}

fn table(
    cells: &Cells,
    params: &Params,
    results: &[CellIncidence],
    counts: &[Counts],
    level: Level,
) -> RecordBatch {
    let mut axis = Vec::new();
    let mut level_out = Vec::new();
    let mut age = Vec::new();
    let mut values: [Vec<Option<f64>>; 6] = Default::default();
    let mut whole: [Vec<i64>; 5] = Default::default();
    let mut draws = ListBuilder::new(Float64Builder::new());
    for (cell, (result, count)) in results.iter().zip(counts).enumerate() {
        for (a, &at) in params.ages.iter().enumerate() {
            axis.push(cells.axis[cell].as_str());
            level_out.push(cells.level[cell].as_str());
            age.push(at);
            let arms = result.arms()[a].filter(|_| result.horizon().is_some_and(|h| at <= h));
            let [on_draws, off_draws] = result.draws();
            let replicates: Option<Vec<f64>> = on_draws
                .get(a)
                .zip(off_draws.get(a))
                .map(|(on, off)| on.iter().zip(off).map(|(e, c)| e - c).collect());
            let (low, high) = match (arms, &replicates) {
                (Some(_), Some(values)) => interval(values, level),
                _ => (None, None),
            };
            for (column, value) in values.iter_mut().zip([
                arms.map(|[exposed, comparator]| exposed - comparator),
                low,
                high,
                result.horizon(),
                arms.map(|[exposed, _]| exposed),
                arms.map(|[_, comparator]| comparator),
            ]) {
                column.push(value);
            }
            let n_replicates = replicates.as_ref().map_or(0, Vec::len);
            for (column, value) in whole.iter_mut().zip([
                count.rows[0],
                count.rows[1],
                count.events[a][0],
                count.events[a][1],
                i64::try_from(n_replicates).expect("the replicates are a u32"),
            ]) {
                column.push(value);
            }
            if params.draws {
                match replicates {
                    Some(values) => {
                        draws.values().append_slice(&values);
                        draws.append(true);
                    }
                    None => draws.append(false),
                }
            }
        }
    }
    let mut columns: Vec<(&str, ArrayRef)> = vec![
        ("axis", Arc::new(StringArray::from(axis))),
        ("level", Arc::new(StringArray::from(level_out))),
        ("age", Arc::new(Float64Array::from(age))),
    ];
    for (name, column) in ["estimate", "lower", "upper", "horizon", "exposed", "comparator"]
        .into_iter()
        .zip(values)
    {
        columns.push((name, frame::optional_f64s(column)));
    }
    for (name, column) in [
        "n_exposed",
        "n_comparator",
        "events_exposed",
        "events_comparator",
        "replicates",
    ]
    .into_iter()
    .zip(whole)
    {
        columns.push((name, Arc::new(Int64Array::from(column))));
    }
    if params.draws {
        columns.push(("draws", Arc::new(draws.finish())));
    }
    RecordBatch::try_from_iter(columns).expect("columns of one length")
}

/// The estimator `risk_difference`.
pub struct RiskDifference;

impl Estimator for RiskDifference {
    const KIND: &'static str = "risk_difference";
    const SUMMARY: &'static str = "The risk difference in cumulative incidence, exposed minus comparator, by the Aalen-Johansen estimator, overall and per subgroup level, with a clustered bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("time", Type::Double),
            Column::required("event", Type::Integer),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::optional("<by>", Type::Level),
            Column::optional("<stratum>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("axis", Type::Text),
        Column::required("level", Type::Text),
        Column::required("age", Type::Double),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("horizon", Type::Double),
        Column::required("exposed", Type::Double),
        Column::required("comparator", Type::Double),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("events_exposed", Type::Integer),
        Column::required("events_comparator", Type::Integer),
        Column::required("replicates", Type::Integer),
        Column::optional("draws", Type::Doubles),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
