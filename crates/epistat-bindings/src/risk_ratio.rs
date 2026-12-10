//! Each arm's cumulative incidence by the Aalen-Johansen estimator, and their
//! ratio, exposed over comparator, for the whole frame and each level of each
//! subgroup axis, with a clustered bootstrap.
//!
//! The ratio scale of [`crate::risk_difference`]. Its cells, draws, seeds,
//! frame and parameters are those of that call, and so are the horizon and
//! the rule that an estimate past it is null. The draws are those of
//! [`epistat_survival::aalen_johansen::bootstrap`], each arm's incidence in
//! each replicate, and the ratio of a replicate is formed from the two arms
//! of that replicate, so its interval is that of the ratio and not of two
//! numbers bootstrapped apart.
//!
//! # The result
//!
//! One row per cell and age, in the order of the risk difference call:
//! `axis`, `level`, `age`, then `exposed`, `exposed_lower` and
//! `exposed_upper`, `comparator`, `comparator_lower` and `comparator_upper`,
//! `ratio`, `ratio_lower` and `ratio_upper`, and `horizon`. With `draws` the
//! replicates follow in `exposed_draws`, `comparator_draws` and
//! `ratio_draws`.
//!
//! - An arm's incidence is that of its rows in the cell, the last step at or
//!   before the age, 0 before the first. It is null past the cell's horizon,
//!   for an arm without a row of positive weight, and at every age when no
//!   row of the cell has the cause.
//! - The ratio is null where an arm is, and where the comparator's incidence
//!   is not positive. A replicate's ratio is left out of the ratio's draws on
//!   the same rule.
//! - Each interval is the percentile interval of its draws, type 7 of Hyndman
//!   and Fan, at `level`: the arms' over every replicate, the ratio's over
//!   the replicates in which it is defined. It is null where its estimate is,
//!   and with fewer than three draws.
//! - The draws are null for a cell with an arm without rows.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, CaseWeights, Level, Seed, StandardErrors};
use epistat_rng::replicate_seed;
use epistat_survival::aalen_johansen::{Curves, Draw as Drawn};
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aalen_johansen::{BootstrapOptions, RowWindows, bootstrap};
use epistat_survival::{AalenJohansen, Surv};

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::{Cells, Draw, Params, cell_slice, cells, interval};
use crate::seed::slice_seed;

/// The columns of the call.
struct Columns<'a> {
    time: std::borrow::Cow<'a, [f64]>,
    event: std::borrow::Cow<'a, [i32]>,
    weight: Option<std::borrow::Cow<'a, [f64]>>,
    exposed: Vec<bool>,
    family: std::borrow::Cow<'a, [u32]>,
    n_codes: u32,
}

impl Columns<'_> {
    /// The data of the rows `rows`, or of every row.
    fn pick(&self, rows: Option<&[u32]>) -> Picked {
        let take_f = |values: &[f64]| -> Vec<f64> {
            rows.map_or_else(
                || values.to_vec(),
                |rows| rows.iter().map(|&r| values[r as usize]).collect(),
            )
        };
        let take = |n: usize, f: &dyn Fn(usize) -> u32| -> Vec<u32> {
            rows.map_or_else(
                || (0..n).map(f).collect(),
                |rows| rows.iter().map(|&r| f(r as usize)).collect(),
            )
        };
        let n = self.time.len();
        Picked {
            time: take_f(&self.time),
            event: rows.map_or_else(
                || self.event.to_vec(),
                |rows| rows.iter().map(|&r| self.event[r as usize]).collect(),
            ),
            weight: self.weight.as_deref().map(take_f),
            exposed: rows.map_or_else(
                || self.exposed.clone(),
                |rows| rows.iter().map(|&r| self.exposed[r as usize]).collect(),
            ),
            family: take(n, &|r| self.family[r]),
        }
    }
}

/// The columns of some rows, owned.
struct Picked {
    time: Vec<f64>,
    event: Vec<i32>,
    weight: Option<Vec<f64>>,
    exposed: Vec<bool>,
    family: Vec<u32>,
}

impl Picked {
    fn data(&self, n_codes: u32, cluster: bool) -> Result<SurvData<'_>> {
        let mut builder = SurvData::builder(&self.time, &self.event).n_codes(n_codes);
        if cluster {
            builder = builder.cluster(&self.family);
        }
        if let Some(weight) = &self.weight {
            builder = builder
                .weights(CaseWeights::new(weight)?);
        }
        Ok(builder.build()?)
    }
}

/// One cell's arms at the ages in the order given: the point of each arm,
/// and each replicate's, with the cell's horizon.
pub(crate) struct CellArms {
    pub(crate) exposed: Vec<Option<f64>>,
    pub(crate) comparator: Vec<Option<f64>>,
    pub(crate) horizon: Option<f64>,
    /// Per age, each arm's draws; empty when an arm has no rows.
    pub(crate) draws: Vec<(Vec<f64>, Vec<f64>)>,
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], and data the
/// estimator refuses: a negative event code, a time or weight that is not
/// finite, a negative weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let cells = cells(batch, &params.by, params.overall, &params.stratum)?;
    let arms = cell_arms(batch, params, &cells)?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    Ok(table(&cells, &params.ages, &arms, level, params.draws))
}

/// Each arm's incidence in each of `cells` at `params.ages`, with its draws.
///
/// # Errors
///
/// As [`run`].
pub(crate) fn cell_arms(
    batch: &RecordBatch,
    params: &Params,
    cells: &Cells,
) -> Result<Vec<CellArms>> {
    let event = frame::i32s(batch, "event")?;
    let n_codes = event
        .iter()
        .filter_map(|&code| u32::try_from(code).ok())
        .max()
        .unwrap_or(0)
        .max(params.cause);
    let columns = Columns {
        time: frame::f64s(batch, "time")?,
        event,
        weight: match batch.column_by_name("weight") {
            Some(_) => Some(frame::f64s(batch, "weight")?),
            None => None,
        },
        exposed: frame::bools(batch, "exposed")?,
        family: frame::clusters(batch, "family")?,
        n_codes,
    };
    let mut sorted = params.ages.clone();
    sorted.sort_by(f64::total_cmp);
    let at: Vec<usize> = params
        .ages
        .iter()
        .map(|age| sorted.partition_point(|a| a.total_cmp(age).is_lt()))
        .collect();
    let n = params.replicates as usize;
    let options = BootstrapOptions::new(match params.draw {
        Draw::Shared => Drawn::Shared,
        Draw::PerCell => Drawn::PerCell,
    });
    // Each arm's draws, cell by cell, in the layout of `bootstrap`.
    let blocks: Vec<(Vec<f64>, Vec<f64>, bool)> = match params.draw {
        Draw::Shared => {
            let seed = match &params.slice {
                Some(slice) => slice_seed(params.seed, slice, 0),
                None => params.seed,
            };
            let all = columns.pick(None);
            let windows = RowWindows::new(
                cells.rows.clone(),
                cells.offsets.clone(),
                batch.num_rows(),
                "cell",
            )?;
            let (on, off, estimable) = bootstrap(
                &all.data(n_codes, true)?,
                &all.exposed,
                &windows,
                Bootstrap::new(n, Seed(seed)),
                &sorted,
                params.cause,
                &options,
            )?;
            let block = sorted.len() * n;
            (0..cells.axis.len())
                .map(|c| {
                    (
                        on[c * block..(c + 1) * block].to_vec(),
                        off[c * block..(c + 1) * block].to_vec(),
                        estimable[c],
                    )
                })
                .collect()
        }
        Draw::PerCell => (0..cells.axis.len())
            .map(|c| {
                let rows = cell_rows(cells, c);
                let seed = match &params.slice {
                    Some(slice) => slice_seed(params.seed, &cell_slice(slice, cells, c), 0),
                    None => replicate_seed(Seed(params.seed), c as u64).value(),
                };
                let picked = columns.pick(Some(rows));
                let len = u32::try_from(rows.len())
                    .map_err(|_| Error::input("a cell has more rows than 2^32 - 1"))?;
                let window = RowWindows::new((0..len).collect(), vec![0, len], rows.len(), "cell")?;
                let (on, off, estimable) = bootstrap(
                    &picked.data(n_codes, true)?,
                    &picked.exposed,
                    &window,
                    Bootstrap::new(n, Seed(seed)),
                    &sorted,
                    params.cause,
                    &options,
                )?;
                Ok((on, off, estimable[0]))
            })
            .collect::<Result<_>>()?,
    };
    blocks
        .into_iter()
        .enumerate()
        .map(|(c, (on, off, estimable))| {
            let rows = cell_rows(cells, c);
            let picked = columns.pick(Some(rows));
            let horizon = arm_horizon(&picked, true)
                .zip(arm_horizon(&picked, false))
                .map(|(a, b)| a.min(b));
            let cause = i32::try_from(params.cause)
                .map_err(|_| Error::input("parameter cause: above the largest event code"))?;
            let points = if horizon.is_some() && picked.event.contains(&cause) {
                let groups: Vec<u32> = picked.exposed.iter().map(|&e| u32::from(e)).collect();
                let curves = AalenJohansen::new(Surv::engine())
                    .se(StandardErrors::None)
                    .fit_data(&picked.data(columns.n_codes, false)?, Some(&groups))?
                    .into_curves();
                let column = curves
                    .causes()
                    .binary_search(&params.cause)
                    .map_err(|_| Error::input("parameter cause: outside the event codes"))?;
                let read = |group: u32| -> Vec<Option<f64>> {
                    params
                        .ages
                        .iter()
                        .map(|&age| {
                            incidence_at(&curves, &curves.cif()[column], group, age)
                                .filter(|_| horizon.is_some_and(|h| age <= h))
                        })
                        .collect()
                };
                (read(1), read(0))
            } else {
                (vec![None; params.ages.len()], vec![None; params.ages.len()])
            };
            let draws = if estimable {
                at.iter()
                    .map(|&a| {
                        (
                            on[a * n..(a + 1) * n].to_vec(),
                            off[a * n..(a + 1) * n].to_vec(),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Ok(CellArms {
                exposed: points.0,
                comparator: points.1,
                horizon,
                draws,
            })
        })
        .collect::<Result<Vec<_>>>()
}

fn cell_rows(cells: &Cells, c: usize) -> &[u32] {
    &cells.rows[cells.offsets[c] as usize..cells.offsets[c + 1] as usize]
}

/// The horizon of one arm: `None` without rows, its last exit when a
/// censoring falls then, and unbounded otherwise.
fn arm_horizon(rows: &Picked, arm: bool) -> Option<f64> {
    let mut last: Option<f64> = None;
    let mut last_censored: Option<f64> = None;
    for ((&time, &event), &exposed) in rows.time.iter().zip(&rows.event).zip(&rows.exposed) {
        if exposed != arm {
            continue;
        }
        last = Some(last.map_or(time, |t| t.max(time)));
        if event == 0 {
            last_censored = Some(last_censored.map_or(time, |t| t.max(time)));
        }
    }
    let last = last?;
    Some(match last_censored {
        Some(censored) if censored >= last => last,
        _ => f64::INFINITY,
    })
}

/// The incidence `cif` of `group` at `age`: the last step at or before it, 0
/// before the first, `None` for a group without rows in the curves.
fn incidence_at(curves: &Curves, cif: &[f64], group: u32, age: f64) -> Option<f64> {
    let mut seen = false;
    let mut last: Option<(f64, f64)> = None;
    for ((&g, &time), &value) in curves.group().iter().zip(curves.time()).zip(cif) {
        if g != group {
            continue;
        }
        seen = true;
        if time <= age && last.is_none_or(|(at, _)| time >= at) {
            last = Some((time, value));
        }
    }
    seen.then(|| last.map_or(0.0, |(_, value)| value))
}

/// The ratio of two incidences, undefined unless the comparator's is
/// positive.
pub(crate) fn ratio(exposed: f64, comparator: f64) -> Option<f64> {
    (comparator > 0.0).then(|| exposed / comparator)
}

#[derive(Default)]
struct Out {
    axis: Vec<String>,
    level: Vec<String>,
    age: Vec<f64>,
    values: [Vec<Option<f64>>; 10],
    draws: [ListBuilder<Float64Builder>; 3],
}

fn table(
    cells: &Cells,
    ages: &[f64],
    arms: &[CellArms],
    level: Level,
    with_draws: bool,
) -> RecordBatch {
    let mut out = Out::default();
    let bounds = |point: Option<f64>, values: &[f64]| match point {
        Some(_) => interval(values, level),
        None => (None, None),
    };
    for (c, cell) in arms.iter().enumerate() {
        for (a, &age) in ages.iter().enumerate() {
            out.axis.push(cells.axis[c].clone());
            out.level.push(cells.level[c].clone());
            out.age.push(age);
            let (exposed, comparator) = (cell.exposed[a], cell.comparator[a]);
            let point = exposed.zip(comparator).and_then(|(e, k)| ratio(e, k));
            let drawn = cell.draws.get(a);
            let ratios: Option<Vec<f64>> = drawn.map(|(on, off)| {
                on.iter()
                    .zip(off)
                    .filter_map(|(&e, &k)| ratio(e, k))
                    .collect()
            });
            let empty: &[f64] = &[];
            let (exposed_low, exposed_high) =
                bounds(exposed, drawn.map_or(empty, |d| d.0.as_slice()));
            let (comparator_low, comparator_high) =
                bounds(comparator, drawn.map_or(empty, |d| d.1.as_slice()));
            let (ratio_low, ratio_high) = bounds(point, ratios.as_deref().unwrap_or(empty));
            for (slot, value) in out.values.iter_mut().zip([
                exposed,
                exposed_low,
                exposed_high,
                comparator,
                comparator_low,
                comparator_high,
                point,
                ratio_low,
                ratio_high,
                cell.horizon,
            ]) {
                slot.push(value);
            }
            if with_draws {
                let lists: [Option<&[f64]>; 3] = [
                    drawn.map(|d| d.0.as_slice()),
                    drawn.map(|d| d.1.as_slice()),
                    ratios.as_deref(),
                ];
                for (builder, list) in out.draws.iter_mut().zip(lists) {
                    match list {
                        Some(values) => {
                            builder.values().append_slice(values);
                            builder.append(true);
                        }
                        None => builder.append(false),
                    }
                }
            }
        }
    }
    let names = [
        "exposed",
        "exposed_lower",
        "exposed_upper",
        "comparator",
        "comparator_lower",
        "comparator_upper",
        "ratio",
        "ratio_lower",
        "ratio_upper",
        "horizon",
    ];
    let mut columns: Vec<(&str, ArrayRef)> = vec![
        ("axis", Arc::new(StringArray::from(out.axis))),
        ("level", Arc::new(StringArray::from(out.level))),
        ("age", Arc::new(Float64Array::from(out.age))),
    ];
    for (name, values) in names.into_iter().zip(out.values) {
        columns.push((name, frame::optional_f64s(values)));
    }
    if with_draws {
        for (name, mut builder) in ["exposed_draws", "comparator_draws", "ratio_draws"]
            .into_iter()
            .zip(out.draws)
        {
            columns.push((name, Arc::new(builder.finish())));
        }
    }
    RecordBatch::try_from_iter(columns).expect("columns of one length")
}

/// The estimator `risk_ratio`.
pub struct RiskRatio;

impl Estimator for RiskRatio {
    const KIND: &'static str = "risk_ratio";
    const SUMMARY: &'static str = "Each arm's cumulative incidence and their ratio, with the cells, draws and seeds of risk_difference.";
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
        Column::required("exposed", Type::Double),
        Column::required("exposed_lower", Type::Double),
        Column::required("exposed_upper", Type::Double),
        Column::required("comparator", Type::Double),
        Column::required("comparator_lower", Type::Double),
        Column::required("comparator_upper", Type::Double),
        Column::required("ratio", Type::Double),
        Column::required("ratio_lower", Type::Double),
        Column::required("ratio_upper", Type::Double),
        Column::required("horizon", Type::Double),
        Column::optional("exposed_draws", Type::Doubles),
        Column::optional("comparator_draws", Type::Doubles),
        Column::optional("ratio_draws", Type::Doubles),
    ];
    type Params = crate::risk_difference::Params;

    fn params(text: &str) -> Result<Self::Params> {
        crate::risk_difference::Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
