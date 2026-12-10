//! State occupation probabilities of a multi-state process in each arm, by
//! the Aalen-Johansen product integral, with a clustered bootstrap, and
//! optionally the restricted mean time in each state.
//!
//! Each arm, exposed and comparator, is its own analysis: its rows are taken
//! out of the frame in the frame's order, its people and clusters are
//! numbered among its own, and its bootstrap draws one weight per cluster of
//! the arm from the arm's own seed. The estimates are those of
//! [`epistat_survival::multistate::estimate`] and
//! [`epistat_survival::multistate::bootstrap`], with the tie rule of
//! `survival::aeqSurv` and the initial distribution formed from the weights
//! of each person's opening row.
//!
//! # The frame
//!
//! One row per person and stay: the interval `(start, stop]` spent in state
//! `from` and ending in state `to`.
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `id` | integer | the person |
//! | `start`, `stop` | double | the interval, on the time axis |
//! | `from` | text, factor or integer | the state of the stay, one of `states` |
//! | `to` | text, factor or integer | the state entered at `stop`; a value that is not one of `states` ends follow-up |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of the bootstrap |
//!
//! A stay has positive length and a person's stays do not overlap; data that
//! break either are refused rather than repaired. During a gap in a person's
//! stays the person is not at risk. A return after a gap in another state
//! than the one left is read by `gaps`:
//!
//! - `refuse`, the default: the data are refused, since a move that was not
//!   observed is not a transition.
//! - `delayed_entry`: the return is a new entry into the risk set of the
//!   state returned in, at the time of the return, and no transition is
//!   counted. This is the rule of
//!   [`epistat_survival::multistate::Stays::data`], which puts a row of
//!   weight 0 in the gap so that the stays read as one follow-up; the row
//!   enters no risk set, no transition and no initial distribution. The
//!   estimator then assumes that entry, like censoring, is independent of
//!   the process.
//!
//! The times read are the stop times of the frame's stays in both cases.
//!
//! # Seeds
//!
//! Without `slice`, arm `exposed` is seeded with
//! `epistat_rng::replicate_seed(seed, 0)` and `comparator` with
//! `replicate_seed(seed, 1)`, and their time in state with
//! `replicate_seed(seed, 2)` and `replicate_seed(seed, 3)`. With `slice`, by
//! the rule of [`crate::seed`] under the root `seed`, the occupation of an arm
//! takes the slice `<slice>:<arm>` and its time in state
//! `<slice>:expectancy:<arm>`, so the two draw separate streams. With
//! `time_in_state_slice` the time in state takes `<time_in_state_slice>:<arm>`
//! instead, for a study that names the two streams itself.
//!
//! # The result
//!
//! One row per arm, measure, age and state, the exposed first, then the
//! occupation before the time in state, the ages in the order given and the
//! states in the order of `states`. The columns are `arm`, `measure`
//! (`occupation` or `time_in_state`), `age`, `state`, `estimate`, `lower`,
//! `upper`, `at_risk` and `replicates`, and `draws` when asked for.
//!
//! - The occupation at an age is the probability after the last stop time of
//!   the arm at or before the age, and the initial distribution before the
//!   first. It is null past the arm's last stop time, where the arm is not
//!   observed, and for an arm with no row.
//! - The time in state at an age is the restricted mean time in each state
//!   from `origin` to the age. Past the last stop time it holds the last
//!   probabilities, as `survival::survfit`'s `rmean` does.
//! - `at_risk` is the total weight at risk at the stop time read, null before
//!   the first and for the time in state.
//! - `lower` and `upper` are the percentile interval of the draws, type 7 of
//!   Hyndman and Fan, at `level`. They are null where the estimate is, with
//!   fewer than three replicates, and for the occupation before the first
//!   stop time, where each replicate holds its own opening distribution.
//! - `replicates` counts the draws the interval reads, 0 where there are none.
//! - `draws` holds the replicates' values, null where the interval is.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, CaseWeights, Level, Seed};
use epistat_rng::replicate_seed;
use epistat_survival::engine::multistate::{self, MultistateOptions};
use epistat_survival::engine::{SurvData, lowlevel};
use epistat_survival::multistate::Stays;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::risk_difference::interval;
use crate::seed::slice_seed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The times at which the occupation is read, in the order wanted.
    pub ages: Vec<f64>,
    /// The state space, in the order of the result.
    pub states: Vec<String>,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draws: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the interval, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seeds the draws take, see the module documentation.
    pub slice: Option<String>,
    /// The slice whose seeds the draws of the time in state take, in place of
    /// the one `slice` gives them.
    pub time_in_state_slice: Option<String>,
    /// Whether the result also holds the restricted mean time in each state
    /// from `origin` to each age.
    #[serde(default)]
    pub time_in_state: bool,
    /// Where the time in state starts, on the time axis.
    pub origin: Option<f64>,
    /// Whether the result holds the draws.
    #[serde(default)]
    pub draws: bool,
    /// How a return after a gap in another state is read.
    #[serde(default)]
    pub gaps: Gaps,
}

/// How a return after a gap in follow-up, in another state than the one
/// left, is read; see the module documentation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Gaps {
    /// The data are refused.
    #[default]
    Refuse,
    /// The return is a new entry into the risk set at the time of the return.
    DelayedEntry,
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no age, an age that is not finite, no state, a
    /// state named twice, a level outside (0, 1), a time in state without a
    /// finite origin or with an age before it, and a slice of the time in
    /// state without the time in state.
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
        if self.states.is_empty() {
            return Err(Error::input("parameter states: names no state"));
        }
        for (i, state) in self.states.iter().enumerate() {
            if self.states[..i].contains(state) {
                return Err(Error::input(format!(
                    "parameter states: \"{state}\" is named twice"
                )));
            }
        }
        Level::confidence(self.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        if self.time_in_state {
            let Some(origin) = self.origin.filter(|o| o.is_finite()) else {
                return Err(Error::input(
                    "parameter origin: the time in state needs a finite origin",
                ));
            };
            if let Some(age) = self.ages.iter().find(|&&a| a < origin) {
                return Err(Error::input(format!(
                    "parameter ages: {age} is before the origin, {origin}"
                )));
            }
        } else if self.time_in_state_slice.is_some() {
            return Err(Error::input(
                "parameter time_in_state_slice: the call gives no time in state",
            ));
        }
        Ok(())
    }
}

/// The two arms, in the order of the result.
const ARMS: [(&str, bool); 2] = [("exposed", true), ("comparator", false)];

/// The columns of the frame, read once.
struct Columns<'a> {
    id: std::borrow::Cow<'a, [u32]>,
    start: std::borrow::Cow<'a, [f64]>,
    stop: std::borrow::Cow<'a, [f64]>,
    /// The state code of each row's stay, from 1.
    from: Vec<u32>,
    /// The state code entered at each row's stop, 0 for none of the states.
    to: Vec<i32>,
    weight: Option<std::borrow::Cow<'a, [f64]>>,
    exposed: Vec<bool>,
    family: std::borrow::Cow<'a, [u32]>,
}

/// The code of each row's value of `name` among `states`, from 1; 0 for a
/// value that is none of them.
pub(crate) fn state_codes(batch: &RecordBatch, name: &str, states: &[String]) -> Result<Vec<u32>> {
    let levels = frame::levels(batch, name)?;
    let codes: Vec<u32> = levels
        .labels
        .iter()
        .map(|label| {
            states
                .iter()
                .position(|state| state == label)
                .map_or(0, |i| u32::try_from(i + 1).expect("fewer states than 2^32"))
        })
        .collect();
    Ok(levels.codes.iter().map(|&c| codes[c as usize]).collect())
}

fn columns<'a>(batch: &'a RecordBatch, params: &Params) -> Result<Columns<'a>> {
    let from = state_codes(batch, "from", &params.states)?;
    if let Some(row) = from.iter().position(|&code| code == 0) {
        return Err(Error::input(format!(
            "column from holds a state that is not one of the parameter states in row {row}"
        )));
    }
    let to = state_codes(batch, "to", &params.states)?
        .into_iter()
        .map(|code| i32::try_from(code).expect("fewer states than 2^31"))
        .collect();
    Ok(Columns {
        id: frame::u32s(batch, "id")?,
        start: frame::f64s(batch, "start")?,
        stop: frame::f64s(batch, "stop")?,
        from,
        to,
        weight: match batch.column_by_name("weight") {
            Some(_) => Some(frame::f64s(batch, "weight")?),
            None => None,
        },
        exposed: frame::bools(batch, "exposed")?,
        family: frame::clusters(batch, "family")?,
    })
}

/// One arm's estimates: per measure, age and state, the estimate, the
/// weight at risk and the draws.
struct ArmResult {
    occupation: Vec<Cell>,
    time_in_state: Vec<Cell>,
}

#[derive(Clone)]
struct Cell {
    estimate: Option<f64>,
    at_risk: Option<f64>,
    draws: Option<Vec<f64>>,
}

const EMPTY: Cell = Cell {
    estimate: None,
    at_risk: None,
    draws: None,
};

/// The seeds of an arm's occupation and time in state.
fn seeds(params: &Params, arm: usize, name: &str) -> (u64, u64) {
    let (occupation, time_in_state) = match &params.slice {
        Some(slice) => (
            slice_seed(params.seed, &format!("{slice}:{name}"), 0),
            slice_seed(params.seed, &format!("{slice}:expectancy:{name}"), 0),
        ),
        None => (
            replicate_seed(Seed(params.seed), arm as u64).value(),
            replicate_seed(Seed(params.seed), arm as u64 + 2).value(),
        ),
    };
    let named = params
        .time_in_state_slice
        .as_ref()
        .map(|slice| slice_seed(params.seed, &format!("{slice}:{name}"), 0));
    (occupation, named.unwrap_or(time_in_state))
}

/// The position of the last of `times` at or before `age`, if any.
fn last_at_or_before(times: &[f64], age: f64) -> Option<usize> {
    times.partition_point(|&t| t <= age).checked_sub(1)
}

/// One arm on its rows, with the seeds of its occupation and its time in
/// state.
fn arm(
    columns: &Columns<'_>,
    rows: &[usize],
    params: &Params,
    (occupation_seed, expectancy_seed): (u64, u64),
    states: usize,
    n_codes: u32,
    replicates: usize,
) -> Result<ArmResult> {
    let cells = params.ages.len() * states;
    if rows.is_empty() {
        return Ok(ArmResult {
            occupation: vec![EMPTY; cells],
            time_in_state: if params.time_in_state {
                vec![EMPTY; cells]
            } else {
                Vec::new()
            },
        });
    }
    let pick = |values: &[f64]| -> Vec<f64> { rows.iter().map(|&r| values[r]).collect() };
    let start = pick(&columns.start);
    let stop = pick(&columns.stop);
    let entered: Vec<i32> = rows.iter().map(|&r| columns.to[r]).collect();
    let istate: Vec<u32> = rows.iter().map(|&r| columns.from[r]).collect();
    let id: Vec<u32> = rows.iter().map(|&r| columns.id[r]).collect();
    let family: Vec<u32> = rows.iter().map(|&r| columns.family[r]).collect();
    let weight = columns.weight.as_ref().map(|w| pick(w));
    let bridged;
    let data = match params.gaps {
        Gaps::Refuse => {
            let mut builder = SurvData::builder(&stop, &entered)
                .n_codes(n_codes)
                .entry(&start)
                .id(&id)
                .istate(&istate)
                .cluster(&family);
            if let Some(weight) = &weight {
                builder = builder.weights(
                    CaseWeights::new(weight)?,
                );
            }
            builder.build()?
        }
        Gaps::DelayedEntry => {
            #[expect(
                clippy::float_cmp,
                reason = "a stay has no length when its times are equal"
            )]
            if let Some(at) = (0..rows.len()).find(|&i| start[i] == stop[i]) {
                return Err(Error::input(format!(
                    "the stay of row {} has no length; join or drop it before the call",
                    rows[at]
                )));
            }
            // Ranks from 0, a rank of `n_codes` being outside the space.
            let from: Vec<u32> = istate.iter().map(|&code| code - 1).collect();
            let to: Vec<u32> = entered
                .iter()
                .map(|&code| u32::try_from(code - 1).unwrap_or(n_codes))
                .collect();
            bridged = Stays {
                person: &id,
                start: &start,
                stop: &stop,
                from: &from,
                to: &to,
                weight: weight.as_deref(),
                cluster: Some(&family),
            }
            .data(states)?;
            bridged.as_data()
        }
    };

    // Every stop time of the arm, censoring times included, as survfit
    // reports them.
    let mut times = stop.clone();
    times.sort_by(f64::total_cmp);
    times.dedup();
    let last = *times.last().expect("an arm with rows has a stop time");

    let options = MultistateOptions::default();
    let point = multistate::estimate(&data, &times, &options)?;
    let occupation_draws = if replicates > 0 {
        Some(multistate::bootstrap(
            &data,
            &times,
            &[],
            0.0,
            Bootstrap::new(replicates, Seed(occupation_seed)),
            &options,
        )?)
    } else {
        None
    };
    let width = times.len() * states;
    let mut occupation = Vec::with_capacity(cells);
    for &age in &params.ages {
        let at = last_at_or_before(&times, age);
        for state in 0..states {
            if age > last {
                occupation.push(EMPTY);
                continue;
            }
            let (estimate, at_risk) = match at {
                Some(t) => (
                    point.probabilities()[t * states + state],
                    Some(point.at_risk()[t]),
                ),
                None => (point.initial()[state], None),
            };
            // Before the first stop time each replicate holds its own
            // opening distribution, which the bootstrap does not return.
            let draws = at.and_then(|t| {
                occupation_draws.as_ref().map(|by_replicate| {
                    (0..replicates)
                        .map(|r| by_replicate.values()[r * width + t * states + state])
                        .collect::<Vec<f64>>()
                })
            });
            occupation.push(Cell {
                estimate: Some(estimate),
                at_risk,
                draws,
            });
        }
    }

    let mut time_in_state = Vec::new();
    if params.time_in_state {
        let origin = params.origin.expect("checked with time_in_state");
        let drawn = if replicates > 0 {
            Some(multistate::bootstrap(
                &data,
                &times,
                &params.ages,
                origin,
                Bootstrap::new(replicates, Seed(expectancy_seed)),
                &options,
            )?)
        } else {
            None
        };
        let horizons = params.ages.len() * states;
        for (h, &age) in params.ages.iter().enumerate() {
            let totals = lowlevel::integrate(
                point.probabilities(),
                &times,
                point.initial(),
                states,
                age,
                origin,
            )?;
            for (state, &total) in totals.iter().enumerate() {
                time_in_state.push(Cell {
                    estimate: Some(total),
                    at_risk: None,
                    draws: drawn.as_ref().map(|replicated| {
                        (0..replicates)
                            .map(|r| replicated.values()[r * horizons + h * states + state])
                            .collect()
                    }),
                });
            }
        }
    }
    Ok(ArmResult {
        occupation,
        time_in_state,
    })
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a `from` that is
/// none of the states, and data the estimator refuses: overlapping stays, a
/// stay of no length, a return in another state after a gap under `refuse`,
/// a stay that starts in another state where the one before it ended, a time
/// or weight that is not finite, a negative weight, an arm whose opening rows
/// carry no weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let columns = columns(batch, params)?;
    let states = params.states.len();
    let n_codes = u32::try_from(states)
        .map_err(|_| Error::input("parameter states: more states than 2^32 - 1"))?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let mut table = Table::default();
    for (i, (name, flag)) in ARMS.iter().enumerate() {
        let rows: Vec<usize> = (0..batch.num_rows())
            .filter(|&r| columns.exposed[r] == *flag)
            .collect();
        let result = arm(
            &columns,
            &rows,
            params,
            seeds(params, i, name),
            states,
            n_codes,
            params.replicates as usize,
        )?;
        for (measure, cells) in [
            ("occupation", &result.occupation),
            ("time_in_state", &result.time_in_state),
        ] {
            for (c, cell) in cells.iter().enumerate() {
                table.push(
                    name,
                    measure,
                    params.ages[c / states],
                    &params.states[c % states],
                    cell,
                    level,
                );
            }
        }
    }
    Ok(table.finish(params.draws))
}

#[derive(Default)]
struct Table {
    arm: Vec<&'static str>,
    measure: Vec<&'static str>,
    age: Vec<f64>,
    state: Vec<String>,
    estimate: Vec<Option<f64>>,
    lower: Vec<Option<f64>>,
    upper: Vec<Option<f64>>,
    at_risk: Vec<Option<f64>>,
    replicates: Vec<i64>,
    draws: Vec<Option<Vec<f64>>>,
}

impl Table {
    fn push(
        &mut self,
        arm: &'static str,
        measure: &'static str,
        age: f64,
        state: &str,
        cell: &Cell,
        level: Level,
    ) {
        self.arm.push(arm);
        self.measure.push(measure);
        self.age.push(age);
        self.state.push(state.to_owned());
        self.estimate.push(cell.estimate);
        self.at_risk.push(cell.at_risk);
        let (low, high) = match (&cell.estimate, &cell.draws) {
            (Some(_), Some(values)) => interval(values, level),
            _ => (None, None),
        };
        self.lower.push(low);
        self.upper.push(high);
        let drawn = cell.draws.as_ref().map_or(0, Vec::len);
        self.replicates
            .push(i64::try_from(drawn).expect("counts fit an i64"));
        self.draws.push(cell.draws.clone());
    }

    fn finish(self, with_draws: bool) -> RecordBatch {
        let mut columns: Vec<(&str, ArrayRef)> = vec![
            ("arm", Arc::new(StringArray::from(self.arm))),
            ("measure", Arc::new(StringArray::from(self.measure))),
            ("age", Arc::new(Float64Array::from(self.age))),
            ("state", Arc::new(StringArray::from(self.state))),
            ("estimate", frame::optional_f64s(self.estimate)),
            ("lower", frame::optional_f64s(self.lower)),
            ("upper", frame::optional_f64s(self.upper)),
            ("at_risk", frame::optional_f64s(self.at_risk)),
            ("replicates", Arc::new(Int64Array::from(self.replicates))),
        ];
        if with_draws {
            let mut draws = ListBuilder::new(Float64Builder::new());
            for values in &self.draws {
                match values {
                    Some(values) => {
                        draws.values().append_slice(values);
                        draws.append(true);
                    }
                    None => draws.append(false),
                }
            }
            columns.push(("draws", Arc::new(draws.finish())));
        }
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The estimator `state_occupation`.
pub struct StateOccupation;

impl Estimator for StateOccupation {
    const KIND: &'static str = "state_occupation";
    const SUMMARY: &'static str = "State occupation probabilities and the time in each state of a multi-state process, by the Aalen-Johansen estimator, in each arm, with a clustered bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person and stay",
        columns: &[
            Column::required("id", Type::Integer),
            Column::required("start", Type::Double),
            Column::required("stop", Type::Double),
            Column::required("from", Type::State),
            Column::required("to", Type::State),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("arm", Type::Text),
        Column::required("measure", Type::Text),
        Column::required("age", Type::Double),
        Column::required("state", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("at_risk", Type::Double),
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
