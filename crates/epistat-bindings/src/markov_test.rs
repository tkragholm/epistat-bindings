//! The Titman-Putter test of the Markov property for transitions of a
//! multi-state process, in each arm.
//!
//! The test is [`epistat_survival::engine::markov::test`], on the stays of an arm
//! made into multi-state data by
//! [`epistat_survival::multistate::Stays::data`], which joins a stay of no
//! length to the stay it ends and bridges a return in another state after a
//! gap with a row of weight 0 that the test leaves out. For a transition from
//! `h` to `l` the qualifying states are `h` and every other state of the
//! space that a stay of the arm ends in `h` from, in the order of `states`.
//! A landmark `s` is occupied by the stays with `start < s <= stop`. The
//! wild bootstrap draws one standard normal multiplier per stay at risk, and
//! the p-value is `(1 + c) / (1 + B)` with `c` of `B` replicates at or above
//! the observed statistic.
//!
//! # The frame
//!
//! One row per person and stay: the interval `(start, stop]` spent in state
//! `from` and ending in state `to`.
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `id` | integer | the person |
//! | `start`, `stop` | double | the interval, on the time axis of the landmarks |
//! | `from` | text, factor or integer | the state of the stay, one of `states` |
//! | `to` | text, factor or integer | the state entered at `stop`; a value that is not one of `states` ends follow-up |
//! | `exposed` | Boolean | the arm |
//!
//! The test is unweighted. Stays of one person that overlap, and a stay that
//! starts where the one before it ended in another state, are refused.
//!
//! # Seeds
//!
//! Without `slice`, transition `t`, counted from 0 in the order given, is
//! seeded in the exposed arm with `epistat_rng::replicate_seed(seed, 2 t)` and
//! in the comparator arm with `replicate_seed(seed, 2 t + 1)`. With `slice`,
//! by the rule of [`crate::seed`] under the root `seed`, from the slice
//! `<slice>|<from>|<to>|<arm>`, where the arm is written `True` for the
//! exposed and `False` for the comparators. Replicate `r` draws its
//! multipliers from `replicate_seed(base, r)`.
//!
//! # The result
//!
//! For each transition in the order given, each arm, the exposed first, each
//! landmark in the order given and each qualifying state, the origin first:
//! `arm`, `from`, `to`, `landmark`, `qualifying`, `trace`, `variance`,
//! `normalised_trace`, `events_after` (the transitions after the landmark),
//! `occupied` (the stays at risk whose person occupied the qualifying state at
//! the landmark), `statistic` and `p_value`, the last two the same on every
//! row of a qualifying state.
//!
//! - A transition has no rows in an arm with no stay in its origin or none
//!   that ends in its target.
//! - `normalised_trace` is the trace over the square root of its variance,
//!   null where the variance is not positive.
//! - `statistic` is the mean over the landmarks of the absolute normalised
//!   traces, a landmark without one adding 0. It is null for a qualifying
//!   state whose variance is positive at no landmark, which has no test, and
//!   `p_value` is null there and without replicates.
//!
//! A transition whose landmarks no stay at risk in its origin covers is
//! refused: every trace would be 0, and the usual cause is landmarks on
//! another time axis than the stays.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, Seed};
use epistat_rng::replicate_seed;
use epistat_survival::engine::markov::{self, MarkovOptions};
use epistat_survival::multistate::Stays;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type};
use crate::error::{Error, Result};
use crate::frame;
use crate::seed::slice_seed;
use crate::state_occupation::state_codes;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The state space.
    pub states: Vec<String>,
    /// The transitions tested, each a pair of states, from and to.
    pub transitions: Vec<[String; 2]>,
    /// The landmarks, on the time axis of the stays.
    pub landmarks: Vec<f64>,
    /// Wild bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the multipliers: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The slice whose seeds the multipliers take, see the module
    /// documentation.
    pub slice: Option<String>,
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no state, a state named twice, no transition, a
    /// transition from a state to itself or naming a state that is not one of
    /// `states`, and no landmark or one that is not finite.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        params.check()?;
        Ok(params)
    }

    fn check(&self) -> Result<()> {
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
        if self.transitions.is_empty() {
            return Err(Error::input("parameter transitions: names no transition"));
        }
        for [from, to] in &self.transitions {
            if from == to {
                return Err(Error::input(format!(
                    "parameter transitions: \"{from}\" to itself is not a transition"
                )));
            }
            for state in [from, to] {
                if !self.states.contains(state) {
                    return Err(Error::input(format!(
                        "parameter transitions: \"{state}\" is not one of the states"
                    )));
                }
            }
        }
        if self.landmarks.is_empty() {
            return Err(Error::input("parameter landmarks: names no landmark"));
        }
        if let Some(landmark) = self.landmarks.iter().find(|l| !l.is_finite()) {
            return Err(Error::input(format!(
                "parameter landmarks: {landmark} is not finite"
            )));
        }
        Ok(())
    }

    /// The base seed of transition `t` in arm `arm`, 0 for the exposed.
    fn base_seed(&self, t: usize, arm: usize) -> u64 {
        match &self.slice {
            Some(slice) => {
                let [from, to] = &self.transitions[t];
                let flag = if arm == 0 { "True" } else { "False" };
                slice_seed(self.seed, &format!("{slice}|{from}|{to}|{flag}"), 0)
            }
            None => replicate_seed(Seed(self.seed), 2 * t as u64 + arm as u64).value(),
        }
    }
}

/// The two arms, in the order of the result.
const ARMS: [(&str, bool); 2] = [("exposed", true), ("comparator", false)];

/// The stays of one arm, with the states as ranks in the space: a `to`
/// outside it is the rank one past the last state.
struct Arm {
    person: Vec<u32>,
    start: Vec<f64>,
    stop: Vec<f64>,
    from: Vec<u32>,
    to: Vec<u32>,
}

impl Arm {
    fn of(batch: &RecordBatch, params: &Params, exposed: bool) -> Result<Self> {
        let states = u32::try_from(params.states.len())
            .map_err(|_| Error::input("parameter states: more states than 2^32 - 1"))?;
        let from = state_codes(batch, "from", &params.states)?;
        if let Some(row) = from.iter().position(|&code| code == 0) {
            return Err(Error::input(format!(
                "column from holds a state that is not one of the parameter states in row {row}"
            )));
        }
        let to = state_codes(batch, "to", &params.states)?;
        let id = frame::u32s(batch, "id")?;
        let start = frame::f64s(batch, "start")?;
        let stop = frame::f64s(batch, "stop")?;
        let arm = frame::bools(batch, "exposed")?;
        let rows: Vec<usize> = (0..batch.num_rows())
            .filter(|&r| arm[r] == exposed)
            .collect();
        Ok(Self {
            person: rows.iter().map(|&r| id[r]).collect(),
            start: rows.iter().map(|&r| start[r]).collect(),
            stop: rows.iter().map(|&r| stop[r]).collect(),
            from: rows.iter().map(|&r| from[r] - 1).collect(),
            to: rows
                .iter()
                .map(|&r| if to[r] == 0 { states } else { to[r] - 1 })
                .collect(),
        })
    }

    /// The qualifying states of the transition from `origin`, as ranks: the
    /// origin, then each other state that a stay ends in the origin from, in
    /// rank order.
    fn qualifying(&self, origin: u32, states: u32) -> Vec<u32> {
        let mut leads_in = vec![false; states as usize];
        for (&from, &to) in self.from.iter().zip(&self.to) {
            if to == origin && from != origin {
                leads_in[from as usize] = true;
            }
        }
        std::iter::once(origin)
            .chain((0..states).filter(|&s| leads_in[s as usize]))
            .collect()
    }
}

/// The rank of `state` in the space.
fn rank(params: &Params, state: &str) -> u32 {
    let at = params
        .states
        .iter()
        .position(|s| s == state)
        .expect("the transitions name states of the space");
    u32::try_from(at).expect("fewer states than 2^32")
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a `from` that is
/// none of the states, stays the estimator refuses (an overlap, a stay that
/// starts in another state where the one before it ended, a time that is not
/// finite or a stay that ends before it starts) and a transition whose
/// landmarks no stay at risk covers.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let states = u32::try_from(params.states.len())
        .map_err(|_| Error::input("parameter states: more states than 2^32 - 1"))?;
    let arms = [
        Arm::of(batch, params, true)?,
        Arm::of(batch, params, false)?,
    ];
    let data = arms
        .iter()
        .map(|arm| {
            Stays {
                person: &arm.person,
                start: &arm.start,
                stop: &arm.stop,
                from: &arm.from,
                to: &arm.to,
                weight: None,
                cluster: None,
            }
            .data(states as usize)
            .map_err(Error::from)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut table = Table::default();
    for (t, [from, to]) in params.transitions.iter().enumerate() {
        let (origin, target) = (rank(params, from), rank(params, to));
        for (a, (arm_name, _)) in ARMS.iter().enumerate() {
            let arm = &arms[a];
            let at_risk = arm.from.contains(&origin);
            let reached = arm
                .from
                .iter()
                .zip(&arm.to)
                .any(|(&f, &t)| f == origin && t == target);
            if !at_risk || !reached {
                continue;
            }
            let qualifying = arm.qualifying(origin, states);
            let codes: Vec<u32> = qualifying.iter().map(|&r| r + 1).collect();
            let result = markov::test(
                &data[a].as_data(),
                &codes,
                target + 1,
                &params.landmarks,
                Bootstrap::new(params.replicates as usize, Seed(params.base_seed(t, a))),
                &MarkovOptions::default(),
            )?;
            if result.n_occupied().iter().all(|&n| n == 0.0) {
                return Err(Error::input(format!(
                    "the transition from \"{from}\" to \"{to}\" in the {arm_name} arm: no \
                     landmark falls inside a stay at risk, so every trace would be 0; the \
                     landmarks and the stays are on different time axes"
                )));
            }
            let width = qualifying.len();
            for (l, &landmark) in params.landmarks.iter().enumerate() {
                for (q, &state) in qualifying.iter().enumerate() {
                    let slot = l * width + q;
                    let variance = result.variance()[slot];
                    table.arm.push(arm_name);
                    table.from.push(from.clone());
                    table.to.push(to.clone());
                    table.landmark.push(landmark);
                    table.qualifying.push(params.states[state as usize].clone());
                    table.trace.push(Some(result.trace()[slot]));
                    table.variance.push(Some(variance));
                    table.normalised.push(result.normalised_trace()[slot]);
                    table.events_after.push(Some(result.n_events_after()[l]));
                    table.occupied.push(Some(result.n_occupied()[slot]));
                    table.statistic.push(result.statistic()[q]);
                    table.p_value.push(result.p_value()[q]);
                }
            }
        }
    }
    Ok(table.finish())
}

#[derive(Default)]
struct Table {
    arm: Vec<&'static str>,
    from: Vec<String>,
    to: Vec<String>,
    landmark: Vec<f64>,
    qualifying: Vec<String>,
    trace: Vec<Option<f64>>,
    variance: Vec<Option<f64>>,
    normalised: Vec<Option<f64>>,
    events_after: Vec<Option<f64>>,
    occupied: Vec<Option<f64>>,
    statistic: Vec<Option<f64>>,
    p_value: Vec<Option<f64>>,
}

impl Table {
    fn finish(self) -> RecordBatch {
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("arm", Arc::new(StringArray::from(self.arm))),
            ("from", Arc::new(StringArray::from(self.from))),
            ("to", Arc::new(StringArray::from(self.to))),
            ("landmark", Arc::new(Float64Array::from(self.landmark))),
            ("qualifying", Arc::new(StringArray::from(self.qualifying))),
            ("trace", frame::optional_f64s(self.trace)),
            ("variance", frame::optional_f64s(self.variance)),
            ("normalised_trace", frame::optional_f64s(self.normalised)),
            ("events_after", frame::optional_f64s(self.events_after)),
            ("occupied", frame::optional_f64s(self.occupied)),
            ("statistic", frame::optional_f64s(self.statistic)),
            ("p_value", frame::optional_f64s(self.p_value)),
        ];
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The estimator `markov_test`.
pub struct MarkovTest;

impl Estimator for MarkovTest {
    const KIND: &'static str = "markov_test";
    const SUMMARY: &'static str = "The Titman-Putter test of the Markov property for transitions of a multi-state process, in each arm.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person and stay",
        columns: &[
            Column::required("id", Type::Integer),
            Column::required("start", Type::Double),
            Column::required("stop", Type::Double),
            Column::required("from", Type::State),
            Column::required("to", Type::State),
            Column::required("exposed", Type::Boolean),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("arm", Type::Text),
        Column::required("from", Type::Text),
        Column::required("to", Type::Text),
        Column::required("landmark", Type::Double),
        Column::required("qualifying", Type::Text),
        Column::required("trace", Type::Double),
        Column::required("variance", Type::Double),
        Column::required("normalised_trace", Type::Double),
        Column::required("events_after", Type::Double),
        Column::required("occupied", Type::Double),
        Column::required("statistic", Type::Double),
        Column::required("p_value", Type::Double),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Self::Params> {
        Params::from_toml(text)
    }

    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}
