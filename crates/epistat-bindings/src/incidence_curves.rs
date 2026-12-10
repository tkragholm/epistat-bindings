//! The cumulative incidence of each cause in each arm at every exit time, by
//! the Aalen-Johansen estimator, with the numbers at risk.
//!
//! A `risk_difference` reads the same curves at the ages asked for. This call
//! gives the curves themselves, for a figure and its risk table, and for a
//! rule that decides from the number at risk how far a curve may be shown.
//!
//! # Algorithm
//!
//! With `Y(t)` the weight at risk just before `t`, `d_k(t)` the weight leaving
//! by cause `k` at `t` and `d(t)` their sum over the causes,
//!
//! ```text
//! S(t)   = prod_{s <= t} (1 - d(s) / Y(s))
//! F_k(t) = sum_{s <= t} S(s-) d_k(s) / Y(s)
//! ```
//!
//! by [`epistat_survival::AalenJohansen`] with the tie rule of
//! `survival::aeqSurv`, each arm on its own exit times. Someone censored at
//! `t` is at risk at `t`. With an `entry` column a row is at risk after its
//! entry up to and including its exit, so a clock on which people come under
//! observation late, such as the time since a diagnosis, starts with a small
//! risk set that grows.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `time` | double | time of exit, by event or censoring |
//! | `event` | integer | cause of exit, 0 for censoring |
//! | `entry` | double, optional | time the row comes under observation, before `time`; from the start when absent |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//!
//! # The result
//!
//! One row per arm, exit time and state, the exposed first and the times
//! ascending. The first state is `event_free`, of which `estimate` is `S(t)`,
//! and then each cause by its code, of which it is `F_k(t)`; they sum to one.
//! The causes are those that occur in either arm, or `causes`. The values are
//! those just after `time`, and a time with censoring only has its rows too.
//! The other columns repeat for the states of a time:
//!
//! - `at_risk` is `Y(t)`, and `n_at_risk` the rows of positive weight behind
//!   it.
//! - `events` is `d(t)`, the weight leaving by any cause.
//!
//! A row of weight 0 is in no risk set, and a time only such rows carry is
//! left out. An arm without rows has no curve.
//!
//! # References
//!
//! 1. Aalen OO, Johansen S. An empirical transition matrix for
//!    non-homogeneous Markov chains based on censored observations.
//!    Scandinavian Journal of Statistics 1978;5:141-150.

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow_array::{Float64Array, Int64Array, RecordBatch, StringArray};
use epistat_core::{CaseWeights, StandardErrors};
use epistat_survival::aalen_johansen::Curves;
use epistat_survival::engine::SurvData;
use epistat_survival::{AalenJohansen, Surv};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type, read_params};
use crate::frame;

/// The state of those with no event yet.
const EVENT_FREE: &str = "event_free";

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The causes whose incidence is given, in the order wanted; those that
    /// occur in the frame, ascending, when empty. Every cause competes either
    /// way.
    #[serde(default)]
    pub causes: Vec<u32>,
}

/// The estimator `incidence_curves`.
pub struct IncidenceCurves;

impl Estimator for IncidenceCurves {
    const KIND: &'static str = "incidence_curves";
    const SUMMARY: &'static str = "Aalen-Johansen curves of the cumulative incidence of each cause \
        in two arms, with the numbers at risk at every exit time.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("time", Type::Double),
            Column::required("event", Type::Integer),
            Column::optional("entry", Type::Double),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("arm", Type::Text),
        Column::required("time", Type::Double),
        Column::required("state", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("at_risk", Type::Double),
        Column::required("n_at_risk", Type::Integer),
        Column::required("events", Type::Double),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        let distinct: BTreeSet<u32> = params.causes.iter().copied().collect();
        if distinct.contains(&0) || distinct.len() != params.causes.len() {
            return Err(Error::input(
                "parameter causes: name each cause once, by its code above 0",
            ));
        }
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
/// For a frame the columns' readers refuse, see [`frame`], and data the
/// estimator refuses: a negative event code, a time, entry or weight that is
/// not finite, a negative weight, and an entry not before its exit.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let optional = |name: &str| {
        batch
            .column_by_name(name)
            .map(|_| frame::f64s(batch, name))
            .transpose()
    };
    let time = frame::f64s(batch, "time")?;
    let event = frame::i32s(batch, "event")?;
    let entry = optional("entry")?;
    let weight = optional("weight")?;
    // The exposed are group 0, so their curve is first.
    let group: Vec<u32> = frame::bools(batch, "exposed")?
        .into_iter()
        .map(|exposed| u32::from(!exposed))
        .collect();
    let observed: BTreeSet<u32> = event
        .iter()
        .filter_map(|&code| u32::try_from(code).ok())
        .filter(|&code| code > 0)
        .collect();
    let causes = if params.causes.is_empty() {
        observed.iter().copied().collect()
    } else {
        params.causes.clone()
    };
    let n_codes = observed.iter().chain(&causes).copied().max().unwrap_or(1);

    let mut builder = SurvData::builder(&time, &event).n_codes(n_codes);
    if let Some(entry) = &entry {
        builder = builder.entry(entry);
    }
    if let Some(weight) = &weight {
        builder = builder.weights(CaseWeights::new(weight)?);
    }
    let curves = curves(&builder.build()?, Some(&group))?;

    Ok(table(&curves, &causes))
}

/// The Aalen-Johansen curves of `data` in `groups`, without standard errors.
/// Data without a row of positive weight have no curves, which
/// [`AalenJohansen`] refuses as an empty curve.
///
/// # Errors
///
/// As [`AalenJohansen::fit_data`].
pub(crate) fn curves(data: &SurvData<'_>, groups: Option<&[u32]>) -> Result<Curves> {
    if data.n_used() == 0 {
        return Ok(Curves::default());
    }
    Ok(AalenJohansen::new(Surv::engine())
        .se(StandardErrors::None)
        .fit_data(data, groups)?
        .into_curves())
}

/// The result frame of `curves`, with the incidences of `causes`.
fn table(curves: &Curves, causes: &[u32]) -> RecordBatch {
    let mut states = vec![(EVENT_FREE.to_owned(), curves.event_free())];
    for cause in causes {
        let of_cause = curves.causes().iter().zip(curves.cif());
        states.extend(
            of_cause
                .filter(|(code, _)| *code == cause)
                .map(|(code, incidence)| (code.to_string(), incidence.as_slice())),
        );
    }
    let rows = || (0..curves.time().len()).flat_map(|row| states.iter().map(move |s| (row, s)));
    let per_time = |values: &[f64]| -> Arc<Float64Array> {
        Arc::new(rows().map(|(row, _)| Some(values[row])).collect())
    };
    let arm = |row: usize| ["exposed", "comparator"][curves.group()[row] as usize];
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a number of rows, held as a double"
    )]
    let people = |row: usize| curves.n_at_risk()[row] as i64;
    RecordBatch::try_from_iter_with_nullable([
        (
            "arm",
            Arc::new(StringArray::from_iter_values(rows().map(|(row, _)| arm(row)))) as _,
            true,
        ),
        ("time", per_time(curves.time()) as _, true),
        (
            "state",
            Arc::new(StringArray::from_iter_values(
                rows().map(|(_, (state, _))| state.as_str()),
            )) as _,
            true,
        ),
        (
            "estimate",
            Arc::new(Float64Array::from_iter_values(
                rows().map(|(row, (_, probability))| probability[row]),
            )) as _,
            true,
        ),
        ("at_risk", per_time(curves.n_risk()) as _, true),
        (
            "n_at_risk",
            Arc::new(Int64Array::from_iter_values(rows().map(|(row, _)| people(row)))) as _,
            true,
        ),
        ("events", per_time(curves.n_event()) as _, true),
    ])
    .expect("columns of one length")
}
