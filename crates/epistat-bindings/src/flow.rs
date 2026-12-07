//! The people left after each of a sequence of criteria, as a flow diagram
//! of a study counts them.
//!
//! The criteria of `applied` are applied in order: each is counted on the
//! people who passed the ones before it, so a person who fails two is
//! excluded by the first. A criterion of `reported` excludes no one. It is
//! counted on the people who pass every applied criterion, so the criteria
//! reported do not depend on each other.
//!
//! `excluded_with` names, for a criterion, a flag to count among the people
//! it excludes, such as those who had lived in the area before among those
//! who did not live there at entry.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | each of `applied` and `reported` | Boolean | whether the person passes the criterion |
//! | each flag of `excluded_with` | Boolean | whether the person has the flag |
//! | `people` | integer, optional | the number of people the row stands for; 1 when absent |
//!
//! A column is read only in the rows it decides something for, and may be
//! null in the others: an applied criterion where every earlier one is
//! passed, a reported one where every applied one is, and a flag where its
//! criterion excludes. A criterion applied outside the frame, such as a
//! restriction whose excluded people are known only by their number, is a
//! column of its own with one row for those people.
//!
//! # The result
//!
//! One row for the people of the frame, whose `step` is null, then one per
//! criterion of `applied` and of `reported`, in their order.
//!
//! | column | meaning |
//! | --- | --- |
//! | `step` | the criterion |
//! | `applied` | whether it is applied; true on the first row |
//! | `before` | the people it is counted on; null on the first row |
//! | `after` | those who pass it |
//! | `excluded` | those who do not; null on the first row |
//! | `excluded_with` | those who do not and have its flag; null for a criterion without one |

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::descriptives::distinct;
use crate::error::{Error, Result};
use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type, read_params};
use crate::frame;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The Boolean columns of the criteria applied, in order.
    pub applied: Vec<String>,
    /// The Boolean columns of the criteria counted on the people who pass
    /// every applied one, and not applied.
    #[serde(default)]
    pub reported: Vec<String>,
    /// A table from a criterion to the Boolean column counted among the
    /// people it excludes.
    #[serde(default)]
    pub excluded_with: BTreeMap<String, String>,
}

/// The estimator `flow`.
pub struct Flow;

impl Estimator for Flow {
    const KIND: &'static str = "flow";
    const SUMMARY: &'static str = "The people left after each of a sequence of criteria.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person, or per group of people who pass and fail the same criteria",
        columns: &[
            Column::required("<applied>", Type::Boolean),
            Column::required("<reported>", Type::Boolean),
            Column::required("<excluded_with>", Type::Boolean),
            Column::optional("people", Type::Integer),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("step", Type::Text),
        Column::required("applied", Type::Boolean),
        Column::required("before", Type::Integer),
        Column::required("after", Type::Integer),
        Column::required("excluded", Type::Integer),
        Column::required("excluded_with", Type::Integer),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        let criteria = [params.applied.clone(), params.reported.clone()].concat();
        distinct("applied and reported", &criteria)?;
        if let Some(name) = params
            .excluded_with
            .keys()
            .find(|name| !criteria.contains(name))
        {
            return Err(Error::input(format!(
                "parameter excluded_with: {name} is not a criterion of applied or reported"
            )));
        }
        Ok(params)
    }

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}

/// One criterion's counts.
struct Step {
    name: Option<String>,
    applied: bool,
    before: Option<i64>,
    after: i64,
    excluded: Option<i64>,
    excluded_with: Option<i64>,
}

/// The value of `name` in `row`, which the count needs.
fn known(column: &[Option<bool>], name: &str, row: usize) -> Result<bool> {
    column[row].ok_or_else(|| {
        Error::input(format!(
            "column {name} has a null in row {row}, whose people it is counted on"
        ))
    })
}

/// The people of `rows`.
fn total(people: &[u32], rows: &[usize]) -> i64 {
    rows.iter().map(|&row| i64::from(people[row])).sum()
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], and a null where a
/// criterion or flag is read.
#[expect(
    clippy::missing_panics_doc,
    reason = "every column has a value per step"
)]
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let people = if batch.column_by_name("people").is_some() {
        frame::u32s(batch, "people")?.into_owned()
    } else {
        vec![1; batch.num_rows()]
    };
    let mut left: Vec<usize> = (0..batch.num_rows()).collect();
    let mut steps = vec![Step {
        name: None,
        applied: true,
        before: None,
        after: total(&people, &left),
        excluded: None,
        excluded_with: None,
    }];
    let criteria = params
        .applied
        .iter()
        .map(|name| (name, true))
        .chain(params.reported.iter().map(|name| (name, false)));
    for (name, applied) in criteria {
        let criterion = frame::observed_bools(batch, name)?;
        let (mut pass, mut fail) = (Vec::new(), Vec::new());
        for &row in &left {
            if known(&criterion, name, row)? {
                pass.push(row);
            } else {
                fail.push(row);
            }
        }
        let excluded_with = match params.excluded_with.get(name) {
            Some(flag) => {
                let column = frame::observed_bools(batch, flag)?;
                let mut having = Vec::new();
                for &row in &fail {
                    if known(&column, flag, row)? {
                        having.push(row);
                    }
                }
                Some(total(&people, &having))
            }
            None => None,
        };
        steps.push(Step {
            name: Some(name.clone()),
            applied,
            before: Some(total(&people, &left)),
            after: total(&people, &pass),
            excluded: Some(total(&people, &fail)),
            excluded_with,
        });
        if applied {
            left = pass;
        }
    }
    let count = |value: fn(&Step) -> Option<i64>| -> ArrayRef {
        Arc::new(steps.iter().map(value).collect::<Int64Array>())
    };
    Ok(RecordBatch::try_from_iter_with_nullable([
        (
            "step",
            Arc::new(
                steps
                    .iter()
                    .map(|step| step.name.as_deref())
                    .collect::<StringArray>(),
            ) as ArrayRef,
            true,
        ),
        (
            "applied",
            Arc::new(BooleanArray::from(
                steps.iter().map(|step| step.applied).collect::<Vec<_>>(),
            )),
            true,
        ),
        ("before", count(|step| step.before), true),
        ("after", count(|step| Some(step.after)), true),
        ("excluded", count(|step| step.excluded), true),
        ("excluded_with", count(|step| step.excluded_with), true),
    ])
    .expect("columns of one length"))
}
