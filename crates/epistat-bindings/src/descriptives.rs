//! A description of the rows of a frame by the levels of named columns:
//! counts, shares, means and standard deviations, with no contrast and no
//! interval.
//!
//! A cell is one combination of the levels of the `by` columns that occurs in
//! the frame, or the whole frame without `by`. In each cell the call counts
//! the people and describes three sorts of column, each sort optional:
//!
//! - a flag, a Boolean: the number of people with it and their share;
//! - a category, a grouping column: the number of people at each level and
//!   their share;
//! - a value, a number: its mean and standard deviation.
//!
//! # Denominators
//!
//! A null marks something that is not observed. The denominator of a flag, a
//! category or a value is the people of the cell in whom it is observed, so
//! it may differ from one column to the next. `among` narrows the denominator
//! of a flag to the people with another flag, and counts the flag among them
//! only: with `among = { treated = "eligible" }`, `treated` is the treated
//! among the eligible. `null_level` makes a null in a category a level of its
//! own under that name, which puts everyone in the denominator.
//!
//! # Weights
//!
//! `weight` names a column of weights, such as those that standardise one arm
//! to another. `people`, `n` and `count` stay numbers of people, `weighted`
//! is the sum of the weights of the people `count` counts, and `share` is that
//! sum over the weights of the denominator. A weighted call describes flags
//! and categories only.
//!
//! # Sums
//!
//! With `x_i` the `n` observed values of a cell,
//!
//! ```text
//! mean = sum(x_i) / n,
//! sd   = sqrt(sum((x_i - mean)^2) / (n - 1)),
//! ```
//!
//! R's `mean` and `sd`. Both sums are correctly rounded,
//! [`epistat_stats::sum::exact`], so the order of the rows does not matter, and
//! so are the sums of weights. A share is the quotient of two counts, or of two
//! sums of weights.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | each of `by` | integer, Boolean, text or factor | the levels that make the cells; no nulls |
//! | each of `flags` | Boolean | whether the person has the flag; a null is not observed |
//! | each of `categories` | integer, Boolean, text or factor | the level of the person; a null is not observed |
//! | each of `values` | double, integer or Boolean | the value; a null is not observed, and others are finite |
//! | `weight` | double or integer | the weight, finite and not negative; no nulls |
//!
//! Each row counts as one person. A person in several rows of a cell is
//! counted in each.
//!
//! # The result
//!
//! The cells come in the order of the levels of the first `by` column, then
//! of the second, and so on, see [`frame::Levels`]. Each cell has a row of
//! its own with a null `variable`, then one row per flag, one per level of
//! each category that occurs in the cell, and one per value, in the order
//! the parameters name them. A level that no one in the cell has gets no row,
//! as a combination of `by` levels that does not occur gets no cell. Every
//! row has the levels of the `by` columns, as text under the columns' own
//! names, and
//!
//! | column | meaning |
//! | --- | --- |
//! | `variable` | the flag, category or value; null on the row of the cell |
//! | `level` | the level of a category |
//! | `people` | the people of the cell |
//! | `n` | the denominator: the people in whom the column is observed, with the flag it is read among |
//! | `count` | the people with the flag or at the level |
//! | `share` | `count / n`, or the same quotient of weights; null when the denominator is 0 |
//! | `weighted` | the weights of the people counted, on the row of the cell of everyone in it; null without `weight` |
//! | `mean`, `sd` | of a value; null without an observed value, and the deviation also with one |
//!
//! The `count` of a flag is null when the cell has people and the flag is
//! observed in none of them, since it is then unknown and not 0. A value that
//! is 0 or 1 wherever the cell observes it also has its ones in `count` and
//! their share, so an indicator held as a number reads as the flag it is.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use epistat_core::CaseWeights;
use epistat_stats::sum;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type, read_params};
use crate::frame::{self, Levels};
use crate::mean_difference::observed;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The columns whose levels make the cells; none for the whole frame.
    #[serde(default)]
    pub by: Vec<String>,
    /// The Boolean columns counted.
    #[serde(default)]
    pub flags: Vec<String>,
    /// A table from a flag to the flag it is counted among, also one of
    /// `flags`.
    #[serde(default)]
    pub among: BTreeMap<String, String>,
    /// The grouping columns whose levels are counted.
    #[serde(default)]
    pub categories: Vec<String>,
    /// The level a null in a category is counted as; without it a null is in
    /// no level and no denominator.
    pub null_level: Option<String>,
    /// The columns whose mean and standard deviation are given.
    #[serde(default)]
    pub values: Vec<String>,
    /// The column of the weights of the shares; none counts everyone once.
    /// Not with `values`.
    pub weight: Option<String>,
}

/// The columns of the result besides those of `by`.
const COLUMNS: [&str; 9] = [
    "variable", "level", "people", "n", "count", "share", "weighted", "mean", "sd",
];

/// The estimator `descriptives`.
pub struct Descriptives;

impl Estimator for Descriptives {
    const KIND: &'static str = "descriptives";
    const SUMMARY: &'static str =
        "Counts, shares, means and standard deviations by the levels of named columns.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("<by>", Type::Level),
            Column::required("<flags>", Type::Boolean),
            Column::required("<categories>", Type::Level),
            Column::required("<values>", Type::Number),
            Column::required("<weight>", Type::Double),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::optional("<by>", Type::Text),
        Column::required("variable", Type::Text),
        Column::required("level", Type::Text),
        Column::required("people", Type::Integer),
        Column::required("n", Type::Integer),
        Column::required("count", Type::Integer),
        Column::required("share", Type::Double),
        Column::required("weighted", Type::Double),
        Column::required("mean", Type::Double),
        Column::required("sd", Type::Double),
    ];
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

fn check(params: &Params) -> Result<()> {
    distinct("by", &params.by)?;
    for name in &params.by {
        if COLUMNS.contains(&name.as_str()) {
            return Err(Error::input(format!(
                "parameter by: {name} is a column of the result; rename it in the frame"
            )));
        }
    }
    let described: Vec<String> = [&params.flags, &params.categories, &params.values]
        .into_iter()
        .flatten()
        .cloned()
        .collect();
    distinct("flags, categories and values", &described)?;
    if params.weight.is_some() && !params.values.is_empty() {
        return Err(Error::input(
            "parameter weight: not with values; a weighted mean of an arm is a row of mean_contrasts",
        ));
    }
    for (flag, other) in &params.among {
        for name in [flag, other] {
            if !params.flags.contains(name) {
                return Err(Error::input(format!(
                    "parameter among: {name} is not one of flags"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn distinct(parameter: &str, names: &[String]) -> Result<()> {
    match names
        .iter()
        .enumerate()
        .find(|(i, name)| names[..*i].contains(name))
    {
        Some((_, name)) => Err(Error::input(format!(
            "parameter {parameter}: {name} is named twice"
        ))),
        None => Ok(()),
    }
}

/// One row of the result besides the levels of its cell.
#[derive(Default)]
struct Row {
    cell: usize,
    variable: Option<String>,
    level: Option<String>,
    people: usize,
    n: usize,
    count: Option<usize>,
    share: Option<f64>,
    weighted: Option<f64>,
    mean: Option<f64>,
    sd: Option<f64>,
}

/// `count / n`, or `None` when `n` is 0.
#[expect(
    clippy::cast_precision_loss,
    reason = "a frame has far fewer than 2^53 rows"
)]
fn share(count: usize, n: usize) -> Option<f64> {
    (n > 0).then(|| count as f64 / n as f64)
}

/// The people of a denominator and, with `weight`, the sum of their weights.
struct Denominator<'a> {
    n: usize,
    weight: Option<(&'a [f64], f64)>,
}

impl<'a> Denominator<'a> {
    fn of(people: &[usize], weight: Option<&'a [f64]>) -> Self {
        Denominator {
            n: people.len(),
            weight: weight.map(|w| (w, total(w, people))),
        }
    }

    /// `row` with the count, the weights and the share of `counted`.
    fn describe(&self, counted: &[usize], row: Row) -> Row {
        let weighted = self.weight.map(|(w, _)| total(w, counted));
        Row {
            n: self.n,
            count: Some(counted.len()),
            share: match (weighted, self.weight) {
                (Some(part), Some((_, whole))) => (whole > 0.0).then(|| part / whole),
                _ => share(counted.len(), self.n),
            },
            weighted,
            ..row
        }
    }
}

/// The sum of the weights of the rows `people`.
fn total(weight: &[f64], people: &[usize]) -> f64 {
    sum::exact(people.iter().map(|&row| weight[row]))
}

/// The mean and the standard deviation of `values`.
#[expect(
    clippy::cast_precision_loss,
    reason = "a frame has far fewer than 2^53 rows"
)]
fn mean_sd(values: &[f64]) -> (Option<f64>, Option<f64>) {
    let n = values.len();
    if n == 0 {
        return (None, None);
    }
    let mean = sum::exact(values.iter().copied()) / n as f64;
    let sd = (n > 1).then(|| {
        let squares = sum::exact(values.iter().map(|x| (x - mean) * (x - mean)));
        (squares / (n - 1) as f64).sqrt()
    });
    (Some(mean), sd)
}

/// A category: the code of each row and the label of each code.
pub(crate) struct Category<'a> {
    name: &'a str,
    pub(crate) codes: Vec<Option<u32>>,
    pub(crate) labels: Vec<String>,
}

/// The category `name`, its nulls at the level `null_level` when given.
pub(crate) fn category<'a>(
    batch: &RecordBatch,
    name: &'a str,
    null_level: Option<&str>,
) -> Result<Category<'a>> {
    let (mut codes, mut labels) = frame::group_levels(batch, name)?;
    if let Some(null_level) = null_level {
        if labels.iter().any(|label| label == null_level) {
            return Err(Error::input(format!(
                "column {name} has the level \"{null_level}\", which null_level names for its nulls"
            )));
        }
        let next = u32::try_from(labels.len())
            .map_err(|_| Error::input(format!("column {name} has too many levels")))?;
        for code in &mut codes {
            code.get_or_insert(next);
        }
        labels.push(null_level.to_owned());
    }
    Ok(Category {
        name,
        codes,
        labels,
    })
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value that is
/// not finite, a weight that is negative or not finite, and a category with
/// the level `null_level` names.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let by: Vec<Levels> = params
        .by
        .iter()
        .map(|name| frame::levels(batch, name))
        .collect::<Result<_>>()?;
    let flags: BTreeMap<&str, Vec<Option<bool>>> = params
        .flags
        .iter()
        .map(|name| Ok((name.as_str(), frame::observed_bools(batch, name)?)))
        .collect::<Result<_>>()?;
    let categories: Vec<Category<'_>> = params
        .categories
        .iter()
        .map(|name| category(batch, name, params.null_level.as_deref()))
        .collect::<Result<_>>()?;
    let values: Vec<(&str, Vec<Option<f64>>)> = params
        .values
        .iter()
        .map(|name| Ok((name.as_str(), observed(batch, name)?)))
        .collect::<Result<_>>()?;

    let weight = match &params.weight {
        Some(name) => {
            let weight = frame::f64s(batch, name)?;
            CaseWeights::new(&weight)
                .map_err(|error| Error::classified_in(format!("column {name}"), &error))?;
            Some(weight)
        }
        None => None,
    };
    let weight = weight.as_deref();

    let mut members: BTreeMap<Vec<u32>, Vec<usize>> = BTreeMap::new();
    if by.is_empty() {
        members.insert(Vec::new(), Vec::new());
    }
    for row in 0..batch.num_rows() {
        let key = by.iter().map(|levels| levels.codes[row]).collect();
        members.entry(key).or_default().push(row);
    }

    let mut rows: Vec<Row> = Vec::new();
    for (cell, people) in members.values().enumerate() {
        let of = |variable: &str| Row {
            cell,
            variable: Some(variable.to_owned()),
            people: people.len(),
            ..Row::default()
        };
        rows.push(Row {
            cell,
            people: people.len(),
            n: people.len(),
            weighted: weight.map(|w| total(w, people)),
            ..Row::default()
        });
        for name in &params.flags {
            let flag = &flags[name.as_str()];
            let among = params.among.get(name).map(|other| &flags[other.as_str()]);
            let observed: Vec<usize> = people
                .iter()
                .copied()
                .filter(|&row| flag[row].is_some())
                .collect();
            let known = !observed.is_empty() || people.is_empty();
            let denominator: Vec<usize> = observed
                .into_iter()
                .filter(|&row| among.is_none_or(|other| other[row] == Some(true)))
                .collect();
            let counted: Vec<usize> = denominator
                .iter()
                .copied()
                .filter(|&row| flag[row] == Some(true))
                .collect();
            let row = Denominator::of(&denominator, weight).describe(&counted, of(name));
            rows.push(Row {
                count: row.count.filter(|_| known),
                weighted: row.weighted.filter(|_| known),
                ..row
            });
        }
        for category in &categories {
            let mut observed = Vec::with_capacity(people.len());
            let mut members = vec![Vec::new(); category.labels.len()];
            for &row in people {
                if let Some(code) = category.codes[row] {
                    observed.push(row);
                    members[code as usize].push(row);
                }
            }
            let denominator = Denominator::of(&observed, weight);
            for (label, members) in category.labels.iter().zip(&members) {
                if !members.is_empty() {
                    rows.push(Row {
                        level: Some(label.clone()),
                        ..denominator.describe(members, of(category.name))
                    });
                }
            }
        }
        for (name, column) in &values {
            let observed: Vec<f64> = people.iter().filter_map(|&row| column[row]).collect();
            let (mean, sd) = mean_sd(&observed);
            let n = observed.len();
            #[expect(clippy::float_cmp, reason = "0 and 1 are held exactly")]
            let indicator = n > 0 && observed.iter().all(|&x| x == 0.0 || x == 1.0);
            let count = indicator.then(|| observed.iter().filter(|&&x| x > 0.0).count());
            rows.push(Row {
                n,
                count,
                share: count.and_then(|count| share(count, n)),
                mean,
                sd,
                ..of(name)
            });
        }
    }
    let cells: Vec<&Vec<u32>> = members.keys().collect();
    Ok(table(params, &by, &cells, &rows))
}

/// The result frame of `rows`.
fn table(params: &Params, by: &[Levels], cells: &[&Vec<u32>], rows: &[Row]) -> RecordBatch {
    let text = |value: fn(&Row) -> Option<&str>| -> ArrayRef {
        Arc::new(rows.iter().map(value).collect::<StringArray>())
    };
    let count = |value: fn(&Row) -> Option<usize>| -> ArrayRef {
        Arc::new(
            rows.iter()
                .map(|row| value(row).and_then(|n| i64::try_from(n).ok()))
                .collect::<Int64Array>(),
        )
    };
    let double = |value: fn(&Row) -> Option<f64>| -> ArrayRef {
        Arc::new(rows.iter().map(value).collect::<Float64Array>())
    };
    let mut columns: Vec<(&str, ArrayRef)> = Vec::new();
    for (i, (name, levels)) in params.by.iter().zip(by).enumerate() {
        let labels: StringArray = rows
            .iter()
            .map(|row| Some(levels.labels[cells[row.cell][i] as usize].as_str()))
            .collect();
        columns.push((name, Arc::new(labels)));
    }
    columns.extend([
        ("variable", text(|row| row.variable.as_deref())),
        ("level", text(|row| row.level.as_deref())),
        ("people", count(|row| Some(row.people))),
        ("n", count(|row| Some(row.n))),
        ("count", count(|row| row.count)),
        ("share", double(|row| row.share)),
        ("weighted", double(|row| row.weighted)),
        ("mean", double(|row| row.mean)),
        ("sd", double(|row| row.sd)),
    ]);
    // A frame without rows gives columns without nulls, so the fields are
    // declared nullable whatever the rows hold.
    RecordBatch::try_from_iter_with_nullable(
        columns
            .into_iter()
            .map(|(name, array)| (name, array, true)),
    )
    .expect("columns of one length")
}
