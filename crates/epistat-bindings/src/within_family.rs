//! The within-family linear model: the effect of each term on a value with an
//! intercept per family, or with one common intercept on the same people,
//! and the pairs cluster bootstrap of its coefficients over families.
//!
//! The method is [`epistat_glm::within::Within`], whose documentation gives
//! it in full. Each column is centred at its weighted family mean, or with
//! `pooled` at its weighted sample mean, and the coefficients solve the
//! normal equations of the centred columns. The point's sums are
//! fixed-point sums to `places` decimals, so they do not depend on the order
//! of the rows. A term whose pivot is at most `tolerance` times its own sum
//! of squares, given the terms before it, is left out and its coefficient
//! is null; the first term is never left out alone, and when it would be,
//! every coefficient is null. With a binary value and `exposed` as the
//! first term this is the sibling comparison of a risk difference.
//!
//! # The rows
//!
//! A row with a null value or a null term is left out and counted in
//! `dropped`. Of the rest, only the people of families with at least two
//! of them enter the model, under either centre, so the pooled fit is on
//! the same people as the within-family one. The rows are used in the order
//! of the frame, which the replicates' sums follow.
//!
//! # The frame
//!
//! One row per person.
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `value` (the parameter) | double, integer or Boolean | the outcome; a null is not observed |
//! | each of `terms` | double, integer or Boolean | a regressor; a null leaves the row out |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `family` | integer or text | the family, which is both the absorbed group and the cluster of the bootstrap |
//!
//! # Seeds
//!
//! The base seed is `seed`, or with `slice` the seed of the slice under the
//! root `seed` by the rule of [`crate::seed`]. Replicate `r` draws from
//! `epistat_rng::replicate_seed(base, r)`.
//!
//! # The result
//!
//! One row per term, in the order of `terms`: `term`, `estimate` (null
//! where the term was left out), `lower` and `upper` (the percentile
//! interval, type 7 of Hyndman and Fan at `level`, of the replicates in
//! which the term was kept, null with fewer than three or without an
//! estimate), `people` and `families` (in the model), `discordant_families`
//! (the families in which the first term takes more than one value),
//! `dropped`, and `replicates` (the replicates behind the interval). No rows
//! when no family has two people in the model.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, Level, Seed};
use epistat_glm::within::{ALIAS_TOLERANCE, Centre, Within};
use epistat_inference::Clusters;
use epistat_stats::sum::decimal::FixedPoint;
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
    /// The value column.
    pub value: String,
    /// The regressor columns, the term of interest first.
    pub terms: Vec<String>,
    /// One common intercept instead of one per family.
    #[serde(default)]
    pub pooled: bool,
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
    /// A pivot at most this share of a term's sum of squares leaves it out.
    #[serde(default = "tolerance")]
    pub tolerance: f64,
}

const fn places() -> u32 {
    6
}

const fn tolerance() -> f64 {
    ALIAS_TOLERANCE
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: no term or one named twice, a term that is also
    /// the value, a level outside (0, 1), places above 22, and a tolerance
    /// that is negative or not finite.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        if params.terms.is_empty() {
            return Err(Error::input("parameter terms: names no column"));
        }
        for (i, term) in params.terms.iter().enumerate() {
            if params.terms[..i].contains(term) {
                return Err(Error::input(format!(
                    "parameter terms: \"{term}\" is named twice"
                )));
            }
            if *term == params.value {
                return Err(Error::input(format!(
                    "parameter terms: \"{term}\" is also the value"
                )));
            }
        }
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        FixedPoint::new(params.places)
            .map_err(|error| Error::input(format!("parameter places: {error}")))?;
        if !(params.tolerance.is_finite() && params.tolerance >= 0.0) {
            return Err(Error::input(format!(
                "parameter tolerance: {} is not a finite number of 0 or more",
                params.tolerance
            )));
        }
        Ok(params)
    }
}

fn count(n: usize) -> i64 {
    i64::try_from(n).expect("counts fit an i64")
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], a value or term
/// that is not finite, a weight that is negative or not finite, and a
/// family whose weights sum to 0.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let value = crate::mean_difference::observed(batch, &params.value)?;
    let terms = params
        .terms
        .iter()
        .map(|name| crate::mean_difference::observed(batch, name))
        .collect::<Result<Vec<_>>>()?;
    let weight = match batch.column_by_name("weight") {
        Some(_) => frame::f64s(batch, "weight")?.into_owned(),
        None => vec![1.0; batch.num_rows()],
    };
    let family = frame::clusters(batch, "family")?;

    // The rows with a value and every term, then those of families of two
    // or more of them.
    let complete: Vec<usize> = (0..batch.num_rows())
        .filter(|&row| value[row].is_some() && terms.iter().all(|t| t[row].is_some()))
        .collect();
    let dropped = batch.num_rows() - complete.len();
    let mut sizes = std::collections::HashMap::<u32, usize>::new();
    for &row in &complete {
        *sizes.entry(family[row]).or_default() += 1;
    }
    let rows: Vec<usize> = complete
        .into_iter()
        .filter(|&row| sizes[&family[row]] >= 2)
        .collect();
    if rows.is_empty() {
        return Ok(Table::default().finish());
    }
    let pick = |column: &[Option<f64>]| -> Vec<f64> {
        rows.iter()
            .map(|&r| column[r].unwrap_or_default())
            .collect()
    };
    let y = pick(&value);
    let columns: Vec<Vec<f64>> = terms.iter().map(|t| pick(t)).collect();
    let views: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let w: Vec<f64> = rows.iter().map(|&r| weight[r]).collect();
    let codes: Vec<u32> = rows.iter().map(|&r| family[r]).collect();
    let clusters = Clusters::from_codes(&codes);

    let mut first_values = std::collections::BTreeMap::<u32, (f64, bool)>::new();
    for (&code, &x) in codes.iter().zip(&columns[0]) {
        first_values
            .entry(code)
            .and_modify(|(seen, varies)| *varies |= x.to_bits() != seen.to_bits())
            .or_insert((x, false));
    }
    let discordant = first_values.values().filter(|(_, varies)| *varies).count();

    let sums = FixedPoint::new(params.places)
        .map_err(|error| Error::input(format!("parameter places: {error}")))?;
    let centre = if params.pooled {
        Centre::Sample
    } else {
        Centre::Groups
    };
    let mut model = Within::new(centre, sums);
    model.tolerance = params.tolerance;
    let base = match &params.slice {
        Some(slice) => slice_seed(params.seed, slice, 0),
        None => params.seed,
    };
    let fit = model
        .fit(
            &y,
            &views,
            &w,
            &clusters,
            Bootstrap::new(params.replicates as usize, Seed(base)),
        )
        .map_err(|error| Error::input(error.to_string()))?;
    let level = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let mut table = Table::default();
    for (term, coefficient) in params.terms.iter().zip(&fit.coefficients) {
        let estimate = coefficient.point();
        let draws: Vec<f64> = if estimate.is_some() {
            coefficient.defined().collect()
        } else {
            Vec::new()
        };
        let (lower, upper) = interval(&draws, level);
        table.term.push(term.clone());
        table.estimate.push(estimate);
        table.lower.push(lower);
        table.upper.push(upper);
        table.people.push(count(rows.len()));
        table.families.push(count(clusters.count()));
        table.discordant.push(count(discordant));
        table.dropped.push(count(dropped));
        table.replicates.push(count(draws.len()));
    }
    Ok(table.finish())
}

#[derive(Default)]
struct Table {
    term: Vec<String>,
    estimate: Vec<Option<f64>>,
    lower: Vec<Option<f64>>,
    upper: Vec<Option<f64>>,
    people: Vec<i64>,
    families: Vec<i64>,
    discordant: Vec<i64>,
    dropped: Vec<i64>,
    replicates: Vec<i64>,
}

impl Table {
    fn finish(self) -> RecordBatch {
        let ints = |values: Vec<i64>| -> ArrayRef { Arc::new(Int64Array::from(values)) };
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("term", Arc::new(StringArray::from(self.term))),
            ("estimate", frame::optional_f64s(self.estimate)),
            ("lower", frame::optional_f64s(self.lower)),
            ("upper", frame::optional_f64s(self.upper)),
            ("people", ints(self.people)),
            ("families", ints(self.families)),
            ("discordant_families", ints(self.discordant)),
            ("dropped", ints(self.dropped)),
            ("replicates", ints(self.replicates)),
        ];
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The estimator `within_family`.
pub struct WithinFamily;

impl Estimator for WithinFamily {
    const KIND: &'static str = "within_family";
    const SUMMARY: &'static str = "A within-family linear model of a value on terms, with the family absorbed and a family cluster bootstrap.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("<value>", Type::Number),
            Column::required("<terms>", Type::Number),
            Column::optional("weight", Type::Double),
            Column::required("family", Type::Cluster),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("term", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("people", Type::Integer),
        Column::required("families", Type::Integer),
        Column::required("discordant_families", Type::Integer),
        Column::required("dropped", Type::Integer),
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
