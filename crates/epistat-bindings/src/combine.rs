//! Estimates built from earlier results' draws: intervals, differences,
//! ratios, shares and weighted sums such as pools.
//!
//! Each combination is formed point by point and replicate by replicate with
//! [`epistat_inference::bootstrap::Replicated`], so the estimates it combines
//! must come from the same replicates: the same seeds and, for estimates over
//! parts of one sample, the same draw of cluster weights. Draws pair by
//! position, and a draw of a combination is null where a draw it is built
//! from is.
//!
//! # The frame
//!
//! `estimates`: one row per earlier estimate.
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `key` | text | a name of the row, unique in the frame |
//! | `estimate` | double | the point estimate; a null or NaN is undefined |
//! | `draws` | list of doubles | one draw per replicate, a null or NaN where undefined; a null row has no draws |
//!
//! # Rules
//!
//! | rule | of | estimate |
//! | --- | --- | --- |
//! | `interval` | one key | the estimate itself |
//! | `difference` | two keys | the first minus the second |
//! | `ratio` | two keys | the first over the second, undefined unless the second is positive |
//! | `share` | two keys | the first over the second, undefined where the second is 0 |
//! | `sum` | one or more keys | the sum of each weight times its estimate, in the order given, by [`Replicated::weighted_sum`] |
//!
//! # The result
//!
//! One row per combination, in the order given, in the long convention of
//! [`crate::estimator`]: `key` and `rule`, `estimate`, `lower` and `upper`
//! (the percentile interval of the defined draws, type 7 of Hyndman and Fan
//! at `level`, null with fewer than three or without an estimate),
//! `replicates` (the defined draws) and `draws`, null where the combination
//! has none.

use std::collections::HashMap;

use arrow_array::RecordBatch;
use epistat_inference::bootstrap::Replicated;
use epistat_core::Level;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::estimator::{
    Column, Convention, Estimator, Frames, Input, LongRow, LongRows, Type, read_params,
};
use crate::frame;
use crate::risk_difference::interval;

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The coverage of the intervals.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The combinations, each a row of the result.
    pub combinations: Vec<Combination>,
}

/// One combination of earlier estimates.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Combination {
    /// The key of the result's row.
    pub key: String,
    /// How the estimates combine.
    pub rule: Rule,
    /// The keys of the estimates combined, in order.
    pub of: Vec<String>,
    /// The weights of a `sum`, one per key; 1 each when not given.
    #[serde(default)]
    pub weights: Vec<f64>,
}

/// How estimates combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Rule {
    /// The estimate itself, with its interval.
    Interval,
    /// The first minus the second.
    Difference,
    /// The first over the second, defined where the second is positive.
    Ratio,
    /// The first over the second, defined where the second is not 0.
    Share,
    /// The weighted sum.
    Sum,
}

impl Rule {
    const fn name(self) -> &'static str {
        match self {
            Self::Interval => "interval",
            Self::Difference => "difference",
            Self::Ratio => "ratio",
            Self::Share => "share",
            Self::Sum => "sum",
        }
    }
}

/// The estimator `combine`.
pub struct Combine;

impl Estimator for Combine {
    const KIND: &'static str = "combine";
    const SUMMARY: &'static str = "Intervals, differences, ratios, shares and weighted sums of \
        earlier estimates, formed replicate by replicate from their draws.";
    const INPUTS: &'static [Input] = &[Input {
        name: "estimates",
        row: "one row per earlier estimate",
        columns: &[
            Column::required("key", Type::Text),
            Column::required("estimate", Type::Double),
            Column::required("draws", Type::Doubles),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("key", Type::Text),
        Column::required("rule", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("lower", Type::Double),
        Column::required("upper", Type::Double),
        Column::required("replicates", Type::Integer),
        Column::required("draws", Type::Doubles),
    ];
    const CONVENTION: Convention = Convention::Long;
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        check(&params)?;
        Ok(params)
    }

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        run(frames.get("estimates")?, params)
    }
}

fn check(params: &Params) -> Result<()> {
    Level::confidence(params.level)
        .map_err(|error| Error::classified_in("parameter level", &error))?;
    for (i, c) in params.combinations.iter().enumerate() {
        let at = format!("parameter combinations[{i}] ({})", c.key);
        let operands = match c.rule {
            Rule::Interval => Some(1),
            Rule::Difference | Rule::Ratio | Rule::Share => Some(2),
            Rule::Sum => None,
        };
        match operands {
            Some(n) if c.of.len() != n => {
                return Err(Error::input(format!(
                    "{at}: the rule {} combines {n} estimates, and of names {}",
                    c.rule.name(),
                    c.of.len()
                )));
            }
            None if c.of.is_empty() => {
                return Err(Error::input(format!("{at}: of names no estimate")));
            }
            _ => {}
        }
        if !c.weights.is_empty() {
            if c.rule != Rule::Sum {
                return Err(Error::input(format!(
                    "{at}: only the rule sum takes weights"
                )));
            }
            if c.weights.len() != c.of.len() {
                return Err(Error::input(format!(
                    "{at}: {} weights for {} estimates",
                    c.weights.len(),
                    c.of.len()
                )));
            }
            if let Some(w) = c.weights.iter().find(|w| !w.is_finite()) {
                return Err(Error::input(format!("{at}: the weight {w} is not finite")));
            }
        }
    }
    Ok(())
}

/// Runs the call on the earlier estimates in `batch`.
///
/// # Errors
///
/// For a key named twice in the frame, a key a combination names that the
/// frame does not hold, and estimates with different numbers of draws.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let keys = frame::strings(batch, "key")?;
    let points = frame::observed_f64s(batch, "estimate")?;
    let draws = frame::double_lists(batch, "draws")?;
    let mut by_key: HashMap<&str, Replicated> = HashMap::with_capacity(keys.len());
    for (row, key) in keys.iter().enumerate() {
        let point = points[row].filter(|v| !v.is_nan());
        let estimate = Replicated::new(point, draws[row].clone().unwrap_or_default());
        if by_key.insert(key, estimate).is_some() {
            return Err(Error::input(format!(
                "column key names \"{key}\" twice"
            )));
        }
    }
    let level = Level::confidence(params.level)
        .map_err(|error| Error::classified_in("parameter level", &error))?;
    let mut rows = LongRows::new(&["key", "rule"], &["replicates"]);
    for c in &params.combinations {
        let operands = c
            .of
            .iter()
            .map(|key| {
                by_key.get(key.as_str()).ok_or_else(|| {
                    Error::input(format!(
                        "combination {}: the frame has no estimate with key \"{key}\"",
                        c.key
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let combined = match c.rule {
            Rule::Interval => Ok(operands[0].clone()),
            Rule::Difference => operands[0].difference(operands[1]),
            Rule::Ratio => operands[0].ratio(operands[1]),
            Rule::Share => operands[0].share(operands[1]),
            Rule::Sum => {
                let terms: Vec<(f64, &Replicated)> = operands
                    .iter()
                    .enumerate()
                    .map(|(i, &estimate)| (c.weights.get(i).copied().unwrap_or(1.0), estimate))
                    .collect();
                Replicated::weighted_sum(&terms)
            }
        }
        .map_err(|error| Error::classified_in(format!("combination {}", c.key), &error))?;
        let defined: Vec<f64> = combined.defined().filter(|v| !v.is_nan()).collect();
        let (lower, upper) = match combined.point() {
            Some(_) => interval(&defined, level),
            None => (None, None),
        };
        rows.push(LongRow {
            identity: vec![Some(c.key.clone()), Some(c.rule.name().to_owned())],
            estimate: combined.point(),
            lower,
            upper,
            counts: vec![Some(i64::try_from(defined.len()).unwrap_or(i64::MAX))],
            draws: (!combined.draws().is_empty()).then(|| combined.draws().to_vec()),
        });
    }
    Ok(rows.finish())
}
