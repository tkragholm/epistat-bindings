//! The hazard ratio of the exposed against the comparators for one cause of
//! exit: on the cause-specific hazard, on the subdistribution hazard, and
//! within families.
//!
//! # Algorithm
//!
//! With `D` the arm, each model has one coefficient `b`, the log hazard ratio,
//! at the maximum of a weighted partial likelihood:
//!
//! - `cause_specific`: `h(t | D) = h_0(t) exp(b D)`, where those who leave by
//!   another cause are censored. The rate among those still able to have the
//!   event. Fitted by [`epistat_survival::Cox`].
//! - `subdistribution`: the same form for the subdistribution hazard of Fine
//!   and Gray, where those who leave by another cause stay at risk with the
//!   probability of not being censored yet. It moves with the cumulative
//!   incidence. Fitted by [`epistat_survival::FineGray`], with one
//!   censoring distribution for both arms.
//! - `within_family`: the cause-specific model with a baseline hazard
//!   `h_0f(t)` for each family `f`, so what a family shares cancels. Only
//!   families with both arms inform it, and it is fitted on those.
//!
//! The iteration, its limits and the rule for times that differ by rounding
//! are those of `survival::coxph`. The standard error `se` is the model's,
//! from the information at the maximum. With families, `robust_se` is the
//! sandwich of Lin and Wei with the scores summed within each family.
//!
//! # The frame
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `time` | double | time of exit, by event or censoring |
//! | `event` | integer | cause of exit, 0 for censoring |
//! | `weight` | double, optional | case weight, finite and not negative; 1 when absent |
//! | `exposed` | Boolean | the arm |
//! | `family` | codes or labels, optional | the family; needed for `within_family` |
//!
//! # The result
//!
//! One row per model of `hazards`, in that order: `hazard`, `estimate` (`b`),
//! `hazard_ratio` (`exp(b)`), `se`, `robust_se`, `n` (the rows of the model's
//! sample, those of weight 0 included), `families` (the families among them),
//! `n_events` (the weight of the events) and `converged`.
//!
//! `hazard_ratio` is null unless the iteration converged. `estimate` and the
//! errors are null without events and with one arm only. When one arm has all
//! the events the likelihood rises without end: `converged` is then false, and
//! `estimate` is null where the fit sees that it diverges, as `coxph` warns,
//! and the last point tried where the iteration stops at its limit first.
//! `robust_se` is also null with fewer than two families, and `robust_se` and
//! `families` are null without the column `family`.
//!
//! # References
//!
//! 1. Cox DR. Regression models and life-tables. Journal of the Royal
//!    Statistical Society B 1972;34:187-220.
//! 2. Fine JP, Gray RJ. A proportional hazards model for the subdistribution
//!    of a competing risk. Journal of the American Statistical Association
//!    1999;94:496-509.
//! 3. Lin DY, Wei LJ. The robust inference for the Cox proportional hazards
//!    model. Journal of the American Statistical Association 1989;84:1074-1078.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
use epistat_core::{CaseWeights, FitPolicy};
use epistat_survival::engine::{MatRef, SurvData};
use epistat_survival::{Cox, CoxModelFit, CoxTies, FineGray, Surv, VarianceKind};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::estimator::{Column, Estimator, Frames, Input, ROWS, Type, read_params};
use crate::frame;

/// The hazard a ratio is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Hazard {
    /// The rate of the cause among those with no event yet.
    CauseSpecific,
    /// The hazard of the cumulative incidence.
    Subdistribution,
    /// The cause-specific hazard with a baseline for each family.
    WithinFamily,
}

impl Hazard {
    fn name(self) -> &'static str {
        match self {
            Self::CauseSpecific => "cause_specific",
            Self::Subdistribution => "subdistribution",
            Self::WithinFamily => "within_family",
        }
    }
}

/// How events that share a time enter the partial likelihood.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Ties {
    /// Efron's approximation, with the tied events of mean weight.
    #[default]
    Efron,
    /// Breslow's approximation, biased towards no difference with many ties.
    Breslow,
}

impl From<Ties> for CoxTies {
    fn from(ties: Ties) -> Self {
        match ties {
            Ties::Efron => Self::Efron,
            Ties::Breslow => Self::Breslow,
        }
    }
}

/// The parameters of the call.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// The models fitted, in the order wanted.
    pub hazards: Vec<Hazard>,
    /// The cause of interest, by its code in `event`.
    #[serde(default = "first_cause")]
    pub cause: u32,
    /// How events that share a time enter the partial likelihood.
    #[serde(default)]
    pub ties: Ties,
}

fn first_cause() -> u32 {
    1
}

/// The estimator `hazard_ratio`.
pub struct HazardRatio;

impl Estimator for HazardRatio {
    const KIND: &'static str = "hazard_ratio";
    const SUMMARY: &'static str = "Hazard ratios of two arms for one cause: cause-specific, \
        subdistribution and within families, with model-based and family-robust standard errors.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("time", Type::Double),
            Column::required("event", Type::Integer),
            Column::optional("weight", Type::Double),
            Column::required("exposed", Type::Boolean),
            Column::optional("family", Type::Any),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("hazard", Type::Text),
        Column::required("estimate", Type::Double),
        Column::required("hazard_ratio", Type::Double),
        Column::required("se", Type::Double),
        Column::required("robust_se", Type::Double),
        Column::required("n", Type::Integer),
        Column::required("families", Type::Integer),
        Column::required("n_events", Type::Double),
        Column::required("converged", Type::Boolean),
    ];
    type Params = Params;

    fn params(text: &str) -> Result<Params> {
        let params: Params = read_params(text)?;
        let distinct: HashSet<Hazard> = params.hazards.iter().copied().collect();
        if distinct.is_empty() || distinct.len() != params.hazards.len() {
            return Err(Error::input(
                "parameter hazards: name at least one hazard, and each once",
            ));
        }
        if params.cause == 0 {
            return Err(Error::input(
                "parameter cause: 0 is censoring; give a cause above 0",
            ));
        }
        Ok(params)
    }

    fn estimate(frames: &Frames<'_>, params: &Params) -> Result<RecordBatch> {
        run(frames.rows()?, params)
    }
}

/// The columns of the people a model is fitted on.
#[derive(Clone)]
struct People {
    time: Vec<f64>,
    event: Vec<i32>,
    weight: Option<Vec<f64>>,
    exposed: Vec<f64>,
    family: Option<Vec<u32>>,
}

impl People {
    fn of(batch: &RecordBatch) -> Result<Self> {
        let has = |name: &str| batch.column_by_name(name).is_some();
        Ok(Self {
            time: frame::f64s(batch, "time")?.into_owned(),
            event: frame::i32s(batch, "event")?.into_owned(),
            weight: has("weight")
                .then(|| frame::f64s(batch, "weight").map(std::borrow::Cow::into_owned))
                .transpose()?,
            exposed: frame::bools(batch, "exposed")?
                .into_iter()
                .map(|exposed| f64::from(u8::from(exposed)))
                .collect(),
            family: has("family")
                .then(|| frame::clusters(batch, "family").map(std::borrow::Cow::into_owned))
                .transpose()?,
        })
    }

    /// The families with both arms, numbered in the order they first appear.
    fn in_discordant_families(&self) -> Result<Self> {
        let family = self.family.as_ref().ok_or_else(|| {
            Error::input("the hazard within_family needs the column \"family\"")
        })?;
        let mut arms: HashMap<u32, [bool; 2]> = HashMap::new();
        for (&f, &x) in family.iter().zip(&self.exposed) {
            arms.entry(f).or_default()[usize::from(x > 0.0)] = true;
        }
        let rows: Vec<usize> = (0..family.len())
            .filter(|&i| arms[&family[i]] == [true, true])
            .collect();
        let mut numbers: HashMap<u32, u32> = HashMap::new();
        let codes = rows
            .iter()
            .map(|&i| {
                let next = u32::try_from(numbers.len()).expect("families are coded in u32");
                *numbers.entry(family[i]).or_insert(next)
            })
            .collect();
        let pick = |column: &[f64]| rows.iter().map(|&i| column[i]).collect::<Vec<f64>>();
        Ok(Self {
            time: pick(&self.time),
            event: rows.iter().map(|&i| self.event[i]).collect(),
            weight: self.weight.as_deref().map(pick),
            exposed: pick(&self.exposed),
            family: Some(codes),
        })
    }

    fn families(&self) -> Option<usize> {
        self.family
            .as_ref()
            .map(|codes| codes.iter().collect::<HashSet<_>>().len())
    }

    fn fit(&self, hazard: Hazard, params: &Params) -> Result<CoxModelFit> {
        let n_codes = self
            .event
            .iter()
            .filter_map(|&code| u32::try_from(code).ok())
            .max()
            .unwrap_or(0)
            .max(params.cause);
        let mut builder = SurvData::builder(&self.time, &self.event).n_codes(n_codes);
        if let Some(weight) = &self.weight {
            builder = builder
                .weights(CaseWeights::new(weight)?);
        }
        if let Some(family) = &self.family {
            builder = builder.cluster(family);
            if hazard == Hazard::WithinFamily {
                builder = builder.strata(family);
            }
        }
        let data = builder.build()?;
        let x = MatRef::from_column_major_slice(&self.exposed, self.exposed.len(), 1);
        let ties: CoxTies = params.ties.into();
        // The result reports convergence in its column `converged`, and a
        // monotone likelihood as a fit that did not converge, so the fit
        // accepts both rather than refusing them.
        let policy = FitPolicy::strict()
            .accept_non_convergence()
            .accept_separation();
        Ok(match hazard {
            Hazard::CauseSpecific | Hazard::WithinFamily => Cox::new(Surv::engine())
                .ties(ties)
                .cause(params.cause)
                .policy(policy)
                .fit_data(&data, x)?,
            Hazard::Subdistribution => FineGray::new(Surv::engine(), params.cause)
                .ties(ties)
                .policy(policy)
                .fit_data(&data, x)?,
        })
    }
}

/// One row of the result.
struct Row {
    hazard: Hazard,
    estimate: Option<f64>,
    se: Option<f64>,
    robust_se: Option<f64>,
    n: usize,
    families: Option<usize>,
    n_events: f64,
    converged: bool,
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], for
/// `within_family` without the column `family`, and for data the models
/// refuse: a negative event code, a time or weight that is not finite, and a
/// negative weight.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let everyone = People::of(batch)?;
    let rows = params
        .hazards
        .iter()
        .map(|&hazard| {
            let within = (hazard == Hazard::WithinFamily)
                .then(|| everyone.in_discordant_families())
                .transpose()?;
            let people = within.as_ref().unwrap_or(&everyone);
            let fit = people.fit(hazard, params)?;
            // Fine-Gray gives a robust variance by person without families.
            let robust = people.family.is_some() && fit.has_robust();
            Ok(Row {
                hazard,
                estimate: fit.estimates()[0],
                se: fit.se(VarianceKind::ModelBased)?[0],
                robust_se: if robust {
                    fit.se(VarianceKind::Robust)?[0]
                } else {
                    None
                },
                n: people.time.len(),
                families: people.families(),
                n_events: fit.n_events(),
                converged: fit.converged(),
            })
        })
        .collect::<Result<Vec<Row>>>()?;
    Ok(table(&rows))
}

fn table(rows: &[Row]) -> RecordBatch {
    let doubles = |value: fn(&Row) -> Option<f64>| -> Arc<Float64Array> {
        Arc::new(rows.iter().map(value).collect())
    };
    let count = |n: usize| i64::try_from(n).expect("a number of rows");
    let ratio = |row: &Row| row.estimate.filter(|_| row.converged).map(f64::exp);
    RecordBatch::try_from_iter_with_nullable([
        (
            "hazard",
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|row| row.hazard.name()),
            )) as _,
            true,
        ),
        ("estimate", doubles(|row| row.estimate) as _, true),
        ("hazard_ratio", doubles(ratio) as _, true),
        ("se", doubles(|row| row.se) as _, true),
        ("robust_se", doubles(|row| row.robust_se) as _, true),
        (
            "n",
            Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|row| count(row.n)),
            )) as _,
            true,
        ),
        (
            "families",
            Arc::new(
                rows.iter()
                    .map(|row| row.families.map(count))
                    .collect::<Int64Array>(),
            ) as _,
            true,
        ),
        ("n_events", doubles(|row| Some(row.n_events)) as _, true),
        (
            "converged",
            Arc::new(
                rows.iter()
                    .map(|row| Some(row.converged))
                    .collect::<BooleanArray>(),
            ) as _,
            true,
        ),
    ])
    .expect("columns of one length")
}
