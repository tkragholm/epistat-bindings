//! The exposure effect at each level of an axis, at the level's own mix of
//! groups and at a reference level's, with the gap to the reference split
//! into a case-mix part and a part within groups, all under one shared draw.
//!
//! The method is [`epistat_survival::engine::aalen_johansen::case_mix`], whose
//! documentation gives it in full. In short: the comparators of each level
//! are weighted to the level's exposed within each stratum, the weighted
//! Aalen-Johansen incidences of `cause` give the risk difference `RD_k` and
//! ratio `RR_k` at each age, and within each group `g` of the mix column the
//! group differences `d_k,g`. With `p_k,g` the share of level `k`'s exposed
//! in group `g`, the effect at the level's own mix is `E_k = sum_g p_k,g
//! d_k,g` and at the reference level `r`'s mix `E*_k = sum_g p_r,g d_k,g`.
//! The gap `E_k - E_r` is the case-mix part `sum_g (p_k,g - p_r,g) d_r,g`
//! plus the part within groups `sum_g p_k,g (d_k,g - d_r,g)`.
//!
//! A level is standardised when it has at least `min_level_exposed` exposed
//! and as many comparators; a group is kept when every standardised level
//! has at least `min_group_exposed` exposed in it, and the others are
//! pooled. A level that is not standardised has its own difference and
//! ratio only.
//!
//! The share of people in a status at one age is the same call on a frame
//! with that age as `time`, `event` 1 where the status holds and 0
//! otherwise.
//!
//! # The frame
//!
//! One row per person.
//!
//! | column | type | meaning |
//! | --- | --- | --- |
//! | `time` | double | the time of the event or censoring |
//! | `event` | integer | 0 for censoring, a positive cause otherwise |
//! | `exposed` | Boolean | the arm |
//! | `family` | integer or text | the cluster of the bootstrap |
//! | `axis` (the parameter) | integer, Boolean, text or factor | the level; a null is no level |
//! | `mix` (the parameter) | integer, Boolean, text or factor | the group of an exposed person; a null is no group |
//! | each of `stratum` | integer, Boolean, text or factor | the strata the comparators are weighted within |
//!
//! The levels and groups are ordered as [`crate::frame::levels`] orders
//! them. A `weight` column is not read: the weights are those of the strata.
//!
//! # Seeds
//!
//! The base seed is `seed`, or with `slice` the seed of the slice under the
//! root `seed` by the rule of [`crate::seed`]. Replicate `r` draws the
//! cluster weights from `replicate_seed(replicate_seed(base, 0), r)`.
//!
//! # The result
//!
//! One row per level and age at which the level has an estimate, the
//! reference first and the others in their order: `level`, `reference`,
//! `age`, `status` (`reference`, `standardised`, `level_too_small` or
//! `reference_too_small`), `n_exposed` and `n_comparator`, the unweighted
//! events by the age `events_exposed`, `events_comparator`,
//! `reference_events_exposed` and `reference_events_comparator`, the
//! incidences `exposed` and `comparator`, `mix_groups` (the groups after
//! pooling), then for each estimate its point and the percentile interval
//! `<estimate>_lower` and `<estimate>_upper` (type 7 of Hyndman and Fan at
//! `level`, over the finite draws, null with fewer than three): `difference`,
//! `risk_ratio`, `own_mix_difference`, `standardised_difference`,
//! `standardised_risk_ratio`, `gap`, `case_mix`, `within_group`,
//! `case_mix_share`, `ratio_to_reference` and
//! `standardised_ratio_to_reference`; and `replicates`, the replicates with
//! a finite difference. An estimate is null where it is undefined, such as a
//! ratio whose comparator incidence is 0 or the standardised estimates of a
//! level that is not standardised.
//!
//! No rows when no person has a level, `ages` is empty, the reference is not
//! a level of the frame, or the reference has no exposed.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use epistat_core::{Bootstrap, Level, Seed};
use epistat_inference::bootstrap::Replicated;
use epistat_survival::aalen_johansen::{CaseMixRow, Standardisation};
use epistat_survival::engine::aalen_johansen::{CaseMixData, CaseMixOptions, case_mix};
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
    /// The times at which the incidences are read.
    pub ages: Vec<f64>,
    /// The cause whose incidence is estimated.
    #[serde(default = "crate::estimator::default_cause")]
    pub cause: u32,
    /// Bootstrap replicates; 0 for none.
    pub replicates: u32,
    /// The root seed of the draw: an integer, or a string of digits.
    #[serde(deserialize_with = "crate::risk_difference::seed")]
    pub seed: u64,
    /// The coverage of the intervals, such as 0.95.
    #[serde(default = "crate::estimator::default_level")]
    pub level: f64,
    /// The slice whose seed the draw takes.
    pub slice: Option<String>,
    /// The axis, a column of the frame.
    pub axis: String,
    /// The reference level; the first level with an exposed person when
    /// absent.
    pub reference: Option<String>,
    /// The column of the groups whose mix the levels are standardised over.
    pub mix: String,
    /// The fewest exposed, and comparators, a level needs to be standardised.
    pub min_level_exposed: u32,
    /// The fewest exposed a group needs in every standardised level to be
    /// kept rather than pooled.
    pub min_group_exposed: u32,
    /// The columns of the strata the comparators are weighted within; one
    /// stratum when empty.
    #[serde(default)]
    pub stratum: Vec<String>,
}

impl Params {
    /// Reads the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain: an age that is not finite or is named twice, a
    /// cause of 0, a level outside (0, 1), a threshold of 0, a mix that is
    /// also the axis, and a stratum column named twice.
    pub fn from_toml(text: &str) -> Result<Self> {
        let value: toml::Table = toml::from_str(text)
            .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
        let params: Self = crate::spec::typed(toml::Value::Table(value), "")
            .map_err(|error| Error::input(format!("parameter {}", error.message)))?;
        for (i, age) in params.ages.iter().enumerate() {
            if !age.is_finite() {
                return Err(Error::input(format!("parameter ages: {age} is not finite")));
            }
            if params.ages[..i].contains(age) {
                return Err(Error::input(format!(
                    "parameter ages: {age} is named twice"
                )));
            }
        }
        if params.cause == 0 {
            return Err(Error::input("parameter cause: 0 is censoring, not a cause"));
        }
        Level::confidence(params.level)
            .map_err(|error| Error::input(format!("parameter level: {error}")))?;
        for (name, value) in [
            ("min_level_exposed", params.min_level_exposed),
            ("min_group_exposed", params.min_group_exposed),
        ] {
            if value == 0 {
                return Err(Error::input(format!("parameter {name}: must be 1 or more")));
            }
        }
        if params.mix == params.axis {
            return Err(Error::input(format!(
                "parameter mix: \"{}\" is also the axis",
                params.mix
            )));
        }
        for (i, key) in params.stratum.iter().enumerate() {
            if params.stratum[..i].contains(key) {
                return Err(Error::input(format!(
                    "parameter stratum: \"{key}\" is named twice"
                )));
            }
        }
        Ok(params)
    }
}

/// An estimate of a row: its column name and how to read it.
type Estimate = (&'static str, fn(&CaseMixRow) -> &Replicated);

/// The estimates of a row, in the order of their columns.
const ESTIMATES: [Estimate; 11] = [
    ("difference", |r| r.difference()),
    ("risk_ratio", |r| r.risk_ratio()),
    ("own_mix_difference", |r| r.own_mix_difference()),
    ("standardised_difference", |r| r.standardised_difference()),
    ("standardised_risk_ratio", |r| r.standardised_risk_ratio()),
    ("gap", |r| r.gap()),
    ("case_mix", |r| r.case_mix()),
    ("within_group", |r| r.within_group()),
    ("case_mix_share", |r| r.case_mix_share()),
    ("ratio_to_reference", |r| r.ratio_to_reference()),
    ("standardised_ratio_to_reference", |r| {
        r.standardised_ratio_to_reference()
    }),
];

fn count(n: usize) -> i64 {
    i64::try_from(n).expect("counts fit an i64")
}

/// Runs the call on `batch`.
///
/// # Errors
///
/// For a frame the columns' readers refuse, see [`frame`], and the errors
/// of [`case_mix`]: a time that is not finite or a negative event.
pub fn run(batch: &RecordBatch, params: &Params) -> Result<RecordBatch> {
    let time = frame::f64s(batch, "time")?;
    let event = frame::i32s(batch, "event")?;
    let exposed = frame::bools(batch, "exposed")?;
    let family = frame::clusters(batch, "family")?;
    let (level, labels) = frame::group_levels(batch, &params.axis)?;
    let (mix, _) = frame::group_levels(batch, &params.mix)?;
    let stratum = frame::strata(batch, &params.stratum)?;
    let level_of = |label: &str| labels.iter().position(|l| l == label);
    let reference = match &params.reference {
        Some(label) => level_of(label),
        None => (0..labels.len()).find(|&code| {
            level
                .iter()
                .zip(&exposed)
                .any(|(l, &e)| e && *l == Some(frame_code(code)))
        }),
    };
    let Some(reference) = reference else {
        return Ok(Table::default().finish());
    };
    let base = match &params.slice {
        Some(slice) => slice_seed(params.seed, slice, 0),
        None => params.seed,
    };
    let result = case_mix(
        &CaseMixData {
            time: &time,
            status: &event,
            exposed: &exposed,
            level: &level,
            mix: &mix,
            stratum: &stratum,
            cluster: &family,
        },
        &params.ages,
        Bootstrap::new(params.replicates as usize, Seed(base)),
        &CaseMixOptions {
            reference: frame_code(reference),
            cause: params.cause,
            min_level_exposed: params.min_level_exposed as usize,
            min_group_exposed: params.min_group_exposed as usize,
        },
    )?;
    let ci = Level::confidence(params.level)
        .map_err(|error| Error::input(format!("parameter level: {error}")))?;
    let groups = count(result.n_groups());
    let mut table = Table::default();
    for row in result.rows() {
        table.level.push(labels[row.level() as usize].clone());
        table.reference.push(labels[reference].clone());
        table.age.push(row.age());
        table.status.push(match row.status() {
            Standardisation::Reference => "reference",
            Standardisation::Standardised => "standardised",
            Standardisation::LevelTooSmall => "level_too_small",
            _ => "reference_too_small",
        });
        table.counts[0].push(count(row.n()[0]));
        table.counts[1].push(count(row.n()[1]));
        table.counts[2].push(count(row.events()[0]));
        table.counts[3].push(count(row.events()[1]));
        table.counts[4].push(count(row.reference_events()[0]));
        table.counts[5].push(count(row.reference_events()[1]));
        table.incidence[0].push(row.incidence()[0]);
        table.incidence[1].push(row.incidence()[1]);
        table.groups.push(groups);
        for (slot, (_, read)) in ESTIMATES.iter().enumerate() {
            let estimate = read(row);
            let finite: Vec<f64> = estimate.finite().collect();
            let (lower, upper) = interval(&finite, ci);
            table.estimates[slot].push([estimate.point().filter(|v| v.is_finite()), lower, upper]);
        }
        table
            .replicates
            .push(count(row.difference().finite().count()));
    }
    Ok(table.finish())
}

fn frame_code(index: usize) -> u32 {
    u32::try_from(index).expect("level codes fit a u32")
}

#[derive(Default)]
struct Table {
    level: Vec<String>,
    reference: Vec<String>,
    age: Vec<f64>,
    status: Vec<&'static str>,
    counts: [Vec<i64>; 6],
    incidence: [Vec<f64>; 2],
    groups: Vec<i64>,
    estimates: [Vec<[Option<f64>; 3]>; 11],
    replicates: Vec<i64>,
}

impl Table {
    fn finish(self) -> RecordBatch {
        let [
            n_exposed,
            n_comparator,
            events_exposed,
            events_comparator,
            ref_exposed,
            ref_comparator,
        ] = self.counts;
        let [exposed, comparator] = self.incidence;
        let ints = |values: Vec<i64>| -> ArrayRef { Arc::new(Int64Array::from(values)) };
        let mut columns: Vec<(String, ArrayRef)> = vec![
            ("level".into(), Arc::new(StringArray::from(self.level))),
            (
                "reference".into(),
                Arc::new(StringArray::from(self.reference)),
            ),
            ("age".into(), Arc::new(Float64Array::from(self.age))),
            ("status".into(), Arc::new(StringArray::from(self.status))),
            ("n_exposed".into(), ints(n_exposed)),
            ("n_comparator".into(), ints(n_comparator)),
            ("events_exposed".into(), ints(events_exposed)),
            ("events_comparator".into(), ints(events_comparator)),
            ("reference_events_exposed".into(), ints(ref_exposed)),
            ("reference_events_comparator".into(), ints(ref_comparator)),
            ("exposed".into(), Arc::new(Float64Array::from(exposed))),
            (
                "comparator".into(),
                Arc::new(Float64Array::from(comparator)),
            ),
            ("mix_groups".into(), ints(self.groups)),
        ];
        for ((name, _), values) in ESTIMATES.iter().zip(self.estimates) {
            for (part, suffix) in ["", "_lower", "_upper"].iter().enumerate() {
                columns.push((
                    format!("{name}{suffix}"),
                    frame::optional_f64s(values.iter().map(|v| v[part]).collect()),
                ));
            }
        }
        columns.push(("replicates".into(), ints(self.replicates)));
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// The estimator `equity`.
pub struct Equity;

impl Estimator for Equity {
    const KIND: &'static str = "equity";
    const SUMMARY: &'static str = "Each level's risk difference against a reference level, directly and standardised to the reference's case mix, with its split into case mix and within-group parts.";
    const INPUTS: &'static [Input] = &[Input {
        name: ROWS,
        row: "one row per person",
        columns: &[
            Column::required("time", Type::Double),
            Column::required("event", Type::Integer),
            Column::required("exposed", Type::Boolean),
            Column::required("family", Type::Cluster),
            Column::required("<axis>", Type::Level),
            Column::required("<mix>", Type::Level),
            Column::optional("<stratum>", Type::Level),
        ],
    }];
    const RESULT: &'static [Column] = &[
        Column::required("level", Type::Text),
        Column::required("reference", Type::Text),
        Column::required("age", Type::Double),
        Column::required("status", Type::Text),
        Column::required("n_exposed", Type::Integer),
        Column::required("n_comparator", Type::Integer),
        Column::required("events_exposed", Type::Integer),
        Column::required("events_comparator", Type::Integer),
        Column::required("reference_events_exposed", Type::Integer),
        Column::required("reference_events_comparator", Type::Integer),
        Column::required("exposed", Type::Double),
        Column::required("comparator", Type::Double),
        Column::required("mix_groups", Type::Integer),
        Column::required("difference", Type::Double),
        Column::required("difference_lower", Type::Double),
        Column::required("difference_upper", Type::Double),
        Column::required("risk_ratio", Type::Double),
        Column::required("risk_ratio_lower", Type::Double),
        Column::required("risk_ratio_upper", Type::Double),
        Column::required("own_mix_difference", Type::Double),
        Column::required("own_mix_difference_lower", Type::Double),
        Column::required("own_mix_difference_upper", Type::Double),
        Column::required("standardised_difference", Type::Double),
        Column::required("standardised_difference_lower", Type::Double),
        Column::required("standardised_difference_upper", Type::Double),
        Column::required("standardised_risk_ratio", Type::Double),
        Column::required("standardised_risk_ratio_lower", Type::Double),
        Column::required("standardised_risk_ratio_upper", Type::Double),
        Column::required("gap", Type::Double),
        Column::required("gap_lower", Type::Double),
        Column::required("gap_upper", Type::Double),
        Column::required("case_mix", Type::Double),
        Column::required("case_mix_lower", Type::Double),
        Column::required("case_mix_upper", Type::Double),
        Column::required("within_group", Type::Double),
        Column::required("within_group_lower", Type::Double),
        Column::required("within_group_upper", Type::Double),
        Column::required("case_mix_share", Type::Double),
        Column::required("case_mix_share_lower", Type::Double),
        Column::required("case_mix_share_upper", Type::Double),
        Column::required("ratio_to_reference", Type::Double),
        Column::required("ratio_to_reference_lower", Type::Double),
        Column::required("ratio_to_reference_upper", Type::Double),
        Column::required("standardised_ratio_to_reference", Type::Double),
        Column::required("standardised_ratio_to_reference_lower", Type::Double),
        Column::required("standardised_ratio_to_reference_upper", Type::Double),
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
