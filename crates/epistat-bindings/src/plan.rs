//! The calls a specification implies.
//!
//! [`plan`] turns a checked specification, or one of its arms, into the list
//! of coarse calls its estimands make: for each, the kind, the parameters
//! derived from the specification, and what the frame of the call holds. The
//! data stay outside: a call names the outcome it reads and the columns its
//! frame must have, and the caller builds the frame and passes it with the
//! parameters to [`crate::call()`].
//!
//! # Parameters from the specification
//!
//! - `ages` are the outcome's `reported_at`.
//! - `replicates` are the estimand's own when it sets them, and
//!   `[inference] replicates` otherwise; `level` is `[inference] level`.
//! - `seed` is `[inference] root_seed`, and `slice` names the seeds drawn
//!   from it by the rule of [`crate::seed`].
//! - `by` is the estimand's.
//!
//! # Reporting sets
//!
//! With `[time] reporting_sets = "observed_in_full"` an outcome is read in
//! the entry cohorts observed in full to the age it is reported at, so an
//! outcome reported at several ages is one call per age, each on its own set
//! of people. A call's `reporting_age` names that age, and the caller keeps
//! the cohorts observed to it. The set of the first age is labelled by the
//! outcome's name and each later one `<outcome>_age_<age>_set`. With
//! `all_cohorts` an outcome is one call at all its ages, labelled by its
//! name.
//!
//! # Slices
//!
//! Each call's slice is built from the labels of the specification, so that
//! one root seed gives every analysis its own stream and adding an analysis
//! moves no other:
//!
//! | estimand | call | slice |
//! | --- | --- | --- |
//! | `risk_difference` over outcomes | one per reporting set | `primary:<label>`, then `:all` for the whole frame |
//! | the same with the `ratio` scale | a `risk_ratio` call per reporting set, the whole frame under the shared draw | `bands:<label>` |
//! | `risk_difference` refining another (`of`) | one per reporting set of that estimand and `by` axis | `subgroup:<axis>:<label>`, then `:<level>` per level |
//! | the same with `interaction = true` | one per reporting set and axis, with the draws | `interaction:<label>:<axis>` |
//! | `state_occupation` | one per outcome | `<outcome>`, then `:exposed` or `:comparator`, and for the time in state `:expectancy:` before the arm |
//! | `weights_recomputed` | one per reporting set | `weights_recomputed:<label>` |
//! | `rank_sets` | one per reporting set | `rank_sets:<label>:<axis>` |
//! | `concordance` | one | `concordance`, then `:overall` or `:<level>` per slice |
//! | `mean_difference` | one per measure of each outcome | `primary:<measure>:all` |
//! | the same with `margins` | one more, on the first measure | `primary:<measure>:all:margins` |
//!
//! A `weights_recomputed` call takes the strata of `[comparison] keys`, and
//! runs only under the standardised design, whose weights are stratum ratios.
//! Under that design a subgroup call takes the same keys as `stratum`, so the
//! cell of a level holds the comparators of the strata its exposed occupy,
//! and its frame holds the exposed reweighted to the stratum distribution of
//! all exposed: in stratum `s` at level `L`, `n_E(s) / n_E,L(s)`. A
//! `rank_sets` call ranks the levels of its estimand's `by` column, with the
//! same keys and the same frame under that design.
//!
//! An estimand of a kind this version does not run is listed with
//! `runs = false` and a note.
//!
//! # The frame
//!
//! The `event` column of a time-to-event call is 1 for the outcome's event,
//! `k + 1` for the `k`th of `[time] competing` and 0 for censoring. The
//! `family` column is the cluster of `[inference] cluster`. `weight` holds
//! the design weight of the comparison.

use serde::Serialize;

use crate::error::Result;
use crate::spec::{
    AlsoReport, Concordance, Estimand, MeanDifference, Outcome, RankSets, ReportingSets,
    RiskDifference, Spec, WeightsRecomputed,
};

/// One call of a plan.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Call {
    /// The estimand the call belongs to.
    pub estimand: String,
    /// The kind of the call, as [`crate::call()`] takes it.
    pub kind: String,
    /// The outcome whose frame the call reads.
    pub outcome: Option<String>,
    /// The outcome's label in this reporting set, which the slice carries.
    pub label: Option<String>,
    /// The age to which the frame's entry cohorts are observed in full, or
    /// `None` for every cohort.
    pub reporting_age: Option<f64>,
    /// The subgroup axis whose frame the call reads, for a call per axis.
    pub axis: Option<String>,
    /// The columns the frame must have.
    pub columns: Vec<String>,
    /// The parameters, `None` when the call does not run.
    pub params: Option<toml::Table>,
    /// Whether this version runs the call.
    pub runs: bool,
    /// Why the call does not run, or what the caller does with its result.
    pub note: Option<String>,
}

impl Call {
    /// The parameters as the TOML text [`crate::call()`] reads.
    #[must_use]
    pub fn params_toml(&self) -> Option<String> {
        self.params.as_ref().map(ToString::to_string)
    }
}

/// The calls of `spec`, or of its arm `arm`: every estimand the arm runs, in
/// the order of their names.
///
/// # Errors
///
/// [`Kind::Spec`](crate::Kind::Spec) when there is no arm `arm`.
pub fn plan(spec: &Spec, arm: Option<&str>) -> Result<Vec<Call>> {
    let (spec, names) = match arm {
        Some(name) => (spec.arm(name)?, spec.arm_estimands(name)?),
        None => (spec.clone(), spec.estimands.keys().cloned().collect()),
    };
    let mut calls = Vec::new();
    for name in &names {
        let estimand = &spec.estimands[name];
        match estimand {
            Estimand::RiskDifference(e) => risk_difference(&spec, name, e, &mut calls),
            Estimand::StateOccupation(e) => {
                for outcome in &e.outcomes {
                    calls.push(state_occupation(
                        &spec,
                        name,
                        outcome,
                        e.replicates,
                        e.also.contains(&AlsoReport::TimeInState),
                    ));
                }
            }
            Estimand::WeightsRecomputed(e) => weights_recomputed(&spec, name, e, &mut calls),
            Estimand::RankSets(e) => rank_sets(&spec, name, e, &mut calls),
            Estimand::Concordance(e) => calls.push(concordance(&spec, name, e)),
            Estimand::MeanDifference(e) => mean_difference(&spec, name, e, &mut calls),
            other => calls.push(not_run(name, kind_name(other), None)),
        }
    }
    Ok(calls)
}

/// The name of an estimand's kind, as the specification writes it.
fn kind_name(estimand: &Estimand) -> String {
    serde_json::to_value(estimand)
        .ok()
        .and_then(|value| {
            value
                .get("kind")
                .and_then(|k| k.as_str())
                .map(str::to_owned)
        })
        .unwrap_or_default()
}

fn not_run(estimand: &str, kind: String, note: Option<String>) -> Call {
    Call {
        estimand: estimand.to_owned(),
        note: Some(note.unwrap_or_else(|| format!("this version has no call of kind {kind}"))),
        kind,
        outcome: None,
        label: None,
        reporting_age: None,
        axis: None,
        columns: Vec::new(),
        params: None,
        runs: false,
    }
}

/// One reporting set of an outcome: its label, its ages and the age its
/// cohorts are observed to.
struct Set {
    outcome: String,
    label: String,
    ages: Vec<f64>,
    reporting_age: Option<f64>,
}

fn sets(spec: &Spec, name: &str, outcome: &Outcome) -> Vec<Set> {
    match spec.time.reporting_sets {
        Some(ReportingSets::ObservedInFull) => outcome
            .reported_at
            .iter()
            .enumerate()
            .map(|(i, &age)| Set {
                outcome: name.to_owned(),
                label: if i == 0 {
                    name.to_owned()
                } else {
                    format!("{name}_age_{age}_set")
                },
                ages: vec![age],
                reporting_age: Some(age),
            })
            .collect(),
        Some(ReportingSets::AllCohorts) | None => vec![Set {
            outcome: name.to_owned(),
            label: name.to_owned(),
            ages: outcome.reported_at.clone(),
            reporting_age: None,
        }],
    }
}

fn values<T: Into<toml::Value> + Clone>(items: &[T]) -> toml::Value {
    toml::Value::Array(items.iter().cloned().map(Into::into).collect())
}

/// A seed as TOML holds it: an integer, or digits above what one holds.
fn seed_value(seed: u64) -> toml::Value {
    i64::try_from(seed).map_or_else(
        |_| toml::Value::String(seed.to_string()),
        toml::Value::Integer,
    )
}

/// The parameters every bootstrap call takes from `[inference]`.
fn inference(spec: &Spec, replicates: Option<u32>) -> toml::Table {
    let mut table = toml::Table::new();
    table.insert(
        "replicates".into(),
        toml::Value::Integer(i64::from(replicates.unwrap_or(spec.inference.replicates))),
    );
    table.insert("seed".into(), seed_value(spec.inference.root_seed));
    table.insert("level".into(), toml::Value::Float(spec.inference.level));
    table
}

fn time_to_event_columns(by: &[String]) -> Vec<String> {
    ["time", "event", "weight", "exposed", "family"]
        .into_iter()
        .map(str::to_owned)
        .chain(by.iter().cloned())
        .collect()
}

fn risk_difference(spec: &Spec, name: &str, e: &RiskDifference, calls: &mut Vec<Call>) {
    let (base, axes) = match &e.of {
        Some(of) => match &spec.estimands[of] {
            Estimand::RiskDifference(base) => (base, Some(&e.by)),
            _ => unreachable!("the reader checks that `of` names a risk difference"),
        },
        None => (e, None),
    };
    for outcome in &base.outcomes {
        for set in sets(spec, outcome, &spec.outcomes[outcome]) {
            let call = |by: &[String], slice: String, overall: bool, draws: bool| {
                let mut params = toml::Table::new();
                params.insert("ages".into(), values(&set.ages));
                params.insert("cause".into(), toml::Value::Integer(1));
                params.extend(inference(spec, e.replicates));
                params.insert("by".into(), values(by));
                params.insert(
                    "draw".into(),
                    toml::Value::String(if draws { "shared" } else { "per_cell" }.into()),
                );
                params.insert("slice".into(), toml::Value::String(slice));
                params.insert("overall".into(), toml::Value::Boolean(overall));
                if draws {
                    params.insert("draws".into(), toml::Value::Boolean(true));
                }
                let mut columns = time_to_event_columns(by);
                if axes.is_some() && !spec.comparison.design.is_matched() {
                    params.insert("stratum".into(), values(&spec.comparison.keys));
                    columns.extend(
                        spec.comparison
                            .keys
                            .iter()
                            .filter(|key| !by.contains(key))
                            .cloned(),
                    );
                }
                Call {
                    estimand: name.to_owned(),
                    kind: "risk_difference".into(),
                    outcome: Some(set.outcome.clone()),
                    label: Some(set.label.clone()),
                    reporting_age: set.reporting_age,
                    axis: None,
                    columns,
                    params: Some(params),
                    runs: true,
                    note: None,
                }
            };
            match axes {
                None => {
                    let slice = if e.by.is_empty() {
                        format!("primary:{}", set.label)
                    } else {
                        format!("primary:{{axis}}:{}", set.label)
                    };
                    calls.push(call(&e.by, slice, true, false));
                    if e.scales.contains(&crate::spec::Scale::Ratio) {
                        let mut ratio = call(&[], format!("bands:{}", set.label), true, true);
                        ratio.kind = "risk_ratio".into();
                        if let Some(params) = &mut ratio.params {
                            params.remove("draws");
                        }
                        calls.push(ratio);
                    }
                }
                Some(axes) => {
                    for axis in axes {
                        let one = std::slice::from_ref(axis);
                        let mut levels =
                            call(one, format!("subgroup:{axis}:{}", set.label), false, false);
                        levels.axis = Some(axis.clone());
                        calls.push(levels);
                        if e.interaction {
                            let mut drawn = call(
                                one,
                                format!("interaction:{}:{axis}", set.label),
                                false,
                                true,
                            );
                            drawn.axis = Some(axis.clone());
                            drawn.note = Some(
                                "the interaction is the difference between two levels' draws, \
                                 which share one draw"
                                    .into(),
                            );
                            calls.push(drawn);
                        }
                    }
                }
            }
        }
    }
}

fn state_occupation(
    spec: &Spec,
    name: &str,
    outcome: &str,
    replicates: Option<u32>,
    time_in_state: bool,
) -> Call {
    let Estimand::StateOccupation(e) = &spec.estimands[name] else {
        unreachable!("called for a state occupation estimand");
    };
    let declared = &spec.outcomes[outcome];
    let mut states: Vec<String> = declared.states.clone();
    for absorbing in &e.absorbing {
        let state = serde_json::to_value(absorbing)
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default();
        if !states.contains(&state) {
            states.push(state);
        }
    }
    let mut params = toml::Table::new();
    params.insert("ages".into(), values(&declared.reported_at));
    params.insert("states".into(), values(&states));
    params.extend(inference(spec, replicates));
    params.insert("slice".into(), toml::Value::String(outcome.to_owned()));
    params.insert("time_in_state".into(), toml::Value::Boolean(time_in_state));
    if time_in_state {
        params.insert("origin".into(), toml::Value::Float(spec.time.start));
    }
    Call {
        estimand: name.to_owned(),
        kind: "state_occupation".into(),
        outcome: Some(outcome.to_owned()),
        label: Some(outcome.to_owned()),
        reporting_age: None,
        axis: None,
        columns: [
            "id", "start", "stop", "from", "to", "weight", "exposed", "family",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        params: Some(params),
        runs: crate::KINDS.contains(&"state_occupation"),
        note: (!crate::KINDS.contains(&"state_occupation"))
            .then(|| "this version has no call of kind state_occupation".to_owned()),
    }
}

fn weights_recomputed(spec: &Spec, name: &str, e: &WeightsRecomputed, calls: &mut Vec<Call>) {
    let standardised = !spec.comparison.design.is_matched();
    for outcome in &e.outcomes {
        for set in sets(spec, outcome, &spec.outcomes[outcome]) {
            let mut params = toml::Table::new();
            params.insert("ages".into(), values(&set.ages));
            params.insert("cause".into(), toml::Value::Integer(1));
            params.extend(inference(spec, Some(e.replicates)));
            params.insert(
                "slice".into(),
                toml::Value::String(format!("weights_recomputed:{}", set.label)),
            );
            params.insert("stratum".into(), values(&spec.comparison.keys));
            calls.push(Call {
                estimand: name.to_owned(),
                kind: "weights_recomputed".into(),
                outcome: Some(set.outcome.clone()),
                label: Some(set.label.clone()),
                reporting_age: set.reporting_age,
                axis: None,
                columns: time_to_event_columns(&spec.comparison.keys),
                params: Some(params),
                runs: standardised,
                note: (!standardised).then(|| {
                    "a matched design's weights are not stratum ratios, so there is \
                     nothing to recompute"
                        .to_owned()
                }),
            });
        }
    }
}

fn rank_sets(spec: &Spec, name: &str, e: &RankSets, calls: &mut Vec<Call>) {
    let standardised = !spec.comparison.design.is_matched();
    for outcome in &e.outcomes {
        for set in sets(spec, outcome, &spec.outcomes[outcome]) {
            let Some(axis) = &e.by else {
                calls.push(Call {
                    outcome: Some(set.outcome.clone()),
                    label: Some(set.label.clone()),
                    reporting_age: set.reporting_age,
                    ..not_run(
                        name,
                        "rank_sets".into(),
                        Some("the estimand names no column to rank in `by`".into()),
                    )
                });
                continue;
            };
            let mut params = toml::Table::new();
            params.insert("ages".into(), values(&set.ages));
            params.insert("cause".into(), toml::Value::Integer(1));
            params.extend(inference(spec, e.replicates));
            params.insert(
                "slice".into(),
                toml::Value::String(format!("rank_sets:{}:{axis}", set.label)),
            );
            params.insert("axis".into(), toml::Value::String(axis.clone()));
            let mut columns = time_to_event_columns(std::slice::from_ref(axis));
            if standardised {
                params.insert("stratum".into(), values(&spec.comparison.keys));
                columns.extend(
                    spec.comparison
                        .keys
                        .iter()
                        .filter(|key| *key != axis)
                        .cloned(),
                );
            }
            calls.push(Call {
                estimand: name.to_owned(),
                kind: "rank_sets".into(),
                outcome: Some(set.outcome.clone()),
                label: Some(set.label.clone()),
                reporting_age: set.reporting_age,
                axis: Some(axis.clone()),
                columns,
                params: Some(params),
                runs: true,
                note: None,
            });
        }
    }
}

/// The quartiles a `mean_difference` call reports beside the mean.
const QUARTILES: [f64; 3] = [0.25, 0.5, 0.75];

fn mean_difference(spec: &Spec, name: &str, e: &MeanDifference, calls: &mut Vec<Call>) {
    let columns = |values: &[String]| -> Vec<String> {
        values
            .iter()
            .cloned()
            .chain(["age", "weight", "exposed", "family"].map(str::to_owned))
            .collect()
    };
    for outcome in &e.outcomes {
        let declared = &spec.outcomes[outcome];
        for measure in &declared.measures {
            let mut params = inference(spec, e.replicates);
            params.insert("values".into(), values(std::slice::from_ref(measure)));
            params.insert("ages".into(), values(&declared.reported_at));
            params.insert("quantiles".into(), values(&QUARTILES));
            params.insert(
                "slice".into(),
                toml::Value::String(format!("primary:{measure}:all")),
            );
            calls.push(Call {
                estimand: name.to_owned(),
                kind: "mean_difference".into(),
                outcome: Some(outcome.clone()),
                label: Some(measure.clone()),
                reporting_age: None,
                axis: None,
                columns: columns(std::slice::from_ref(measure)),
                params: Some(params),
                runs: true,
                note: Some(
                    "one row per person and age; a null marks an age without the measure".into(),
                ),
            });
        }
        if let Some(measure) = declared.measures.first().filter(|_| !e.margins.is_empty()) {
            let parts = [
                format!("{measure}_zero"),
                measure.clone(),
                format!("{measure}_positive"),
            ];
            let mut params = inference(spec, e.replicates);
            params.insert("values".into(), values(&parts));
            params.insert("ages".into(), values(&declared.reported_at));
            params.insert(
                "slice".into(),
                toml::Value::String(format!("primary:{measure}:all:margins")),
            );
            calls.push(Call {
                estimand: name.to_owned(),
                kind: "mean_difference".into(),
                outcome: Some(outcome.clone()),
                label: Some(format!("{measure}_margins")),
                reporting_age: None,
                axis: None,
                columns: columns(&parts),
                params: Some(params),
                runs: true,
                note: Some(format!(
                    "the rows with the measure observed; {measure}_zero is 1 where the measure \
                     is 0 or less and 0 elsewhere, and {measure}_positive is the measure where it \
                     is above 0 and null elsewhere; the caller splits the mean difference into \
                     its parts from the rows"
                )),
            });
        }
    }
    if !e.by.is_empty() {
        calls.push(not_run(
            name,
            "mean_difference".into(),
            Some("the call has no subgroup axis yet: run it on each level's rows".into()),
        ));
    }
}

fn concordance(spec: &Spec, name: &str, e: &Concordance) -> Call {
    let mut params = inference(spec, Some(e.replicates));
    params.insert("slice".into(), toml::Value::String("concordance".into()));
    let mut columns: Vec<String> = vec!["reference".into(), "family".into()];
    if let Some(by) = &e.by {
        params.insert("by".into(), toml::Value::String(by.clone()));
        columns.push(by.clone());
    }
    Call {
        estimand: name.to_owned(),
        kind: "concordance".into(),
        outcome: None,
        label: None,
        reporting_age: None,
        axis: e.by.clone(),
        columns,
        params: Some(params),
        runs: true,
        note: Some(
            "the caller adds `classifications`, the columns of the classifications it compares \
             with the reference, and keeps the people born in `birth_years`"
                .into(),
        ),
    }
}

/// The plan of `spec`, or of its arm `arm`, as JSON: a list of calls, each
/// with its parameters as a table.
///
/// # Errors
///
/// As [`plan`].
#[expect(clippy::missing_panics_doc, reason = "plain data always serialises")]
pub fn to_json(spec: &Spec, arm: Option<&str>) -> Result<String> {
    Ok(serde_json::to_string(&plan(spec, arm)?).expect("a plan is plain data"))
}
