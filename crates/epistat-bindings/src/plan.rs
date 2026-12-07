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
//! - `ages` are the outcome's `reported_at`. A risk difference over
//!   outcomes, and its ratio scale, are curves: they are also read at every
//!   point of `[time] curve_grid`. A risk difference with `ages` is read at
//!   those instead. A mean difference reads every age of its
//!   `profile_ages`.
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
//! | the same with `interactions` | a `heterogeneity` call per reporting set and interaction, on the difference scale | `interaction:<label>:<axis>` |
//! | `risk_difference` with `samples` | one per reporting set, each sample a level of the column `sample` | `primary:<label>`, then `:<sample>` |
//! | `state_occupation` | one per outcome | `<outcome>`, then `:exposed` or `:comparator`, and for the time in state `:expectancy:` before the arm |
//! | `weights_recomputed` | one per reporting set | `weights_recomputed:<label>` |
//! | `rank_sets` | one per reporting set | `rank_sets:<label>:<axis>` |
//! | the same over a state outcome | a `prevalence_rank_sets` call per group of `states` and age | `rank_sets:<group>:<axis>:<age>` |
//! | `concordance` | one | `concordance`, then `:overall` or `:<level>` per slice |
//! | the same with `definition` | one more, labelled `definition`, whose root seed is the seed of the slice `definition_comparison` | as the first, under that root |
//! | `mean_difference` | one per measure of each outcome | `primary:<measure>:all` |
//! | the same with `margins` | one more, on the first measure | `primary:<measure>:all:margins` |
//! | the same with `by` | the margins again per axis, on each level's rows, for which the caller supplies a frame per level | `subgroup:<axis>:<measure>:margins` |
//! | `heterogeneity` | one per reporting set of its outcomes | `heterogeneity:<label>:<axis>` |
//! | `equity` | one per reporting set of the estimand it refines and `by` axis | `equity:<label>:<axis>` |
//! | the same over a state outcome | one per group of `states`, age and axis, on the status at that age | `equity:<group>:<axis>` |
//! | `e_value` | one per reporting set of the estimand it refines, on the result of its `risk_ratio` call | none |
//! | `school_absence` | `mean_difference` calls: one for the whole frame and one per `by` axis, then two per completion age and one per band of each | `absence:grades_<first>_<last>:<axis>`, `absence:<sample>:<age>:overall`, `absence:<sample>:<age>:<band>` |
//! | `markov_test` | one per outcome | `markov_test\|<outcome>`, then `\|<from>\|<to>\|<arm>` per transition and arm |
//! | `kitagawa` | one per value, and per column of `mediator_columns` and age of `ages` when given | `gap_decomposition\|<value>`, then `\|<column>` and `\|<age>` |
//! | `within_family` | one per value, age and specification; a specification with `values` only at those | `sibling_lpm:<specification>:<value>:<age>` |
//! | `negative_control` | one per value | `negative_control:<value>` |
//! | `sequence_typology` | one, and one more on the shorter window with `sensitivity_window_end` | `trajectory_types`, and `typology_stability` with the replicate for the stability check; the null models draw from the root seed itself; the window's `typology_window_comparison` |
//!
//! The `slice` of a `risk_difference` replaces `primary:<label>`,
//! `primary:<axis>:<label>` and `subgroup:<axis>:<label>` in the table, with
//! `{label}`, `{outcome}` and `{axis}` in it replaced. That of a
//! `mean_difference` replaces `primary:<measure>:all`, with `{label}`, the
//! measure, and `{outcome}` replaced, and that of a `heterogeneity` replaces
//! `heterogeneity:<label>:<axis>`. The `slice` of a `state_occupation`, with
//! `{outcome}` replaced, replaces `<outcome>`, and its `time_in_state_slice`
//! replaces all before the arm in the slice of the time in state.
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
//! # Values
//!
//! A `kitagawa` and a `within_family` read values at an age, each a column
//! named by its label: an event outcome by its name, 1 where the event
//! happened by the age; a group of `states` of a state outcome by the
//! group's name, 1 where the state at the age is in the group; a measure
//! of an amount outcome by the measure's name; and an indicator of a
//! `within_family` by its name, 1 where its measure is at most `at_most`. An
//! event is read in the reporting set of the age; a state, a measure or an
//! indicator on the people observed at the age. A specification with a
//! `sample` is fitted on the rows where that column is true, which the
//! caller keeps.
//!
//! An estimand that this version cannot run as declared is listed with
//! `runs = false` and a note. A call whose frame is the result of another
//! call names that call's slice in `reads`.
//!
//! # The frame
//!
//! The `event` column of a time-to-event call is 1 for the outcome's event,
//! `k + 1` for the `k`th of `[time] competing` and 0 for censoring. The
//! `family` column is the cluster of `[inference] cluster`. `weight` holds
//! the design weight of the comparison.

use serde::Serialize;

use crate::error::Result;
use crate::seed::slice_seed;
use std::collections::BTreeMap;

use crate::estimator::Presence;
use crate::spec::Distance;
use crate::spec::{
    AlsoReport, Concordance, Equity, Estimand, Generic, Heterogeneity, Indicator, Interaction,
    Kitagawa, MarkovTest, MeanDifference, NegativeControl, Of, Outcome, OutcomeKind, RankSets,
    ReportingSets, RiskDifference, Scale, SchoolAbsence, SequenceTypology, Spec, WeightsRecomputed,
    WithinFamily,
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
    /// The slice of the call whose result is this call's frame, for a call
    /// that reads another's result.
    pub reads: Option<String>,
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
        plan_one(&spec, name, &mut calls, 0)?;
    }
    Ok(calls)
}

/// The deepest chain of estimands reading each other's results.
const DEEPEST: usize = 16;

/// Adds the calls of estimand `name` to `calls`.
fn plan_one(spec: &Spec, name: &str, calls: &mut Vec<Call>, depth: usize) -> Result<()> {
    match &spec.estimands[name] {
        Estimand::RiskDifference(e) => risk_difference(spec, name, e, calls),
        Estimand::StateOccupation(e) => {
            for outcome in &e.outcomes {
                calls.push(state_occupation(
                    spec,
                    name,
                    outcome,
                    e.replicates,
                    e.also.contains(&AlsoReport::TimeInState),
                ));
            }
        }
        Estimand::WeightsRecomputed(e) => weights_recomputed(spec, name, e, calls),
        Estimand::RankSets(e) => rank_sets(spec, name, e, calls),
        Estimand::Concordance(e) => concordance(spec, name, e, calls),
        Estimand::MeanDifference(e) => mean_difference(spec, name, e, calls),
        Estimand::Heterogeneity(e) => heterogeneity(spec, name, e, calls),
        Estimand::EValue(e) => e_value(spec, name, e, calls),
        Estimand::SchoolAbsence(e) => school_absence(spec, name, e, calls),
        Estimand::Equity(e) => equity(spec, name, e, calls),
        Estimand::MarkovTest(e) => markov_test(spec, name, e, calls),
        Estimand::Kitagawa(e) => kitagawa(spec, name, e, calls),
        Estimand::WithinFamily(e) => within_family(spec, name, e, calls),
        Estimand::NegativeControl(e) => negative_control(spec, name, e, calls),
        Estimand::SequenceTypology(e) => sequence_typology(spec, name, e, calls),
        Estimand::Generic(e) => generic(spec, name, e, calls, depth)?,
    }
    Ok(())
}

/// The columns a described column stands for: `<value>` is the column, or the
/// columns, that the parameter `value` names, as a string, a list or the
/// values of a table, and none without the parameter. Any other name is
/// itself.
fn named_by(column: &str, params: &toml::Table) -> Vec<String> {
    let Some(param) = column
        .strip_prefix('<')
        .and_then(|rest| rest.strip_suffix('>'))
    else {
        return vec![column.to_owned()];
    };
    match params.get(param) {
        Some(toml::Value::String(name)) => vec![name.clone()],
        Some(toml::Value::Table(names)) => names
            .values()
            .filter_map(toml::Value::as_str)
            .map(str::to_owned)
            .collect(),
        Some(toml::Value::Array(names)) => names
            .iter()
            .filter_map(toml::Value::as_str)
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

/// The calls of an estimand of a kind with no section of its own: one per
/// outcome, one per call of the estimand it reads (`of`, on its `scales`), or
/// one. Each takes
/// the section's parameters, and of `[inference]` the replicates, seed and
/// level when the kind takes them and the section does not give them, the
/// estimand's `by` when the kind takes it, and a slice named by the estimand
/// and the outcome or the slice it reads. In a slice the section gives,
/// `{outcome}` and `{age}` are the call's own.
fn generic(
    spec: &Spec,
    name: &str,
    e: &Generic,
    calls: &mut Vec<Call>,
    depth: usize,
) -> Result<()> {
    let path = format!("estimands.{name}");
    let description = crate::describe(&e.kind)?;
    let takes = |key: &str| description.params.iter().any(|param| param.name == key);
    let columns: Vec<String> = description.inputs.first().map_or_else(Vec::new, |input| {
        input
            .columns
            .iter()
            .filter(|column| column.presence == Presence::Required)
            .map(|column| column.name.to_owned())
            .collect()
    });
    let params = |slice: String| -> Result<toml::Table> {
        let mut params = e.params.clone();
        for (key, value) in inference(spec, e.replicates) {
            if takes(&key) && !params.contains_key(&key) {
                params.insert(key, value);
            }
        }
        if takes("by") && !e.by.is_empty() {
            params.insert("by".into(), values(&e.by));
        }
        if takes("ages") && !e.ages.is_empty() {
            params.insert(
                "ages".into(),
                toml::Value::Array(e.ages.iter().copied().map(toml::Value::Float).collect()),
            );
        }
        if takes("slice") && !params.contains_key("slice") {
            params.insert("slice".into(), toml::Value::String(slice));
        }
        crate::check_params(&e.kind, &params.to_string())
            .map_err(|error| crate::Error::spec(&path, error.message))?;
        Ok(params)
    };
    let call = |outcome: Option<String>, params: toml::Table| Call {
        estimand: name.to_owned(),
        kind: e.kind.clone(),
        label: outcome.clone(),
        outcome,
        reporting_age: None,
        axis: None,
        columns: columns
            .iter()
            .flat_map(|column| named_by(column, &params))
            .collect(),
        params: Some(params),
        runs: true,
        note: Some(description.summary.to_owned()),
        reads: None,
    };
    if let Some(of) = &e.of {
        if depth >= DEEPEST {
            return Err(crate::Error::spec(
                &crate::spec::at(&path, "of"),
                "the estimands read each other's results in a cycle",
            ));
        }
        let mut read = Vec::new();
        plan_one(spec, of, &mut read, depth + 1)?;
        let scaled = |c: &Call| match c.kind.as_str() {
            "risk_ratio" => e.scales.contains(&Scale::Ratio),
            _ => e.scales.contains(&Scale::Difference),
        };
        let read = read
            .into_iter()
            .filter(|c| c.runs && (e.scales.is_empty() || scaled(c)));
        for earlier in read {
            let Some(slice) = earlier
                .params
                .as_ref()
                .and_then(|p| p.get("slice"))
                .and_then(toml::Value::as_str)
                .map(str::to_owned)
            else {
                continue;
            };
            let mut planned = call(earlier.outcome, params(format!("{name}|{slice}"))?);
            planned.label = earlier.label;
            planned.reporting_age = earlier.reporting_age;
            planned.axis = earlier.axis;
            planned.note = Some(format!(
                "the frame is the result of the call of estimand {of} with slice {slice}"
            ));
            planned.reads = Some(slice);
            calls.push(planned);
        }
    } else {
        // One call per outcome, age and axis: an axis is a call of its own
        // only for a kind that does not take `by`.
        let outcomes: Vec<Option<&String>> = if e.outcomes.is_empty() {
            vec![None]
        } else {
            e.outcomes.iter().map(Some).collect()
        };
        let ages: Vec<Option<f64>> = if takes("ages") || e.ages.is_empty() {
            vec![None]
        } else {
            e.ages.iter().copied().map(Some).collect()
        };
        let subgroups: Vec<Option<&String>> = if takes("by") || e.by.is_empty() {
            vec![None]
        } else {
            e.by.iter().map(Some).collect()
        };
        for outcome in &outcomes {
            for age in &ages {
                for axis in &subgroups {
                    let mut slice = name.to_owned();
                    if let Some(outcome) = outcome {
                        slice = format!("{slice}|{outcome}");
                    }
                    if let Some(age) = age {
                        slice = format!("{slice}|{age}");
                    }
                    if let Some(axis) = axis {
                        slice = format!("{slice}|{axis}");
                    }
                    let mut params = params(slice)?;
                    if let Some(toml::Value::String(slice)) = params.get_mut("slice") {
                        if let Some(outcome) = outcome {
                            *slice = slice.replace("{outcome}", outcome);
                        }
                        if let Some(age) = age {
                            *slice = slice.replace("{age}", &age.to_string());
                        }
                    }
                    let mut planned = call(outcome.cloned(), params);
                    planned.reporting_age = *age;
                    planned.axis = axis.cloned();
                    calls.push(planned);
                }
            }
        }
    }
    Ok(())
}

fn not_run(estimand: &str, kind: String, note: String) -> Call {
    Call {
        estimand: estimand.to_owned(),
        note: Some(note),
        kind,
        outcome: None,
        label: None,
        reporting_age: None,
        axis: None,
        columns: Vec::new(),
        params: None,
        runs: false,
        reads: None,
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

/// `ages` with the points of the study's curve grid, in order.
fn with_grid(spec: &Spec, ages: &[f64]) -> Vec<f64> {
    let mut all = ages.to_vec();
    if let Some(grid) = spec.time.curve_grid {
        all.extend(grid.points());
    }
    all.sort_by(f64::total_cmp);
    all.dedup();
    all
}

/// The sets of `of`'s outcomes that `outcomes` names, or all of them when it
/// names none.
fn sets_of(spec: &Spec, of: &str, outcomes: &[String]) -> Vec<Set> {
    let Estimand::RiskDifference(base) = &spec.estimands[of] else {
        unreachable!("the reader checks that `of` names a risk difference");
    };
    base.outcomes
        .iter()
        .filter(|outcome| outcomes.is_empty() || outcomes.contains(outcome))
        .flat_map(|outcome| sets(spec, outcome, &spec.outcomes[outcome]))
        .collect()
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

/// The column naming the sample of a row, for an estimand with `samples`.
const SAMPLE: &str = "sample";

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
            let curve = with_grid(spec, &set.ages);
            let call = |by: &[String], slice: String, overall: bool, draws: bool| {
                let read_at = if !e.ages.is_empty() {
                    &e.ages
                } else if axes.is_none() {
                    &curve
                } else {
                    &set.ages
                };
                let mut params = toml::Table::new();
                params.insert("ages".into(), values(read_at));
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
                    reads: None,
                }
            };
            // `{axis}` is left to the call, which replaces it per cell.
            let named = |default: &str| {
                e.slice
                    .as_deref()
                    .unwrap_or(default)
                    .replace("{label}", &set.label)
                    .replace("{outcome}", &set.outcome)
            };
            match axes {
                None if !e.samples.is_empty() => {
                    let mut samples =
                        call(&[SAMPLE.to_owned()], named("primary:{label}"), false, false);
                    samples.note = Some(format!(
                        "the frame stacks the samples {}, named in the column {SAMPLE}, each \
                         with the weights of its own people",
                        e.samples.join(", ")
                    ));
                    calls.push(samples);
                }
                None => {
                    let slice = named(if e.by.is_empty() {
                        "primary:{label}"
                    } else {
                        "primary:{axis}:{label}"
                    });
                    calls.push(call(&e.by, slice, true, false));
                    if e.scales.contains(&Scale::Ratio) {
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
                        let slice = named("subgroup:{axis}:{label}").replace("{axis}", axis);
                        let mut levels = call(one, slice, false, false);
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
                    for contrast in &e.interactions {
                        calls.push(interaction(spec, name, e.replicates, &set, contrast));
                    }
                }
            }
        }
    }
}

/// The heterogeneity call that gives one interaction of a refining risk
/// difference: the risk difference at the low level minus that at the high
/// level, on the difference scale, under the draw of the interaction's
/// slice.
fn interaction(
    spec: &Spec,
    name: &str,
    replicates: Option<u32>,
    set: &Set,
    contrast: &Interaction,
) -> Call {
    let axis = &contrast.by;
    let mut params = toml::Table::new();
    params.insert("ages".into(), values(&set.ages));
    params.insert("cause".into(), toml::Value::Integer(1));
    params.extend(inference(spec, replicates));
    params.insert(
        "slice".into(),
        toml::Value::String(format!("interaction:{}:{axis}", set.label)),
    );
    params.insert("axis".into(), toml::Value::String(axis.clone()));
    params.insert("low".into(), toml::Value::String(contrast.low.clone()));
    params.insert("high".into(), toml::Value::String(contrast.high.clone()));
    params.insert(
        "scales".into(),
        toml::Value::Array(vec![toml::Value::String("difference".into())]),
    );
    let mut columns = time_to_event_columns(std::slice::from_ref(axis));
    if !spec.comparison.design.is_matched() {
        params.insert("stratum".into(), values(&spec.comparison.keys));
        columns.extend(
            spec.comparison
                .keys
                .iter()
                .filter(|key| *key != axis)
                .cloned(),
        );
    }
    Call {
        estimand: name.to_owned(),
        kind: "heterogeneity".into(),
        outcome: Some(set.outcome.clone()),
        label: Some(set.label.clone()),
        reporting_age: set.reporting_age,
        axis: Some(axis.clone()),
        columns,
        params: Some(params),
        runs: true,
        note: Some(format!(
            "the interaction of {} and {} on {axis}: the risk difference at the first minus \
             that at the second",
            contrast.low, contrast.high
        )),
        reads: None,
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
    let ages = if e.ages.is_empty() {
        &declared.reported_at
    } else {
        &e.ages
    };
    let named = |slice: &str| toml::Value::String(slice.replace("{outcome}", outcome));
    params.insert("ages".into(), values(ages));
    params.insert("states".into(), values(&states));
    params.extend(inference(spec, replicates));
    params.insert(
        "slice".into(),
        named(e.slice.as_deref().unwrap_or("{outcome}")),
    );
    if let Some(slice) = &e.time_in_state_slice {
        params.insert("time_in_state_slice".into(), named(slice));
    }
    params.insert("time_in_state".into(), toml::Value::Boolean(time_in_state));
    if time_in_state {
        params.insert("origin".into(), toml::Value::Float(spec.time.start));
    }
    if let Some(gaps) = declared.gaps {
        params.insert("gaps".into(), toml::Value::String(gaps.name().to_owned()));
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
        reads: None,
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
                reads: None,
            });
        }
    }
}

fn rank_sets(spec: &Spec, name: &str, e: &RankSets, calls: &mut Vec<Call>) {
    let standardised = !spec.comparison.design.is_matched();
    let Some(axis) = &e.by else {
        for outcome in &e.outcomes {
            for set in sets(spec, outcome, &spec.outcomes[outcome]) {
                calls.push(Call {
                    outcome: Some(set.outcome.clone()),
                    label: Some(set.label.clone()),
                    reporting_age: set.reporting_age,
                    ..not_run(
                        name,
                        "rank_sets".into(),
                        "the estimand names no column to rank in `by`".into(),
                    )
                });
            }
        }
        return;
    };
    let stratum = |params: &mut toml::Table, columns: &mut Vec<String>| {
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
    };
    for outcome in &e.outcomes {
        let declared = &spec.outcomes[outcome];
        if declared.kind == OutcomeKind::State {
            for (group, states) in &e.states {
                for &age in &e.ages {
                    let mut params = inference(spec, e.replicates);
                    params.insert("value".into(), toml::Value::String(group.clone()));
                    params.insert(
                        "slice".into(),
                        toml::Value::String(format!("rank_sets:{group}:{axis}:{age}")),
                    );
                    params.insert("axis".into(), toml::Value::String(axis.clone()));
                    let mut columns: Vec<String> = [group.as_str(), "weight", "exposed", "family"]
                        .into_iter()
                        .map(str::to_owned)
                        .chain([axis.clone()])
                        .collect();
                    stratum(&mut params, &mut columns);
                    calls.push(Call {
                        estimand: name.to_owned(),
                        kind: "prevalence_rank_sets".into(),
                        outcome: Some(outcome.clone()),
                        label: Some(format!("{group}_at_{age}")),
                        reporting_age: None,
                        axis: Some(axis.clone()),
                        columns,
                        params: Some(params),
                        runs: true,
                        note: Some(format!(
                            "one row per person; {group} is 1 where the person is at age {age} \
                             in one of {}, 0 where in another state, and null where not observed \
                             at that age",
                            states.join(", ")
                        )),
                        reads: None,
                    });
                }
            }
            continue;
        }
        for set in sets(spec, outcome, declared) {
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
            stratum(&mut params, &mut columns);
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
                reads: None,
            });
        }
    }
}

fn mean_difference(spec: &Spec, name: &str, e: &MeanDifference, calls: &mut Vec<Call>) {
    let columns = |values: &[String]| -> Vec<String> {
        values
            .iter()
            .cloned()
            .chain(["age", "weight", "exposed", "family"].map(str::to_owned))
            .collect()
    };
    let quantiles: Vec<f64> = e
        .statistics
        .iter()
        .filter_map(|statistic| statistic.probability())
        .collect();
    for outcome in &e.outcomes {
        let declared = &spec.outcomes[outcome];
        let ages: Vec<f64> = e.profile_ages.map_or_else(
            || {
                if e.ages.is_empty() {
                    declared.reported_at.clone()
                } else {
                    e.ages.clone()
                }
            },
            |range| {
                crate::spec::Grid {
                    from: range.from,
                    to: range.to,
                    step: 1.0,
                }
                .points()
            },
        );
        for measure in &declared.measures {
            let mut params = inference(spec, e.replicates);
            params.insert("values".into(), values(std::slice::from_ref(measure)));
            params.insert("ages".into(), values(&ages));
            params.insert("quantiles".into(), values(&quantiles));
            if e.cumulative {
                params.insert("cumulative".into(), toml::Value::Boolean(true));
            }
            params.insert(
                "slice".into(),
                toml::Value::String(
                    e.slice
                        .as_deref()
                        .unwrap_or("primary:{label}:all")
                        .replace("{label}", measure)
                        .replace("{outcome}", outcome),
                ),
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
                reads: None,
            });
        }
        if let Some(measure) = declared.measures.first().filter(|_| !e.margins.is_empty()) {
            calls.push(margins_call(spec, name, e, outcome, measure, None));
        }
    }
    for axis in &e.by {
        let mut planned = false;
        for outcome in &e.outcomes {
            let declared = &spec.outcomes[outcome];
            if let Some(measure) = declared.measures.first().filter(|_| !e.margins.is_empty()) {
                calls.push(margins_call(spec, name, e, outcome, measure, Some(axis)));
                planned = true;
            }
        }
        if !planned {
            calls.push(not_run(
                name,
                "mean_difference".into(),
                format!(
                    "the plan has the margins of a mean difference by axis, and this estimand \
                     names none, so there is no call on the levels of {axis}"
                ),
            ));
        }
    }
}

/// The call that splits the mean difference of a measure into the share with
/// any of it and the amount among those with some: on the whole frame, or
/// with an `axis` on the rows of each level, which the caller supplies one
/// frame per level for.
fn margins_call(
    spec: &Spec,
    name: &str,
    e: &MeanDifference,
    outcome: &str,
    measure: &str,
    axis: Option<&String>,
) -> Call {
    let declared = &spec.outcomes[outcome];
    let parts = [
        format!("{measure}_zero"),
        measure.to_owned(),
        format!("{measure}_positive"),
    ];
    let mut params = inference(spec, e.replicates);
    params.insert("values".into(), values(&parts));
    params.insert("ages".into(), values(&declared.reported_at));
    params.insert("margins".into(), toml::Value::String(measure.to_owned()));
    let slice = axis.map_or_else(
        || format!("primary:{measure}:all:margins"),
        |axis| format!("subgroup:{axis}:{measure}:margins"),
    );
    params.insert("slice".into(), toml::Value::String(slice));
    let rows = if axis.is_some() {
        "each level's rows, "
    } else {
        ""
    };
    Call {
        estimand: name.to_owned(),
        kind: "mean_difference".into(),
        outcome: Some(outcome.to_owned()),
        label: Some(format!("{measure}_margins")),
        reporting_age: None,
        axis: axis.cloned(),
        columns: parts
            .iter()
            .cloned()
            .chain(["age", "weight", "exposed", "family"].map(str::to_owned))
            .collect(),
        params: Some(params),
        runs: true,
        note: Some(format!(
            "{rows}the rows with the measure observed; {measure}_zero is 1 where the measure \
             is 0 or less and 0 elsewhere, and {measure}_positive is the measure where it \
             is above 0 and null elsewhere; the call splits the mean difference into \
             its extensive and intensive parts"
        )),
        reads: None,
    }
}

fn heterogeneity(spec: &Spec, name: &str, e: &Heterogeneity, calls: &mut Vec<Call>) {
    let standardised = !spec.comparison.design.is_matched() && !e.own_weights;
    let axis = &e.by;
    let slice = e.slice.as_deref().unwrap_or("heterogeneity:{label}:{axis}");
    for set in sets_of(spec, &e.of, &e.outcomes) {
        let mut params = toml::Table::new();
        params.insert("ages".into(), values(&set.ages));
        params.insert("cause".into(), toml::Value::Integer(1));
        params.extend(inference(spec, e.replicates));
        params.insert(
            "slice".into(),
            toml::Value::String(
                slice
                    .replace("{label}", &set.label)
                    .replace("{outcome}", &set.outcome)
                    .replace("{axis}", axis),
            ),
        );
        params.insert("axis".into(), toml::Value::String(axis.clone()));
        params.insert("low".into(), toml::Value::String(e.low.clone()));
        params.insert("high".into(), toml::Value::String(e.high.clone()));
        params.insert(
            "scales".into(),
            toml::Value::Array(
                e.scales
                    .iter()
                    .map(|scale| {
                        toml::Value::String(
                            match scale {
                                Scale::Difference => "difference",
                                Scale::Ratio => "ratio",
                            }
                            .into(),
                        )
                    })
                    .collect(),
            ),
        );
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
            kind: "heterogeneity".into(),
            outcome: Some(set.outcome),
            label: Some(set.label),
            reporting_age: set.reporting_age,
            axis: Some(axis.clone()),
            columns,
            params: Some(params),
            runs: true,
            note: None,
            reads: None,
        });
    }
}

fn equity(spec: &Spec, name: &str, e: &Equity, calls: &mut Vec<Call>) {
    let params = |axis: &String, ages: &[f64], slice: String| {
        let mut params = toml::Table::new();
        params.insert("ages".into(), values(ages));
        params.insert("cause".into(), toml::Value::Integer(1));
        params.extend(inference(spec, e.replicates));
        params.insert("slice".into(), toml::Value::String(slice));
        params.insert("axis".into(), toml::Value::String(axis.clone()));
        if let Some(reference) = e.reference.get(axis) {
            params.insert("reference".into(), toml::Value::String(reference.clone()));
        }
        params.insert("mix".into(), toml::Value::String(e.mix.clone()));
        params.insert(
            "min_level_exposed".into(),
            toml::Value::Integer(i64::from(e.min_level_exposed)),
        );
        params.insert(
            "min_group_exposed".into(),
            toml::Value::Integer(i64::from(e.min_group_exposed)),
        );
        params.insert("stratum".into(), values(&spec.comparison.keys));
        params
    };
    let columns = |axis: &String| {
        let mut columns: Vec<String> = ["time", "event", "exposed", "family"]
            .into_iter()
            .map(str::to_owned)
            .chain([axis.clone(), e.mix.clone()])
            .collect();
        columns.extend(
            spec.comparison
                .keys
                .iter()
                .filter(|key| *key != axis)
                .cloned(),
        );
        columns
    };
    let (kept, read_at): (&[String], &[f64]) = if e.reads_states() {
        (&[], &[])
    } else {
        (&e.outcomes, &e.ages)
    };
    for set in sets_of(spec, &e.of, kept) {
        let ages = if read_at.is_empty() {
            &set.ages
        } else {
            read_at
        };
        for axis in &e.by {
            calls.push(Call {
                estimand: name.to_owned(),
                kind: "equity".into(),
                outcome: Some(set.outcome.clone()),
                label: Some(set.label.clone()),
                reporting_age: set.reporting_age,
                axis: Some(axis.clone()),
                columns: columns(axis),
                params: Some(params(axis, ages, format!("equity:{}:{axis}", set.label))),
                runs: true,
                note: None,
                reads: None,
            });
        }
    }
    // Without states there is no group, and the loop gives no call.
    for outcome in &e.outcomes {
        for (group, states) in &e.states {
            for &age in &e.ages {
                for axis in &e.by {
                    calls.push(Call {
                        estimand: name.to_owned(),
                        kind: "equity".into(),
                        outcome: Some(outcome.clone()),
                        label: Some(format!("{group}_at_{age}")),
                        reporting_age: None,
                        axis: Some(axis.clone()),
                        columns: columns(axis),
                        params: Some(params(axis, &[age], format!("equity:{group}:{axis}"))),
                        runs: true,
                        note: Some(format!(
                            "one row per person observed at age {age}: time is {age}, event 1 \
                             where the person is in one of {} and 0 otherwise",
                            states.join(", ")
                        )),
                        reads: None,
                    });
                }
            }
        }
    }
}

/// One value an estimand reads at one age: the column holding it, which is
/// also its label in the slices, the outcome, the age its cohorts are
/// observed to, and what the column holds.
struct Value {
    label: String,
    outcome: String,
    reporting_age: Option<f64>,
    holds: String,
}

/// The values of `outcomes` at `age`: an event outcome by its name, each
/// group of `groups` of a state outcome by the group's name, each measure
/// of an amount outcome by the measure's name, those of `measures` only when
/// it names any, and after an amount outcome's measures each of
/// `indicators` of one of its measures by the indicator's name.
fn values_at(
    spec: &Spec,
    outcomes: &[String],
    groups: &BTreeMap<String, Vec<String>>,
    measures: &[String],
    indicators: &BTreeMap<String, Indicator>,
    age: f64,
) -> Vec<Value> {
    let observed_in_full = matches!(
        spec.time.reporting_sets,
        Some(ReportingSets::ObservedInFull)
    );
    let mut read = Vec::new();
    for name in outcomes {
        let outcome = &spec.outcomes[name];
        match outcome.kind {
            OutcomeKind::Event => read.push(Value {
                label: name.clone(),
                outcome: name.clone(),
                reporting_age: observed_in_full.then_some(age),
                holds: format!("1 where the event of {name} happened by {age} and 0 otherwise"),
            }),
            OutcomeKind::State => {
                for (group, states) in groups {
                    read.push(Value {
                        label: group.clone(),
                        outcome: name.clone(),
                        reporting_age: None,
                        holds: format!(
                            "for the people observed at {age}, 1 where the state of {name} \
                             is one of {} and 0 otherwise",
                            states.join(", ")
                        ),
                    });
                }
            }
            OutcomeKind::Amount => {
                let chosen: Vec<&String> = if measures.is_empty() {
                    outcome.measures.iter().collect()
                } else {
                    measures
                        .iter()
                        .filter(|m| outcome.measures.contains(m))
                        .collect()
                };
                for measure in chosen {
                    read.push(Value {
                        label: measure.clone(),
                        outcome: name.clone(),
                        reporting_age: None,
                        holds: format!(
                            "for the people observed at {age}, the {measure} of {name} at \
                             {age}, null where it is not recorded"
                        ),
                    });
                }
                for (label, indicator) in indicators {
                    if !outcome.measures.contains(&indicator.measure) {
                        continue;
                    }
                    read.push(Value {
                        label: label.clone(),
                        outcome: name.clone(),
                        reporting_age: None,
                        holds: format!(
                            "for the people observed at {age}, 1 where the {} of {name} at \
                             {age} is at most {}, 0 where it is above, null where it is not \
                             recorded",
                            indicator.measure, indicator.at_most
                        ),
                    });
                }
            }
        }
    }
    read
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|&s| s.to_owned()).collect()
}

fn markov_test(spec: &Spec, name: &str, e: &MarkovTest, calls: &mut Vec<Call>) {
    if e.transitions.is_empty() {
        calls.push(not_run(
            name,
            "markov_test".into(),
            "the test needs the transitions and landmarks of specification version 0.3".into(),
        ));
        return;
    }
    for outcome in &e.outcomes {
        let mut params = toml::Table::new();
        params.insert("states".into(), values(&spec.outcomes[outcome].states));
        params.insert(
            "transitions".into(),
            toml::Value::Array(
                e.transitions[outcome]
                    .iter()
                    .map(|pair| values(pair))
                    .collect(),
            ),
        );
        params.insert("landmarks".into(), values(&e.landmarks));
        params.insert(
            "replicates".into(),
            toml::Value::Integer(i64::from(e.replicates)),
        );
        params.insert("seed".into(), seed_value(spec.inference.root_seed));
        params.insert(
            "slice".into(),
            toml::Value::String(format!("markov_test|{outcome}")),
        );
        calls.push(Call {
            estimand: name.to_owned(),
            kind: "markov_test".into(),
            outcome: Some(outcome.clone()),
            label: Some(outcome.clone()),
            reporting_age: None,
            axis: None,
            columns: strings(&["id", "start", "stop", "from", "to", "exposed"]),
            params: Some(params),
            runs: true,
            note: Some(format!(
                "one row per stay of a person in a state of {outcome}: the ages (start, stop], \
                 the state, and the state entered at stop"
            )),
            reads: None,
        });
    }
}

fn kitagawa(spec: &Spec, name: &str, e: &Kitagawa, calls: &mut Vec<Call>) {
    let ages: Vec<f64> = e.age.into_iter().chain(e.ages.iter().copied()).collect();
    // Each split: the column of the levels, and what it holds.
    let splits: Vec<(&String, String)> = match (&e.mediator, e.mediator_age) {
        (Some(mediator), Some(age)) => vec![(
            mediator,
            format!("{mediator} holds the state of {mediator} at {age}"),
        )],
        _ => e
            .mediator_columns
            .iter()
            .map(|column| (column, format!("{column} is a column of the people")))
            .collect(),
    };
    if ages.is_empty() || splits.is_empty() {
        calls.push(not_run(
            name,
            "kitagawa".into(),
            "the decomposition needs the outcomes, ages and mediator of specification \
                 version 0.3"
                .into(),
        ));
        return;
    }
    let reweighted = if spec.comparison.design.is_matched() {
        "the matched-set weights are kept".to_owned()
    } else {
        format!(
            "the comparator weights are rebuilt over these rows, n_E(s) / n_C(s) in each \
             stratum of {}",
            spec.comparison.keys.join(", ")
        )
    };
    for &age in &ages {
        for value in values_at(
            spec,
            &e.outcomes,
            &e.states,
            &e.measures,
            &BTreeMap::new(),
            age,
        ) {
            for (by, holds) in &splits {
                let mut slice = format!("gap_decomposition|{}", value.label);
                if !e.mediator_columns.is_empty() {
                    slice = format!("{slice}|{by}");
                }
                if !e.ages.is_empty() {
                    slice = format!("{slice}|{age}");
                }
                let mut params = toml::Table::new();
                params.insert("value".into(), toml::Value::String(value.label.clone()));
                params.insert("by".into(), toml::Value::String((*by).clone()));
                params.extend(inference(spec, e.replicates));
                params.insert("slice".into(), toml::Value::String(slice));
                calls.push(Call {
                    estimand: name.to_owned(),
                    kind: "kitagawa".into(),
                    outcome: Some(value.outcome.clone()),
                    label: Some(value.label.clone()),
                    reporting_age: value
                        .reporting_age
                        .or_else(|| (!e.ages.is_empty()).then_some(age)),
                    axis: (!e.mediator_columns.is_empty()).then(|| (*by).clone()),
                    columns: vec![
                        value.label.clone(),
                        (*by).clone(),
                        "weight".into(),
                        "exposed".into(),
                        "family".into(),
                    ],
                    params: Some(params),
                    runs: true,
                    note: Some(format!(
                        "{} holds {}; {holds}; the rows are those with both, and {reweighted}",
                        value.label, value.holds
                    )),
                    reads: None,
                });
            }
        }
    }
}

fn within_family(spec: &Spec, name: &str, e: &WithinFamily, calls: &mut Vec<Call>) {
    if e.outcomes.is_empty() {
        calls.push(not_run(
            name,
            "within_family".into(),
            "the model needs the outcomes, ages and specifications of specification \
                 version 0.3"
                .into(),
        ));
        return;
    }
    for &age in &e.ages {
        for value in values_at(
            spec,
            &e.outcomes,
            &e.states,
            &e.measures,
            &e.indicators,
            age,
        ) {
            for model in &e.specifications {
                if !model.values.is_empty()
                    && !model
                        .values
                        .get(&value.label)
                        .is_some_and(|ages| ages.contains(&age))
                {
                    continue;
                }
                let terms: Vec<String> = std::iter::once("exposed".to_owned())
                    .chain(model.terms.iter().cloned())
                    .collect();
                let mut params = toml::Table::new();
                params.insert("value".into(), toml::Value::String(value.label.clone()));
                params.insert("terms".into(), values(&terms));
                params.insert("pooled".into(), toml::Value::Boolean(model.pooled));
                params.extend(inference(spec, e.replicates));
                params.insert(
                    "slice".into(),
                    toml::Value::String(format!(
                        "sibling_lpm:{}:{}:{age}",
                        model.name, value.label
                    )),
                );
                let mut columns = vec![value.label.clone()];
                columns.extend(terms.iter().cloned());
                columns.extend(strings(&["weight", "family"]));
                calls.push(Call {
                    estimand: name.to_owned(),
                    kind: "within_family".into(),
                    outcome: Some(value.outcome.clone()),
                    label: Some(format!("{}:{}:{age}", model.name, value.label)),
                    reporting_age: value.reporting_age,
                    axis: None,
                    columns,
                    params: Some(params),
                    runs: true,
                    note: Some(format!(
                        "{} holds {}; {}the rows in the order of the people",
                        value.label,
                        value.holds,
                        model
                            .sample
                            .as_ref()
                            .map_or_else(String::new, |sample| format!(
                                "the caller keeps the rows where {sample} is true; "
                            ))
                    )),
                    reads: None,
                });
            }
        }
    }
}

fn negative_control(spec: &Spec, name: &str, e: &NegativeControl, calls: &mut Vec<Call>) {
    let Some(by) = &e.by else {
        calls.push(not_run(
            name,
            "negative_control".into(),
            "the comparison needs the values, levels and pools of specification version \
                 0.3"
            .into(),
        ));
        return;
    };
    let pools: Vec<toml::Value> = e
        .pools
        .iter()
        .map(|(pool, levels)| {
            let mut table = toml::Table::new();
            table.insert("name".into(), toml::Value::String(pool.clone()));
            table.insert("levels".into(), values(levels));
            toml::Value::Table(table)
        })
        .collect();
    let contrasts: Vec<toml::Value> = e
        .contrasts
        .iter()
        .map(|(contrast, [first, second])| {
            let mut table = toml::Table::new();
            table.insert("name".into(), toml::Value::String(contrast.clone()));
            table.insert("first".into(), toml::Value::String(first.clone()));
            table.insert("second".into(), toml::Value::String(second.clone()));
            toml::Value::Table(table)
        })
        .collect();
    let to = e
        .birth_years
        .to
        .map_or_else(String::new, |to| format!(" to {to}"));
    for value in &e.values {
        let mut params = toml::Table::new();
        params.insert("value".into(), toml::Value::String(value.clone()));
        params.insert("by".into(), toml::Value::String(by.clone()));
        params.insert("stratum".into(), values(&spec.comparison.keys));
        params.insert("pools".into(), toml::Value::Array(pools.clone()));
        params.insert("contrasts".into(), toml::Value::Array(contrasts.clone()));
        params.extend(inference(spec, e.replicates));
        params.insert(
            "slice".into(),
            toml::Value::String(format!("negative_control:{value}")),
        );
        let mut columns = vec![value.clone(), by.clone(), "exposed".into(), "family".into()];
        columns.extend(
            spec.comparison
                .keys
                .iter()
                .filter(|key| *key != by)
                .cloned(),
        );
        calls.push(Call {
            estimand: name.to_owned(),
            kind: "negative_control".into(),
            outcome: None,
            label: Some(value.clone()),
            reporting_age: None,
            axis: Some(by.clone()),
            columns,
            params: Some(params),
            runs: true,
            note: Some(format!(
                "the people born from {}{to}, exposed when first diagnosed at ages {} to {}; \
                 {value} is derived from the measure; the caller adds `shares`, the share of \
                 each level of {by} in the reference mix; the same call and slice serve every \
                 frame of people the comparison is made on",
                e.birth_years.from, e.exposure_ages.from, e.exposure_ages.to
            )),
            reads: None,
        });
    }
}

fn sequence_typology(spec: &Spec, name: &str, e: &SequenceTypology, calls: &mut Vec<Call>) {
    let distance_name = |d: Distance| {
        serde_json::to_value(d)
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default()
    };
    let label = e.outcomes.join("+");
    let window = e
        .sensitivity_window_end
        .filter(|&end| e.ages.from < end && end < e.ages.to);
    let mut params = toml::Table::new();
    params.insert("k".into(), toml::Value::Integer(i64::from(e.k)));
    params.insert(
        "distance".into(),
        toml::Value::String(distance_name(e.distance)),
    );
    params.extend(inference(spec, None));
    params.insert(
        "slice".into(),
        toml::Value::String("trajectory_types".into()),
    );
    params.insert(
        "stability_replicates".into(),
        toml::Value::Integer(i64::from(e.stability_replicates)),
    );
    if e.null_replicates > 0 {
        params.insert(
            "null_replicates".into(),
            toml::Value::Integer(i64::from(e.null_replicates)),
        );
    }
    if let Some(other) = e.sensitivity_distance.filter(|&d| d != e.distance) {
        params.insert(
            "sensitivity_distance".into(),
            toml::Value::String(distance_name(other)),
        );
    }
    if window.is_some() {
        params.insert("assignments".into(), toml::Value::Boolean(true));
    }
    let people = |to: f64| {
        format!(
            "one row per person observed at every age from {} to {to}; sequence holds one \
             character per age, a code of the joint state of {}",
            e.ages.from,
            e.outcomes.join(" and ")
        )
    };
    calls.push(Call {
        estimand: name.to_owned(),
        kind: "sequence_typology".into(),
        outcome: None,
        label: Some(label.clone()),
        reporting_age: None,
        axis: None,
        columns: strings(&["sequence", "weight", "exposed", "family"]),
        params: Some(params),
        runs: true,
        note: Some(people(e.ages.to)),
        reads: None,
    });
    if let Some(end) = window {
        let mut params = toml::Table::new();
        params.insert("k".into(), toml::Value::Integer(i64::from(e.k)));
        params.insert(
            "distance".into(),
            toml::Value::String(distance_name(e.distance)),
        );
        params.extend(inference(spec, None));
        params.insert(
            "slice".into(),
            toml::Value::String("typology_window_comparison".into()),
        );
        calls.push(Call {
            estimand: name.to_owned(),
            kind: "sequence_typology".into(),
            outcome: None,
            label: Some(label),
            reporting_age: None,
            axis: None,
            columns: strings(&["sequence", "weight", "exposed", "family", "reference"]),
            params: Some(params),
            runs: true,
            note: Some(format!(
                "{}; reference holds the person's type in the call sliced trajectory_types, \
                 from its assignment rows, and is null for a person that call does not type",
                people(end)
            )),
            reads: Some("trajectory_types".into()),
        });
    }
}

fn e_value(spec: &Spec, name: &str, e: &Of, calls: &mut Vec<Call>) {
    for set in sets_of(spec, &e.of, &[]) {
        let mut params = toml::Table::new();
        params.insert("ages".into(), values(&set.ages));
        calls.push(Call {
            estimand: name.to_owned(),
            kind: "e_value".into(),
            outcome: Some(set.outcome),
            label: Some(set.label.clone()),
            reporting_age: set.reporting_age,
            axis: None,
            columns: [
                "age",
                "ratio",
                "ratio_lower",
                "ratio_upper",
                "exposed",
                "comparator",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            params: Some(params),
            runs: true,
            note: Some(format!(
                "the frame is the result of the risk_ratio call of estimand {} with slice \
                 bands:{}",
                e.of, set.label
            )),
            reads: Some(format!("bands:{}", set.label)),
        });
    }
}

fn school_absence(spec: &Spec, name: &str, e: &SchoolAbsence, calls: &mut Vec<Call>) {
    let standardised = !spec.comparison.design.is_matched();
    let (first, last) = (
        e.grades.iter().min().copied().unwrap_or_default(),
        e.grades.iter().max().copied().unwrap_or_default(),
    );
    let grades = format!("grades_{first}_{last}");
    let mut measures: Vec<String> = ["absent_share", "sick_share", "illegal_share"]
        .map(str::to_owned)
        .to_vec();
    for kind in ["absent", "sick"] {
        for cut in &e.thresholds_percent {
            measures.push(format!("{kind}_ge_{cut}"));
        }
    }
    let call = |values_of: &[String],
                by: Option<&str>,
                stratum: bool,
                slice: String,
                label: String,
                note: String| {
        let mut params = inference(spec, e.replicates);
        params.insert("values".into(), values(values_of));
        params.insert("slice".into(), toml::Value::String(slice));
        let mut columns: Vec<String> = values_of
            .iter()
            .cloned()
            .chain(["weight", "exposed", "family"].map(str::to_owned))
            .collect();
        if let Some(axis) = by {
            params.insert("by".into(), values(&[axis.to_owned()]));
            params.insert("overall".into(), toml::Value::Boolean(false));
            columns.push(axis.to_owned());
            if stratum {
                params.insert("stratum".into(), values(&spec.comparison.keys));
                columns.extend(
                    spec.comparison
                        .keys
                        .iter()
                        .filter(|key| *key != axis)
                        .cloned(),
                );
            }
        }
        Call {
            estimand: name.to_owned(),
            kind: "mean_difference".into(),
            outcome: None,
            label: Some(label),
            reporting_age: None,
            axis: by.map(str::to_owned),
            columns,
            params: Some(params),
            runs: true,
            note: Some(note),
            reads: None,
        }
    };
    let contrasts = format!(
        "one row per person of the cohorts the absence register covers in grades {first} to \
         {last}, with at least {} days in school over them; absent_share, sick_share and \
         illegal_share are those days over the days in school, and <kind>_ge_<cut> is 1 where \
         the share is at least cut percent and 0 otherwise",
        e.min_active_days
    );
    calls.push(call(
        &measures,
        None,
        false,
        format!("absence:{grades}:overall"),
        grades.clone(),
        contrasts.clone(),
    ));
    for axis in &e.by {
        calls.push(call(
            &measures,
            Some(axis),
            standardised,
            format!("absence:{grades}:{axis}"),
            grades.clone(),
            contrasts.clone(),
        ));
    }
    let completed = vec!["completed".to_owned()];
    let mut ages = e.completion_ages.clone();
    ages.sort_by(f64::total_cmp);
    // The samples of the completion contrasts: every person of the cohorts,
    // and those with absence recorded in the last grade, whose absence and
    // mark bands are compared.
    let recorded = format!("with_grade_{last}_absence");
    let samples = ["eligible_cohorts", recorded.as_str()];
    let bands = [format!("absence_band_{last}"), format!("mark_band_{last}")];
    for age in ages {
        for sample in samples {
            calls.push(call(
                &completed,
                None,
                false,
                format!("absence:{sample}:{age}:overall"),
                format!("{sample}:{age}"),
                format!(
                    "one row per person of the sample {sample} among the entry cohorts \
                     followed to {age}; completed is 1 where upper secondary education was \
                     completed by {age} and 0 otherwise"
                ),
            ));
        }
        let sample = &recorded;
        for band in &bands {
            calls.push(call(
                &completed,
                Some(band),
                false,
                format!("absence:{sample}:{age}:{band}"),
                format!("{sample}:{age}"),
                format!(
                    "the frame of the completion contrast of {sample} at {age}, with the rows \
                     whose {band} is null left out and the clusters coded again from 0"
                ),
            ));
        }
    }
    calls.push(not_run(
        name,
        "school_absence".into(),
        "the plan does not yet derive the decomposition of the completion gap over the \
         absence and mark bands"
            .into(),
    ));
}

fn concordance(spec: &Spec, name: &str, e: &Concordance, calls: &mut Vec<Call>) {
    let call = |seed: u64, draws: bool, label: Option<&str>, note: String| {
        let mut params = inference(spec, Some(e.replicates));
        params.insert("seed".into(), seed_value(seed));
        params.insert("slice".into(), toml::Value::String("concordance".into()));
        let mut columns: Vec<String> = vec!["reference".into(), "family".into()];
        if let Some(by) = &e.by {
            params.insert("by".into(), toml::Value::String(by.clone()));
            columns.push(by.clone());
        }
        if draws {
            params.insert("draws".into(), toml::Value::Boolean(true));
        }
        if let Some(adequacy) = e.adequacy {
            params.insert(
                "min_sensitivity".into(),
                toml::Value::Float(adequacy.sensitivity),
            );
            params.insert("min_kappa".into(), toml::Value::Float(adequacy.kappa));
        }
        Call {
            estimand: name.to_owned(),
            kind: "concordance".into(),
            outcome: None,
            label: label.map(str::to_owned),
            reporting_age: None,
            axis: e.by.clone(),
            columns,
            params: Some(params),
            runs: true,
            reads: None,
            note: Some(note),
        }
    };
    let root = spec.inference.root_seed;
    calls.push(call(
        root,
        e.draws,
        None,
        "the caller adds `classifications`, the columns of the classifications it compares \
         with the reference, and keeps the people born in `birth_years`"
            .into(),
    ));
    if let Some(definition) = &e.definition {
        let mut second = call(
            slice_seed(root, DEFINITION_SLICE, 0),
            definition.draws,
            Some("definition"),
            format!(
                "the classifications by the other definitions, {}, against the same reference, \
                 in the people born in `birth_years`{}; the root seed is that of the slice \
                 {DEFINITION_SLICE}",
                definition.classifications.join(", "),
                definition
                    .restrict
                    .as_ref()
                    .map_or_else(String::new, |column| format!(" for whom {column} is true")),
            ),
        );
        if let Some(params) = &mut second.params {
            params.insert(
                "classifications".into(),
                values(&definition.classifications),
            );
        }
        second
            .columns
            .extend(definition.classifications.iter().cloned());
        calls.push(second);
    }
}

/// The slice whose seed is the root seed of a concordance's comparison of
/// definitions.
const DEFINITION_SLICE: &str = "definition_comparison";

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
