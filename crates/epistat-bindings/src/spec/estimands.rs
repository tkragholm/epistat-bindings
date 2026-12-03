//! `[estimands.<name>]`: one coarse call each, named by `kind`, with that
//! call's parameters and no others.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::outcomes::{Outcome, OutcomeKind, kind_name};
use super::schema::{AgeRange, Time, YearRange};
use super::{at, typed};
use crate::error::{Error, Result};

/// One estimand.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Estimand {
    RiskDifference(RiskDifference),
    StateOccupation(StateOccupation),
    MeanDifference(MeanDifference),
    WithinFamily(Of),
    RankSets(RankSets),
    Kitagawa(Of),
    EValue(Of),
    SequenceTypology(SequenceTypology),
    MarkovTest(MarkovTest),
    Concordance(Concordance),
    NegativeControl(NegativeControl),
    SchoolAbsence(SchoolAbsence),
    WeightsRecomputed(WeightsRecomputed),
    Heterogeneity(Heterogeneity),
    Equity(Equity),
}

/// The risk difference in cumulative incidence, on each scale asked for.
/// Either `outcomes`, or `of` with the estimand it refines by subgroups.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RiskDifference {
    pub estimator: Option<CumulativeIncidenceEstimator>,
    #[serde(default)]
    pub outcomes: Vec<String>,
    pub of: Option<String>,
    #[serde(default)]
    pub scales: Vec<Scale>,
    #[serde(default)]
    pub by: Vec<String>,
    #[serde(default)]
    pub interaction: bool,
    pub replicates: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CumulativeIncidenceEstimator {
    AalenJohansen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    Difference,
    Ratio,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StateOccupation {
    pub estimator: Option<StateOccupationEstimator>,
    pub outcomes: Vec<String>,
    #[serde(default)]
    pub absorbing: Vec<Absorbing>,
    #[serde(default)]
    pub also: Vec<AlsoReport>,
    #[serde(default)]
    pub by: Vec<String>,
    pub replicates: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateOccupationEstimator {
    AalenJohansenMultistate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Absorbing {
    Death,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AlsoReport {
    TimeInState,
}

/// Differences between the arms in the mean and quantiles of an amount.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MeanDifference {
    pub outcomes: Vec<String>,
    #[serde(default)]
    pub margins: Vec<Margin>,
    #[serde(default)]
    pub by: Vec<String>,
    pub replicates: Option<u32>,
    /// The statistics compared at each age, from version 0.2. Without it the
    /// mean and the three quartiles.
    #[serde(default = "every_statistic")]
    pub statistics: Vec<Statistic>,
    /// The ages of the profile, every whole year from `from` to `to`, from
    /// version 0.2. Without it the outcome's `reported_at`.
    pub profile_ages: Option<AgeRange>,
    /// Whether the mean differences are also summed over the profile's ages,
    /// from version 0.2.
    #[serde(default)]
    pub cumulative: bool,
}

fn every_statistic() -> Vec<Statistic> {
    vec![
        Statistic::Mean,
        Statistic::Q25,
        Statistic::Median,
        Statistic::Q75,
    ]
}

/// A statistic of an amount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Statistic {
    Mean,
    Q25,
    Median,
    Q75,
}

impl Statistic {
    /// The probability of a quantile, `None` for the mean.
    #[must_use]
    pub const fn probability(self) -> Option<f64> {
        match self {
            Self::Mean => None,
            Self::Q25 => Some(0.25),
            Self::Median => Some(0.5),
            Self::Q75 => Some(0.75),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Margin {
    /// The share with any wage income.
    AnyWage,
    /// The mean wage among those with any.
    WageIfAny,
}

/// An estimand that refines another: `of` names it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Of {
    pub of: String,
}

/// Joint confidence sets for the ranks of the levels of `by`. An event
/// outcome is ranked by its risk difference at each reporting age; a state
/// outcome, from version 0.2, by the difference in the share of people in
/// each group of `states` at each of `ages`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RankSets {
    pub outcomes: Vec<String>,
    /// The column whose levels are ranked; required from version 0.2.
    pub by: Option<String>,
    pub replicates: Option<u32>,
    /// Named groups of a state outcome's states, each ranked by the share of
    /// people in any of its states.
    #[serde(default)]
    pub states: BTreeMap<String, Vec<String>>,
    /// The ages at which the groups of `states` are ranked.
    #[serde(default)]
    pub ages: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceTypology {
    pub outcomes: Vec<String>,
    pub ages: AgeRange,
    pub k: u32,
    pub distance: Distance,
    pub sensitivity_distance: Option<Distance>,
    pub sensitivity_window_end: Option<f64>,
    pub null_replicates: u32,
    pub stability_replicates: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Distance {
    Hamming,
    /// Dynamic Hamming.
    Dhd,
    /// Optimal matching.
    Om,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MarkovTest {
    pub outcomes: Vec<String>,
    pub replicates: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Concordance {
    pub birth_years: YearRange,
    pub replicates: u32,
    /// The column whose groups are also compared one by one.
    pub by: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NegativeControl {
    pub exposure_ages: AgeRange,
    pub birth_years: YearRange,
    pub measure: NegativeControlMeasure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NegativeControlMeasure {
    NinthGradeMarks,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SchoolAbsence {
    /// The subgroup axes the contrasts are also made by, from version 0.2.
    #[serde(default)]
    pub by: Vec<String>,
    pub grades: Vec<u8>,
    pub coverage_percent: f64,
    pub min_active_days: u32,
    pub require_all_grades: bool,
    pub thresholds_percent: Vec<f64>,
    pub band_cuts_percent: Vec<f64>,
    pub mark_cuts: Vec<f64>,
    pub completion_ages: Vec<f64>,
    /// Bootstrap replicates of the contrasts, from version 0.2; those of
    /// `[inference]` when absent.
    pub replicates: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WeightsRecomputed {
    pub outcomes: Vec<String>,
    pub replicates: u32,
}

/// The exposure effect at a low and a high level of one axis, compared on
/// each scale: the difference of the levels' risk differences and the ratio
/// of their risk ratios. From version 0.2.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Heterogeneity {
    /// The risk difference over outcomes this one refines.
    pub of: String,
    /// The outcomes of `of` compared; all of them when absent.
    #[serde(default)]
    pub outcomes: Vec<String>,
    /// The axis, a column of the frame.
    pub by: String,
    /// The level whose effect comes first in each comparison.
    pub low: String,
    /// The level it is compared with.
    pub high: String,
    pub scales: Vec<Scale>,
    pub replicates: Option<u32>,
}

/// The exposure effect at each level of each axis, at the level's own mix
/// of `mix` and at a reference level's, with the gap to the reference split
/// into a case-mix part and a part within the groups of `mix`. From version
/// 0.2.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Equity {
    /// The risk difference over outcomes this one refines.
    pub of: String,
    /// The axes, columns of the frame.
    pub by: Vec<String>,
    /// The reference level of an axis. An axis not named takes the first
    /// level with exposed people, in sorted order.
    #[serde(default)]
    pub reference: BTreeMap<String, String>,
    /// The column whose mix of groups the levels are standardised over.
    pub mix: String,
    /// The fewest exposed, and as many comparators, a level has to be
    /// standardised.
    pub min_level_exposed: u32,
    /// The fewest exposed a group of `mix` has in every standardised level to
    /// be kept; the others are pooled.
    pub min_group_exposed: u32,
    /// State outcomes whose groups of `states` are compared at `ages`, as the
    /// share of people in any of a group's states.
    #[serde(default)]
    pub outcomes: Vec<String>,
    #[serde(default)]
    pub states: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub ages: Vec<f64>,
    pub replicates: Option<u32>,
}

impl Estimand {
    /// The outcomes the estimand reads itself, with the kind each must have.
    fn outcomes(&self) -> Option<(&[String], OutcomeKind)> {
        match self {
            Self::RiskDifference(e) if e.of.is_some() => None,
            Self::RiskDifference(e) => Some((&e.outcomes, OutcomeKind::Event)),
            Self::WeightsRecomputed(e) => Some((&e.outcomes, OutcomeKind::Event)),
            Self::StateOccupation(e) => Some((&e.outcomes, OutcomeKind::State)),
            Self::SequenceTypology(e) => Some((&e.outcomes, OutcomeKind::State)),
            Self::MarkovTest(e) => Some((&e.outcomes, OutcomeKind::State)),
            Self::MeanDifference(e) => Some((&e.outcomes, OutcomeKind::Amount)),
            Self::Equity(e) if !e.outcomes.is_empty() => Some((&e.outcomes, OutcomeKind::State)),
            Self::RankSets(_)
            | Self::Heterogeneity(_)
            | Self::Equity(_)
            | Self::WithinFamily(_)
            | Self::Kitagawa(_)
            | Self::EValue(_)
            | Self::Concordance(_)
            | Self::NegativeControl(_)
            | Self::SchoolAbsence(_) => None,
        }
    }

    /// The estimand this one refines.
    fn of(&self) -> Option<&str> {
        match self {
            Self::RiskDifference(e) => e.of.as_deref(),
            Self::WithinFamily(e) | Self::Kitagawa(e) | Self::EValue(e) => Some(&e.of),
            Self::Heterogeneity(e) => Some(&e.of),
            Self::Equity(e) => Some(&e.of),
            _ => None,
        }
    }

    /// Whether the estimand is a risk difference over outcomes, which is what
    /// every `of` in v0 refines.
    fn is_risk_difference_of_outcomes(&self) -> bool {
        matches!(self, Self::RiskDifference(e) if e.of.is_none())
    }
}

/// Reads one estimand table, at `path`.
pub(super) fn read(mut table: toml::Table, path: &str) -> Result<Estimand> {
    let Some(kind) = table.remove("kind") else {
        return Err(Error::spec(&at(path, "kind"), "missing; it names the call"));
    };
    let Some(kind) = kind.as_str().map(str::to_owned) else {
        return Err(Error::spec(&at(path, "kind"), "expected a string"));
    };
    let value = toml::Value::Table(table);
    let estimand = match kind.as_str() {
        "risk_difference" => Estimand::RiskDifference(typed(value, path)?),
        "state_occupation" => Estimand::StateOccupation(typed(value, path)?),
        "mean_difference" => Estimand::MeanDifference(typed(value, path)?),
        "within_family" => Estimand::WithinFamily(typed(value, path)?),
        "rank_sets" => Estimand::RankSets(typed(value, path)?),
        "kitagawa" => Estimand::Kitagawa(typed(value, path)?),
        "e_value" => Estimand::EValue(typed(value, path)?),
        "sequence_typology" => Estimand::SequenceTypology(typed(value, path)?),
        "markov_test" => Estimand::MarkovTest(typed(value, path)?),
        "concordance" => Estimand::Concordance(typed(value, path)?),
        "negative_control" => Estimand::NegativeControl(typed(value, path)?),
        "school_absence" => Estimand::SchoolAbsence(typed(value, path)?),
        "weights_recomputed" => Estimand::WeightsRecomputed(typed(value, path)?),
        "heterogeneity" => Estimand::Heterogeneity(typed(value, path)?),
        "equity" => Estimand::Equity(typed(value, path)?),
        "event_study_did" | "cost_model" => {
            return Err(Error::unsupported(format!(
                "{}: kind {kind} is named by specification v0, but its parameters are not \
                 specified yet",
                at(path, "kind")
            )));
        }
        other => {
            return Err(Error::spec(
                &at(path, "kind"),
                format!("unknown kind \"{other}\""),
            ));
        }
    };
    Ok(estimand)
}

/// Checks the estimands against the outcomes and each other.
pub(super) fn check(
    estimands: &BTreeMap<String, Estimand>,
    outcomes: &BTreeMap<String, Outcome>,
    time: &Time,
) -> Result<()> {
    for (name, estimand) in estimands {
        let path = format!("estimands.{name}");
        if let Some((names, kind)) = estimand.outcomes() {
            check_outcomes(&path, names, kind, outcomes)?;
        }
        if let Some(of) = estimand.of() {
            match estimands.get(of) {
                None => {
                    return Err(Error::spec(
                        &at(&path, "of"),
                        format!("there is no estimand \"{of}\""),
                    ));
                }
                Some(target) if !target.is_risk_difference_of_outcomes() => {
                    return Err(Error::spec(
                        &at(&path, "of"),
                        format!("\"{of}\" is not a risk difference over outcomes"),
                    ));
                }
                Some(_) => {}
            }
        }
        match estimand {
            Estimand::RiskDifference(e) => {
                if e.outcomes.is_empty() == e.of.is_none() {
                    return Err(Error::spec(
                        &path,
                        "a risk difference names either its outcomes or the estimand it refines \
                         (of), and not both",
                    ));
                }
            }
            Estimand::SequenceTypology(e) => {
                check_ages(&at(&path, "ages"), e.ages)?;
                if let Some(end) = e.sensitivity_window_end
                    && !(e.ages.from..=e.ages.to).contains(&end)
                {
                    return Err(Error::spec(
                        &at(&path, "sensitivity_window_end"),
                        format!("{end} is outside ages {} to {}", e.ages.from, e.ages.to),
                    ));
                }
                if e.sensitivity_distance == Some(e.distance) {
                    return Err(Error::spec(
                        &at(&path, "sensitivity_distance"),
                        "the sensitivity distance is the primary distance",
                    ));
                }
                if e.k < 2 {
                    return Err(Error::spec(
                        &at(&path, "k"),
                        "a typology has two types or more",
                    ));
                }
            }
            Estimand::NegativeControl(e) => {
                check_ages(&at(&path, "exposure_ages"), e.exposure_ages)?;
                check_years(&at(&path, "birth_years"), e.birth_years)?;
            }
            Estimand::Concordance(e) => check_years(&at(&path, "birth_years"), e.birth_years)?,
            Estimand::MeanDifference(e) => check_mean_difference(&path, e, time)?,
            Estimand::RankSets(e) => {
                if let Some(by) = &e.by {
                    check_axis(&at(&path, "by"), by)?;
                }
                check_ranked(&path, e, outcomes)?;
                check_groups(&path, &e.outcomes, &e.states, &e.ages, outcomes, time)?;
            }
            Estimand::Heterogeneity(e) => check_heterogeneity(&path, e, estimands)?,
            Estimand::EValue(e) => {
                if let Some(Estimand::RiskDifference(target)) = estimands.get(&e.of)
                    && !target.scales.contains(&Scale::Ratio)
                {
                    return Err(Error::spec(
                        &at(&path, "of"),
                        format!(
                            "an E-value reads the ratio scale, and \"{}\" does not have it in \
                             scales",
                            e.of
                        ),
                    ));
                }
            }
            Estimand::Equity(e) => check_equity(&path, e, outcomes, time)?,
            Estimand::SchoolAbsence(e) => {
                check_distinct(&at(&path, "by"), &e.by)?;
                check_percent(&at(&path, "coverage_percent"), &[e.coverage_percent])?;
                check_percent(&at(&path, "thresholds_percent"), &e.thresholds_percent)?;
                check_percent(&at(&path, "band_cuts_percent"), &e.band_cuts_percent)?;
                check_increasing(&at(&path, "band_cuts_percent"), &e.band_cuts_percent)?;
                check_increasing(&at(&path, "mark_cuts"), &e.mark_cuts)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_mean_difference(path: &str, e: &MeanDifference, time: &Time) -> Result<()> {
    let key = at(path, "statistics");
    if !e.statistics.contains(&Statistic::Mean) {
        return Err(Error::spec(
            &key,
            "the call always compares the mean, so statistics names it",
        ));
    }
    for (i, statistic) in e.statistics.iter().enumerate() {
        if e.statistics[..i].contains(statistic) {
            return Err(Error::spec(
                &format!("{key}[{i}]"),
                format!("{} is named twice", serde_json::json!(statistic)),
            ));
        }
    }
    if let Some(ages) = e.profile_ages {
        let key = at(path, "profile_ages");
        check_ages(&key, ages)?;
        if (ages.to - ages.from).fract() != 0.0 {
            return Err(Error::spec(
                &key,
                format!(
                    "{} to {} is not a whole number of years",
                    ages.from, ages.to
                ),
            ));
        }
        check_on_axis(&key, &[ages.from, ages.to], time)?;
    }
    Ok(())
}

/// Checks the outcomes of a rank set: each an enabled event or state
/// outcome, and one state outcome at most, whose groups name the slices.
fn check_ranked(path: &str, e: &RankSets, outcomes: &BTreeMap<String, Outcome>) -> Result<()> {
    let key = at(path, "outcomes");
    if e.outcomes.is_empty() {
        return Err(Error::spec(&key, "names no outcome"));
    }
    let mut states = 0;
    for (i, name) in e.outcomes.iter().enumerate() {
        let here = format!("{key}[{i}]");
        let Some(outcome) = outcomes.get(name) else {
            return Err(Error::spec(
                &here,
                format!("there is no outcome \"{name}\""),
            ));
        };
        match outcome.kind {
            OutcomeKind::Event => {}
            OutcomeKind::State => states += 1,
            OutcomeKind::Amount => {
                return Err(Error::spec(
                    &here,
                    format!(
                        "\"{name}\" is an amount outcome, and a rank set reads event and \
                         state outcomes"
                    ),
                ));
            }
        }
        if !outcome.enabled {
            return Err(Error::spec(&here, format!("\"{name}\" is not enabled")));
        }
        if states > 1 {
            return Err(Error::spec(
                &here,
                "the groups of states name the slices, so one rank set reads one state outcome \
                 at most",
            ));
        }
    }
    Ok(())
}

/// Checks the groups of states of the state outcomes among `names`, and the
/// ages they are read at: both present when a state outcome is, and absent
/// otherwise.
fn check_groups(
    path: &str,
    names: &[String],
    groups: &BTreeMap<String, Vec<String>>,
    ages: &[f64],
    outcomes: &BTreeMap<String, Outcome>,
    time: &Time,
) -> Result<()> {
    let state_outcomes: Vec<&String> = names
        .iter()
        .filter(|name| {
            outcomes
                .get(*name)
                .is_some_and(|o| o.kind == OutcomeKind::State)
        })
        .collect();
    if state_outcomes.is_empty() {
        if !groups.is_empty() {
            return Err(Error::spec(
                &at(path, "states"),
                "names groups of states, and the estimand reads no state outcome",
            ));
        }
        if !ages.is_empty() {
            return Err(Error::spec(
                &at(path, "ages"),
                "names ages for groups of states, and the estimand reads no state outcome",
            ));
        }
        return Ok(());
    }
    if groups.is_empty() {
        return Err(Error::spec(
            &at(path, "states"),
            "a state outcome is read by groups of its states, and none is named",
        ));
    }
    if ages.is_empty() {
        return Err(Error::spec(
            &at(path, "ages"),
            "a state outcome is read at ages, and none is named",
        ));
    }
    for (group, members) in groups {
        let here = format!("{path}.states.{group}");
        if members.is_empty() {
            return Err(Error::spec(&here, "names no state"));
        }
        for (i, state) in members.iter().enumerate() {
            if members[..i].contains(state) {
                return Err(Error::spec(
                    &format!("{here}[{i}]"),
                    format!("\"{state}\" is named twice"),
                ));
            }
            for name in &state_outcomes {
                if !outcomes[*name].states.contains(state) {
                    return Err(Error::spec(
                        &format!("{here}[{i}]"),
                        format!("\"{state}\" is not a state of outcome \"{name}\""),
                    ));
                }
            }
        }
    }
    let key = at(path, "ages");
    check_on_axis(&key, ages, time)?;
    for (i, age) in ages.iter().enumerate() {
        if ages[..i].contains(age) {
            return Err(Error::spec(
                &format!("{key}[{i}]"),
                format!("{age} is named twice"),
            ));
        }
    }
    Ok(())
}

fn check_heterogeneity(
    path: &str,
    e: &Heterogeneity,
    estimands: &BTreeMap<String, Estimand>,
) -> Result<()> {
    check_axis(&at(path, "by"), &e.by)?;
    if e.low == e.high {
        return Err(Error::spec(
            &at(path, "high"),
            format!("\"{}\" is also the low level", e.high),
        ));
    }
    if e.scales.is_empty() {
        return Err(Error::spec(&at(path, "scales"), "names no scale"));
    }
    check_distinct(&at(path, "scales"), &e.scales)?;
    if let Some(Estimand::RiskDifference(target)) = estimands.get(&e.of) {
        for (i, outcome) in e.outcomes.iter().enumerate() {
            if !target.outcomes.contains(outcome) {
                return Err(Error::spec(
                    &format!("{path}.outcomes[{i}]"),
                    format!("\"{outcome}\" is not an outcome of \"{}\"", e.of),
                ));
            }
        }
        check_distinct(&at(path, "outcomes"), &e.outcomes)?;
    }
    Ok(())
}

fn check_equity(
    path: &str,
    e: &Equity,
    outcomes: &BTreeMap<String, Outcome>,
    time: &Time,
) -> Result<()> {
    let key = at(path, "by");
    if e.by.is_empty() {
        return Err(Error::spec(&key, "names no axis"));
    }
    check_distinct(&key, &e.by)?;
    for (i, axis) in e.by.iter().enumerate() {
        check_axis(&format!("{key}[{i}]"), axis)?;
        if *axis == e.mix {
            return Err(Error::spec(
                &format!("{key}[{i}]"),
                format!("\"{axis}\" is also the mix"),
            ));
        }
    }
    for axis in e.reference.keys() {
        if !e.by.contains(axis) {
            return Err(Error::spec(
                &format!("{path}.reference.{axis}"),
                format!("\"{axis}\" is not an axis of by"),
            ));
        }
    }
    check_axis(&at(path, "mix"), &e.mix)?;
    for (name, value) in [
        ("min_level_exposed", e.min_level_exposed),
        ("min_group_exposed", e.min_group_exposed),
    ] {
        if value == 0 {
            return Err(Error::spec(&at(path, name), "must be 1 or more"));
        }
    }
    check_groups(path, &e.outcomes, &e.states, &e.ages, outcomes, time)
}

/// Checks that `axis` names a column.
fn check_axis(path: &str, axis: &str) -> Result<()> {
    if axis.trim().is_empty() {
        Err(Error::spec(path, "names no column"))
    } else {
        Ok(())
    }
}

/// Checks that no item of `items` is named twice.
fn check_distinct<T: PartialEq + Serialize>(path: &str, items: &[T]) -> Result<()> {
    for (i, item) in items.iter().enumerate() {
        if items[..i].contains(item) {
            return Err(Error::spec(
                &format!("{path}[{i}]"),
                format!("{} is named twice", serde_json::json!(item)),
            ));
        }
    }
    Ok(())
}

/// Checks that each point is on the time axis.
fn check_on_axis(path: &str, points: &[f64], time: &Time) -> Result<()> {
    match points
        .iter()
        .position(|p| !(time.start..=time.end).contains(p))
    {
        Some(i) => Err(Error::spec(
            path,
            format!(
                "{} is outside the time axis, {} to {}",
                points[i], time.start, time.end
            ),
        )),
        None => Ok(()),
    }
}

fn check_outcomes(
    path: &str,
    names: &[String],
    kind: OutcomeKind,
    outcomes: &BTreeMap<String, Outcome>,
) -> Result<()> {
    let key = at(path, "outcomes");
    if names.is_empty() {
        return Err(Error::spec(&key, "names no outcome"));
    }
    for (i, name) in names.iter().enumerate() {
        let here = format!("{key}[{i}]");
        let Some(outcome) = outcomes.get(name) else {
            return Err(Error::spec(
                &here,
                format!("there is no outcome \"{name}\""),
            ));
        };
        if outcome.kind != kind {
            return Err(Error::spec(
                &here,
                format!(
                    "\"{name}\" is a {} outcome, and this estimand reads {} outcomes",
                    kind_name(outcome.kind),
                    kind_name(kind)
                ),
            ));
        }
        if !outcome.enabled {
            return Err(Error::spec(&here, format!("\"{name}\" is not enabled")));
        }
    }
    Ok(())
}

pub(super) fn check_ages(path: &str, ages: AgeRange) -> Result<()> {
    if ages.from < ages.to {
        Ok(())
    } else {
        Err(Error::spec(
            path,
            format!("from {} is not before to {}", ages.from, ages.to),
        ))
    }
}

pub(super) fn check_years(path: &str, years: YearRange) -> Result<()> {
    match years.to {
        Some(to) if to < years.from => Err(Error::spec(
            path,
            format!("from {} is after to {to}", years.from),
        )),
        _ => Ok(()),
    }
}

fn check_percent(path: &str, values: &[f64]) -> Result<()> {
    match values.iter().find(|v| !(0.0..=100.0).contains(*v)) {
        Some(v) => Err(Error::spec(
            path,
            format!("{v} is not a percentage from 0 to 100"),
        )),
        None => Ok(()),
    }
}

fn check_increasing(path: &str, values: &[f64]) -> Result<()> {
    if values.windows(2).all(|pair| pair[0] < pair[1]) {
        Ok(())
    } else {
        Err(Error::spec(path, "the cuts must increase"))
    }
}
