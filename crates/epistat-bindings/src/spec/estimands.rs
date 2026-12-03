//! `[estimands.<name>]`: one coarse call each, named by `kind`, with that
//! call's parameters and no others.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::outcomes::{Outcome, OutcomeKind, kind_name};
use super::schema::{AgeRange, YearRange};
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

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MeanDifference {
    pub outcomes: Vec<String>,
    #[serde(default)]
    pub margins: Vec<Margin>,
    #[serde(default)]
    pub by: Vec<String>,
    pub replicates: Option<u32>,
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

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RankSets {
    pub outcomes: Vec<String>,
    /// The column whose levels are ranked.
    pub by: Option<String>,
    pub replicates: Option<u32>,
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
    pub grades: Vec<u8>,
    pub coverage_percent: f64,
    pub min_active_days: u32,
    pub require_all_grades: bool,
    pub thresholds_percent: Vec<f64>,
    pub band_cuts_percent: Vec<f64>,
    pub mark_cuts: Vec<f64>,
    pub completion_ages: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WeightsRecomputed {
    pub outcomes: Vec<String>,
    pub replicates: u32,
}

impl Estimand {
    /// The outcomes the estimand reads itself, with the kind each must have.
    fn outcomes(&self) -> Option<(&[String], OutcomeKind)> {
        match self {
            Self::RiskDifference(e) if e.of.is_some() => None,
            Self::RiskDifference(e) => Some((&e.outcomes, OutcomeKind::Event)),
            Self::RankSets(e) => Some((&e.outcomes, OutcomeKind::Event)),
            Self::WeightsRecomputed(e) => Some((&e.outcomes, OutcomeKind::Event)),
            Self::StateOccupation(e) => Some((&e.outcomes, OutcomeKind::State)),
            Self::SequenceTypology(e) => Some((&e.outcomes, OutcomeKind::State)),
            Self::MarkovTest(e) => Some((&e.outcomes, OutcomeKind::State)),
            Self::MeanDifference(e) => Some((&e.outcomes, OutcomeKind::Amount)),
            Self::WithinFamily(_)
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
            Estimand::SchoolAbsence(e) => {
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
