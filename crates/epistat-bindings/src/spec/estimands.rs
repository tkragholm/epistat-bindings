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
    WithinFamily(WithinFamily),
    RankSets(RankSets),
    Kitagawa(Kitagawa),
    EValue(Of),
    SequenceTypology(SequenceTypology),
    MarkovTest(MarkovTest),
    Concordance(Concordance),
    NegativeControl(NegativeControl),
    SchoolAbsence(SchoolAbsence),
    WeightsRecomputed(WeightsRecomputed),
    Heterogeneity(Heterogeneity),
    Equity(Equity),
    /// An estimand of any other kind the registry runs, see [`Generic`].
    #[serde(untagged)]
    Generic(Generic),
}

/// An estimand of a kind that has no section of its own here: the keys
/// every such section has, and the parameters of the kind's call, which the
/// plan checks against the kind's parameters.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Generic {
    /// The kind, one of [`crate::KINDS`].
    pub kind: String,
    /// The outcomes, each a call of its own; none for one call.
    #[serde(default)]
    pub outcomes: Vec<String>,
    /// The estimand whose calls' results are this one's frames, one call per
    /// call of that estimand.
    pub of: Option<String>,
    /// The scales of `of` whose results are read, a risk difference estimand
    /// with several; every one when empty (version 0.8).
    #[serde(default)]
    pub scales: Vec<Scale>,
    /// The subgroup axes, passed to a call that takes `by`; for a kind that
    /// does not, each axis is a call of its own.
    #[serde(default)]
    pub by: Vec<String>,
    /// The ages, passed to a call that takes `ages`; for a kind that does
    /// not, each age is a call of its own with that reporting age (version
    /// 0.6).
    #[serde(default)]
    pub ages: Vec<f64>,
    /// Replicates, when the estimand does not use `[inference] replicates`.
    pub replicates: Option<u32>,
    /// The call's own parameters.
    #[serde(flatten)]
    pub params: toml::Table,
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
    /// Whether every axis's calls also keep the draws, which the levels of
    /// an axis share, so a caller can form its own contrasts of levels.
    #[serde(default)]
    pub interaction: bool,
    /// Contrasts of two levels of one axis, from version 0.5.
    #[serde(default)]
    pub interactions: Vec<Interaction>,
    /// The ages every reporting set is read at, from version 0.7, in place of
    /// the set's own age and the curve grid. Interactions stay at the set's
    /// own age.
    #[serde(default)]
    pub ages: Vec<f64>,
    /// The slice of the calls' seeds, from version 0.7, with `{label}`,
    /// `{outcome}` and `{axis}` replaced by the call's own, and `{level}` by
    /// the level or sample of each cell, which otherwise ends the slice.
    pub slice: Option<String>,
    /// Samples of people the caller selects and weighs, from version 0.7,
    /// each bootstrapped on its own and read in place of the whole frame.
    #[serde(default)]
    pub samples: Vec<String>,
    pub replicates: Option<u32>,
}

/// The risk difference at level `low` of axis `by` minus that at level
/// `high`, under one draw that both levels share.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Interaction {
    /// The axis, one of the estimand's `by`.
    pub by: String,
    pub low: String,
    pub high: String,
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
    /// The ages read, from version 0.8, in place of the outcome's
    /// `reported_at`.
    #[serde(default)]
    pub ages: Vec<f64>,
    /// The slice of the calls' seeds, from version 0.8, with `{outcome}`
    /// replaced. Without it the slice is the outcome's name.
    pub slice: Option<String>,
    /// The slice of the seeds of the time in state, from version 0.8, with
    /// `{outcome}` replaced. Without it the slice follows from `slice`.
    pub time_in_state_slice: Option<String>,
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
    /// The ages compared, from version 0.7, in place of the outcome's
    /// `reported_at`; not with `profile_ages`.
    #[serde(default)]
    pub ages: Vec<f64>,
    /// The slice of the calls' seeds, from version 0.7, with `{label}`, the
    /// measure, and `{outcome}` replaced by the call's own.
    pub slice: Option<String>,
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

/// The Titman-Putter test of the Markov property for chosen transitions of
/// state outcomes, in each arm.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MarkovTest {
    pub outcomes: Vec<String>,
    pub replicates: u32,
    /// The transitions tested, from version 0.3: a table from each outcome to
    /// its `[from, to]` pairs of states. Without them the plan does not run
    /// the test.
    #[serde(default)]
    pub transitions: BTreeMap<String, Vec<[String; 2]>>,
    /// The landmarks the trace is read at, from version 0.3.
    #[serde(default)]
    pub landmarks: Vec<f64>,
}

/// The agreement of classifications with a reference. The caller supplies
/// the classifications of the first comparison; `definition` declares a
/// second.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Concordance {
    pub birth_years: YearRange,
    pub replicates: u32,
    /// The column whose groups are also compared one by one.
    pub by: Option<String>,
    /// Whether the first comparison's bootstrap draws are kept, from version
    /// 0.5.
    #[serde(default)]
    pub draws: bool,
    /// The thresholds at which a classification is adequate, from version
    /// 0.5.
    pub adequacy: Option<Adequacy>,
    /// A second comparison, of other case definitions with the same
    /// reference, from version 0.5.
    pub definition: Option<DefinitionComparison>,
}

/// The least sensitivity and kappa of an adequate classification.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Adequacy {
    pub sensitivity: f64,
    pub kappa: f64,
}

/// Classifications by other case definitions, compared with the reference
/// in the rows where `restrict` is true.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DefinitionComparison {
    /// The columns of the classifications, which the caller derives.
    pub classifications: Vec<String>,
    /// A Boolean column; the rows where it is false or null are left out.
    pub restrict: Option<String>,
    /// Whether the bootstrap draws are kept.
    #[serde(default)]
    pub draws: bool,
}

/// A comparison of the arms in a measure taken before the exposure could act
/// on it, per level of `by` and standardised to a reference mix of levels.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NegativeControl {
    pub exposure_ages: AgeRange,
    pub birth_years: YearRange,
    pub measure: NegativeControlMeasure,
    /// The column of the levels, from version 0.3.
    pub by: Option<String>,
    /// The values compared, columns the caller derives from `measure`, from
    /// version 0.3. Without them the plan does not run the comparison.
    #[serde(default)]
    pub values: Vec<String>,
    /// Pools of levels besides the standardised one, from version 0.3: a
    /// table from a pool's name to its levels.
    #[serde(default)]
    pub pools: BTreeMap<String, Vec<String>>,
    /// Contrasts of two pools, from version 0.3: a table from a contrast's
    /// name to `[first, second]`, the first pool minus the second.
    #[serde(default)]
    pub contrasts: BTreeMap<String, [String; 2]>,
    /// Bootstrap replicates, from version 0.3; those of `[inference]` when
    /// absent.
    pub replicates: Option<u32>,
}

/// The name of the pool of every level, which a negative control always has.
pub const STANDARDISED_POOL: &str = "standardised";

/// The gap between the arms in a value, split over the levels of a mediator
/// into a part from the arms' mix of levels and a part within levels. The
/// keys besides `of` are from version 0.3; with `of` alone the plan does not
/// run it.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Kitagawa {
    pub of: Option<String>,
    /// The outcomes whose values are split: an event outcome by `age`, a
    /// group of `states` of a state outcome at `age`, or a measure of an
    /// amount outcome at `age`.
    #[serde(default)]
    pub outcomes: Vec<String>,
    #[serde(default)]
    pub states: BTreeMap<String, Vec<String>>,
    /// The measures of the amount outcomes split; all when absent.
    #[serde(default)]
    pub measures: Vec<String>,
    /// The point the values are read at.
    pub age: Option<f64>,
    /// The state outcome whose state at `mediator_age` is the level.
    pub mediator: Option<String>,
    pub mediator_age: Option<f64>,
    pub replicates: Option<u32>,
    /// Columns of the frame whose values are the levels, from version 0.8,
    /// in place of `mediator` and `mediator_age`. Each is a split of its own.
    #[serde(default)]
    pub mediator_columns: Vec<String>,
    /// The points the values are read at, from version 0.8, in place of
    /// `age`.
    #[serde(default)]
    pub ages: Vec<f64>,
}

/// A linear model of a value on the exposure with an intercept per family,
/// fitted under each of `specifications`. The keys besides `of` are from
/// version 0.3; with `of` alone the plan does not run it.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WithinFamily {
    pub of: Option<String>,
    /// The outcomes whose values are fitted, read as in a [`Kitagawa`].
    #[serde(default)]
    pub outcomes: Vec<String>,
    #[serde(default)]
    pub states: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub measures: Vec<String>,
    /// Indicators of a measure at or below a threshold, by name, from
    /// version 0.5.
    #[serde(default)]
    pub indicators: BTreeMap<String, Indicator>,
    /// The points the values are read at.
    #[serde(default)]
    pub ages: Vec<f64>,
    #[serde(default)]
    pub specifications: Vec<Specification>,
    pub replicates: Option<u32>,
}

/// A value of 1 where a measure of an amount outcome is at most `at_most`,
/// 0 where it is above, and null where the measure is not recorded.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Indicator {
    pub measure: String,
    pub at_most: f64,
}

/// One model of a [`WithinFamily`].
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Specification {
    /// The name, which the seeds carry.
    pub name: String,
    /// The columns fitted besides the exposure.
    #[serde(default)]
    pub terms: Vec<String>,
    /// One intercept for all rather than one per family, on the people of
    /// the fit per family.
    #[serde(default)]
    pub pooled: bool,
    /// A Boolean column; the model is fitted on the rows where it is true,
    /// from version 0.5.
    pub sample: Option<String>,
    /// The values the model is fitted to, each with its ages, from version
    /// 0.5; every value at every age of the estimand when empty.
    #[serde(default)]
    pub values: BTreeMap<String, Vec<f64>>,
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
    /// Whether the levels keep the weights of the frame, from version 0.7, as
    /// two samples that each weigh their own people do. Otherwise the
    /// comparators of a standardised design are weighted to each level.
    #[serde(default)]
    pub own_weights: bool,
    /// The slice of the calls' seeds, from version 0.7, with `{label}`,
    /// `{outcome}` and `{axis}` replaced by the call's own.
    pub slice: Option<String>,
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
    /// share of people in any of a group's states. Without `states`, from
    /// version 0.7, the event outcomes of `of` the estimand keeps, and `ages`
    /// the ages every reporting set is read at in place of its own.
    #[serde(default)]
    pub outcomes: Vec<String>,
    #[serde(default)]
    pub states: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub ages: Vec<f64>,
    pub replicates: Option<u32>,
}

impl Equity {
    /// Whether the estimand reads groups of states beside the events of `of`.
    pub(crate) fn reads_states(&self) -> bool {
        !self.states.is_empty()
    }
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
            Self::Equity(e) if e.reads_states() => Some((&e.outcomes, OutcomeKind::State)),
            Self::RankSets(_)
            | Self::Heterogeneity(_)
            | Self::Equity(_)
            | Self::WithinFamily(_)
            | Self::Kitagawa(_)
            | Self::EValue(_)
            | Self::Concordance(_)
            | Self::NegativeControl(_)
            | Self::SchoolAbsence(_)
            | Self::Generic(_) => None,
        }
    }

    /// The estimand this one refines.
    fn of(&self) -> Option<&str> {
        match self {
            Self::RiskDifference(e) => e.of.as_deref(),
            Self::WithinFamily(e) => e.of.as_deref(),
            Self::Kitagawa(e) => e.of.as_deref(),
            Self::EValue(e) => Some(&e.of),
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

/// The kinds whose estimands have a section of their own here.
const OWN_SECTIONS: &[&str] = &[
    "risk_difference",
    "state_occupation",
    "mean_difference",
    "within_family",
    "rank_sets",
    "kitagawa",
    "e_value",
    "sequence_typology",
    "markov_test",
    "concordance",
    "negative_control",
    "school_absence",
    "weights_recomputed",
    "heterogeneity",
    "equity",
];

/// Whether an estimand of `kind` is read as a [`Generic`].
pub(super) fn is_generic(kind: &str) -> bool {
    crate::KINDS.contains(&kind) && !OWN_SECTIONS.contains(&kind)
}

/// Whether the call of `kind` takes the parameter `key`.
pub(crate) fn takes(kind: &str, key: &str) -> bool {
    crate::describe(kind).is_ok_and(|d| d.params.iter().any(|param| param.name == key))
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
        known if is_generic(known) => {
            let toml::Value::Table(mut table) = value else {
                unreachable!("an estimand is read from a table")
            };
            table.insert("kind".into(), toml::Value::String(kind.clone()));
            Estimand::Generic(typed(toml::Value::Table(table), path)?)
        }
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
                check_interactions(&path, e)?;
                check_risk_difference(&path, e, time)?;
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
                check_negative_control(&path, e)?;
            }
            Estimand::StateOccupation(e) => check_state_occupation(&path, e, time)?,
            Estimand::MarkovTest(e) => check_markov(&path, e, outcomes, time)?,
            Estimand::Kitagawa(e) => check_kitagawa(&path, e, outcomes, time)?,
            Estimand::WithinFamily(e) => check_within_family(&path, e, outcomes, time)?,
            Estimand::Concordance(e) => {
                check_years(&at(&path, "birth_years"), e.birth_years)?;
                check_concordance(&path, e)?;
            }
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
            Estimand::Equity(e) => check_equity(&path, e, estimands, outcomes, time)?,
            Estimand::SchoolAbsence(e) => {
                check_distinct(&at(&path, "by"), &e.by)?;
                check_percent(&at(&path, "coverage_percent"), &[e.coverage_percent])?;
                check_percent(&at(&path, "thresholds_percent"), &e.thresholds_percent)?;
                check_percent(&at(&path, "band_cuts_percent"), &e.band_cuts_percent)?;
                check_increasing(&at(&path, "band_cuts_percent"), &e.band_cuts_percent)?;
                check_increasing(&at(&path, "mark_cuts"), &e.mark_cuts)?;
            }
            Estimand::Generic(e) => check_generic(&path, e, estimands, outcomes)?,
            Estimand::WeightsRecomputed(_) => {}
        }
    }
    Ok(())
}

fn check_generic(
    path: &str,
    e: &Generic,
    estimands: &BTreeMap<String, Estimand>,
    outcomes: &BTreeMap<String, Outcome>,
) -> Result<()> {
    for (i, name) in e.outcomes.iter().enumerate() {
        if !outcomes.contains_key(name) {
            return Err(Error::spec(
                &format!("{}[{i}]", at(path, "outcomes")),
                format!("there is no outcome \"{name}\""),
            ));
        }
    }
    if let Some(of) = &e.of {
        if !estimands.contains_key(of) {
            return Err(Error::spec(
                &at(path, "of"),
                format!("there is no estimand \"{of}\""),
            ));
        }
        if !e.outcomes.is_empty() {
            return Err(Error::spec(
                path,
                "an estimand names either its outcomes or the estimand whose results it reads \
                 (of), and not both",
            ));
        }
    }
    if !e.scales.is_empty() {
        let read = e.of.as_ref().and_then(|of| estimands.get(of));
        let Some(Estimand::RiskDifference(read)) = read else {
            return Err(Error::spec(
                &at(path, "scales"),
                "only the results of a risk_difference estimand, named by of, have scales",
            ));
        };
        // An estimand that names no scale gives the difference.
        let gives = |scale: &Scale| match scale {
            Scale::Difference => read.scales.is_empty() || read.scales.contains(scale),
            Scale::Ratio => read.scales.contains(scale),
        };
        if !e.scales.iter().all(gives) {
            return Err(Error::spec(
                &at(path, "scales"),
                "the estimand named by of does not give every one of these scales",
            ));
        }
    }
    for (i, age) in e.ages.iter().enumerate() {
        if !age.is_finite() || e.ages[..i].contains(age) {
            return Err(Error::spec(
                &format!("{}[{i}]", at(path, "ages")),
                format!("{age} is not finite or is named twice"),
            ));
        }
    }
    check_distinct(&at(path, "by"), &e.by)
}

fn check_state_occupation(path: &str, e: &StateOccupation, time: &Time) -> Result<()> {
    check_read_at(&at(path, "ages"), &e.ages, time)?;
    let expectancy = at(path, "time_in_state_slice");
    if e.time_in_state_slice.is_some() && !e.also.contains(&AlsoReport::TimeInState) {
        return Err(Error::spec(
            &expectancy,
            "the estimand does not report the time in state (also)",
        ));
    }
    for (key, slice) in [
        (at(path, "slice"), &e.slice),
        (expectancy, &e.time_in_state_slice),
    ] {
        let Some(slice) = slice else { continue };
        check_slice(&key, slice, &["{outcome}"])?;
        if e.outcomes.len() > 1 && !slice.contains("{outcome}") {
            return Err(Error::spec(
                &key,
                "the outcomes would share seeds; name {outcome} in it",
            ));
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
        if !e.ages.is_empty() {
            return Err(Error::spec(
                &at(path, "ages"),
                "names the ages compared, and profile_ages names others",
            ));
        }
    }
    check_read_at(&at(path, "ages"), &e.ages, time)?;
    let Some(slice) = &e.slice else {
        return Ok(());
    };
    let key = at(path, "slice");
    if !e.margins.is_empty() {
        return Err(Error::spec(
            &key,
            "names the seeds of the measures, and the margins have seeds of their own",
        ));
    }
    check_slice(&key, slice, &["{label}", "{outcome}"])?;
    if !slice.contains("{label}") {
        return Err(Error::spec(
            &key,
            "the measures would share seeds; name {label} in it",
        ));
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
    if let Some(slice) = &e.slice {
        let key = at(path, "slice");
        check_slice(&key, slice, &["{label}", "{outcome}", "{axis}"])?;
        if e.outcomes.len() != 1 && !slice.contains("{label}") && !slice.contains("{outcome}") {
            return Err(Error::spec(
                &key,
                "the outcomes would share seeds; name {label} or {outcome} in it",
            ));
        }
    }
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
    estimands: &BTreeMap<String, Estimand>,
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
    if e.reads_states() {
        return check_groups(path, &e.outcomes, &e.states, &e.ages, outcomes, time);
    }
    let key = at(path, "outcomes");
    check_distinct(&key, &e.outcomes)?;
    if let Some(Estimand::RiskDifference(target)) = estimands.get(&e.of) {
        for (i, name) in e.outcomes.iter().enumerate() {
            if outcomes
                .get(name)
                .is_some_and(|o| o.kind == OutcomeKind::State)
            {
                return Err(Error::spec(
                    &at(path, "states"),
                    "a state outcome is read by groups of its states, and none is named",
                ));
            }
            if !target.outcomes.contains(name) {
                return Err(Error::spec(
                    &format!("{key}[{i}]"),
                    format!("\"{name}\" is not an outcome of \"{}\"", e.of),
                ));
            }
        }
    }
    check_read_at(&at(path, "ages"), &e.ages, time)
}

/// Checks ages an estimand is read at: on the time axis, none twice.
fn check_read_at(key: &str, ages: &[f64], time: &Time) -> Result<()> {
    if let Some(i) = (1..ages.len()).find(|&i| ages[..i].contains(&ages[i])) {
        return Err(Error::spec(
            &format!("{key}[{i}]"),
            format!("{} is named twice", ages[i]),
        ));
    }
    check_on_axis(key, ages, time)
}

fn check_markov(
    path: &str,
    e: &MarkovTest,
    outcomes: &BTreeMap<String, Outcome>,
    time: &Time,
) -> Result<()> {
    if e.transitions.is_empty() {
        if !e.landmarks.is_empty() {
            return Err(Error::spec(
                &at(path, "landmarks"),
                "names landmarks, and no transition is tested",
            ));
        }
        return Ok(());
    }
    for name in &e.outcomes {
        if !e.transitions.contains_key(name) {
            return Err(Error::spec(
                &at(path, "transitions"),
                format!("names no transition of outcome \"{name}\""),
            ));
        }
    }
    for (name, pairs) in &e.transitions {
        let here = format!("{path}.transitions.{name}");
        let Some(outcome) = outcomes.get(name).filter(|_| e.outcomes.contains(name)) else {
            return Err(Error::spec(
                &here,
                format!("\"{name}\" is not an outcome of the test"),
            ));
        };
        if pairs.is_empty() {
            return Err(Error::spec(&here, "names no transition"));
        }
        check_distinct(&here, pairs)?;
        for (i, [from, to]) in pairs.iter().enumerate() {
            for state in [from, to] {
                if !outcome.states.contains(state) {
                    return Err(Error::spec(
                        &format!("{here}[{i}]"),
                        format!("\"{state}\" is not a state of outcome \"{name}\""),
                    ));
                }
            }
            if from == to {
                return Err(Error::spec(
                    &format!("{here}[{i}]"),
                    "a transition leads to another state",
                ));
            }
        }
    }
    check_points(&at(path, "landmarks"), &e.landmarks, time)
}

/// Checks that `points` are on the time axis, named once each, and that
/// there is at least one.
fn check_points(path: &str, points: &[f64], time: &Time) -> Result<()> {
    if points.is_empty() {
        return Err(Error::spec(path, "names no point"));
    }
    check_on_axis(path, points, time)?;
    for (i, point) in points.iter().enumerate() {
        if points[..i].contains(point) {
            return Err(Error::spec(
                &format!("{path}[{i}]"),
                format!("{point} is named twice"),
            ));
        }
    }
    Ok(())
}

/// The keys of a value-reading estimand besides `of`, which are given
/// together or not at all.
struct Values<'a> {
    of: Option<&'a String>,
    outcomes: &'a [String],
    states: &'a BTreeMap<String, Vec<String>>,
    measures: &'a [String],
    indicators: &'a BTreeMap<String, Indicator>,
    ages: &'a [f64],
}

impl Values<'_> {
    /// The labels of the values read, each the name of its column: an event
    /// outcome's name, a group of states, a measure, an indicator.
    fn labels(&self, outcomes: &BTreeMap<String, Outcome>) -> Vec<String> {
        let mut labels = Vec::new();
        for name in self.outcomes {
            let outcome = &outcomes[name];
            match outcome.kind {
                OutcomeKind::Event => labels.push(name.clone()),
                OutcomeKind::State => labels.extend(self.states.keys().cloned()),
                OutcomeKind::Amount => labels.extend(
                    outcome
                        .measures
                        .iter()
                        .filter(|m| self.measures.is_empty() || self.measures.contains(m))
                        .cloned(),
                ),
            }
        }
        labels.extend(self.indicators.keys().cloned());
        labels
    }
}

/// Checks the outcomes, groups of states and measures an estimand reads,
/// and that it names either them or `of`.
fn check_values(
    path: &str,
    v: &Values<'_>,
    outcomes: &BTreeMap<String, Outcome>,
    time: &Time,
) -> Result<bool> {
    if v.outcomes.is_empty() {
        if v.of.is_none() {
            return Err(Error::spec(
                &at(path, "outcomes"),
                "names no outcome, and the estimand refines none (of)",
            ));
        }
        for (key, given) in [
            ("states", !v.states.is_empty()),
            ("measures", !v.measures.is_empty()),
            ("indicators", !v.indicators.is_empty()),
            ("ages", !v.ages.is_empty()),
        ] {
            if given {
                return Err(Error::spec(
                    &at(path, key),
                    "is read with outcomes, and the estimand names none",
                ));
            }
        }
        return Ok(false);
    }
    if v.of.is_some() {
        return Err(Error::spec(
            &at(path, "of"),
            "the estimand names its outcomes, and refines no other",
        ));
    }
    let key = at(path, "outcomes");
    check_distinct(&key, v.outcomes)?;
    let mut amounts = Vec::new();
    for (i, name) in v.outcomes.iter().enumerate() {
        let Some(outcome) = outcomes.get(name) else {
            return Err(Error::spec(
                &format!("{key}[{i}]"),
                format!("there is no outcome \"{name}\""),
            ));
        };
        if outcome.kind == OutcomeKind::Amount {
            amounts.push(outcome);
        }
    }
    let states: Vec<String> = v
        .outcomes
        .iter()
        .filter(|name| outcomes[*name].kind == OutcomeKind::State)
        .cloned()
        .collect();
    if !states.is_empty() || !v.states.is_empty() {
        // The groups are checked as those of a rank set, at the first age.
        check_groups(
            path,
            &states,
            v.states,
            &v.ages[..v.ages.len().min(1)],
            outcomes,
            time,
        )?;
    }
    let key = at(path, "measures");
    if !v.measures.is_empty() && amounts.is_empty() {
        return Err(Error::spec(
            &key,
            "names measures, and the estimand reads no amount outcome",
        ));
    }
    check_distinct(&key, v.measures)?;
    for (i, measure) in v.measures.iter().enumerate() {
        if !amounts.iter().any(|o| o.measures.contains(measure)) {
            return Err(Error::spec(
                &format!("{key}[{i}]"),
                format!("\"{measure}\" is not a measure of an outcome read"),
            ));
        }
    }
    for (name, indicator) in v.indicators {
        let here = format!("{path}.indicators.{name}");
        if !amounts
            .iter()
            .any(|o| o.measures.contains(&indicator.measure))
        {
            return Err(Error::spec(
                &at(&here, "measure"),
                format!(
                    "\"{}\" is not a measure of an outcome read",
                    indicator.measure
                ),
            ));
        }
        if !indicator.at_most.is_finite() {
            return Err(Error::spec(
                &at(&here, "at_most"),
                format!("{} is not a finite number", indicator.at_most),
            ));
        }
    }
    let labels = v.labels(outcomes);
    for (i, label) in labels.iter().enumerate() {
        if labels[..i].contains(label) {
            return Err(Error::spec(
                path,
                format!("two values are named \"{label}\", and a value names its column"),
            ));
        }
    }
    check_points(&at(path, "ages"), v.ages, time)?;
    Ok(true)
}

fn check_kitagawa(
    path: &str,
    e: &Kitagawa,
    outcomes: &BTreeMap<String, Outcome>,
    time: &Time,
) -> Result<()> {
    if e.age.is_some() && !e.ages.is_empty() {
        return Err(Error::spec(
            &at(path, "ages"),
            "is read in place of age, and the estimand gives both",
        ));
    }
    let ages: Vec<f64> = e.age.into_iter().chain(e.ages.iter().copied()).collect();
    let none = BTreeMap::new();
    let values = Values {
        of: e.of.as_ref(),
        outcomes: &e.outcomes,
        states: &e.states,
        measures: &e.measures,
        indicators: &none,
        ages: &ages,
    };
    let given = e.age.is_some() || e.mediator.is_some() || e.mediator_age.is_some();
    if e.outcomes.is_empty() && !e.mediator_columns.is_empty() {
        return Err(Error::spec(
            &at(path, "mediator_columns"),
            "is read with outcomes, and the estimand names none",
        ));
    }
    if e.outcomes.is_empty() && given {
        let key = if e.age.is_some() { "age" } else { "mediator" };
        return Err(Error::spec(
            &at(path, key),
            "is read with outcomes, and the estimand names none",
        ));
    }
    if !check_values(path, &values, outcomes, time)? {
        return Ok(());
    }
    if !e.mediator_columns.is_empty() {
        let key = at(path, "mediator_columns");
        if e.mediator.is_some() || e.mediator_age.is_some() {
            return Err(Error::spec(
                &key,
                "is read in place of mediator and mediator_age, and the estimand gives both",
            ));
        }
        return check_distinct(&key, &e.mediator_columns);
    }
    let key = at(path, "mediator");
    let Some(mediator) = &e.mediator else {
        return Err(Error::spec(
            &key,
            "missing; it names the state outcome split over",
        ));
    };
    match outcomes.get(mediator) {
        Some(outcome) if outcome.kind == OutcomeKind::State => {}
        Some(_) => {
            return Err(Error::spec(
                &key,
                format!("\"{mediator}\" is not a state outcome"),
            ));
        }
        None => {
            return Err(Error::spec(
                &key,
                format!("there is no outcome \"{mediator}\""),
            ));
        }
    }
    let key = at(path, "mediator_age");
    let Some(mediator_age) = e.mediator_age else {
        return Err(Error::spec(
            &key,
            "missing; it is the point the mediator is read at",
        ));
    };
    check_on_axis(&key, &[mediator_age], time)?;
    if ages.iter().any(|&age| mediator_age > age) {
        return Err(Error::spec(
            &key,
            format!("{mediator_age} is after the age the values are read at"),
        ));
    }
    Ok(())
}

fn check_within_family(
    path: &str,
    e: &WithinFamily,
    outcomes: &BTreeMap<String, Outcome>,
    time: &Time,
) -> Result<()> {
    let values = Values {
        of: e.of.as_ref(),
        outcomes: &e.outcomes,
        states: &e.states,
        measures: &e.measures,
        indicators: &e.indicators,
        ages: &e.ages,
    };
    if e.outcomes.is_empty() && !e.specifications.is_empty() {
        return Err(Error::spec(
            &at(path, "specifications"),
            "is read with outcomes, and the estimand names none",
        ));
    }
    if !check_values(path, &values, outcomes, time)? {
        return Ok(());
    }
    let key = at(path, "specifications");
    if e.specifications.is_empty() {
        return Err(Error::spec(&key, "names no model"));
    }
    for (i, specification) in e.specifications.iter().enumerate() {
        let here = format!("{key}[{i}]");
        if specification.name.trim().is_empty() {
            return Err(Error::spec(&at(&here, "name"), "is empty"));
        }
        if e.specifications[..i]
            .iter()
            .any(|other| other.name == specification.name)
        {
            return Err(Error::spec(
                &at(&here, "name"),
                format!("\"{}\" is named twice", specification.name),
            ));
        }
        let terms = at(&here, "terms");
        check_distinct(&terms, &specification.terms)?;
        for (j, term) in specification.terms.iter().enumerate() {
            check_axis(&format!("{terms}[{j}]"), term)?;
            if term == "exposed" {
                return Err(Error::spec(
                    &format!("{terms}[{j}]"),
                    "the exposure is always fitted, and is not named",
                ));
            }
        }
        if let Some(sample) = &specification.sample {
            check_axis(&at(&here, "sample"), sample)?;
        }
        let labels = values.labels(outcomes);
        for (label, ages) in &specification.values {
            let key = format!("{here}.values.{label}");
            if !labels.contains(label) {
                return Err(Error::spec(
                    &key,
                    format!("\"{label}\" is not a value of the estimand"),
                ));
            }
            if ages.is_empty() {
                return Err(Error::spec(&key, "names no age"));
            }
            check_distinct(&key, ages)?;
            if let Some(i) = ages.iter().position(|age| !e.ages.contains(age)) {
                return Err(Error::spec(
                    &format!("{key}[{i}]"),
                    format!("{} is not an age of the estimand", ages[i]),
                ));
            }
        }
    }
    Ok(())
}

/// Refuse a slice that is empty or has a placeholder not among `names`.
fn check_slice(key: &str, slice: &str, names: &[&str]) -> Result<()> {
    let left = names
        .iter()
        .fold(slice.to_owned(), |text, name| text.replace(name, ""));
    if slice.is_empty() || left.contains(['{', '}']) {
        return Err(Error::spec(
            key,
            format!(
                "\"{slice}\" is not a slice; its placeholders are {}",
                names.join(", ")
            ),
        ));
    }
    Ok(())
}

fn check_risk_difference(path: &str, e: &RiskDifference, time: &Time) -> Result<()> {
    check_read_at(&at(path, "ages"), &e.ages, time)?;
    if !e.samples.is_empty() {
        let key = at(path, "samples");
        if e.of.is_some() || !e.by.is_empty() {
            return Err(Error::spec(
                &key,
                "a sample is read whole, and the estimand also names levels (of, by)",
            ));
        }
        if e.scales.contains(&Scale::Ratio) {
            return Err(Error::spec(
                &key,
                "the samples are compared on the difference scale only",
            ));
        }
        check_distinct(&key, &e.samples)?;
        if let Some(i) = e.samples.iter().position(String::is_empty) {
            return Err(Error::spec(&format!("{key}[{i}]"), "names no sample"));
        }
    }
    let Some(slice) = &e.slice else {
        return Ok(());
    };
    let key = at(path, "slice");
    if e.scales.contains(&Scale::Ratio) {
        return Err(Error::spec(
            &key,
            "names the seeds of the difference, and the ratio scale has seeds of its own",
        ));
    }
    if e.interaction {
        return Err(Error::spec(
            &key,
            "names the seeds of the levels, and interaction draws them under another",
        ));
    }
    check_slice(&key, slice, &["{label}", "{outcome}", "{axis}", "{level}"])?;
    let names_outcome = slice.contains("{label}") || slice.contains("{outcome}");
    if (e.of.is_some() || e.outcomes.len() > 1) && !names_outcome {
        return Err(Error::spec(
            &key,
            "the outcomes would share seeds; name {label} or {outcome} in it",
        ));
    }
    if e.by.len() > 1 && !slice.contains("{axis}") {
        return Err(Error::spec(
            &key,
            "the axes of by can share a level and would share its seed; name {axis} in it",
        ));
    }
    Ok(())
}

fn check_interactions(path: &str, e: &RiskDifference) -> Result<()> {
    if e.interactions.is_empty() {
        return Ok(());
    }
    let key = at(path, "interactions");
    if e.of.is_none() {
        return Err(Error::spec(
            &key,
            "an interaction contrasts levels of an axis the estimand refines by, and it \
             refines no estimand (of)",
        ));
    }
    check_distinct(&key, &e.interactions)?;
    for (i, interaction) in e.interactions.iter().enumerate() {
        let here = format!("{key}[{i}]");
        if !e.by.contains(&interaction.by) {
            return Err(Error::spec(
                &at(&here, "by"),
                format!("\"{}\" is not an axis of by", interaction.by),
            ));
        }
        if interaction.low == interaction.high {
            return Err(Error::spec(
                &at(&here, "high"),
                format!("\"{}\" is also the low level", interaction.high),
            ));
        }
    }
    Ok(())
}

fn check_concordance(path: &str, e: &Concordance) -> Result<()> {
    if let Some(adequacy) = e.adequacy {
        let here = at(path, "adequacy");
        if !(0.0..=1.0).contains(&adequacy.sensitivity) {
            return Err(Error::spec(
                &at(&here, "sensitivity"),
                format!("{} is not a number from 0 to 1", adequacy.sensitivity),
            ));
        }
        if !(-1.0..=1.0).contains(&adequacy.kappa) {
            return Err(Error::spec(
                &at(&here, "kappa"),
                format!("{} is not a number from -1 to 1", adequacy.kappa),
            ));
        }
    }
    if let Some(definition) = &e.definition {
        let here = at(path, "definition");
        let key = at(&here, "classifications");
        if definition.classifications.is_empty() {
            return Err(Error::spec(&key, "names no column"));
        }
        check_distinct(&key, &definition.classifications)?;
        for (i, column) in definition.classifications.iter().enumerate() {
            check_axis(&format!("{key}[{i}]"), column)?;
        }
        if let Some(restrict) = &definition.restrict {
            check_axis(&at(&here, "restrict"), restrict)?;
        }
    }
    Ok(())
}

fn check_negative_control(path: &str, e: &NegativeControl) -> Result<()> {
    if e.values.is_empty() {
        for (key, given) in [
            ("by", e.by.is_some()),
            ("pools", !e.pools.is_empty()),
            ("contrasts", !e.contrasts.is_empty()),
        ] {
            if given {
                return Err(Error::spec(
                    &at(path, key),
                    "is read with values, and the estimand names none",
                ));
            }
        }
        return Ok(());
    }
    check_distinct(&at(path, "values"), &e.values)?;
    for (i, value) in e.values.iter().enumerate() {
        check_axis(&format!("{path}.values[{i}]"), value)?;
    }
    let Some(by) = &e.by else {
        return Err(Error::spec(
            &at(path, "by"),
            "missing; it names the column of the levels",
        ));
    };
    check_axis(&at(path, "by"), by)?;
    for (name, levels) in &e.pools {
        let here = format!("{path}.pools.{name}");
        if name == STANDARDISED_POOL {
            return Err(Error::spec(
                &here,
                format!(
                    "\"{STANDARDISED_POOL}\" is the pool of every level, which is always there"
                ),
            ));
        }
        if levels.is_empty() {
            return Err(Error::spec(&here, "names no level"));
        }
        check_distinct(&here, levels)?;
    }
    for (name, [first, second]) in &e.contrasts {
        let here = format!("{path}.contrasts.{name}");
        if e.pools.contains_key(name) || name == STANDARDISED_POOL {
            return Err(Error::spec(&here, format!("\"{name}\" is also a pool")));
        }
        for pool in [first, second] {
            if pool != STANDARDISED_POOL && !e.pools.contains_key(pool) {
                return Err(Error::spec(&here, format!("\"{pool}\" is not a pool")));
            }
        }
        if first == second {
            return Err(Error::spec(&here, "contrasts a pool with itself"));
        }
    }
    Ok(())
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
