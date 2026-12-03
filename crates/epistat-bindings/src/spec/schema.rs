//! The tables of specification v0 as typed values.
//!
//! Every table refuses keys it does not know. A choice is a closed vocabulary,
//! written in the file in snake case. Values that are a number or a word,
//! such as an age or `"any"`, have their own small types with a message that
//! names both forms.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize, Serializer};

/// `[study]`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Study {
    /// The study's package name.
    pub name: String,
    /// The title of the protocol.
    pub title: String,
    /// The protocol the values come from.
    pub protocol: Option<String>,
}

/// `[units]`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Units {
    pub age_rule: AgeRule,
    pub currency: Currency,
    pub price_year: i32,
}

/// How an age is counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AgeRule {
    /// A person is `n` from their `n`th birthday.
    CivilDate,
    /// Days since birth over 365.25.
    #[serde(rename = "days_365_25")]
    Days365_25,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum Currency {
    #[serde(rename = "DKK")]
    Dkk,
}

/// `[population]`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Population {
    pub index: Index,
    pub entry_years: EntryYears,
    pub age_at_index: Option<AgeRange>,
    pub eligible_at_index: Vec<Eligibility>,
    #[serde(default)]
    pub approved_population_only: bool,
    /// A named population column the arm restricts to.
    pub restrict: Option<String>,
}

/// The index date of each person.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Index {
    /// Everyone enters at the same age.
    Age { age: f64 },
    /// The exposed enter at their exposure event, the comparators at the
    /// same date.
    ExposureEvent,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntryYears {
    pub first: i32,
    pub last: LastYear,
}

/// The last entry year: a year, or the last the data hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LastYear {
    Year(i32),
    Data,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Eligibility {
    Alive,
    Resident,
}

/// Ages `from` to `to`, both on the study's time axis.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AgeRange {
    pub from: f64,
    pub to: f64,
}

/// Calendar years from `from`, to `to` when given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct YearRange {
    pub from: i32,
    pub to: Option<i32>,
}

/// `[exposure]`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Exposure {
    pub phenotype: Phenotype,
    pub diagnosis_positions: Vec<DiagnosisPosition>,
    pub contact_types: ContactTypes,
    #[serde(default)]
    pub source: Source,
    #[serde(default)]
    pub source_hospitals: Vec<String>,
    #[serde(default)]
    pub source_departments: Vec<String>,
    #[serde(default)]
    pub source_specialties: Vec<String>,
    #[serde(default)]
    pub lookback: Lookback,
    pub outpatient_first_year: Option<i32>,
    pub window: Option<Window>,
    pub confirmation: Option<Confirmation>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phenotype {
    /// Severe chronic disease.
    Scd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosisPosition {
    Action,
    Secondary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ContactTypes {
    All,
    Inpatient,
    NotEmergency,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    #[default]
    All,
    Tertiary,
    Paediatric,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Lookback {
    #[default]
    AsObserved,
    Harmonised,
}

/// `[exposure.window]`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub start_age: StartAge,
    pub end_age: f64,
    pub group: WindowGroup,
    pub require_residence: bool,
    pub exclude_early_only: bool,
}

/// The first age of the exposure window, or any age before its end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StartAge {
    Age(f64),
    Any,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowGroup {
    Window,
    EarlyOnly,
}

/// `[exposure.confirmation]`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Confirmation {
    pub rule: ConfirmationRule,
    pub min_dates: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmationRule {
    AnyRecord,
    RepeatedRecord,
}

/// `[markers.<name>]`, a study's own code list.
///
/// A `dispensing` marker reads ATC codes of dispensed prescriptions:
/// `atc_include`, `atc_exclude`, `min_dispensings`, and `extends` for a list
/// built on another. A `diagnosis` marker (from version 0.2) reads ICD-10
/// codes of hospital diagnoses at `diagnosis_positions`, and gives each person
/// the first of its `categories` with a code of theirs, or `otherwise`. Both
/// read the codes recorded at `ages`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Marker {
    pub kind: MarkerKind,
    #[serde(default)]
    pub atc_include: Vec<String>,
    #[serde(default)]
    pub atc_exclude: Vec<String>,
    pub ages: Option<AgeRange>,
    pub min_dispensings: Option<u32>,
    /// The marker this one adds codes to.
    pub extends: Option<String>,
    /// The categories of a diagnosis marker, in the order they are tried.
    #[serde(default)]
    pub categories: Vec<Category>,
    /// The category of a person with no code of any category.
    pub otherwise: Option<String>,
    /// The positions of the diagnoses a diagnosis marker reads.
    #[serde(default)]
    pub diagnosis_positions: Vec<DiagnosisPosition>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MarkerKind {
    Dispensing,
    Diagnosis,
}

/// One category of a diagnosis marker: its name and the ICD-10 codes, or
/// starts of codes, that place a person in it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Category {
    pub name: String,
    pub icd10: Vec<String>,
}

/// `[comparison]`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub design: Design,
    pub keys: Vec<String>,
    pub estimand: ComparisonEstimand,
    pub ratio: Option<u32>,
    pub min_ratio: Option<u32>,
    pub fallbacks: Option<Vec<u32>>,
    pub birth_date_window_days: Option<u32>,
    pub caliper: Option<Caliper>,
    pub comparator_eligibility: Option<ComparatorEligibility>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Design {
    Standardised,
    ExactMatched,
    RiskSetMatched,
}

impl Design {
    /// Whether the design matches comparators to each exposed person.
    #[must_use]
    pub const fn is_matched(self) -> bool {
        matches!(self, Self::ExactMatched | Self::RiskSetMatched)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonEstimand {
    Att,
}

/// A caliper on a matching variable. Its `missing` rule is a word that v0
/// does not yet close into a vocabulary.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Caliper {
    pub on: String,
    pub years: f64,
    pub missing: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparatorEligibility {
    CensorAtDiagnosis,
}

/// `[time]`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Time {
    pub axis: Axis,
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub competing: Vec<ExitReason>,
    pub censoring: Vec<ExitReason>,
    pub reporting_sets: Option<ReportingSets>,
    /// The points at which an estimand drawn as a curve is read, from
    /// version 0.2.
    pub curve_grid: Option<Grid>,
}

/// Points on the time axis from `from` to `to`, `step` apart.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub from: f64,
    pub to: f64,
    #[serde(default = "one")]
    pub step: f64,
}

const fn one() -> f64 {
    1.0
}

impl Grid {
    /// The points of the grid, `from` first. The reader checks that `to` is
    /// a whole number of steps from `from`.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the reader checks that the number of steps is a whole number"
    )]
    pub fn points(&self) -> Vec<f64> {
        let steps = ((self.to - self.from) / self.step).round() as u64;
        (0..=steps)
            .map(|i| self.from + i as f64 * self.step)
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    AttainedAge,
    EventTime,
    YearsSinceIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitReason {
    Death,
    Emigration,
    EndOfCoverage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportingSets {
    ObservedInFull,
    AllCohorts,
}

/// `[inference]`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Inference {
    pub method: InferenceMethod,
    pub cluster: Cluster,
    pub replicates: u32,
    pub root_seed: u64,
    pub interval: IntervalRule,
    pub level: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceMethod {
    Bootstrap,
    BayesianClusterBootstrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Cluster {
    Family,
    MatchedSet,
    Person,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalRule {
    Percentile,
}

/// `[disclosure]`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Disclosure {
    pub hosts: Vec<Host>,
    pub min_cell: u32,
}

/// A host whose rules decide what may leave its server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Host {
    /// Statistics Denmark.
    Dst,
    /// The Danish Health Data Authority.
    Sds,
}

/// `[arms.<name>]`: the specification with the keys of `set` changed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Arm {
    pub purpose: String,
    /// Dotted paths into the specification and their values in the arm.
    pub set: BTreeMap<String, toml::Value>,
    /// The estimands the arm runs, all when absent.
    pub estimands: Option<ArmEstimands>,
}

/// Which estimands an arm runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmEstimands {
    /// The estimands declared `headline = true`.
    Headline,
    Named(Vec<String>),
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawArm {
    pub purpose: String,
    pub set: toml::Table,
    pub estimands: Option<ArmEstimands>,
}

// --- number-or-word values ---------------------------------------------------

/// Deserialises a value that is a number or one fixed word.
struct NumberOrWord<T> {
    word: &'static str,
    expecting: &'static str,
    number: fn(f64) -> Result<T, String>,
    integer: fn(i64) -> Result<T, String>,
    named: T,
}

impl<T> Visitor<'_> for NumberOrWord<T> {
    type Value = T;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.expecting)
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<T, E> {
        (self.integer)(value).map_err(E::custom)
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<T, E> {
        let value = i64::try_from(value).map_err(|_| E::custom("number out of range"))?;
        self.visit_i64(value)
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<T, E> {
        (self.number)(value).map_err(E::custom)
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<T, E> {
        if value == self.word {
            Ok(self.named)
        } else {
            Err(E::invalid_value(de::Unexpected::Str(value), &self))
        }
    }
}

impl<'de> Deserialize<'de> for StartAge {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(NumberOrWord {
            word: "any",
            expecting: "an age or \"any\"",
            number: |age| Ok(StartAge::Age(age)),
            #[expect(clippy::cast_precision_loss, reason = "an age is far below 2^53")]
            integer: |age| Ok(StartAge::Age(age as f64)),
            named: StartAge::Any,
        })
    }
}

impl Serialize for StartAge {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Age(age) => serializer.serialize_f64(*age),
            Self::Any => serializer.serialize_str("any"),
        }
    }
}

impl<'de> Deserialize<'de> for LastYear {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(NumberOrWord {
            word: "data",
            expecting: "a year or \"data\"",
            number: |year| Err(format!("{year} is not a year")),
            integer: |year| {
                i32::try_from(year)
                    .map(LastYear::Year)
                    .map_err(|_| format!("{year} is not a year"))
            },
            named: LastYear::Data,
        })
    }
}

impl Serialize for LastYear {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Year(year) => serializer.serialize_i32(*year),
            Self::Data => serializer.serialize_str("data"),
        }
    }
}

impl<'de> Deserialize<'de> for ArmEstimands {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Names;
        impl<'de> Visitor<'de> for Names {
            type Value = ArmEstimands;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"headline\" or a list of estimand names")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<ArmEstimands, E> {
                if value == "headline" {
                    Ok(ArmEstimands::Headline)
                } else {
                    Err(E::invalid_value(de::Unexpected::Str(value), &self))
                }
            }

            fn visit_seq<A: de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<ArmEstimands, A::Error> {
                let mut names = Vec::new();
                while let Some(name) = seq.next_element::<String>()? {
                    names.push(name);
                }
                Ok(ArmEstimands::Named(names))
            }
        }
        deserializer.deserialize_any(Names)
    }
}

impl Serialize for ArmEstimands {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Headline => serializer.serialize_str("headline"),
            Self::Named(names) => names.serialize(serializer),
        }
    }
}
