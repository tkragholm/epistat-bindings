//! `[outcomes.<name>]`: the keys every outcome has, and the options of the
//! register builder it names.
//!
//! Each builder takes its own options and refuses any other. From version
//! 0.1, `[builders.<group>.<name>]` sets a builder's options for the whole
//! study, such as `[builders.labour_status.socio13]`, and an outcome's own
//! option overrides the study's for that outcome. An option set in neither
//! place takes the builder's default.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{at, typed};
use crate::error::{Error, Result};

/// One outcome.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Outcome {
    pub kind: OutcomeKind,
    pub builder: Builder,
    /// The event the builder returns that the outcome reads, for an event.
    pub event: Option<String>,
    /// The states it reads, for a state outcome.
    pub states: Vec<String>,
    /// The measures it reads, for an amount.
    pub measures: Vec<String>,
    /// Points on the time axis the outcome is reported at.
    pub reported_at: Vec<f64>,
    /// The point of `reported_at` that is primary, when the others are
    /// secondary.
    pub primary_at: Option<f64>,
    pub role: Role,
    pub enabled: bool,
    /// How a state outcome's stays read a return after a gap in another
    /// state, from version 0.4; absent, such a return is refused.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gaps: Option<Gaps>,
    pub options: BuilderOptions,
}

/// How a return after a gap in follow-up, in another state than the one
/// left, is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Gaps {
    /// The stays are refused.
    Refuse,
    /// The return is a new entry into the risk set of the state returned
    /// in, at the time of the return.
    DelayedEntry,
}

impl Gaps {
    /// The value of the parameter `gaps` of a call.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Refuse => "refuse",
            Self::DelayedEntry => "delayed_entry",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeKind {
    Event,
    State,
    Amount,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Primary,
    Secondary,
}

/// The register semantics an outcome is built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub enum Builder {
    /// Enrolment and completion from KOTRE and UDDF.
    #[serde(rename = "education.kotre_uddf")]
    EducationKotreUddf,
    /// Yearly labour-market status from SOCIO13.
    #[serde(rename = "labour_status.socio13")]
    LabourStatusSocio13,
    /// Weekly participation states from DREAM.
    #[serde(rename = "labour_status.dream")]
    LabourStatusDream,
    /// Personal income from IND.
    #[serde(rename = "income.ind")]
    IncomeInd,
    /// Family income from FAIK, from version 0.5.
    #[serde(rename = "income.faik")]
    IncomeFaik,
    /// Direct health-care costs.
    #[serde(rename = "costs.direct")]
    CostsDirect,
    /// Death and emigration, the first exit from the population, from
    /// version 0.7. The exit an outcome reads is its event, and no longer
    /// censoring or a competing event.
    #[serde(rename = "population.exits")]
    PopulationExits,
}

impl Builder {
    /// The outcome kinds the builder returns.
    const fn kinds(self) -> &'static [OutcomeKind] {
        match self {
            Self::EducationKotreUddf | Self::LabourStatusSocio13 => {
                &[OutcomeKind::Event, OutcomeKind::State]
            }
            Self::PopulationExits => &[OutcomeKind::Event],
            Self::LabourStatusDream => &[OutcomeKind::State],
            Self::IncomeInd | Self::IncomeFaik | Self::CostsDirect => &[OutcomeKind::Amount],
        }
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::EducationKotreUddf => "education.kotre_uddf",
            Self::LabourStatusSocio13 => "labour_status.socio13",
            Self::LabourStatusDream => "labour_status.dream",
            Self::IncomeInd => "income.ind",
            Self::IncomeFaik => "income.faik",
            Self::CostsDirect => "costs.direct",
            Self::PopulationExits => "population.exits",
        }
    }
}

/// The options of an outcome's builder.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum BuilderOptions {
    /// The builder takes no options.
    None {},
    Socio13(Socio13Options),
    Income(IncomeOptions),
}

/// How SOCIO13 and enrolment make a year's labour-market status.
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Socio13Options {
    #[serde(default)]
    pub residual: Residual,
    #[serde(default)]
    pub preparatory_programmes: PreparatoryProgrammes,
    #[serde(default)]
    pub student_code: StudentCode,
    #[serde(default)]
    pub enrolment_reference: EnrolmentReference,
}

/// What counts as outside education and work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Residual {
    /// Every year not in education or work.
    #[default]
    Negative,
    /// Only years an occupation code places outside education and work.
    PositiveCodes,
}

/// How a year enrolled only in a preparatory programme is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PreparatoryProgrammes {
    #[default]
    Education,
    ByOccupationCode,
}

/// How a year coded as a student, with no enrolment, is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StudentCode {
    #[default]
    Education,
    InactiveOther,
}

/// Which enrolment puts a calendar year in education: any spell that touches
/// it, or a spell that covers one day of it, written `MM-DD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnrolmentReference {
    #[default]
    AnyOverlap,
    Day {
        month: u8,
        day: u8,
    },
}

impl<'de> Deserialize<'de> for EnrolmentReference {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        if text == "any_overlap" {
            return Ok(Self::AnyOverlap);
        }
        parse_day(&text).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "expected \"any_overlap\" or a day of the year as MM-DD, found \"{text}\""
            ))
        })
    }
}

impl Serialize for EnrolmentReference {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::AnyOverlap => serializer.serialize_str("any_overlap"),
            Self::Day { month, day } => serializer.serialize_str(&format!("{month:02}-{day:02}")),
        }
    }
}

/// `MM-DD` as a day that every year has, so 02-29 is refused.
fn parse_day(text: &str) -> Option<EnrolmentReference> {
    let (month, day) = text.split_once('-')?;
    if month.len() != 2 || day.len() != 2 {
        return None;
    }
    let month: u8 = month.parse().ok()?;
    let day: u8 = day.parse().ok()?;
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => 28,
        _ => return None,
    };
    (1..=days)
        .contains(&day)
        .then_some(EnrolmentReference::Day { month, day })
}

/// How calendar-year income makes the income of a year of life.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IncomeOptions {
    #[serde(default)]
    pub allocation: Allocation,
    #[serde(default = "yes")]
    pub full_years_only: bool,
}

const fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Allocation {
    /// Each calendar year by the share of the year of life it covers.
    #[default]
    Weighted,
    /// The calendar year most of the year of life falls in.
    DominantYear,
}

/// The keys every outcome has.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Common {
    kind: OutcomeKind,
    builder: Builder,
    event: Option<String>,
    #[serde(default)]
    states: Vec<String>,
    #[serde(default)]
    measures: Vec<String>,
    #[serde(default)]
    reported_at: Vec<f64>,
    primary_at: Option<f64>,
    role: Role,
    #[serde(default = "yes")]
    enabled: bool,
    gaps: Option<Gaps>,
}

const COMMON: [&str; 10] = [
    "kind",
    "builder",
    "event",
    "states",
    "measures",
    "reported_at",
    "primary_at",
    "role",
    "enabled",
    "gaps",
];

/// The study-level options of each builder, from `[builders]`.
pub(super) struct StudyOptions {
    /// The options as written, which an outcome's own options override.
    pub raw: BTreeMap<Builder, toml::Table>,
    /// The options read, with the builder's defaults filled in.
    pub read: BTreeMap<String, BuilderOptions>,
}

/// Reads `[builders]`, whose tables are named by the builder, as
/// `[builders.labour_status.socio13]`.
pub(super) fn read_builders(table: toml::Table) -> Result<StudyOptions> {
    let mut out = StudyOptions {
        raw: BTreeMap::new(),
        read: BTreeMap::new(),
    };
    for (group, names) in table {
        let toml::Value::Table(names) = names else {
            return Err(Error::spec(
                &at("builders", &group),
                "expected a table of builders",
            ));
        };
        for (name, options) in names {
            let full = format!("{group}.{name}");
            let path = format!("builders.{full}");
            let builder: Builder = typed(toml::Value::String(full.clone()), &path)
                .map_err(|_| Error::spec(&path, format!("there is no builder \"{full}\"")))?;
            let toml::Value::Table(options) = options else {
                return Err(Error::spec(
                    &path,
                    "expected a table of the builder's options",
                ));
            };
            out.read
                .insert(full, options_for(builder, options.clone(), &path)?);
            out.raw.insert(builder, options);
        }
    }
    Ok(out)
}

/// Reads one outcome table, at `path`, with the study's builder options
/// under its own.
pub(super) fn read(table: toml::Table, path: &str, study: &StudyOptions) -> Result<Outcome> {
    let (common, own): (toml::Table, toml::Table) = table
        .into_iter()
        .partition(|(key, _)| COMMON.contains(&key.as_str()));
    let common: Common = typed(toml::Value::Table(common), path)?;
    let mut options = study.raw.get(&common.builder).cloned().unwrap_or_default();
    options.extend(own);
    let options = options_for(common.builder, options, path)?;
    if !common.builder.kinds().contains(&common.kind) {
        return Err(Error::spec(
            &at(path, "kind"),
            format!(
                "builder {} does not return {} outcomes",
                common.builder.name(),
                kind_name(common.kind)
            ),
        ));
    }
    Ok(Outcome {
        kind: common.kind,
        builder: common.builder,
        event: common.event,
        states: common.states,
        measures: common.measures,
        reported_at: common.reported_at,
        primary_at: common.primary_at,
        role: common.role,
        enabled: common.enabled,
        gaps: common.gaps,
        options,
    })
}

/// The options of `builder` from `options`, at `path`.
fn options_for(builder: Builder, options: toml::Table, path: &str) -> Result<BuilderOptions> {
    Ok(match builder {
        Builder::LabourStatusSocio13 => {
            BuilderOptions::Socio13(builder_options(options, path, builder)?)
        }
        Builder::IncomeInd | Builder::IncomeFaik => {
            BuilderOptions::Income(builder_options(options, path, builder)?)
        }
        Builder::EducationKotreUddf
        | Builder::LabourStatusDream
        | Builder::CostsDirect
        | Builder::PopulationExits => {
            if let Some(key) = options.keys().next() {
                return Err(Error::spec(
                    &at(path, key),
                    format!("builder {} takes no options", builder.name()),
                ));
            }
            BuilderOptions::None {}
        }
    })
}

/// A builder's options, refusing any it does not take.
fn builder_options<T: serde::de::DeserializeOwned>(
    options: toml::Table,
    path: &str,
    builder: Builder,
) -> Result<T> {
    typed(toml::Value::Table(options), path).map_err(|error| Error {
        message: format!(
            "{} (an option of builder {})",
            error.message,
            builder.name()
        ),
        ..error
    })
}

pub(super) const fn kind_name(kind: OutcomeKind) -> &'static str {
    match kind {
        OutcomeKind::Event => "event",
        OutcomeKind::State => "state",
        OutcomeKind::Amount => "amount",
    }
}

/// Checks an outcome against the time axis and its kind.
pub(super) fn check(outcome: &Outcome, path: &str, start: f64, end: f64) -> Result<()> {
    let needs = |key: &str, present: bool| -> Result<()> {
        if present {
            Ok(())
        } else {
            Err(Error::spec(
                &at(path, key),
                format!("a {} outcome needs {key}", kind_name(outcome.kind)),
            ))
        }
    };
    let refuses = |key: &str, present: bool| -> Result<()> {
        if present {
            Err(Error::spec(
                &at(path, key),
                format!("a {} outcome does not take {key}", kind_name(outcome.kind)),
            ))
        } else {
            Ok(())
        }
    };
    match outcome.kind {
        OutcomeKind::Event => {
            refuses("gaps", outcome.gaps.is_some())?;
            needs("event", outcome.event.is_some())?;
            refuses("states", !outcome.states.is_empty())?;
            refuses("measures", !outcome.measures.is_empty())?;
        }
        OutcomeKind::State => {
            refuses("event", outcome.event.is_some())?;
            refuses("measures", !outcome.measures.is_empty())?;
            if outcome.enabled {
                needs("states", !outcome.states.is_empty())?;
            }
        }
        OutcomeKind::Amount => {
            refuses("gaps", outcome.gaps.is_some())?;
            refuses("event", outcome.event.is_some())?;
            refuses("states", !outcome.states.is_empty())?;
            if outcome.enabled {
                needs("measures", !outcome.measures.is_empty())?;
            }
        }
    }
    if outcome.enabled && outcome.reported_at.is_empty() {
        return Err(Error::spec(
            &at(path, "reported_at"),
            "an enabled outcome is reported at one point or more",
        ));
    }
    for (i, &point) in outcome.reported_at.iter().enumerate() {
        if !(start..=end).contains(&point) {
            return Err(Error::spec(
                &format!("{}[{i}]", at(path, "reported_at")),
                format!("{point} is outside the time axis, {start} to {end}"),
            ));
        }
    }
    if let Some(primary) = outcome.primary_at
        && !outcome.reported_at.contains(&primary)
    {
        return Err(Error::spec(
            &at(path, "primary_at"),
            format!("{primary} is not one of reported_at"),
        ));
    }
    Ok(())
}
