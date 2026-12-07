//! The study specification: what a study declares, read from TOML into typed
//! values and checked before anything runs.
//!
//! [`read`] parses a specification, checks every table and every reference
//! between tables, and checks each arm by applying its changes and reading the
//! result as a specification of its own. An error names the dotted path of the
//! key it is about, such as `exposure.window.start_age`.
//!
//! # Versions
//!
//! `[spec] version` is `"MAJOR"` or `"MAJOR.MINOR"`. A minor version adds keys
//! and a major version may remove or change them. This reader reads major
//! version 0 up to minor version [`MINOR`], and refuses a file written for a
//! later minor version rather than ignoring keys it does not know. A key added
//! in a minor version is refused in a file that declares an earlier one.
//!
//! Version 0.1 adds two things: `[builders.<group>.<name>]`, a builder's
//! options for the whole study, which an outcome's own options override; and
//! `headline = true` on an estimand, which makes it one of the estimands an
//! arm's `estimands = "headline"` runs.
//!
//! Version 0.2 adds:
//!
//! - `[time] curve_grid`, the points at which an estimand drawn as a curve is
//!   read;
//! - markers of kind `diagnosis`, with `categories`, `otherwise` and
//!   `diagnosis_positions`;
//! - the estimand kinds `heterogeneity` and `equity`;
//! - `statistics`, `profile_ages` and `cumulative` on a `mean_difference`;
//! - `states` and `ages` on a `rank_sets`, which with them ranks state
//!   outcomes;
//! - `by` and `replicates` on a `school_absence`.
//!
//! From version 0.2 a `rank_sets` must name the column it ranks in `by`;
//! before, one without it is planned as a call that does not run.
//!
//! Version 0.3 adds the keys that let four kinds run:
//!
//! - `transitions` and `landmarks` on a `markov_test`;
//! - `outcomes`, `states`, `measures`, `age`, `mediator`, `mediator_age` and
//!   `replicates` on a `kitagawa`, which with them names its own values
//!   rather than refining another estimand with `of`;
//! - `outcomes`, `states`, `measures`, `ages`, `specifications` and
//!   `replicates` on a `within_family`, likewise;
//! - `by`, `values`, `pools`, `contrasts` and `replicates` on a
//!   `negative_control`.
//!
//! An estimand of these kinds without its version 0.3 keys is planned as a
//! call that does not run.
//!
//! Version 0.4 adds `gaps` on a state outcome: `"delayed_entry"` reads a
//! return after a gap in another state as a new entry into the risk set at
//! the return, and `"refuse"`, as without the key, refuses such stays.
//!
//! Version 0.5 adds:
//!
//! - `interactions` on a `risk_difference` that refines another, each the
//!   risk difference at level `low` of axis `by` minus that at level `high`;
//! - `indicators` on a `within_family`, each 1 where a measure of an amount
//!   outcome is at most `at_most`, and `sample` and `values` on each of its
//!   `specifications`, the rows and the values and ages a model is fitted
//!   to;
//! - `draws`, `adequacy` and `definition` on a `concordance`: the first
//!   comparison's draws, the thresholds of an adequate classification, and
//!   a second comparison of other case definitions with the same reference;
//! - the builder `income.faik`, family income, an amount builder with the
//!   options of `income.ind`.
//!
//! Version 0.6 adds `ages` on an estimand of a kind that has no section of
//! its own here, each age a call of its own with that reporting age.
//!
//! Version 0.7 adds on a `risk_difference`:
//!
//! - `ages`, the ages every reporting set is read at;
//! - `slice`, the name of its calls' seeds;
//! - `samples`, groups of people the caller selects and weighs, each a cell
//!   of one frame with a column `sample`;
//!
//! and on an `equity` without `states`, `outcomes`, the event outcomes it
//! keeps of the estimand it refines, and `ages`; and on a `mean_difference`,
//! `ages`, in place of the outcome's `reported_at`, and `slice`; and on a
//! `heterogeneity`, `slice` and `own_weights`, for levels that are samples
//! with weights of their own. It adds the
//! builder `population.exits`, death and emigration, an event builder. And in
//! the `slice` of an estimand of a kind that has no section of its own,
//! `{outcome}` and `{age}` are replaced by those of each call.
//!
//! Version 0.8 adds on a `state_occupation`:
//!
//! - `ages`, the ages read in place of the outcome's `reported_at`;
//! - `slice` and `time_in_state_slice`, the names of the seeds of the
//!   occupation and of the time in state, so that two estimands over one
//!   outcome draw streams of their own;
//!
//! and on a `kitagawa`, `mediator_columns`, columns of the frame split over
//! in place of a state outcome at an age, and `ages`, each a split of its
//! own.
//!
//! Version 0.9 adds the kind `hazard_ratio`.
//!
//! Version 0.10 adds the kind `missed_exposure`. The minor version is a number
//! of its own, so 0.10 comes after 0.9 and is not 0.1.

mod estimands;
mod outcomes;
mod schema;

use std::collections::BTreeMap;
use std::fmt;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize, Serializer};

pub use estimands::{
    Absorbing, Adequacy, AlsoReport, Concordance, CumulativeIncidenceEstimator,
    DefinitionComparison, Distance, Equity, Estimand, Generic, Heterogeneity, Indicator,
    Interaction, Kitagawa, Margin, MarkovTest, MeanDifference, NegativeControl,
    NegativeControlMeasure, Of, RankSets, RiskDifference, STANDARDISED_POOL, Scale, SchoolAbsence,
    SequenceTypology, Specification, StateOccupation, StateOccupationEstimator, Statistic,
    WeightsRecomputed, WithinFamily,
};
pub use outcomes::{
    Allocation, Builder, BuilderOptions, EnrolmentReference, Gaps, IncomeOptions, Outcome,
    OutcomeKind, PreparatoryProgrammes, Residual, Role, Socio13Options, StudentCode,
};
pub use schema::{
    AgeRange, AgeRule, Arm, ArmEstimands, Axis, Caliper, Category, Cluster, ComparatorEligibility,
    Comparison, ComparisonEstimand, Confirmation, ConfirmationRule, ContactTypes, Currency, Design,
    DiagnosisPosition, Disclosure, Eligibility, EntryYears, ExitReason, Exposure, Grid, Host,
    Index, Inference, InferenceMethod, IntervalRule, LastYear, Lookback, Marker, MarkerKind,
    Phenotype, Population, ReportingSets, Source, StartAge, Study, Time, Units, Window,
    WindowGroup, YearRange,
};

use crate::error::{Error, Result};
use schema::RawArm;

/// The major version this reader reads.
pub const MAJOR: u32 = 0;
/// The last minor version of [`MAJOR`] this reader knows.
pub const MINOR: u32 = 10;

/// The version a specification declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Version {
    pub major: u32,
    pub minor: Option<u32>,
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.minor {
            Some(minor) => write!(f, "{}.{minor}", self.major),
            None => write!(f, "{}", self.major),
        }
    }
}

impl Version {
    /// Whether the version is at least `0.minor`.
    #[must_use]
    pub fn has_minor(self, minor: u32) -> bool {
        self.minor.unwrap_or(0) >= minor
    }
}

impl Serialize for Version {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

/// A study specification, checked.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Spec {
    pub version: Version,
    pub study: Study,
    pub units: Units,
    pub population: Population,
    pub exposure: Exposure,
    pub markers: BTreeMap<String, Marker>,
    pub comparison: Comparison,
    pub time: Time,
    /// The study-level options of each builder, by the builder's name.
    pub builders: BTreeMap<String, BuilderOptions>,
    pub outcomes: BTreeMap<String, Outcome>,
    pub estimands: BTreeMap<String, Estimand>,
    /// The estimands declared headline, which `estimands = "headline"` runs.
    pub headline: Vec<String>,
    pub inference: Inference,
    pub disclosure: Disclosure,
    pub arms: BTreeMap<String, Arm>,
    /// The arm this specification is, after its changes were applied.
    pub arm: Option<String>,
    #[serde(skip)]
    source: toml::Table,
}

/// The tables of a specification file, before the outcomes and estimands are
/// read by their builder and kind.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    #[serde(rename = "spec")]
    _spec: SpecTable,
    study: Study,
    units: Units,
    population: Population,
    exposure: Exposure,
    #[serde(default)]
    markers: BTreeMap<String, Marker>,
    comparison: Comparison,
    time: Time,
    #[serde(default)]
    builders: toml::Table,
    outcomes: BTreeMap<String, toml::Table>,
    estimands: BTreeMap<String, toml::Table>,
    inference: Inference,
    disclosure: Disclosure,
    #[serde(default)]
    arms: BTreeMap<String, RawArm>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecTable {
    // Read and checked by `version` before the document.
    #[serde(rename = "version")]
    _version: String,
}

/// Reads and checks a specification from its TOML text.
///
/// # Errors
///
/// [`Kind::Spec`](crate::error::Kind::Spec) naming the key, for TOML that does
/// not parse, a version this reader does not read, an unknown key, a value
/// outside its vocabulary or domain, a reference to an outcome, estimand or
/// marker that does not exist, and an arm whose changes do not give a valid
/// specification. [`Kind::Unsupported`](crate::error::Kind::Unsupported) for
/// an estimand kind that v0 names without specifying.
pub fn read(text: &str) -> Result<Spec> {
    let table: toml::Table = toml::from_str(text)
        .map_err(|error| Error::spec("", format!("not valid TOML: {error}")))?;
    from_table(table, true)
}

impl Spec {
    /// The specification of arm `name`: this one with the arm's keys changed,
    /// checked as a specification of its own. It has no arms.
    ///
    /// # Errors
    ///
    /// [`Kind::Spec`](crate::error::Kind::Spec) when there is no such arm.
    pub fn arm(&self, name: &str) -> Result<Self> {
        let Some(arm) = self.arms.get(name) else {
            return Err(Error::spec(
                "arms",
                format!(
                    "there is no arm \"{name}\"; the arms are {}",
                    names(&self.arms)
                ),
            ));
        };
        let table = apply(&self.source, name, &arm.set)?;
        let mut spec = from_table(table, false)?;
        spec.arm = Some(name.to_owned());
        Ok(spec)
    }

    /// The names of the estimands arm `name` runs.
    ///
    /// # Errors
    ///
    /// [`Kind::Spec`](crate::error::Kind::Spec) when there is no such arm, or
    /// the arm runs the headline estimands of a version 0.0 specification,
    /// which does not declare them.
    pub fn arm_estimands(&self, name: &str) -> Result<Vec<String>> {
        let Some(arm) = self.arms.get(name) else {
            return Err(Error::spec(
                "arms",
                format!(
                    "there is no arm \"{name}\"; the arms are {}",
                    names(&self.arms)
                ),
            ));
        };
        match &arm.estimands {
            None => Ok(self.estimands.keys().cloned().collect()),
            Some(ArmEstimands::Named(names)) => Ok(names.clone()),
            Some(ArmEstimands::Headline) if self.version.has_minor(1) => Ok(self.headline.clone()),
            Some(ArmEstimands::Headline) => Err(Error::spec(
                &format!("arms.{name}.estimands"),
                "a version 0.0 specification does not declare its headline estimands; declare \
                 them with headline = true in version 0.1",
            )),
        }
    }

    /// The specification as JSON, for the Python and R layers.
    #[must_use]
    #[expect(clippy::missing_panics_doc, reason = "plain data always serialises")]
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a specification is plain data")
    }
}

fn names<T>(map: &BTreeMap<String, T>) -> String {
    map.keys()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Reads a parsed specification. The arms are read and checked when
/// `with_arms`, and dropped otherwise, which is how an arm's own
/// specification is read.
fn from_table(mut table: toml::Table, with_arms: bool) -> Result<Spec> {
    let version = version(&table)?;
    if !with_arms {
        table.remove("arms");
    }
    for (path, minor) in added_keys(&table) {
        if !version.has_minor(minor) {
            return Err(Error::spec(
                &path,
                format!("needs specification version 0.{minor}"),
            ));
        }
    }
    if version.has_minor(2) {
        for (path, estimand) in tables_of(&table, "estimands") {
            let ranks = estimand.get("kind").and_then(toml::Value::as_str) == Some("rank_sets");
            if ranks && !estimand.contains_key("by") {
                return Err(Error::spec(
                    &format!("estimands.{path}.by"),
                    "names the column whose levels are ranked, and is required from \
                     specification version 0.2",
                ));
            }
        }
    }
    let document: Document = typed(toml::Value::Table(table.clone()), "")?;
    let builders = outcomes::read_builders(document.builders)?;
    let outcomes = document
        .outcomes
        .into_iter()
        .map(|(name, t)| {
            let path = format!("outcomes.{name}");
            outcomes::read(t, &path, &builders).map(|outcome| (name, outcome))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut headline = Vec::new();
    let estimands = document
        .estimands
        .into_iter()
        .map(|(name, mut t)| {
            let path = format!("estimands.{name}");
            if let Some(flag) = t.remove("headline") {
                let key = at(&path, "headline");
                match flag.as_bool() {
                    Some(true) => headline.push(name.clone()),
                    Some(false) => {}
                    None => return Err(Error::spec(&key, "expected true or false")),
                }
            }
            estimands::read(t, &path).map(|estimand| (name, estimand))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let arms = document
        .arms
        .into_iter()
        .map(|(name, raw)| {
            let arm = Arm {
                purpose: raw.purpose,
                set: raw.set.into_iter().collect(),
                estimands: raw.estimands,
            };
            (name, arm)
        })
        .collect();
    let spec = Spec {
        version,
        study: document.study,
        units: document.units,
        population: document.population,
        exposure: document.exposure,
        markers: document.markers,
        comparison: document.comparison,
        time: document.time,
        builders: builders.read,
        outcomes,
        estimands,
        headline,
        inference: document.inference,
        disclosure: document.disclosure,
        arms,
        arm: None,
        source: table,
    };
    check(&spec)?;
    Ok(spec)
}

/// The named tables under `key` of `table`, such as each estimand.
fn tables_of<'a>(table: &'a toml::Table, key: &str) -> Vec<(&'a String, &'a toml::Table)> {
    table
        .get(key)
        .and_then(toml::Value::as_table)
        .map_or_else(Vec::new, |inner| {
            inner
                .iter()
                .filter_map(|(name, value)| value.as_table().map(|t| (name, t)))
                .collect()
        })
}

/// The keys of `table` that a minor version added, each with that version.
fn added_keys(table: &toml::Table) -> Vec<(String, u32)> {
    let tables = |key: &str| tables_of(table, key);
    let mut found = Vec::new();
    if table
        .get("builders")
        .and_then(toml::Value::as_table)
        .is_some_and(|builders| !builders.is_empty())
    {
        found.push(("builders".to_owned(), 1));
    }
    if table
        .get("time")
        .and_then(toml::Value::as_table)
        .is_some_and(|time| time.contains_key("curve_grid"))
    {
        found.push(("time.curve_grid".to_owned(), 2));
    }
    if table
        .get("builders")
        .and_then(|b| b.get("income"))
        .and_then(toml::Value::as_table)
        .is_some_and(|income| income.contains_key("faik"))
    {
        found.push(("builders.income.faik".to_owned(), 5));
    }
    for (name, outcome) in tables("outcomes") {
        if outcome.contains_key("gaps") {
            found.push((format!("outcomes.{name}.gaps"), 4));
        }
        if outcome.get("builder").and_then(toml::Value::as_str) == Some("income.faik") {
            found.push((format!("outcomes.{name}.builder"), 5));
        }
        if outcome.get("builder").and_then(toml::Value::as_str) == Some("population.exits") {
            found.push((format!("outcomes.{name}.builder"), 7));
        }
    }
    for (name, marker) in tables("markers") {
        if marker.get("kind").and_then(toml::Value::as_str) == Some("diagnosis") {
            found.push((format!("markers.{name}.kind"), 2));
        }
        for key in ["categories", "otherwise", "diagnosis_positions"] {
            if marker.contains_key(key) {
                found.push((format!("markers.{name}.{key}"), 2));
            }
        }
    }
    for (name, estimand) in tables("estimands") {
        let path = format!("estimands.{name}");
        if estimand.contains_key("headline") {
            found.push((at(&path, "headline"), 1));
        }
        let (keys, minor): (&[&str], u32) = match estimand.get("kind").and_then(toml::Value::as_str)
        {
            Some("heterogeneity" | "equity") => {
                found.push((at(&path, "kind"), 2));
                (&[], 2)
            }
            Some("mean_difference") => (&["statistics", "profile_ages", "cumulative"], 2),
            Some("rank_sets") => (&["states", "ages"], 2),
            Some("school_absence") => (&["by", "replicates"], 2),
            Some("markov_test") => (&["transitions", "landmarks"], 3),
            Some("kitagawa") => (
                &[
                    "outcomes",
                    "states",
                    "measures",
                    "age",
                    "mediator",
                    "mediator_age",
                    "replicates",
                ],
                3,
            ),
            Some("within_family") => (
                &[
                    "outcomes",
                    "states",
                    "measures",
                    "ages",
                    "specifications",
                    "replicates",
                ],
                3,
            ),
            Some("negative_control") => (&["by", "values", "pools", "contrasts", "replicates"], 3),
            _ => (&[], 2),
        };
        for key in keys {
            if estimand.contains_key(*key) {
                found.push((at(&path, key), minor));
            }
        }
        let kind = estimand.get("kind").and_then(toml::Value::as_str);
        if kind.is_some_and(|k| estimands::is_generic(k) && !estimands::takes(k, "ages"))
            && estimand.contains_key("ages")
        {
            found.push((at(&path, "ages"), 6));
        }
        if kind.is_some_and(estimands::is_generic)
            && estimand
                .get("slice")
                .and_then(toml::Value::as_str)
                .is_some_and(|slice| slice.contains("{outcome}") || slice.contains("{age}"))
        {
            found.push((at(&path, "slice"), 7));
        }
        let latest: &[&str] = match kind {
            Some("risk_difference") => &["ages", "slice", "samples"],
            Some("mean_difference") => &["ages", "slice"],
            Some("heterogeneity") => &["own_weights", "slice"],
            Some("equity") if !estimand.contains_key("states") => &["outcomes", "ages"],
            _ => &[],
        };
        for key in latest {
            if estimand.contains_key(*key) {
                found.push((at(&path, key), 7));
            }
        }
        if matches!(
            kind,
            Some("balance" | "incidence_curves" | "rescale" | "totals")
        ) {
            found.push((at(&path, "kind"), 8));
        }
        if kind == Some("hazard_ratio") {
            found.push((at(&path, "kind"), 9));
        }
        if kind == Some("missed_exposure") {
            found.push((at(&path, "kind"), 10));
        }
        let newest: &[&str] = match kind {
            Some("state_occupation") => &["ages", "slice", "time_in_state_slice"],
            Some("kitagawa") => &["mediator_columns", "ages"],
            Some("descriptives") => &["weight"],
            Some("mean_contrasts") => &["unit"],
            Some("combine") => &["scales"],
            _ => &[],
        };
        for key in newest {
            if estimand.contains_key(*key) {
                found.push((at(&path, key), 8));
            }
        }
        let later: &[&str] = match kind {
            Some("risk_difference") => &["interactions"],
            Some("within_family") => &["indicators"],
            Some("concordance") => &["draws", "adequacy", "definition"],
            _ => &[],
        };
        for key in later {
            if estimand.contains_key(*key) {
                found.push((at(&path, key), 5));
            }
        }
        if kind == Some("within_family")
            && let Some(models) = estimand
                .get("specifications")
                .and_then(toml::Value::as_array)
        {
            for (i, model) in models.iter().enumerate() {
                for key in ["sample", "values"] {
                    if model.as_table().is_some_and(|t| t.contains_key(key)) {
                        found.push((format!("{path}.specifications[{i}].{key}"), 5));
                    }
                }
            }
        }
    }
    found
}

/// The version of `[spec]`, checked against what this reader reads.
fn version(table: &toml::Table) -> Result<Version> {
    let path = "spec.version";
    let Some(value) = table.get("spec").and_then(|spec| spec.get("version")) else {
        return Err(Error::spec(
            path,
            "missing; a specification declares its version",
        ));
    };
    let Some(text) = value.as_str() else {
        return Err(Error::spec(path, "expected a string such as \"0\""));
    };
    let malformed = || Error::spec(path, format!("\"{text}\" is not MAJOR or MAJOR.MINOR"));
    let (major, minor) = match text.split_once('.') {
        Some((major, minor)) => (major, Some(minor)),
        None => (text, None),
    };
    let major: u32 = major.parse().map_err(|_| malformed())?;
    let minor: Option<u32> = minor
        .map(|minor| minor.parse().map_err(|_| malformed()))
        .transpose()?;
    let version = Version { major, minor };
    if major != MAJOR || minor.unwrap_or(0) > MINOR {
        return Err(Error::spec(
            path,
            format!(
                "version {version} is not read by this reader, which reads major version \
                 {MAJOR} up to minor version {MINOR}"
            ),
        ));
    }
    Ok(version)
}

/// `value` as a `T`, with an error naming the key under `path`.
pub(crate) fn typed<T: DeserializeOwned>(value: toml::Value, path: &str) -> Result<T> {
    serde_path_to_error::deserialize(value).map_err(|error| {
        let inner = error.path().to_string();
        let here = if inner == "." { String::new() } else { inner };
        let full = match (path.is_empty(), here.is_empty()) {
            (true, _) => here,
            (false, true) => path.to_owned(),
            (false, false) => format!("{path}.{here}"),
        };
        Error::spec(&full, error.into_inner().message())
    })
}

/// The path of `key` under `path`.
pub(crate) fn at(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

/// The checks that span keys or tables.
fn check(spec: &Spec) -> Result<()> {
    check_population(&spec.population)?;
    check_exposure(&spec.exposure)?;
    check_markers(&spec.markers)?;
    check_comparison(&spec.comparison)?;
    let time = &spec.time;
    if time.start >= time.end {
        return Err(Error::spec(
            "time.end",
            format!("{} is not after time.start, {}", time.end, time.start),
        ));
    }
    if let Some(grid) = time.curve_grid {
        check_grid(grid, time.start, time.end)?;
    }
    if let Some(reason) = time.competing.iter().find(|r| time.censoring.contains(r)) {
        return Err(Error::spec(
            "time.censoring",
            format!("{} is also a competing event", serde_json::json!(reason)),
        ));
    }
    for (name, outcome) in &spec.outcomes {
        outcomes::check(outcome, &format!("outcomes.{name}"), time.start, time.end)?;
    }
    estimands::check(&spec.estimands, &spec.outcomes, time)?;
    let inference = &spec.inference;
    epistat_core::Level::confidence(inference.level)
        .map_err(|error| Error::spec("inference.level", error))?;
    if inference.replicates == 0 {
        return Err(Error::spec("inference.replicates", "must be 1 or more"));
    }
    if spec.disclosure.hosts.is_empty() {
        return Err(Error::spec("disclosure.hosts", "names no host"));
    }
    if spec.disclosure.min_cell == 0 {
        return Err(Error::spec("disclosure.min_cell", "must be 1 or more"));
    }
    for (name, arm) in &spec.arms {
        check_arm(spec, name, arm)?;
    }
    Ok(())
}

fn check_grid(grid: Grid, start: f64, end: f64) -> Result<()> {
    let path = "time.curve_grid";
    if !(grid.step.is_finite() && grid.step > 0.0) {
        return Err(Error::spec(
            &at(path, "step"),
            format!("{} is not a positive number", grid.step),
        ));
    }
    if grid.from >= grid.to {
        return Err(Error::spec(
            path,
            format!("from {} is not before to {}", grid.from, grid.to),
        ));
    }
    for (key, point) in [("from", grid.from), ("to", grid.to)] {
        if !(start..=end).contains(&point) {
            return Err(Error::spec(
                &at(path, key),
                format!("{point} is outside the time axis, {start} to {end}"),
            ));
        }
    }
    let steps = (grid.to - grid.from) / grid.step;
    let whole = steps.fract() == 0.0 && grid.points().last() == Some(&grid.to);
    if !whole {
        return Err(Error::spec(
            path,
            format!(
                "{} to {} is not a whole number of steps of {}",
                grid.from, grid.to, grid.step
            ),
        ));
    }
    Ok(())
}

fn check_population(population: &Population) -> Result<()> {
    if let LastYear::Year(last) = population.entry_years.last
        && last < population.entry_years.first
    {
        return Err(Error::spec(
            "population.entry_years",
            format!(
                "last {last} is before first {}",
                population.entry_years.first
            ),
        ));
    }
    if let Some(ages) = population.age_at_index {
        estimands::check_ages("population.age_at_index", ages)?;
    }
    Ok(())
}

fn check_exposure(exposure: &Exposure) -> Result<()> {
    if exposure.diagnosis_positions.is_empty() {
        return Err(Error::spec(
            "exposure.diagnosis_positions",
            "names no position",
        ));
    }
    if let Some(window) = &exposure.window
        && let StartAge::Age(start) = window.start_age
        && start >= window.end_age
    {
        return Err(Error::spec(
            "exposure.window.start_age",
            format!("{start} is not before end_age, {}", window.end_age),
        ));
    }
    if let Some(confirmation) = &exposure.confirmation
        && confirmation.min_dates == 0
    {
        return Err(Error::spec(
            "exposure.confirmation.min_dates",
            "must be 1 or more",
        ));
    }
    Ok(())
}

fn check_markers(markers: &BTreeMap<String, Marker>) -> Result<()> {
    for (name, marker) in markers {
        let path = format!("markers.{name}");
        if marker.kind == MarkerKind::Diagnosis {
            check_diagnosis_marker(&path, marker)?;
            continue;
        }
        for (key, present) in [
            ("categories", !marker.categories.is_empty()),
            ("otherwise", marker.otherwise.is_some()),
            (
                "diagnosis_positions",
                !marker.diagnosis_positions.is_empty(),
            ),
        ] {
            if present {
                return Err(Error::spec(
                    &at(&path, key),
                    "a dispensing marker does not take it",
                ));
            }
        }
        for (key, codes) in [
            ("atc_include", &marker.atc_include),
            ("atc_exclude", &marker.atc_exclude),
        ] {
            for (i, code) in codes.iter().enumerate() {
                if !is_atc_prefix(code) {
                    return Err(Error::spec(
                        &format!("{path}.{key}[{i}]"),
                        format!("\"{code}\" is not an ATC code or the start of one"),
                    ));
                }
            }
        }
        if let Some(ages) = marker.ages {
            estimands::check_ages(&at(&path, "ages"), ages)?;
        }
        // Follow `extends` to a marker with its own list, refusing a cycle.
        let mut seen = vec![name.as_str()];
        let mut current = marker;
        while let Some(parent) = &current.extends {
            let Some(next) = markers.get(parent) else {
                return Err(Error::spec(
                    &at(&path, "extends"),
                    format!("there is no marker \"{parent}\""),
                ));
            };
            if seen.contains(&parent.as_str()) {
                return Err(Error::spec(
                    &at(&path, "extends"),
                    format!("markers extend each other in a cycle through \"{parent}\""),
                ));
            }
            seen.push(parent);
            current = next;
        }
        if current.atc_include.is_empty() {
            return Err(Error::spec(&at(&path, "atc_include"), "includes no code"));
        }
    }
    Ok(())
}

/// Checks a diagnosis marker: its categories, their codes and names, and the
/// keys of a dispensing marker it does not take.
fn check_diagnosis_marker(path: &str, marker: &Marker) -> Result<()> {
    for (key, present) in [
        ("atc_include", !marker.atc_include.is_empty()),
        ("atc_exclude", !marker.atc_exclude.is_empty()),
        ("min_dispensings", marker.min_dispensings.is_some()),
        ("extends", marker.extends.is_some()),
    ] {
        if present {
            return Err(Error::spec(
                &at(path, key),
                "a diagnosis marker does not take it",
            ));
        }
    }
    if marker.categories.is_empty() {
        return Err(Error::spec(&at(path, "categories"), "names no category"));
    }
    if marker.diagnosis_positions.is_empty() {
        return Err(Error::spec(
            &at(path, "diagnosis_positions"),
            "names no position",
        ));
    }
    let mut names: Vec<&str> = Vec::new();
    for (i, category) in marker.categories.iter().enumerate() {
        let here = format!("{path}.categories[{i}]");
        if category.name.trim().is_empty() {
            return Err(Error::spec(&at(&here, "name"), "is empty"));
        }
        if names.contains(&category.name.as_str()) {
            return Err(Error::spec(
                &at(&here, "name"),
                format!("\"{}\" is named twice", category.name),
            ));
        }
        names.push(&category.name);
        if category.icd10.is_empty() {
            return Err(Error::spec(&at(&here, "icd10"), "names no code"));
        }
        for (j, code) in category.icd10.iter().enumerate() {
            if !is_icd10_prefix(code) {
                return Err(Error::spec(
                    &format!("{here}.icd10[{j}]"),
                    format!("\"{code}\" is not an ICD-10 code or the start of one"),
                ));
            }
        }
    }
    if let Some(otherwise) = &marker.otherwise
        && names.contains(&otherwise.as_str())
    {
        return Err(Error::spec(
            &at(path, "otherwise"),
            format!("\"{otherwise}\" is also a category"),
        ));
    }
    if let Some(ages) = marker.ages {
        estimands::check_ages(&at(path, "ages"), ages)?;
    }
    Ok(())
}

/// Whether `code` is an ICD-10 code or the start of one: a letter, then two
/// digits, then up to four letters or digits, cut after the letter or any
/// character after it.
fn is_icd10_prefix(code: &str) -> bool {
    let bytes = code.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 7
        && bytes[0].is_ascii_uppercase()
        && bytes.iter().enumerate().skip(1).all(|(i, c)| {
            if i < 3 {
                c.is_ascii_digit()
            } else {
                c.is_ascii_uppercase() || c.is_ascii_digit()
            }
        })
}

/// Whether `code` is an ATC code or a prefix of one: a letter, two digits, two
/// letters and two digits, cut after any of them.
fn is_atc_prefix(code: &str) -> bool {
    const SHAPE: [fn(u8) -> bool; 7] = [
        |c| c.is_ascii_uppercase(),
        |c| c.is_ascii_digit(),
        |c| c.is_ascii_digit(),
        |c| c.is_ascii_uppercase(),
        |c| c.is_ascii_uppercase(),
        |c| c.is_ascii_digit(),
        |c| c.is_ascii_digit(),
    ];
    !code.is_empty()
        && code.len() <= SHAPE.len()
        && code.bytes().zip(SHAPE).all(|(c, fits)| fits(c))
}

fn check_comparison(comparison: &Comparison) -> Result<()> {
    if comparison.keys.is_empty() {
        return Err(Error::spec("comparison.keys", "names no key"));
    }
    for (i, key) in comparison.keys.iter().enumerate() {
        if comparison.keys[..i].contains(key) {
            return Err(Error::spec(
                &format!("comparison.keys[{i}]"),
                format!("\"{key}\" is named twice"),
            ));
        }
    }
    if comparison.design.is_matched() {
        let Some(ratio) = comparison.ratio else {
            return Err(Error::spec(
                "comparison.ratio",
                "a matched design needs a ratio",
            ));
        };
        if ratio == 0 {
            return Err(Error::spec("comparison.ratio", "must be 1 or more"));
        }
        if comparison.seed.is_none() {
            return Err(Error::spec(
                "comparison.seed",
                "a matched design needs a seed",
            ));
        }
    }
    if let (Some(ratio), Some(min)) = (comparison.ratio, comparison.min_ratio)
        && min > ratio
    {
        return Err(Error::spec(
            "comparison.min_ratio",
            format!("{min} is above the ratio, {ratio}"),
        ));
    }
    if let (Some(ratio), Some(fallbacks)) = (comparison.ratio, &comparison.fallbacks)
        && !fallbacks
            .iter()
            .scan(ratio, |last, &f| {
                let ok = f < *last && f > 0;
                *last = f;
                Some(ok)
            })
            .all(|ok| ok)
    {
        return Err(Error::spec(
            "comparison.fallbacks",
            "each fallback is a smaller ratio than the one before, and at least 1",
        ));
    }
    Ok(())
}

/// Checks that an arm changes design keys only, names estimands that exist,
/// and gives a valid specification.
fn check_arm(spec: &Spec, name: &str, arm: &Arm) -> Result<()> {
    let path = format!("arms.{name}");
    if arm.purpose.trim().is_empty() {
        return Err(Error::spec(&at(&path, "purpose"), "is empty"));
    }
    if arm.set.is_empty() {
        return Err(Error::spec(&at(&path, "set"), "changes no key"));
    }
    if arm.estimands == Some(ArmEstimands::Headline)
        && spec.version.has_minor(1)
        && spec.headline.is_empty()
    {
        return Err(Error::spec(
            &at(&path, "estimands"),
            "runs the headline estimands, and no estimand is declared headline = true",
        ));
    }
    if let Some(ArmEstimands::Named(names)) = &arm.estimands {
        if names.is_empty() {
            return Err(Error::spec(&at(&path, "estimands"), "names no estimand"));
        }
        for (i, estimand) in names.iter().enumerate() {
            if !spec.estimands.contains_key(estimand) {
                return Err(Error::spec(
                    &format!("{path}.estimands[{i}]"),
                    format!("there is no estimand \"{estimand}\""),
                ));
            }
        }
    }
    let table = apply(&spec.source, name, &arm.set)?;
    from_table(table, false).map(|_| ()).map_err(|error| Error {
        message: format!(
            "{path}: the arm's specification is not valid: {}",
            error.message
        ),
        ..error
    })
}

/// `source` with the keys of arm `name` changed.
fn apply(
    source: &toml::Table,
    name: &str,
    set: &BTreeMap<String, toml::Value>,
) -> Result<toml::Table> {
    let mut table = source.clone();
    for (key, value) in set {
        let path = format!("arms.{name}.set.\"{key}\"");
        let segments: Vec<&str> = key.split('.').collect();
        if segments.iter().any(|s| s.is_empty()) {
            return Err(Error::spec(&path, "is not a dotted path"));
        }
        if matches!(segments[0], "spec" | "study" | "arms") {
            return Err(Error::spec(
                &path,
                format!("an arm changes the design, not [{}]", segments[0]),
            ));
        }
        let (last, parents) = segments.split_last().expect("a path has a segment");
        let mut here = &mut table;
        for (depth, segment) in parents.iter().enumerate() {
            here = match here.get_mut(*segment) {
                Some(toml::Value::Table(inner)) => inner,
                _ => {
                    return Err(Error::spec(
                        &path,
                        format!(
                            "[{}] is not a table of the specification",
                            segments[..=depth].join(".")
                        ),
                    ));
                }
            };
        }
        here.insert((*last).to_owned(), value.clone());
    }
    Ok(table)
}
