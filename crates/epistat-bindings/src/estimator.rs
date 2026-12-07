//! The generic route from Python and R to every estimator.
//!
//! An estimator is a type implementing [`Estimator`]: its kind, the
//! parameters it reads, which are also the keys of its section in a
//! specification, the named frames it reads with their columns, and the
//! columns of its result. The registry in the crate root lists each estimator
//! on one line and generates from it the dispatch of [`crate::estimate`], the
//! list [`crate::KINDS`] and [`crate::describe`]. Python and R reach every
//! estimator through those three, so a new estimator is a new module and a
//! line in the registry, and nothing in either package.
//!
//! # Frames
//!
//! A call takes one or more frames by name. Most estimators read one, named
//! `rows`; a caller that passes a single frame passes it under the name of
//! the estimator's first input.
//!
//! # The result
//!
//! A result is one frame. An estimator that follows the long convention,
//! [`Convention::Long`], writes the identity columns of each row first, then
//! `estimate`, `lower` and `upper`, then its counts, then `draws`, a list
//! column of the replicates by position. An undefined value is null, never
//! NaN. [`LongRows`] builds such a frame. The estimators that predate the
//! convention keep their own columns, which `describe` lists.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{Error, Result};

/// The name of the frame of an estimator that reads one.
pub const ROWS: &str = "rows";

/// One estimator: a kind of call, a whole set of frames in and one frame out.
pub trait Estimator {
    /// The kind, as a call and a specification name it.
    const KIND: &'static str;
    /// One sentence on what the estimator returns.
    const SUMMARY: &'static str;
    /// The frames the estimator reads, the first the one a single frame is
    /// passed as.
    const INPUTS: &'static [Input];
    /// The columns of the result, in their order; a column only some calls
    /// write is [`Presence::Optional`].
    const RESULT: &'static [Column];
    /// Whether the result follows the long convention.
    const CONVENTION: Convention = Convention::Own;

    /// The parameters: the keys of the call, and of the estimator's section
    /// of a specification.
    type Params: DeserializeOwned + JsonSchema;

    /// Reads and checks the parameters from a TOML table.
    ///
    /// # Errors
    ///
    /// For text that does not parse, an unknown or missing key, and a value
    /// out of its domain.
    fn params(text: &str) -> Result<Self::Params> {
        read_params(text)
    }

    /// Runs the estimator.
    ///
    /// # Errors
    ///
    /// For frames or parameters the estimator refuses.
    fn estimate(frames: &Frames<'_>, params: &Self::Params) -> Result<RecordBatch>;
}

/// Whether a result follows the long convention of the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Convention {
    /// Identity columns, `estimate`, `lower`, `upper`, counts and `draws`.
    Long,
    /// The estimator's own columns, as its documentation gives them.
    Own,
}

/// The type of a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Type {
    /// Double.
    Double,
    /// Integer.
    Integer,
    /// Boolean.
    Boolean,
    /// Text.
    Text,
    /// Double, integer or Boolean, read as a double.
    Number,
    /// Integer, Boolean, text or factor: the levels of a grouping.
    Level,
    /// Integer or text: the cluster of a bootstrap, a code from 0 or a label.
    Cluster,
    /// Text, factor or integer: a state of a state space.
    State,
    /// A list of doubles.
    Doubles,
    /// Any type, passed on as it is.
    Any,
}

/// Whether a column is always there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Presence {
    /// In every frame, or every result.
    Required,
    /// In some.
    Optional,
}

/// One column of a frame or a result. A name in angle brackets, such as
/// `<by>`, stands for the columns a parameter names, and inside a longer name,
/// such as `<estimate>_lower`, for any text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Column {
    /// The name.
    pub name: &'static str,
    /// The type.
    #[serde(rename = "type")]
    pub ty: Type,
    /// Whether it is always there.
    pub presence: Presence,
}

impl Column {
    /// A column that is always there.
    #[must_use]
    pub const fn required(name: &'static str, ty: Type) -> Self {
        Self {
            name,
            ty,
            presence: Presence::Required,
        }
    }

    /// A column that is there in some frames or results.
    #[must_use]
    pub const fn optional(name: &'static str, ty: Type) -> Self {
        Self {
            name,
            ty,
            presence: Presence::Optional,
        }
    }

    /// Whether `name` is this column, or one of the columns its pattern
    /// stands for.
    fn matches(&self, name: &str) -> bool {
        match (self.name.find('<'), self.name.find('>')) {
            (Some(open), Some(close)) if open < close => {
                let (prefix, suffix) = (&self.name[..open], &self.name[close + 1..]);
                name.len() > prefix.len() + suffix.len()
                    && name.starts_with(prefix)
                    && name.ends_with(suffix)
            }
            _ => self.name == name,
        }
    }
}

/// One frame an estimator reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Input {
    /// The name the frame is passed under.
    pub name: &'static str,
    /// What one row of the frame is.
    pub row: &'static str,
    /// Its columns.
    pub columns: &'static [Column],
}

/// The frames of one call, by name.
#[derive(Debug, Clone, Copy)]
pub struct Frames<'a> {
    frames: &'a [(&'a str, &'a RecordBatch)],
}

impl<'a> Frames<'a> {
    /// The frames of a call.
    #[must_use]
    pub const fn new(frames: &'a [(&'a str, &'a RecordBatch)]) -> Self {
        Self { frames }
    }

    /// The frame named `name`.
    ///
    /// # Errors
    ///
    /// [`Kind::Input`](crate::Kind::Input) when there is none.
    pub fn get(&self, name: &str) -> Result<&'a RecordBatch> {
        self.frames
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, batch)| *batch)
            .ok_or_else(|| Error::input(format!("no frame named \"{name}\"")))
    }

    /// The frame named [`ROWS`].
    ///
    /// # Errors
    ///
    /// As [`get`](Self::get).
    pub fn rows(&self) -> Result<&'a RecordBatch> {
        self.get(ROWS)
    }

    /// The names of the frames.
    pub fn names(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.frames.iter().map(|(name, _)| *name)
    }
}

/// Reads parameters of type `P` from a TOML table, refusing unknown keys
/// where `P` does.
///
/// # Errors
///
/// [`Kind::Input`](crate::Kind::Input) for text that does not parse and for
/// a key that is unknown, missing or of the wrong type, naming it.
pub fn read_params<P: DeserializeOwned>(text: &str) -> Result<P> {
    let value: toml::Table = toml::from_str(text)
        .map_err(|error| Error::input(format!("the parameters are not valid TOML: {error}")))?;
    crate::spec::typed(toml::Value::Table(value), "")
        .map_err(|error| Error::input(format!("parameter {}", error.message)))
}

/// The coverage of an interval when a call does not give one.
#[must_use]
pub const fn default_level() -> f64 {
    0.95
}

/// The cause of exit that is the event of a call when it does not give one.
#[must_use]
pub const fn default_cause() -> u32 {
    1
}

/// Runs estimator `E` on `frames` with the parameters in `params`.
///
/// # Errors
///
/// [`Kind::Input`](crate::Kind::Input) for a frame name `E` does not read or
/// a frame it reads that is missing, and otherwise the errors of `E`.
pub fn run<E: Estimator>(frames: &Frames<'_>, params: &str) -> Result<RecordBatch> {
    for name in frames.names() {
        if !E::INPUTS.iter().any(|input| input.name == name) {
            return Err(Error::input(format!(
                "{} reads no frame named \"{name}\"; it reads {}",
                E::KIND,
                input_names(E::INPUTS)
            )));
        }
    }
    for input in E::INPUTS {
        if !frames.names().any(|name| name == input.name) {
            return Err(Error::input(format!(
                "{} needs the frame \"{}\"",
                E::KIND,
                input.name
            )));
        }
    }
    let params = E::params(params)?;
    let result = E::estimate(frames, &params)?;
    debug_assert!(
        declared(E::RESULT, &result),
        "the result of {} has columns {:?}, which its RESULT does not declare in that order",
        E::KIND,
        result
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>()
    );
    Ok(result)
}

fn input_names(inputs: &[Input]) -> String {
    inputs
        .iter()
        .map(|input| format!("\"{}\"", input.name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Whether every column of `result` is declared, in the declared order, and
/// every required column is there.
fn declared(columns: &[Column], result: &RecordBatch) -> bool {
    let schema = result.schema();
    let mut next = 0;
    for field in schema.fields() {
        // A column's own name comes before a pattern that also matches it.
        let Some(at) = columns[next..]
            .iter()
            .position(|column| column.name == field.name())
            .or_else(|| {
                columns[next..]
                    .iter()
                    .position(|column| column.matches(field.name()))
            })
        else {
            return false;
        };
        if columns[next..next + at]
            .iter()
            .any(|column| column.presence == Presence::Required)
        {
            return false;
        }
        // A pattern may stand for several columns in a row.
        next += if columns[next + at].name.contains('<') {
            at
        } else {
            at + 1
        };
    }
    columns[next..]
        .iter()
        .all(|column| column.presence == Presence::Optional || column.name.contains('<'))
}

/// What [`crate::describe`] says of an estimator.
#[derive(Debug, Clone, Serialize)]
pub struct Description {
    /// The kind.
    pub kind: &'static str,
    /// What it returns.
    pub summary: &'static str,
    /// The frames it reads.
    pub inputs: &'static [Input],
    /// Its parameters, in the order of the JSON schema's properties.
    pub params: Vec<Param>,
    /// The JSON schema of the parameters.
    pub schema: serde_json::Value,
    /// The columns of its result.
    pub result: &'static [Column],
    /// Whether the result follows the long convention.
    pub convention: Convention,
}

/// One parameter of an estimator.
#[derive(Debug, Clone, Serialize)]
pub struct Param {
    /// The key.
    pub name: String,
    /// The JSON schema type, or the name of a definition.
    #[serde(rename = "type")]
    pub ty: String,
    /// Whether a call must give it.
    pub required: bool,
    /// The value when a call does not give it.
    pub default: Option<serde_json::Value>,
    /// What it is.
    pub doc: String,
}

/// The description of estimator `E`.
#[must_use]
pub fn describe<E: Estimator>() -> Description {
    let schema = serde_json::to_value(schemars::schema_for!(E::Params)).unwrap_or_default();
    let required: Vec<&str> = schema
        .get("required")
        .and_then(serde_json::Value::as_array)
        .map_or_else(Vec::new, |names| {
            names.iter().filter_map(serde_json::Value::as_str).collect()
        });
    let params = schema
        .get("properties")
        .and_then(serde_json::Value::as_object)
        .map_or_else(Vec::new, |properties| {
            properties
                .iter()
                .map(|(name, property)| Param {
                    name: name.clone(),
                    ty: type_of(property),
                    required: required.contains(&name.as_str()),
                    default: property.get("default").cloned(),
                    doc: property
                        .get("description")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                })
                .collect()
        });
    Description {
        kind: E::KIND,
        summary: E::SUMMARY,
        inputs: E::INPUTS,
        params,
        schema,
        result: E::RESULT,
        convention: E::CONVENTION,
    }
}

/// The type of a property of a JSON schema, in a few words.
fn type_of(property: &serde_json::Value) -> String {
    if let Some(reference) = property.get("$ref").and_then(serde_json::Value::as_str) {
        return reference.rsplit('/').next().unwrap_or(reference).to_owned();
    }
    match property.get("type") {
        Some(serde_json::Value::String(ty)) if ty == "array" => {
            let item = property.get("items").map_or_else(String::new, type_of);
            if item.is_empty() {
                "array".to_owned()
            } else {
                format!("array of {item}")
            }
        }
        Some(serde_json::Value::String(ty)) => ty.clone(),
        Some(serde_json::Value::Array(types)) => types
            .iter()
            .filter_map(serde_json::Value::as_str)
            .filter(|ty| *ty != "null")
            .collect::<Vec<_>>()
            .join(" or "),
        _ => ["anyOf", "oneOf"]
            .iter()
            .find_map(|key| property.get(*key).and_then(serde_json::Value::as_array))
            .map_or_else(String::new, |options| {
                options
                    .iter()
                    .map(type_of)
                    .filter(|ty| ty != "null")
                    .collect::<Vec<_>>()
                    .join(" or ")
            }),
    }
}

/// One row of a result in the long convention.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LongRow {
    /// The values of the identity columns, null where a row has none.
    pub identity: Vec<Option<String>>,
    /// The estimate.
    pub estimate: Option<f64>,
    /// The lower limit of its interval.
    pub lower: Option<f64>,
    /// The upper limit.
    pub upper: Option<f64>,
    /// The counts, in the order of their names.
    pub counts: Vec<Option<i64>>,
    /// The replicates by position, each null where undefined; `None` for a
    /// row without draws.
    pub draws: Option<Vec<Option<f64>>>,
}

/// A result in the long convention, built row by row.
#[derive(Debug, Clone)]
pub struct LongRows {
    identity: &'static [&'static str],
    counts: &'static [&'static str],
    rows: Vec<LongRow>,
}

impl LongRows {
    /// A result with these identity columns and counts, and no rows.
    #[must_use]
    pub const fn new(identity: &'static [&'static str], counts: &'static [&'static str]) -> Self {
        Self {
            identity,
            counts,
            rows: Vec::new(),
        }
    }

    /// Adds a row.
    ///
    /// # Panics
    ///
    /// When the row's identity values or counts are not one per column.
    pub fn push(&mut self, row: LongRow) {
        assert_eq!(
            row.identity.len(),
            self.identity.len(),
            "an identity value per column"
        );
        assert_eq!(row.counts.len(), self.counts.len(), "a count per column");
        self.rows.push(row);
    }

    /// The frame, with a NaN written as null.
    #[must_use]
    #[expect(
        clippy::missing_panics_doc,
        reason = "every column has a value per row"
    )]
    pub fn finish(self) -> RecordBatch {
        let defined = |value: Option<f64>| value.filter(|v| !v.is_nan());
        let mut columns: Vec<(&str, ArrayRef)> = Vec::new();
        for (i, &name) in self.identity.iter().enumerate() {
            let values: Vec<Option<&str>> = self
                .rows
                .iter()
                .map(|row| row.identity[i].as_deref())
                .collect();
            columns.push((name, Arc::new(StringArray::from(values))));
        }
        for (name, value) in [
            (
                "estimate",
                (|row: &LongRow| row.estimate) as fn(&LongRow) -> Option<f64>,
            ),
            ("lower", |row| row.lower),
            ("upper", |row| row.upper),
        ] {
            let values: Vec<Option<f64>> =
                self.rows.iter().map(|row| defined(value(row))).collect();
            columns.push((name, Arc::new(Float64Array::from(values))));
        }
        for (i, &name) in self.counts.iter().enumerate() {
            let values: Vec<Option<i64>> = self.rows.iter().map(|row| row.counts[i]).collect();
            columns.push((name, Arc::new(Int64Array::from(values))));
        }
        let mut draws = ListBuilder::new(Float64Builder::new());
        for row in &self.rows {
            match &row.draws {
                Some(values) => {
                    for &value in values {
                        draws.values().append_option(defined(value));
                    }
                    draws.append(true);
                }
                None => draws.append(false),
            }
        }
        columns.push(("draws", Arc::new(draws.finish())));
        RecordBatch::try_from_iter(columns).expect("columns of one length")
    }
}

/// Generates the registry from one line per module: the module, then the
/// estimators it holds.
///
/// ```text
/// registry! {
///     risk_difference: [RiskDifference],
///     concordance: [Concordance, OutcomeGap],
/// }
/// ```
///
/// declares each module and generates [`crate::KINDS`], the dispatch of
/// [`crate::estimate`] and [`crate::describe`].
macro_rules! registry {
    ($($module:ident: [$($estimator:ident),+ $(,)?]),+ $(,)?) => {
        $(pub mod $module;)+

        /// The kinds [`estimate`] runs, in the order of the registry.
        pub const KINDS: &[&str] = &[
            $($(<$module::$estimator as $crate::estimator::Estimator>::KIND,)+)+
        ];

        /// Runs the estimator `kind` on `frames` with the parameters in
        /// `params`, a TOML table.
        ///
        /// # Errors
        ///
        /// [`Kind::Unsupported`](crate::Kind::Unsupported) for a kind this
        /// version does not run, and otherwise those of
        /// [`estimator::run`](crate::estimator::run).
        pub fn estimate(
            kind: &str,
            frames: &[(&str, &arrow_array::RecordBatch)],
            params: &str,
        ) -> $crate::Result<arrow_array::RecordBatch> {
            let frames = $crate::estimator::Frames::new(frames);
            $($(
                if kind == <$module::$estimator as $crate::estimator::Estimator>::KIND {
                    return $crate::estimator::run::<$module::$estimator>(&frames, params);
                }
            )+)+
            Err($crate::call::unsupported(kind))
        }

        /// What the estimator `kind` reads and returns.
        ///
        /// # Errors
        ///
        /// [`Kind::Unsupported`](crate::Kind::Unsupported) for a kind this
        /// version does not run.
        pub fn describe(kind: &str) -> $crate::Result<$crate::estimator::Description> {
            $($(
                if kind == <$module::$estimator as $crate::estimator::Estimator>::KIND {
                    return Ok($crate::estimator::describe::<$module::$estimator>());
                }
            )+)+
            Err($crate::call::unsupported(kind))
        }

        /// Reads and checks parameters of the estimator `kind`.
        ///
        /// # Errors
        ///
        /// [`Kind::Unsupported`](crate::Kind::Unsupported) for a kind this
        /// version does not run, and those of the estimator's parameters.
        pub fn check_params(kind: &str, params: &str) -> $crate::Result<()> {
            $($(
                if kind == <$module::$estimator as $crate::estimator::Estimator>::KIND {
                    return <$module::$estimator as $crate::estimator::Estimator>::params(params)
                        .map(|_| ());
                }
            )+)+
            Err($crate::call::unsupported(kind))
        }

        /// The name of the first frame the estimator `kind` reads, under
        /// which a single frame is passed.
        #[must_use]
        pub fn first_input(kind: &str) -> Option<&'static str> {
            $($(
                if kind == <$module::$estimator as $crate::estimator::Estimator>::KIND {
                    return <$module::$estimator as $crate::estimator::Estimator>::INPUTS
                        .first()
                        .map(|input| input.name);
                }
            )+)+
            None
        }
    };
}

pub(crate) use registry;
