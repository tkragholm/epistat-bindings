//! The one error type of the bindings, which the Python and R layers raise
//! with its message unchanged.
//!
//! An error raised by an epistat crate keeps the crate's concept, its code
//! such as `fit.not_converged`, so that the Python and R layers can raise a
//! class for each concept. An error of the bindings' own, such as a
//! malformed specification or a parameter the call refuses, has no code.

use std::fmt;

use epistat_core::{Classify, Concept, ErrorKind};

/// What went wrong, as the Python and R layers sort it into error classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The study specification is malformed or names something that does not
    /// exist. The message starts with the dotted path of the offending key.
    Spec,
    /// A frame or a parameter of a call is refused: a missing column, a column
    /// of the wrong type, a null, a value outside its domain.
    Input,
    /// The call or the specification asks for something this version does not
    /// do.
    Unsupported,
    /// A fit computed a result and refuses to return it as trusted: no
    /// convergence, separation, failed cells.
    Refused,
    /// The estimand as a whole is undefined for the data, as a ratio over no
    /// events.
    Undefined,
    /// The data were accepted and the computation failed on them: a singular
    /// system, an infeasible program, an arithmetic breakdown.
    Numerical,
}

impl Kind {
    /// The name the Python and R layers give the error class.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Spec => "spec",
            Self::Input => "input",
            Self::Unsupported => "unsupported",
            Self::Refused => "refused",
            Self::Undefined => "undefined",
            Self::Numerical => "numerical",
        }
    }

    const fn of(kind: ErrorKind) -> Self {
        match kind {
            ErrorKind::Refused => Self::Refused,
            ErrorKind::Undefined => Self::Undefined,
            ErrorKind::Numerical => Self::Numerical,
            ErrorKind::Unsupported => Self::Unsupported,
            _ => Self::Input,
        }
    }
}

/// An error with its kind, the concept of the epistat error it comes from,
/// and a message for the person who called.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub kind: Kind,
    /// The concept of the epistat error, `None` for an error of the bindings'
    /// own.
    pub code: Option<Concept>,
    pub message: String,
}

impl Error {
    pub fn spec(path: &str, message: impl fmt::Display) -> Self {
        let message = if path.is_empty() {
            message.to_string()
        } else {
            format!("{path}: {message}")
        };
        Self {
            kind: Kind::Spec,
            code: None,
            message,
        }
    }

    pub fn input(message: impl Into<String>) -> Self {
        Self {
            kind: Kind::Input,
            code: None,
            message: message.into(),
        }
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self {
            kind: Kind::Unsupported,
            code: None,
            message: message.into(),
        }
    }

    /// The epistat error `error`, its kind and code taken from its concept.
    pub fn classified(error: &(impl Classify + ?Sized)) -> Self {
        Self {
            kind: Kind::of(error.kind()),
            code: Some(error.code()),
            message: error.to_string(),
        }
    }

    /// As [`classified`](Self::classified), the message led by `context`.
    pub fn classified_in(context: impl fmt::Display, error: &(impl Classify + ?Sized)) -> Self {
        Self {
            message: format!("{context}: {error}"),
            ..Self::classified(error)
        }
    }

    /// The code of the concept, such as `"fit.not_converged"`, or `None`.
    #[must_use]
    pub fn code_str(&self) -> Option<&'static str> {
        self.code.map(Concept::as_str)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl<E: Classify> From<E> for Error {
    fn from(error: E) -> Self {
        Self::classified(&error)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
