//! The one error type of the bindings, which the Python and R layers raise
//! with its message unchanged.

use std::fmt;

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
    /// do yet.
    Unsupported,
}

impl Kind {
    /// The name the Python and R layers give the error class.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Spec => "spec",
            Self::Input => "input",
            Self::Unsupported => "unsupported",
        }
    }
}

/// An error with its kind and a message for the person who called.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub kind: Kind,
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
            message,
        }
    }

    pub fn input(message: impl Into<String>) -> Self {
        Self {
            kind: Kind::Input,
            message: message.into(),
        }
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self {
            kind: Kind::Unsupported,
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl From<epistat_survival::Error> for Error {
    fn from(error: epistat_survival::Error) -> Self {
        Self::input(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
