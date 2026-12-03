//! The shared core of the epistat Python and R packages.
//!
//! Holds [`spec`], the reader of the study specification. See
//! `docs/design.md` in the repository for the decisions behind it.

pub mod error;
pub mod spec;

pub use error::{Error, Kind, Result};
