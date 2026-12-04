//! A call on one frame, for the estimators that read one.

use arrow_array::RecordBatch;

use crate::error::{Error, Result};
use crate::{KINDS, estimate, first_input};

/// Runs the estimator `kind` on `frame`, passed as its first input, with the
/// parameters in `params`, a TOML table.
///
/// # Errors
///
/// As [`estimate`].
pub fn call(kind: &str, frame: &RecordBatch, params: &str) -> Result<RecordBatch> {
    let name = first_input(kind).ok_or_else(|| unsupported(kind))?;
    estimate(kind, &[(name, frame)], params)
}

/// The error for a kind this version does not run.
pub(crate) fn unsupported(kind: &str) -> Error {
    Error::unsupported(format!(
        "no call of kind \"{kind}\"; this version runs {}",
        KINDS.join(", ")
    ))
}
