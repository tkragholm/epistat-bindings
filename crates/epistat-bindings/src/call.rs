//! The coarse calls: one per estimator, a whole frame in and one frame out.
//!
//! A call is named by the `kind` an estimand has in the specification, and
//! takes its parameters as a TOML table, so that the Python and R layers pass
//! the same text and this crate reads it once. The number of calls stays
//! small: a new estimator is a new kind here, not a new exported function in
//! either package.

use arrow_array::RecordBatch;

use crate::error::{Error, Result};
use crate::{
    concordance, e_value, equity, heterogeneity, kitagawa, markov_test, mean_difference,
    negative_control, rank_sets, risk_difference, risk_ratio, sequence_typology, state_occupation,
    weights_recomputed, within_family,
};

/// The kinds [`call`] runs.
pub const KINDS: [&str; 17] = [
    "concordance",
    "e_value",
    "equity",
    "heterogeneity",
    "kitagawa",
    "markov_test",
    "mean_difference",
    "negative_control",
    "outcome_gap",
    "prevalence_rank_sets",
    "rank_sets",
    "risk_difference",
    "risk_ratio",
    "sequence_typology",
    "state_occupation",
    "weights_recomputed",
    "within_family",
];

/// Runs the estimator `kind` on `frame` with the parameters in `params`, a
/// TOML table.
///
/// # Errors
///
/// [`Kind::Unsupported`](crate::Kind::Unsupported) for a kind this version
/// does not run, and otherwise the errors of the estimator: parameters that
/// do not parse or are out of their domain, and a frame it refuses.
pub fn call(kind: &str, frame: &RecordBatch, params: &str) -> Result<RecordBatch> {
    match kind {
        "risk_difference" => {
            let params = risk_difference::Params::from_toml(params)?;
            risk_difference::run(frame, &params)
        }
        "concordance" => {
            let params = concordance::Params::from_toml(params)?;
            concordance::run(frame, &params)
        }
        "e_value" => {
            let params = e_value::Params::from_toml(params)?;
            e_value::run(frame, &params)
        }
        "heterogeneity" => {
            let params = heterogeneity::Params::from_toml(params)?;
            heterogeneity::run(frame, &params)
        }
        "equity" => {
            let params = equity::Params::from_toml(params)?;
            equity::run(frame, &params)
        }
        "within_family" => {
            let params = within_family::Params::from_toml(params)?;
            within_family::run(frame, &params)
        }
        "negative_control" => {
            let params = negative_control::Params::from_toml(params)?;
            negative_control::run(frame, &params)
        }
        "sequence_typology" => {
            let params = sequence_typology::Params::from_toml(params)?;
            sequence_typology::run(frame, &params)
        }
        "kitagawa" => {
            let params = kitagawa::Params::from_toml(params)?;
            kitagawa::run(frame, &params)
        }
        "markov_test" => {
            let params = markov_test::Params::from_toml(params)?;
            markov_test::run(frame, &params)
        }
        "mean_difference" => {
            let params = mean_difference::Params::from_toml(params)?;
            mean_difference::run(frame, &params)
        }
        "outcome_gap" => {
            let params = concordance::Params::from_toml(params)?;
            concordance::run_gap(frame, &params)
        }
        "risk_ratio" => {
            let params = risk_difference::Params::from_toml(params)?;
            risk_ratio::run(frame, &params)
        }
        "prevalence_rank_sets" => {
            let params = rank_sets::PrevalenceParams::from_toml(params)?;
            rank_sets::run_prevalence(frame, &params)
        }
        "rank_sets" => {
            let params = rank_sets::Params::from_toml(params)?;
            rank_sets::run(frame, &params)
        }
        "state_occupation" => {
            let params = state_occupation::Params::from_toml(params)?;
            state_occupation::run(frame, &params)
        }
        "weights_recomputed" => {
            let params = weights_recomputed::Params::from_toml(params)?;
            weights_recomputed::run(frame, &params)
        }
        other => Err(Error::unsupported(format!(
            "no call of kind \"{other}\"; this version runs {}",
            KINDS.join(", ")
        ))),
    }
}
