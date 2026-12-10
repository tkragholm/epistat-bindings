//! The shared core of the epistat Python and R packages.
//!
//! Both packages are thin layers over this crate. A frame crosses into it as
//! an Arrow stream through the C data interface and the result leaves the
//! same way, so the Python and R packages hand the same columns to the same
//! code and get the same numbers back. The crate holds:
//!
//! - [`spec`], the reader of the study specification;
//! - the estimators, one module each, listed in the registry below and
//!   reached through [`estimate`], [`describe`] and [`KINDS`], see
//!   [`estimator`];
//! - [`plan`](mod@plan), the calls a specification implies, with their
//!   parameters;
//! - [`seed`], the seeds of a study's bootstraps, named by slices of one
//!   root seed;
//! - [`c_data`], the crossing of a frame through the Arrow C data interface;
//! - [`frame`], the reading of typed columns from a frame, which refuses
//!   nulls and values outside a column's type rather than repairing them.
//!
//! See `docs/design.md` in the repository for the decisions behind it.

#[macro_use]
pub mod estimator;

pub mod c_data;
pub mod call;
pub mod error;
pub mod frame;
pub mod plan;
pub mod seed;
pub mod spec;

// One line per module of estimators.
estimator::registry! {
    balance: [Balance],
    combine: [Combine],
    concordance: [Concordance, OutcomeGap],
    descriptives: [Descriptives],
    e_value: [EValue],
    equity: [Equity],
    flow: [Flow],
    hazard_ratio: [HazardRatio],
    heterogeneity: [Heterogeneity],
    incidence_curves: [IncidenceCurves],
    kitagawa: [Kitagawa],
    markov_test: [MarkovTest],
    mean_contrasts: [MeanContrasts],
    mean_difference: [MeanDifference],
    missed_exposure: [MissedExposure],
    negative_control: [NegativeControl],
    rank_sets: [RankSets, PrevalenceRankSets],
    rescale: [Rescale],
    resampled_mean_difference: [ResampledMeanDifference],
    risk_difference: [RiskDifference],
    risk_ratio: [RiskRatio],
    sequence_typology: [SequenceTypology],
    state_occupation: [StateOccupation],
    totals: [Totals],
    weights_recomputed: [WeightsRecomputed],
    within_family: [WithinFamily],
}

pub use call::call;
pub use epistat_core::Concept;
pub use error::{Error, Kind, Result};
pub use plan::plan;
