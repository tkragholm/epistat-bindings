//! The shared core of the epistat Python and R packages.
//!
//! Both packages are thin layers over this crate. A frame crosses into it as
//! an Arrow stream through the C data interface and the result leaves the
//! same way, so the Python and R packages hand the same columns to the same
//! code and get the same numbers back. The crate holds:
//!
//! - [`spec`], the reader of the study specification;
//! - [`call`](mod@call), the coarse calls, one per estimator, each a whole
//!   frame in and one frame out: [`risk_difference`], [`risk_ratio`],
//!   [`state_occupation`], [`weights_recomputed`], [`rank_sets`],
//!   [`concordance`], [`mean_difference`], [`heterogeneity`],
//!   [`e_value`], [`markov_test`], [`kitagawa`], [`equity`],
//!   [`within_family`], [`negative_control`] and [`sequence_typology`];
//! - [`plan`](mod@plan), the calls a specification implies, with their
//!   parameters;
//! - [`seed`], the seeds of a study's bootstraps, named by slices of one
//!   root seed;
//! - [`c_data`], the crossing of a frame through the Arrow C data interface;
//! - [`frame`], the reading of typed columns from a frame, which refuses
//!   nulls and values outside a column's type rather than repairing them.
//!
//! See `docs/design.md` in the repository for the decisions behind it.

pub mod c_data;
pub mod call;
pub mod concordance;
pub mod e_value;
pub mod equity;
pub mod error;
pub mod frame;
pub mod heterogeneity;
pub mod kitagawa;
pub mod markov_test;
pub mod mean_difference;
pub mod negative_control;
pub mod plan;
pub mod rank_sets;
pub mod risk_difference;
pub mod risk_ratio;
pub mod seed;
pub mod sequence_typology;
pub mod spec;
pub mod state_occupation;
pub mod weights_recomputed;
pub mod within_family;

pub use call::{KINDS, call};
pub use error::{Error, Kind, Result};
pub use plan::plan;
