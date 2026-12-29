extern crate alloc;

pub mod arena_corpus;
pub mod contraction;
mod decision;
pub mod egraph;
#[cfg(test)]
mod extraction_gap;
pub mod math;
pub mod nnue;
pub mod representation;
pub mod runtime;
/// Equality saturation as an `Optimize` endomorphism on the IR.
pub mod saturate_pass;
pub mod tier;
pub use egraph::native::{ProvenFacts, ValueFact};
pub use saturate_pass::Saturate;
pub use tier::Tier;
#[cfg(feature = "saturation-telemetry")]
pub mod telemetry;
