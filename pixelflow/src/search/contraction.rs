//! Packed GF(2) row-contraction schedules.
//!
//! Ordinary contractions are `Reduce` folds and optimize through `egraph::fold_rules`
//! (`HalveFold` + `PeelFold` + `ProductFold`) on the single fold path.
pub mod rows;
