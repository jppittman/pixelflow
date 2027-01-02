//! PixelFlow Pipeline: Training and Data Generation.
//!
//! The measurement harness behind the compiler's cost model: the JIT bench
//! session (`jit_bench`), corpus generation and its quarantine/split/mint
//! plumbing (`training`), and the Guide-program research bins. See
//! docs/compiler/2026-07-07-guided-saturation-redesign.md for the architecture,
//! the (2026-07) removal of the RL self-play/critic loop this crate used to
//! host, and docs/compiler/2026-09-01-schedule-cost-model-denotation.md (which
//! cites the extraction-head workshop paper, closed without merging as PR
//! #1072 on branch `claude/workshop-writeup`) for the
//! extraction-head program whose shape was deleted on 2026-09-01 and whose
//! denotation (a schedule-cost residual over the table) is kept.

pub mod action_value;
pub mod alloc_probe;
pub mod bitsliced_extract;
pub mod budget_value;
pub mod circuit_eval;
pub mod collapse_bench;
// Keep training and inference on exactly the same packed head.
pub use crate::codegen::{dag_attention, dag_query};
pub mod decision_credit;
pub mod egraph_search;
pub mod factor_pgo;
pub mod finite_compiler_passes;
pub mod global_refinement;
pub mod interaction_census;
pub mod jit_bench;
pub mod journal;
pub mod pareto_family;
pub mod poly;
pub mod schema;
pub mod self_hosted_engine;
pub mod shader_bench;
pub mod tools;
pub mod tropical_refinement;
pub mod unified_optimizer;

// Training infrastructure (requires std feature)
#[cfg(feature = "training")]
pub mod training;
