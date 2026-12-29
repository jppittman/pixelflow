//! Native equality saturation, including mutable graph and research tools.
//!
//! Compiler passes use [`crate::Saturate`]. Cost and exploration models
//! depend only on [`crate::egraph::CostFunction`] and [`policy::Policy`].

pub(crate) mod and_or;
pub use and_or::Interval;
#[cfg(feature = "native-api")]
pub mod anytime;
pub mod candidate;
pub(crate) mod cost;
#[cfg(test)]
pub(crate) mod cost_vector;
pub mod decision;
pub(crate) mod decomposition;
pub mod derivative;
pub(crate) use decomposition::decomposition_rules;
pub(crate) mod enclosure;
pub(crate) use enclosure::enclosure_rules;
pub(crate) mod extract;
pub(crate) mod factor;
pub mod fold_rules;
mod graph;
pub mod policy;
// Per-application growth telemetry (docs/archive/plans/2026-08-31-guide-design-revision.md
// §4.1) has no production consumer yet, exactly like `crate::telemetry` —
// gated behind the same `saturation-telemetry` feature so a build that
// doesn't ask for it doesn't carry the module at all.
#[cfg(feature = "saturation-telemetry")]
mod growth;
mod guided;
pub mod insert;
mod live;
// The hindsight labeler reads the provenance journal directly
// (`derivation_ancestors`, `Origin`, `Provenance::recorded_count`) — it has
// nothing to compute without it.
#[cfg(feature = "provenance-journal")]
mod labeler;
mod node;
mod occurrences;
pub mod ops;
pub mod optimizer;
pub(crate) mod proven;
pub mod provenance;
pub use proven::{ProvenFacts, ValueFact};
pub mod quotient;
pub mod rewrite;
pub mod rule_order;
pub mod rules;
pub mod saturate;
mod shift;
pub mod template;
pub(crate) mod traversal;
// Research only: the read-only half of the extraction-witness instrument
// (docs/archive/plans/2026-09-08-extraction-witnesses.md). Gated behind the feature
// every `pixelflow-pipeline` harness already builds with, so nothing here
// reaches a downstream build.
#[cfg(feature = "provenance-journal")]
pub mod witness;

// Shared names used by native modules and by the public facade.
pub use crate::math::all_rules;
pub use candidate::CandidateFeatures;
pub use cost::{
    CostFunction, CostModel, CostNode, DEFAULT_UNKNOWN_TRIPS, FactorCostModel, OracleCostModel,
};
pub use extract::{
    ChoiceCost, ClaimAudit, CostScale, ExtractionObjective, ExtractionReport, SharedPassStats,
};
pub(crate) use graph::FrozenGraph;
pub use graph::{
    EGraph, HARD_MINTED_LIMIT, Limits, RankTable, RewriteTarget, Saturation, SaturationStop,
};
#[cfg(test)]
pub(crate) use insert::budget_expansions;
pub use insert::{Declined, insert};
pub use node::{EClassId, ENode};
pub use ops::Vocabulary;
pub use optimizer::{Optimizer, OptimizerStats, SaturationKey};
pub use provenance::ENodeId;
pub use rewrite::{Rewrite, RewriteAction, RootShapes, TemplatePattern};
pub use rules::{RuleId, RuleIdx, RuleSet};
pub use saturate::InputSize;
pub use shift::ShiftDirection;

#[cfg(feature = "native-api")]
pub use self::{
    anytime::{
        APP_CHECKPOINT_GRID, AnytimeCheckpoint, AnytimeCurve, AnytimeCurveOutput, run_anytime_curve,
    },
    candidate::{CandidateKey, ClassContentKey, Firing, REGISTERED_PRIMARY_BUDGET_APPLICATIONS},
    derivative::{ChainRule, derivative_rules},
    extract::{ExtractedDAG, Extraction, SHARED_DAG_PASS_BYTE_BUDGET, extract, extract_dag},
    fold_rules::{EmptyFold, FactorFold, HalveFold, PeelFold, fold_rules},
    graph::{
        ApplicationMask, MaskScope, MatrixAudit, MatrixCounts, PredictedRewrite, SaturationStats,
    },
    insert::{InsertedWitness, insert_with_witness, inserted_class_count},
    node::Operands,
    optimizer::{Budget, Optimized},
    provenance::{ApplicationId, Provenance},
    rules::{Fingerprint, rule_label},
    saturate::{
        APPLICATIONS_PER_CLASS, CLASSICAL_CLASS_CEILING, CLASSICAL_CLASS_FLOOR,
        CLASSICAL_CLASSES_PER_INSERTED_CLASS, SaturationConfig, SaturationResult, config_for_input,
        config_for_node_count, saturate_with_budget, saturate_with_full_budget,
    },
    template::TemplateRewrite,
};
#[cfg(feature = "provenance-journal")]
pub use self::{
    labeler::{EpisodeLabels, EpisodeResult, Label, RuleStats, run_episode},
    optimizer::{KeepJournal, Observer},
    provenance::{
        ApplicationRecord, Origin, UnionEvent, derivation_ancestors, format_derivation_trace,
    },
};
#[cfg(all(feature = "saturation-telemetry", feature = "native-api"))]
pub use growth::{GrowthTelemetry, RuleGrowth};

/// Build `RuleTemplates` from all registered rules.
///
/// Collects LHS/RHS expression templates from every rule that provides them.
/// Rules without templates (returning `None`) get empty slots.
///
/// # Panics
///
/// Panics if `all_rules()` returns an empty list (should never happen).
#[must_use]
#[cfg(feature = "native-api")]
pub fn collect_rule_templates() -> crate::nnue::RuleTemplates {
    let rules = all_rules();
    assert!(
        !rules.is_empty(),
        "collect_rule_templates: all_rules() returned 0 rules"
    );

    let mut templates = crate::nnue::RuleTemplates::with_capacity(rules.len());

    for (idx, rule) in rules.iter().enumerate() {
        templates.build(idx, rule.as_ref());
    }

    templates
}

#[cfg(feature = "provenance-journal")]
pub use graph::{BoundEdit, Disposition};
