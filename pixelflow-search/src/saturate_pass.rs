//! Equality saturation as an `Optimize` value.
//!
//! `Optimizer` decides *how* saturation runs — rule set, budget, cost model,
//! extractor. [`Saturate`] is the endomorphism that runs it: insert the term,
//! saturate, extract, materialise. Those are different things, and until
//! `Optimize` existed only the first had a name, so every tier wrote the
//! second out by hand.

use pixelflow_ir::LatticeShape;
use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_ir::optimize::{Optimize, Rewritten};

use crate::egraph::{Optimizer, Vocabulary, decision::SearchModel, insert};
#[cfg(feature = "saturation-telemetry")]
use crate::tier::Tier;

/// Rewrite a term by equality saturation under `optimizer`.
///
/// Declines a term the [`Vocabulary`] cannot hold — a `Param` slot under
/// [`Vocabulary::Runtime`], an op this tier may not model. Declining is
/// ordinary: the caller compiles the term unoptimized.
pub struct Saturate {
    optimizer: Optimizer,
    vocab: Vocabulary,
    // Whose stderr the record goes to is a fact about the process, not about
    // the vocabulary: `Vocabulary::Templates` also serves Dwrt expansion in
    // ordinary processes. Only the telemetry record reads it.
    #[cfg(feature = "saturation-telemetry")]
    tier: Tier,
}

impl Saturate {
    /// Replace the exploration and extraction rows without changing
    /// the vocabulary or the domain selected by the tier.
    #[must_use]
    pub fn with_search(mut self, model: &SearchModel) -> Self {
        self.optimizer = self.optimizer.model(model);
        self
    }

    /// The runtime tier's configuration: production policy priced against the
    /// lattice this kernel is compiled for — the extents are known, so
    /// extraction minimizes the instruction count of the whole program rather
    /// than of its text — over the runtime vocabulary.
    #[must_use]
    pub fn runtime(shape: LatticeShape) -> Self {
        Self {
            optimizer: crate::runtime::runtime_optimizer(shape),
            vocab: Vocabulary::Runtime,
            #[cfg(feature = "saturation-telemetry")]
            tier: Tier::Runtime,
        }
    }

    /// The macro tier's configuration: the same production policy, over the
    /// template vocabulary, priced without a lattice — `kernel!` expands
    /// before any consumer has said what shape it wants.
    ///
    /// Sits here beside [`Self::runtime`] rather than in the compiler crate
    /// because the two are one decision: what differs between the tiers is
    /// this, and it should be readable in one place. It also carries
    /// `Tier::Macro`, which is not bookkeeping — a macro-tier saturation
    /// writes to rustc's stderr, and telemetry has to prefix its record so
    /// cargo's `--message-format=json` parser does not read it as a compiler
    /// message.
    #[must_use]
    pub fn macro_tier() -> Self {
        Self {
            optimizer: Optimizer::production(),
            vocab: Vocabulary::Templates,
            #[cfg(feature = "saturation-telemetry")]
            tier: Tier::Macro,
        }
    }
}

impl Optimize for Saturate {
    fn optimize(&mut self, arena: &ExprArena, root: ExprId) -> Rewritten {
        let mut egraph = self.optimizer.egraph();
        let Ok(root_class) = insert(arena.term(root), &mut egraph, self.vocab) else {
            return Rewritten::Declined;
        };

        #[cfg(feature = "saturation-telemetry")]
        let inserted_classes = egraph.num_classes();
        #[cfg(feature = "saturation-telemetry")]
        let telemetry_start = std::time::Instant::now();
        let optimized = self.optimizer.run(&mut egraph, root_class);
        let (extracted, extracted_root) = optimized.to_arena(&egraph, root_class);

        #[cfg(feature = "saturation-telemetry")]
        crate::telemetry::record(crate::telemetry::SaturationInvocation {
            tier: self.tier,
            inserted_classes,
            extraction: optimized.extraction,
            stats: &optimized.stats,
            union_count: optimized.stats.unions,
            extracted_arena: &extracted,
            extracted_root,
            wall_clock: telemetry_start.elapsed(),
            kernel_label: None,
        });

        // The extracted arena declares buffers in extraction-traversal order,
        // which need not match the input's — and slot order is ABI: the JIT
        // loads slot i's base pointer from the caller's context array at i*8,
        // and callers bind in the order the arena THEY BUILT declared. A
        // different extraction (a commuted equivalent under another cost
        // model) must not silently permute their pointers. Re-splicing onto a
        // table pre-declared in input order makes the invariant structural:
        // splice dedups buffers by identity onto the existing slots.
        if arena.buffers().is_empty() {
            return Rewritten::Changed(extracted, extracted_root);
        }
        let mut ordered = ExprArena::new();
        for decl in arena.buffers() {
            let _slot = ordered.declare_buffer(*decl);
        }
        let new_root = ordered.splice(&extracted, extracted_root);
        debug_assert!(
            ordered
                .buffers()
                .iter()
                .zip(arena.buffers())
                .all(|(a, b)| a.id == b.id),
            "buffer slot order must survive optimization"
        );
        Rewritten::Changed(ordered, new_root)
    }
}
