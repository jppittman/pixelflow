//! Equality saturation as an [`Optimize`] pass. Exploration supplies the
//! alternatives. Extraction selects an expression under one cost function.

use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_ir::optimize::{Optimize, Rewritten};
use pixelflow_ir::{LatticeShape, Term};

use crate::egraph::{
    Alternatives, Backend, CostFunction, CostModel, Declined, Vocabulary, decision::SearchModel,
    native::Optimizer, policy::Policy,
};
#[cfg(feature = "saturation-telemetry")]
use crate::tier::Tier;

/// Language of the input terms and the lattice on which they are evaluated.
#[derive(Clone, Copy)]
pub struct Domain {
    pub vocab: Vocabulary,
    pub shape: LatticeShape,
}

/// Rewrite a term under a vocabulary, a backend and a cost function.
/// Terms outside the vocabulary produce [`Rewritten::Declined`].
pub struct Saturate<B = Optimizer, C = CostModel> {
    backend: B,
    costs: C,
    shape: LatticeShape,
    vocab: Vocabulary,
    #[cfg(feature = "saturation-telemetry")]
    tier: Tier,
}

impl Saturate {
    /// Production runtime rules and costs at the kernel's known extent.
    #[must_use]
    pub fn runtime(shape: LatticeShape) -> Self {
        Self::using(
            crate::runtime::runtime_optimizer(shape),
            Domain {
                vocab: Vocabulary::Runtime,
                shape,
            },
            SearchModel::production().costs.clone(),
        )
    }

    /// Template expansion runs before the consumer specifies a lattice.
    #[must_use]
    pub fn macro_tier() -> Self {
        let pass = Self::using(
            Optimizer::production(),
            Domain {
                vocab: Vocabulary::Templates,
                shape: LatticeShape::POINT,
            },
            SearchModel::production().costs.clone(),
        );
        #[cfg(feature = "saturation-telemetry")]
        let pass = Self {
            tier: Tier::Macro,
            ..pass
        };
        pass
    }

    /// Set both the exploration and extraction rows for a native pass.
    #[must_use]
    pub fn with_search(mut self, model: &SearchModel) -> Self {
        self.backend = self.backend.model(model);
        self.costs = model.costs.clone();
        self
    }
}

impl<C> Saturate<Optimizer, C> {
    /// Make one decision per candidate to prioritize or discard it.
    #[must_use]
    pub fn with_policy(mut self, policy: impl Policy + 'static) -> Self {
        self.backend = self.backend.guide(Some(Box::new(policy)));
        self
    }
}

impl<B: Backend, C: CostFunction> Saturate<B, C> {
    /// Run another backend under the same extraction and buffer ABI.
    #[must_use]
    pub fn using(backend: B, Domain { vocab, shape }: Domain, costs: C) -> Self {
        Self {
            backend,
            costs,
            shape,
            vocab,
            #[cfg(feature = "saturation-telemetry")]
            tier: Tier::Runtime,
        }
    }

    /// Change only the cost function used by extraction.
    #[must_use]
    pub fn with_cost<M: CostFunction>(self, costs: M) -> Saturate<B, M> {
        Saturate {
            backend: self.backend,
            costs,
            shape: self.shape,
            vocab: self.vocab,
            #[cfg(feature = "saturation-telemetry")]
            tier: self.tier,
        }
    }

    /// Reuse the result to compare multiple cost functions or shapes.
    pub fn explore(&mut self, term: Term<'_>) -> Result<Alternatives, Declined> {
        self.backend.explore(term, self.vocab)
    }
}

impl<B: Backend, C: CostFunction> Optimize for Saturate<B, C> {
    fn optimize(&mut self, arena: &ExprArena, root: ExprId) -> Rewritten {
        // Production two-pass variance-cut factorization for 2D runtime kernels:
        // saturate maximal X-invariant factors independently (propagating
        // Enclosure facts across ports), recompose, catch newly exposed
        // invariants, and price against the original term via CostMatrix.
        if self.vocab == Vocabulary::Runtime
            && self.shape != LatticeShape::POINT
            && crate::egraph::native::factor::has_invariant_cuts(
                arena,
                root,
                pixelflow_ir::Variance::X,
            )
            && let Ok(factored) = crate::egraph::native::factor::factor_and_saturate(
                crate::egraph::native::factor::FactorTarget { arena, root },
                pixelflow_ir::Variance::X,
                self.shape,
            )
        {
            use crate::egraph::native::cost_vector::{CostMatrix, CostVector, TripVector};
            let op_cost = |op: pixelflow_ir::OpKind| op.default_cost() as u64;
            let mut matrix = CostMatrix::new();
            matrix.push(false, CostVector::of_arena(arena, root, op_cost));
            matrix.push(
                true,
                CostVector::of_arena(&factored.arena, factored.root, op_cost),
            );
            let trips = TripVector::row_major(self.shape, 4);
            if matches!(matrix.select(trips), Some((&true, _))) {
                let (extracted, extracted_root) = (factored.arena, factored.root);
                if arena.buffers().is_empty() {
                    return Rewritten::Changed(extracted, extracted_root);
                }
                let mut ordered = ExprArena::new();
                for decl in arena.buffers() {
                    let _slot = ordered.declare_buffer(*decl);
                }
                let new_root = ordered.splice(&extracted, extracted_root);
                return Rewritten::Changed(ordered, new_root);
            }
        }

        let Ok(alternatives) = self.explore(arena.term(root)) else {
            return Rewritten::Declined;
        };
        let result = alternatives.extract(&self.costs, self.shape);
        let (extracted, extracted_root) = (result.arena, result.root);

        // Native saturation counters exist only for the native backend.
        #[cfg(feature = "saturation-telemetry")]
        if let Some((inserted_classes, start, stats)) = alternatives.measurement {
            crate::telemetry::record(crate::telemetry::SaturationInvocation {
                tier: self.tier,
                inserted_classes,
                extraction: result.report,
                stats: &stats,
                union_count: stats.unions,
                extracted_arena: &extracted,
                extracted_root,
                wall_clock: start.elapsed(),
                kernel_label: None,
            });
        }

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
