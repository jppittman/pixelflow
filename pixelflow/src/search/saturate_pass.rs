//! Equality saturation as an [`Optimize`](crate::ir::optimize::Optimize) pass. Exploration supplies the
//! alternatives. Extraction selects an expression under one cost function.

use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::optimize::{Optimize, Rewritten};
use crate::ir::{LatticeShape, Term};

use crate::search::egraph::{
    Alternatives, Backend, CostFunction, CostModel, Declined, Vocabulary, decision::SearchModel,
    native::Optimizer, policy::Policy,
};
#[cfg(feature = "saturation-telemetry")]
use crate::search::tier::Tier;

/// Language of the input terms and the lattice on which they are evaluated.
#[derive(Clone, Copy)]
pub struct Domain {
    pub vocab: Vocabulary,
    pub shape: LatticeShape,
}

/// Rewrite a term under a vocabulary, a backend and a cost function.
/// Terms outside the vocabulary or over the class cap produce [`Rewritten::Declined`].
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
            crate::search::runtime::runtime_optimizer(shape),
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
        let alternatives = match self.explore(arena.term(root)) {
            Ok(alternatives) => alternatives,
            Err(declined) => {
                #[cfg(feature = "saturation-telemetry")]
                crate::search::telemetry::record_decline(self.tier, declined);
                #[cfg(not(feature = "saturation-telemetry"))]
                let _ = declined;
                return Rewritten::Declined;
            }
        };
        let result = alternatives.extract(&self.costs, self.shape);
        let (extracted, extracted_root) = (result.arena, result.root);

        // Native saturation counters exist only for the native backend.
        #[cfg(feature = "saturation-telemetry")]
        if let Some((inserted_classes, start, stats)) = alternatives.measurement {
            crate::search::telemetry::record(crate::search::telemetry::SaturationInvocation {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::OpKind;
    use crate::search::egraph::CostModel;

    struct DecliningBackend {
        calls: usize,
    }

    impl Backend for DecliningBackend {
        fn explore(
            &mut self,
            _term: Term<'_>,
            _vocabulary: Vocabulary,
        ) -> Result<Alternatives, Declined> {
            self.calls += 1;
            Err(Declined::Op(OpKind::Add))
        }
    }

    #[test]
    fn foreign_backend_is_never_bypassed_and_can_decline_reducible_input() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let diff = a.push_binary(OpKind::Sub, y, y);
        let root = a.push_binary(OpKind::Add, x, diff);

        let mut pass = Saturate::using(
            DecliningBackend { calls: 0 },
            Domain {
                vocab: Vocabulary::Runtime,
                shape: LatticeShape::new([16, 16]),
            },
            CostModel::latency_prior(),
        );
        let res = pass.optimize(&a, root);
        assert!(matches!(res, Rewritten::Declined));
        assert_eq!(pass.backend.calls, 1);
    }

    struct WeightedOps {
        mul_add: u64,
        mul: u64,
        add: u64,
    }

    impl CostFunction for WeightedOps {
        fn node_cost(&self, node: crate::search::egraph::CostNode<'_>) -> u64 {
            match node.0 {
                crate::search::egraph::ENode::Op {
                    op: OpKind::MulAdd, ..
                } => self.mul_add,
                crate::search::egraph::ENode::Op {
                    op: OpKind::Mul, ..
                } => self.mul,
                crate::search::egraph::ENode::Op {
                    op: OpKind::Add, ..
                } => self.add,
                _ => 1,
            }
        }
    }

    #[test]
    fn with_cost_reverses_extraction_without_changing_explored_alternatives() {
        // `X * Y + X` vs `MulAdd(X, Y, X)`: flipping MulAdd vs Mul+Add reverses the choice.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let prod = a.push_binary(OpKind::Mul, x, y);
        let root = a.push_binary(OpKind::Add, prod, x);

        let shape = LatticeShape::POINT;
        let mut pass = Saturate::runtime(shape);
        let alts = pass.explore(a.term(root)).expect("explore");

        let cheap_fma = WeightedOps {
            mul_add: 1,
            mul: 50,
            add: 50,
        };
        let expensive_fma = WeightedOps {
            mul_add: 500,
            mul: 1,
            add: 1,
        };

        let c1 = alts.extract(&cheap_fma, shape);
        let c2 = alts.extract(&expensive_fma, shape);
        assert!(
            c1.arena
                .at(c1.root)
                .descendants()
                .any(|n| n.kind() == OpKind::MulAdd)
        );
        assert!(
            !c2.arena
                .at(c2.root)
                .descendants()
                .any(|n| n.kind() == OpKind::MulAdd)
        );
    }
}
