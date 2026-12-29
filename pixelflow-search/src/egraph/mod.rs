//! Explore a term once, then price the same alternatives for each model and shape.
//! Compiler clients use [`crate::Saturate`]. Only backend-specific experiments
//! should enable the `native-api` feature and depend on `egraph::native`.
//!
//! A [`Backend`] preserves the meaning of its input. A [`policy::Policy`]
//! decides which proposed equalities to pursue. A [`CostFunction`] assigns
//! local prices. Neither model can change the meaning of a term.
//!
//! Raw graph operations cannot be imported through the model API.
//! ```compile_fail
//! use pixelflow_search::egraph::EGraph;
//! ```

static SEARCHES: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Process-wide number of e-graph saturation runs started, including unsuccessful attempts.
/// For runtime isolation checks, compare snapshots in a dedicated process.
#[must_use]
pub fn search_count() -> usize {
    SEARCHES.load(core::sync::atomic::Ordering::Relaxed)
}

#[cfg(feature = "native-api")]
#[path = "native.rs"]
pub mod native;
#[cfg(not(feature = "native-api"))]
#[path = "native.rs"]
pub(crate) mod native;

// Internal clients of the live graph include rewriting, journaling and the
// runtime's linked-unit walk. No raw handles are exported by this facade.
pub(crate) use native::*;
pub use native::{
    ChoiceCost, ClaimAudit, CostFunction, CostModel, CostNode, CostScale, DEFAULT_UNKNOWN_TRIPS,
    Declined, ExtractionObjective, ExtractionReport, FactorCostModel, Interval, OracleCostModel,
    RankTable, RuleId, SharedPassStats, ShiftDirection, Vocabulary, decision, policy, quotient,
};

use native::and_or::Frozen;
use native::extract::{Pricing, extract_dag_over};
use pixelflow_ir::arena::{BufferDecl, UniformDecl};
use pixelflow_ir::{Bound, ExprArena, ExprId, Fold, LatticeShape, Lit, OpKind, ShiftCount, Term};
use std::collections::HashMap;
use std::hash::Hash;

/// A backend discovers equivalent expressions. It never chooses the winner.
/// The returned root must denote the input under the supplied vocabulary.
pub trait Backend {
    fn explore(&mut self, term: Term<'_>, vocabulary: Vocabulary)
    -> Result<Alternatives, Declined>;
}

/// The expression and the prices of that exact expression. No graph is needed
/// to read it and the root need not be the last arena node.
pub struct Extracted {
    pub arena: ExprArena,
    pub root: ExprId,
    pub cost: ChoiceCost,
    pub report: ExtractionReport,
}

/// An immutable, rooted set of alternatives. The extraction index is built
/// once and shared by every call to [`Self::extract`].
pub struct Alternatives {
    frozen: Frozen<FrozenGraph>,
    #[cfg(feature = "saturation-telemetry")]
    pub(crate) measurement: Option<(usize, std::time::Instant, OptimizerStats)>,
}

impl Backend for native::Optimizer {
    fn explore(
        &mut self,
        term: Term<'_>,
        vocabulary: Vocabulary,
    ) -> Result<Alternatives, Declined> {
        let mut graph = self.fresh_graph();
        let root = insert(term, &mut graph, vocabulary)?;
        #[cfg(feature = "saturation-telemetry")]
        let initial = (graph.num_classes(), std::time::Instant::now());
        // Native two-pass variance-cut factorization for 2D runtime kernels:
        // saturate binder-closed X-invariant factors independently (propagating
        // Enclosure facts across ports) and union the factored form into the
        // explored e-graph so extraction compares all candidates under the
        // caller's CostFunction.
        if vocabulary == Vocabulary::Runtime && self.lattice_shape() != LatticeShape::POINT {
            let mut copy = pixelflow_ir::ExprArena::new();
            let copy_root = copy.splice_term(term);
            if native::factor::has_invariant_cuts(&copy, copy_root, pixelflow_ir::Variance::X)
                && let Ok(factored) = native::factor::factor_and_saturate(
                    native::factor::FactorTarget {
                        arena: &copy,
                        root: copy_root,
                    },
                    pixelflow_ir::Variance::X,
                    self.lattice_shape(),
                )
                && let Ok(factored_root) =
                    insert(factored.arena.term(factored.root), &mut graph, vocabulary)
            {
                graph.union(root, factored_root);
            }
        }
        let _stats = self.saturate_root(&mut graph, root);
        Ok(Alternatives {
            frozen: Frozen::new(graph.into_graph().freeze(), root),
            #[cfg(feature = "saturation-telemetry")]
            measurement: Some((initial.0, initial.1, _stats)),
        })
    }
}

impl Alternatives {
    /// Price all reachable choices through the production extraction algorithm.
    #[must_use]
    pub fn extract<C: CostFunction>(&self, costs: &C, shape: LatticeShape) -> Extracted {
        let problem = self.frozen.problem();
        let selected = extract_dag_over(problem, &Pricing { costs, shape });
        let (arena, root) = selected.to_arena(problem.egraph());
        Extracted {
            arena,
            root,
            cost: selected.cost(),
            report: selected.report,
        }
    }

    /// Import a backend's canonical classes. Read each reachable class once,
    /// preserving member order, operand order, sharing and cycles. IDs belong
    /// to the caller and do not survive this conversion.
    ///
    /// Each class must contain equivalent members with a finite witness.
    /// Empty rows and malformed operations are backend errors.
    pub fn from_classes<K, I>(root: K, mut members: impl FnMut(K) -> I) -> Self
    where
        K: Copy + Eq + Hash,
        I: IntoIterator<Item = Member<K>>,
    {
        let mut queue = vec![root];
        let mut ids = HashMap::from([(root, EClassId::from_index(0))]);
        let mut rows = Vec::new();
        while let Some(&key) = queue.get(rows.len()) {
            let mut intern = |k| {
                *ids.entry(k).or_insert_with(|| {
                    let id = EClassId::from_index(queue.len());
                    queue.push(k);
                    id
                })
            };
            let row = members(key)
                .into_iter()
                .map(|member| member.lower(&mut intern))
                .collect();
            rows.push(row);
        }
        Self {
            frozen: Frozen::new(FrozenGraph::from_rows(rows), EClassId::from_index(0)),
            #[cfg(feature = "saturation-telemetry")]
            measurement: None,
        }
    }
}

/// One alternative from a foreign backend. Operands are its own canonical
/// class keys. A shift count and a fold header are part of the operation.
pub enum Member<K> {
    Var(u8),
    Const(Lit),
    Param(u8),
    Buffer(BufferDecl),
    Uniform(UniformDecl),
    Apply(OpKind, Vec<K>),
    Shift(ShiftDirection, ShiftCount, K),
    Reduce(Fold, Bound<K>, Bound<K>, K),
}

impl<K> Member<K> {
    fn lower(self, id: &mut impl FnMut(K) -> EClassId) -> ENode {
        match self {
            Self::Var(i) => ENode::Var(i),
            Self::Const(lit) => ENode::Const(lit),
            Self::Param(i) => ENode::Param(i),
            Self::Buffer(decl) => ENode::Buffer(decl),
            Self::Uniform(decl) => ENode::Uniform(decl),
            Self::Apply(op, args) => {
                ENode::apply(op, &args.into_iter().map(id).collect::<Vec<_>>())
            }
            Self::Shift(direction, count, operand) => ENode::Shift {
                direction,
                count,
                operand: id(operand),
            },
            Self::Reduce(fold, lo, hi, body) => {
                ENode::reduce(fold, lo.map(&mut *id), hi.map(&mut *id), id(body))
            }
        }
    }
}
