//! A bounded linear picker over the legal implementations supplied by the IR.
//! One pass over at most four terms. Neither the evaluator nor the learned
//! search policy participates in ranking them.
use crate::{
    egraph::CostModel,
    runtime::tiles::{Frequencies, operation_matrix},
};
use pixelflow_ir::{
    Contraction, Kernel, LatticeShape,
    contraction::{Algebra, Group},
};

/// Dynamic arithmetic (already dotted with the target's opcode prices),
/// outer loop iterations, and static structural size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    pub arithmetic: u128,
    pub iterations: u128,
    pub nodes: u128,
}

/// A target can price the three quantities independently. A deterministic
/// tie retains the narrower group. These are estimates, not measured cycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weights {
    pub arithmetic: u32,
    pub iteration: u32,
    pub node: u32,
}

impl Weights {
    /// Use the target's branch price as a loop overhead prior and charge
    /// one unit per static node to avoid growing equally cheap programs.
    #[must_use]
    pub fn for_target(model: &CostModel) -> Self {
        Self {
            arithmetic: 1,
            iteration: u32::try_from(model.branch_cycles()).unwrap_or(u32::MAX),
            node: 1,
        }
    }

    #[must_use]
    pub fn score(self, work: Features) -> u128 {
        [
            (work.arithmetic, self.arithmetic),
            (work.iterations, self.iteration),
            (work.nodes, self.node),
        ]
        .into_iter()
        .fold(0u128, |total, (count, price)| {
            total.saturating_add(count.saturating_mul(u128::from(price)))
        })
    }
}

/// What won, with the evidence needed to reproduce the decision.
pub struct Selection {
    pub group: Group,
    pub features: Features,
    pub score: u128,
    pub kernel: Kernel,
}

impl Weights {
    /// Price the actual lowered DAG, including shared operands and any tail.
    /// The spatial visit counts are SIMD batches, with a partial batch charged
    /// as one. Count only this contraction's loop overhead; nested work is
    /// already expanded by the operation summary.
    ///
    /// # Panics
    /// As for [operation_matrix] and [Frequencies::price]. Operands must be
    /// closed except for their spatial coordinates and declared arguments.
    #[must_use]
    pub fn select<A: Algebra>(
        self,
        product: &Contraction<A>,
        model: &CostModel,
        lanes: core::num::NonZeroU32,
    ) -> Selection {
        let [columns, rows] = product.shape().extent();
        let batches = LatticeShape::new([columns.div_ceil(lanes.get()), rows]);
        let visits = Frequencies::rows(batches);
        let repeats = u128::from(batches.evals(product.canonical().root().variance()));
        product
            .groups()
            .map(|group| {
                let kernel = product.lower(group).expect("legal contraction group");
                let features = Features {
                    arithmetic: visits.price(&operation_matrix(&kernel, model), model),
                    iterations: repeats * u128::from(product.inner() / group.width()),
                    nodes: kernel.term().node_count() as u128,
                };
                Selection {
                    group,
                    features,
                    score: self.score(features),
                    kernel,
                }
            })
            .min_by_key(|candidate| candidate.score)
            .expect("every contraction admits width one")
    }
}
pub mod rows;

/// Select a contraction for targets with one output per invocation.
#[must_use]
pub fn device<A: Algebra>(product: &Contraction<A>, model: &CostModel) -> Kernel {
    Weights::for_target(model)
        .select(product, model, core::num::NonZeroU32::MIN)
        .kernel
}
