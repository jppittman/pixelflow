//! Extraction witnesses: reading the extractor's own choices back out.
//!
//! A **witness** for kernel `K` at budget `b_hi` is a term the same pipeline
//! produced at a smaller budget `b_lo` that is cheaper than what it produced
//! at `b_hi`. The e-graph is monotone, so every subterm of that term has an
//! e-class in `G(b_hi)` and the extractor walked past it. This module is the
//! read-only half of finding out where: it maps a term into a graph by
//! hash-cons lookup, and it re-runs the two production DP passes with a
//! recorder attached so the per-candidate cost tables that produced a choice
//! can be read.
//!
//! Research only — `#[cfg(feature = "provenance-journal")]`, the feature
//! every harness in `pixelflow-pipeline` already builds with and
//! `scripts/check-provenance-journal-scope.sh` keeps out of downstream
//! builds. Nothing here is on a production path, and the seams it uses
//! (`Dp`, `TieBreak`, `StageRecorder`) are monomorphized so production's
//! instantiation is byte-identical to the passes before they existed.
//!
//! Denotation: `docs/archive/plans/2026-09-08-extraction-witnesses.md`.

use crate::ir::LatticeShape;

use super::and_or::Frozen;
use super::cost::CostFunction;
use super::decision::member;
use super::extract::{
    Canonical, ChoiceCost, ExtractionObjective, Insertion, Priced, Pricing, StageRecorder,
    TieBreak, extract_recorded,
};
use super::graph::EGraph;
use super::node::{EClassId, ENode};

// ---------------------------------------------------------------------------
// Recording a pass
// ---------------------------------------------------------------------------

/// Every candidate cost a DP pass computed, indexed by e-class then by node
/// index within the class.
#[derive(Clone, Debug, Default)]
pub struct CandidateTable {
    /// `cost[class][idx]` — the DP cost the pass assigned that candidate.
    pub cost: Vec<Vec<u64>>,
    /// `own[class][idx]` — that candidate's weighted own cost.
    pub own: Vec<Vec<u64>>,
    /// Primary scores under the active member policy. Gaps are unpriced.
    pub ranks: Vec<Vec<Option<u128>>>,
    /// Corresponding secondary scores used to break primary ties.
    pub tie_ranks: Vec<Vec<Option<u128>>>,
    /// The index the class settled on.
    pub settled: Vec<Option<usize>>,
}

impl CandidateTable {
    fn with_classes(n: usize) -> Self {
        Self {
            cost: vec![Vec::new(); n],
            own: vec![Vec::new(); n],
            ranks: vec![Vec::new(); n],
            tie_ranks: vec![Vec::new(); n],
            settled: vec![None; n],
        }
    }

    /// The DP cost of candidate `idx` in `class`, or `None` if the pass
    /// never priced it (the class was not reached).
    #[must_use]
    pub fn cost_of(&self, class: EClassId, idx: usize) -> Option<u64> {
        self.rank_of(class, idx)?;
        Some(self.cost[class.index()][idx])
    }

    /// Primary score, independent of work passed to parents.
    #[must_use]
    pub fn rank_of(&self, class: EClassId, idx: usize) -> Option<u128> {
        self.ranks.get(class.index())?.get(idx).copied().flatten()
    }

    /// Full comparison key, or None for a member that was never priced.
    ///
    /// # Panics
    /// A corrupted witness lost the secondary score of a priced member.
    #[must_use]
    pub fn key_of(&self, class: EClassId, idx: usize) -> Option<member::Key> {
        let rank = self.rank_of(class, idx)?;
        let tie = self.tie_ranks[class.index()][idx].expect("priced member must have both scores");
        Some([rank, tie])
    }

    /// True when the extraction policy leaves a tie for the structural order.
    #[must_use]
    pub fn is_tie(&self, class: EClassId) -> bool {
        let Some(idx) = self.settled.get(class.index()).copied().flatten() else {
            return false;
        };
        let best = self
            .key_of(class, idx)
            .expect("settled candidate must have a key");
        (0..self.ranks[class.index()].len())
            .any(|i| i != idx && self.key_of(class, i) == Some(best))
    }
}

impl StageRecorder for CandidateTable {
    fn candidate(&mut self, class: EClassId, idx: usize, price: &Priced) {
        let Priced { cost, own, key, .. } = *price;
        for (table, score) in [&mut self.ranks, &mut self.tie_ranks].into_iter().zip(key) {
            let row = &mut table[class.index()];
            if row.len() <= idx {
                row.resize(idx + 1, None);
            }
            row[idx] = Some(score);
        }
        let row = &mut self.cost[class.index()];
        if row.len() <= idx {
            row.resize(idx + 1, u64::MAX);
        }
        row[idx] = cost;
        let row = &mut self.own[class.index()];
        if row.len() <= idx {
            row.resize(idx + 1, u64::MAX);
        }
        row[idx] = own;
    }

    fn settled(&mut self, class: EClassId, idx: usize, price: &Priced) {
        // Rollback restores an earlier quote without pricing the node again.
        self.candidate(class, idx, price);
        self.settled[class.index()] = Some(idx);
    }
}

// ---------------------------------------------------------------------------
// One traced extraction
// ---------------------------------------------------------------------------

/// One DP pass, traced: what it priced, what it picked, and what the term it
/// picked costs.
#[derive(Clone, Debug)]
pub struct PassTrace {
    /// The map production would return from this arm.
    pub choices: Vec<Option<usize>>,
    /// The cost of `choices`.
    pub cost: ChoiceCost,
    /// Per-candidate costs the pass computed.
    pub table: CandidateTable,
}

/// `extract_dag_scoped`, re-run with both arms traced.
///
/// The final `choices`/`cost` are what production returns for this graph —
/// asserted equal to `Optimizer::run`'s by the harness, so a drift between
/// this and the shipped path is loud rather than quietly analysed.
#[derive(Clone, Debug)]
pub struct StageTrace {
    pub tree: PassTrace,
    /// `None` for a policy skip or a reach-set budget stop.
    pub shared: Option<PassTrace>,
    /// Which arm min-of-two kept.
    pub objective: ExtractionObjective,
    pub choices: Vec<Option<usize>>,
    pub cost: ChoiceCost,
}

/// Run production extraction with a per-pass recorder. This observes
/// exactly the passes admitted by the current policy and memory ceiling.
pub fn trace<C: CostFunction>(
    egraph: &EGraph,
    root: EClassId,
    costs: &C,
    shape: LatticeShape,
) -> StageTrace {
    let frozen = Frozen::new(egraph.as_frozen(), root);
    let mut passes = Vec::with_capacity(2);
    let result = extract_recorded(
        frozen.problem(),
        &Pricing { costs, shape },
        Insertion,
        || CandidateTable::with_classes(egraph.num_classes()),
        |table, choices, cost| {
            passes.push(PassTrace {
                table,
                choices: choices.to_vec(),
                cost,
            })
        },
    );
    let mut passes = passes.into_iter();
    let tree = passes.next().expect("tree pass is mandatory");
    let shared = passes.next();
    assert!(
        passes.next().is_none(),
        "unexpected additional extraction pass"
    );
    StageTrace {
        tree,
        shared,
        objective: result.report.objective,
        cost: result.cost(),
        choices: result.choices,
    }
}

// ---------------------------------------------------------------------------
// The tie-break A/B
// ---------------------------------------------------------------------------

/// How a variant extraction breaks ties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ties {
    /// Production: the first admissible node — insertion order.
    Insertion,
    /// A total order on the node's own content.
    Canonical,
}

/// `extract_dag_scoped` under `ties`, returning the same pair production
/// reports. With `Ties::Insertion` this is production, arithmetic for
/// arithmetic.
#[must_use]
pub fn extract_under<C: CostFunction>(
    egraph: &EGraph,
    root: EClassId,
    costs: &C,
    shape: LatticeShape,
    ties: Ties,
) -> (Vec<Option<usize>>, ChoiceCost) {
    match ties {
        Ties::Insertion => run_arms(egraph, root, costs, shape, Insertion),
        Ties::Canonical => run_arms(egraph, root, costs, shape, Canonical),
    }
}

fn run_arms<C: CostFunction, T: TieBreak + Copy>(
    egraph: &EGraph,
    root: EClassId,
    costs: &C,
    shape: LatticeShape,
    ties: T,
) -> (Vec<Option<usize>>, ChoiceCost) {
    let frozen = Frozen::new(egraph.as_frozen(), root);
    let result = extract_recorded(
        frozen.problem(),
        &Pricing { costs, shape },
        ties,
        || (),
        |_, _, _| {},
    );
    let cost = result.cost();
    (result.choices, cost)
}

// ---------------------------------------------------------------------------
// Mapping a term into a graph
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Costing a hypothetical map
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::OpKind;
    use crate::search::egraph::{
        decision::{SearchModel, choice, member},
        extract::extract_dag_scoped,
    };

    #[test]
    fn witness_replay_and_tie_experiments_use_the_shipped_pass_and_choice_policy() {
        // sin(X)+sin(X) pays the sine only once when shared. Multiplication
        // by two is cheaper on the tree scale for these hardware prices.
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let s = g.add(ENode::apply(OpKind::Sin, &[x]));
        let two = g.add(ENode::constant(2.));
        let add = g.add(ENode::apply(OpKind::Add, &[s, s]));
        let mul = g.add(ENode::apply(OpKind::Mul, &[s, two]));
        g.union(add, mul);
        g.rebuild();
        let root = g.find(add);
        let shape = LatticeShape::new([17, 5]);
        let mut m = SearchModel::default();
        m.costs.set_cost(OpKind::Sin, 10);
        m.costs.set_cost(OpKind::Add, 1);
        m.costs.set_cost(OpKind::Mul, 3);
        let check = |m: &SearchModel, expected| {
            let dag = extract_dag_scoped(&g, root, &m.costs, shape);
            assert_eq!(dag.report.objective, expected);
            let observed = trace(&g, root, &m.costs, shape);
            assert_eq!(observed.objective, expected);
            assert_eq!(observed.cost, dag.cost());
            assert_eq!(observed.choices, dag.choices);
            assert_eq!(
                observed.shared.is_some(),
                expected != ExtractionObjective::TreeOnly
            );
            for ties in [Ties::Insertion, Ties::Canonical] {
                let (choices, cost) = extract_under(&g, root, &m.costs, shape, ties);
                assert_eq!(cost, dag.cost());
                assert_eq!(choices, dag.choices);
            }
        };
        check(&m, ExtractionObjective::Shared);
        m.extraction_mut().choice = choice::Weights {
            tree: 1,
            ..choice::Weights::ZERO
        };
        check(&m, ExtractionObjective::TreeCheaper);
        m.extraction_mut().run_shared.fixed = 2;
        check(&m, ExtractionObjective::TreeOnly);
        m.extraction_mut().member = member::Weights::ZERO;
        let tree = trace(&g, root, &m.costs, shape).tree;
        assert_ne!(tree.table.cost_of(root, 0), tree.table.cost_of(root, 1));
        assert_eq!(tree.table.rank_of(root, 0), Some(0));
        assert_eq!(tree.table.rank_of(root, 1), Some(0));
        assert_ne!(tree.table.key_of(root, 0), tree.table.key_of(root, 1));
        assert!(!tree.table.is_tie(root));
        m.extraction_mut().member_tie = member::Weights::ZERO;
        let tree = trace(&g, root, &m.costs, shape).tree;
        assert_eq!(tree.table.key_of(root, 0), Some([0, 0]));
        assert!(tree.table.is_tie(root));
    }

    #[test]
    fn a_skipped_member_is_not_an_infinite_tie() {
        let mut table = CandidateTable::with_classes(1);
        let c = EClassId::from_index(0);
        table.settled(
            c,
            1,
            &Priced {
                cost: u64::MAX,
                critical_path: 0,
                own: 0,
                key: [u128::MAX; 2],
                var: crate::ir::Variance::CONST,
            },
        );
        assert_eq!(table.cost_of(c, 0), None);
        assert_eq!(table.rank_of(c, 0), None);
        assert!(!table.is_tie(c));
    }
}
