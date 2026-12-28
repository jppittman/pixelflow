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

use std::collections::HashMap;

use pixelflow_ir::{ExprData, LatticeShape, Node, ShiftCount, SideTable, Term};

use super::and_or::Frozen;
use super::cost::CostFunction;
use super::decision::member;
use super::derivative;
use super::extract::{
    Canonical, ChoiceCost, ExtractionObjective, Insertion, Priced, Pricing, Selection,
    StageRecorder, TieBreak, extract_recorded,
};
use super::graph::EGraph;
use super::node::{EClassId, ENode};
use super::ops::Vocabulary;
use super::shift::{self, ShiftDirection};

// ---------------------------------------------------------------------------
// Recording a pass
// ---------------------------------------------------------------------------

/// Every candidate cost a DP pass computed, indexed by e-class then by node
/// index within the class.
#[derive(Clone, Debug, Default)]
pub struct CandidateTable {
    /// `cost[class][idx]` — the DP cost the pass assigned that candidate.
    pub cost: Vec<Vec<usize>>,
    /// `own[class][idx]` — that candidate's weighted own cost.
    pub own: Vec<Vec<usize>>,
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
    pub fn cost_of(&self, class: EClassId, idx: usize) -> Option<usize> {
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
            row.resize(idx + 1, usize::MAX);
        }
        row[idx] = cost;
        let row = &mut self.own[class.index()];
        if row.len() <= idx {
            row.resize(idx + 1, usize::MAX);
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

/// Which extraction stage settled a class on the node it holds in the final
/// map — the answer to "who lost the witness here".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The winning arm's DP chose it.
    Dp,
    /// Both arms were computed and the *losing* arm held the witness's node
    /// here: min-of-two threw it away.
    MinOfTwo,
}

impl StageTrace {
    /// The winning arm.
    #[must_use]
    pub fn winner(&self) -> &PassTrace {
        match (self.objective, self.shared.as_ref()) {
            (ExtractionObjective::Shared, Some(s)) => s,
            _ => &self.tree,
        }
    }

    /// The losing arm, when there were two.
    #[must_use]
    pub fn loser(&self) -> Option<&PassTrace> {
        match (self.objective, self.shared.as_ref()) {
            (ExtractionObjective::Shared, Some(_)) => Some(&self.tree),
            (ExtractionObjective::TreeCheaper, Some(s)) => Some(s),
            _ => None,
        }
    }

    /// Which stage put `self.choices[class]` where it is, given the node the
    /// witness wanted there.
    #[must_use]
    pub fn stage_of(&self, class: EClassId, wanted: usize) -> Stage {
        let i = class.index();
        if self
            .loser()
            .and_then(|l| l.choices.get(i).copied().flatten())
            == Some(wanted)
        {
            return Stage::MinOfTwo;
        }
        Stage::Dp
    }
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

/// A subterm of the witness that has no e-class in the bigger graph.
///
/// Monotonicity says this cannot happen; it is reported rather than assumed
/// away, because the assumption is exactly what the instrument is testing.
#[derive(Clone, Debug)]
pub struct TermMiss {
    /// The node shape that was not found, rendered.
    pub node: String,
    /// How many subterms had already been mapped when it was hit.
    pub mapped: usize,
}

/// A term's induced choice map over `egraph`'s classes.
#[derive(Clone, Debug)]
pub struct InducedChoices {
    /// `C_T`: one node index per class the term occupies.
    pub choices: Vec<Option<usize>>,
    /// The class the term's root landed in.
    pub root: EClassId,
    /// How many of the term's distinct nodes collapsed onto a class another
    /// of its nodes already occupied — equal in the bigger graph, distinct
    /// in the smaller one. The first in post-order keeps the class, so the
    /// induced map names a term no dearer than the one it was read from.
    pub merges: usize,
    /// Distinct classes the term occupies.
    pub occupied: usize,
}

/// Look `term` up in `egraph`, node by node, without inserting anything.
///
/// The table is built read-only from `class_ids()` × `nodes()` with operands
/// canonicalized by `find`, a fold's body excepted — the memo's content,
/// reached without touching the memo. A subterm that is absent is returned as
/// a [`TermMiss`], never silently skipped.
///
/// # Errors
///
/// [`TermMiss`] when a subterm of `term` has no e-class in `egraph`.
pub fn induce(
    egraph: &EGraph,
    term: Term<'_>,
    vocab: Vocabulary,
) -> Result<InducedChoices, TermMiss> {
    let mut table: HashMap<ENode, (EClassId, usize)> = HashMap::new();
    for class in egraph.class_ids() {
        let canonical = egraph.find(class);
        if canonical != class {
            continue;
        }
        for (idx, node) in egraph.nodes(canonical).enumerate() {
            // A fold's body is keyed as stored. This walk has never read it
            // through `find`, and the miss counts in
            // docs/results/2026-09-08-extraction-witnesses.md were measured
            // that way; reading it would change what the bin reports, which
            // is a decision of its own.
            let key = match node {
                ENode::Reduce { .. } => *node,
                _ => egraph.canonical_node(*node),
            };
            table.entry(key).or_insert((canonical, idx));
        }
    }

    let root = term.node();
    let mut choices: Vec<Option<usize>> = vec![None; egraph.num_classes()];
    let mut memo: SideTable<Option<EClassId>> = root.dag().side_table(None);
    let mut mapped = 0usize;
    let mut merges = 0usize;
    let mut occupied = 0usize;
    let mut root_class = None;

    for n in post_order_term(root) {
        if memo[n].is_some() {
            continue;
        }
        let class_of = |c: Node<'_, ExprData>| memo[c].expect("post-order maps children first");
        let node = match n.get() {
            ExprData::Precision(_) => {
                return Err(TermMiss {
                    node: "precision must be resolved before exact induction".into(),
                    mapped,
                });
            }
            ExprData::Var(i) => ENode::Var(*i),
            ExprData::Const(v) => ENode::Const(*v),
            ExprData::Param(i) => ENode::Param(*i),
            ExprData::Buffer(b) => ENode::Buffer(
                *term.env().buffers.get(usize::from(b.0)).unwrap_or_else(|| {
                    panic!("induce: Buffer({}) is not declared by its term", b.0)
                }),
            ),
            ExprData::Uniform(u) => ENode::Uniform(
                *usize::try_from(u.0)
                    .ok()
                    .and_then(|slot| term.env().uniforms.get(slot))
                    .unwrap_or_else(|| {
                        panic!("induce: Uniform({}) is not declared by its term", u.0)
                    }),
            ),
            ExprData::Placeholder(identity) => {
                panic!("induce: fold index scope {identity} escaped without its binder")
            }
            ExprData::Op(kind) => {
                let kind = *kind;
                if !vocab.admits(kind) {
                    return Err(TermMiss {
                        node: format!("{kind:?} (not in vocabulary)"),
                        mapped,
                    });
                }
                if n.child_count() != kind.arity() {
                    return Err(TermMiss {
                        node: format!("{kind:?} (applied to {} operands)", n.child_count()),
                        mapped,
                    });
                }
                match ShiftDirection::of(kind) {
                    Some(direction) => {
                        let Some((operand, count)) = shift::spelled(n) else {
                            return Err(TermMiss {
                                node: format!(
                                    "{kind:?} (its count is not a literal integer in 0..{})",
                                    ShiftCount::WORD_BITS
                                ),
                                mapped,
                            });
                        };
                        ENode::Shift {
                            direction,
                            count,
                            operand: class_of(operand),
                        }
                    }
                    None if kind == pixelflow_ir::OpKind::Dwrt => {
                        let Some((operand, axis)) = derivative::spelled(n) else {
                            return Err(TermMiss {
                                node: format!("{kind:?} (its axis is not a literal 0 or 1)"),
                                mapped,
                            });
                        };
                        ENode::Derivative {
                            axis,
                            operand: class_of(operand),
                        }
                    }
                    None => {
                        let operands: Vec<EClassId> = n.children().map(class_of).collect();
                        ENode::apply(kind, &operands)
                    }
                }
            }
            ExprData::Reduce(header) => {
                let mut children = n.children();
                let body = children
                    .next()
                    .expect("a Reduce node has its body as its first child");
                let (lo, hi) = header.attach(children);
                ENode::reduce(
                    header.fold(),
                    lo.map(class_of),
                    hi.map(class_of),
                    class_of(body),
                )
            }
            // Not a term a witness graph holds: only the runtime tier's
            // unit walk admits a reference (as a unit's opaque leaf), so a
            // witness term carrying one came from somewhere that skipped
            // the pipeline.
            ExprData::Ref(key) => {
                return Err(TermMiss {
                    node: format!("{key:?} (a reference; expand_refs first)"),
                    mapped,
                });
            }
            ExprData::Apply(key) => {
                return Err(TermMiss {
                    node: format!("{key:?} (an apply; expand_refs first)"),
                    mapped,
                });
            }
        };
        let Some(&(class, idx)) = table.get(&node) else {
            return Err(TermMiss {
                node: format!("{node:?}"),
                mapped,
            });
        };
        memo[n] = Some(class);
        mapped += 1;
        match choices[class.index()] {
            Some(_) => merges += 1,
            None => {
                choices[class.index()] = Some(idx);
                occupied += 1;
            }
        }
        root_class = Some(class);
    }

    Ok(InducedChoices {
        choices,
        root: root_class.expect("a term has at least one node"),
        merges,
        occupied,
    })
}

/// The term's nodes, children before parents, each once.
fn post_order_term(root: Node<'_, ExprData>) -> Vec<Node<'_, ExprData>> {
    enum Task<'a> {
        Visit(Node<'a, ExprData>),
        Emit(Node<'a, ExprData>),
    }
    let mut out = Vec::new();
    let mut seen: SideTable<bool> = root.dag().side_table(false);
    let mut stack = vec![Task::Visit(root)];
    while let Some(t) = stack.pop() {
        match t {
            Task::Visit(n) => {
                if seen[n] {
                    continue;
                }
                stack.push(Task::Emit(n));
                match *n.get() {
                    ExprData::Op(kind) => {
                        // A shift's count is a parameter of the node, as in
                        // `insert`; a shift that cannot be read that way
                        // is visited whole and missed by `induce`.
                        let shift = ShiftDirection::of(kind)
                            .and_then(|_| shift::spelled(n))
                            .map(|(operand, _)| operand);
                        // A derivative's axis likewise.
                        let derivative = (kind == pixelflow_ir::OpKind::Dwrt)
                            .then(|| derivative::spelled(n))
                            .flatten()
                            .map(|(operand, _)| operand);
                        match shift.or(derivative) {
                            Some(operand) => stack.push(Task::Visit(operand)),
                            None => {
                                let children: Vec<_> = n.children().collect();
                                stack.extend(children.into_iter().rev().map(Task::Visit));
                            }
                        }
                    }
                    // A fold's children are its body and each value bound.
                    // Missing one would leave it unmapped and the fold
                    // unmatchable. Reverse, as for an op, so they pop in
                    // `children()` order: the body, then `lo`'s, then `hi`'s.
                    ExprData::Reduce(_) => {
                        let children: Vec<_> = n.children().collect();
                        stack.extend(children.into_iter().rev().map(Task::Visit));
                    }
                    _ => {}
                }
            }
            Task::Emit(n) => {
                if !core::mem::replace(&mut seen[n], true) {
                    out.push(n);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Costing a hypothetical map
// ---------------------------------------------------------------------------

/// The price of the term `choices` names, or `None` when it names none
/// (a cyclic or incomplete map).
///
/// A single swap can make a choice graph cyclic — that is a fact about the
/// swap, not a broken invariant, so this is the form the swap search needs.
#[must_use]
pub fn cost_if_well_founded<C: CostFunction>(
    egraph: &EGraph,
    root: EClassId,
    choices: &[Option<usize>],
    costs: &C,
    shape: LatticeShape,
) -> Option<ChoiceCost> {
    let term = Selection::of_map(egraph.as_frozen(), root, choices).ok()?;
    Some(term.price(egraph.as_frozen(), &Pricing { costs, shape }))
}

/// The classes `choices` reaches from `root`, children before parents.
///
/// # Panics
///
/// If `choices` is not well-founded from `root`.
#[must_use]
pub fn reachable_under(
    egraph: &EGraph,
    root: EClassId,
    choices: &[Option<usize>],
) -> Vec<EClassId> {
    well_founded_term(egraph, root, choices)
        .picks()
        .map(|(class, _)| class)
        .collect()
}

/// Materialize a choice map as an arena — `Optimized::to_arena` for a map
/// this module produced rather than one `Optimizer::run` returned.
///
/// # Panics
///
/// If `choices` is not well-founded from `root`.
#[must_use]
pub fn arena_of(
    egraph: &EGraph,
    root: EClassId,
    choices: &[Option<usize>],
) -> (pixelflow_ir::arena::ExprArena, pixelflow_ir::arena::ExprId) {
    well_founded_term(egraph, root, choices).to_arena(egraph.as_frozen())
}

fn well_founded_term(egraph: &EGraph, root: EClassId, choices: &[Option<usize>]) -> Selection {
    Selection::of_map(egraph.as_frozen(), root, choices).unwrap_or_else(|refused| {
        panic!(
            "witness: the choice map is not well-founded from root {}: {refused}",
            root.0
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::{
        decision::{SearchModel, choice, member},
        extract::extract_dag_scoped,
    };
    use pixelflow_ir::OpKind;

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
                cost: usize::MAX,
                critical_path: 0,
                own: 0,
                key: [u128::MAX; 2],
                var: pixelflow_ir::Variance::CONST,
            },
        );
        assert_eq!(table.cost_of(c, 0), None);
        assert_eq!(table.rank_of(c, 0), None);
        assert!(!table.is_tie(c));
    }
}
