//! Extraction: materialise a concrete arena expression from an e-graph.
//!
//! An e-graph compresses many equivalent expressions. Extraction picks
//! the "best" one according to a cost model and materialises it as an
//! [`pixelflow_ir::ExprArena`].

mod fixed_point;
use super::and_or::{Candidate, Child, Demand, Frozen, Live, LiveTable, Problem};
use super::cost::CostFunction;
use super::decision::{self, Site};
use super::graph::{EGraph, FrozenGraph};
use super::node::{EClassId, ENode};
use super::provenance::ENodeId;
use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;
use pixelflow_ir::{ExprArena, ExprId, LatticeShape, Lit, OpKind, Variance};

/// A witnessed choice map: an e-graph, a root e-class, and a well-founded
/// choice function from every e-class reachable from `root` to the node
/// index selected for it.
///
/// This is the reranker's state, the one choice map the search edits: a swap
/// changes one class's entry and asks whether the map still names a
/// term. "Well-founded" means every reachable e-class has a recorded choice
/// and the choice graph is acyclic (bottom-up realizable) — an unvalidated
/// `Vec<Option<usize>>` can loop forever when walked (a real 2.7GB OOM), and
/// a call site that forgets to backfill it produces that bug silently.
/// `Extraction::from_backfill` establishes it as part of construction, and
/// `Extraction::try_swap` preserves it.
///
/// What extraction *returns* is not this type: a settlement makes its term
/// directly, and a `Selection` is the term. `Extraction::to_selection`
/// converts, and the conversion cannot fail for a value of this type. See
/// docs/archive/plans/2026-08-17-cost-model-domain.md §1 "Extraction (J2)".
pub struct Extraction<'g> {
    egraph: &'g EGraph,
    root: EClassId,
    choices: Vec<Option<usize>>,
}

impl<'g> Extraction<'g> {
    /// The hand-built path's smart constructor: fills any e-class
    /// reachable from `root` still lacking a choice via
    /// [`backfill_well_founded`], then seals the result. Tests and research
    /// harnesses that pin specific node choices come in here.
    ///
    /// # Panics
    ///
    /// Panics if the result is cyclic. A well-founded backfill cannot
    /// itself introduce a cycle — reaching this means the caller sealed a
    /// choice state that was never cycle-checked, which is a bug at the
    /// call site, not a recoverable outcome (NO SILENT FAILURES).
    pub(crate) fn from_backfill(
        egraph: &'g EGraph,
        root: EClassId,
        mut choices: Vec<Option<usize>>,
    ) -> Self {
        let root = egraph.find(root);
        backfill_well_founded(egraph, root, &mut choices);
        assert!(
            !choices_have_cycle_from(egraph, root, &choices),
            "Extraction::from_backfill: choice graph is cyclic after backfill for root {} — \
             a well-founded backfill cannot itself introduce a cycle; the caller sealed a \
             state that was never cycle-checked",
            root.0
        );
        Self {
            egraph,
            root,
            choices,
        }
    }

    /// Bootstrap a well-founded starting extraction for `root` with no prior
    /// cost-model bias.
    #[must_use]
    pub fn bootstrap(egraph: &'g EGraph, root: EClassId) -> Self {
        let choices = alloc::vec![None; egraph.num_classes()];
        Self::from_backfill(egraph, root, choices)
    }

    /// Initialize an [`Extraction`] directly from the Production DP solution
    /// (`extract_dag(egraph, root, costs)`), backfilling any unreachable classes.
    #[must_use]
    pub fn from_dp<C: CostFunction>(egraph: &'g EGraph, root: EClassId, costs: &C) -> Self {
        let dag = extract_dag(egraph, root, costs);
        Self::from_backfill(egraph, root, dag.choices)
    }

    /// Return all canonical e-classes currently reachable from `self.root`
    /// through `self.choices` (in post-order: children before parents).
    #[must_use]
    pub fn active_classes(&self) -> Vec<EClassId> {
        let mut visited = alloc::vec![false; self.egraph.num_classes()];
        let mut out = Vec::new();
        fn dfs(
            ext: &Extraction<'_>,
            class: EClassId,
            visited: &mut [bool],
            out: &mut Vec<EClassId>,
        ) {
            let canonical = ext.egraph.find(class);
            let idx = canonical.index();
            if visited[idx] {
                return;
            }
            visited[idx] = true;
            if let Some(node_idx) = ext.choice(canonical)
                && let Some(node) = ext.egraph.nodes(canonical).nth(node_idx)
            {
                for child in node.children() {
                    dfs(ext, child, visited, out);
                }
            }
            out.push(canonical);
        }
        dfs(self, self.root, &mut visited, &mut out);
        out
    }

    /// The e-graph this extraction selects nodes from.
    #[must_use]
    pub fn egraph(&self) -> &'g EGraph {
        self.egraph
    }

    /// The extraction's (canonical) root e-class.
    #[must_use]
    pub fn root(&self) -> EClassId {
        self.root
    }

    /// The chosen node index for `class`, if `class` is reachable from
    /// [`Self::root`]. `None` for classes outside the extraction.
    #[must_use]
    pub fn choice(&self, class: EClassId) -> Option<usize> {
        let idx = self.egraph.find(class).index();
        self.choices.get(idx).copied().flatten()
    }

    /// Variance histogram (fraction const / frame-uniform / scanline-uniform
    /// / pixel-varying) of the CHOSEN nodes, not the class-wide fact
    /// (`EGraph::variance`, an intersection over every member).
    ///
    /// Materialises the term once and classifies that arena — P1(c) of
    /// docs/archive/plans/2026-08-17-cost-model-domain.md: once a rewrite merges a
    /// pixel-varying node into a class alongside a constant one, the
    /// class-wide fact reports CONST regardless of which node the
    /// extraction actually chose, so only the materialised DAG describes
    /// what was picked.
    #[must_use]
    pub fn chosen_variance(&self) -> [f32; crate::nnue::factored::SCALAR_FEATURE_COUNT] {
        let (arena, _root) = self.to_selection().to_arena(self.egraph.as_frozen());
        crate::nnue::factored::variance_histogram(&arena)
    }

    /// Materialize this extraction's chosen DAG into a fresh [`ExprArena`].
    #[must_use]
    pub fn to_arena(&self) -> (pixelflow_ir::ExprArena, pixelflow_ir::ExprId) {
        self.to_selection().to_arena(self.egraph.as_frozen())
    }

    /// The term this extraction names.
    ///
    /// # Panics
    ///
    /// If the map is not well-founded, which a value of this type cannot be:
    /// reaching the panic is a bug in the constructor or the swap that made
    /// it, not a recoverable outcome.
    pub(crate) fn to_selection(&self) -> Selection {
        Selection::of_map(self.egraph.as_frozen(), self.root, &self.choices).unwrap_or_else(
            |refused| {
                panic!(
                    "Extraction::to_selection: the map is not well-founded from root {}: {refused}",
                    self.root.0
                )
            },
        )
    }

    /// Attempt to build a candidate extraction that swaps `class`'s choice
    /// to `node_idx`, backfilling any newly-introduced children and
    /// rejecting (returning `None`) if the swap closes a cycle through
    /// already-chosen classes.
    ///
    /// This is [`IncrementalExtractor::extract_choices_only`]'s
    /// per-candidate constructor — unlike [`Extraction::from_backfill`], a
    /// cycle here is a normal search outcome (reject this candidate, try
    /// another), not a bug.
    ///
    /// ## Acyclicity check scope, and the one case it does NOT match
    /// `choices_have_cycle_from` bit-for-bit
    ///
    /// The check is scoped to `canonical`'s own new outgoing edges
    /// ([`choices_have_cycle_through`]) rather than re-walking the whole
    /// tree from `root`: this swap changes exactly one vertex's outgoing
    /// edge — `canonical`'s — plus adds fresh backfilled subtrees hanging
    /// off `node_idx`'s children, each internally acyclic by construction
    /// ([`backfill_well_founded`] never revisits a class that already has a
    /// choice, so a backfilled region can only ever terminate by joining
    /// the pre-existing tree, not by cutting back into it). PROVIDED
    /// `canonical` is itself currently reachable from `root`, a graph
    /// mutated at exactly one vertex's outgoing edge gains a cycle if and
    /// only if that vertex becomes reachable from itself through the new
    /// edge, so checking forward reachability from `node_idx`'s children
    /// back to `canonical` is equivalent to (but bounded by the
    /// forward-reachable set from the new children, not the whole
    /// root-reachable tree, unlike) a full re-walk from root.
    ///
    /// That proviso can fail: `extract_choices_only`'s refinement loop
    /// takes its `active` class list once per pass and then mutates
    /// `current_extraction` as it goes, so a class visited later in the
    /// same pass can, by the time its own `try_swap` call runs, no longer
    /// be root-reachable at all — an earlier accepted swap in the same
    /// pass severed the only path to it. For such a `canonical`, this
    /// check and a full `choices_have_cycle_from(root)` walk can disagree
    /// (this one may reject a "cycle" the root walk would call
    /// unreachable-hence-irrelevant, or the reverse). That disagreement
    /// never reaches an observable output, though: every consumer that
    /// scores or materialises a candidate walks forward from `root` only
    /// ([`Extraction::to_selection`], which is what a [`Reranker`]'s score is
    /// computed from), so a `canonical` unreachable from root is invisible
    /// to it regardless of what this function decides; accept or reject,
    /// the candidate's score is bit-identical to `current_cost` and it
    /// never wins the refinement loop's strict `<` comparison.
    #[must_use]
    pub fn try_swap(&self, class: EClassId, node_idx: usize) -> Option<Self> {
        let canonical = self.egraph.find(class);
        let mut choices = self.choices.clone();
        choices[canonical.index()] = Some(node_idx);

        let new_children = operation_operands(self.egraph.nodes(canonical).nth(node_idx));

        for &child in new_children {
            backfill_well_founded(self.egraph, child, &mut choices);
        }

        // A leaf swap (Var/Const/Buffer, or an Op with no children) adds no
        // outgoing edge at all, so it cannot possibly close a cycle — only
        // removes `canonical`'s old edges, which can only ever break a
        // cycle, never create one. Skip the walk entirely rather than
        // paying for a reachability check with nothing to find.
        if !new_children.is_empty() {
            let has_cycle =
                choices_have_cycle_through(self.egraph, canonical, new_children, &choices);
            if has_cycle {
                return None;
            }
        }

        Some(Self {
            egraph: self.egraph,
            root: self.root,
            choices,
        })
    }

    /// Simultaneously replace multiple distinct e-classes' chosen nodes in one
    /// atomic compound move, avoiding order-dependent intermediate cycles.
    ///
    /// Returns `None` if the combined selection introduces a cycle reachable
    /// through any swapped class.
    #[must_use]
    pub fn try_swap_many(&self, swaps: &[(EClassId, usize)]) -> Option<Self> {
        if swaps.is_empty() {
            return Some(Self {
                egraph: self.egraph,
                root: self.root,
                choices: self.choices.clone(),
            });
        }
        let mut choices = self.choices.clone();
        for &(class, node_idx) in swaps {
            let canonical = self.egraph.find(class);
            choices[canonical.index()] = Some(node_idx);
        }
        for &(class, node_idx) in swaps {
            let canonical = self.egraph.find(class);
            let new_children = operation_operands(self.egraph.nodes(canonical).nth(node_idx));
            for &child in new_children {
                backfill_well_founded(self.egraph, child, &mut choices);
            }
        }
        for &(class, node_idx) in swaps {
            let canonical = self.egraph.find(class);
            let new_children = operation_operands(self.egraph.nodes(canonical).nth(node_idx));
            if !new_children.is_empty()
                && choices_have_cycle_through(self.egraph, canonical, new_children, &choices)
            {
                return None;
            }
        }
        Some(Self {
            egraph: self.egraph,
            root: self.root,
            choices,
        })
    }
}

// ============================================================================
// Swap-refinement search (Reranker seam)
// ============================================================================
//
// The extraction-head program that used to drive this search with a trained
// NNUE tied the static table on schedule-free kernels (workshop paper on
// branch `claude/workshop-writeup`, PR #1072, closed without merging — not
// in this tree; see docs/compiler/2026-09-01-schedule-cost-model-denotation.md)
// — but JP's ruling on the
// program's SHAPE was narrower than "delete everything it touched":
// "I don't think what we have was the correct shape. I think it's right as
// an idea. [...] Egraph extraction is the place where code gen's schedule
// choice is going to go." What was wrong was a bag-of-edges MLP that
// predicted TOTAL cost and tried to replace the additive table outright;
// what was right is this local search — swap one e-class's choice, rescore,
// keep strict improvements — as the reranking primitive a future
// non-additive cost model needs. So the search stays, generic over a
// [`Reranker`] seam with no implementation shipped: the NNUE-specific
// scoring is deleted with the program that trained it, not the search that
// used to call it.

/// A pluggable scoring function for [`IncrementalExtractor`]'s
/// swap-refinement search. Lower is better — the search treats this as a
/// cost, not a probability or utility, and accepts a candidate only on a
/// strict improvement.
///
/// No implementation ships in this crate. This trait is the seam a future
/// residual reranker over the additive latency-prior table plugs into; only
/// test-only rerankers exist today (see `egraph::extract::tests`).
pub trait Reranker {
    /// Score the DAG `extraction` selects, materialised as `arena` — the
    /// arena `extraction`'s term materializes as, computed once per
    /// candidate by the search loop.
    fn score(&self, extraction: &Extraction<'_>, arena: &pixelflow_ir::ExprArena) -> f64;
}

/// Incremental swap-refinement extractor, generic over a [`Reranker`].
///
/// [`Extraction::from_backfill`] constructs a well-founded starting witness.
/// The policy prices another round of swaps and ranks each class's members
/// within its inspection allowance. Only strict improvements by the
/// external objective can replace a choice. Refinement stops at a fixed
/// point or after ten rounds even if the policy would continue.
pub struct IncrementalExtractor<'a, R: Reranker + ?Sized> {
    reranker: &'a R,
    policy: &'a decision::Extraction,
}

impl<'a, R: Reranker + ?Sized> IncrementalExtractor<'a, R> {
    /// Bound and order inspections under an external strict objective.
    #[must_use]
    pub fn with_policy(reranker: &'a R, policy: &'a decision::Extraction) -> Self {
        Self { reranker, policy }
    }

    fn inspections(
        &self,
        graph: &EGraph,
        class: EClassId,
        ranked: &mut Vec<(u128, usize, ENodeId)>,
    ) -> usize {
        use decision::{refine, scan};
        ranked.clear();
        let p = self.policy;
        let mut inputs = refine::Inputs {
            fixed: 1,
            ..refine::Inputs::default()
        };
        for (position, tag) in graph.tags(class).enumerate() {
            let node = graph.as_frozen().node(tag);
            inputs.members += 1;
            inputs.operands += node.children_slice().len() as u128;
            let rank = p.trace.price(
                Site::Refine(class, position),
                scan::COLUMNS,
                scan::Inputs::observe(position, node).row(),
                p.refine.row(),
            );
            ranked.push((rank, position, tag));
        }
        ranked.sort_unstable();
        let limit = p.trace.price(
            Site::RefineLimit(class),
            refine::COLUMNS,
            inputs.row(),
            p.refine_limit.row(),
        );
        usize::try_from(limit.min(inputs.members))
            .expect("inspection count cannot exceed class size")
    }

    /// Run the extraction refinement loop and return `(score, extraction)`.
    ///
    /// [`Extraction::to_selection`] on the result is the extracted DAG.
    #[must_use]
    pub fn extract_choices_only<'g>(
        &self,
        egraph: &'g EGraph,
        root_class: EClassId,
    ) -> (f64, Extraction<'g>) {
        const MAX_PASSES: usize = 10;

        // Pass 1: Bootstrap with a well-founded choice per reachable e-class.
        // For unmerged classes this is the original expression's node; where
        // saturation merges reordered node lists it is the first admissible
        // node instead — refinement below then improves whatever valid
        // start this provides.
        let num_classes = egraph.num_classes();
        let choices: Vec<Option<usize>> = alloc::vec![None; num_classes];
        let mut current_extraction = Extraction::from_backfill(egraph, root_class, choices);
        let mut current_cost = self.score(&current_extraction);
        let mut ranked = Vec::new();

        let mut accepted = 0;
        for completed in 0..MAX_PASSES {
            let active = self.get_active_classes(&current_extraction);
            if !self.policy.try_refining(decision::round::Inputs {
                fixed: 1,
                active: active.len() as u128,
                completed: completed as u128,
                accepted,
            }) {
                break;
            }
            accepted = 0;

            for &class in &active {
                let canonical = egraph.find(class);
                // One member: nothing to swap to.
                if egraph.nodes(canonical).nth(1).is_none() {
                    continue;
                }

                let current_node_idx = current_extraction.choice(canonical).unwrap_or_else(|| {
                    panic!(
                        "extract_choices_only: e-class {} is active (reachable from root) \
                         but has no recorded choice — backfill_well_founded should have \
                         populated every class returned by get_active_classes",
                        canonical.0
                    )
                });

                // Best-improvement: evaluate ALL candidates, pick the
                // cheapest. Each candidate is evaluated on a COMPLETE choice
                // state (the swap applied AND the newly reachable subtree
                // backfilled, cycle-checked via `Extraction::try_swap`), so
                // the state scored is the state adopted.
                let mut best_swap_cost = current_cost;
                let mut best_swap: Option<Extraction<'g>> = None;

                let limit = self.inspections(egraph, canonical, &mut ranked);
                for &(_, node_idx, tag) in ranked.iter().take(limit) {
                    let node = egraph.as_frozen().node(tag);
                    if node_idx == current_node_idx {
                        continue;
                    }

                    // Skip self-referential candidates (would create cycles).
                    {
                        let children = node.children_slice();
                        if children.iter().any(|&c| egraph.find(c) == canonical) {
                            continue;
                        }
                    }

                    // Rejects candidates that close a cycle through classes
                    // that already held choices.
                    let Some(candidate) = current_extraction.try_swap(canonical, node_idx) else {
                        continue;
                    };

                    let test_cost = self.score(&candidate);
                    if test_cost < best_swap_cost {
                        best_swap_cost = test_cost;
                        best_swap = Some(candidate);
                    }
                }

                if let Some(swapped) = best_swap {
                    // Adopt EXACTLY the state that was cycle-checked and
                    // scored — no post-acceptance re-derivation.
                    current_extraction = swapped;
                    current_cost = best_swap_cost;
                    accepted += 1;
                }
            }

            if accepted == 0 {
                break; // Fixpoint
            }
        }

        (current_cost, current_extraction)
    }

    /// Materialise `extraction` and hand it to `self.reranker`.
    fn score(&self, extraction: &Extraction<'_>) -> f64 {
        let (arena, _root) = extraction
            .to_selection()
            .to_arena(extraction.egraph().as_frozen());
        let score = self.reranker.score(extraction, &arena);
        assert!(
            score.is_finite(),
            "external e-graph reranker returned a non-finite score"
        );
        score
    }

    /// Walk the current best tree and collect active (reachable) e-class IDs.
    fn get_active_classes(&self, extraction: &Extraction<'_>) -> Vec<EClassId> {
        let egraph = extraction.egraph();
        let root = extraction.root();

        let mut active = Vec::new();
        let mut visited: alloc::vec::Vec<bool> = alloc::vec![false; egraph.num_classes()];
        let mut stack = vec![root];

        while let Some(class) = stack.pop() {
            let canonical = egraph.find(class);
            let idx = canonical.index();
            if visited[idx] {
                continue;
            }
            visited[idx] = true;

            active.push(canonical);

            let node_idx = extraction.choice(canonical).unwrap_or_else(|| {
                panic!(
                    "get_active_classes: e-class {} reachable from root has no recorded \
                     choice — extract_choices_only must call backfill_well_founded \
                     transitively before invoking get_active_classes",
                    canonical.0
                )
            });
            if let Some(node) = egraph.nodes(canonical).nth(node_idx) {
                {
                    let children = node.children_slice();
                    for &child in children {
                        stack.push(child);
                    }
                }
            }
        }

        active
    }
}

/// Fill in a **well-founded** choice for every e-class reachable from
/// `start` that doesn't yet have a recorded choice.
///
/// This restores the invariant relied on throughout `extract_choices_only`
/// and its helpers (`get_active_classes`, the refinement loop, and
/// `Extraction::to_selection`): every e-class reachable from the root via the
/// *currently chosen* nodes has a `Some` entry in `choices`, and the choice
/// graph is a DAG.
///
/// The previous version filled `Some(0)` (the "original/first" node) — which
/// is only the original expression's node for an UNMERGED class. After
/// saturation unions, a class's node list is a merge, so two classes can each
/// hold a node referencing the other at index 0 and the node-0 choice
/// function is CYCLIC. A cyclic bootstrap is unrecoverable downstream: every
/// refinement swap fails the cycle check (the pre-existing cycle is reachable
/// no matter what is swapped) and the cyclic set flows to materialization
/// (observed: a full-DEV bench run died by OOM there; the restart-DFS
/// `break_choice_cycles` repair did not terminate on the same graph).
///
/// So the fill is constructed well-founded instead of repaired after the
/// fact: Kahn-style admission. A class is admitted once ANY of its nodes has
/// all children admitted (leaves admit immediately; classes that already hold
/// a choice count as admitted, since their subtrees are complete by this same
/// invariant). The admitted node is recorded as the choice. Every well-formed
/// e-graph admits all reachable classes — each class was created holding a
/// node whose children existed before it, so creation order is a topological
/// witness — and a class that never admits is a corrupt graph, reported by
/// panic rather than papered over.
///
/// # Panics
///
/// Panics if some reachable class cannot be admitted (the e-graph holds a
/// class none of whose nodes has admissible children — a structurally corrupt
/// graph, never a rewrite judgment call).
fn backfill_well_founded(egraph: &EGraph, start: EClassId, choices: &mut [Option<usize>]) {
    let num_classes = choices.len();

    // Scope: canonical classes reachable from `start` through EVERY node of
    // each not-yet-chosen class. Classes with an existing choice are complete
    // subtrees and stop the walk.
    let mut scope_pos: Vec<Option<usize>> = alloc::vec![None; num_classes];
    let mut scope: Vec<EClassId> = Vec::new();
    let mut stack = alloc::vec![egraph.find(start)];
    while let Some(class) = stack.pop() {
        let canonical = egraph.find(class);
        let idx = canonical.index();
        if idx >= num_classes || scope_pos[idx].is_some() || choices[idx].is_some() {
            continue;
        }
        scope_pos[idx] = Some(scope.len());
        scope.push(canonical);
        for node in egraph.nodes(canonical) {
            {
                let children = (node).children_slice();
                for &child in children {
                    stack.push(egraph.find(child));
                }
            }
        }
    }
    if scope.is_empty() {
        return;
    }

    // Per (scope class, node): how many child references still await
    // admission. Duplicate children count once per occurrence. Reverse edges
    // record which (class, node) counters to decrement when a class admits.
    let mut pending: Vec<Vec<usize>> = Vec::with_capacity(scope.len());
    let mut reverse: Vec<Vec<(usize, usize)>> = alloc::vec![Vec::new(); scope.len()];
    let mut ready: Vec<EClassId> = Vec::new();
    for (pos, &canonical) in scope.iter().enumerate() {
        let mut per_node = Vec::new();
        let mut any_ready = false;
        for (node_idx, node) in egraph.nodes(canonical).enumerate() {
            let mut count = 0usize;
            {
                let children = (node).children_slice();
                for &child in children {
                    let child_idx = egraph.find(child).index();
                    if let Some(child_pos) = scope_pos[child_idx] {
                        count += 1;
                        reverse[child_pos].push((pos, node_idx));
                    }
                }
            }
            if count == 0 {
                any_ready = true;
            }
            per_node.push(count);
        }
        pending.push(per_node);
        if any_ready {
            ready.push(canonical);
        }
    }

    let mut admitted = 0usize;
    let mut queue: alloc::collections::VecDeque<EClassId> = ready.into_iter().collect();
    while let Some(class) = queue.pop_front() {
        let idx = class.index();
        if choices[idx].is_some() {
            continue; // Admitted through an earlier queue entry.
        }
        let pos = scope_pos[idx].expect("queued class is in scope");
        let node_idx = pending[pos]
            .iter()
            .position(|&count| count == 0)
            .expect("queued class has a zero-pending node");
        choices[idx] = Some(node_idx);
        admitted += 1;
        for &(parent_pos, parent_node) in &reverse[pos] {
            pending[parent_pos][parent_node] -= 1;
            if pending[parent_pos][parent_node] == 0 {
                queue.push_back(scope[parent_pos]);
            }
        }
    }

    assert!(
        admitted == scope.len(),
        "backfill_well_founded: {} of {} reachable e-classes cannot be given a well-founded \
         choice — the e-graph holds classes none of whose nodes has admissible children, which \
         is structural corruption, not a rewrite outcome (root {})",
        scope.len() - admitted,
        scope.len(),
        start.0
    );
}

/// Check whether the current extraction choices contain a cycle reachable from `root`.
fn choices_have_cycle_from(egraph: &EGraph, root: EClassId, choices: &[Option<usize>]) -> bool {
    let num_classes = egraph.num_classes();
    let mut color: Vec<u8> = alloc::vec![0; num_classes];
    let mut stack: Vec<(EClassId, bool)> = alloc::vec![(root, false)];

    while let Some((class, children_done)) = stack.pop() {
        let canonical = egraph.find(class);
        let idx = canonical.index();
        if idx >= num_classes {
            continue;
        }

        if children_done {
            color[idx] = 2;
            continue;
        }

        match color[idx] {
            1 => return true,
            2 => continue,
            _ => {}
        }

        color[idx] = 1;
        stack.push((canonical, true));

        // `unwrap_or(0)` here is an ANALYSIS default, not an identity
        // sentinel, and the difference is why it stays: a class with no
        // recorded choice contributes no edge to the extracted DAG, so
        // walking its node 0 can only add phantom edges — which can only
        // report a cycle that is not there (a rejected swap, i.e. cost),
        // never miss one that is. Nothing materialised comes out of here;
        // the one place a missing choice would become a wrong *term* is
        // `Selection::of_map`, which refuses it instead.
        let node_idx = choices.get(idx).and_then(|o| *o).unwrap_or(0);
        for &child in operation_operands(egraph.nodes(canonical).nth(node_idx))
            .iter()
            .rev()
        {
            stack.push((child, false));
        }
    }

    false
}

/// Push `op` over `operands` into `arena`, at the count the operands give.
///
/// One to three operands are the arena's unary, binary and ternary builders,
/// which check the arity; any other count goes to `push_nary`, which checks
/// none, so the arity is asserted here (`Tuple` takes any count).
fn push_op(arena: &mut ExprArena, op: OpKind, operands: &[ExprId]) -> ExprId {
    match *operands {
        [a] => arena.push_unary(op, a),
        [a, b] => arena.push_binary(op, a, b),
        [a, b, c] => arena.push_ternary(op, a, b, c),
        _ => {
            assert!(
                op.takes(operands.len()),
                "extraction: {op:?} given {} operands",
                operands.len()
            );
            arena.push_nary(op, operands)
        }
    }
}

/// The operand classes of an operation node, a shift's one operand included;
/// none for any other node, which is what the reachability walks below follow.
fn operation_operands(node: Option<&ENode>) -> &[EClassId] {
    match node {
        Some(ENode::Op { children, .. }) => children,
        Some(ENode::Shift { operand, .. }) => core::slice::from_ref(operand),
        _ => &[],
    }
}

/// Check whether `canonical` is forward-reachable from `new_children` by
/// following `choices`. Used by [`Extraction::try_swap`] as the equivalent,
/// but far cheaper, replacement for a full [`choices_have_cycle_from`]
/// re-walk from root — see that method's doc comment for why scoping the
/// check to the one changed vertex's new edges is sound. Plain reachability
/// (no gray/black coloring) is enough here, unlike
/// [`choices_have_cycle_from`]: we are not distinguishing "cycle" from
/// "revisited via legitimate DAG sharing" for the whole tree, only asking
/// whether ANY forward path from the new edges leads back to `canonical` —
/// which is exactly what a cycle through the swapped vertex means.
///
/// Bounded by the size of the forward-reachable set from `new_children`,
/// not `egraph.num_classes()`.
fn choices_have_cycle_through(
    egraph: &EGraph,
    canonical: EClassId,
    new_children: &[EClassId],
    choices: &[Option<usize>],
) -> bool {
    let num_classes = choices.len();
    let mut visited: alloc::collections::BTreeSet<EClassId> = alloc::collections::BTreeSet::new();
    let mut stack: Vec<EClassId> = new_children.to_vec();

    while let Some(class) = stack.pop() {
        let c = egraph.find(class);
        if c == canonical {
            return true;
        }
        let idx = c.index();
        if idx >= num_classes || !visited.insert(c) {
            continue;
        }
        // Same analysis default as `choices_have_cycle_from`, safe for the
        // same reason: extra edges can only over-report reachability, which
        // costs a rejected swap and never a wrong term.
        let node_idx = choices.get(idx).and_then(|o| *o).unwrap_or(0);
        stack.extend_from_slice(operation_operands(egraph.nodes(c).nth(node_idx)));
    }

    false
}

// ============================================================================
// Selection
// ============================================================================

/// The term an extraction names, as the DAG it is: one entry per distinct
/// chosen e-class, children before parents.
///
/// Denotation: a well-founded choice of one e-node per class, restricted to
/// the classes the root reaches through the nodes chosen. Everything a caller
/// asks of it is one fold over [`Self::picks`] in order: [`Self::price`] and
/// [`Self::to_arena`] each read an operand's value at a position that was
/// filled earlier in the same pass. Neither walks the e-graph to find order or
/// reachability, and neither can meet a missing choice or a cycle, because
/// neither is representable here.
///
/// The order is the left-to-right DFS post-order of the chosen DAG, first
/// occurrence winning. It is *an* order every fold needs and *the* order the
/// materializer needs: [`pixelflow_ir::ExprArena`] numbers its nodes (and
/// numbers buffer and uniform slots) in the order they are embedded, so a
/// different topological order (settle order, for one) is a different arena
/// and different bytes. The one place an unwell-founded choice can be refused
/// is the constructor that takes a hand-built map, [`Selection::of_map`].
///
/// Graph-free on purpose — an [`Optimized`](super::Optimized) owns one and is
/// cloned and stored beside graphs it does not borrow — so the folds that
/// need a node's payload take the e-graph, and check the entry they read still
/// has the shape it was selected with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Selection {
    /// The canonical root class; the last pick.
    root: EClassId,
    picks: Vec<Pick>,
    /// The picks' operands, concatenated: for each operand slot of the chosen
    /// node, the position in [`Self::picks`] of the class it names, always
    /// earlier than the pick that names it. `Mul(a, a)` has `a` twice.
    operands: Vec<usize>,
}

/// One class and the e-node chosen for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pick {
    class: EClassId,
    /// The chosen node, by id in the graph the selection was made from.
    node: ENodeId,
    /// This pick's operands are `operands[previous.operands_end..operands_end]`.
    operands_end: usize,
}

/// Why a hand-built choice map names no term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// A class the root reaches through the chosen nodes has no choice.
    Missing(EClassId),
    /// A class's choice is past its last e-node.
    OutOfBounds { class: EClassId, idx: usize },
    /// A class reaches itself through the nodes chosen: no finite term.
    Cyclic(EClassId),
}

impl core::fmt::Display for Refused {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::Missing(class) => write!(
                f,
                "e-class {} is reachable from the root but has no recorded choice",
                class.0
            ),
            Self::OutOfBounds { class, idx } => {
                write!(f, "e-class {} chose node {idx}, past its last", class.0)
            }
            Self::Cyclic(class) => write!(
                f,
                "extraction choices are CYCLIC: e-class {} is reached again through its own \
                 chosen descendants, so the choice names no finite term",
                class.0
            ),
        }
    }
}

/// A DFS post-order under construction: the picks emitted so far and where
/// each emitted class sits.
struct PostOrder {
    picks: Vec<Pick>,
    operands: Vec<usize>,
}

impl PostOrder {
    fn new() -> Self {
        Self {
            picks: Vec::new(),
            operands: Vec::new(),
        }
    }

    /// Emit `class` with `operand_positions` as its operands; returns its
    /// position.
    fn emit(
        &mut self,
        class: EClassId,
        node: ENodeId,
        operand_positions: impl Iterator<Item = usize>,
    ) -> usize {
        self.operands.extend(operand_positions);
        self.picks.push(Pick {
            class,
            node,
            operands_end: self.operands.len(),
        });
        self.picks.len() - 1
    }

    fn finish(self, root: EClassId) -> Selection {
        Selection {
            root,
            picks: self.picks,
            operands: self.operands,
        }
    }
}

impl Selection {
    /// The selection a settlement made: `pick` is the node index each settled
    /// class settled on.
    ///
    /// Walks the problem's own rows, so it needs no class-id lookup beyond
    /// matching an operand to its row, and no check: a class settles strictly
    /// after the children of the candidate it settles on, so a child is
    /// emitted before its parent, and the `expect`s below are the assertion
    /// that settlement said so.
    fn settled(problem: Problem<'_>, pick: impl Fn(Live) -> Option<usize>) -> Self {
        let (egraph, graph) = (problem.egraph(), problem.graph());
        let mut order = PostOrder::new();
        let mut position: LiveTable<Option<usize>> = graph.table(None);
        let mut entered = graph.table(false);
        let root = graph.root_live();
        entered[root] = true;
        // (class, how many of its candidate's distinct children are entered).
        let mut stack = alloc::vec![(root, 0usize)];

        while let Some(&mut (live, ref mut entered_children)) = stack.last_mut() {
            let idx = pick(live).expect("a class a chosen candidate needs is settled");
            let candidate = graph
                .candidate(live, idx)
                .expect("a settled pick is one of its class's e-nodes");
            let row = graph.children(candidate);
            if let Some(child) = row.get(*entered_children) {
                *entered_children += 1;
                if !entered[child.live] {
                    entered[child.live] = true;
                    stack.push((child.live, 0));
                }
                continue;
            }
            let class = candidate.class();
            let node = graph.node_id(candidate);
            let operands = egraph.node(node).children_slice().iter().map(|&operand| {
                let operand = egraph.find(operand);
                let child = row
                    .iter()
                    .find(|child| graph.class(child.live) == operand)
                    .expect("a candidate's row names every class its e-node does");
                position[child.live].expect("a settled class's children are emitted before it")
            });
            position[live] = Some(order.emit(class, node, operands));
            stack.pop();
        }
        order.finish(graph.root())
    }

    /// The selection a hand-built choice map names, or why it names none.
    ///
    /// For a map nothing has vouched for: a test's, a research harness's, a
    /// reranker's search state. Extraction does not come through here — a
    /// settlement makes its [`Selection`] directly — and the differential
    /// assertion in `costed` checks the two constructions agree.
    ///
    /// Entries for classes the root does not reach through the chosen nodes
    /// are ignored, so a backfilled or stale map is as good as an exact one.
    pub(crate) fn of_map(
        egraph: &FrozenGraph,
        root: EClassId,
        choices: &[Option<usize>],
    ) -> Result<Self, Refused> {
        let root = egraph.find(root);
        let mut order = PostOrder::new();
        let mut position: Vec<Option<usize>> = alloc::vec![None; egraph.num_classes()];
        let mut entered: Vec<bool> = alloc::vec![false; egraph.num_classes()];
        entered[root.index()] = true;
        // (class, chosen node, how many operands are entered).
        let mut stack: Vec<(EClassId, ENodeId, usize)> = Vec::new();
        let chosen = |class: EClassId| -> Result<ENodeId, Refused> {
            let idx = choices
                .get(class.index())
                .copied()
                .flatten()
                .ok_or(Refused::Missing(class))?;
            egraph
                .tags(class)
                .nth(idx)
                .ok_or(Refused::OutOfBounds { class, idx })
        };
        stack.push((root, chosen(root)?, 0));

        while let Some(&mut (class, node, ref mut entered_operands)) = stack.last_mut() {
            let operands = egraph.node(node).children_slice();
            if let Some(&operand) = operands.get(*entered_operands) {
                *entered_operands += 1;
                let child = egraph.find(operand);
                if !entered[child.index()] {
                    entered[child.index()] = true;
                    stack.push((child, chosen(child)?, 0));
                }
                continue;
            }
            // An operand entered but not yet emitted is an ancestor on the
            // stack: the choices close a loop through it.
            let mut positions = Vec::with_capacity(operands.len());
            for &operand in operands {
                let child = egraph.find(operand);
                positions.push(position[child.index()].ok_or(Refused::Cyclic(child))?);
            }
            position[class.index()] = Some(order.emit(class, node, positions.into_iter()));
            stack.pop();
        }
        Ok(order.finish(root))
    }

    /// The canonical root class.
    pub(crate) fn root(&self) -> EClassId {
        self.root
    }

    /// How many classes the term has: its distinct nodes.
    pub(crate) fn len(&self) -> usize {
        self.picks.len()
    }

    /// The classes the term reaches and the node chosen for each, by id,
    /// children before parents.
    pub(crate) fn picks(&self) -> impl Iterator<Item = (EClassId, ENodeId)> + '_ {
        self.picks.iter().map(|pick| (pick.class, pick.node))
    }

    /// The node chosen at `position`, checked against `egraph`.
    ///
    /// A selection is read beside the graph it was made from. A pick names its
    /// node by id, so the check is membership, O(1): the node is not retired,
    /// and its id finds to the pick's class, which is still canonical. Ids are
    /// per graph and every graph mints from 0, so another graph can pass that
    /// check; the arity check is a second, independent tell.
    fn node<'g>(&self, egraph: &'g FrozenGraph, position: usize) -> &'g ENode {
        let Pick {
            class, node: tag, ..
        } = self.picks[position];
        let node = egraph
            .node_for_tag(class, tag)
            .filter(|_| egraph.find(class) == class)
            .unwrap_or_else(|| {
                panic!(
                    "Selection: node {} is not a member of e-class {} in this e-graph — the \
                     selection was made from another graph, or this one has since merged the \
                     class away or retired the node",
                    tag.0, class.0
                )
            });
        assert_eq!(
            node.children_slice().len(),
            self.operands_of(position).len(),
            "Selection: the node chosen for e-class {} has a different arity in this e-graph \
             — the selection was made from another graph",
            class.0
        );
        node
    }

    fn operands_of(&self, position: usize) -> &[usize] {
        let start = match position {
            0 => 0,
            _ => self.picks[position - 1].operands_end,
        };
        &self.operands[start..self.picks[position].operands_end]
    }

    /// This selection as a choice map over `egraph`'s classes: each pick's
    /// position in its class's members, `Some` for the classes it reaches.
    /// Walks each pick's class to find the position, for the callers that keep
    /// positions (the reranker's `Optimized::choices`).
    pub(crate) fn to_map(&self, egraph: &FrozenGraph) -> Vec<Option<usize>> {
        let mut map = alloc::vec![None; egraph.num_classes()];
        for (class, node) in self.picks() {
            let idx = egraph
                .tags(class)
                .position(|tag| tag == node)
                .expect("a pick is a member of its class");
            map[class.index()] = Some(idx);
        }
        map
    }

    /// Materialise the term as an arena, and the id of its root.
    ///
    /// One node per class, in pick order, so a class reached twice is one
    /// `ExprId` used twice. A shift is written the way the arena spells it,
    /// its count as a `Const` second operand emitted just before it.
    pub(crate) fn to_arena(&self, egraph: &FrozenGraph) -> (ExprArena, ExprId) {
        self.to_arena_with_refs(egraph, |key| {
            panic!(
                "Selection::to_arena: ENode::Ref({key:?}) requires owning KernelRef handles; \
                 use to_arena_with_refs"
            )
        })
    }

    /// [`Self::to_arena`], resolving each admitted [`ENode::Ref`] key to the
    /// caller's owning [`pixelflow_ir::KernelRef`].
    pub(crate) fn to_arena_with_refs(
        &self,
        egraph: &FrozenGraph,
        mut resolve_ref: impl FnMut(pixelflow_ir::KernelKey) -> pixelflow_ir::KernelRef,
    ) -> (ExprArena, ExprId) {
        let mut arena = ExprArena::with_capacity(self.len());
        let mut ids: Vec<ExprId> = Vec::with_capacity(self.len());
        let mut operand_ids: Vec<ExprId> = Vec::new();
        for position in 0..self.len() {
            operand_ids.clear();
            operand_ids.extend(
                self.operands_of(position)
                    .iter()
                    .map(|&operand| ids[operand]),
            );
            let id = match self.node(egraph, position) {
                ENode::Partition { .. }
                | ENode::Collect { .. }
                | ENode::At { .. }
                | ENode::Pair(_)
                | ENode::Lift { .. }
                | ENode::Extent(_) => {
                    unreachable!("a collection cannot occur inside a scalar expression")
                }
                ENode::Var(var) => arena.push_var(*var),
                ENode::Const(lit) => arena.push_lit(*lit),
                // One slot per distinct identity, and the assertion that a
                // repeat identity agrees on extents, both live in
                // `declare_buffer`: declaring a buffer is what the
                // destination representation does, not what the selection does.
                ENode::Buffer(decl) => {
                    let slot = arena.declare_buffer(*decl);
                    arena.push_buffer(slot)
                }
                // Same rule: the decl (identity and default) is redeclared by
                // the destination arena, one slot per identity.
                ENode::Uniform(decl) => {
                    let slot = arena.declare_uniform(*decl);
                    arena.push_uniform(slot)
                }
                // The slot index is the whole node; it means the same thing in
                // the destination arena.
                ENode::Param(slot) => arena.push_param(*slot),
                // A unit comes back as its owning reference: its body is
                // optimized by itself and linked after extraction
                // (`pixelflow_ir::passes::link`).
                ENode::Ref { key } => arena.push_ref(resolve_ref(*key)),
                ENode::Op { op, .. } => push_op(&mut arena, *op, &operand_ids),
                ENode::Shift {
                    direction, count, ..
                } => {
                    operand_ids.push(arena.push_lit(Lit::Real(count.literal())));
                    push_op(&mut arena, direction.op(), &operand_ids)
                }
                ENode::Reduce { header, .. } => {
                    let (lo, hi) = header.attach(operand_ids[1..].iter().copied());
                    arena.push_reduce(header.fold(), lo, hi, operand_ids[0])
                }
            };
            ids.push(id);
        }
        let root = *ids.last().expect("a selection holds at least its root");
        (arena, root)
    }

    /// The price of the term, in both shapes that matter.
    ///
    /// Prices *this* term and minimizes nothing: no node is reconsidered. A
    /// node's op cost is weighted by [`LatticeShape::evals`] of the variance
    /// of the form chosen below it, so a subexpression that depends on
    /// nothing is priced once per call and an X-dependent one once per
    /// sample. Leaves are free (`CostModel::node_op_cost`), so under
    /// [`LatticeShape::POINT`] `ChoiceCost::dag` equals the latency-prior
    /// cost of the arena [`Self::to_arena`] builds from the same term, **when
    /// the term holds no fold**: a fold's body is a scope paid `trips` times
    /// ([`Self::dag_price`]), which the arena's node count does not see.
    ///
    /// Approximation limits, recorded rather than hidden (JP-15, JP-112): a
    /// fold body gets no hoisting credit, so a binder-invariant node inside it
    /// is paid per trip though codegen hoists it; an `If`'s exclusivity is
    /// judged against its own operands, so a node an outer parent also reads
    /// is paid in full there and again at half inside the `If` (an
    /// overcharge, never an undercharge); and extraction is greedy
    /// bottom-up, so a richer graph can still extract a worse term (E5).
    pub(crate) fn price<C: CostFunction>(
        &self,
        egraph: &FrozenGraph,
        pricing: &Pricing<'_, C>,
    ) -> ChoiceCost {
        self.price_over(Frozen::new(egraph, self.root()).problem(), pricing)
    }

    fn price_over<C: CostFunction>(
        &self,
        problem: Problem<'_>,
        pricing: &Pricing<'_, C>,
    ) -> ChoiceCost {
        self.price_evaluations(problem, pricing.costs, |v| pricing.shape.evals(v))
    }

    pub(super) fn price_evaluations<C: CostFunction>(
        &self,
        problem: Problem<'_>,
        costs: &C,
        evals: impl Fn(Variance) -> u64,
    ) -> ChoiceCost {
        let egraph = problem.egraph();
        let mut tree: Vec<usize> = Vec::with_capacity(self.len());
        let mut cp: Vec<usize> = Vec::with_capacity(self.len());
        let mut variance: Vec<Variance> = Vec::with_capacity(self.len());
        let mut owns: Vec<usize> = Vec::with_capacity(self.len());
        let mut shapes: Vec<Scoped> = Vec::with_capacity(self.len());
        for position in 0..self.len() {
            let node = self.node(egraph, position);
            let operands = self.operands_of(position);
            let pick_of = |class: EClassId| {
                let class = egraph.find(class);
                operands
                    .iter()
                    .copied()
                    .find(|&operand| self.picks[operand].class == class)
                    .expect("a chosen node's operands are picks")
            };
            let node_variance = node.variance(
                |key| egraph.ref_variance(key),
                |child| variance[pick_of(child)],
            );
            // A fold whose value bounds were chosen as literals is priced as
            // the fold over them, as the settlement priced it: the operands
            // are the classes' settled picks, so the claim and the price read
            // the same literals.
            let twin = node.literal_twin(|class| self.node(egraph, pick_of(class)).literal());
            let form = twin.as_ref().unwrap_or(node);
            let (own, cp_own) = node_prices(costs, form, node_variance, evals(node_variance));
            // Saturating throughout: a tree cost is exponential in the sharing
            // it refuses to price, so it reaches the ceiling on real inputs.
            let demand = problem.graph().demand(self.picks[position].node);
            let below = below(
                costs,
                form,
                demand,
                operands.iter().map(|&operand| tree[operand]),
            );
            tree.push(own.saturating_add(below));
            cp.push(cp_own.saturating_add(critical_path_below(
                form,
                operands.iter().map(|&operand| cp[operand]),
            )));
            variance.push(node_variance);
            owns.push(own);
            shapes.push(match form {
                ENode::Reduce { header, .. } => Scoped::Fold {
                    trips: costs.trips(*header),
                },
                ENode::Op { op: OpKind::If, .. } => Scoped::If(demand),
                _ => Scoped::Plain,
            });
        }
        let dag = self.dag_price(&owns, &shapes, costs.extraction());
        ChoiceCost {
            tree: *tree.last().expect("a selection holds at least its root"),
            dag,
            critical_path: *cp.last().expect("a selection holds at least its root"),
        }
    }

    /// The DAG price of the term: what each distinct node costs, paid once,
    /// with two nodes opening a **scope**.
    ///
    /// Every node has a *reach set* `R(n)`, the nodes its price covers, and an
    /// effective own cost. `R(n)` is `n` and the reach sets of its operands,
    /// except that
    ///
    /// - a **fold** leaves its body out of the set it hands up and pays
    ///   `trips` times the body's price (the sum of the body's effective costs
    ///   over `R(body)`): what a fold body shares with the code around it is
    ///   shared inside it, and charged in both;
    /// - an **`If`** hands up `R(m) ∪ (R(a) ∩ R(b))` and pays half the
    ///   effective cost of what is exclusive to one arm, `R(a) ∖ (R(m) ∪ R(b))`
    ///   and its mirror, rounded half up. A guard skips an arm's own block, and
    ///   an arm owns what no other operand reads (AGENTS.md, "`If` guards its
    ///   arms"). What an arm shares with its mask or the other arm runs
    ///   unguarded and is paid in full, once.
    ///
    /// The price is the sum of the effective costs over `R(root)`. This is the
    /// one definition [`shared_dag_dp_pass`] settles by, so the claim and the
    /// price agree, and on a term with no sharing it is the tree price
    /// ([`below`]). Exclusivity is judged against the `If`'s own operands, not
    /// the whole program: a node an outer parent also reads is left out of the
    /// `If`'s set, so it is paid in full by that parent *and* at half inside
    /// the `If`. That overcharges (it never undercharges) and is recorded as
    /// the approximation limit. No node gets hoisting credit.
    fn dag_price(&self, owns: &[usize], shapes: &[Scoped], prices: &decision::Extraction) -> usize {
        // The selected program is topological. Give its classes dense
        // indices in that order, then use the same reach sets as settlement.
        // Every edge is known, so a last read retires the whole row.
        self.price_selection(owns, shapes, prices, ReachSets::new(self.len(), usize::MAX))
    }

    fn price_selection(
        &self,
        owns: &[usize],
        shapes: &[Scoped],
        prices: &decision::Extraction,
        mut sets: ReachSets,
    ) -> usize {
        let mut readers = alloc::vec![0usize; self.len()];
        for &i in &self.operands {
            readers[i] += 1;
        }
        for position in 0..self.len() {
            let me = Live::from_index(position);
            let operands = self.operands_of(position);
            let (largest, extra, below) = match shapes[position] {
                Scoped::Plain => {
                    let (largest, below) =
                        sets.union(operands.iter().copied().map(Live::from_index));
                    (largest, 0, below)
                }
                Scoped::Fold { trips } => {
                    let (&body, bounds) = operands.split_first().expect("a fold has a body");
                    let body = sets.total[Live::from_index(body)];
                    let (largest, below) = sets.union(bounds.iter().copied().map(Live::from_index));
                    (largest, fold_work(body, trips), below)
                }
                Scoped::If(demand) => {
                    let &[mask, yes, no] = operands else {
                        unreachable!("an If has three operands")
                    };
                    let (yes, no) = demand.arms(yes, no);
                    let (half, kept) = sets.if_scope(
                        Live::from_index(mask),
                        Live::from_index(yes),
                        Live::from_index(no),
                        prices,
                    );
                    (None, half, kept)
                }
            };
            let own = owns[position].saturating_add(extra);
            let total = own.saturating_add(below);
            if position + 1 == self.len() {
                return total;
            }
            assert!(
                sets.commit(me, largest, own, total),
                "insufficient reach storage for selected expression"
            );
            for &i in operands {
                readers[i] = readers[i].checked_sub(1).expect("unexpected operand");
                if readers[i] == 0 {
                    sets.retire(Live::from_index(i));
                }
            }
        }
        unreachable!("a selection has a root")
    }
}

// ============================================================================
// DAG-Aware Extraction
// ============================================================================

/// What an extraction settled on: the node chosen for every class it
/// settled, the price of the term the root reaches through them, and which
/// objective found it.
///
/// The term itself is a `Selection`, not readable outside the crate. The
/// settlement that chose it made it once, and pricing and materializing are
/// folds over it. In the crate, `ExtractedDAG::to_arena` materializes it;
/// outside, the only materializer is [`extract`], pending a decision on a
/// public `ExtractedDAG::to_arena`. [`Self::choices`] is the settlement's
/// record, kept for the callers that read it.
#[derive(Clone, Debug)]
pub struct ExtractedDAG {
    /// The root e-class of the expression.
    pub root: EClassId,

    /// The node settled on for each class settlement reached, by canonical
    /// e-class id: a superset of the term, which holds only the classes the
    /// root reaches through the nodes chosen. Nothing materializes from this
    /// field; editing it does not change the term.
    pub choices: Vec<Option<usize>>,

    /// The term: the classes the root reaches through [`Self::choices`],
    /// children before parents.
    pub(super) selection: Selection,

    /// **Tree** cost of the term: every child summed at every use, so
    /// sharing is never priced. This is the objective the
    /// extraction DP minimizes, and it is *not* what the emitted kernel pays
    /// — see [`Self::dag_cost`], which is the number a caller asking "what
    /// will this kernel cost?" wants. On `shader:julia_set` the two are
    /// ~1.4e7 and 716 (`docs/results/2026-09-02-extraction-gap.md`).
    ///
    /// Read from the term returned, so it describes the term this struct
    /// returns (#1111). Before that fix it was the DP's own table total after
    /// a repair had rewritten picks under it, which named a different term on
    /// 132 of 302 measured kernels.
    pub total_cost: usize,

    /// **DAG** cost of the term: each distinct chosen e-class priced once,
    /// which is what the emitted kernel pays. The term materializes as one
    /// arena node per reachable e-class and codegen let-binds the shared
    /// ones, so under
    /// [`LatticeShape::POINT`] this equals the latency-prior cost of that
    /// arena — the property every measurement in this repo assumes when it
    /// re-costs the materialized arena instead of reading a field here.
    ///
    /// The DP does not minimize this (#1116); it is the honest price of what
    /// the DP happened to choose.
    pub dag_cost: usize,

    /// **Critical-path** latency of the term: exact max-plus DP over the
    /// chosen DAG in unweighted op-cost units (matching
    /// [`CostModel::critical_path_cost`](super::cost::CostModel::critical_path_cost)).
    /// The default secondary member row favors shorter paths at equal work.
    pub critical_path: usize,

    /// Which objective the term came from, and what the
    /// sharing-aware pass cost to find out. A number quoted from this struct
    /// without its objective is a number from an unknown extractor.
    pub report: ExtractionReport,
}

/// Which of `extract_dag_scoped`'s objectives produced the returned term.
///
/// Production compares the true DAG costs and never regresses relative to
/// tree alone. A custom policy can compare a different combination of the
/// two measured costs and program size, or skip the shared pass entirely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtractionObjective {
    /// Both objectives ran; the sharing-aware term was cheaper.
    Shared,
    /// Both objectives ran; the tree term was no dearer (ties go to it).
    TreeCheaper,
    /// Only the tree objective produced a term. Consult the pass stats to
    /// distinguish a policy skip from the reach-set memory ceiling.
    TreeOnly,
    /// The choices were supplied from outside the two-objective DP — a
    /// `Reranker`'s. Neither objective's pass ran.
    External,
}

impl ExtractionObjective {
    /// The name the telemetry record and the measurement harnesses print.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::TreeCheaper => "tree_cheaper",
            Self::TreeOnly => "tree_only",
            Self::External => "external",
        }
    }
}

/// What `shared_dag_dp_pass` cost, whether or not it finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedPassStats {
    /// Classes reachable from the root — the set the pass's reach sets
    /// range over. On a saturated glyph a third of the e-graph.
    pub live_classes: usize,
    /// Bytes the reach sets held when the pass ended: at its completion,
    /// or at the point it crossed [`SHARED_DAG_PASS_BYTE_BUDGET`] and was
    /// abandoned (then the first total above the budget). A deterministic
    /// function of the e-graph, so two hosts report the same number.
    pub reach_bytes: usize,
}

/// The objective behind an [`ExtractedDAG`], with the sharing-aware pass's
/// accounting beside it. Carried by [`ExtractedDAG::report`] and
/// [`Optimized::extraction`](super::Optimized::extraction), and emitted by
/// the `saturation-telemetry` record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtractionReport {
    /// Which term was returned.
    pub objective: ExtractionObjective,
    /// Absent when a policy skipped the pass or choices came from an
    /// external reranker. Present even when the pass hit its memory limit.
    pub shared_pass: Option<SharedPassStats>,
    /// What the winning arm's DP believed it had chosen, against the term it
    /// actually named. `None` only under [`ExtractionObjective::External`],
    /// where no DP ran. See [`ClaimAudit`].
    pub audit: Option<ClaimAudit>,
}

impl ExtractionReport {
    /// Choices supplied from outside the DP: no objective, no pass.
    #[must_use]
    pub fn external() -> Self {
        Self {
            objective: ExtractionObjective::External,
            shared_pass: None,
            audit: None,
        }
    }
}

/// Which column of [`ChoiceCost`] a DP arm's own minimized value is on.
///
/// The two arms of `extract_dag_scoped` minimize *different quantities* —
/// `tree_dp_pass` a tree cost, `shared_dag_dp_pass` a DAG cost — and a
/// claim read off one arm's table means nothing beside the other column. The
/// scale is carried rather than inferred from [`ExtractionObjective`] because
/// a number whose units live in a comment is a number something will
/// eventually compare wrongly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostScale {
    /// [`ChoiceCost::tree`] — every child summed at every use.
    Tree,
    /// [`ChoiceCost::dag`] — each distinct chosen e-class priced once.
    Dag,
}

impl CostScale {
    /// The column of `cost` this scale names.
    #[must_use]
    pub fn of(self, cost: ChoiceCost) -> usize {
        match self {
            Self::Tree => cost.tree,
            Self::Dag => cost.dag,
        }
    }

    /// The name the measurement harnesses print.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tree => "tree",
            Self::Dag => "dag",
        }
    }
}

/// The winning DP arm's own minimized value at the root, and the scale it is
/// on — the objective the extractor **minimized**, beside the price the
/// kernel **pays** ([`ExtractedDAG::dag_cost`]).
///
/// Those have to be the same number. `fold_components` settles a class
/// strictly after the children of the candidate it settles on, so its map is
/// well-founded, nothing downstream rewrites a pick, and every reach set is
/// final before a parent reads it. When they are not the same number the
/// extractor is minimizing something no one pays — which is what the DFS
/// post-order it replaced did, claiming **281** for a chrome term costing
/// **4,564,003,324** at a 50,000-class cap
/// (`docs/results/2026-09-08-cse-mispricing.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClaimAudit {
    /// The winning arm's minimized value at the root, read from its own DP.
    pub claimed: usize,
    /// Which of [`ChoiceCost`]'s columns [`Self::claimed`] is comparable to.
    pub scale: CostScale,
}

impl ClaimAudit {
    /// The signed error of the claim against the term actually returned:
    /// `claimed - actual` on [`Self::scale`]'s column. Negative means the DP
    /// believed the term cheaper than it is — the direction in which more
    /// graph buys a worse choice.
    #[must_use]
    pub fn signed_error(&self, cost: ChoiceCost) -> i128 {
        self.claimed as i128 - self.scale.of(cost) as i128
    }
}

impl ExtractedDAG {
    /// Materialise the term as an arena, in `graph`, the graph it was
    /// extracted from.
    pub(crate) fn to_arena(&self, graph: &FrozenGraph) -> (ExprArena, ExprId) {
        self.selection.to_arena(graph)
    }

    /// [`Self::to_arena`], resolving admitted [`ENode::Ref`] leaves through `resolve_ref`.
    pub(crate) fn to_arena_with_refs(
        &self,
        graph: &FrozenGraph,
        resolve_ref: impl FnMut(pixelflow_ir::KernelKey) -> pixelflow_ir::KernelRef,
    ) -> (ExprArena, ExprId) {
        self.selection.to_arena_with_refs(graph, resolve_ref)
    }

    /// The reported costs as a [`ChoiceCost`].
    #[must_use]
    pub fn cost(&self) -> ChoiceCost {
        ChoiceCost {
            tree: self.total_cost,
            dag: self.dag_cost,
            critical_path: self.critical_path,
        }
    }
}

/// The variance of one e-node, given the variance already chosen for the
/// classes below it — [`ENode::variance`], the transfer function the
/// e-graph's class fact is seeded by, fed the chosen forms instead. A fold's
/// bound index drops out, which is what makes `Σ_i f(i)` frame-uniform when
/// `f` reads nothing but the index, and therefore hoistable out of the pixel
/// loop.
///
/// A node reading its own class (a cycle) counts as fully
/// varying — the conservative direction, since it can only make a form look
/// more expensive, never less.
fn node_variance(
    egraph: &FrozenGraph,
    node: &ENode,
    best_var: &[Variance],
    canonical: EClassId,
) -> Variance {
    if node
        .children_slice()
        .iter()
        .any(|&child| egraph.find(child) == canonical)
    {
        return Variance::ALL;
    }
    node.variance(
        |key| egraph.ref_variance(key),
        |child| best_var[egraph.find(child).index()],
    )
}

/// The cost of one *settled* extraction, in both of the shapes that matter.
///
/// The two numbers differ by exactly how much sharing the choice function
/// induces, and the gap is not cosmetic: on `shader:julia_set` the tree cost
/// is ~1.4e7 against a DAG cost of 716, a 20,000x sharing ratio
/// (`docs/results/2026-09-02-extraction-gap.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChoiceCost {
    /// Every child summed at every use — **sharing is never priced**, so a
    /// subterm reached ten times is paid ten times. This is the objective
    /// `extract_dag_scoped`'s DP minimizes, which is why it is reported:
    /// comparing the DP against a reference means comparing this number.
    pub tree: usize,

    /// Each distinct chosen e-class priced **once** — what the emitted kernel
    /// actually pays, since the term materializes as exactly one arena node
    /// per reachable e-class and codegen let-binds the shared ones.
    ///
    /// A caller asking "what will this kernel cost?" wants this number.
    pub dag: usize,

    /// Exact max-plus critical-path latency through the chosen DAG, in
    /// unweighted op-cost units (matching
    /// [`CostModel::critical_path_cost`](super::cost::CostModel::critical_path_cost)).
    pub critical_path: usize,
}

/// The production extraction of `root`, priced at [`LatticeShape::POINT`].
pub fn extract_dag<C: CostFunction>(egraph: &EGraph, root: EClassId, costs: &C) -> ExtractedDAG {
    extract_dag_scoped(egraph, root, costs, LatticeShape::POINT)
}

/// The arena [`extract_dag`] selects, with the tree cost it reports: the
/// production extractor's choices through the production seal.
///
/// Not a second extractor: it owns no extraction. It exists as the
/// materializer for a caller holding a saturated graph and a
/// [`CostFunction`] the [`CostModel`](super::cost::CostModel) table cannot
/// express, which [`Optimized::to_arena`](super::optimizer::Optimized::to_arena)
/// cannot take (`pixelflow-codegen`'s `halve_fold_jit` prices loops out).
/// Its name and shape are pending the decision on a public materializer for
/// an [`ExtractedDAG`]; in-crate callers use [`extract_dag`] and
/// `ExtractedDAG::to_arena` directly.
pub fn extract<C: CostFunction>(
    egraph: &EGraph,
    root: EClassId,
    costs: &C,
) -> (pixelflow_ir::ExprArena, pixelflow_ir::ExprId, usize) {
    let dag = extract_dag(egraph, root, costs);
    let (arena, arena_root) = dag.to_arena(egraph.as_frozen());
    (arena, arena_root, dag.total_cost)
}

/// [`extract_dag`], pricing each node by how often the lattice evaluates it.
///
/// The cost of a program is not the cost of its text but of its execution:
/// a node's op cost is multiplied by [`LatticeShape::evals`] of the variance
/// of the form chosen for it, so a subexpression that depends on nothing (a
/// uniform's arithmetic) is priced once per call, one that depends only on Y
/// once per row, and one that touches X once per sample. Every extent is
/// known at compile time, so the weight is a count rather than an ordinal
/// preference — except inside a surviving fold, where `evals` prices a node
/// that reads the binder as per-sample and without the fold's trip count.
///
/// That single change is what makes extraction the thing that *decides* the
/// factorization: given `(X + u) + u` for a uniform `u`, and its
/// reassociation `X + (u + u)`, both two adds, the second leaves one of them
/// outside the pixel loop and is therefore cheaper by a factor of the frame —
/// which loop-invariant code motion after the fact can only discover, never
/// choose between.
///
/// [`LatticeShape::POINT`] weights everything by one, so `extract_dag`'s
/// behavior is unchanged.
///
/// # The objective (#1116)
///
/// The DP this used to be summed each child's `best_cost`, which is a
/// **tree** cost: a class used ten times was charged ten times in the
/// objective and emitted once in the kernel, so the thing minimized was not
/// the thing paid. On `shader:julia_set` the two numbers were ~1.4e7 and 716.
///
/// The fix is to carry, alongside each class's cost, **the set of classes
/// its chosen sub-DAG contains**, and to price that set — each member once.
/// A parent unions its children's sets, so a class two siblings both reach is
/// paid for once, and `Mul(a, a)` pays for `a` once. At every class the number
/// being minimized is then the true DAG cost of the sub-DAG rooted there, and
/// at the root it is exactly [`ExtractedDAG::dag_cost`]: the objective and the
/// price are the same quantity. See [`shared_dag_dp_pass`].
///
/// It remains an approximation of the extraction optimum, which is NP-hard —
/// the choice is still made greedily bottom-up, so a locally dear class that
/// would have paid for itself upstream is still passed over. What it is not is
/// an approximation of the *objective*: nothing here charges for sharing.
///
/// The stock policy runs both objectives, returning the cheaper term by
/// true DAG cost with ties going to the tree pass. Custom policies can
/// change this objective and the decision to run the second pass. The
/// reach-set limit applies regardless of model ([SHARED_DAG_PASS_BYTE_BUDGET]).
pub fn extract_dag_scoped<C: CostFunction>(
    egraph: &EGraph,
    root: EClassId,
    costs: &C,
    shape: LatticeShape,
) -> ExtractedDAG {
    extract_dag_over(
        Frozen::new(egraph.as_frozen(), root).problem(),
        &Pricing { costs, shape },
    )
}

/// [`extract_dag_scoped`] over a problem already read from its e-graph: what
/// a caller that extracts the same saturated graph at several shapes calls,
/// so the live set, the candidates and the parent index are built once and
/// each shape adds its weights and its settlement.
pub(crate) fn extract_dag_over<C: CostFunction>(
    problem: Problem<'_>,
    pricing: &Pricing<'_, C>,
) -> ExtractedDAG {
    extract_recorded(problem, pricing, Insertion, || (), |_, _, _| {})
}

/// Both production and witness replay use this driver. The recorder is
/// created only for a pass that actually runs. A finished term is observed
/// after repricing and before the choice between settled terms.
pub(crate) fn extract_recorded<C: CostFunction, T: TieBreak + Copy, R: StageRecorder>(
    problem: Problem<'_>,
    pricing: &Pricing<'_, C>,
    ties: T,
    record: impl Fn() -> R,
    mut finished: impl FnMut(R, &[Option<usize>], ChoiceCost),
) -> ExtractedDAG {
    let Pricing { costs, shape } = *pricing;
    let at = problem;
    let mut dp = Dp::new(costs, shape, ties, record());
    let tree = costed(at, tree_dp_pass(problem, &mut dp), CostScale::Tree, pricing);
    finished(dp.into_recorder(), &tree.choices, tree.cost);
    let policy = costs.extraction();
    if !policy.try_shared(decision::pass::Inputs {
        fixed: 1,
        classes: at.graph().len() as u128,
        nodes: tree.selection.len() as u128,
        repeated: tree.cost.tree.saturating_sub(tree.cost.dag) as u128,
    }) {
        return assemble(tree, ExtractionObjective::TreeOnly, None);
    }
    let mut run = Dp::new(costs, shape, ties, record());
    let pass = shared_dag_dp_pass(problem, &mut run, SHARED_DAG_PASS_BYTE_BUDGET);
    let stats = Some(pass.stats);
    let Some(dp) = pass.outcome else {
        return assemble(tree, ExtractionObjective::TreeOnly, stats);
    };
    let shared = costed(at, dp, CostScale::Dag, pricing);
    finished(run.into_recorder(), &shared.choices, shared.cost);
    // The comparison is between two *re-costed* terms, never between the two
    // DPs' own tables: those are on different scales (`CostScale`). Both sides
    // here are `Selection::price` of a settled term under the same `costs`
    // and the same `shape`, so the min is like against like.
    let score = |site, term: &CostedChoices| {
        policy.settled(
            site,
            decision::choice::Inputs {
                tree: term.cost.tree as u128,
                dag: term.cost.dag as u128,
                nodes: term.selection.len() as u128,
            },
        )
    };
    let tree_score = score(Site::Tree, &tree);
    if score(Site::Shared, &shared) < tree_score {
        return assemble(shared, ExtractionObjective::Shared, stats);
    }
    assemble(tree, ExtractionObjective::TreeCheaper, stats)
}

/// The most memory `shared_dag_dp_pass` may hold in reach sets before it
/// gives up and `extract_dag_scoped` returns the tree term as
/// [`ExtractionObjective::TreeOnly`].
///
/// The pass's memory is the sum of its reach sets, each held in whichever
/// form is smaller (see `Reach`), so the worst case is the dense bound
/// `live_classes² / 8` bytes — a chain, where every class reaches every
/// class below it — and real kernels sit far under it: the reach sets are
/// the sub-DAGs of the chosen terms, and most of a saturated glyph's live
/// classes are variants deep inside one Bézier segment with a sub-DAG of a
/// few hundred classes. Calibrated on the 2026-09-08 class-cap sweep
/// (`docs/results/2026-09-08-class-cap-sweep.md`): the number is set so
/// that no DEV kernel at the shipped `classical` cap comes near it and the
/// dense worst case is still bounded to a size a glyph bake can hold
/// transiently — the sets are allocated once per extraction and dropped at
/// its end. A budget in bytes rather than classes because bytes are what
/// the gate protects, and the class count was a proxy that fired on the
/// whole e-graph while the pass was sized by the third of it the root
/// reaches.
pub const SHARED_DAG_PASS_BYTE_BUDGET: usize = 256 << 20;

/// What a term is priced under: the cost function and the lattice that weights
/// each node by how often it is evaluated.
pub(crate) struct Pricing<'a, C> {
    pub(crate) costs: &'a C,
    pub(crate) shape: LatticeShape,
}

/// A settled term, the cost of it, and what the DP that produced it claimed
/// it was worth.
struct CostedChoices {
    choices: Vec<Option<usize>>,
    selection: Selection,
    cost: ChoiceCost,
    audit: ClaimAudit,
}

/// The two terms [`extract_dag_scoped`] chooses between: `(tree, shared)`.
///
/// `tree` is the pre-#1116 extractor, arithmetic for arithmetic, and exists
/// so the A/B that justifies the sharing-aware objective can be run against
/// the thing it replaced rather than against a remembered number.
#[cfg(test)]
pub(crate) fn extract_dag_objectives<C: CostFunction>(
    egraph: &EGraph,
    root: EClassId,
    costs: &C,
    shape: LatticeShape,
) -> (ExtractedDAG, ExtractedDAG) {
    (
        extract_dag_tree_arm(egraph, root, costs, shape),
        extract_dag_shared_arm(egraph, root, costs, shape),
    )
}

/// The tree-cost arm on its own — the pre-#1116 extractor, and the control
/// the objective A/B and its cost measurement are run against.
#[cfg(test)]
pub(crate) fn extract_dag_tree_arm<C: CostFunction>(
    egraph: &EGraph,
    root: EClassId,
    costs: &C,
    shape: LatticeShape,
) -> ExtractedDAG {
    let frozen = Frozen::new(egraph.as_frozen(), root);
    let term = costed(
        frozen.problem(),
        tree_dp_pass(frozen.problem(), &mut Dp::production(costs, shape)),
        CostScale::Tree,
        &Pricing { costs, shape },
    );
    // `shared_pass: None` — the pass was not run, as opposed to run and
    // abandoned, which is what production's `TreeOnly` carries.
    assemble(term, ExtractionObjective::TreeOnly, None)
}

/// The sharing-aware arm on its own (#1116). Runs the pass to completion
/// whatever it costs — an A/B that silently swapped its arm for the tree
/// term above some size would be measuring nothing — so a graph that would
/// exceed [`SHARED_DAG_PASS_BYTE_BUDGET`] in production is the caller's
/// memory to spend here.
#[cfg(test)]
pub(crate) fn extract_dag_shared_arm<C: CostFunction>(
    egraph: &EGraph,
    root: EClassId,
    costs: &C,
    shape: LatticeShape,
) -> ExtractedDAG {
    let frozen = Frozen::new(egraph.as_frozen(), root);
    let pass = shared_dag_dp_pass(
        frozen.problem(),
        &mut Dp::production(costs, shape),
        usize::MAX,
    );
    let choices = pass
        .outcome
        .expect("an unbounded shared pass cannot run out of budget");
    let term = costed(
        frozen.problem(),
        choices,
        CostScale::Dag,
        &Pricing { costs, shape },
    );
    assemble(term, ExtractionObjective::Shared, Some(pass.stats))
}

/// Price the term a settlement selected.
///
/// The settlement made the [`Selection`] itself: a class settles strictly
/// after the children of the candidate it settles on, so the term is
/// well-founded by construction and no pick changes after the DP made it.
///
/// The cost is of the term being RETURNED, not of the DP's running table:
/// the DP's claim and the returned term's price are separate numbers (#1111),
/// and this fold is what keeps them from being confused.
fn costed<C: CostFunction>(
    at: Problem<'_>,
    dp: DpOutcome,
    scale: CostScale,
    pricing: &Pricing<'_, C>,
) -> CostedChoices {
    let DpOutcome {
        choices,
        selection,
        root_cost,
        root_critical_path,
    } = dp;
    // Two constructions of one value — the settlement's, over its own rows,
    // and the hand-built map's, over the e-graph with its checks — so each
    // is the other's differential test on every extraction any test performs.
    debug_assert_eq!(
        Ok(&selection),
        Selection::of_map(at.egraph(), at.root(), &choices).as_ref(),
        "the selection a settlement made and the one its settled map names are different terms"
    );
    let cost = selection.price_over(at, pricing);
    let audit = ClaimAudit {
        claimed: root_cost,
        scale,
    };
    // The DP minimizes `claimed`; the caller pays `cost`. `fold_components`
    // settles a class strictly after the children of the candidate it settles
    // on, so nothing rewrites a pick and every reach set is final before its
    // parent reads it — they are the same term, so they must be the same
    // number. An extractor whose objective differs from the price of what it
    // returns is optimizing something no one pays, which is exactly what the
    // DFS post-order did (docs/results/2026-09-08-cse-mispricing.md).
    //
    // A `debug_assert` rather than a test: this way every extraction any test
    // in the workspace performs is a self-consistency check, which is the only
    // way to cover corpora this crate cannot name. The defect this closes was
    // found by it firing on core-term's terminal scene.
    debug_assert_eq!(
        audit.claimed,
        audit.scale.of(cost),
        "extraction claim/price mismatch on the {:?} scale: the DP settled the root at \
         {claimed}, but the term its map names costs tree {tree} / dag {dag} — the objective \
         and the price have come apart",
        audit.scale,
        claimed = audit.claimed,
        tree = cost.tree,
        dag = cost.dag,
    );
    debug_assert_eq!(
        root_critical_path, cost.critical_path,
        "extraction critical_path mismatch on the {:?} scale: the DP settled the root at \
         {root_critical_path}, but the term its map names has critical_path {}",
        audit.scale, cost.critical_path,
    );
    CostedChoices {
        choices,
        selection,
        cost,
        audit,
    }
}

/// The result of an extraction: the priced term and the objective that found
/// it.
fn assemble(
    costed: CostedChoices,
    objective: ExtractionObjective,
    shared_pass: Option<SharedPassStats>,
) -> ExtractedDAG {
    let CostedChoices {
        choices,
        selection,
        cost,
        audit,
    } = costed;
    ExtractedDAG {
        root: selection.root(),
        choices,
        selection,
        total_cost: cost.tree,
        dag_cost: cost.dag,
        critical_path: cost.critical_path,
        report: ExtractionReport {
            objective,
            shared_pass,
            audit: Some(audit),
        },
    }
}

/// Derive local work and latency from one hardware quote. Work uses
/// the schedule frequency. Latency charges a single combiner for a fold
/// with at least two trips, so merely splitting a loop cannot halve it.
fn node_prices(
    costs: &impl CostFunction,
    node: &ENode,
    variance: Variance,
    weight: u64,
) -> (usize, usize) {
    let unit = costs.node_cost(node, None);
    let work = costs.extraction().own(node, variance, unit, weight);
    let latency = match node {
        ENode::Reduce { header, .. } => {
            let combines =
                usize::try_from(costs.trips(*header).saturating_sub(1)).unwrap_or(usize::MAX);
            match combines {
                0 => 0,
                n => unit / n,
            }
        }
        _ => unit,
    };
    (work, latency)
}

/// **What `node`'s children cost per evaluation of `node`**, from each
/// operand's cost in operand order: a tree cost, so an operand named twice is
/// charged twice. Saturating throughout.
///
/// Their sum, for everything but a fold and an `If`.
///
/// A fold `⊕_{[lo,hi)} f` evaluates `f` once per index, and codegen emits a
/// surviving fold as a loop that runs its body exactly that many times
/// (`pixelflow_ir::passes::legalize_back`), so its body is charged `len` times.
/// Pricing it once would tell the extractor a 34-piece fold costs what one
/// piece costs, which is how an unpriced fold turns the e-graph's unrolling
/// (`PeelFold`, `HalveFold`) off — it would keep every fold, unconditionally,
/// because folding would always look free. This is the multiplier the fold's
/// own [`CostModel::node_op_cost`](super::CostModel::node_op_cost) arm deliberately leaves out: a node's cost
/// cannot see its children's, and this is the one place that number is in
/// hand. The two halves sum to [`CostModel::fold_cost`](super::CostModel::fold_cost), the one formula for a
/// fold's price. The trip count is *local to the fold node*, which is what
/// makes it exact: `PeelFold` rewrites `⊕_{[lo,hi)} f` to
/// `f(hi-1) ⊕ ⊕_{[lo,hi-1)} f`, keeping the same binder and the same body
/// e-class, so after saturation one slot carries folds of many different
/// lengths over one shared body and no per-slot number is right for it.
///
/// The trips are the cost function's ([`CostFunction::trips`]), and
/// a price site hands `below` a fold's priced form ([`ENode::literal_twin`]), so a
/// fold whose value bounds were chosen as literals is multiplied by their
/// count. Its operands are still those of the fold as written: the body, then
/// each value bound, charged once — before value bounds `below` read only the
/// body, so bound arithmetic would have gone unpriced.
///
/// An `If(m, a, b)` compiles to one shape: its mask, each arm's own block
/// under a guard that skips it when no lane selects it, and the select
/// (docs/language/2026-10-15-kernels-evaluate-kernels.md §1). A known
/// guard pays the active arm in full. Otherwise the arms are averaged:
/// `cost(m) + (cost(a) + cost(b)) / 2`, rounded half up. Average, not max:
/// with no information it is the unbiased guess, and max would push
/// extraction away from `If` toward computing both arms. The select itself
/// is the node's own cost. This can price an `If` below one of its arms, so
/// the settlement is no longer exact at an `If` — see [`Settling`].
fn below(
    costs: &impl CostFunction,
    node: &ENode,
    demand: Demand,
    mut operand: impl Iterator<Item = usize>,
) -> usize {
    match node {
        ENode::Reduce { header, .. } => {
            let body = operand.next().expect("a fold has a body");
            let body = usize::try_from((body as u64).saturating_mul(costs.trips(*header)))
                .unwrap_or(usize::MAX);
            // Each value bound is evaluated once per evaluation of the fold:
            // `+ cost(lo) + cost(hi)` (docs/language/2026-10-20-a-bound-is-a-value.md
            // §1.5).
            operand.fold(body, usize::saturating_add)
        }
        ENode::Op { op: OpKind::If, .. } => {
            let mask = operand.next().expect("an If has a mask");
            let if_true = operand.next().expect("an If has a true arm");
            let if_false = operand.next().expect("an If has a false arm");
            let arms = match demand {
                Demand::Then => if_true,
                Demand::Else => if_false,
                Demand::Either => costs.extraction().arms(if_true, if_false),
            };
            mask.saturating_add(arms)
        }
        _ => operand.fold(0usize, usize::saturating_add),
    }
}

/// Max-plus critical-path latency contributed by `node`'s operands.
///
/// - Plain ops and `If`: maximum critical path across all operands (`0` for leaves).
/// - `Reduce`: `cp(body) + max(cp(bounds))`, matching
///   [`CostModel::critical_path_cost`](super::cost::CostModel::critical_path_cost).
fn critical_path_below(node: &ENode, mut operand: impl Iterator<Item = usize>) -> usize {
    match node {
        ENode::Reduce { .. } => {
            let body = operand.next().expect("a fold has a body");
            let bounds = operand.max().unwrap_or(0);
            body.saturating_add(bounds)
        }
        _ => operand.max().unwrap_or(0),
    }
}

/// What a chosen node opens in the DAG price: nothing, a fold's body scope
/// paid `trips` times, or an `If`'s two arm scopes paid as their average.
#[derive(Clone, Copy)]
enum Scoped {
    Plain,
    Fold { trips: u64 },
    If(Demand),
}

/// Both passes share the resolved member policy and pricing inputs.
/// Production uses `Dp<C, Insertion, ()>`. A witness recorder or an
/// alternate order for equal scores changes only the corresponding type.
pub(crate) struct Dp<'a, C, T, R> {
    costs: &'a C,
    members: decision::MemberOrder<'a>,
    shape: LatticeShape,
    ties: T,
    rec: R,
}

#[cfg(test)]
impl<'a, C: CostFunction> Dp<'a, C, Insertion, ()> {
    /// Production's instance: ties to insertion order, nothing recorded.
    pub(crate) fn production(costs: &'a C, shape: LatticeShape) -> Self {
        Self::new(costs, shape, Insertion, ())
    }
}

impl<'a, C: CostFunction, T, R> Dp<'a, C, T, R> {
    /// The same DP under a chosen tie-break, writing to `rec`.
    pub(crate) fn new(costs: &'a C, shape: LatticeShape, ties: T, rec: R) -> Self {
        Self {
            costs,
            members: costs.extraction().member_order(),
            shape,
            ties,
            rec,
        }
    }

    /// The trace the passes wrote, once they are done with it.
    pub(crate) fn into_recorder(self) -> R {
        self.rec
    }
}

/// Physical measurements of a candidate, before ranking.
struct Estimate {
    cost: usize,
    critical_path: usize,
    own: usize,
    var: Variance,
    evaluations: u64,
}

impl<C: CostFunction, T, R: StageRecorder> Dp<'_, C, T, R> {
    fn priced(
        &mut self,
        scale: CostScale,
        candidate: Candidate,
        problem: Problem<'_>,
        Estimate {
            cost,
            critical_path,
            own,
            var,
            evaluations,
        }: Estimate,
    ) -> Priced {
        let (class, idx) = (candidate.class(), candidate.idx());
        let sites = match scale {
            CostScale::Tree => [
                Site::TreeMember(class, idx),
                Site::TreeMemberTie(class, idx),
            ],
            CostScale::Dag => [
                Site::SharedMember(class, idx),
                Site::SharedMemberTie(class, idx),
            ],
        };
        let key = self.members.key(
            sites,
            decision::member::Inputs {
                work: cost as u128,
                critical_path: critical_path as u128,
                local: own as u128,
                dependencies: problem.graph().children(candidate).len() as u128,
                evaluations: u128::from(evaluations),
            },
        );
        let priced = Priced {
            key,
            cost,
            critical_path,
            own,
            var,
        };
        self.rec
            .candidate(candidate.class(), candidate.idx(), &priced);
        priced
    }
}

/// Which of two nodes a class keeps when the DP prices them **equally**.
///
/// The strict `<` the passes have always used answers this implicitly —
/// the earlier index wins, and index is insertion order — which is why the
/// `'8'` bisect saw extraction move under a semantically-null change to the
/// input. Naming the decision makes the alternative a second `impl` instead
/// of a fork of the pass.
pub(crate) trait TieBreak {
    /// At equal cost, does `challenger` displace the `incumbent` node index
    /// in `class`?
    fn prefer(
        &self,
        egraph: &FrozenGraph,
        class: EClassId,
        incumbent: usize,
        challenger: usize,
    ) -> bool;
}

/// Production: never — the first admissible node stands, so the choice is
/// the e-graph's insertion order.
#[derive(Clone, Copy)]
pub(crate) struct Insertion;

impl TieBreak for Insertion {
    #[inline]
    fn prefer(&self, _: &FrozenGraph, _: EClassId, _: usize, _: usize) -> bool {
        false
    }
}

/// The research arm: a total order on the node, so a tie is broken by what
/// the node *is* rather than by when it was inserted into its class.
///
/// `ENode`'s own order over the node with its operands canonicalized: the
/// variant, then its payload, then the canonical operand ids. It is total on
/// canonical forms, but a class can hold two members with the same canonical
/// form (rebuild deduplicates nothing), and the order cannot tell those
/// apart: the incumbent keeps such a tie, so the first inserted of them is
/// chosen. The chosen node therefore does not depend on insertion order, and
/// its position in the class, which is what a choice records, can. It is a
/// stable order, not a content order: operand ids follow allocation order, and a
/// `Buffer` or `Uniform` is ordered by its minted identity, which follows
/// mint order across the process.
#[derive(Clone, Copy)]
#[cfg(any(test, feature = "provenance-journal"))]
pub(crate) struct Canonical;

#[cfg(any(test, feature = "provenance-journal"))]
impl TieBreak for Canonical {
    fn prefer(
        &self,
        egraph: &FrozenGraph,
        class: EClassId,
        incumbent: usize,
        challenger: usize,
    ) -> bool {
        let member = |position| {
            *egraph
                .nodes(class)
                .nth(position)
                .expect("a candidate indexes its class's e-nodes")
        };
        egraph.canonical_node(member(challenger)) < egraph.canonical_node(member(incumbent))
    }
}

/// What a DP pass writes about each candidate it priced, for the research
/// harness that asks *why* a class went the way it did.
///
/// Production's instance is `()`, whose methods are empty and inline away —
/// the pass allocates nothing and branches nowhere for a trace nobody reads.
pub(crate) trait StageRecorder {
    /// Physical work and the ordered pair of member scores.
    fn candidate(&mut self, class: EClassId, idx: usize, price: &Priced);
    /// The candidate the class settled on.
    fn settled(&mut self, class: EClassId, idx: usize);
}

impl StageRecorder for () {
    #[inline]
    fn candidate(&mut self, _: EClassId, _: usize, _: &Priced) {}
    #[inline]
    fn settled(&mut self, _: EClassId, _: usize) {}
}

/// Both pricing passes fold the same component DAG. Only mutually
/// recursive alternatives need a local cost-ordered worklist.
///
/// The passes used to walk one DFS post-order, which cannot express that. A
/// class whose child was still on the stack got priced at a sentinel and was
/// never revisited, so on a saturated graph — commutativity alone closes
/// cycles — a large fraction of classes carried no opinion at all, and the
/// pick fell to a repair whose job was well-foundedness, not cost. 29 % of
/// the frontier classes holding the witnesses of
/// `docs/results/2026-09-08-extraction-witnesses.md`, and 73 % of them on the
/// shaders, were decided that way; the sentinel is gone with the traversal
/// that needed it.
///
/// Inside a component the queue seeds an acyclic choice map. A late
/// conditional can be cheaper than an arm. Revisit choices to a local
/// fixed point before exposing the component to its consumers.
trait Settling {
    /// Candidate ordering also determines safe bounds in a cyclic component.
    fn member_order(&self) -> decision::MemberOrder<'_>;

    /// Price `candidate`, whose e-node is `node`. Every child class is
    /// settled, and none of them is the candidate's own.
    fn price(&mut self, candidate: Candidate, node: &ENode) -> Priced;

    /// Which of two candidates priced **equally** the class keeps.
    fn prefer(&self, class: EClassId, incumbent: usize, challenger: usize) -> bool;

    /// Settle the candidate's class on `candidate`, which was priced as
    /// `priced`. Returning `false` abandons the pass.
    fn settle(&mut self, candidate: Candidate, priced: Priced) -> bool;
}

/// What pricing one candidate produced: the cost it competes on, and the two
/// numbers its class needs if it wins.
///
/// Carried to [`Settling::settle`] rather than recomputed there. Both are
/// functions of the node, the cost function and the shape, which are fixed
/// for the pass, and of the variances chosen for the candidate's children.
/// A changed witness reprices its selected readers in dependency order.
/// Direct self-references can never supply a finite witness.
#[derive(Clone, Copy)]
pub(crate) struct Priced {
    /// Primary and secondary scores. Neither propagates to a parent.
    pub(crate) key: decision::member::Key,
    /// The candidate's DP cost.
    pub(crate) cost: usize,
    /// Max-plus critical-path latency through this candidate's chosen sub-DAG.
    pub(crate) critical_path: usize,
    /// Its weighted own cost.
    pub(crate) own: usize,
    /// Its variance, [`node_variance`] over its children's chosen forms.
    pub(crate) var: Variance,
}

/// What a settlement tracks beside the problem it settles: the candidates it
/// is still waiting on, the cheapest priced so far for each class, and the
/// classes ready to be settled, cheapest first.
struct Settlement<'a, S> {
    problem: Problem<'a>,
    pricer: &'a mut S,
    /// Unsettled distinct child classes per candidate, by
    /// [`AndOrGraph::slot`](super::and_or::AndOrGraph::slot).
    waiting: Vec<usize>,
    /// The cheapest candidate priced so far for each live class: its price
    /// and index.
    best: LiveTable<Option<(Priced, usize)>>,
    /// Ordered by both member scores, then by the class's **e-graph id**
    /// (the live index rides along and decides nothing, the id being unique).
    /// Classes with equal keys settle in id order, and under
    /// `Insertion` that settle order is what picks the incumbent, so the key
    /// must stay the id the e-graph gave and not the position the class holds
    /// in the root's reach.
    heap: BinaryHeap<Reverse<(decision::member::Key, EClassId, Live)>>,
}

impl<'a, S: Settling> Settlement<'a, S> {
    fn new(problem: Problem<'a>, pricer: &'a mut S) -> Self {
        let graph = problem.graph();
        Self {
            problem,
            pricer,
            waiting: alloc::vec![0; graph.slot_count()],
            best: graph.table(None),
            heap: BinaryHeap::new(),
        }
    }

    /// Price one candidate and let it take its class's incumbent if it is
    /// cheaper, or equal and preferred.
    fn relax(&mut self, candidate: Candidate) {
        let (class, live, idx) = (candidate.class(), candidate.live(), candidate.idx());
        let node = self
            .problem
            .egraph()
            .node(self.problem.graph().node_id(candidate));
        let priced = self.pricer.price(candidate, node);
        let takes = match self.best[live] {
            None => true,
            Some((incumbent_priced, incumbent)) => {
                priced.key < incumbent_priced.key
                    || (priced.key == incumbent_priced.key
                        && self.pricer.prefer(class, incumbent, idx))
            }
        };
        if !takes {
            return;
        }
        self.best[live] = Some((priced, idx));
        self.heap.push(Reverse((priced.key, class, live)));
    }

    fn run(mut self) -> Option<DpOutcome> {
        let (egraph, graph) = (self.problem.egraph(), self.problem.graph());
        let mut pending = graph.table(false);
        let mut choice = alloc::vec![None; egraph.num_classes()];

        let mut order = Vec::new();
        for component in graph.components() {
            order.clear();
            for &live in component {
                pending[live] = true;
            }
            for &live in component {
                for candidate in graph.candidates(live) {
                    let count = graph
                        .children(candidate)
                        .iter()
                        .filter(|child| pending[child.live])
                        .count();
                    self.waiting[graph.slot(candidate)] = count;
                    if count == 0 {
                        self.relax(candidate);
                    }
                }
            }
            while let Some(Reverse((key, _, live))) = self.heap.pop() {
                if !pending[live] {
                    continue;
                }
                let (priced, idx) = self.best[live].expect("queued class has a price");
                if priced.key != key {
                    continue;
                }
                let chosen = graph.candidate(live, idx).expect("priced candidate exists");
                if !self.pricer.settle(chosen, priced) {
                    return None;
                }
                pending[live] = false;
                order.push(live);
                // The queue belongs to this component. Once its last class
                // settles, every remaining entry is stale and no parent
                // can be waiting here. Later components seed themselves.
                if order.len() == component.len() {
                    self.heap.clear();
                    break;
                }
                for parent in graph.parents(live).filter(|p| pending[p.live()]) {
                    let remaining = &mut self.waiting[graph.slot(parent)];
                    *remaining = remaining.checked_sub(1).expect("duplicate parent edge");
                    if *remaining == 0 {
                        self.relax(parent);
                    }
                }
            }
            assert!(
                component.iter().all(|&live| !pending[live]),
                "component {component:?} has no well-founded extraction"
            );
            if component.len() > 1 {
                self.converge(&mut order, &mut pending)?;
            }
            for &live in component {
                choice[graph.class(live).index()] = Some(self.best[live].expect("settled class").1);
            }
        }
        let root_priced = self.best[graph.root_live()]
            .expect("a settled class has been priced")
            .0;
        let selection = Selection::settled(self.problem, |live| choice[graph.class(live).index()]);
        Some(DpOutcome {
            choices: choice,
            selection,
            root_cost: root_priced.cost,
            root_critical_path: root_priced.critical_path,
        })
    }
}

/// Fold dependencies before consumers, settling each component locally.
///
/// `None` is [`Settling::settle`] asking to stop — the shared pass over its
/// memory budget. Otherwise every class some well-founded term reaches has a
/// choice, and the map is acyclic **by construction**: a class is settled
/// strictly after the children of the candidate it settles on, so no repair
/// stage is required to make the result materialisable.
///
/// A candidate that names its own class waits on a child that settles only
/// after the class does, and a settled class's parent entries are skipped,
/// so such a candidate is never priced and needs no case of its own.
///
/// The [`DpOutcome`] carries the root's settled cost beside the map: that is
/// the value this driver *minimized*, and it is the only number that can be
/// checked against the price of the term the map names.
fn fold_components<S: Settling>(problem: Problem<'_>, pricer: &mut S) -> Option<DpOutcome> {
    Settlement::new(problem, pricer).run()
}

/// A DP pass's choice map beside the value its own table holds at the root —
/// the number the pass *minimized*, before anything downstream re-costs the
/// term. Kept together because quoting either without the other is how a
/// claim gets mistaken for a price.
pub(crate) struct DpOutcome {
    /// Every class the pass settled and the node it settled on, by class id:
    /// the settled record, a superset of the selection.
    pub(crate) choices: Vec<Option<usize>>,
    /// The term the root settled on.
    pub(crate) selection: Selection,
    pub(crate) root_cost: usize,
    pub(crate) root_critical_path: usize,
}

/// The pre-#1116 DP: cheapest node per class where a child costs its whole
/// subtree, at every use. The control arm of the objective A/B, and the
/// floor [`extract_dag_scoped`] never returns worse than.
pub(crate) fn tree_dp_pass<C: CostFunction, T: TieBreak, R: StageRecorder>(
    problem: Problem<'_>,
    dp: &mut Dp<'_, C, T, R>,
) -> DpOutcome {
    let mut pricer = TreePricer {
        problem,
        dp,
        cost: problem.graph().table(None),
        critical_path: problem.graph().table(None),
        // The variance of the form chosen for each class, which is what its
        // scope — and so its weight — is read from. Carried in the same DP
        // as the cost because the two determine each other: a child's
        // variance sets its parent's weight, and a parent's weight is part
        // of what makes one child's form worth choosing over another's.
        var: alloc::vec![Variance::CONST; problem.egraph().num_classes()],
        chosen: alloc::vec![None; problem.egraph().num_classes()],
    };
    fold_components(problem, &mut pricer).expect("the tree pass has no budget and never abandons")
}

/// [`tree_dp_pass`]'s pricing: a candidate costs its own weighted cost plus
/// its children's settled costs, combined as [`below`] says.
struct TreePricer<'a, 'c, C, T, R> {
    problem: Problem<'a>,
    dp: &'a mut Dp<'c, C, T, R>,
    /// The settled cost of each live class.
    cost: LiveTable<Option<usize>>,
    /// The settled critical-path latency of each live class.
    critical_path: LiveTable<Option<usize>>,
    /// By e-class id, the table `node_variance` reads.
    var: Vec<Variance>,
    /// By e-class id, the literal each settled class was chosen as: what a
    /// fold whose bound is that class is priced by.
    chosen: Vec<Option<Lit>>,
}

impl<C: CostFunction, T: TieBreak, R: StageRecorder> Settling for TreePricer<'_, '_, C, T, R> {
    fn member_order(&self) -> decision::MemberOrder<'_> {
        self.dp.members
    }

    fn price(&mut self, candidate: Candidate, node: &ENode) -> Priced {
        let egraph = self.problem.egraph();
        let var = node_variance(egraph, node, &self.var, candidate.class());
        let twin = node.literal_twin(|class| self.chosen[egraph.find(class).index()]);
        let form = twin.as_ref().unwrap_or(node);
        let evaluations = self.dp.shape.evals(var);
        let (own, cp_own) = node_prices(self.dp.costs, form, var, evaluations);
        let (cost, critical_path) = match node {
            ENode::At { .. } | ENode::Pair(_) | ENode::Lift { .. } => {
                unreachable!("a collection cannot occur inside a scalar expression")
            }
            ENode::Extent(_)
            | ENode::Var(_)
            | ENode::Const(_)
            | ENode::Buffer(_)
            | ENode::Uniform(_)
            | ENode::Param(_)
            | ENode::Ref { .. } => (own, cp_own),
            // Saturating: a child's own cost can already sit at the ceiling, so
            // a node with several such children overflows a plain `usize` sum.
            ENode::Collect { .. }
            | ENode::Partition { .. }
            | ENode::Op { .. }
            | ENode::Shift { .. }
            | ENode::Reduce { .. } => {
                let graph = self.problem.graph();
                let operands = self.problem.operands(candidate, node);
                let settled = operands.clone().map(|live| {
                    self.cost[live].expect("a priced candidate's children are settled")
                });
                let settled_cp = operands.map(|live| {
                    self.critical_path[live].expect("a priced candidate's children are settled")
                });
                let total = own.saturating_add(below(
                    self.dp.costs,
                    form,
                    graph.demand(graph.node_id(candidate)),
                    settled,
                ));
                let cp = cp_own.saturating_add(critical_path_below(form, settled_cp));
                (total, cp)
            }
        };
        self.dp.priced(
            CostScale::Tree,
            candidate,
            self.problem,
            Estimate {
                cost,
                critical_path,
                own,
                var,
                evaluations,
            },
        )
    }

    fn prefer(&self, class: EClassId, incumbent: usize, challenger: usize) -> bool {
        self.dp
            .ties
            .prefer(self.problem.egraph(), class, incumbent, challenger)
    }

    fn settle(&mut self, candidate: Candidate, priced: Priced) -> bool {
        let picked = self
            .problem
            .egraph()
            .node(self.problem.graph().node_id(candidate));
        self.chosen[candidate.class().index()] = picked.literal();
        self.cost[candidate.live()] = Some(priced.cost);
        self.critical_path[candidate.live()] = Some(priced.critical_path);
        self.var[candidate.class().index()] = priced.var;
        self.dp.rec.settled(candidate.class(), candidate.idx());
        true
    }
}

/// The sharing-aware DP (#1116): cheapest node per class where the cost of a
/// candidate is the cost of **the set of classes its sub-DAG contains**, each
/// member priced once.
///
/// Same driver as [`tree_dp_pass`]; the only change is what a candidate
/// costs. Each class carries the set of classes its chosen sub-DAG reaches
/// (a [`Reach`]), and a candidate unions its children's sets, adding a
/// class's own cost the first time that class enters the union. Two siblings
/// that both reach `sin(X)` therefore pay for it once, which is what the
/// emitted kernel does: the term materializes as one node per
/// reachable class and codegen let-binds the shared ones.
///
/// A union is taken from its largest child's set, which is already priced
/// and already built: a candidate pays for the classes its other children
/// add to that set, found by stamping — a per-class epoch mark says whether
/// a class has been seen under this candidate. The walk covers the smaller
/// children's sets, and the largest child's set as well when that one is
/// sparse, because its members are stamped to be told apart; a dense largest
/// set is tested by its bits and not walked. So a candidate costs the size
/// of its smaller children's sets plus, for a sparse largest one, the size
/// of that — never the size of the graph.
/// Memory is the sum of the sets, each in the smaller of its two forms, and
/// is held under `budget`: the first class whose set would carry the total
/// past it ends the pass
/// with [`SharedPassOutcome::outcome`] `None`, and the caller returns the
/// tree term as [`ExtractionObjective::TreeOnly`]. The dense form bounds
/// the worst case at `live² / 8` bytes (the 2026-09-08 memory profile's
/// measured quadratic); real kernels hold a small fraction of that because
/// most live classes are variants deep inside one sub-DAG.
pub(crate) fn shared_dag_dp_pass<C: CostFunction, T: TieBreak, R: StageRecorder>(
    problem: Problem<'_>,
    dp: &mut Dp<'_, C, T, R>,
    budget: usize,
) -> SharedPassOutcome {
    let graph = problem.graph();
    let live = graph.len();
    let mut pricer = SharedPricer {
        problem,
        dp,
        critical_path: graph.table(None),
        var: alloc::vec![Variance::CONST; problem.egraph().num_classes()],
        chosen: alloc::vec![None; problem.egraph().num_classes()],
        sets: ReachSets::new(live, budget),
    };
    let outcome = fold_components(problem, &mut pricer);
    SharedPassOutcome {
        outcome,
        stats: SharedPassStats {
            live_classes: live,
            reach_bytes: pricer.sets.bytes,
        },
    }
}

/// The reach sets, indexed by [`Live`], and the budget they are held
/// under.
struct ReachSets {
    /// `reach[i]` is the set of classes the chosen sub-DAG at live class `i`
    /// contains, itself included — `None` until the class settles.
    reach: LiveTable<Option<Reach>>,
    /// The weighted own cost of each live class's chosen node: what a union
    /// pays when that class first enters it.
    own: LiveTable<usize>,
    /// The settled cost of each live class: `own` summed over its set
    /// (itself included), each member once. What a candidate whose largest
    /// child is this class pays below itself for everything in that class's
    /// set.
    total: LiveTable<usize>,
    /// Within one `residue` walk, a class is in the union iff it is in the
    /// largest child's bits (when that set is dense) or `stamp[i] == epoch`
    /// (every other member, the largest child's included when it is
    /// sparse). Each walk over two or more children takes a fresh epoch, so
    /// a candidate takes two, one to price and one to settle; a row of one
    /// child or none takes none. Never cleared, so a union costs its members
    /// and nothing else.
    stamp: LiveTable<usize>,
    epoch: usize,
    /// The classes `residue` last collected, in the order they entered;
    /// `settle` appends the class itself before adding them to the largest
    /// child's set.
    scratch: Vec<u32>,
    /// By live index, which of an `If`'s three operand sets hold the class
    /// (bit 0 mask, 1 true arm, 2 false arm); all zero between `If`s.
    marks: Vec<u8>,
    /// The three operand sets' members, kept between `If`s so a walk allocates nothing.
    walked: [Vec<u32>; 3],
    words: usize,
    bytes: usize,
    budget: usize,
}

fn fold_work(price: usize, trips: u64) -> usize {
    usize::try_from((price as u64).saturating_mul(trips)).unwrap_or(usize::MAX)
}

impl ReachSets {
    fn new(live: usize, budget: usize) -> Self {
        Self {
            reach: LiveTable::from_fn(live, |_| None),
            own: LiveTable::from_fn(live, |_| 0),
            total: LiveTable::from_fn(live, |_| 0),
            stamp: LiveTable::from_fn(live, |_| 0),
            epoch: 0,
            scratch: Vec::new(),
            marks: alloc::vec![0;live],
            walked: [Vec::new(), Vec::new(), Vec::new()],
            words: live.div_ceil(REACH_WORD_BITS),
            bytes: 0,
            budget,
        }
    }

    fn retire(&mut self, me: Live) {
        let old = self.reach[me].take().expect("retiring a missing reach row");
        self.bytes = self
            .bytes
            .checked_sub(old.bytes())
            .expect("retired reach was counted");
    }

    /// Install the union of the base, the residue and this class.
    /// Replacements and first-time settlements use identical accounting.
    fn commit(&mut self, me: Live, largest: Option<Live>, own: usize, total: usize) -> bool {
        self.scratch
            .push(u32::try_from(me.index()).expect("reach index exceeds class id space"));
        let set = largest
            .map_or(&Reach::EMPTY, |child| settled(&self.reach, child))
            .grown(&self.scratch, self.words);
        if self.reach[me].is_some() {
            self.retire(me);
        }
        self.bytes = self.bytes.saturating_add(set.bytes());
        if self.bytes > self.budget {
            return false;
        }
        self.reach[me] = Some(set);
        self.own[me] = own;
        self.total[me] = total;
        true
    }

    /// What the children's reach sets cost together, with each member paid
    /// once: the union `SharedPricer::price` takes, of which nothing is kept.
    ///
    /// `children` is a candidate's row in the [`AndOrGraph`](super::and_or::AndOrGraph).
    /// A leaf's row is empty, so it reaches nothing and pays nothing.
    ///
    /// The largest child's set is a part of the union already summed: its
    /// `total` is `own` over that set, so no `own` of its members is read.
    /// What is walked is the other children's sets, and the largest child's
    /// own members as well when that set is sparse (`residue` stamps them);
    /// only a dense one is skipped. A saturating sum of non-negative terms
    /// is `min(sum, usize::MAX)` however the terms are grouped, so the two
    /// agree even where a sentinel cost saturates.
    fn cost_below(&mut self, children: &[Child]) -> usize {
        self.union(children.iter().map(|c| c.live)).1
    }

    fn union(
        &mut self,
        children: impl ExactSizeIterator<Item = Live> + Clone,
    ) -> (Option<Live>, usize) {
        let largest = self.residue(children);
        let base = largest.map_or(0, |child| self.total[child]);
        let total = self.scratch.iter().fold(base, |below, &member| {
            below.saturating_add(self.own[Live::from_index(member as usize)])
        });
        (largest, total)
    }

    /// An `If`'s scope: what its operands' sets hand up and what its arms'
    /// exclusive parts cost ([`Selection::dag_price`] states the rule).
    ///
    /// Returns the half charge for what only one arm reads, and leaves in
    /// `scratch` the members the `If`'s own set holds beyond itself: the mask's
    /// set and what both arms read. The sum of their `own` is the second
    /// return value. Walks the three sets; the marks are cleared before it
    /// returns.
    fn if_scope(
        &mut self,
        mask: Live,
        if_true: Live,
        if_false: Live,
        prices: &decision::Extraction,
    ) -> (usize, usize) {
        const IN_MASK: u8 = 1;
        const IN_TRUE: u8 = 2;
        const IN_FALSE: u8 = 4;
        let sets = [(mask, IN_MASK), (if_true, IN_TRUE), (if_false, IN_FALSE)];
        let mut members = core::mem::take(&mut self.walked);
        members.iter_mut().for_each(Vec::clear);
        for (slot, &(live, bit)) in sets.iter().enumerate() {
            let (reach, marks) = (&self.reach, &mut self.marks);
            let list = &mut members[slot];
            settled(reach, live).for_each(|member| {
                marks[member as usize] |= bit;
                list.push(member);
            });
        }
        self.scratch.clear();
        let own_of = |own: &LiveTable<usize>, member: u32| own[Live::from_index(member as usize)];
        let (mut kept, mut only_true, mut only_false) = (0usize, 0usize, 0usize);
        for &member in &members[0] {
            self.scratch.push(member);
            kept = kept.saturating_add(own_of(&self.own, member));
        }
        for &member in &members[1] {
            match self.marks[member as usize] {
                IN_TRUE => only_true = only_true.saturating_add(own_of(&self.own, member)),
                marks if marks & IN_MASK == 0 && marks & IN_FALSE != 0 => {
                    self.scratch.push(member);
                    kept = kept.saturating_add(own_of(&self.own, member));
                }
                _ => {}
            }
        }
        for &member in &members[2] {
            if self.marks[member as usize] == IN_FALSE {
                only_false = only_false.saturating_add(own_of(&self.own, member));
            }
        }
        for list in &members {
            for &member in list {
                self.marks[member as usize] = 0;
            }
        }
        self.walked = members;
        (prices.arms(only_true, only_false), kept)
    }

    /// Replace `scratch` with the classes the children's sets hold beyond
    /// the largest child's, each once, in the order they enter, and return
    /// that child: the first of equals, `None` for a leaf. What
    /// `SharedPricer::settle` adds to that child's set for the winner. It
    /// pays for nothing, so it reads no `own`.
    ///
    /// Which child is the largest decides how much is walked and nothing
    /// else: the union, its sum, its member count and so the form it takes
    /// are the same whichever child its other members are counted against.
    /// A class is no member of its children's sets (a set holds only classes
    /// settled before its owner), so the union is exactly the largest set
    /// and the residue, disjoint.
    ///
    /// `children` is as for [`cost_below`](Self::cost_below).
    fn residue(&mut self, children: impl ExactSizeIterator<Item = Live> + Clone) -> Option<Live> {
        self.scratch.clear();
        // `min_by_key` keeps the first of equal keys, so the first of the
        // largest sets in row order wins a tie.
        let largest = children
            .clone()
            .min_by_key(|&child| Reverse(settled(&self.reach, child).len()))?;
        // A row of one class (`Mul(a, a)` is one, used twice) has nothing
        // beyond its largest set, and stamping that set would be all it did.
        if children.len() == 1 {
            return Some(largest);
        }
        self.epoch += 1;
        let epoch = self.epoch;
        // Disjoint fields: the sets are read while the stamps are written.
        let Self {
            reach,
            stamp,
            scratch,
            ..
        } = self;
        // A dense largest set answers membership by its bits. A sparse one
        // has no cheaper answer than the stamps, so its members are stamped
        // first and the stamp test below covers it; it offers no bits.
        let bits: &[u64] = match settled(reach, largest) {
            Reach::Dense { bits, .. } => bits,
            Reach::Sparse(members) => {
                for &member in members {
                    stamp[Live::from_index(member as usize)] = epoch;
                }
                &[]
            }
        };
        for child in children.filter(|&child| child != largest) {
            settled(reach, child).for_each(|member| {
                let m = Live::from_index(member as usize);
                if holds(bits, member) || stamp[m] == epoch {
                    return;
                }
                stamp[m] = epoch;
                scratch.push(member);
            });
        }
        Some(largest)
    }
}

/// The set live class `live` settled with: its children's, a priced or
/// settling candidate's, are all in.
fn settled(reach: &LiveTable<Option<Reach>>, live: Live) -> &Reach {
    reach[live]
        .as_ref()
        .expect("a candidate's children are settled")
}

/// [`shared_dag_dp_pass`]'s pricing.
struct SharedPricer<'a, 'c, C, T, R> {
    problem: Problem<'a>,
    dp: &'a mut Dp<'c, C, T, R>,
    /// The settled critical-path latency of each live class.
    critical_path: LiveTable<Option<usize>>,
    var: Vec<Variance>,
    /// By e-class id, the literal each settled class was chosen as: what a
    /// fold whose bound is that class is priced by.
    chosen: Vec<Option<Lit>>,
    sets: ReachSets,
}

impl<C: CostFunction, T: TieBreak, R: StageRecorder> SharedPricer<'_, '_, C, T, R> {
    /// A candidate's children split at its scope boundary: the work its fold
    /// body adds, and the children whose sub-DAGs enter the reach set it
    /// hands its parents.
    ///
    /// A fold body is a scope ([`Selection::dag_price`]): its sub-DAG is paid
    /// `trips` times and **not** merged into the set the fold passes up, so
    /// what the body shares with the code around it is charged in both. Any
    /// other node's scope is the whole row and adds no work. `node` names the
    /// classes (its body first, then its value bounds); `form` is the node as
    /// priced (the literal twin, when its bounds were chosen as literals), whose
    /// header holds the trips.
    fn fold_scope(
        &self,
        candidate: Candidate,
        node: &ENode,
        form: &ENode,
    ) -> Option<(usize, Vec<Child>)> {
        let entry = |class| self.problem.child(candidate, class);
        let scope_total = |class: EClassId| self.sets.total[entry(class).live];
        match (form, node.children_slice()) {
            (ENode::Reduce { header, .. }, [body, bounds @ ..]) => {
                let work = fold_work(scope_total(*body), self.dp.costs.trips(*header));
                Some((work, self.open_children(bounds, &entry)))
            }
            _ => None,
        }
    }

    /// An `If`'s mask, true arm and false arm, as live classes.
    fn if_operands(&self, candidate: Candidate, node: &ENode) -> Option<[Live; 3]> {
        let graph = self.problem.graph();
        let ENode::Op {
            op: OpKind::If,
            children,
        } = node
        else {
            return None;
        };
        let live_of = |class| self.problem.child(candidate, class).live;
        let [mask, if_true, if_false] = children.as_ref() else {
            unreachable!("an If has a mask and two arms")
        };
        let (yes, no) = graph
            .demand(graph.node_id(candidate))
            .arms(*if_true, *if_false);
        Some([live_of(*mask), live_of(yes), live_of(no)])
    }

    /// The distinct row entries of `classes`, in first-occurrence order.
    fn open_children(
        &self,
        classes: &[EClassId],
        entry: &impl Fn(EClassId) -> Child,
    ) -> Vec<Child> {
        let mut open: Vec<Child> = Vec::with_capacity(classes.len());
        for &class in classes {
            let child = entry(class);
            if open.iter().all(|seen| seen.live != child.live) {
                open.push(child);
            }
        }
        open
    }
}

impl<C: CostFunction, T: TieBreak, R: StageRecorder> Settling for SharedPricer<'_, '_, C, T, R> {
    fn member_order(&self) -> decision::MemberOrder<'_> {
        self.dp.members
    }

    fn price(&mut self, candidate: Candidate, node: &ENode) -> Priced {
        let egraph = self.problem.egraph();
        let var = node_variance(egraph, node, &self.var, candidate.class());
        let twin = node.literal_twin(|class| self.chosen[egraph.find(class).index()]);
        let form = twin.as_ref().unwrap_or(node);
        let evaluations = self.dp.shape.evals(var);
        let (own, cp_own) = node_prices(self.dp.costs, form, var, evaluations);
        let (own, below) = match self.if_operands(candidate, node) {
            Some([mask, if_true, if_false]) => {
                let (half, kept) =
                    self.sets
                        .if_scope(mask, if_true, if_false, self.dp.costs.extraction());
                (own.saturating_add(half), kept)
            }
            None => match self.fold_scope(candidate, node, form) {
                None => (
                    own,
                    self.sets
                        .cost_below(self.problem.graph().children(candidate)),
                ),
                Some((work, open)) => (own.saturating_add(work), self.sets.cost_below(&open)),
            },
        };
        let cost = own.saturating_add(below);
        let settled_cp = self.problem.operands(candidate, node).map(|live| {
            self.critical_path[live].expect("a priced candidate's children are settled")
        });
        let critical_path = cp_own.saturating_add(critical_path_below(form, settled_cp));
        self.dp.priced(
            CostScale::Dag,
            candidate,
            self.problem,
            Estimate {
                cost,
                critical_path,
                own,
                var,
                evaluations,
            },
        )
    }

    fn prefer(&self, class: EClassId, incumbent: usize, challenger: usize) -> bool {
        self.dp
            .ties
            .prefer(self.problem.egraph(), class, incumbent, challenger)
    }

    fn settle(&mut self, candidate: Candidate, priced: Priced) -> bool {
        let picked = self
            .problem
            .egraph()
            .node(self.problem.graph().node_id(candidate));
        self.chosen[candidate.class().index()] = picked.literal();
        // Rebuild the winner's union rather than carrying one per class in
        // flight: the driver prices candidates for many unsettled classes
        // before any of them settles, so a stored winner set would be a
        // second copy of the frontier's reach.
        let me = candidate.live();
        let largest = match self.if_operands(candidate, picked) {
            Some([mask, yes, no]) => {
                self.sets
                    .if_scope(mask, yes, no, self.dp.costs.extraction());
                None
            }
            None => match self.fold_scope(candidate, picked, picked) {
                None => self.sets.residue(
                    self.problem
                        .graph()
                        .children(candidate)
                        .iter()
                        .map(|c| c.live),
                ),
                Some((_, open)) => self.sets.residue(open.iter().map(|c| c.live)),
            },
        };
        if !self.sets.commit(me, largest, priced.own, priced.cost) {
            return false;
        }
        self.critical_path[me] = Some(priced.critical_path);
        self.var[candidate.class().index()] = priced.var;
        self.dp.rec.settled(candidate.class(), candidate.idx());
        true
    }
}

/// What [`shared_dag_dp_pass`] returns: its choice map when it finished
/// under budget, and its accounting either way.
pub(crate) struct SharedPassOutcome {
    /// `None` when the reach sets crossed the byte budget and the pass was
    /// abandoned.
    pub(crate) outcome: Option<DpOutcome>,
    pub(crate) stats: SharedPassStats,
}

const REACH_WORD_BITS: usize = u64::BITS as usize;

/// One live class's reach set — the live indices of the classes its chosen
/// sub-DAG contains — in whichever of two forms is smaller.
///
/// The sparse form is the members themselves, four bytes each; the dense
/// form is one bit per live class. [`Reach::grown`] picks per set, so
/// a leaf's set is four bytes and the root's is a bitset, and the total
/// held by [`shared_dag_dp_pass`] is never above the dense bound and is far
/// below it on any graph that is not a chain.
enum Reach {
    Sparse(Vec<u32>),
    /// The bits, and how many are set: a count is what the form is chosen
    /// from, and what the largest of a candidate's children is chosen by.
    Dense {
        bits: Vec<u64>,
        count: usize,
    },
}

impl Reach {
    /// The set of no classes: what a leaf's children reach.
    const EMPTY: Self = Self::Sparse(Vec::new());

    /// This set and `added`, as the smaller of the two forms over `words`
    /// dense words. `added` must be distinct and outside this set.
    ///
    /// The form is a function of the member count alone, so it does not
    /// depend on the order the members arrive in. A dense set stays dense:
    /// it already outweighs the sparse form, and adding members only
    /// widens that.
    fn grown(&self, added: &[u32], words: usize) -> Self {
        let count = self.len() + added.len();
        let sparse_bytes = count * core::mem::size_of::<u32>();
        let dense_bytes = words * core::mem::size_of::<u64>();
        match self {
            Self::Sparse(members) if sparse_bytes <= dense_bytes => {
                let mut grown = Vec::with_capacity(count);
                grown.extend_from_slice(members);
                grown.extend_from_slice(added);
                Self::Sparse(grown)
            }
            Self::Sparse(members) => {
                let mut bits = alloc::vec![0u64; words];
                set_bits(&mut bits, members);
                set_bits(&mut bits, added);
                Self::Dense { bits, count }
            }
            Self::Dense { bits, .. } => {
                debug_assert!(
                    sparse_bytes > dense_bytes,
                    "a dense set grows into a dense set"
                );
                let mut bits = bits.clone();
                set_bits(&mut bits, added);
                Self::Dense { bits, count }
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Sparse(members) => members.len(),
            Self::Dense { count, .. } => *count,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Sparse(v) => v.len() * core::mem::size_of::<u32>(),
            Self::Dense { bits, .. } => bits.len() * core::mem::size_of::<u64>(),
        }
    }

    fn for_each(&self, mut f: impl FnMut(u32)) {
        match self {
            Self::Sparse(v) => v.iter().copied().for_each(f),
            Self::Dense { bits, .. } => {
                for (w, &word) in bits.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        f((w * REACH_WORD_BITS + bit) as u32);
                    }
                }
            }
        }
    }
}

/// The word of a dense set that holds `member`, and its mask there.
fn bit_of(member: u32) -> (usize, u64) {
    let member = member as usize;
    (member / REACH_WORD_BITS, 1u64 << (member % REACH_WORD_BITS))
}

fn set_bits(bits: &mut [u64], members: &[u32]) {
    for &member in members {
        let (word, mask) = bit_of(member);
        bits[word] |= mask;
    }
}

/// Whether `member` is set in `bits`; no bit is set past their end.
fn holds(bits: &[u64], member: u32) -> bool {
    let (word, mask) = bit_of(member);
    bits.get(word).is_some_and(|&bits| bits & mask != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::egraph::and_or::AndOrGraph;
    use crate::egraph::cost::{CostModel, DEFAULT_UNKNOWN_TRIPS};
    use crate::egraph::shift::ShiftDirection;
    use pixelflow_ir::OpKind;
    use pixelflow_ir::ShiftCount;

    /// What the reference pass prices an unresolved child at — above any
    /// weighted cost a real program can reach (a flat 1_000_000 was safely
    /// above every *unweighted* cost; weighting by a frame's sample count
    /// clears that by orders of magnitude). Production settlement prices no
    /// cycle, so this is a property of the reference alone.
    const CYCLE_COST: usize = usize::MAX / 4;

    /// Scope-weighted extraction un-fuses an FMA to move work out of the loop.
    ///
    /// One e-class holds two equal forms of `X + 2Z`: the fused
    /// `MulAdd(2, Z, X)` — one instruction — and `X + (Z + Z)`, which is two.
    /// Priced by text the FMA wins and always should. Priced against a
    /// 256×256 frame it loses: its single instruction runs at every one of
    /// the 65 536 samples, while the pair runs one add per sample and lifts
    /// `Z + Z` out of the loop entirely, because `Z` does not vary across it.
    ///
    /// No saturation here — both forms are placed in the class by hand — so
    /// this is a property of the cost model alone, and the choice flipping
    /// with the lattice is the whole claim of scope-weighted extraction: the
    /// factorization is *chosen*, not discovered afterwards by a hoisting
    /// pass that arrives once the FMA has already welded `Z` into the
    /// per-sample expression.
    #[test]
    fn scope_weighting_unfuses_an_fma_to_hoist_the_z_term() {
        use pixelflow_ir::OpKind;

        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let z = egraph.add(ENode::Var(2));
        let two = egraph.add(ENode::constant(2.0));

        let fused = egraph.add(ENode::apply(OpKind::MulAdd, &[two, z, x]));
        let z_plus_z = egraph.add(ENode::apply(OpKind::Add, &[z, z]));
        let unfused = egraph.add(ENode::apply(OpKind::Add, &[x, z_plus_z]));
        let root = egraph.union(fused, unfused);
        egraph.rebuild();

        let costs = CostModel::latency_prior();
        let chosen = |shape| {
            let dag = extract_dag_scoped(&egraph, root, &costs, shape);
            let idx = dag.choices[egraph.find(root).index()].expect("root is chosen");
            match egraph
                .nodes(egraph.find(root))
                .nth(idx)
                .expect("the choice indexes the root's class")
            {
                ENode::Op { op, .. } => *op,
                other => panic!("root should be an op, got {other:?}"),
            }
        };

        assert_eq!(
            chosen(LatticeShape::POINT),
            OpKind::MulAdd,
            "with no lattice the fused form is one instruction against two"
        );
        assert_eq!(
            chosen(LatticeShape::new([256, 256])),
            OpKind::Add,
            "over a frame the fused form pays for Z at every sample"
        );
    }

    /// A chain of `n` distinct-const `Add` nodes: exactly `n + 1` live
    /// classes with no saturation (each `add()` is a fresh, non-folding
    /// node), and the adversarial shape for the reach sets — every class
    /// reaches every class below it, so the sets are as large as they can
    /// be. What the tree-only test above the old class-count gate used, and
    /// what the byte budget is bounded on.
    fn add_chain(n: usize) -> (EGraph, EClassId) {
        let mut egraph = EGraph::new();
        let mut cur = egraph.add(ENode::Var(0));
        for i in 0..n {
            let c = egraph.add(ENode::constant(i as f32 + 1.0));
            cur = egraph.add(ENode::apply(pixelflow_ir::OpKind::Add, &[cur, c]));
        }
        egraph.rebuild();
        (egraph, cur)
    }

    /// The shared pass abandons itself at its byte budget and says so: the
    /// choice map is `None`, the stats carry the first total over the
    /// budget, and `extract_dag_scoped` — whose budget is the production
    /// constant — reports the objective it actually used rather than
    /// returning the tree term under a shared label.
    #[test]
    fn shared_pass_over_budget_is_abandoned_loudly() {
        const CHAIN: usize = 2_000;
        let (egraph, root) = add_chain(CHAIN);
        let costs = CostModel::latency_prior();

        let full = shared_dag_dp_pass(
            Frozen::new(egraph.as_frozen(), root).problem(),
            &mut Dp::production(&costs, LatticeShape::POINT),
            usize::MAX,
        );
        let full_choices = full
            .outcome
            .as_ref()
            .expect("unbounded pass finishes")
            .choices
            .clone();
        assert_eq!(full.stats.live_classes, 2 * CHAIN + 1);
        // The dense bound, plus one word of rounding per set.
        let live = full.stats.live_classes;
        let dense_bound = live * live.div_ceil(REACH_WORD_BITS) * 8;
        assert!(
            full.stats.reach_bytes <= dense_bound,
            "reach sets ({}) must never exceed the dense bound ({dense_bound})",
            full.stats.reach_bytes
        );

        let budget = full.stats.reach_bytes / 2;
        let cut = shared_dag_dp_pass(
            Frozen::new(egraph.as_frozen(), root).problem(),
            &mut Dp::production(&costs, LatticeShape::POINT),
            budget,
        );
        assert!(
            cut.outcome.is_none(),
            "a pass over budget returns no choices"
        );
        assert!(
            cut.stats.reach_bytes > budget,
            "stats carry the total that crossed the budget ({} vs {budget})",
            cut.stats.reach_bytes
        );
        assert_eq!(cut.stats.live_classes, full.stats.live_classes);

        // Under the production budget this chain fits, and the report says
        // which term came back and what it cost to know.
        let scoped = extract_dag_scoped(&egraph, root, &costs, LatticeShape::POINT);
        let stats = scoped
            .report
            .shared_pass
            .expect("production extraction always runs the pass");
        assert_eq!(stats, full.stats);
        assert!(
            full.stats.reach_bytes <= SHARED_DAG_PASS_BYTE_BUDGET,
            "fixture must fit the production budget for this half of the test"
        );
        assert_ne!(scoped.report.objective, ExtractionObjective::TreeOnly);
        assert_ne!(scoped.report.objective, ExtractionObjective::External);
        let shared = extract_dag_shared_arm(&egraph, root, &costs, LatticeShape::POINT);
        assert_eq!(shared.choices, full_choices);
    }

    /// Sparse and dense reach sets are one set: a union taken through
    /// either form visits the same members, so a class whose set flips
    /// form (the chain's upper half) prices its children identically.
    #[test]
    fn reach_forms_agree() {
        let words = 4;
        let few: Vec<u32> = vec![3, 200, 77];
        let many: Vec<u32> = (0..words as u32 * 40).collect();
        let sparse = Reach::EMPTY.grown(&few, words);
        let dense = Reach::EMPTY.grown(&many, words);
        assert!(matches!(sparse, Reach::Sparse(_)));
        assert!(matches!(dense, Reach::Dense { .. }));
        assert_eq!(sparse.bytes(), few.len() * 4);
        assert_eq!(dense.bytes(), words * 8);
        let mut seen = Vec::new();
        sparse.for_each(|m| seen.push(m));
        assert_eq!(seen, few);
        seen.clear();
        dense.for_each(|m| seen.push(m));
        assert_eq!(seen, many);
    }

    /// A set grown from another is the set built whole: the same members,
    /// the same form and so the same bytes, whichever form it grew from and
    /// into — a sparse set that stays sparse, one that crosses into dense,
    /// and a dense one.
    #[test]
    fn a_grown_reach_set_is_the_set_built_whole() {
        let words = 4;
        // Sparse up to 8 members, dense from 9.
        let members: Vec<u32> = (0..40).map(|i| (i * 7) % 256).collect();
        for (base, added) in [(0, 3), (3, 4), (3, 20), (9, 5), (25, 15), (0, 40)] {
            let (head, tail) = members.split_at(base);
            let tail = &tail[..added];
            let grown = Reach::EMPTY.grown(head, words).grown(tail, words);
            let whole = Reach::EMPTY.grown(&members[..base + added], words);
            assert_eq!(grown.len(), base + added);
            assert_eq!(grown.bytes(), whole.bytes(), "{base}+{added}: bytes");
            assert_eq!(
                matches!(grown, Reach::Dense { .. }),
                matches!(whole, Reach::Dense { .. }),
                "{base}+{added}: form"
            );
            let sorted = |set: &Reach| {
                let mut seen = Vec::new();
                set.for_each(|m| seen.push(m));
                seen.sort_unstable();
                seen
            };
            assert_eq!(sorted(&grown), sorted(&whole), "{base}+{added}: members");
        }
    }

    /// The sharing-aware DP as it shipped before the reach sets went hybrid
    /// **and** before the pass settled in cost order: one dense bitset per
    /// live class, one DFS post-order, `CYCLE_COST` for a class whose child
    /// is still on the stack. Kept verbatim as the reference the budgeted
    /// pass is held to — its results are the ones every committed extraction
    /// row was taken with
    /// (`docs/results/2026-09-07-egraph-off-vs-on-real-shaders-rows`).
    ///
    /// Its agreement with the shipped pass is therefore conditional, and the
    /// condition is checked rather than assumed: the fixpoint reproduces
    /// this reference exactly **wherever this reference had an opinion**, so
    /// the caller asserts the fixture holds no class it could only price at
    /// the sentinel. Without that assertion the comparison would quietly go
    /// vacuous the day a fixture grew a cycle.
    fn dense_reference_pass<C: CostFunction>(
        egraph: &EGraph,
        root: EClassId,
        costs: &C,
        shape: LatticeShape,
    ) -> DenseReference {
        const BITS: usize = usize::BITS as usize;
        let num_classes = egraph.num_classes();
        let order = AndOrGraph::of(egraph.as_frozen(), root).classes().to_vec();
        let live = order.len();
        let words = live.div_ceil(BITS);
        let mut compact: Vec<u32> = alloc::vec![u32::MAX; num_classes];
        for (i, c) in order.iter().enumerate() {
            compact[c.index()] = i as u32;
        }
        let mut best_cost: Vec<Option<usize>> = alloc::vec![None; num_classes];
        let mut best_node: Vec<Option<usize>> = alloc::vec![None; num_classes];
        let mut best_var: Vec<Variance> = alloc::vec![Variance::CONST; num_classes];
        let mut best_own: Vec<usize> = alloc::vec![0; live];
        let mut reach: Vec<usize> = alloc::vec![0; live * words];
        let mut scratch: Vec<usize> = alloc::vec![0; words];
        for canonical in order.iter().copied() {
            let me = compact[canonical.index()] as usize;
            let nodes: Vec<ENode> = egraph.nodes(canonical).copied().collect();
            let mut min_cost = usize::MAX;
            let mut min_idx = 0;
            let mut min_var = Variance::CONST;
            let mut min_own = 0usize;
            for (idx, node) in nodes.iter().enumerate() {
                let node_var = node_variance(egraph.as_frozen(), node, &best_var, canonical);
                let (own, _) = node_prices(costs, node, node_var, shape.evals(node_var));
                let this_node_cost = match node {
                    ENode::Partition { .. }
                    | ENode::Collect { .. }
                    | ENode::At { .. }
                    | ENode::Pair(_)
                    | ENode::Lift { .. }
                    | ENode::Extent(_) => {
                        unreachable!("a collection cannot occur inside a scalar expression")
                    }
                    ENode::Var(_)
                    | ENode::Const(_)
                    | ENode::Buffer(_)
                    | ENode::Uniform(_)
                    | ENode::Param(_)
                    | ENode::Ref { .. } => own,
                    ENode::Op { .. } | ENode::Shift { .. } | ENode::Reduce { .. } => {
                        let children = node.children_slice();
                        if children.iter().any(|&c| egraph.find(c) == canonical) {
                            CYCLE_COST
                        } else {
                            scratch.fill(0);
                            let mut below = 0usize;
                            let mut unresolved = false;
                            for &child in children.iter() {
                                let c = egraph.find(child).index();
                                if best_cost[c].is_none() {
                                    unresolved = true;
                                    break;
                                }
                                let base = compact[c] as usize * words;
                                for w in 0..words {
                                    let fresh = reach[base + w] & !scratch[w];
                                    if fresh == 0 {
                                        continue;
                                    }
                                    scratch[w] |= fresh;
                                    let mut bits = fresh;
                                    while bits != 0 {
                                        let bit = bits.trailing_zeros() as usize;
                                        bits &= bits - 1;
                                        below = below.saturating_add(best_own[w * BITS + bit]);
                                    }
                                }
                            }
                            if unresolved {
                                CYCLE_COST
                            } else {
                                own.saturating_add(below)
                            }
                        }
                    }
                };
                if this_node_cost < min_cost {
                    min_cost = this_node_cost;
                    min_idx = idx;
                    min_var = node_var;
                    min_own = own;
                }
            }
            let base = me * words;
            reach[base..base + words].fill(0);
            {
                let children = nodes[min_idx].children_slice();
                if min_cost != CYCLE_COST {
                    for &child in children.iter() {
                        let cbase = compact[egraph.find(child).index()] as usize * words;
                        for w in 0..words {
                            reach[base + w] |= reach[cbase + w];
                        }
                    }
                }
            }
            reach[base + me / BITS] |= 1usize << (me % BITS);
            best_cost[canonical.index()] = Some(min_cost);
            best_node[canonical.index()] = Some(min_idx);
            best_var[canonical.index()] = min_var;
            best_own[me] = min_own;
        }
        let root_cost = best_cost[egraph.find(root).index()].expect("the root is settled");
        DenseReference {
            choices: best_node,
            root_cost,
            reach_sizes: reach
                .chunks(words)
                .map(|set| set.iter().map(|word| word.count_ones() as usize).sum())
                .collect(),
        }
    }

    /// What [`dense_reference_pass`] settled: the choice map, the root's
    /// cost, and how many classes each live class's set holds.
    struct DenseReference {
        choices: Vec<Option<usize>>,
        root_cost: usize,
        reach_sizes: Vec<usize>,
    }

    /// An SDF-shaped arena with real sharing (the same op mix as
    /// `egraph_profile`'s), saturated by the production optimizer under a
    /// small explicit budget: a graph with variants, cycles and shared
    /// classes, as the passes meet them in production.
    fn saturated_sdf_egraph(target_nodes: usize) -> (EGraph, EClassId) {
        use pixelflow_ir::{ExprArena, OpKind};
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let c = arena.push_const(0.37);
        let dx = arena.push_binary(OpKind::Sub, x, c);
        let dy = arena.push_binary(OpKind::Sub, y, c);
        let dx2 = arena.push_binary(OpKind::Mul, dx, dx);
        let mut cur = arena.push_ternary(OpKind::MulAdd, dy, dy, dx2);
        let mut step = 0usize;
        while arena.len() < target_nodes {
            cur = match step % 8 {
                0 => {
                    let inside = arena.push_binary(OpKind::Lt, cur, c);
                    arena.push_ternary(OpKind::If, inside, dx2, cur)
                }
                1 => arena.push_unary(OpKind::Sqrt, cur),
                2 => arena.push_binary(OpKind::Mul, cur, dx),
                3 => arena.push_binary(OpKind::Add, cur, dy),
                4 => arena.push_ternary(OpKind::MulAdd, cur, c, dx2),
                5 => arena.push_binary(OpKind::Max, cur, dx),
                6 => arena.push_binary(OpKind::Sub, cur, c),
                _ => arena.push_binary(OpKind::Mul, cur, cur),
            };
            step += 1;
        }
        let mut optimizer =
            super::super::Optimizer::production().budget(super::super::Budget::Explicit {
                iterations: 4,
                minted: 3_000,
                applications: Some(20_000),
            });
        let mut egraph = optimizer.egraph();
        let root = super::super::insert(
            arena.term(cur),
            &mut egraph,
            super::super::Vocabulary::Runtime,
        )
        .expect("the SDF arena is representable");
        let optimized = optimizer.run(&mut egraph, root);
        assert!(
            optimized.stats.classes > 500,
            "fixture must saturate into a real graph ({} classes)",
            optimized.stats.classes
        );
        (egraph.into_graph(), root)
    }

    /// How many classes the pre-fixpoint DP left at the cycle sentinel: a
    /// class every one of whose candidates mentions itself or a class the
    /// single DFS post-order had not yet priced.
    fn sentinel_priced(egraph: &EGraph, root: EClassId) -> Vec<EClassId> {
        let order = AndOrGraph::of(egraph.as_frozen(), root).classes().to_vec();
        let mut priced: Vec<bool> = alloc::vec![false; egraph.num_classes()];
        let mut sentinel = Vec::new();
        for &class in &order {
            let all_cyclic = egraph.nodes(class).all(|node| match node {
                ENode::Op { children, .. } => children
                    .iter()
                    .any(|&c| egraph.find(c) == class || !priced[egraph.find(c).index()]),
                _ => false,
            });
            if all_cyclic {
                sentinel.push(class);
            }
            priced[class.index()] = true;
        }
        sentinel
    }

    /// The defect the fixpoint exists to remove: the post-order DP priced a
    /// class in a cycle at the sentinel and expressed no preference, so the
    /// pick fell to a repair that had no cost model.
    /// The fixpoint prices it — `neg(neg(x)) = x` means the `Neg` class's
    /// only child is the class that holds it, and settling in cost order
    /// reaches the child first.
    #[test]
    fn the_fixpoint_prices_a_class_the_post_order_dp_left_at_the_sentinel() {
        #[derive(Default)]
        struct Prices(Vec<(EClassId, usize)>);
        impl StageRecorder for Prices {
            fn candidate(&mut self, class: EClassId, _idx: usize, price: &Priced) {
                self.0.push((class, price.cost));
            }
            fn settled(&mut self, _: EClassId, _: usize) {}
        }

        let (egraph, merged, n1) = cyclic_capable_egraph();
        let n1c = egraph.find(n1);
        assert!(
            sentinel_priced(&egraph, merged).contains(&n1c),
            "the fixture must hold a class the post-order DP could only price at the sentinel"
        );

        let costs = CostModel::latency_prior();
        let mut dp = Dp::new(&costs, LatticeShape::POINT, Insertion, Prices::default());
        let choices =
            tree_dp_pass(Frozen::new(egraph.as_frozen(), merged).problem(), &mut dp).choices;
        let priced = dp.into_recorder().0;

        assert!(
            priced.iter().any(|&(c, _)| c == n1c),
            "the class the post-order DP left at the sentinel was never priced"
        );
        assert!(
            priced.iter().all(|&(_, cost)| cost < CYCLE_COST),
            "the fixpoint priced a candidate at the cycle sentinel: {priced:?}"
        );
        assert!(
            choices[n1c.index()].is_some(),
            "the class was priced but not settled"
        );
    }

    /// **Both twins of a fold price at the count their bound names**
    /// (docs/language/2026-10-20-a-bound-is-a-value.md §3.2). A class holding
    /// `Σ_{j<c} |X − j|`, `c` the class of the literal 40, and
    /// `Σ_{j<40} |X − j|` prices both candidates as the fold over 40 trips,
    /// `CostModel::fold_cost` at 40: the combiner chain for the node's own
    /// share and the body 40 times, under either objective. A header-only
    /// price would read the value twin at the estimate, 32, and make it the
    /// cheaper: 40 is past it, which is why the pin uses it. A graph holding
    /// only the value twin prices it the same, since the pick of `c` is the
    /// literal.
    #[test]
    fn both_twins_of_a_fold_price_at_the_count_their_bound_names() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        #[derive(Default)]
        struct Prices(Vec<(EClassId, usize, usize)>);
        impl StageRecorder for Prices {
            fn candidate(&mut self, class: EClassId, _idx: usize, price: &Priced) {
                self.0.push((class, price.cost, price.own));
            }
            fn settled(&mut self, _: EClassId, _: usize) {}
        }

        let binder = Binder::from_slot(0).expect("a live binder");
        let fold = Fold::new(Monoid::SUM, binder);
        let costs = CostModel::latency_prior();
        let body_cost = costs.cost(OpKind::Sub) + costs.cost(OpKind::Abs);
        // The node's own share of the fold over 40 trips: its header is all
        // the price reads, so any class stands in for the body.
        let own_share = costs.node_op_cost(&ENode::reduce(
            fold,
            Bound::Lit(0),
            Bound::Lit(40),
            EClassId::from_index(0),
        ));
        let whole = own_share + 40 * body_cost;

        // The fold whose bound is the class of the literal 40, with no fold
        // over that literal beside it.
        let value_twin_only = || {
            let mut egraph = EGraph::new();
            let x = egraph.add(ENode::Var(0));
            let j = egraph.add(ENode::Var(binder.var()));
            let diff = egraph.add(ENode::apply(OpKind::Sub, &[x, j]));
            let body = egraph.add(ENode::apply(OpKind::Abs, &[diff]));
            let forty = egraph.add(ENode::constant(40.0));
            let value = egraph.add(ENode::reduce(
                fold,
                Bound::Lit(0),
                Bound::Value(forty),
                body,
            ));
            egraph.rebuild();
            (egraph, value, body)
        };
        // The same, with the fold over the literal 40 joined to its class.
        let both_twins = || {
            let (mut egraph, value, body) = value_twin_only();
            let literal = egraph.add(ENode::reduce(fold, Bound::Lit(0), Bound::Lit(40), body));
            egraph.union(value, literal);
            egraph.rebuild();
            (egraph, value)
        };

        let (egraph, class) = both_twins();
        let class = egraph.find(class);
        let frozen = Frozen::new(egraph.as_frozen(), class);
        let mut tree = Dp::new(&costs, LatticeShape::POINT, Insertion, Prices::default());
        tree_dp_pass(frozen.problem(), &mut tree);
        let mut shared = Dp::new(&costs, LatticeShape::POINT, Insertion, Prices::default());
        shared_dag_dp_pass(frozen.problem(), &mut shared, usize::MAX)
            .outcome
            .expect("unbounded");
        for (objective, priced) in [
            ("tree", tree.into_recorder().0),
            ("shared", shared.into_recorder().0),
        ] {
            let folds: Vec<_> = priced.iter().filter(|&&(c, ..)| c == class).collect();
            assert_eq!(folds.len(), 2, "{objective}: both twins are candidates");
            for &&(_, cost, own) in &folds {
                // The shared arm's `own` is what a union pays when the class
                // enters it: the combiner chain and the sealed body's 40 trips.
                let expected_own = match objective {
                    "shared" => whole,
                    _ => own_share,
                };
                assert_eq!(own, expected_own, "{objective}: the combiner chain over 40");
                assert_eq!(cost, whole, "{objective}: the body 40 times");
            }
        }
        let dag = extract_dag(&egraph, class, &costs);
        assert_eq!(dag.total_cost, whole);
        let audit = dag.report.audit.expect("the DP ran");
        assert_eq!(
            audit.signed_error(dag.cost()),
            0,
            "the DP's claim is the price of the term it names"
        );

        let (alone, value, _) = value_twin_only();
        assert_eq!(extract_dag(&alone, value, &costs).total_cost, whole);

        // The arena holds the twin the price was read off: `embed` reads the
        // chosen literal into the fold.
        let (out, out_root, _) = extract(&alone, value, &costs);
        assert_eq!(
            out.at(out_root).known_range().map(|range| range.range()),
            Some(0..40)
        );
    }

    /// A bound whose chosen form names no count leaves the fold at the
    /// estimate: a fraction, a count past the domain and a mask each price the
    /// fold as `DEFAULT_UNKNOWN_TRIPS` trips of its body, as a bound that is no
    /// literal at all does.
    #[test]
    fn a_bound_that_picks_no_count_is_priced_at_the_estimate() {
        use pixelflow_ir::Lit;
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let binder = Binder::from_slot(0).expect("a live binder");
        let fold = Fold::new(Monoid::SUM, binder);
        let costs = CostModel::latency_prior();
        let body_cost = costs.cost(OpKind::Sub) + costs.cost(OpKind::Abs);
        // The fold over as many trips as the estimate: its header is all
        // `node_op_cost` reads, so any class stands in for the body.
        let estimated = ENode::reduce(
            fold,
            Bound::Lit(0),
            Bound::Lit(DEFAULT_UNKNOWN_TRIPS),
            EClassId::from_index(0),
        );
        let whole = costs.node_op_cost(&estimated) + DEFAULT_UNKNOWN_TRIPS as usize * body_cost;

        for bound in [Lit::Real(2.5), Lit::Real(16_777_218.0), Lit::Mask(true)] {
            let mut egraph = EGraph::new();
            let x = egraph.add(ENode::Var(0));
            let j = egraph.add(ENode::Var(binder.var()));
            let diff = egraph.add(ENode::apply(OpKind::Sub, &[x, j]));
            let body = egraph.add(ENode::apply(OpKind::Abs, &[diff]));
            let count = egraph.add(ENode::Const(bound));
            let class = egraph.add(ENode::reduce(
                fold,
                Bound::Lit(0),
                Bound::Value(count),
                body,
            ));
            assert_eq!(
                extract_dag(&egraph, class, &costs).total_cost,
                whole,
                "{bound:?} names no count"
            );
        }
    }

    /// Kahn admission over the chosen edges: a class is admitted once every
    /// class its chosen node names is, and a well-founded map admits every
    /// class that holds a pick.
    ///
    /// This is a different walk from `Selection::of_map`, which follows only
    /// the picks reachable from the root. It reads the whole map, so a pick
    /// off the chosen subgraph (which the reranker's `try_swap` still reads)
    /// is covered too.
    fn assert_every_pick_is_admitted(egraph: &EGraph, choices: &[Option<usize>], what: &str) {
        let picks: Vec<(usize, Vec<usize>)> = choices
            .iter()
            .enumerate()
            .filter_map(|(i, pick)| {
                let class = EClassId::from_index(i);
                let node = egraph
                    .nodes(class)
                    .nth((*pick)?)
                    .expect("a pick indexes its class's e-nodes");
                let children = node
                    .children_slice()
                    .iter()
                    .map(|&c| egraph.find(c).index());
                Some((egraph.find(class).index(), children.collect()))
            })
            .collect();
        let mut admitted = alloc::vec![false; egraph.num_classes()];
        // A child with no pick is never admitted, so a pick that names one is
        // reported by the final assertion rather than skipped.
        loop {
            let before = admitted.iter().filter(|&&a| a).count();
            for (class, children) in &picks {
                if children.iter().all(|&c| admitted[c]) {
                    admitted[*class] = true;
                }
            }
            if admitted.iter().filter(|&&a| a).count() == before {
                break;
            }
        }
        for (class, _) in &picks {
            assert!(
                admitted[*class],
                "{what}: class {class} holds a pick that no admission order reaches"
            );
        }
    }

    /// A choice map out of either DP pass is well-founded: the hand-built
    /// constructor accepts it and names the term the pass selected, and every
    /// pick in it is admitted.
    #[test]
    fn the_dp_map_is_well_founded() {
        let costs = CostModel::latency_prior();
        for (nodes, shape) in [
            (64, LatticeShape::POINT),
            (256, LatticeShape::new([32, 32])),
        ] {
            let (egraph, root) = saturated_sdf_egraph(nodes);
            let tree = tree_dp_pass(
                Frozen::new(egraph.as_frozen(), root).problem(),
                &mut Dp::production(&costs, shape),
            );
            let shared = shared_dag_dp_pass(
                Frozen::new(egraph.as_frozen(), root).problem(),
                &mut Dp::production(&costs, shape),
                usize::MAX,
            )
            .outcome
            .expect("unbounded");
            for (arm, what) in [(tree, "tree arm"), (shared, "shared arm")] {
                assert_every_pick_is_admitted(&egraph, &arm.choices, what);
                assert_eq!(
                    Selection::of_map(egraph.as_frozen(), root, &arm.choices),
                    Ok(arm.selection),
                    "{what}: the settled map names a different term than the settlement made"
                );
            }
        }
    }

    /// The research tie-break seam changes nothing under production's
    /// instance.
    ///
    /// `Ties::Insertion` is the `impl` the shipped extractor uses, so
    /// `witness::extract_under` with it must return the same choice map and
    /// the same cost as `extract_dag_scoped` — on a saturated graph, at a
    /// frame shape, where ties are dense (the 2026-09-08 witness run found
    /// 47–81 % of live classes tied). Without this, a refactor of either DP
    /// pass could silently move production's extraction and only the
    /// research harness would see it.
    #[cfg(feature = "provenance-journal")]
    #[test]
    fn insertion_tie_break_is_productions_extraction() {
        use crate::egraph::witness::{Ties, extract_under};
        let costs = CostModel::latency_prior();
        for (nodes, shape) in [
            (64, LatticeShape::POINT),
            (256, LatticeShape::new([32, 32])),
        ] {
            let (egraph, root) = saturated_sdf_egraph(nodes);
            let production = extract_dag_scoped(&egraph, root, &costs, shape);
            let (choices, cost) = extract_under(&egraph, root, &costs, shape, Ties::Insertion);
            assert_eq!(
                choices, production.choices,
                "{nodes} nodes at {shape:?}: the Insertion tie-break moved production's choices"
            );
            assert_eq!(
                (cost.tree, cost.dag),
                (production.total_cost, production.dag_cost),
                "{nodes} nodes at {shape:?}: the Insertion tie-break moved production's cost"
            );
        }
    }

    /// The research tie-break chooses by what a node is: of two equal-cost
    /// nodes in one class it keeps the one `ENode` orders first, whichever
    /// was inserted first, where `Insertion` keeps the first inserted.
    #[cfg(feature = "provenance-journal")]
    #[test]
    fn canonical_tie_break_is_independent_of_insertion_order() {
        use crate::egraph::witness::{Ties, extract_under};
        let costs = CostModel::latency_prior();
        for order in [[(0, 1), (1, 0)], [(1, 0), (0, 1)]] {
            let mut eg = EGraph::new();
            let vars = [eg.add(ENode::Var(0)), eg.add(ENode::Var(1))];
            let [first, second] = order
                .map(|(left, right)| eg.add(ENode::apply(OpKind::Add, &[vars[left], vars[right]])));
            let root = eg.union(first, second);
            eg.rebuild();
            let root = eg.find(root);
            let picked = |ties| {
                let (choices, _) = extract_under(&eg, root, &costs, LatticeShape::POINT, ties);
                *eg.nodes(root)
                    .nth(choices[root.index()].expect("the root is chosen"))
                    .expect("the choice indexes the root's class")
            };
            assert_eq!(
                picked(Ties::Canonical),
                ENode::apply(OpKind::Add, &[vars[0], vars[1]]),
                "inserted as {order:?}"
            );
            assert_eq!(
                picked(Ties::Insertion),
                *eg.nodes(root)
                    .next()
                    .expect("the root's class has a first node"),
                "inserted as {order:?}"
            );
        }
    }

    /// FNV-1a over the choices as a stream of words: a class with no choice
    /// is `0`, a choice of node `i` is `i + 1`.
    fn choice_digest(choices: &[Option<usize>]) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        choices.iter().fold(FNV_OFFSET, |hash, choice| {
            let word = choice.map_or(0, |i| i as u64 + 1);
            word.to_le_bytes()
                .iter()
                .fold(hash, |h, &b| (h ^ u64::from(b)).wrapping_mul(FNV_PRIME))
        })
    }

    /// Pin the choice maps independently of the other tests that use the
    /// same graph construction. Candidate order breaks ties within an
    /// acyclic class. Within a cycle readiness can also break ties.
    ///
    /// One digest per (graph, shape) and per arm: the tree arm, the shared
    /// arm, and the arm production returns.
    #[test]
    fn settlement_order_is_pinned() {
        let costs = CostModel::latency_prior();
        let observed: Vec<(usize, LatticeShape, [u64; 3])> = [
            (64, LatticeShape::POINT),
            (256, LatticeShape::POINT),
            (256, LatticeShape::new([32, 32])),
        ]
        .into_iter()
        .map(|(nodes, shape)| {
            let (egraph, root) = saturated_sdf_egraph(nodes);
            let (tree, shared) = extract_dag_objectives(&egraph, root, &costs, shape);
            let scoped = extract_dag_scoped(&egraph, root, &costs, shape);
            let digests = [&tree, &shared, &scoped].map(|dag| choice_digest(&dag.choices));
            (nodes, shape, digests)
        })
        .collect();
        let recorded: [[u64; 3]; 3] = SETTLEMENT_DIGESTS;
        let actual: Vec<[u64; 3]> = observed.iter().map(|&(_, _, d)| d).collect();
        assert_eq!(
            actual.as_slice(),
            &recorded,
            "settlement picked other nodes than recorded (tree, shared, production): actual={actual:#x?}"
        );
    }

    /// Equal-cost associative chains (`(((a+b)+c)+d)` vs `(a+b)+(c+d)`)
    /// extract the balanced tree because critical path breaks equal-cost ties,
    /// even when the serial chain is inserted first (so insertion order would
    /// have picked the serial chain).
    #[test]
    fn equal_cost_associative_chain_extracts_balanced_tree() {
        let costs = CostModel::latency_prior();

        for (op, op_cost) in [(OpKind::Add, 4usize), (OpKind::Mul, 5usize)] {
            let mut egraph = EGraph::new();
            let a = egraph.add(ENode::Var(0));
            let b = egraph.add(ENode::Var(1));
            let c = egraph.add(ENode::Var(2));
            let d = egraph.add(ENode::Var(3));

            // Insert the serial chain first so insertion-order tie-breaking
            // would keep it.
            let ab = egraph.add(ENode::apply(op, &[a, b]));
            let abc = egraph.add(ENode::apply(op, &[ab, c]));
            let serial = egraph.add(ENode::apply(op, &[abc, d]));

            // Insert the balanced tree second and union into the same root class.
            let cd = egraph.add(ENode::apply(op, &[c, d]));
            let balanced = egraph.add(ENode::apply(op, &[ab, cd]));
            let root = egraph.union(serial, balanced);
            egraph.rebuild();

            for shape in [LatticeShape::POINT, LatticeShape::new([32, 32])] {
                let dag = extract_dag_scoped(&egraph, root, &costs, shape);
                let (arena, arena_root) = dag.to_arena(egraph.as_frozen());

                assert_eq!(
                    dag.critical_path,
                    2 * op_cost,
                    "{op:?} at {shape:?}: balanced tree has critical path 2 * {op_cost}, not 3 * {op_cost}"
                );
                assert_eq!(
                    costs.critical_path_cost(&arena, arena_root),
                    dag.critical_path,
                    "{op:?} at {shape:?}: CostModel::critical_path_cost must match ExtractedDAG::critical_path"
                );
                if shape == LatticeShape::POINT {
                    assert_eq!(dag.dag_cost, 3 * op_cost);
                    assert_eq!(dag.total_cost, 3 * op_cost);
                }

                // Both children of the root must be `op` nodes (balanced), not a leaf `Var`.
                let root_node = arena.at(arena_root);
                assert_eq!(*root_node.get(), pixelflow_ir::ExprData::Op(op));
                for child in root_node.children() {
                    assert_eq!(
                        *child.get(),
                        pixelflow_ir::ExprData::Op(op),
                        "{op:?} at {shape:?}: root child should be {op:?} (balanced), got {:?}",
                        child.get()
                    );
                }
            }
        }
    }

    /// Critical path is strictly a tie-breaker: a form with strictly lower
    /// total cost wins even when an equivalent form has a shorter critical path.
    #[test]
    fn critical_path_tie_break_never_overrides_lower_total_cost() {
        let costs = CostModel::latency_prior();
        let mut egraph = EGraph::new();
        let a = egraph.add(ENode::Var(0));
        let b = egraph.add(ENode::Var(1));
        let c = egraph.add(ENode::Var(2));
        let d = egraph.add(ENode::Var(3));

        // Form A: Neg(Neg(Neg(a))) -> total cost = 3 * 3 = 9, critical_path = 9.
        let n1 = egraph.add(ENode::apply(OpKind::Neg, &[a]));
        let n2 = egraph.add(ENode::apply(OpKind::Neg, &[n1]));
        let serial_cheap = egraph.add(ENode::apply(OpKind::Neg, &[n2]));

        // Form B: (a + b) + (c + d) -> total cost = 3 * 4 = 12, critical_path = 8.
        let ab = egraph.add(ENode::apply(OpKind::Add, &[a, b]));
        let cd = egraph.add(ENode::apply(OpKind::Add, &[c, d]));
        let balanced_dear = egraph.add(ENode::apply(OpKind::Add, &[ab, cd]));

        let root = egraph.union(balanced_dear, serial_cheap);
        egraph.rebuild();

        let dag = extract_dag(&egraph, root, &costs);
        assert_eq!(dag.dag_cost, 9);
        assert_eq!(dag.critical_path, 9);
    }

    /// Extracted `critical_path` agrees with `CostModel::critical_path_cost`
    /// on a shared DAG.
    #[test]
    fn extracted_critical_path_matches_cost_model_on_shared_dag() {
        let costs = CostModel::latency_prior();
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let y = egraph.add(ENode::Var(1));
        let z = egraph.add(ENode::Var(2));

        let s = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let left = egraph.add(ENode::apply(OpKind::Add, &[s, y]));
        let s_mul_x = egraph.add(ENode::apply(OpKind::Mul, &[s, x]));
        let y_mul_z = egraph.add(ENode::apply(OpKind::Mul, &[y, z]));
        let right = egraph.add(ENode::apply(OpKind::Add, &[s_mul_x, y_mul_z]));
        let root = egraph.add(ENode::apply(OpKind::Mul, &[left, right]));
        egraph.rebuild();

        let dag = extract_dag(&egraph, root, &costs);
        let (arena, arena_root) = dag.to_arena(egraph.as_frozen());
        assert_eq!(dag.critical_path, 84);
        assert_eq!(costs.critical_path_cost(&arena, arena_root), 84);
    }

    /// Critical-path tie-breaking changed only the two point tree maps (and
    /// brought the 256-node point tree map into agreement with the shared arm).
    /// All shared and production choices stayed identical.
    const SETTLEMENT_DIGESTS: [[u64; 3]; 3] = [
        [
            0x0126_79f9_2714_6ff2,
            0xf9c8_412f_a72c_3fe0,
            0xf9c8_412f_a72c_3fe0,
        ],
        [
            0xf9d6_e836_a077_a4e6,
            0xf9d6_e836_a077_a4e6,
            0xf9d6_e836_a077_a4e6,
        ],
        [
            0x4cc2_eca9_a5d6_21e4,
            0x4cc2_eca9_a5d6_21e4,
            0x4cc2_eca9_a5d6_21e4,
        ],
    ];

    /// The budgeted hybrid-set pass and the dense pass it replaced choose
    /// the same node in every class of a saturated graph — same objective,
    /// same tie-breaking, priced through sparse and dense sets alike —
    /// under both the point and a frame lattice. This is what lets the
    /// committed extraction rows stand as this pass's regression baseline.
    #[test]
    fn shared_pass_matches_the_dense_reference_on_a_saturated_graph() {
        let costs = CostModel::latency_prior();
        for (nodes, shape) in [
            (64, LatticeShape::POINT),
            (256, LatticeShape::POINT),
            (256, LatticeShape::new([32, 32])),
        ] {
            let (egraph, root) = saturated_sdf_egraph(nodes);
            assert!(
                sentinel_priced(&egraph, root).is_empty(),
                "{nodes} nodes: the reference could only price some class at the sentinel, so \
                 it has no opinion there and this comparison would be vacuous — see \
                 `the_fixpoint_prices_a_class_the_post_order_dp_left_at_the_sentinel`"
            );
            let reference = dense_reference_pass(&egraph, root, &costs, shape);
            let pass = shared_dag_dp_pass(
                Frozen::new(egraph.as_frozen(), root).problem(),
                &mut Dp::production(&costs, shape),
                usize::MAX,
            );
            let live = pass.stats.live_classes;
            assert!(live > 100, "{nodes} nodes: only {live} live classes");
            let dp = pass.outcome.expect("unbounded");
            assert_eq!(
                dp.choices, reference.choices,
                "{nodes} nodes at {shape:?}: the hybrid pass disagrees with the dense reference"
            );
            // #1229 pinned the choices; the claim beside them is the number
            // the pass minimized, and a sparse/dense split that agreed on the
            // map while disagreeing on its price would be a mispricing this
            // test was blind to.
            assert_eq!(
                dp.root_cost, reference.root_cost,
                "{nodes} nodes at {shape:?}: the hybrid pass and the dense reference price the \
                 same map differently"
            );
            let dense_set_bytes = live.div_ceil(REACH_WORD_BITS) * 8;
            assert!(
                pass.stats.reach_bytes <= live * dense_set_bytes,
                "{nodes} nodes: hybrid sets ({}) above the dense bound ({})",
                pass.stats.reach_bytes,
                live * dense_set_bytes
            );
            // The total is where an over-budget pass abandons, so it is
            // pinned exactly: a set is four bytes a member until that costs
            // more than the bitset, whichever sets it was grown from.
            let reference_bytes: usize = reference
                .reach_sizes
                .iter()
                .map(|&size| (size * 4).min(dense_set_bytes))
                .sum();
            assert_eq!(
                pass.stats.reach_bytes, reference_bytes,
                "{nodes} nodes at {shape:?}: the sets hold a different number of bytes than the \
                 dense reference's sets in their smaller forms"
            );
        }
    }

    #[test]
    fn extract_simple() {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));

        let costs = CostModel::default();
        let dag = extract_dag(&egraph, x, &costs);
        let cost = dag.total_cost;
        let (arena, root) = dag.to_arena(egraph.as_frozen());

        assert_eq!(arena.len(), 1);
        assert_eq!(*arena.at(root), pixelflow_ir::ExprData::Var(0));
        assert_eq!(cost, 0); // Leaf nodes (Var/Const) have cost 0
    }

    #[test]
    fn extract_with_ops() {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let y = egraph.add(ENode::Var(1));
        let sum = egraph.add(ENode::apply(OpKind::Add, &[x, y]));

        let costs = CostModel::default();
        let dag = extract_dag(&egraph, sum, &costs);
        let (arena, root) = dag.to_arena(egraph.as_frozen());

        assert_eq!(arena.len(), 3); // Add + X + Y
        assert_eq!(*arena.at(root), pixelflow_ir::ExprData::Op(OpKind::Add));
    }

    #[test]
    fn extract_latency_prior_picks_cheaper_equivalent_form() {
        // x + x and x * 2 are equivalent, but under the latency-prior cost
        // model Add (4 cycles) is cheaper than Mul (5 cycles), so once the
        // two forms are unioned into one e-class, extraction must pick the
        // Add form.
        //
        // This is the extraction-side counterpart to the existing
        // NNUE latency-prior tests: it exercises `CostModel::latency_prior`
        // (the static cost table), not the neural model.
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let two = egraph.add(ENode::constant(2.0));

        let x_plus_x = egraph.add(ENode::apply(OpKind::Add, &[x, x]));
        let x_times_2 = egraph.add(ENode::apply(OpKind::Mul, &[x, two]));

        egraph.union(x_plus_x, x_times_2);

        let costs = CostModel::latency_prior();
        assert!(
            costs.cost(pixelflow_ir::OpKind::Add) < costs.cost(pixelflow_ir::OpKind::Mul),
            "test assumes Add is strictly cheaper than Mul in the latency prior"
        );

        let dag = extract_dag(&egraph, egraph.find(x_plus_x), &costs);
        let cost = dag.total_cost;
        let (arena, root) = dag.to_arena(egraph.as_frozen());

        // Cheapest form is `x + x`: Add(4) + Var(0) + Var(0) = 4.
        assert_eq!(cost, costs.cost(pixelflow_ir::OpKind::Add));

        let root_node = arena.at(root).get();
        assert!(
            matches!(
                root_node,
                pixelflow_ir::ExprData::Op(pixelflow_ir::OpKind::Add)
            ) && arena.at(root).child_count() == 2,
            "extraction with the latency-prior cost model should pick the Add form, got {root_node:?}"
        );
    }

    // ========================================================================
    // Swap-refinement search (Reranker seam)
    // ========================================================================

    /// A trivial, test-only [`Reranker`]: the sum of `costs.cost(op)` over
    /// every node the candidate's materialised arena contains — the same
    /// additive latency-prior table [`extract_dag`] minimizes, just summed
    /// over the arena instead of folded bottom-up through the e-graph. No
    /// sharing discount (each arena node is already deduped by
    /// `Selection::to_arena`, so this is a DAG cost, not a tree cost) — fine
    /// for the sharing-free graphs these tests build.
    struct TableReranker<'a> {
        costs: &'a CostModel,
    }

    impl Reranker for TableReranker<'_> {
        fn score(&self, _extraction: &Extraction<'_>, arena: &pixelflow_ir::ExprArena) -> f64 {
            let mut total = 0.0f64;
            for n in arena.dag().iter() {
                total += self.costs.cost(n.kind()) as f64;
            }
            total
        }
    }

    #[test]
    fn external_swap_rounds_are_priced_without_overriding_the_objective() {
        use std::sync::{Arc, Mutex};
        let mut graph = EGraph::new();
        let x = graph.add(ENode::Var(0));
        let two = graph.add(ENode::constant(2.0));
        let sum = graph.add(ENode::apply(OpKind::Add, &[x, x]));
        let product = graph.add(ENode::apply(OpKind::Mul, &[x, two]));
        let root = graph.union(sum, product);
        graph.rebuild();

        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let mut model = decision::SearchModel::default().observe(move |obs| {
            log.lock().unwrap().push((obs.site, obs.score));
        });
        let run = |m: &decision::SearchModel, costs: &CostModel| {
            let reranker = TableReranker { costs };
            let extractor = IncrementalExtractor::with_policy(&reranker, &m.costs.extraction);
            let (score, dag) = extractor.extract_choices_only(&graph, root);
            let (arena, r) = dag.to_selection().to_arena(graph.as_frozen());
            (score, arena.at(r).kind())
        };
        model.extraction_mut().refine_round.fixed = 2;
        let mut costs = CostModel::latency_prior();
        let (_, initial) = run(&model, &costs);
        assert_eq!(
            *seen.lock().unwrap(),
            [(Site::RefineRound, 2), (Site::KeepWitness, 1)]
        );
        // Make the bootstrap form expensive, regardless of class member order.
        costs.set_cost(initial, 100);
        let (start, _) = run(&model, &costs);
        seen.lock().unwrap().clear();
        model.extraction_mut().refine_round = decision::round::Weights {
            completed: 2,
            ..decision::round::Weights::ZERO
        };
        let (price, chosen) = run(&model, &costs);
        assert!(price < start);
        assert_ne!(chosen, initial);
        let rounds: Vec<_> = seen
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(site, cost)| (*site == Site::RefineRound).then_some(*cost))
            .collect();
        assert_eq!(rounds, [0, 2]);
    }

    #[test]
    fn swap_search_reproduces_extract_dags_choice_on_a_cost_ambiguous_class() {
        // Same setup as `extract_latency_prior_picks_cheaper_equivalent_form`:
        // x+x and x*2 are unioned, so the class has a genuine choice to make.
        // The bootstrap pass may start on either node; the swap-refinement
        // loop must walk to the same cheaper form `extract_dag` reaches via
        // its (unrelated) bottom-up DP — same table, same answer, two
        // different search strategies.
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let two = egraph.add(ENode::constant(2.0));
        let x_plus_x = egraph.add(ENode::apply(OpKind::Add, &[x, x]));
        let x_times_2 = egraph.add(ENode::apply(OpKind::Mul, &[x, two]));
        let merged = egraph.union(x_plus_x, x_times_2);
        egraph.rebuild();

        let costs = CostModel::latency_prior();
        let dag = extract_dag(&egraph, merged, &costs);

        let reranker = TableReranker { costs: &costs };
        let mut policy = decision::Extraction::default();
        policy.refine_limit.fixed = 8;
        let extractor = IncrementalExtractor::with_policy(&reranker, &policy);
        let (search_cost, extraction) = extractor.extract_choices_only(&egraph, merged);
        let (arena, root) = extraction.to_selection().to_arena(egraph.as_frozen());

        assert_eq!(
            search_cost, dag.total_cost as f64,
            "swap-refinement search must reach the same additive cost as extract_dag's DP"
        );
        let root_node = arena.at(root).get();
        assert!(
            matches!(
                root_node,
                pixelflow_ir::ExprData::Op(pixelflow_ir::OpKind::Add)
            ) && arena.at(root).child_count() == 2,
            "swap search should have converged on the Add form, got {root_node:?}"
        );
    }

    #[test]
    fn swap_search_bootstrap_survives_a_merge_reordered_class() {
        // The real round-1 failure this search once hit: the old bootstrap
        // picked node index 0 everywhere, but after saturation merges "node
        // 0" of two classes can reference each other — a CYCLIC bootstrap.
        // `Extraction::from_backfill` (which the search's bootstrap pass
        // uses) must return a well-founded choice set for ANY node
        // ordering, which materialises without panicking regardless of
        // what the reranker says.
        let (egraph, merged, _n1) = cyclic_capable_egraph();
        let costs = CostModel::latency_prior();
        let reranker = TableReranker { costs: &costs };
        let mut policy = decision::Extraction::default();
        policy.refine_limit.fixed = 8;
        let extractor = IncrementalExtractor::with_policy(&reranker, &policy);
        let (_cost, extraction) = extractor.extract_choices_only(&egraph, merged);
        let (arena, root) = extraction.to_selection().to_arena(egraph.as_frozen());
        assert!(arena.term(root).node_count() <= arena.len());
    }

    // ========================================================================
    // Cyclic choice sets (2026-08 round 1: full-DEV bench OOM)
    // ========================================================================

    /// An e-graph whose merged root class holds a node referencing a class
    /// that references it back: x unioned with neg(neg(x)). Returns
    /// (egraph, merged_root, inner_neg_class).
    fn cyclic_capable_egraph() -> (EGraph, EClassId, EClassId) {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let n1 = egraph.add(ENode::apply(OpKind::Neg, &[x]));
        let n2 = egraph.add(ENode::apply(OpKind::Neg, &[n1]));
        let merged = egraph.union(x, n2); // neg(neg(x)) = x
        egraph.rebuild();
        (egraph, merged, n1)
    }

    /// Node index of the Neg op inside a class, if present.
    fn neg_index(egraph: &EGraph, class: EClassId) -> Option<usize> {
        egraph
            .nodes(egraph.find(class))
            .position(|n| matches!(n, ENode::Op { .. }))
    }

    /// The hand-built map that closes a loop: `merged` picks `Neg(n1)` and
    /// `n1` picks `Neg(merged)`.
    fn cyclic_choice_set() -> (EGraph, EClassId, Vec<Option<usize>>) {
        let (egraph, merged, n1) = cyclic_capable_egraph();
        let mut choices: Vec<Option<usize>> = alloc::vec![None; egraph.num_classes()];
        let m = egraph.find(merged).index();
        let i = egraph.find(n1).index();
        choices[m] = Some(neg_index(&egraph, merged).expect("merged class holds Neg(n1)"));
        choices[i] = Some(neg_index(&egraph, n1).expect("n1 holds Neg(x)"));
        (egraph, merged, choices)
    }

    /// Before a cycle was refused, materializing one re-scheduled it forever:
    /// a full-DEV bench run grew to 2.7GB and died by SIGKILL with zero
    /// diagnostics. A map that names no finite term is refused, with the
    /// class it loops through.
    #[test]
    fn a_selection_is_refused_for_a_cyclic_choice_set() {
        let (egraph, merged, choices) = cyclic_choice_set();
        let refused = Selection::of_map(egraph.as_frozen(), merged, &choices)
            .expect_err("a cyclic choice set names no term");
        assert!(matches!(refused, Refused::Cyclic(_)), "{refused}");
    }

    #[test]
    #[should_panic(expected = "CYCLIC")]
    fn an_extraction_refuses_to_select_a_cyclic_choice_set() {
        let (egraph, merged, choices) = cyclic_choice_set();
        let extraction = Extraction {
            egraph: &egraph,
            root: egraph.find(merged),
            choices,
        };
        let _ = extraction.to_selection();
    }

    #[test]
    fn a_selection_is_refused_for_an_incomplete_or_out_of_range_choice_set() {
        let (egraph, merged, mut choices) = cyclic_choice_set();
        let m = egraph.find(merged);
        choices[m.index()] = None;
        assert_eq!(
            Selection::of_map(egraph.as_frozen(), merged, &choices),
            Err(Refused::Missing(m))
        );
        let count = egraph.nodes(m).count();
        choices[m.index()] = Some(count);
        assert_eq!(
            Selection::of_map(egraph.as_frozen(), merged, &choices),
            Err(Refused::OutOfBounds {
                class: m,
                idx: count
            })
        );
    }

    #[test]
    #[should_panic(expected = "cyclic")]
    fn extraction_constructors_refuse_a_cyclic_choice_set() {
        // `from_backfill` refuses a cyclic vector up front.
        let (egraph, merged, n1) = cyclic_capable_egraph();
        let mut choices: Vec<Option<usize>> = alloc::vec![None; egraph.num_classes()];
        let m = egraph.find(merged).index();
        let i = egraph.find(n1).index();
        choices[m] = Some(neg_index(&egraph, merged).expect("merged class holds Neg(n1)"));
        choices[i] = Some(neg_index(&egraph, n1).expect("n1 holds Neg(x)"));
        let _ = Extraction::from_backfill(&egraph, merged, choices);
    }

    /// Prices `Var` above two `Neg`s, so on the cyclic-capable graph the
    /// mutual pick (`merged` takes `Neg(n1)`, `n1` takes `Neg(merged)`) is
    /// what a cost-greedy walk would prefer to the leaf.
    struct VarAboveTwoNegs;

    impl CostFunction for VarAboveTwoNegs {
        fn node_cost(&self, node: &ENode, _parent: Option<pixelflow_ir::OpKind>) -> usize {
            match node {
                ENode::Partition { .. }
                | ENode::Collect { .. }
                | ENode::At { .. }
                | ENode::Pair(_)
                | ENode::Lift { .. }
                | ENode::Extent(_) => {
                    unreachable!("a collection cannot occur inside a scalar expression")
                }
                ENode::Var(_) => VAR_ABOVE_TWO_NEGS,
                ENode::Op { .. } | ENode::Shift { .. } | ENode::Reduce { .. } => 1,
                ENode::Const(_)
                | ENode::Buffer(_)
                | ENode::Uniform(_)
                | ENode::Param(_)
                | ENode::Ref { .. } => 0,
            }
        }
    }

    const VAR_ABOVE_TWO_NEGS: usize = 100;

    /// The cyclic-capable graph (`neg(neg(x)) = x`) is the one shape a map
    /// can go wrong on, and with `Var` dearer than the pair of `Neg`s the
    /// mutual pick is the cheaper-looking one. Settlement admits `Neg(n1)`
    /// only after `n1`, which needs the merged class, so the leaf is the pick
    /// and its cost is the one reported.
    #[test]
    fn production_extraction_of_a_cyclic_capable_graph_picks_the_leaf() {
        let (egraph, merged, _n1) = cyclic_capable_egraph();
        let var_idx = egraph
            .nodes(merged)
            .position(|n| matches!(n, ENode::Var(_)))
            .expect("merged class holds Var(0)");
        let dag = extract_dag(&egraph, merged, &VarAboveTwoNegs);
        assert_eq!(dag.choices[egraph.find(merged).index()], Some(var_idx));
        assert_eq!(dag.total_cost, VAR_ABOVE_TWO_NEGS);
        assert_eq!(dag.dag_cost, VAR_ABOVE_TWO_NEGS);
        let (arena, root) = dag.to_arena(egraph.as_frozen());
        assert!(matches!(*arena.at(root), pixelflow_ir::ExprData::Var(_)));
    }

    // ========================================================================
    // A shared class is one node of the term
    // ========================================================================

    /// A class used several times is one pick, so one arena node and one
    /// price: the sharing an emitted kernel's let-bindings come from.
    #[test]
    fn a_class_used_many_times_is_one_node_of_the_term() {
        let costs = CostModel::default();
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let y = egraph.add(ENode::Var(1));
        let sum = egraph.add(ENode::apply(OpKind::Add, &[x, y]));
        // (X + Y) * (X + Y)
        let product = egraph.add(ENode::apply(OpKind::Mul, &[sum, sum]));
        // sqrt(X) * sqrt(X) + sqrt(X): used three times
        let sqrt_x = egraph.add(ENode::apply(OpKind::Sqrt, &[x]));
        let sqrt_squared = egraph.add(ENode::apply(OpKind::Mul, &[sqrt_x, sqrt_x]));
        let triple = egraph.add(ENode::apply(OpKind::Add, &[sqrt_squared, sqrt_x]));

        // (root, distinct classes the term holds)
        for (root, distinct) in [(sum, 3), (product, 4), (sqrt_squared, 3), (triple, 4)] {
            let dag = extract_dag(&egraph, root, &costs);
            assert_eq!(dag.root, egraph.find(root));
            assert_eq!(
                dag.selection.len(),
                distinct,
                "distinct classes of the term"
            );
            assert_eq!(
                dag.to_arena(egraph.as_frozen()).0.len(),
                distinct,
                "one node per class"
            );
        }
    }

    // =========================================================================
    // Train/deploy feature-path equivalence (2026-08 round-0 skew guard)
    // =========================================================================

    #[test]
    fn edge_trace_records_a_reload_for_a_shared_subexpression() {
        use crate::nnue::EdgeTrace;

        // sqrt(X) * sqrt(X): tree has 2x sqrt edges, DAG has 1x sqrt + 1x reload
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let sqrt_x = egraph.add(ENode::apply(OpKind::Sqrt, &[x]));
        let product = egraph.add(ENode::apply(OpKind::Mul, &[sqrt_x, sqrt_x]));

        let num_classes = egraph.num_classes();
        let mut choices: Vec<Option<usize>> = alloc::vec![None; num_classes];
        choices[egraph.find(product).index()] = Some(0);
        choices[egraph.find(sqrt_x).index()] = Some(0);
        choices[egraph.find(x).index()] = Some(0);

        let extraction = Extraction::from_backfill(&egraph, product, choices);
        let (term, term_root) = extraction.to_selection().to_arena(egraph.as_frozen());
        let trace = EdgeTrace::from_arena_dag(&term, term_root);

        assert_eq!(trace.node_count(), 3, "3 unique nodes");
        assert_eq!(
            trace.edges().len(),
            3,
            "shared reuse should contribute a reload edge"
        );
        let reloads = trace
            .edges()
            .iter()
            .filter(|e| {
                e.parent == pixelflow_ir::OpKind::Mul && e.child == pixelflow_ir::OpKind::Var
            })
            .count();
        assert_eq!(reloads, 1);
    }

    // =========================================================================
    // Arena/extraction edge-walk equivalence (2026-08 round-0 skew guard)
    // =========================================================================

    /// The term a selection materializes as must record the edge stream of
    /// the arena it denotes, built by hand: the DAG — shared subexpressions,
    /// shared leaves — survives materialization with its sharing intact, so
    /// the training-side walk of a hand-built arena and the deploy-side walk
    /// of an extracted one cannot disagree about it.
    #[test]
    fn a_materialized_selection_records_the_edge_stream_of_its_arena() {
        use crate::nnue::EdgeTrace;
        use pixelflow_ir::{ExprArena, OpKind};

        // Arena: (sin(Z * 0.3) * (X + Y) + sin(Z * 0.3)) + Y * 0.3
        // - sin(Z * 0.3) is SHARED (register reload on the second reference)
        // - Y and 0.3 are shared leaves (leaf reload policy)
        let mut arena = ExprArena::new();
        let z = arena.push_var(2);
        let c = arena.push_const(0.3);
        let zm = arena.push_binary(OpKind::Mul, z, c);
        let sin = arena.push_unary(OpKind::Sin, zm);
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let xy = arena.push_binary(OpKind::Add, x, y);
        let m = arena.push_binary(OpKind::Mul, sin, xy);
        let a = arena.push_binary(OpKind::Add, m, sin);
        let yc = arena.push_binary(OpKind::Mul, y, c);
        let root = arena.push_binary(OpKind::Add, a, yc);

        // The SAME DAG as an e-graph (sharing preserved node for node).
        let mut eg = EGraph::new();
        let ez = eg.add(ENode::Var(2));
        let ec = eg.add(ENode::constant(0.3));
        let ezm = eg.add(ENode::apply(OpKind::Mul, &[ez, ec]));
        let esin = eg.add(ENode::apply(OpKind::Sin, &[ezm]));
        let ex = eg.add(ENode::Var(0));
        let ey = eg.add(ENode::Var(1));
        let exy = eg.add(ENode::apply(OpKind::Add, &[ex, ey]));
        let em = eg.add(ENode::apply(OpKind::Mul, &[esin, exy]));
        let ea = eg.add(ENode::apply(OpKind::Add, &[em, esin]));
        let eyc = eg.add(ENode::apply(OpKind::Mul, &[ey, ec]));
        let eroot = eg.add(ENode::apply(OpKind::Add, &[ea, eyc]));

        let choices: Vec<Option<usize>> = alloc::vec![None; eg.num_classes()];
        let extraction = Extraction::from_backfill(&eg, eroot, choices);

        let from_arena = EdgeTrace::from_arena_dag(&arena, root);
        let (term, term_root) = extraction.to_selection().to_arena(eg.as_frozen());
        let from_term = EdgeTrace::from_arena_dag(&term, term_root);

        assert_eq!(from_arena.node_count(), 11, "11 distinct nodes");
        assert_eq!(
            from_arena, from_term,
            "the materialized term and the hand-built arena must record the identical \
             edge stream"
        );

        // A shift materializes in the arena's spelling, `Shl(x, Const)`, so
        // its stream is that arena's, count included.
        let mut shifted = ExprArena::new();
        let sx = shifted.push_var(0);
        let count = shifted.push_const(0.0);
        let shl = shifted.push_binary(OpKind::Shl, sx, count);
        let from_shifted = EdgeTrace::from_arena_dag(&shifted, shl);

        let mut shift_graph = EGraph::new();
        let shift_x = shift_graph.add(ENode::Var(0));
        let shift_node = shift_graph.add(ENode::Shift {
            direction: ShiftDirection::Left,
            count: ShiftCount::from_literal(0.0).expect("0 is a count"),
            operand: shift_x,
        });
        let extraction = Extraction::from_backfill(
            &shift_graph,
            shift_node,
            alloc::vec![None; shift_graph.num_classes()],
        );
        let (term, term_root) = extraction.to_selection().to_arena(shift_graph.as_frozen());
        assert_eq!(
            from_shifted,
            EdgeTrace::from_arena_dag(&term, term_root),
            "a shift's stream is the arena spelling's, count included"
        );
    }

    // =========================================================================
    // Extraction::chosen_variance (2026-09-01: denotation kept, accumulator
    // shape deleted — see the module doc comment above
    // `crate::nnue::factored::variance_histogram`)
    // =========================================================================

    /// A known const/frame/scanline/pixel mix, built once as an arena and
    /// once as the equivalent e-graph, must classify identically: the term an
    /// extraction materializes is the DAG that was built by hand —
    /// mirroring `a_materialized_selection_records_the_edge_stream_of_its_arena`
    /// above.
    #[test]
    fn a_chosen_term_classifies_a_known_variance_mix_as_its_arena_does() {
        use crate::nnue::factored::variance_histogram;
        use pixelflow_ir::{ExprArena, OpKind};

        // Add(Add(Const(2.0), W), Add(Y, X)):
        // - Const(2.0)        -> const
        // - W (var 3)         -> frame     (no X, no Y)
        // - Add(Const, W)     -> frame
        // - Y (var 1)         -> scanline  (no X)
        // - X (var 0)         -> pixel
        // - Add(Y, X)         -> pixel     (depends on X)
        // - root Add          -> pixel     (depends on X)
        // 1 const, 2 frame, 1 scanline, 3 pixel of 7 nodes.
        let mut arena = ExprArena::new();
        let c = arena.push_const(2.0);
        let w = arena.push_var(3);
        let frame_sum = arena.push_binary(OpKind::Add, c, w);
        let y = arena.push_var(1);
        let x = arena.push_var(0);
        let xy = arena.push_binary(OpKind::Add, y, x);
        let root = arena.push_binary(OpKind::Add, frame_sum, xy);

        let mut eg = EGraph::new();
        let ec = eg.add(ENode::constant(2.0));
        let ew = eg.add(ENode::Var(3));
        let efs = eg.add(ENode::apply(OpKind::Add, &[ec, ew]));
        let ey = eg.add(ENode::Var(1));
        let ex = eg.add(ENode::Var(0));
        let exy = eg.add(ENode::apply(OpKind::Add, &[ey, ex]));
        let eroot = eg.add(ENode::apply(OpKind::Add, &[efs, exy]));

        let choices: Vec<Option<usize>> = alloc::vec![None; eg.num_classes()];
        let extraction = Extraction::from_backfill(&eg, eroot, choices);

        let from_arena = variance_histogram(&arena);
        let from_extraction = extraction.chosen_variance();

        assert_eq!(
            from_arena, from_extraction,
            "the chosen term and the hand-built arena must classify identically"
        );
        assert_eq!(
            from_arena,
            [1.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0, 3.0 / 7.0],
            "known const/frame/scanline/pixel mix: {from_arena:?}"
        );
        let _ = root; // arena root; classification is over every node.
    }

    // =========================================================================
    // Selection::to_arena tests
    // =========================================================================

    /// X + Y should produce an arena with exactly 3 nodes: Var(0), Var(1), Add.
    #[test]
    fn a_selection_materializes_in_post_order() {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let y = egraph.add(ENode::Var(1));
        let add = egraph.add(ENode::apply(OpKind::Add, &[x, y]));

        let num_classes = egraph.num_classes();
        let mut choices: Vec<Option<usize>> = alloc::vec![None; num_classes];
        choices[egraph.find(add).index()] = Some(0);
        choices[egraph.find(x).index()] = Some(0);
        choices[egraph.find(y).index()] = Some(0);

        let extraction = Extraction::from_backfill(&egraph, add, choices);
        let (arena, root_id) = extraction.to_selection().to_arena(egraph.as_frozen());

        assert_eq!(arena.len(), 3, "X + Y should have exactly 3 arena nodes");
        // Root should be the last node (post-order: X, Y, Add)
        assert_eq!(
            arena.dag().iter().position(|n| arena.id_of(n) == root_id),
            Some(2),
            "root ExprId should be 2 (the Add node)"
        );
    }

    /// A shift reaches the arena as the arena spells it, its count a `Const`
    /// emitted at the shift, after its operand and before it, where a walk
    /// of the term meets them. A literal another node names too is the same
    /// arena node, whichever use reaches it first.
    #[test]
    fn a_shift_materializes_with_its_count_at_its_position_and_shares_the_literal() {
        use pixelflow_ir::{ExprArena, OpKind};

        // root = Add(Shift(x, 3), Mul(y, three)): `three` is an ordinary
        // operand later, and a count first.
        let mut eg = EGraph::new();
        let x = eg.add(ENode::Var(0));
        let y = eg.add(ENode::Var(1));
        let three = eg.add(ENode::constant(3.0));
        let shifted = eg.add(ENode::Shift {
            direction: ShiftDirection::Left,
            count: ShiftCount::from_literal(3.0).expect("3 is a count"),
            operand: x,
        });
        let product = eg.add(ENode::apply(OpKind::Mul, &[y, three]));
        let root = eg.add(ENode::apply(OpKind::Add, &[shifted, product]));

        let extraction = Extraction::from_backfill(&eg, root, alloc::vec![None; eg.num_classes()]);
        let (arena, arena_root) = extraction.to_selection().to_arena(eg.as_frozen());

        let mut expected = ExprArena::new();
        let ex = expected.push_var(0);
        let e3 = expected.push_const(3.0);
        let eshl = expected.push_binary(OpKind::Shl, ex, e3);
        let ey = expected.push_var(1);
        let emul = expected.push_binary(OpKind::Mul, ey, e3);
        let eroot = expected.push_binary(OpKind::Add, eshl, emul);
        assert_eq!(arena_root, eroot);
        assert_eq!(
            nodes_of(&arena),
            nodes_of(&expected),
            "the count is emitted at the shift, and the Mul reuses it"
        );
    }

    /// A shift under a fold body materializes with its count too, and a
    /// literal the fold's sibling names is the same arena node.
    #[test]
    fn a_shift_under_a_fold_body_materializes_with_its_count() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
        use pixelflow_ir::{ExprArena, OpKind};

        let binder = Binder::from_slot(0).expect("a live binder");
        let fold = Fold::new(Monoid::SUM, binder);

        // root = Add(Reduce(Shift(x, 3)), three)
        let mut eg = EGraph::new();
        let x = eg.add(ENode::Var(0));
        let three = eg.add(ENode::constant(3.0));
        let shifted = eg.add(ENode::Shift {
            direction: ShiftDirection::Left,
            count: ShiftCount::from_literal(3.0).expect("3 is a count"),
            operand: x,
        });
        let reduce = eg.add(ENode::reduce(fold, Bound::Lit(0), Bound::Lit(4), shifted));
        let root = eg.add(ENode::apply(OpKind::Add, &[reduce, three]));

        let extraction = Extraction::from_backfill(&eg, root, alloc::vec![None; eg.num_classes()]);
        let (arena, arena_root) = extraction.to_selection().to_arena(eg.as_frozen());

        let mut expected = ExprArena::new();
        let ex = expected.push_var(0);
        let e3 = expected.push_const(3.0);
        let eshl = expected.push_binary(OpKind::Shl, ex, e3);
        let ereduce = expected.push_reduce(fold, Bound::Lit(0), Bound::Lit(4), eshl);
        let eroot = expected.push_binary(OpKind::Add, ereduce, e3);
        assert_eq!(arena_root, eroot);
        assert_eq!(
            nodes_of(&arena),
            nodes_of(&expected),
            "the count is the Const under the fold and beside it"
        );
    }

    /// X * X should produce an arena with exactly 2 nodes: Var(0) and Mul.
    /// The shared Var(0) e-class must reuse one ExprId rather than being duplicated.
    #[test]
    fn a_shared_class_materializes_once() {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let mul = egraph.add(ENode::apply(OpKind::Mul, &[x, x]));

        let num_classes = egraph.num_classes();
        let mut choices: Vec<Option<usize>> = alloc::vec![None; num_classes];
        choices[egraph.find(mul).index()] = Some(0);
        choices[egraph.find(x).index()] = Some(0);

        let extraction = Extraction::from_backfill(&egraph, mul, choices);
        let (arena, root_id) = extraction.to_selection().to_arena(egraph.as_frozen());

        assert_eq!(
            arena.len(),
            2,
            "X * X should have exactly 2 arena nodes (X shared)"
        );
        assert_eq!(
            arena.dag().iter().position(|n| arena.id_of(n) == root_id),
            Some(1),
            "root ExprId should be 1 (the Mul node)"
        );
    }

    /// A hand-built full choice map sealed by `from_backfill` materializes the
    /// same arena as the production extractor's term, for a tree-shaped
    /// input.
    #[test]
    fn a_backfilled_hand_map_materializes_what_production_extracts() {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let y = egraph.add(ENode::Var(1));
        let add = egraph.add(ENode::apply(OpKind::Add, &[x, y]));

        let num_classes = egraph.num_classes();
        let mut choices: Vec<Option<usize>> = alloc::vec![None; num_classes];
        choices[egraph.find(add).index()] = Some(0);
        choices[egraph.find(x).index()] = Some(0);
        choices[egraph.find(y).index()] = Some(0);

        let extraction = Extraction::from_backfill(&egraph, add, choices);
        let (arena, root_id) = extraction.to_selection().to_arena(egraph.as_frozen());
        let dag = extract_dag(&egraph, add, &CostModel::default());
        let (extracted_arena, extracted_root) = dag.to_arena(egraph.as_frozen());
        assert_eq!(arena.len(), extracted_arena.len());
        assert_eq!(root_id, extracted_root);
    }

    // ========================================================================
    // The reported cost describes the returned term (#1111)
    // ========================================================================

    /// Every node with the ids of its children, in construction order.
    fn nodes_of(arena: &ExprArena) -> Vec<(pixelflow_ir::ExprData, Vec<pixelflow_ir::ExprId>)> {
        arena
            .dag()
            .iter()
            .map(|n| {
                (
                    n.get().clone(),
                    n.children().map(|c| arena.id_of(c)).collect(),
                )
            })
            .collect()
    }

    /// Latency-prior DAG cost of a materialized arena: every reachable
    /// operation priced once, leaves free — the independent statement of
    /// what [`ExtractedDAG::dag_cost`] claims, computed from the arena
    /// instead of from the choices. Deliberately a second implementation:
    /// the point of `dag_cost_equals_the_materialized_arenas_cost` is that
    /// two walks over two representations agree.
    fn arena_dag_cost(
        arena: &pixelflow_ir::ExprArena,
        root: pixelflow_ir::ExprId,
        costs: &CostModel,
    ) -> usize {
        use pixelflow_ir::ExprData;
        let mut seen = arena.dag().side_table(false);
        let mut stack = alloc::vec![arena.at(root)];
        let mut total = 0usize;
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            let kind = match (n.get(), n.child_count()) {
                (
                    ExprData::Var(_)
                    | ExprData::Const(_)
                    | ExprData::Buffer(_)
                    | ExprData::Uniform(_),
                    _,
                ) => None,
                (ExprData::Op(k), 1..=3) => Some(*k),
                (other, _) => panic!("unexpected extracted node {other:?}"),
            };
            if let Some(k) = kind {
                total = total.saturating_add(costs.cost(k));
            }
            stack.extend(n.children());
        }
        total
    }

    /// `sin(X) * sin(X) + sin(X)` — one `Sin` reached three times, so the
    /// tree and DAG costs of the same term are genuinely different numbers.
    /// One e-class, two forms: `sin(X) * sin(X)`, which reuses one `Sin`,
    /// and `ln(X)`, which reuses nothing. The tree objective charges the
    /// `Sin` twice and picks `ln`; the emitted kernel would then compute a
    /// `Ln` where a `Mul` over an already-live `Sin` was cheaper.
    ///
    /// This is #1116 in four e-nodes.
    fn sharing_vs_flat_egraph() -> (EGraph, EClassId) {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let s = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let squared = egraph.add(ENode::apply(OpKind::Mul, &[s, s]));
        let flat = egraph.add(ENode::apply(OpKind::Ln, &[x]));
        egraph.union(squared, flat);
        egraph.rebuild();
        let root = egraph.find(squared);
        (egraph, root)
    }

    #[test]
    fn the_sharing_objective_picks_the_form_that_reuses_a_subterm() {
        let (egraph, root) = sharing_vs_flat_egraph();
        let costs = CostModel::latency_prior();

        let sin = costs.cost(pixelflow_ir::OpKind::Sin);
        let mul = costs.cost(pixelflow_ir::OpKind::Mul);
        let ln = costs.cost(pixelflow_ir::OpKind::Ln);
        // The fixture only says anything if `ln` sits strictly between the
        // DAG price of the shared form and its tree price. Assert that here
        // rather than let a cost-table refresh quietly defuse the test.
        assert!(
            mul + sin < ln && ln < mul + sin + sin,
            "fixture defused by the cost table: mul {mul} + sin {sin} vs ln {ln}"
        );

        let (tree, shared) = extract_dag_objectives(&egraph, root, &costs, LatticeShape::POINT);
        assert_eq!(
            tree.dag_cost, ln,
            "the tree objective charges the shared Sin twice and takes the Ln"
        );
        assert_eq!(
            shared.dag_cost,
            mul + sin,
            "the sharing objective prices the Sin once and takes the Mul"
        );
        assert_eq!(
            extract_dag(&egraph, root, &costs).dag_cost,
            mul + sin,
            "extract_dag returns the cheaper of the two by DAG cost"
        );
    }

    /// The no-regression property `extract_dag_scoped` is built on: it
    /// returns the cheaper of the two objectives by true DAG cost, so it can
    /// never be worse than the extractor it replaced.
    #[test]
    fn extract_dag_is_never_worse_than_the_tree_objective_it_replaced() {
        let costs = CostModel::latency_prior();
        for (label, (egraph, root)) in [
            ("shared_sin", shared_sin_egraph()),
            ("sharing_vs_flat", sharing_vs_flat_egraph()),
        ] {
            let (tree, _) = extract_dag_objectives(&egraph, root, &costs, LatticeShape::POINT);
            let chosen = extract_dag(&egraph, root, &costs);
            assert!(
                chosen.dag_cost <= tree.dag_cost,
                "{label}: extract_dag returned {} against the tree arm's {}",
                chosen.dag_cost,
                tree.dag_cost
            );
        }
    }

    /// With nothing shared, the two objectives are the same function, so the
    /// sharing pass must not perturb an unshared kernel at all.
    #[test]
    fn the_two_objectives_agree_when_nothing_is_shared() {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let a = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let b = egraph.add(ENode::apply(OpKind::Sqrt, &[a]));
        egraph.rebuild();
        let costs = CostModel::latency_prior();
        let (tree, shared) = extract_dag_objectives(&egraph, b, &costs, LatticeShape::POINT);
        assert_eq!(tree.dag_cost, shared.dag_cost);
        assert_eq!(tree.total_cost, shared.total_cost);
        assert_eq!(tree.choices, shared.choices);
    }

    fn shared_sin_egraph() -> (EGraph, EClassId) {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let s = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let sq = egraph.add(ENode::apply(OpKind::Mul, &[s, s]));
        let root = egraph.add(ENode::apply(OpKind::Add, &[sq, s]));
        egraph.rebuild();
        (egraph, root)
    }

    /// The property every measurement in this repo assumes when it re-costs
    /// the materialized arena rather than reading the extraction's own field
    /// (`runtime.rs`'s `arena_cost`, `ir_bridge.rs`'s namesake, #1101's
    /// harness): `dag_cost` IS that number, so the workaround and the field
    /// agree.
    #[test]
    fn dag_cost_equals_the_materialized_arenas_cost() {
        let (egraph, root) = shared_sin_egraph();
        let costs = CostModel::latency_prior();
        let dag = extract_dag(&egraph, root, &costs);

        let (arena, arena_root) = dag.to_arena(egraph.as_frozen());

        assert_eq!(
            dag.dag_cost,
            arena_dag_cost(&arena, arena_root, &costs),
            "ExtractedDAG::dag_cost must equal the latency-prior cost of the arena \
             the same term materializes as"
        );
    }

    /// The two reported numbers are not two spellings of one quantity: the
    /// DP minimizes tree cost, the kernel pays DAG cost, and on a term with
    /// any sharing they differ. (`shader:julia_set` is the extreme: ~1.4e7
    /// against 716 — `docs/results/2026-09-02-extraction-gap.md`.)
    #[test]
    fn tree_cost_prices_a_shared_subterm_once_per_use_and_dag_cost_once() {
        let (egraph, root) = shared_sin_egraph();
        let costs = CostModel::latency_prior();
        let dag = extract_dag(&egraph, root, &costs);

        let sin = costs.cost(pixelflow_ir::OpKind::Sin);
        let mul = costs.cost(pixelflow_ir::OpKind::Mul);
        let add = costs.cost(pixelflow_ir::OpKind::Add);
        assert!(sin > 0, "the fixture needs a Sin that costs something");

        assert_eq!(
            dag.dag_cost,
            sin + mul + add,
            "the DAG cost pays the one shared Sin once"
        );
        assert_eq!(
            dag.total_cost,
            3 * sin + mul + add,
            "the tree cost pays it at each of its three uses"
        );
    }

    /// A cost function that prices `Sin` above `CYCLE_COST`, so a class
    /// holding a self-referential node alongside a `Sin` has a self-reference
    /// that a DP pricing cycles at that sentinel would prefer. The only way
    /// to reach that with an off-the-shelf table would be a lattice big
    /// enough to saturate the weighting — this says the same thing in one
    /// line.
    struct SinAboveTheCycleSentinel;

    impl CostFunction for SinAboveTheCycleSentinel {
        fn node_cost(&self, node: &ENode, _parent: Option<pixelflow_ir::OpKind>) -> usize {
            match node {
                ENode::Partition { .. }
                | ENode::Collect { .. }
                | ENode::At { .. }
                | ENode::Pair(_)
                | ENode::Lift { .. }
                | ENode::Extent(_) => {
                    unreachable!("a collection cannot occur inside a scalar expression")
                }
                ENode::Op { op, .. } if *op == pixelflow_ir::OpKind::Sin => usize::MAX / 2,
                ENode::Op { .. } | ENode::Shift { .. } | ENode::Reduce { .. } => 1,
                ENode::Var(_)
                | ENode::Const(_)
                | ENode::Buffer(_)
                | ENode::Uniform(_)
                | ENode::Param(_)
                | ENode::Ref { .. } => 0,
            }
        }
    }

    /// `sin(X)` unioned with `neg(sin(X))`, so one class holds both `Sin(x)`
    /// and a `Neg` whose child is that same class. Returns
    /// (egraph, the merged class, index of `Sin` in it, index of `Neg`).
    fn self_referential_pick_egraph() -> (EGraph, EClassId, usize, usize) {
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let s = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let n = egraph.add(ENode::apply(OpKind::Neg, &[s]));
        let merged = egraph.union(s, n);
        egraph.rebuild();

        let canonical = egraph.find(merged);
        let sin_idx = egraph
            .nodes(canonical)
            .position(|nd| matches!(nd, ENode::Op { op, .. } if *op == pixelflow_ir::OpKind::Sin))
            .expect("merged class holds Sin(x)");
        let neg_idx = egraph
            .nodes(canonical)
            .position(|nd| matches!(nd, ENode::Op { op, .. } if *op == pixelflow_ir::OpKind::Neg))
            .expect("merged class holds Neg(merged)");
        (egraph, canonical, sin_idx, neg_idx)
    }

    /// #1111: the reported cost is the cost of the term that comes back.
    ///
    /// The merged class holds `Sin` (priced `usize::MAX / 2`) and a `Neg`
    /// whose only child is the class itself. Settlement never admits a
    /// candidate that names its own class, so `Sin` is picked outright and
    /// both reported numbers are `Sin`'s — not `CYCLE_COST`, which names a
    /// term nobody receives.
    #[test]
    fn a_self_referential_candidate_is_never_the_pick_however_dear_the_alternative() {
        let (egraph, merged, sin_idx, neg_idx) = self_referential_pick_egraph();
        assert_ne!(sin_idx, neg_idx);

        let mut self_referential: Vec<Option<usize>> = alloc::vec![None; egraph.num_classes()];
        self_referential[merged.index()] = Some(neg_idx);
        assert!(
            choices_have_cycle_from(&egraph, merged, &self_referential),
            "the fixture's Neg must name its own class, or the test pins nothing"
        );

        let costs = SinAboveTheCycleSentinel;
        let sin_node = egraph
            .nodes(merged)
            .nth(sin_idx)
            .expect("sin_idx indexes the merged class");
        assert!(
            costs.node_cost(sin_node, None) > usize::MAX / 4,
            "the premise: Sin is dearer than CYCLE_COST, so pricing the self-reference \
             at it would have won"
        );

        let dag = extract_dag(&egraph, merged, &costs);

        assert_eq!(
            dag.choices[merged.index()],
            Some(sin_idx),
            "the self-referential Neg must not be picked"
        );
        assert_eq!(
            dag.total_cost,
            usize::MAX / 2,
            "the reported tree cost must be Sin's, the node actually returned"
        );
        assert_eq!(
            dag.dag_cost,
            usize::MAX / 2,
            "and so must the DAG cost — one op, reached once"
        );

        // The whole term still materializes.
        let (arena, arena_root) = dag.to_arena(egraph.as_frozen());
        assert!(
            matches!(
                *arena.at(arena_root),
                pixelflow_ir::ExprData::Op(pixelflow_ir::OpKind::Sin)
            ) && arena.at(arena_root).child_count() == 1
        );
    }

    /// A cyclic map names no term, so it has no price: pricing is a fold over
    /// a [`Selection`], and the map is refused before there is one. (Costing
    /// the DP's raw table is exactly the #1111 bug.)
    #[test]
    fn a_cyclic_choice_map_has_no_price() {
        let (egraph, merged, _sin_idx, neg_idx) = self_referential_pick_egraph();
        let mut choices: Vec<Option<usize>> = alloc::vec![None; egraph.num_classes()];
        choices[merged.index()] = Some(neg_idx);
        assert_eq!(
            Selection::of_map(egraph.as_frozen(), merged, &choices),
            Err(Refused::Cyclic(merged))
        );
    }
    // -----------------------------------------------------------------
    // The extractor's objective against the price of what it returns.
    // The hypothesis these pin (JP, 2026-09-08): "the DP's internal cost for
    // the choice map it selects does not equal the true `dag_cost` of the
    // term that map materializes, and the error grows with graph size."
    // It was true of the DFS post-order DP — chrome at a 50,000-class cap
    // claimed 281 for a term costing 4,564,003,324. See
    // docs/results/2026-09-08-cse-mispricing.md.
    // -----------------------------------------------------------------

    /// The claim a DP arm reports is the price of the term it returns, on
    /// that arm's own scale — across sizes and shapes, so a divergence that
    /// only appears on bigger graphs is caught here rather than inferred from
    /// a corpus run.
    #[test]
    fn the_dp_claim_prices_the_term_the_arm_returns() {
        let costs = CostModel::latency_prior();
        for nodes in [64usize, 256, 1024, 4096] {
            let (egraph, root) = saturated_sdf_egraph(nodes);
            for shape in [LatticeShape::POINT, LatticeShape::new([256, 256])] {
                let (tree, shared) = extract_dag_objectives(&egraph, root, &costs, shape);
                for (label, dag) in [("tree arm", &tree), ("shared arm", &shared)] {
                    let audit = dag.report.audit.expect("both arms run a DP");
                    assert_eq!(
                        audit.claimed,
                        audit.scale.of(dag.cost()),
                        "{label} at {nodes} nodes / {shape:?}: claimed {} on the {:?} scale \
                         but the term costs tree {} / dag {}",
                        audit.claimed,
                        audit.scale,
                        dag.total_cost,
                        dag.dag_cost,
                    );
                }
                // The sharing-aware arm's scale is the one the kernel pays,
                // so its claim IS `dag_cost` — the property #1116 bought and
                // the post-order traversal took back.
                let audit = shared.report.audit.expect("the shared arm runs a DP");
                assert_eq!(audit.scale, CostScale::Dag);
                assert_eq!(audit.claimed, shared.dag_cost);
                assert_eq!(audit.signed_error(shared.cost()), 0);
            }
        }
    }

    /// `extract_dag_scoped` chooses between the arms on **one** scale — the
    /// true `dag_cost` of each term — never on the arms' own DP tables, which
    /// are on different scales and can be saturated besides.
    #[test]
    fn the_arms_are_compared_on_the_price_not_on_their_claims() {
        let costs = CostModel::latency_prior();
        for nodes in [64usize, 256, 1024, 4096] {
            let (egraph, root) = saturated_sdf_egraph(nodes);
            for shape in [LatticeShape::POINT, LatticeShape::new([256, 256])] {
                let (tree, shared) = extract_dag_objectives(&egraph, root, &costs, shape);
                let scoped = extract_dag_scoped(&egraph, root, &costs, shape);
                assert_eq!(
                    scoped.dag_cost,
                    tree.dag_cost.min(shared.dag_cost),
                    "{nodes} nodes at {shape:?}: production returned {} where the cheaper arm \
                     costs tree {} / shared {}",
                    scoped.dag_cost,
                    tree.dag_cost,
                    shared.dag_cost
                );
                // Ties go to the tree arm, and only ties: a `Shared` verdict
                // means the sharing-aware term was *strictly* cheaper.
                match scoped.report.objective {
                    ExtractionObjective::Shared => {
                        assert!(shared.dag_cost < tree.dag_cost);
                        assert_eq!(scoped.choices, shared.choices);
                    }
                    ExtractionObjective::TreeCheaper => {
                        assert!(tree.dag_cost <= shared.dag_cost);
                        assert_eq!(scoped.choices, tree.choices);
                    }
                    other => panic!("{nodes} nodes: unexpected objective {other:?}"),
                }
            }
        }
    }

    /// The tree arm's DP objective is **astronomical** on a graph this size:
    /// a tree cost doubles at every shared class, so the claim at the root is
    /// a thousand million times the price of the term it names. It reached
    /// `usize::MAX` itself until the objective began averaging an `If`'s arms
    /// ([`below`]), which halves the doubling at every `If` and leaves the
    /// claim short of the ceiling (1.1e15 when this was re-pinned). A
    /// degenerate objective either way, pinned so the fact is a test rather
    /// than a surprise.
    ///
    /// It cannot degrade production: the arms are chosen between by true
    /// `dag_cost` (the test above), so an astronomical tree claim buys the
    /// tree arm nothing. The pin is what keeps that reasoning honest — if the
    /// comparison ever moved onto the arms' own tables, this says what it
    /// would be comparing.
    #[test]
    fn the_tree_arms_objective_is_astronomical_on_a_real_sized_graph() {
        let costs = CostModel::latency_prior();
        let (egraph, root) = saturated_sdf_egraph(256);
        let tree = extract_dag_tree_arm(&egraph, root, &costs, LatticeShape::POINT);
        let audit = tree.report.audit.expect("the tree arm runs a DP");
        assert_eq!(audit.scale, CostScale::Tree);
        assert!(
            audit.claimed > 1e12 as usize,
            "the tree objective was expected a thousand million times past any real price, not {}",
            audit.claimed
        );
        assert_eq!(audit.claimed, tree.total_cost);
        // ...while the price of that same term is an ordinary number.
        assert!(
            tree.dag_cost < 1_000_000,
            "dag_cost should be a real number, not a ceiling: {}",
            tree.dag_cost
        );
    }

    /// A class two paths reach is priced **once** by the sharing-aware DP —
    /// not twice (the tree objective's error) and not zero times (a reach set
    /// that lost a member, which is what the post-order DP did to every class
    /// it left at the sentinel). Checked against a hand-computed sum so the
    /// test does not restate the implementation.
    #[test]
    fn the_shared_dp_prices_a_doubly_reached_class_exactly_once() {
        // sin(X) * sin(X): the `sin` class is reached by both children.
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let s = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let root = egraph.add(ENode::apply(OpKind::Mul, &[s, s]));
        egraph.rebuild();
        let costs = CostModel::latency_prior();
        let shape = LatticeShape::POINT;
        let dp = shared_dag_dp_pass(
            Frozen::new(egraph.as_frozen(), root).problem(),
            &mut Dp::production(&costs, shape),
            usize::MAX,
        )
        .outcome
        .expect("unbounded");

        let own = |c: EClassId| -> usize {
            let pick = dp.choices[c.index()].unwrap();
            node_prices(
                &costs,
                egraph.nodes(c).nth(pick).unwrap(),
                Variance::CONST,
                1,
            )
            .0
        };
        assert_eq!(
            dp.root_cost,
            own(root) + own(s) + own(x),
            "the shared class must enter the sum once"
        );
        // The tree objective is the same sum with `sin(X)` charged twice.
        let tree = tree_dp_pass(
            Frozen::new(egraph.as_frozen(), root).problem(),
            &mut Dp::production(&costs, shape),
        );
        assert_eq!(tree.root_cost, own(root) + 2 * (own(s) + own(x)));
    }

    /// A candidate with one child reads that child's settled total instead of
    /// walking its set, and the total is the walk's sum. Every class below is
    /// priced once, by a one-child row — `Mul(n, n)` among them, which names
    /// its child twice — except the leaf and the root, whose two classes
    /// share `sin(X)` and must pay it once.
    #[test]
    fn a_one_child_row_costs_what_the_walk_over_its_childs_set_costs() {
        #[derive(Default)]
        struct Prices(Vec<(EClassId, usize, usize)>);
        impl StageRecorder for Prices {
            fn candidate(&mut self, class: EClassId, _idx: usize, price: &Priced) {
                self.0.push((class, price.cost, price.own));
            }
            fn settled(&mut self, _: EClassId, _: usize) {}
        }

        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let s = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let q = egraph.add(ENode::apply(OpKind::Sqrt, &[s]));
        let n = egraph.add(ENode::apply(OpKind::Neg, &[q]));
        let m = egraph.add(ENode::apply(OpKind::Mul, &[n, n]));
        let root = egraph.add(ENode::apply(OpKind::Add, &[m, s]));
        egraph.rebuild();
        let costs = CostModel::latency_prior();
        let mut dp = Dp::new(&costs, LatticeShape::POINT, Insertion, Prices::default());
        shared_dag_dp_pass(
            Frozen::new(egraph.as_frozen(), root).problem(),
            &mut dp,
            usize::MAX,
        )
        .outcome
        .expect("unbounded");
        let priced = dp.into_recorder().0;

        let row = |c: EClassId| {
            let mut rows = priced.iter().filter(|&&(class, ..)| class == c);
            let row = rows.next().expect("every class has a candidate");
            assert!(rows.next().is_none(), "each class here has one candidate");
            *row
        };
        let (cost, own) = (|c| row(c).1, |c| row(c).2);
        assert_eq!(cost(x), own(x));
        assert_eq!(cost(s), own(s) + own(x));
        assert_eq!(cost(q), own(q) + own(s) + own(x));
        assert_eq!(cost(n), own(n) + own(q) + own(s) + own(x));
        assert_eq!(cost(m), own(m) + own(n) + own(q) + own(s) + own(x));
        assert_eq!(
            cost(root),
            own(root) + own(m) + own(n) + own(q) + own(s) + own(x)
        );
    }

    /// A candidate with several children pays for each class in the union
    /// of their sets once, whichever child's set it starts from and whichever
    /// form that set is in: here the largest child's set is sparse for `T`
    /// (two children whose sets overlap in `q` and `w2`) and dense for `V`
    /// (a long chain that shares `q` and `w2` with the other child), in a
    /// graph big enough that a short set is sparse. Checked against
    /// hand-written sums.
    #[test]
    fn a_union_pays_for_each_class_once_from_a_sparse_or_a_dense_largest_set() {
        #[derive(Default)]
        struct Prices(Vec<(EClassId, usize, usize)>);
        impl StageRecorder for Prices {
            fn candidate(&mut self, class: EClassId, _idx: usize, price: &Priced) {
                self.0.push((class, price.cost, price.own));
            }
            fn settled(&mut self, _: EClassId, _: usize) {}
        }

        // A chain of 300 gives the graph 600+ live classes: 10 dense words,
        // so a set of 20 or fewer is sparse.
        let (mut egraph, filler) = add_chain(300);
        let leaf = |egraph: &mut EGraph, axis: u8| egraph.add(ENode::Var(axis));
        let op = |egraph: &mut EGraph, op: OpKind, children: &[EClassId]| {
            egraph.add(ENode::apply(op, children))
        };
        let (w1, w2, w3) = (
            leaf(&mut egraph, 1),
            leaf(&mut egraph, 2),
            leaf(&mut egraph, 3),
        );
        let p = op(&mut egraph, OpKind::Sin, &[w1]);
        let q = op(&mut egraph, OpKind::Cos, &[w2]);
        let r = op(&mut egraph, OpKind::Sqrt, &[w3]);
        // {P, p, w1, q, w2} and {Q, q, w2, r, w3} overlap in {q, w2}.
        let big_p = op(&mut egraph, OpKind::Mul, &[p, q]);
        let big_q = op(&mut egraph, OpKind::Mul, &[q, r]);
        let t = op(&mut egraph, OpKind::Add, &[big_p, big_q]);
        // A chain of 25 above `q`: dense, and it shares `q` and `w2` with P.
        let mut chain = vec![op(&mut egraph, OpKind::Rsqrt, &[q])];
        for i in 1..25 {
            let kind = [OpKind::Neg, OpKind::Abs][i % 2];
            let below = chain[i - 1];
            chain.push(op(&mut egraph, kind, &[below]));
        }
        let top = *chain.last().unwrap();
        let v = op(&mut egraph, OpKind::Add, &[top, big_p]);
        // Three children, none a subset of another's set.
        let u = op(&mut egraph, OpKind::MulAdd, &[big_p, big_q, top]);
        let below_root = op(&mut egraph, OpKind::Add, &[t, v]);
        let below_root = op(&mut egraph, OpKind::Add, &[below_root, u]);
        let root = op(&mut egraph, OpKind::Add, &[filler, below_root]);
        egraph.rebuild();

        let costs = CostModel::latency_prior();
        let mut dp = Dp::new(&costs, LatticeShape::POINT, Insertion, Prices::default());
        shared_dag_dp_pass(
            Frozen::new(egraph.as_frozen(), root).problem(),
            &mut dp,
            usize::MAX,
        )
        .outcome
        .expect("unbounded");
        let priced = dp.into_recorder().0;
        let row = |c: EClassId| {
            let mut rows = priced.iter().filter(|&&(class, ..)| class == c);
            let row = rows.next().expect("every class has a candidate");
            assert!(rows.next().is_none(), "each class here has one candidate");
            *row
        };
        let own = |c: EClassId| row(c).2;
        let sum = |classes: &[EClassId]| classes.iter().map(|&c| own(c)).sum::<usize>();

        let chain_set: Vec<EClassId> = chain.iter().copied().chain([q, w2]).collect();
        assert_eq!(
            row(t).1,
            own(t) + sum(&[big_p, p, w1, q, w2, big_q, r, w3]),
            "sparse largest set: the shared q and w2 enter once"
        );
        assert_eq!(
            row(v).1,
            own(v) + sum(&chain_set) + sum(&[big_p, p, w1]),
            "dense largest set: the shared q and w2 enter once"
        );
        assert_eq!(
            row(u).1,
            own(u) + sum(&chain_set) + sum(&[big_p, p, w1, big_q, r, w3]),
            "three children, each class once"
        );
    }

    /// A chain whose terms overflow ends at `usize::MAX`, as the walk's
    /// saturating sum does, and not at a wrapped total: through rows of one
    /// child, and through a row of two whose largest child's stored total is
    /// already saturated and whose residue adds more.
    #[test]
    fn a_prohibitive_chain_saturates() {
        struct Prohibitive;
        impl CostFunction for Prohibitive {
            fn node_cost(&self, _: &ENode, _: Option<OpKind>) -> usize {
                usize::MAX / 2
            }
        }

        let saturated_root_cost = |egraph: &EGraph, root| {
            shared_dag_dp_pass(
                Frozen::new(egraph.as_frozen(), root).problem(),
                &mut Dp::production(&Prohibitive, LatticeShape::POINT),
                usize::MAX,
            )
            .outcome
            .expect("unbounded")
            .root_cost
        };

        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let s = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let q = egraph.add(ENode::apply(OpKind::Sqrt, &[s]));
        let root = egraph.add(ENode::apply(OpKind::Neg, &[q]));
        egraph.rebuild();
        assert_eq!(saturated_root_cost(&egraph, root), usize::MAX);

        // A root over that chain and a second class: the chain's stored
        // total is the ceiling already, and the one class its set lacks (`c`;
        // `x` is shared) is added to it. One class, so that a wrapped sum is
        // not topped back up to the ceiling by a second addend.
        let c = egraph.add(ENode::apply(OpKind::Cos, &[x]));
        let wide = egraph.add(ENode::apply(OpKind::Add, &[q, c]));
        egraph.rebuild();
        assert_eq!(saturated_root_cost(&egraph, wide), usize::MAX);
    }

    /// Over [`SHARED_DAG_PASS_BYTE_BUDGET`] the pass returns no map and the
    /// caller reports `TreeOnly` **on the `Tree` scale** — never a
    /// shared-priced answer under a tree label.
    #[test]
    fn the_budget_fallback_reports_the_tree_scale_it_actually_used() {
        const CHAIN: usize = 2_000;
        let (egraph, root) = add_chain(CHAIN);
        let costs = CostModel::latency_prior();
        let shape = LatticeShape::POINT;
        let full = shared_dag_dp_pass(
            Frozen::new(egraph.as_frozen(), root).problem(),
            &mut Dp::production(&costs, shape),
            usize::MAX,
        );
        let budget = full.stats.reach_bytes / 2;
        assert!(
            shared_dag_dp_pass(
                Frozen::new(egraph.as_frozen(), root).problem(),
                &mut Dp::production(&costs, shape),
                budget
            )
            .outcome
            .is_none()
        );

        let tree = extract_dag_tree_arm(&egraph, root, &costs, shape);
        assert_eq!(tree.report.objective, ExtractionObjective::TreeOnly);
        let audit = tree.report.audit.expect("the tree arm runs a DP");
        assert_eq!(audit.scale, CostScale::Tree);
        assert_eq!(audit.claimed, tree.total_cost);
    }

    /// The smallest e-graph whose DFS post-order asks a DP to price a class
    /// before any form of it exists — and, before extraction was settled in
    /// cost order, the smallest one on which the sharing-aware pass returned
    /// a term costing more than it claimed.
    ///
    /// ```text
    /// R = { Mul(Z, W) , Cos(C) }     Z = { Neg(P) }     W = Var(2)
    /// C = { Cos(D)    , Sin(P) }     P = { Sqrt(C) }    D = Var(1)
    /// ```
    ///
    /// `C` and `P` are mutually reachable, so a DFS entering `C` through
    /// `Sin(P)` opens `P` while `C` is still on the stack. The post-order DP
    /// settled `P` there, priced it at the cycle sentinel and gave it a reach
    /// set of `{P}` — and `C`, which only the chosen term's `P` reaches, went
    /// unpaid.
    fn blind_dfs_egraph() -> (EGraph, EClassId) {
        let mut egraph = EGraph::new();
        let d = egraph.add(ENode::Var(1));
        let w = egraph.add(ENode::Var(2));
        let c0 = egraph.add(ENode::apply(OpKind::Cos, &[d]));
        let p = egraph.add(ENode::apply(OpKind::Sqrt, &[c0]));
        let c1 = egraph.add(ENode::apply(OpKind::Sin, &[p]));
        let c = egraph.union(c0, c1);
        let z = egraph.add(ENode::apply(OpKind::Neg, &[p]));
        let r0 = egraph.add(ENode::apply(OpKind::Mul, &[z, w]));
        let r1 = egraph.add(ENode::apply(OpKind::Cos, &[c]));
        let root = egraph.union(r0, r1);
        egraph.rebuild();
        (egraph, root)
    }

    /// The claim/price identity on the graph a DFS order could not price —
    /// exactly where it used to fail, and the premise is asserted rather than
    /// remembered, so a fixture that stops exercising the case says so.
    #[test]
    fn the_claim_is_exact_on_the_graph_a_dfs_order_could_not_price() {
        let costs = CostModel::latency_prior();
        let (egraph, root) = blind_dfs_egraph();

        // Premise: some class of this graph has no form whose children the
        // DFS post-order settles before it.
        let mut settled = alloc::vec![false; egraph.num_classes()];
        let mut blind = 0usize;
        for &class in AndOrGraph::of(egraph.as_frozen(), root).classes() {
            let has_form = egraph.nodes(class).any(|node| match node {
                ENode::Op { children, .. } => {
                    children.iter().all(|&c| settled[egraph.find(c).index()])
                }
                _ => true,
            });
            if !has_form {
                blind += 1;
            }
            settled[class.index()] = true;
        }
        assert!(blind > 0, "premise: the DFS order is blind on this fixture");

        for shape in [LatticeShape::POINT, LatticeShape::new([1920, 1080])] {
            let dag = extract_dag_scoped(&egraph, root, &costs, shape);
            let audit = dag.report.audit.expect("a DP ran");
            assert_eq!(
                audit.claimed,
                audit.scale.of(dag.cost()),
                "at {shape:?}: claimed {} against a term costing tree {} / dag {}",
                audit.claimed,
                dag.total_cost,
                dag.dag_cost
            );
            let term = Selection::of_map(egraph.as_frozen(), root, &dag.choices)
                .expect("the settled map names the term");
            assert_eq!(
                term.price(
                    egraph.as_frozen(),
                    &Pricing {
                        costs: &costs,
                        shape
                    }
                ),
                dag.cost(),
                "the reported pair must be the price of the returned term"
            );
        }
    }

    /// The fold fixture the scope tests share: `Σ_{j<40} |sin(X) − j|`, and
    /// `sin(X)` read outside the fold as well for [`Reader::Beside`]. Returns the graph,
    /// the root, and the prices of the pieces.
    fn fold_beside_its_subterm(sin_reader: Reader) -> (EGraph, EClassId, FoldPieces) {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
        let binder = Binder::from_slot(0).expect("a live binder");
        let fold = Fold::new(Monoid::SUM, binder);
        let costs = CostModel::latency_prior();
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let j = egraph.add(ENode::Var(binder.var()));
        let sin = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let diff = egraph.add(ENode::apply(OpKind::Sub, &[sin, j]));
        let body = egraph.add(ENode::apply(OpKind::Abs, &[diff]));
        let sum = egraph.add(ENode::reduce(fold, Bound::Lit(0), Bound::Lit(40), body));
        let root = match sin_reader {
            Reader::Beside => egraph.add(ENode::apply(OpKind::Add, &[sum, sin])),
            Reader::FoldOnly => sum,
        };
        egraph.rebuild();
        let header = costs.node_op_cost(&ENode::reduce(
            fold,
            Bound::Lit(0),
            Bound::Lit(40),
            EClassId::from_index(0),
        ));
        let pieces = FoldPieces {
            header,
            body: costs.cost(OpKind::Sub) + costs.cost(OpKind::Abs),
            sin: costs.cost(OpKind::Sin),
            add: costs.cost(OpKind::Add),
        };
        (egraph, root, pieces)
    }

    /// Who reads `sin(X)`.
    enum Reader {
        FoldOnly,
        Beside,
    }

    struct FoldPieces {
        header: usize,
        body: usize,
        sin: usize,
        add: usize,
    }

    /// **A fold's work is in the DAG price.** The DAG column used to sum each
    /// node once, so a fold over 40 trips of a body cost what one trip costs
    /// and the shared arm could not see that unrolling or keeping a fold
    /// changed anything. The body is a scope paid `trips` times
    /// ([`Selection::dag_price`]), and the shared DP charges it the same way.
    #[test]
    fn a_fold_body_is_paid_per_trip_in_the_dag_price() {
        let costs = CostModel::latency_prior();
        let (egraph, root, p) = fold_beside_its_subterm(Reader::FoldOnly);
        let dag = extract_dag(&egraph, root, &costs);
        assert_eq!(dag.dag_cost, p.header + 40 * (p.sin + p.body));
        assert_eq!(dag.total_cost, dag.dag_cost, "no sharing: tree equals dag");
    }

    /// **What a fold body shares with the code around it is paid in both.**
    /// `Σ_{j<40} |sin(X) − j| + sin(X)` reads one `Sin` from inside the body
    /// and from outside: the body is a scope, so it is charged in each, as it
    /// would be if the two were separate bodies. Both arms and the final price
    /// agree, and the shared arm's claim is the price of the term it returns.
    #[test]
    fn a_subterm_read_inside_and_outside_a_fold_body_is_paid_in_each_scope() {
        let costs = CostModel::latency_prior();
        let (egraph, root, p) = fold_beside_its_subterm(Reader::Beside);
        let expected = p.add + p.header + 40 * (p.sin + p.body) + p.sin;
        for shape in [LatticeShape::POINT] {
            let (tree, shared) = extract_dag_objectives(&egraph, root, &costs, shape);
            for (label, dag) in [("tree arm", &tree), ("shared arm", &shared)] {
                assert_eq!(dag.dag_cost, expected, "{label}");
                let audit = dag.report.audit.expect("both arms run a DP");
                assert_eq!(audit.claimed, audit.scale.of(dag.cost()), "{label}");
            }
            assert_eq!(shared.report.audit.expect("a DP ran").claimed, expected);
        }
    }

    /// **An `If`'s arms are paid as their average in the DAG price**, as the tree
    /// price pays them: `If(X < 1, sin(X), cos(X))` costs the mask, the select
    /// and half of each arm's scope, rounded half up. Both arms' claim is the
    /// price of the term they return.
    #[test]
    fn an_if_pays_the_average_of_its_arm_scopes_in_the_dag_price() {
        let costs = CostModel::latency_prior();
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let one = egraph.add(ENode::constant(1.0));
        let mask = egraph.add(ENode::apply(OpKind::Lt, &[x, one]));
        let sin = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let cos = egraph.add(ENode::apply(OpKind::Cos, &[x]));
        let root = egraph.add(ENode::apply(OpKind::If, &[mask, sin, cos]));
        egraph.rebuild();
        let expected = costs.cost(OpKind::Lt)
            + costs.cost(OpKind::If)
            + (costs.cost(OpKind::Sin) + costs.cost(OpKind::Cos)).div_ceil(2);

        let (tree, shared) = extract_dag_objectives(&egraph, root, &costs, LatticeShape::POINT);
        for (label, dag) in [("tree arm", &tree), ("shared arm", &shared)] {
            assert_eq!(dag.dag_cost, expected, "{label}");
            let audit = dag.report.audit.expect("both arms run a DP");
            assert_eq!(audit.claimed, audit.scale.of(dag.cost()), "{label}");
        }
        assert_eq!(shared.report.audit.expect("a DP ran").claimed, expected);
    }

    /// What an arm shares with the mask runs unguarded and is paid in full,
    /// once: `If(sin(X) < 1, sin(X) * 2, sin(X) * 3)` shares `sin(X)` between
    /// the mask and both arms, so the arms own only their `Mul`s. Pricing the
    /// shared `Sin` per arm at half would have doubled it per nested `If`
    /// (the SDF fixture's DAG price went from under 10^6 past 9·10^6).
    #[test]
    fn what_an_if_arm_shares_with_its_mask_is_paid_in_full_once() {
        let costs = CostModel::latency_prior();
        let mut egraph = EGraph::new();
        let x = egraph.add(ENode::Var(0));
        let one = egraph.add(ENode::constant(1.0));
        let two = egraph.add(ENode::constant(2.0));
        let three = egraph.add(ENode::constant(3.0));
        let sin = egraph.add(ENode::apply(OpKind::Sin, &[x]));
        let mask = egraph.add(ENode::apply(OpKind::Lt, &[sin, one]));
        let a = egraph.add(ENode::apply(OpKind::Mul, &[sin, two]));
        let b = egraph.add(ENode::apply(OpKind::Mul, &[sin, three]));
        let root = egraph.add(ENode::apply(OpKind::If, &[mask, a, b]));
        egraph.rebuild();
        let mul = costs.cost(OpKind::Mul);
        let expected = costs.cost(OpKind::Sin)
            + costs.cost(OpKind::Lt)
            + costs.cost(OpKind::If)
            + (mul + mul).div_ceil(2);
        let dag = extract_dag_scoped(&egraph, root, &costs, LatticeShape::POINT);
        assert_eq!(dag.dag_cost, expected);
        let audit = dag.report.audit.expect("a DP ran");
        assert_eq!(audit.claimed, audit.scale.of(dag.cost()));
    }
}

#[cfg(test)]
mod demand_tests;

#[cfg(test)]
mod reach_tests;
