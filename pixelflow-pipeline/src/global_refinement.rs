//! Experiment 13 — One Shared Refinement Engine, Three Distinct Schedules.
//!
//! Architecture: define every optimization primitive ONCE and let each schedule
//! express only **which work to do**, **when to refresh context**, and **when to
//! commit**:
//! - **Frozen global** ([`run_global_refinement`]): repeat up to `P` times:
//!   `global_pass(position)`. One snapshot and gradient per pass, score all
//!   alternatives of active classes, pick at most one improving proposal per
//!   class, reconcile simultaneous cycles, verify the compound change once
//!   against the unchanged incumbent, and optionally retry halving prefixes.
//! - **Frozen sequential control** ([`run_sequential_refinement`]): repeat up to `N` times:
//!   `best_single_pass(position, k)`. Recompute the global ranking after each
//!   accepted move, inspect the first `verify_k` globally ranked candidates
//!   (before cycle filtering and including positive predicted deltas), verify
//!   each legal singleton against the same incumbent, and adopt at most one
//!   best verified improvement.
//! - **Interleaved expansion + global** ([`run_interleaved_refinement`]): repeat up to `R` times:
//!   `expand_with_budget(position)` -> `reconcile_if_changed(position)` ->
//!   `global_pass(position)`. Graph expansion does not itself adopt changes;
//!   graph commits, mandatory witness repairs, and voluntary adoptions are
//!   tracked separately, and the winning selection is materialized ONCE at the
//!   outer output boundary.
//!
//! Price semantics:
//! - Uses **synchronous per-class whole-substitution rankings**
//!   `score(c, alt) = g_c · (h_alt - h_{σ_t(c)})` in consistent raw summed-cost
//!   units `S = ε + Σ_{i ∈ active} softplus(z_i)`, where `g_c = ∂S / ∂h_c`.
//! - Never feeds whole-substitution estimates into an additive tree DP (avoiding
//!   double-counting child effects on shared diamonds).
//! - Unreachable classes retain their deterministic acyclic completion without
//!   fabricated gradient scores.

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use pixelflow_ir::arena::UniformDecl;
use pixelflow_ir::{ExprArena, ExprId, LatticeShape, Lit};
use pixelflow_search::egraph::native::{
    Declined, EClassId, EGraph, ENode, ENodeId, InsertedWitness, Optimized, Optimizer,
    RewriteTarget, RuleIdx, Saturation,
};

use crate::circuit_eval::{
    Circuit, CircuitError, CircuitEvalState, CircuitEvaluator, CircuitGrad,
    CircuitMatrixCircuitEval, CircuitNode, CircuitNodeId, CompoundRefreshMetrics, OverlayScratch,
    RefreshMode, SparseNodeOverride,
};
use crate::factor_pgo::{EMBED_DIM, NodeTag};
use crate::self_hosted_engine::SelfHostedMoveScreener;

// ============================================================================
// Errors & Named Deterministic Ordering Key
// ============================================================================

/// Explicit refusal when an e-graph or circuit carries a node that the
/// lossless circuit adapter cannot represent without changing its meaning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlobalRefinementError {
    /// Source term was declined during e-graph insertion.
    Declined(Declined),
    /// An [`ENode`] variant has no lossless [`NodeTag`] representation (e.g.
    /// `Shift`, `Reduce`, `Buffer`, `Partition`, `Extent`, `Collect`, `At`,
    /// `Pair`, or `Lift`).
    UnsupportedENode(String),
    /// Circuit-to-arena materialization failed.
    Circuit(CircuitError),
}

impl std::fmt::Display for GlobalRefinementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Declined(d) => write!(f, "e-graph insertion declined: {d:?}"),
            Self::UnsupportedENode(desc) => {
                write!(
                    f,
                    "unsupported ENode for lossless circuit conversion: {desc}"
                )
            }
            Self::Circuit(e) => write!(f, "circuit conversion error: {e}"),
        }
    }
}

impl std::error::Error for GlobalRefinementError {}

impl From<Declined> for GlobalRefinementError {
    fn from(d: Declined) -> Self {
        Self::Declined(d)
    }
}

impl From<CircuitError> for GlobalRefinementError {
    fn from(e: CircuitError) -> Self {
        Self::Circuit(e)
    }
}

/// Lossless conversion from [`ENode`] to [`NodeTag`]. Returns
/// [`GlobalRefinementError::UnsupportedENode`] for any variant that cannot be
/// represented without discarding semantic information.
pub fn try_enode_to_tag(node: &ENode) -> Result<NodeTag, GlobalRefinementError> {
    match node {
        ENode::Var(v) => Ok(NodeTag::Var(*v)),
        ENode::Param(p) => Ok(NodeTag::Param(*p)),
        ENode::Uniform(decl) => Ok(NodeTag::Uniform(*decl)),
        ENode::Const(Lit::Real(v)) => Ok(NodeTag::Const(*v)),
        ENode::Const(Lit::Int(v)) => Ok(NodeTag::Int(*v)),
        ENode::Const(Lit::Mask(b)) => Ok(NodeTag::Mask(*b)),
        ENode::Op { op, .. } => Ok(NodeTag::Op(*op)),
        ENode::Ref { key } => Ok(NodeTag::Kernel(*key)),
        other => Err(GlobalRefinementError::UnsupportedENode(format!(
            "{other:?}"
        ))),
    }
}

/// Named deterministic ordering key for an e-node `(tag, kids)`.
///
/// Compares by `(variant_discriminant, payload_bits, arity, kids)` using a
/// borrowed slice — zero heap allocations when breaking ties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeOrderKey<'a> {
    disc: u8,
    val: u64,
    kids: &'a [usize],
}

impl<'a> NodeOrderKey<'a> {
    #[inline]
    #[must_use]
    pub fn new(tag: NodeTag, kids: &'a [usize]) -> Self {
        let (disc, val) = match tag {
            NodeTag::Var(v) => (0u8, u64::from(v)),
            NodeTag::Param(p) => (1u8, u64::from(p)),
            NodeTag::Uniform(d) => (2u8, u64::from(d.default.unwrap_or(0.0).to_bits())),
            NodeTag::Const(c) => (3u8, u64::from(c.to_bits())),
            NodeTag::Int(i) => (4u8, i as u32 as u64),
            NodeTag::Mask(b) => (5u8, u64::from(b)),
            NodeTag::Op(op) => (6u8, op as u64),
            NodeTag::Kernel(k) => {
                let mut h = DefaultHasher::new();
                k.hash(&mut h);
                (7u8, h.finish())
            }
        };
        Self { disc, val, kids }
    }
}

impl Ord for NodeOrderKey<'_> {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.disc
            .cmp(&other.disc)
            .then_with(|| self.val.cmp(&other.val))
            .then_with(|| self.kids.len().cmp(&other.kids.len()))
            .then_with(|| self.kids.cmp(other.kids))
    }
}

impl PartialOrd for NodeOrderKey<'_> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

// ============================================================================
// Compact Canonical E-Graph View & Exact Preserved Witness
// ============================================================================

/// The production result and the exact saturation that produced it. Both the
/// native baseline and the refinement warm start must use this same selection.
pub struct ProductionBaseline {
    pub graph: EGraph,
    pub witness: InsertedWitness,
    pub selected: Optimized,
    /// The selected expression, in caller slots, before derivative lowering.
    /// The native compiler legalizes derivatives on the way to emission.
    pub arena: ExprArena,
    pub root: ExprId,
    /// Graph setup, insertion and saturation.
    pub saturation: Duration,
    /// Lattice-priced extraction and materialization, once.
    pub extraction: Duration,
}

impl ProductionBaseline {
    /// The active backend's production optimizer, including the runtime rules,
    /// lattice frequencies, operation prices and target search decisions.
    #[must_use]
    pub fn optimizer(shape: LatticeShape) -> Optimizer {
        pixelflow_search::runtime::runtime_optimizer(shape)
            .model(pixelflow_codegen::platform_search_model())
    }

    /// Split [`Optimizer::run`] at its timing boundary, keeping the lattice
    /// and production objective for the entire run.
    pub fn measure(source: pixelflow_ir::Term<'_>, shape: LatticeShape) -> Result<Self, Declined> {
        Self::measure_with_search(source, shape, pixelflow_codegen::platform_search_model())
    }

    /// Observe production runtime optimization with the caller's policy,
    /// retaining the intermediate saturated e-graph, insertion witness,
    /// selection, caller-slot arena, and phase timings without duplicating the
    /// optimization pipeline.
    ///
    /// # Errors
    /// Returns the admission error for terms outside the flat runtime vocabulary.
    pub fn measure_with_search(
        source: pixelflow_ir::Term<'_>,
        shape: LatticeShape,
        model: &pixelflow_search::egraph::decision::SearchModel,
    ) -> Result<Self, Declined> {
        let obs = pixelflow_search::runtime::observe_runtime_with_search(source, shape, model)?;
        Ok(Self {
            graph: obs.graph,
            witness: obs.witness,
            selected: obs.selected,
            arena: obs.arena,
            root: obs.root,
            saturation: obs.saturation,
            extraction: obs.extraction,
        })
    }
}

/// Compact canonical view of an [`EGraph`] rooted at `root`:
/// canonical classes are indexed `0..num_classes`, directly aligned with stable
/// `CircuitNodeId(0..num_classes)` so compound diffs preserve node identity.
pub struct CompactGraphView {
    pub orig_class: Vec<EClassId>,
    pub class_remap: Vec<usize>,
    pub root_cid: usize,
    /// For each compact class `cid`, its e-nodes as `(NodeTag, child_cids)`.
    pub class_nodes: Vec<Vec<(NodeTag, Vec<usize>)>>,
    /// Parallel stable `ENodeId` per e-node in `class_nodes[cid]` (empty only
    /// for synthetic test fixtures constructed without an `EGraph`).
    pub class_tags: Vec<Vec<ENodeId>>,
    /// Parallel canonical `ENode` per e-node in `class_nodes[cid]` for exact
    /// structural identity resolution across e-graph unions.
    pub class_enodes: Vec<Vec<ENode>>,
    /// Preserved uniform declarations for lossless `to_arena()`.
    pub uniforms: Vec<UniformDecl>,
}

impl CompactGraphView {
    /// Build a compact canonical view of all classes reachable from `root`
    /// through ANY e-node in `egraph`, failing explicitly if any reachable
    /// e-node lacks a lossless [`NodeTag`] conversion.
    pub fn try_from_egraph(
        egraph: &EGraph,
        root: EClassId,
        uniforms: Vec<UniformDecl>,
    ) -> Result<Self, GlobalRefinementError> {
        let total_ids = egraph.num_classes();
        let mut class_remap = vec![usize::MAX; total_ids];
        let mut orig_class = Vec::new();
        let mut stack = vec![egraph.find(root)];

        while let Some(c) = stack.pop() {
            let canon = egraph.find(c);
            if class_remap[canon.index()] != usize::MAX {
                continue;
            }
            let cid = orig_class.len();
            class_remap[canon.index()] = cid;
            orig_class.push(canon);
            for node in egraph.nodes(canon) {
                for ch in node.children() {
                    let cc = egraph.find(ch);
                    if class_remap[cc.index()] == usize::MAX {
                        stack.push(cc);
                    }
                }
            }
        }

        let root_cid = class_remap[egraph.find(root).index()];
        let mut class_nodes = Vec::with_capacity(orig_class.len());
        let mut class_tags = Vec::with_capacity(orig_class.len());
        let mut class_enodes = Vec::with_capacity(orig_class.len());
        for &canon in &orig_class {
            let mut nodes = Vec::new();
            let mut tags = Vec::new();
            let mut enodes = Vec::new();
            for (node, enode_id) in egraph.nodes(canon).zip(egraph.tags(canon)) {
                let tag = try_enode_to_tag(node)?;
                let kids: Vec<usize> = node
                    .children()
                    .into_iter()
                    .map(|ch| class_remap[egraph.find(ch).index()])
                    .collect();
                nodes.push((tag, kids));
                tags.push(enode_id);
                enodes.push(egraph.canonical_node(*node));
            }
            class_nodes.push(nodes);
            class_tags.push(tags);
            class_enodes.push(enodes);
        }

        Ok(Self {
            orig_class,
            class_remap,
            root_cid,
            class_nodes,
            class_tags,
            class_enodes,
            uniforms,
        })
    }

    /// Convenience wrapper over [`CompactGraphView::try_from_egraph`] for callers
    /// that already verified the e-graph contains only supported nodes.
    #[must_use]
    pub fn from_egraph(egraph: &EGraph, root: EClassId, uniforms: Vec<UniformDecl>) -> Self {
        Self::try_from_egraph(egraph, root, uniforms)
            .expect("CompactGraphView::from_egraph encountered an unsupported ENode")
    }

    #[inline]
    #[must_use]
    pub fn num_classes(&self) -> usize {
        self.orig_class.len()
    }

    #[inline]
    #[must_use]
    pub fn node_order_key(&self, cid: usize, nidx: usize) -> NodeOrderKey<'_> {
        let (tag, ref kids) = self.class_nodes[cid][nidx];
        NodeOrderKey::new(tag, kids)
    }

    /// Compute a **deterministic acyclic completion** `sigma[cid]` for every
    /// canonical class `0..num_classes` using pure bottom-up minimum-depth
    /// peeling (zero `LatencyPrior` bias; ties broken by [`NodeOrderKey`]).
    #[must_use]
    pub fn deterministic_acyclic_completion(&self) -> Vec<usize> {
        let c_len = self.num_classes();
        let mut depth = vec![usize::MAX; c_len];
        let mut choice = vec![0usize; c_len];

        loop {
            let mut changed = false;
            for cid in 0..c_len {
                let mut best_d = depth[cid];
                let mut best_idx = choice[cid];

                for (nidx, (tag, kids)) in self.class_nodes[cid].iter().enumerate() {
                    let mut max_ch = 0usize;
                    let mut ok = true;
                    for &ch in kids {
                        if depth[ch] == usize::MAX {
                            ok = false;
                            break;
                        }
                        max_ch = max_ch.max(depth[ch]);
                    }
                    if !ok {
                        continue;
                    }
                    let d = if kids.is_empty() { 0 } else { max_ch + 1 };
                    let better = if d < best_d {
                        true
                    } else if d == best_d && best_d != usize::MAX {
                        let key = NodeOrderKey::new(*tag, kids);
                        let prev_key = self.node_order_key(cid, best_idx);
                        key < prev_key
                    } else {
                        false
                    };
                    if better {
                        best_d = d;
                        best_idx = nidx;
                        changed = true;
                    }
                }
                depth[cid] = best_d;
                choice[cid] = best_idx;
            }
            if !changed {
                break;
            }
        }
        if let Some(cid) = depth.iter().position(|&d| d == usize::MAX) {
            panic!("class {cid} has no acyclic completion");
        }
        choice
    }

    /// Resolve an exact preserved witness (`(orig_class, orig_tag, orig_enode)`
    /// entries captured at insertion or carried across e-graph union
    /// reconciliation) against `egraph` and `self`.
    ///
    /// Never guesses from `(tag, arity)` heuristics:
    /// 1. Canonicalizes `orig_class -> canon = egraph.find(orig_class)`.
    /// 2. Matches exact stable `ENodeId` first; if retired by hash-consed
    ///    deduplication during a union, matches the exact canonicalized `ENode`.
    /// 3. If two preserved witness entries merge into the SAME canonical class
    ///    with conflicting implementations, selects deterministically by
    ///    [`NodeOrderKey`] and counts a mandatory repair.
    /// 4. Repairs any union-induced cycles back to `completion` and counts
    ///    those repairs too.
    #[must_use]
    pub fn resolve_preserved_witness(
        &self,
        entries: &[(EClassId, ENodeId, ENode)],
        egraph: &EGraph,
        completion: &[usize],
    ) -> (Vec<usize>, usize) {
        let mut sigma = completion.to_vec();
        let mut assigned: Vec<Option<usize>> = vec![None; self.num_classes()];
        let mut repairs = 0usize;

        for &(orig_class, orig_tag, orig_enode) in entries {
            let canon = egraph.find(orig_class);
            if canon.index() >= self.class_remap.len() {
                continue;
            }
            let cid = self.class_remap[canon.index()];
            if cid == usize::MAX {
                continue;
            }

            let mut matched = self.class_tags[cid].iter().position(|&t| t == orig_tag);
            if matched.is_none() {
                let canon_enode = egraph.canonical_node(orig_enode);
                matched = self.class_enodes[cid]
                    .iter()
                    .position(|n| *n == canon_enode);
            }

            let Some(nidx) = matched else {
                repairs += 1;
                continue;
            };

            match assigned[cid] {
                None => {
                    assigned[cid] = Some(nidx);
                    sigma[cid] = nidx;
                }
                Some(prev) if prev == nidx => {}
                Some(prev) => {
                    if self.node_order_key(cid, nidx) < self.node_order_key(cid, prev) {
                        assigned[cid] = Some(nidx);
                        sigma[cid] = nidx;
                    }
                    repairs += 1;
                }
            }
        }

        let mut scratch = CycleScratch::new(self.num_classes());
        repairs += self.repair_cycles_with_scratch(&mut sigma, completion, &[], &mut scratch);
        (sigma, repairs)
    }

    /// Resolve the programmer's original [`InsertedWitness`] against `egraph`.
    #[must_use]
    pub fn witness_from_inserted(
        &self,
        witness: &InsertedWitness,
        egraph: &EGraph,
        completion: &[usize],
    ) -> (Vec<usize>, usize) {
        self.resolve_preserved_witness(&witness.entries, egraph, completion)
    }

    /// Extract exact preserved `(EClassId, ENodeId, ENode)` witness entries for
    /// all reachable active classes under `sigma`.
    #[must_use]
    pub fn active_witness_entries(&self, sigma: &[usize]) -> Vec<(EClassId, ENodeId, ENode)> {
        let mut visited = vec![false; self.num_classes()];
        let mut out = Vec::new();
        fn dfs(
            view: &CompactGraphView,
            sigma: &[usize],
            cid: usize,
            visited: &mut [bool],
            out: &mut Vec<(EClassId, ENodeId, ENode)>,
        ) {
            if visited[cid] {
                return;
            }
            visited[cid] = true;
            let nidx = sigma[cid];
            for &ch in &view.class_nodes[cid][nidx].1 {
                dfs(view, sigma, ch, visited, out);
            }
            out.push((
                view.orig_class[cid],
                view.class_tags[cid][nidx],
                view.class_enodes[cid][nidx],
            ));
        }
        dfs(self, sigma, self.root_cid, &mut visited, &mut out);
        out
    }

    /// Project the actual production DAG into this view. Inactive classes
    /// keep their deterministic completion. A selected node is never repaired
    /// or replaced by an arbitrary completion.
    ///
    /// # Panics
    ///
    /// If the selection lacks this root or a selected node is missing.
    #[must_use]
    pub fn sigma_from_optimized(&self, selected: &Optimized, completion: &[usize]) -> Vec<usize> {
        assert_eq!(completion.len(), self.num_classes());
        let mut sigma = completion.to_vec();
        let mut root = None;
        for (class, node) in selected.selected_nodes() {
            let cid = self.class_remap[class.index()];
            assert_ne!(cid, usize::MAX, "production class absent from view");
            sigma[cid] = self.class_tags[cid]
                .iter()
                .position(|&tag| tag == node)
                .expect("production node absent from class");
            root = Some(cid);
        }
        assert_eq!(root, Some(self.root_cid), "wrong production root");
        sigma
    }

    /// Build the concrete [`Circuit`] for selection `sigma` using stable
    /// class-indexed `CircuitNodeId(0..num_classes)`.
    #[must_use]
    pub fn circuit_for_sigma(&self, sigma: &[usize]) -> Circuit {
        let nodes = (0..self.num_classes())
            .map(|cid| {
                let (tag, ref kids) = self.class_nodes[cid][sigma[cid]];
                CircuitNode {
                    tag,
                    children: kids.iter().map(|&k| CircuitNodeId(k)).collect(),
                }
            })
            .collect();
        Circuit {
            nodes,
            root: CircuitNodeId(self.root_cid),
            uniforms: self.uniforms.clone(),
        }
    }

    /// All alternatives, including dormant ones, need acyclic embeddings.
    /// For edits to an acyclic incumbent every new cycle must cross an edited
    /// class. A simultaneous change higher up can hide that class from the root.
    /// Without a complete edit list, check the entire selection.
    fn find_cycle_classes_with_scratch(
        &self,
        sigma: &[usize],
        edits: &[(usize, f32)],
        scratch: &mut CycleScratch,
    ) -> bool {
        let c_len = self.num_classes();
        scratch.reset(c_len);

        fn dfs(view: &CompactGraphView, sigma: &[usize], u: usize, scratch: &mut CycleScratch) {
            scratch.color[u] = 1;
            scratch.path.push(u);
            for &v in &view.class_nodes[u][sigma[u]].1 {
                if scratch.color[v] == 1 {
                    let pos = scratch
                        .path
                        .iter()
                        .position(|&x| x == v)
                        .expect("visiting class missing from DFS path");
                    for &c in &scratch.path[pos..] {
                        if !scratch.in_cycle[c] {
                            scratch.in_cycle[c] = true;
                            scratch.cycle_nodes.push(c);
                        }
                    }
                } else if scratch.color[v] == 0 {
                    dfs(view, sigma, v, scratch);
                }
            }
            scratch.path.pop();
            scratch.color[u] = 2;
        }

        let mut visit = |cid: usize| {
            if scratch.color[cid] == 0 {
                dfs(self, sigma, cid, scratch);
            }
        };
        if edits.is_empty() {
            (0..c_len).for_each(visit);
        } else {
            for &(cid, _) in edits {
                visit(cid);
            }
        }
        !scratch.cycle_nodes.is_empty()
    }

    /// Deterministically repair any cycles in `sigma` by reverting conflicting
    /// changed classes back to `fallback`, preferring to revert the least
    /// favorable `scores_for_changed` first (tie-broken by `cid`).
    fn repair_cycles_with_scratch(
        &self,
        sigma: &mut [usize],
        fallback: &[usize],
        scores_for_changed: &[(usize, f32)],
        scratch: &mut CycleScratch,
    ) -> usize {
        let c_len = self.num_classes();
        scratch.load_scores(c_len, scores_for_changed);
        let mut repairs = 0usize;
        loop {
            if !self.find_cycle_classes_with_scratch(sigma, scores_for_changed, scratch) {
                break;
            }
            let victim = scratch
                .cycle_nodes
                .iter()
                .copied()
                .filter(|&c| sigma[c] != fallback[c])
                .max_by(|&a, &b| {
                    let sa = scratch.changed_scores[a];
                    let sb = scratch.changed_scores[b];
                    sa.total_cmp(&sb).then_with(|| a.cmp(&b))
                })
                .expect("cannot repair a cycle carried by the incumbent selection");
            sigma[victim] = fallback[victim];
            repairs += 1;
        }
        scratch.clear_scores(scores_for_changed);
        repairs
    }

    /// Public helper for direct unit tests exercising cycle repair.
    pub fn repair_cycles_to_fallback(
        &self,
        sigma: &mut [usize],
        fallback: &[usize],
        scores_for_changed: &[(usize, f32)],
    ) -> usize {
        let mut scratch = CycleScratch::new(self.num_classes());
        let mut edits = scores_for_changed.to_vec();
        for (cid, (&new, &old)) in sigma.iter().zip(fallback).enumerate() {
            if new != old && !edits.iter().any(|&(c, _)| c == cid) {
                edits.push((cid, 0.0));
            }
        }
        self.repair_cycles_with_scratch(sigma, fallback, &edits, &mut scratch)
    }

    /// Build a [`crate::bitsliced_extract::BitSlicedEGraph`] with **1-to-1**
    /// class and local-node index alignment against `self` (`cid` === `cid`,
    /// `class_nodes[cid].start + nidx` === `(cid, nidx)`), so self-hosted
    /// bit-matrix and tropical engines operate directly on [`CompactGraphView`]
    /// indices with zero remapping.
    #[must_use]
    pub fn to_bitsliced_topology(&self) -> crate::bitsliced_extract::BitSlicedEGraph {
        let c_len = self.num_classes();
        let mut class_nodes = Vec::with_capacity(c_len);
        let mut node_class = Vec::new();
        let mut node_children = Vec::new();
        let mut children_buf = Vec::new();
        let mut node_op_cost = Vec::new();
        let mut parents_sets: Vec<Vec<usize>> = vec![Vec::new(); c_len];

        for (cid, nodes) in self.class_nodes.iter().enumerate() {
            let start = node_class.len();
            for (_tag, kids) in nodes {
                let cstart = children_buf.len();
                for &ch in kids {
                    children_buf.push(ch);
                    if !parents_sets[ch].contains(&cid) {
                        parents_sets[ch].push(cid);
                    }
                }
                let cend = children_buf.len();
                node_class.push(cid);
                node_children.push(cstart..cend);
                node_op_cost.push(1);
            }
            let end = node_class.len();
            class_nodes.push(start..end);
        }

        let mut class_parents = Vec::with_capacity(c_len);
        let mut parents_buf = Vec::new();
        for plist in parents_sets {
            let start = parents_buf.len();
            parents_buf.extend(plist);
            let end = parents_buf.len();
            class_parents.push(start..end);
        }

        crate::bitsliced_extract::BitSlicedEGraph {
            orig_class: self.orig_class.clone(),
            class_remap: self.class_remap.clone(),
            root_cid: self.root_cid,
            class_nodes,
            node_class,
            node_children,
            children_buf,
            class_parents,
            parents_buf,
            node_op_cost,
        }
    }

    /// Compute forward embeddings `h_all[0..C]` for all canonical classes:
    /// active classes copied directly from `state.h_fwd`; inactive classes
    /// filled via memoized DFS along `sigma` (their deterministic acyclic
    /// completion).
    #[must_use]
    pub fn all_class_fwd_embeddings(
        &self,
        ce: &CircuitMatrixCircuitEval<'_>,
        state: &CircuitEvalState,
        sigma: &[usize],
    ) -> Vec<[f32; EMBED_DIM]> {
        let c_len = self.num_classes();
        let mut ready = vec![false; c_len];
        for &id in &state.active {
            ready[id.0] = true;
        }
        let mut fill = EmbeddingFill {
            view: self,
            ce,
            sigma,
            in_stack: vec![false; c_len],
            ready,
            h: state.h_fwd.clone(),
            kbuf: Vec::with_capacity(4),
        };
        for cid in 0..c_len {
            fill.visit(cid);
        }
        fill.h
    }
}

/// Post-order evaluation of the classes the incumbent leaves inactive.
struct EmbeddingFill<'a> {
    view: &'a CompactGraphView,
    ce: &'a CircuitMatrixCircuitEval<'a>,
    sigma: &'a [usize],
    ready: Vec<bool>,
    in_stack: Vec<bool>,
    h: Vec<[f32; EMBED_DIM]>,
    kbuf: Vec<[f32; EMBED_DIM]>,
}

impl EmbeddingFill<'_> {
    fn visit(&mut self, cid: usize) {
        if self.ready[cid] {
            return;
        }
        assert!(
            !self.in_stack[cid],
            "cycle in dormant selection at class {cid}"
        );
        self.in_stack[cid] = true;
        let view = self.view;
        let (tag, ref kids) = view.class_nodes[cid][self.sigma[cid]];
        for &ch in kids {
            self.visit(ch);
        }
        self.kbuf.clear();
        self.kbuf.extend(kids.iter().map(|&ch| self.h[ch]));
        self.h[cid] = self.ce.eval_node_fwd_embedding(tag, &self.kbuf);
        self.in_stack[cid] = false;
        self.ready[cid] = true;
    }
}

/// Reusable scratch buffers for cycle detection and repair (zero per-trial heap
/// allocations or `HashMap`s).
struct CycleScratch {
    color: Vec<u8>,
    in_cycle: Vec<bool>,
    path: Vec<usize>,
    cycle_nodes: Vec<usize>,
    changed_scores: Vec<f32>,
}

impl CycleScratch {
    fn new(c_len: usize) -> Self {
        Self {
            color: vec![0; c_len],
            in_cycle: vec![false; c_len],
            path: Vec::with_capacity(64),
            cycle_nodes: Vec::with_capacity(32),
            changed_scores: vec![0.0; c_len],
        }
    }

    fn ensure_len(&mut self, c_len: usize) {
        if self.color.len() < c_len {
            self.color.resize(c_len, 0);
            self.in_cycle.resize(c_len, false);
            self.changed_scores.resize(c_len, 0.0);
        }
    }

    fn reset(&mut self, c_len: usize) {
        self.ensure_len(c_len);
        self.color[..c_len].fill(0);
        for &c in &self.cycle_nodes {
            if c < self.in_cycle.len() {
                self.in_cycle[c] = false;
            }
        }
        self.path.clear();
        self.cycle_nodes.clear();
    }

    fn load_scores(&mut self, c_len: usize, scores: &[(usize, f32)]) {
        self.ensure_len(c_len);
        for &(cid, sc) in scores {
            self.changed_scores[cid] = sc;
        }
    }

    fn clear_scores(&mut self, scores: &[(usize, f32)]) {
        for &(cid, _) in scores {
            self.changed_scores[cid] = 0.0;
        }
    }
}

// ============================================================================
// Configuration, Telemetry & Results
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    MaxPasses,
    NoChange,
    RepeatedSelection,
    RejectedBatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreeningPolicy {
    /// True first-order raw-cost gradient dot product `g_c · (h_alt - h_cur)`.
    Gradient,
    /// Control: permute already-computed scores across candidates using `seed`.
    Shuffled(u64),
}

/// Backend for batched dot-product screening `g · (h_alt - h_cur)` in raw
/// summed-cost units. Shared across all three schedules.
pub enum ScreeningBackend<'a> {
    /// Reference scalar dot-product loop.
    Scalar,
    /// Self-hosted PixelFlow JIT batched move screener.
    SelfHosted(&'a mut SelfHostedMoveScreener),
}

impl<'a> From<Option<&'a mut SelfHostedMoveScreener>> for ScreeningBackend<'a> {
    fn from(opt: Option<&'a mut SelfHostedMoveScreener>) -> Self {
        match opt {
            Some(scr) => Self::SelfHosted(scr),
            None => Self::Scalar,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GlobalRefinementConfig {
    pub max_passes: usize,
    pub refresh_mode: RefreshMode,
    pub screening: ScreeningPolicy,
    /// When the full synchronous batch fails exact verification, repeatedly
    /// halve the ranked proposal prefix (`total / 2`, `total / 4`, ..., `1`)
    /// until a prefix improves exact cost or `half == 0`.
    pub split_rejected_batch: bool,
    /// Tolerance for accepting a verified raw summed cost decrease (`S_new < S_old - tol`).
    pub accept_tol: f64,
}

impl Default for GlobalRefinementConfig {
    fn default() -> Self {
        Self {
            max_passes: 3,
            refresh_mode: RefreshMode::Incremental,
            screening: ScreeningPolicy::Gradient,
            split_rejected_batch: false,
            accept_tol: 1e-6,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SequentialConfig {
    /// Number of top globally ranked candidates inspected per step (selected
    /// before cycle filtering and including positive predicted deltas).
    pub verify_k: usize,
    pub max_steps: usize,
    pub refresh_mode: RefreshMode,
    pub screening: ScreeningPolicy,
    pub accept_tol: f64,
}

impl Default for SequentialConfig {
    fn default() -> Self {
        Self {
            verify_k: 8,
            max_steps: 16,
            refresh_mode: RefreshMode::Incremental,
            screening: ScreeningPolicy::Gradient,
            accept_tol: 1e-6,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct InterleavedConfig {
    pub max_rounds: usize,
    pub commit_per_round: usize,
    pub max_commits: usize,
    pub refresh_mode: RefreshMode,
    pub screening: ScreeningPolicy,
    pub split_rejected_batch: bool,
    pub accept_tol: f64,
}

impl Default for InterleavedConfig {
    fn default() -> Self {
        Self {
            max_rounds: 6,
            commit_per_round: 30,
            max_commits: 180,
            refresh_mode: RefreshMode::Incremental,
            screening: ScreeningPolicy::Gradient,
            split_rejected_batch: true,
            accept_tol: 1e-6,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PassRecord {
    pub pass_idx: usize,
    pub cost_before: f64,
    pub cost_after: f64,
    pub proposals: usize,
    pub simultaneous_changes: usize,
    pub repairs: usize,
    pub accepted: bool,
    pub active_count: usize,
    pub entrants: usize,
    pub departures: usize,
    pub fwd_dirty: usize,
    pub bwd_dirty: usize,
    pub dirty_union: usize,
    pub pass_us: f64,
}

/// Honest function-level instrumentation counters incremented inside the
/// operations that actually perform the work.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunCounters {
    pub dp_runs: usize,
    pub full_circuit_builds: usize,
    pub overlay_trials: usize,
    pub winner_re_evals: usize,
    pub eval_inits: usize,
    pub gradients: usize,
    pub verified_trials: usize,
    pub incremental_refreshes: usize,
    pub full_refreshes: usize,
    pub screener_calls: usize,
    pub screener_lanes: usize,
    pub screener_fallbacks: usize,
    pub commits: usize,
    pub accepted_changes: usize,
    pub cycle_repairs: usize,
    pub witness_repairs: usize,
    pub reconciliations: usize,
    pub reconciliation_rebuilds: usize,
    pub materializations: usize,
    // Interleaved expansion diagnostics
    pub rewrites_matched: usize,
    pub rewrites_screened: usize,
    pub rewrites_duplicate_quota: usize,
    pub rewrites_failed_apply: usize,
    pub rewrites_committed: usize,
}

#[derive(Clone, Debug)]
pub struct RefinementResult {
    pub sigma: Vec<usize>,
    pub state: CircuitEvalState,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub passes: Vec<PassRecord>,
    pub stop_reason: StopReason,
    pub counters: RunCounters,
    // Direct aliases kept for existing callers & benchmark formatting
    pub dp_runs: usize,
    pub circuit_rebuilds: usize,
    pub fwd_sweeps: usize,
    pub gradients: usize,
    pub batch_evals: usize,
    pub screener_calls: usize,
    pub screener_lanes: usize,
    pub screener_fallbacks: usize,
    pub commits: usize,
    pub materializations: usize,
    pub total_us: f64,
}

impl RefinementResult {
    /// Fallible, lossless single-shot materialization at the outer output boundary.
    pub fn try_materialize_once(&mut self) -> Result<(ExprArena, ExprId), GlobalRefinementError> {
        let out = self.state.circuit.try_to_arena()?;
        self.counters.materializations += 1;
        self.materializations = self.counters.materializations;
        Ok(out)
    }

    /// Materialize the winning program ONCE (`materializations` becomes `1`).
    pub fn materialize_once(&mut self) -> (ExprArena, ExprId) {
        self.try_materialize_once()
            .expect("RefinementResult::materialize_once encountered unsupported node")
    }
}

/// Structured output of [`run_interleaved_refinement`], separating graph
/// expansion commits, forced witness repairs, and voluntary adoptions, and
/// keeping materialization strictly at the outer output boundary.
#[derive(Clone, Debug)]
pub struct InterleavedRunResult {
    pub final_circuit: Circuit,
    pub final_classes: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub passes: Vec<PassRecord>,
    pub counters: RunCounters,
    pub total_us: f64,
}

impl InterleavedRunResult {
    /// Materialize the retained selection ONCE at the outer output boundary.
    pub fn try_materialize_once(&mut self) -> Result<(ExprArena, ExprId), GlobalRefinementError> {
        let out = self.final_circuit.try_to_arena()?;
        self.counters.materializations += 1;
        Ok(out)
    }
}

// ============================================================================
// One Owner for the Incumbent + 7 Factored Shared Responsibilities
// ============================================================================

/// Borrows a frozen [`CompactGraphView`] without cloning, or owns an updated
/// view across interleaved expansion rounds.
enum GraphViewRef<'a> {
    Borrowed(&'a CompactGraphView),
    Owned(CompactGraphView),
}

impl GraphViewRef<'_> {
    #[inline]
    fn as_ref(&self) -> &CompactGraphView {
        match self {
            Self::Borrowed(v) => v,
            Self::Owned(v) => v,
        }
    }
}

/// The means of one pass: what verifies a trial, what screens a batch, and
/// which pass it is (which salts a shuffled screen).
pub(crate) struct Pass<'a, 's> {
    pub ce: &'a CircuitMatrixCircuitEval<'a>,
    pub backend: &'a mut ScreeningBackend<'s>,
    pub index: usize,
}

/// What one pass did to the incumbent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassOutcome {
    Adopted,
    Stopped(StopReason),
}

/// The passes so far, and the selections they may not return to.
pub(crate) struct PassHistory {
    visited: HashSet<Vec<usize>>,
    pub passes: Vec<PassRecord>,
}

impl PassHistory {
    pub(crate) fn from(sigma: &[usize]) -> Self {
        Self {
            visited: HashSet::from([sigma.to_vec()]),
            passes: Vec::new(),
        }
    }
}

/// A graph being grown, with the rewrites already spent on it.
struct Expansion {
    graph: Saturation,
    /// Rewrites attempted, successful or not.
    applied: HashSet<(RuleIdx, ENodeId)>,
    /// Rewrites that changed the graph.
    commits: usize,
}

/// Snapshot-cached scoring context (Responsibility 1: Prepare context).
struct PreparedContext {
    generation: u64,
    grad: CircuitGrad,
    h_all: Vec<[f32; EMBED_DIM]>,
}

/// Shared scoring input batch lowered from either existing alternatives or
/// prospective `PredictedRewrite`s (Responsibilities 2 & 3).
struct ScoringBatch {
    g_vecs: Vec<[f32; EMBED_DIM]>,
    h_alt_vecs: Vec<[f32; EMBED_DIM]>,
    h_cur_vecs: Vec<[f32; EMBED_DIM]>,
}

impl ScoringBatch {
    fn new() -> Self {
        Self {
            g_vecs: Vec::new(),
            h_alt_vecs: Vec::new(),
            h_cur_vecs: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.g_vecs.clear();
        self.h_alt_vecs.clear();
        self.h_cur_vecs.clear();
    }

    #[inline]
    fn len(&self) -> usize {
        self.g_vecs.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.g_vecs.is_empty()
    }

    #[inline]
    fn push(&mut self, g: [f32; EMBED_DIM], h_alt: [f32; EMBED_DIM], h_cur: [f32; EMBED_DIM]) {
        self.g_vecs.push(g);
        self.h_alt_vecs.push(h_alt);
        self.h_cur_vecs.push(h_cur);
    }
}

/// Reusable per-run scratch storage owned by [`IncumbentPosition`].
struct RunScratch {
    child_buf: Vec<[f32; EMBED_DIM]>,
    batch: ScoringBatch,
    existing_meta: Vec<(usize, usize)>,
    best_per_class: Vec<Option<(usize, f32)>>,
    active_cids: Vec<usize>,
    prop_sigma: Vec<usize>,
    override_kids: Vec<CircuitNodeId>,
    overlay: OverlayScratch,
    overlay_ticket: u64,
    cycle: CycleScratch,
}

impl RunScratch {
    fn new(c_len: usize) -> Self {
        Self {
            child_buf: Vec::with_capacity(4),
            batch: ScoringBatch::new(),
            existing_meta: Vec::new(),
            best_per_class: vec![None; c_len],
            active_cids: Vec::new(),
            prop_sigma: vec![0; c_len],
            override_kids: Vec::with_capacity(64),
            overlay: OverlayScratch::with_capacity(c_len),
            overlay_ticket: 0,
            cycle: CycleScratch::new(c_len),
        }
    }

    fn resize_for_classes(&mut self, c_len: usize) {
        if self.best_per_class.len() < c_len {
            self.best_per_class.resize(c_len, None);
        }
        if self.prop_sigma.len() < c_len {
            self.prop_sigma.resize(c_len, 0);
        }
        self.overlay.ensure_len(c_len);
        self.cycle.ensure_len(c_len);
    }
}

/// Sparse replacement trial against a specific snapshot (Responsibility 4).
struct Trial {
    /// `(cid, alt_nidx, screen_score)` replacements.
    replacements: Vec<(usize, usize, f32)>,
}

/// How [`IncumbentPosition::verify_trial`] handles cycles in a trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CyclePolicy {
    /// Reject any cyclic trial (`None`) — used by sequential singleton checks.
    Reject,
    /// Deterministically revert conflicting changed classes to incumbent
    /// selection (worst score first, tie-broken by `cid`) — used by global
    /// simultaneous batches.
    RepairToIncumbent,
}

enum VerifiedPayload {
    /// Incremental overlay verified into `scratch.overlay` at `ticket`.
    /// If later trials overwrote `scratch.overlay`, `commit_trial` re-evaluates
    /// this sparse winner once and charges `counters.winner_re_evals` explicitly.
    Overlay { ticket: u64 },
    /// Full-refresh control built a fresh `CircuitEvalState`.
    Full(Box<CircuitEvalState>),
}

/// Verified candidate trial ready to commit or discard without touching the
/// incumbent (Responsibility 5).
struct VerifiedTrial {
    /// Surviving `(cid, alt_idx)` replacements after legality/cycle repair.
    changes: Vec<(usize, usize)>,
    metrics: CompoundRefreshMetrics,
    repairs: usize,
    cost_after: f64,
    payload: VerifiedPayload,
}

/// Metadata for a prospective rewrite candidate lowered into [`ScoringBatch`].
struct ProspectiveRewriteMeta {
    target: RewriteTarget,
    minted_nodes: usize,
    class_cid: usize,
}

/// Screened prospective rewrite candidate with pure structural circuit signals
/// (zero rule names, zero `RewriteAction` inspection) shared with Exp 18.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProspectiveCandidate {
    pub(crate) target: RewriteTarget,
    pub(crate) minted_nodes: usize,
    pub(crate) g: [f32; EMBED_DIM],
    pub(crate) h_alt: [f32; EMBED_DIM],
    pub(crate) h_cur: [f32; EMBED_DIM],
    pub(crate) dot: f32,
}

/// Deterministic frontier statistics accompanying a batch of prospective rewrites.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrontierSnapshot {
    pub(crate) active_classes: usize,
    pub(crate) total_nodes: usize,
    pub(crate) matched_rewrites: usize,
    pub(crate) raw_cost: f32,
}

/// Single owner of the incumbent selection, reachable circuit, cached evaluator
/// state, snapshot context, scratch buffers, and function-level counters for
/// the lifetime of a refinement run.
pub(crate) struct IncumbentPosition<'a> {
    view: GraphViewRef<'a>,
    sigma: Vec<usize>,
    state: CircuitEvalState,
    initial_cost: f64,
    snapshot_gen: u64,
    cached_context: Option<PreparedContext>,
    scratch: RunScratch,
    counters: RunCounters,
    /// Optional preserved exact witness entries carried across interleaved
    /// e-graph unions (empty on frozen runs).
    preserved_witness: Vec<(EClassId, ENodeId, ENode)>,
}

impl<'a> IncumbentPosition<'a> {
    /// Initialize once on a borrowed frozen [`CompactGraphView`].
    fn new_frozen(
        view: &'a CompactGraphView,
        initial_sigma: Vec<usize>,
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> Self {
        let mut counters = RunCounters::default();
        let mut scratch = RunScratch::new(view.num_classes());
        assert!(
            !view.find_cycle_classes_with_scratch(&initial_sigma, &[], &mut scratch.cycle),
            "cyclic initial selection"
        );
        let init_circuit = view.circuit_for_sigma(&initial_sigma);
        counters.full_circuit_builds += 1;
        let state = ce.init(&init_circuit);
        counters.eval_inits += 1;
        counters.full_refreshes += 1;
        let initial_cost = CircuitMatrixCircuitEval::raw_sum_cost(&state);
        Self {
            view: GraphViewRef::Borrowed(view),
            sigma: initial_sigma,
            state,
            initial_cost,
            snapshot_gen: 1,
            cached_context: None,
            scratch,
            counters,
            preserved_witness: Vec::new(),
        }
    }

    /// Initialize once on an owned [`CompactGraphView`] with an exact
    /// [`InsertedWitness`] for interleaved expansion + global refinement.
    pub(crate) fn new_interleaved(
        egraph: &EGraph,
        witness: &InsertedWitness,
        uniforms: Vec<UniformDecl>,
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> Result<Self, GlobalRefinementError> {
        let view = CompactGraphView::try_from_egraph(egraph, witness.root, uniforms)?;
        let completion = view.deterministic_acyclic_completion();
        let (initial_sigma, witness_repairs) =
            view.witness_from_inserted(witness, egraph, &completion);
        let mut counters = RunCounters::default();
        counters.witness_repairs += witness_repairs;
        let init_circuit = view.circuit_for_sigma(&initial_sigma);
        counters.full_circuit_builds += 1;
        let state = ce.init(&init_circuit);
        counters.eval_inits += 1;
        counters.full_refreshes += 1;
        let initial_cost = CircuitMatrixCircuitEval::raw_sum_cost(&state);
        let c_len = view.num_classes();
        let preserved_witness = view.active_witness_entries(&initial_sigma);
        Ok(Self {
            view: GraphViewRef::Owned(view),
            sigma: initial_sigma,
            state,
            initial_cost,
            snapshot_gen: 1,
            cached_context: None,
            scratch: RunScratch::new(c_len),
            counters,
            preserved_witness,
        })
    }

    /// Reconstruct an owned [`IncumbentPosition`] on a cloned e-graph snapshot
    /// from its preserved witness entries (used by forked-rollout self-play).
    pub(crate) fn from_preserved_witness(
        egraph: &EGraph,
        root_class: EClassId,
        preserved: &[(EClassId, ENodeId, ENode)],
        uniforms: Vec<UniformDecl>,
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> Result<Self, GlobalRefinementError> {
        let view = CompactGraphView::try_from_egraph(egraph, root_class, uniforms)?;
        let completion = view.deterministic_acyclic_completion();
        let (initial_sigma, witness_repairs) =
            view.resolve_preserved_witness(preserved, egraph, &completion);
        let mut counters = RunCounters::default();
        counters.witness_repairs += witness_repairs;
        let init_circuit = view.circuit_for_sigma(&initial_sigma);
        counters.full_circuit_builds += 1;
        let state = ce.init(&init_circuit);
        counters.eval_inits += 1;
        counters.full_refreshes += 1;
        let initial_cost = CircuitMatrixCircuitEval::raw_sum_cost(&state);
        let c_len = view.num_classes();
        let preserved_witness = view.active_witness_entries(&initial_sigma);
        Ok(Self {
            view: GraphViewRef::Owned(view),
            sigma: initial_sigma,
            state,
            initial_cost,
            snapshot_gen: 1,
            cached_context: None,
            scratch: RunScratch::new(c_len),
            counters,
            preserved_witness,
        })
    }

    #[inline]
    pub(crate) fn current_cost(&self) -> f64 {
        CircuitMatrixCircuitEval::raw_sum_cost(&self.state)
    }

    #[inline]
    pub(crate) fn initial_cost(&self) -> f64 {
        self.initial_cost
    }

    #[inline]
    pub(crate) fn sigma(&self) -> &[usize] {
        &self.sigma
    }

    #[inline]
    pub(crate) fn preserved_witness(&self) -> &[(EClassId, ENodeId, ENode)] {
        &self.preserved_witness
    }

    #[inline]
    pub(crate) fn counters(&self) -> RunCounters {
        self.counters
    }

    #[inline]
    pub(crate) fn counters_mut(&mut self) -> &mut RunCounters {
        &mut self.counters
    }

    #[inline]
    pub(crate) fn circuit(&self) -> &Circuit {
        &self.state.circuit
    }

    #[inline]
    pub(crate) fn into_circuit(self) -> Circuit {
        self.state.circuit
    }

    /// Propose and screen all unapplied prospective rewrites on active classes,
    /// returning pure structural vectors and frontier statistics.
    pub(crate) fn propose_candidates_with_frontier(
        &mut self,
        eg: &Saturation,
        applied_targets: &HashSet<(RuleIdx, ENodeId)>,
        pass: Pass<'_, '_>,
    ) -> (Vec<ProspectiveCandidate>, FrontierSnapshot) {
        let meta = self.propose_predicted_rewrites(eg, pass.ce, applied_targets);
        let scores =
            self.screen_current_batch(ScreeningPolicy::Gradient, pass.backend, pass.index as u64);
        let view = self.view.as_ref();
        let total_nodes: usize = view.class_nodes.iter().map(Vec::len).sum();
        let frontier = FrontierSnapshot {
            active_classes: self.state.active.len(),
            total_nodes,
            matched_rewrites: meta.len(),
            raw_cost: self.current_cost() as f32,
        };
        let mut cands = Vec::with_capacity(meta.len());
        for (i, m) in meta.into_iter().enumerate() {
            cands.push(ProspectiveCandidate {
                target: m.target,
                minted_nodes: m.minted_nodes,
                g: self.scratch.batch.g_vecs[i],
                h_alt: self.scratch.batch.h_alt_vecs[i],
                h_cur: self.scratch.batch.h_cur_vecs[i],
                dot: scores[i],
            });
        }
        (cands, frontier)
    }

    // ── Responsibility 1: Prepare context (cached per snapshot_gen) ──────────
    fn prepare_context(&mut self, ce: &CircuitMatrixCircuitEval<'_>) -> &PreparedContext {
        let needs_refresh = self
            .cached_context
            .as_ref()
            .is_none_or(|ctx| ctx.generation != self.snapshot_gen);
        if needs_refresh {
            let grad = ce.gradient_raw_sum(&self.state);
            self.counters.gradients += 1;
            let h_all = self
                .view
                .as_ref()
                .all_class_fwd_embeddings(ce, &self.state, &self.sigma);
            self.cached_context = Some(PreparedContext {
                generation: self.snapshot_gen,
                grad,
                h_all,
            });
        }
        self.cached_context.as_ref().expect("context just prepared")
    }

    // ── Responsibility 2a: Propose existing alternatives into ScoringBatch ───
    fn propose_existing_alternatives(&mut self, ce: &CircuitMatrixCircuitEval<'_>) {
        self.prepare_context(ce);
        let ctx = self.cached_context.as_ref().expect("context prepared");
        let view = self.view.as_ref();

        self.scratch.batch.clear();
        self.scratch.existing_meta.clear();
        self.scratch.active_cids.clear();
        self.scratch
            .active_cids
            .extend(self.state.active.iter().map(|id| id.0));
        self.scratch.active_cids.sort_unstable();

        for idx in 0..self.scratch.active_cids.len() {
            let cid = self.scratch.active_cids[idx];
            let cur_idx = self.sigma[cid];
            if view.class_nodes[cid].len() <= 1 {
                continue;
            }
            let g = ctx.grad.d_h_fwd[cid];
            let h_cur = ctx.h_all[cid];
            for (alt_idx, (tag, kids)) in view.class_nodes[cid].iter().enumerate() {
                if alt_idx == cur_idx {
                    continue;
                }
                self.scratch.child_buf.clear();
                for &ch in kids {
                    self.scratch.child_buf.push(ctx.h_all[ch]);
                }
                let h_alt = ce.eval_node_fwd_embedding(*tag, &self.scratch.child_buf);
                self.scratch.existing_meta.push((cid, alt_idx));
                self.scratch.batch.push(g, h_alt, h_cur);
            }
        }
    }

    // ── Responsibility 2b: Propose dry-run PredictedRewrites into ScoringBatch
    fn propose_predicted_rewrites(
        &mut self,
        eg: &Saturation,
        ce: &CircuitMatrixCircuitEval<'_>,
        applied_targets: &HashSet<(RuleIdx, ENodeId)>,
    ) -> Vec<ProspectiveRewriteMeta> {
        self.prepare_context(ce);
        let ctx = self.cached_context.as_ref().expect("context prepared");
        let view = self.view.as_ref();
        let egraph = eg.graph();

        self.scratch.batch.clear();
        let matches = eg.find_rewrite_matches();
        self.counters.rewrites_matched += matches.len();
        let mut meta = Vec::new();
        let mut synth_h: Vec<[f32; EMBED_DIM]> = Vec::new();

        for target in matches {
            let dedup = (target.rule_idx, target.tag);
            if applied_targets.contains(&dedup) {
                continue;
            }
            let canon = egraph.find(target.class_id);
            if canon.index() >= view.class_remap.len() {
                continue;
            }
            let cid = view.class_remap[canon.index()];
            if cid == usize::MAX || self.state.active_slot[cid] == usize::MAX {
                continue;
            }
            let Some(pred) = eg.preview_predicted_rewrite(&target) else {
                continue;
            };
            let Some(pred_root) = pred.root else {
                continue;
            };

            synth_h.clear();
            let mut ok = true;
            for mnode in &pred.minted {
                self.scratch.child_buf.clear();
                for ch in mnode.children() {
                    if ch.index() >= pred.base_classes {
                        let s_idx = ch.index() - pred.base_classes;
                        if let Some(&h) = synth_h.get(s_idx) {
                            self.scratch.child_buf.push(h);
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        let c_idx = egraph.find(ch).index();
                        let ch_cid = if c_idx < view.class_remap.len() {
                            view.class_remap[c_idx]
                        } else {
                            usize::MAX
                        };
                        if ch_cid == usize::MAX {
                            ok = false;
                            break;
                        }
                        self.scratch.child_buf.push(ctx.h_all[ch_cid]);
                    }
                }
                if !ok {
                    break;
                }
                let Ok(mtag) = try_enode_to_tag(mnode) else {
                    ok = false;
                    break;
                };
                synth_h.push(ce.eval_node_fwd_embedding(mtag, &self.scratch.child_buf));
            }
            if !ok {
                continue;
            }

            let h_rhs = if pred_root.index() >= pred.base_classes {
                synth_h[pred_root.index() - pred.base_classes]
            } else {
                let r_idx = egraph.find(pred_root).index();
                let rcid = if r_idx < view.class_remap.len() {
                    view.class_remap[r_idx]
                } else {
                    usize::MAX
                };
                if rcid == usize::MAX {
                    continue;
                }
                ctx.h_all[rcid]
            };

            self.scratch
                .batch
                .push(ctx.grad.d_h_fwd[cid], h_rhs, ctx.h_all[cid]);
            meta.push(ProspectiveRewriteMeta {
                target,
                minted_nodes: pred.minted.len(),
                class_cid: cid,
            });
        }
        self.counters.rewrites_screened += meta.len();
        meta
    }

    // ── Responsibility 3: Screen batch (ONE dot-product engine for all modes)
    fn screen_current_batch(
        &mut self,
        policy: ScreeningPolicy,
        backend: &mut ScreeningBackend<'_>,
        pass_salt: u64,
    ) -> Vec<f32> {
        screen_scoring_batch(
            &self.scratch.batch,
            policy,
            backend,
            pass_salt,
            &mut self.counters,
        )
    }

    // ── Responsibility 4a: Choose global batch proposals (dense slots, no HashMap)
    fn choose_global_proposals(&mut self, scores: &[f32]) -> Vec<(usize, usize, f32)> {
        let view = self.view.as_ref();
        let c_len = view.num_classes();
        self.scratch.resize_for_classes(c_len);

        // Clear only active slots touched or dense slice once per pass.
        self.scratch.best_per_class[..c_len].fill(None);

        for (&(cid, alt_idx), &score) in self.scratch.existing_meta.iter().zip(scores.iter()) {
            if !score.is_finite() || score >= -1e-6 {
                continue;
            }
            match self.scratch.best_per_class[cid] {
                None => {
                    self.scratch.best_per_class[cid] = Some((alt_idx, score));
                }
                Some((cur_idx, cur_score)) => {
                    let better = score < cur_score - 1e-7
                        || ((score - cur_score).abs() <= 1e-7
                            && view.node_order_key(cid, alt_idx)
                                < view.node_order_key(cid, cur_idx));
                    if better {
                        self.scratch.best_per_class[cid] = Some((alt_idx, score));
                    }
                }
            }
        }

        let mut ordered: Vec<(usize, usize, f32)> = Vec::new();
        for (cid, slot) in self.scratch.best_per_class[..c_len].iter().enumerate() {
            if let Some((alt_idx, sc)) = *slot {
                ordered.push((cid, alt_idx, sc));
            }
        }
        ordered.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        ordered
    }

    // ── Responsibility 4b: Choose sequential top-k singleton trials ──────────
    fn choose_sequential_trials(&self, scores: &[f32], verify_k: usize) -> Vec<Trial> {
        let view = self.view.as_ref();
        let mut order: Vec<usize> = (0..self.scratch.existing_meta.len()).collect();
        order.sort_by(|&a, &b| {
            let sa = scores[a];
            let sb = scores[b];
            let (ca, ia) = self.scratch.existing_meta[a];
            let (cb, ib) = self.scratch.existing_meta[b];
            sa.total_cmp(&sb).then_with(|| ca.cmp(&cb)).then_with(|| {
                view.node_order_key(ca, ia)
                    .cmp(&view.node_order_key(cb, ib))
            })
        });

        // Preserves baseline sequential control semantics: take the first
        // `verify_k` globally ranked candidates BEFORE cycle filtering,
        // including candidates with non-negative predicted deltas.
        order
            .into_iter()
            .take(verify_k)
            .map(|idx| {
                let (cid, alt_idx) = self.scratch.existing_meta[idx];
                Trial {
                    replacements: vec![(cid, alt_idx, scores[idx])],
                }
            })
            .collect()
    }

    // ── Responsibility 5: Verify a singleton or compound trial against incumbent
    fn verify_trial(
        &mut self,
        trial: &Trial,
        cycle_policy: CyclePolicy,
        refresh_mode: RefreshMode,
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> Option<VerifiedTrial> {
        let view = self.view.as_ref();
        let c_len = view.num_classes();
        self.scratch.resize_for_classes(c_len);

        // Apply sparse trial onto reusable `prop_sigma` buffer (no full clone).
        self.scratch.prop_sigma[..c_len].copy_from_slice(&self.sigma);
        let mut changed_scores: Vec<(usize, f32)> = Vec::with_capacity(trial.replacements.len());
        for &(cid, alt_idx, sc) in &trial.replacements {
            self.scratch.prop_sigma[cid] = alt_idx;
            changed_scores.push((cid, sc));
        }

        let repairs = match cycle_policy {
            CyclePolicy::Reject => {
                if view.find_cycle_classes_with_scratch(
                    &self.scratch.prop_sigma[..c_len],
                    &changed_scores,
                    &mut self.scratch.cycle,
                ) {
                    return None;
                }
                0
            }
            CyclePolicy::RepairToIncumbent => view.repair_cycles_with_scratch(
                &mut self.scratch.prop_sigma[..c_len],
                &self.sigma,
                &changed_scores,
                &mut self.scratch.cycle,
            ),
        };

        // Collect ONLY the surviving sparse `(cid, alt_idx)` overrides.
        let mut changes: Vec<(usize, usize)> = Vec::with_capacity(trial.replacements.len());
        for &(cid, _, _) in &trial.replacements {
            let chosen = self.scratch.prop_sigma[cid];
            if chosen != self.sigma[cid] {
                changes.push((cid, chosen));
            }
        }
        if changes.is_empty() {
            return None;
        }

        self.counters.verified_trials += 1;
        match refresh_mode {
            RefreshMode::Incremental => {
                let (cost_after, metrics) = self.eval_changes_into_overlay(&changes, ce);
                self.counters.overlay_trials += 1;
                self.counters.incremental_refreshes += 1;
                let ticket = self.scratch.overlay_ticket;
                Some(VerifiedTrial {
                    changes,
                    metrics,
                    repairs,
                    cost_after,
                    payload: VerifiedPayload::Overlay { ticket },
                })
            }
            RefreshMode::Full => {
                let new_circuit = view.circuit_for_sigma(&self.scratch.prop_sigma[..c_len]);
                self.counters.full_circuit_builds += 1;
                let next_state = ce.init(&new_circuit);
                self.counters.eval_inits += 1;
                self.counters.full_refreshes += 1;

                let active_count = next_state.active.len();
                let mut entrants = 0usize;
                for &id in &next_state.active {
                    if self.state.active_slot[id.0] == usize::MAX {
                        entrants += 1;
                    }
                }
                let mut departures = 0usize;
                for &id in &self.state.active {
                    if next_state.active_slot[id.0] == usize::MAX {
                        departures += 1;
                    }
                }
                let metrics = CompoundRefreshMetrics {
                    active_count,
                    entrants,
                    departures,
                    fwd_dirty_count: active_count,
                    bwd_dirty_count: active_count,
                    total_dirty_union: active_count,
                };
                let cost_after = CircuitMatrixCircuitEval::raw_sum_cost(&next_state);
                Some(VerifiedTrial {
                    changes,
                    metrics,
                    repairs,
                    cost_after,
                    payload: VerifiedPayload::Full(Box::new(next_state)),
                })
            }
        }
    }

    /// Populate flat `override_kids` and evaluate `changes` into
    /// `self.scratch.overlay`, bumping `self.scratch.overlay_ticket`.
    fn eval_changes_into_overlay(
        &mut self,
        changes: &[(usize, usize)],
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> (f64, CompoundRefreshMetrics) {
        let view = self.view.as_ref();
        self.scratch.override_kids.clear();
        let mut ranges: Vec<(CircuitNodeId, NodeTag, usize, usize)> =
            Vec::with_capacity(changes.len());
        for &(cid, alt_idx) in changes {
            let (tag, ref kids) = view.class_nodes[cid][alt_idx];
            let start = self.scratch.override_kids.len();
            self.scratch
                .override_kids
                .extend(kids.iter().map(|&k| CircuitNodeId(k)));
            let end = self.scratch.override_kids.len();
            ranges.push((CircuitNodeId(cid), tag, start, end));
        }
        let overrides: Vec<SparseNodeOverride<'_>> = ranges
            .iter()
            .map(|&(id, tag, start, end)| SparseNodeOverride {
                id,
                tag,
                children: &self.scratch.override_kids[start..end],
            })
            .collect();
        let out = ce.eval_compound_overlay(&self.state, &overrides, &mut self.scratch.overlay);
        self.scratch.overlay_ticket += 1;
        out
    }

    // ── Responsibility 6: Commit verified winner once ────────────────────────
    fn commit_trial(&mut self, winner: VerifiedTrial, ce: &CircuitMatrixCircuitEval<'_>) {
        let changed_count = winner.changes.len();
        match winner.payload {
            VerifiedPayload::Overlay { ticket } => {
                if self.scratch.overlay_ticket != ticket {
                    // Later trials in the same pass overwrote `scratch.overlay`;
                    // re-evaluate ONLY the winning sparse edit and charge explicitly.
                    let _ = self.eval_changes_into_overlay(&winner.changes, ce);
                    self.counters.winner_re_evals += 1;
                    self.counters.incremental_refreshes += 1;
                }
                let view = self.view.as_ref();
                self.scratch.override_kids.clear();
                let mut ranges: Vec<(CircuitNodeId, NodeTag, usize, usize)> =
                    Vec::with_capacity(winner.changes.len());
                for &(cid, alt_idx) in &winner.changes {
                    let (tag, ref kids) = view.class_nodes[cid][alt_idx];
                    let start = self.scratch.override_kids.len();
                    self.scratch
                        .override_kids
                        .extend(kids.iter().map(|&k| CircuitNodeId(k)));
                    let end = self.scratch.override_kids.len();
                    ranges.push((CircuitNodeId(cid), tag, start, end));
                }
                let overrides: Vec<SparseNodeOverride<'_>> = ranges
                    .iter()
                    .map(|&(id, tag, start, end)| SparseNodeOverride {
                        id,
                        tag,
                        children: &self.scratch.override_kids[start..end],
                    })
                    .collect();
                CircuitMatrixCircuitEval::commit_overlay_from_scratch(
                    &mut self.state,
                    &overrides,
                    &self.scratch.overlay,
                );
                for &(cid, alt_idx) in &winner.changes {
                    self.sigma[cid] = alt_idx;
                }
            }
            VerifiedPayload::Full(next_state) => {
                for &(cid, alt_idx) in &winner.changes {
                    self.sigma[cid] = alt_idx;
                }
                self.state = *next_state;
            }
        }
        self.snapshot_gen += 1;
        self.counters.commits += 1;
        self.counters.accepted_changes += changed_count;
        self.counters.cycle_repairs += winner.repairs;
        if matches!(self.view, GraphViewRef::Owned(_)) {
            self.preserved_witness = self.view.as_ref().active_witness_entries(&self.sigma);
        }
    }

    // ── Interleaved expansion step (uses Responsibilities 1, 2b, 3) ──────────
    fn expand_with_budget(
        &mut self,
        expansion: &mut Expansion,
        cfg: &InterleavedConfig,
        pass: Pass<'_, '_>,
    ) -> bool {
        if expansion.commits >= cfg.max_commits {
            return false;
        }
        let meta = self.propose_predicted_rewrites(&expansion.graph, pass.ce, &expansion.applied);
        if meta.is_empty() {
            return false;
        }
        let raw_scores = self.screen_current_batch(cfg.screening, pass.backend, pass.index as u64);
        let ctx = self.cached_context.as_ref().expect("context prepared");

        let mut scored_gain: Vec<(f32, RewriteTarget)> = Vec::with_capacity(meta.len());
        let mut scored_sens: Vec<(f32, RewriteTarget)> = Vec::with_capacity(meta.len());

        for (m, &dot) in meta.iter().zip(raw_scores.iter()) {
            let minted = m.minted_nodes.max(1) as f32;
            scored_gain.push((dot / minted, m.target));

            let g = &ctx.grad.d_h_fwd[m.class_cid];
            let mut gnorm2 = 0.0f32;
            for &gd in g {
                gnorm2 += gd * gd;
            }
            scored_sens.push((-gnorm2.sqrt(), m.target));
        }

        scored_gain.sort_by(|a, b| a.0.total_cmp(&b.0));
        scored_sens.sort_by(|a, b| a.0.total_cmp(&b.0));

        let exploit_quota = (cfg.commit_per_round * 3) / 4;
        let explore_quota = cfg.commit_per_round - exploit_quota;
        let mut round_targets: Vec<RewriteTarget> = Vec::with_capacity(cfg.commit_per_round);
        let mut seen_in_round: HashSet<(RuleIdx, ENodeId)> =
            HashSet::with_capacity(cfg.commit_per_round);

        for &(_, t) in scored_gain.iter().take(exploit_quota) {
            seen_in_round.insert((t.rule_idx, t.tag));
            round_targets.push(t);
        }
        for &(_, t) in scored_sens.iter().take(explore_quota) {
            if !seen_in_round.insert((t.rule_idx, t.tag)) {
                self.counters.rewrites_duplicate_quota += 1;
            }
            round_targets.push(t);
        }

        let mut expanded_any = false;
        for target in round_targets {
            if expansion.commits >= cfg.max_commits {
                break;
            }
            let dedup = (target.rule_idx, target.tag);
            if expansion.applied.insert(dedup) {
                if expansion
                    .graph
                    .apply_single_rule(target.rule_idx, target.class_id, target.tag)
                {
                    expansion.commits += 1;
                    self.counters.rewrites_committed += 1;
                    expanded_any = true;
                } else {
                    self.counters.rewrites_failed_apply += 1;
                }
            }
        }
        expanded_any
    }

    /// Reconcile exact preserved witness identities after graph expansion.
    /// Called ONLY when expansion mutated the e-graph; counts reconciliation
    /// rebuilds and forced witness repairs explicitly.
    pub(crate) fn reconcile_after_expansion(
        &mut self,
        egraph: &EGraph,
        root_class: EClassId,
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> Result<(), GlobalRefinementError> {
        let uniforms = self.view.as_ref().uniforms.clone();
        let new_view = CompactGraphView::try_from_egraph(egraph, root_class, uniforms)?;
        let completion = new_view.deterministic_acyclic_completion();
        let (new_sigma, repairs) =
            new_view.resolve_preserved_witness(&self.preserved_witness, egraph, &completion);
        let new_circuit = new_view.circuit_for_sigma(&new_sigma);
        let new_state = ce.init(&new_circuit);
        let c_len = new_view.num_classes();

        self.counters.reconciliations += 1;
        self.counters.reconciliation_rebuilds += 1;
        self.counters.full_circuit_builds += 1;
        self.counters.eval_inits += 1;
        self.counters.full_refreshes += 1;
        self.counters.witness_repairs += repairs;

        self.preserved_witness = new_view.active_witness_entries(&new_sigma);
        self.view = GraphViewRef::Owned(new_view);
        self.sigma = new_sigma;
        self.state = new_state;
        self.snapshot_gen += 1;
        self.scratch.resize_for_classes(c_len);
        Ok(())
    }

    // ── Shared Schedule Pass A: One synchronized global bulk pass ────────────
    pub(crate) fn global_pass(
        &mut self,
        pass: Pass<'_, '_>,
        cfg: &GlobalRefinementConfig,
        history: &mut PassHistory,
    ) -> PassOutcome {
        let Pass {
            ce,
            backend,
            index: pass_idx,
        } = pass;
        let t_pass = Instant::now();
        let cost_before = self.current_cost();

        self.propose_existing_alternatives(ce);
        if self.scratch.batch.is_empty() {
            return PassOutcome::Stopped(StopReason::NoChange);
        }
        let scores = self.screen_current_batch(cfg.screening, backend, pass_idx as u64);
        let ordered_proposals = self.choose_global_proposals(&scores);
        let total_proposals = ordered_proposals.len();
        if total_proposals == 0 {
            return PassOutcome::Stopped(StopReason::NoChange);
        }

        let full_trial = Trial {
            replacements: ordered_proposals.clone(),
        };
        let Some(mut chosen) = self.verify_trial(
            &full_trial,
            CyclePolicy::RepairToIncumbent,
            cfg.refresh_mode,
            ce,
        ) else {
            return PassOutcome::Stopped(StopReason::NoChange);
        };

        let mut accepted = chosen.cost_after < cost_before - cfg.accept_tol;

        if !accepted && cfg.split_rejected_batch && total_proposals > 1 {
            let mut half = total_proposals / 2;
            while half >= 1 && !accepted {
                let prefix_trial = Trial {
                    replacements: ordered_proposals[..half].to_vec(),
                };
                if let Some(cand) = self.verify_trial(
                    &prefix_trial,
                    CyclePolicy::RepairToIncumbent,
                    cfg.refresh_mode,
                    ce,
                ) && cand.cost_after < cost_before - cfg.accept_tol
                {
                    chosen = cand;
                    accepted = true;
                    break;
                }
                half /= 2;
            }
        }

        let repeated = if accepted {
            let mut cand_sigma = self.sigma.clone();
            for &(cid, alt_idx) in &chosen.changes {
                cand_sigma[cid] = alt_idx;
            }
            !history.visited.insert(cand_sigma)
        } else {
            false
        };
        if repeated {
            accepted = false;
        }

        let pass_us = t_pass.elapsed().as_nanos() as f64 / 1000.0;
        history.passes.push(PassRecord {
            pass_idx: pass_idx + 1,
            cost_before,
            cost_after: if accepted {
                chosen.cost_after
            } else {
                cost_before
            },
            proposals: total_proposals,
            simultaneous_changes: chosen.changes.len(),
            repairs: chosen.repairs,
            accepted,
            active_count: chosen.metrics.active_count,
            entrants: chosen.metrics.entrants,
            departures: chosen.metrics.departures,
            fwd_dirty: chosen.metrics.fwd_dirty_count,
            bwd_dirty: chosen.metrics.bwd_dirty_count,
            dirty_union: chosen.metrics.total_dirty_union,
            pass_us,
        });

        if accepted {
            self.commit_trial(chosen, ce);
            PassOutcome::Adopted
        } else if repeated {
            PassOutcome::Stopped(StopReason::RepeatedSelection)
        } else {
            PassOutcome::Stopped(StopReason::RejectedBatch)
        }
    }

    // ── Shared Schedule Pass B: One global top-k best-single-move pass ───────
    fn best_single_pass(
        &mut self,
        pass: Pass<'_, '_>,
        cfg: &SequentialConfig,
        passes: &mut Vec<PassRecord>,
    ) -> PassOutcome {
        let Pass {
            ce,
            backend,
            index: step_idx,
        } = pass;
        let t_pass = Instant::now();
        let cost_before = self.current_cost();

        self.propose_existing_alternatives(ce);
        if self.scratch.batch.is_empty() {
            return PassOutcome::Stopped(StopReason::NoChange);
        }
        let scores = self.screen_current_batch(cfg.screening, backend, step_idx as u64);
        let trials = self.choose_sequential_trials(&scores, cfg.verify_k);
        let proposals = trials.len();

        let mut best: Option<VerifiedTrial> = None;
        for trial in &trials {
            let Some(cand) = self.verify_trial(trial, CyclePolicy::Reject, cfg.refresh_mode, ce)
            else {
                continue;
            };
            let threshold = best
                .as_ref()
                .map_or(cost_before - cfg.accept_tol, |b| b.cost_after);
            if cand.cost_after < threshold {
                best = Some(cand);
            }
        }

        let pass_us = t_pass.elapsed().as_nanos() as f64 / 1000.0;
        if let Some(winner) = best {
            passes.push(PassRecord {
                pass_idx: step_idx + 1,
                cost_before,
                cost_after: winner.cost_after,
                proposals,
                simultaneous_changes: winner.changes.len(),
                repairs: winner.repairs,
                accepted: true,
                active_count: winner.metrics.active_count,
                entrants: winner.metrics.entrants,
                departures: winner.metrics.departures,
                fwd_dirty: winner.metrics.fwd_dirty_count,
                bwd_dirty: winner.metrics.bwd_dirty_count,
                dirty_union: winner.metrics.total_dirty_union,
                pass_us,
            });
            self.commit_trial(winner, ce);
            PassOutcome::Adopted
        } else {
            PassOutcome::Stopped(StopReason::NoChange)
        }
    }

    // ── Responsibility 7: Finish & package metrics (no inner materialization)
    fn into_refinement_result(
        self,
        passes: Vec<PassRecord>,
        stop_reason: StopReason,
        total_us: f64,
    ) -> RefinementResult {
        let final_cost = self.current_cost();
        let c = self.counters;
        RefinementResult {
            sigma: self.sigma,
            state: self.state,
            initial_cost: self.initial_cost,
            final_cost,
            passes,
            stop_reason,
            counters: c,
            dp_runs: c.dp_runs,
            circuit_rebuilds: c.full_circuit_builds,
            fwd_sweeps: c.full_refreshes,
            gradients: c.gradients,
            batch_evals: c.verified_trials,
            screener_calls: c.screener_calls,
            screener_lanes: c.screener_lanes,
            screener_fallbacks: c.screener_fallbacks,
            commits: c.commits,
            materializations: c.materializations,
            total_us,
        }
    }
}

/// Shared Responsibility 3 implementation: compute `g · (h_alt - h_cur)` in
/// raw summed-cost units using either [`SelfHostedMoveScreener`] or the scalar
/// reference, then optionally permute already-computed scores for
/// [`ScreeningPolicy::Shuffled`].
fn screen_scoring_batch(
    batch: &ScoringBatch,
    policy: ScreeningPolicy,
    backend: &mut ScreeningBackend<'_>,
    pass_salt: u64,
    counters: &mut RunCounters,
) -> Vec<f32> {
    if batch.is_empty() {
        return Vec::new();
    }

    let mut scores = match backend {
        ScreeningBackend::SelfHosted(scr) => {
            let cap = scr.max_moves();
            let mut out = Vec::with_capacity(batch.len());
            for start in (0..batch.len()).step_by(cap) {
                let end = (start + cap).min(batch.len());
                out.extend(scr.screen_vectors(
                    &batch.g_vecs[start..end],
                    &batch.h_alt_vecs[start..end],
                    &batch.h_cur_vecs[start..end],
                ));
                counters.screener_calls += 1;
                counters.screener_lanes += end - start;
            }
            out
        }
        ScreeningBackend::Scalar => {
            counters.screener_fallbacks += 1;
            (0..batch.len())
                .map(|k| {
                    let g = &batch.g_vecs[k];
                    let ha = &batch.h_alt_vecs[k];
                    let hc = &batch.h_cur_vecs[k];
                    let mut dot = 0.0f32;
                    for d in 0..EMBED_DIM {
                        dot += g[d] * (ha[d] - hc[d]);
                    }
                    dot
                })
                .collect()
        }
    };

    if let ScreeningPolicy::Shuffled(seed) = policy {
        let mut rng = seed.wrapping_add(pass_salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1;
        for i in (1..scores.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            scores.swap(i, (rng as usize) % (i + 1));
        }
    }

    scores
}

// ============================================================================
// The Three Small Schedule Bodies
// ============================================================================

/// **Schedule 1 — Frozen Global Bulk Refinement**:
/// Repeat up to `cfg.max_passes` times: `global_pass(position)`.
#[must_use]
pub fn run_global_refinement(
    view: &CompactGraphView,
    initial_sigma: Vec<usize>,
    ce: &CircuitMatrixCircuitEval<'_>,
    cfg: GlobalRefinementConfig,
    screener: Option<&mut SelfHostedMoveScreener>,
) -> RefinementResult {
    let t_total = Instant::now();
    let mut pos = IncumbentPosition::new_frozen(view, initial_sigma, ce);
    let mut backend = ScreeningBackend::from(screener);
    let mut history = PassHistory::from(&pos.sigma);
    let mut stop_reason = StopReason::MaxPasses;

    for index in 0..cfg.max_passes {
        let pass = Pass {
            ce,
            backend: &mut backend,
            index,
        };
        if let PassOutcome::Stopped(reason) = pos.global_pass(pass, &cfg, &mut history) {
            stop_reason = reason;
            break;
        }
    }

    pos.into_refinement_result(
        history.passes,
        stop_reason,
        t_total.elapsed().as_nanos() as f64 / 1000.0,
    )
}

/// **Schedule 2 — Frozen Sequential Control (global top-k best improvement)**:
/// Repeat up to `cfg.max_steps` times: `best_single_pass(position, verify_k)`.
#[must_use]
pub fn run_sequential_refinement(
    view: &CompactGraphView,
    initial_sigma: Vec<usize>,
    ce: &CircuitMatrixCircuitEval<'_>,
    cfg: SequentialConfig,
    screener: Option<&mut SelfHostedMoveScreener>,
) -> RefinementResult {
    let t_total = Instant::now();
    let mut pos = IncumbentPosition::new_frozen(view, initial_sigma, ce);
    let mut backend = ScreeningBackend::from(screener);
    let mut passes = Vec::new();
    let mut stop_reason = StopReason::MaxPasses;

    for index in 0..cfg.max_steps {
        let pass = Pass {
            ce,
            backend: &mut backend,
            index,
        };
        if let PassOutcome::Stopped(reason) = pos.best_single_pass(pass, &cfg, &mut passes) {
            stop_reason = reason;
            break;
        }
    }

    pos.into_refinement_result(
        passes,
        stop_reason,
        t_total.elapsed().as_nanos() as f64 / 1000.0,
    )
}

/// Target program specification for rollout collection and budgeted optimization.
#[derive(Clone, Copy)]
pub struct ProgramSpec<'a> {
    pub arena: &'a ExprArena,
    pub root: ExprId,
    pub shape: LatticeShape,
}

/// **Schedule 3 — Interleaved Expansion + Global Refinement**:
/// Repeat up to `cfg.max_rounds` times:
///   `expand_with_budget(position)`
///   `reconcile_if_changed(position)`
///   `global_pass(position)`
///
/// Materializes nothing internally; caller calls `try_materialize_once()` ONCE
/// at the outer boundary (or reads cost/counters directly with 0 emissions).
pub fn run_interleaved_refinement(
    program: ProgramSpec<'_>,
    ce: &CircuitMatrixCircuitEval<'_>,
    cfg: InterleavedConfig,
    screener: Option<&mut SelfHostedMoveScreener>,
) -> Result<InterleavedRunResult, GlobalRefinementError> {
    let t_total = Instant::now();
    let ProgramSpec { arena, root, shape } = program;
    let opt = ProductionBaseline::optimizer(shape);
    let (graph, witness) = pixelflow_search::runtime::seed_with_witness(arena.term(root), &opt)?;
    let root_class = witness.root;

    let mut pos =
        IncumbentPosition::new_interleaved(graph.graph(), &witness, arena.uniforms().to_vec(), ce)?;
    let mut backend = ScreeningBackend::from(screener);
    let mut expansion = Expansion {
        graph,
        applied: HashSet::new(),
        commits: 0,
    };
    let mut passes = Vec::new();

    let global_cfg = GlobalRefinementConfig {
        max_passes: 1,
        refresh_mode: cfg.refresh_mode,
        screening: cfg.screening,
        split_rejected_batch: cfg.split_rejected_batch,
        accept_tol: cfg.accept_tol,
    };

    for index in 0..cfg.max_rounds {
        let pass = Pass {
            ce,
            backend: &mut backend,
            index,
        };
        if pos.expand_with_budget(&mut expansion, &cfg, pass) {
            pos.reconcile_after_expansion(expansion.graph.graph(), root_class, ce)?;
        }
        let mut round = PassHistory::from(&pos.sigma);
        let pass = Pass {
            ce,
            backend: &mut backend,
            index,
        };
        // In interleaved mode, a stalled extraction pass does not terminate
        // future expansion rounds.
        pos.global_pass(pass, &global_cfg, &mut round);
        passes.append(&mut round.passes);
    }

    let final_cost = pos.current_cost();
    let final_classes = expansion.graph.graph().num_classes();
    Ok(InterleavedRunResult {
        final_circuit: pos.state.circuit,
        final_classes,
        initial_cost: pos.initial_cost,
        final_cost,
        passes,
        counters: pos.counters,
        total_us: t_total.elapsed().as_nanos() as f64 / 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit_eval::CompoundCircuitDiff;
    use crate::factor_pgo::{CircuitMatrixEvaluator, KernelSummaryCache, OpVocab};
    use pixelflow_ir::OpKind;
    use pixelflow_search::egraph::native::{Vocabulary, insert_with_witness};

    #[test]
    fn timed_production_matches_runtime_extraction() {
        use crate::shader_bench::{SHADERTOY_KERNEL_NAMES, named_shadertoy_kernel};
        use pixelflow_ir::{Kernel, Monoid};
        let shape = LatticeShape::new([64, 64]);
        let fold = Kernel::over(Monoid::SUM, 0..4, |index| Kernel::x().add(index));
        for (name, kernel) in SHADERTOY_KERNEL_NAMES
            .into_iter()
            .map(|name| (name, named_shadertoy_kernel(name).expect("unknown shader")))
            .chain([("sum", fold)])
        {
            let source = kernel.term();
            let baseline = ProductionBaseline::measure(source, shape).expect("production baseline");
            let before = (baseline.graph.node_count(), baseline.graph.num_classes());
            let (from_prefix, id) = ProductionBaseline::optimizer(shape)
                .extract_prefix(&baseline.graph, baseline.witness.root);
            assert_eq!(
                before,
                (baseline.graph.node_count(), baseline.graph.num_classes())
            );
            let env = source.env();
            let (from_prefix, id) = from_prefix.relink(id, &env.buffers, &env.uniforms);
            assert_eq!(
                from_prefix.term(id).canonical(),
                baseline.arena.term(baseline.root).canonical(),
                "prefix settlement differs on {name}"
            );
            assert_eq!(from_prefix.uniforms(), baseline.arena.uniforms());
            let actual = pixelflow_search::runtime::optimize_runtime_with_search(
                source,
                shape,
                pixelflow_codegen::platform_search_model(),
            )
            .expect("runtime extraction refused fixture");
            let (lowered, id) =
                pixelflow_ir::passes::lower_dwrt_owned(&baseline.arena, baseline.root)
                    .expect("could not lower selected expression");
            assert_eq!(
                lowered.uniforms(),
                actual.0.uniforms(),
                "slot order on {name}"
            );
            assert_eq!(
                lowered.term(id).canonical(),
                actual.0.term(actual.1).canonical(),
                "runtime selection differs on {name}"
            );
        }
    }

    #[test]
    fn observing_production_baseline_across_shapes_and_models_matches_runtime() {
        use crate::shader_bench::{SHADERTOY_KERNEL_NAMES, named_shadertoy_kernel};
        let models = [
            pixelflow_codegen::platform_search_model(),
            pixelflow_search::egraph::decision::SearchModel::production(),
        ];
        let shapes = [LatticeShape::new([16, 16]), LatticeShape::new([64, 64])];
        for name in SHADERTOY_KERNEL_NAMES.into_iter().take(3) {
            let kernel = named_shadertoy_kernel(name).expect("fixture");
            let source = kernel.term();
            for shape in shapes {
                for model in models {
                    let observed = ProductionBaseline::measure_with_search(source, shape, model)
                        .expect("observed baseline");
                    let production = pixelflow_search::runtime::optimize_runtime_with_search(
                        source, shape, model,
                    )
                    .expect("production runtime");
                    let (obs_lowered, obs_id) =
                        pixelflow_ir::passes::lower_dwrt_owned(&observed.arena, observed.root)
                            .expect("lower observed");
                    assert_eq!(obs_lowered.uniforms(), production.0.uniforms());
                    assert_eq!(obs_lowered.buffers(), production.0.buffers());
                    assert_eq!(
                        obs_lowered.term(obs_id).canonical(),
                        production.0.term(production.1).canonical(),
                        "observing compilation changed selection on {name} @ {shape:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn production_preserves_the_native_callers_unused_and_reordered_slots() {
        use pixelflow_ir::Uniform;
        let mut source = ExprArena::new();
        let _spare = source.declare_uniform(Uniform::new(7.0).decl());
        let a = source.declare_uniform(Uniform::new(5.0).decl());
        let b = source.declare_uniform(Uniform::new(3.0).decl());
        let lhs = source.push_uniform(b);
        let rhs = source.push_uniform(a);
        let root = source.push_binary(OpKind::Sub, lhs, rhs);
        let term = source.term(root);
        let shape = LatticeShape::new([64, 64]);
        let selected = ProductionBaseline::measure(term, shape).expect("production baseline");
        let runtime = pixelflow_search::runtime::optimize_runtime_with_search(
            term,
            shape,
            pixelflow_codegen::platform_search_model(),
        )
        .expect("runtime extraction");
        let (actual, id) = runtime.as_ref();
        assert_eq!(actual.uniforms(), source.uniforms());
        assert_eq!(selected.arena.uniforms(), actual.uniforms());
        let expected = pixelflow_codegen::jit_cache::FrameImages::new(None)
            .profile_extracted(actual.term(*id), shape)
            .expect("runtime code");
        let measured = pixelflow_codegen::jit_cache::FrameImages::new(None)
            .profile_extracted(selected.arena.term(selected.root), shape)
            .expect("baseline code");
        assert!(
            expected.code.as_bytes() == measured.code.as_bytes(),
            "different native slot loads"
        );
    }

    fn checked_baseline(kernel: &pixelflow_ir::Kernel, shape: LatticeShape) -> ProductionBaseline {
        let source = kernel.term();
        let baseline = ProductionBaseline::measure(source, shape).unwrap();
        let mut opt = ProductionBaseline::optimizer(shape);
        let mut eg = opt.egraph();
        let ins = insert_with_witness(source, &mut eg, Vocabulary::Runtime).unwrap();
        let reference = opt.run(&mut eg, ins.root);
        let (a, r) = reference.to_arena(&eg, ins.root);
        assert!(a.subtree_eq(r, &baseline.arena, baseline.root));
        assert_eq!(reference.cost, baseline.selected.cost);

        let g = &baseline.graph;
        let root = baseline.witness.root;
        let view =
            CompactGraphView::try_from_egraph(g, root, baseline.arena.uniforms().to_vec()).unwrap();
        let completion = view.deterministic_acyclic_completion();
        let sigma = view.sigma_from_optimized(&baseline.selected, &completion);
        let (warm, wr) = view.circuit_for_sigma(&sigma).try_to_arena().unwrap();
        assert!(a.subtree_eq(r, &warm, wr));
        let actual: HashSet<_> = view
            .active_witness_entries(&sigma)
            .into_iter()
            .map(|(class, node, _)| (class, node))
            .collect();
        assert_eq!(actual, baseline.selected.selected_nodes().collect());
        for (cid, &class) in view.orig_class.iter().enumerate() {
            if !actual.contains(&(class, view.class_tags[cid][sigma[cid]])) {
                assert_eq!(sigma[cid], completion[cid]);
            }
        }
        baseline
    }

    #[test]
    fn production_baseline_and_warm_start_preserve_the_lattice_selection() {
        use pixelflow_ir::Kernel;
        use pixelflow_search::egraph::native::Extraction;

        let kernel = crate::shader_bench::named_shadertoy_kernel("kaleidoscope_fold")
            .expect("missing shader");
        let shape = LatticeShape::new([64, 64]);
        checked_baseline(&kernel, shape);

        // X + 2Y can fuse at a point. At frame extent the two Y terms
        // can instead be added once per row. Keep the extent control
        // independent of which legal spelling wins on the full shader.
        let y = Kernel::y();
        let control = Kernel::x().add(&y.add(&y));
        let baseline = checked_baseline(&control, shape);
        let g = &baseline.graph;
        let root = baseline.witness.root;
        // Target-specific latencies can legitimately select the same witness
        // at both extents. Isolate the extent by fixing the op prices as well
        // as the saturated graph. Production equivalence above uses the host.
        let fixed = pixelflow_search::egraph::decision::SearchModel::from_cost_model(
            pixelflow_search::egraph::CostModel::latency_prior(),
        );
        let lattice = pixelflow_search::runtime::runtime_optimizer(shape)
            .model(&fixed)
            .extract(g, root, baseline.selected.stats.clone());
        let (la, lr) = lattice.to_arena(g, root);
        let point = Extraction::from_dp(g, root, &fixed.costs);
        let (pa, pr) = point.to_arena();
        assert_eq!(pa.at(pr).kind(), OpKind::MulAdd);
        assert_eq!(la.at(lr).kind(), OpKind::Add);
        assert!(
            !la.subtree_eq(lr, &pa, pr),
            "fixed-price control no longer distinguishes point pricing"
        );
    }

    fn eval_fixture() -> (OpVocab, CircuitMatrixEvaluator, KernelSummaryCache) {
        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 2026);
        let cache = KernelSummaryCache::new();
        (vocab, eval, cache)
    }

    fn make_synthetic_view(
        class_nodes: Vec<Vec<(NodeTag, Vec<usize>)>>,
        root_cid: usize,
    ) -> CompactGraphView {
        let n = class_nodes.len();
        CompactGraphView {
            orig_class: (0..n).map(|_| unsafe { std::mem::zeroed() }).collect(),
            class_remap: (0..n).collect(),
            root_cid,
            class_nodes,
            class_tags: vec![Vec::new(); n],
            class_enodes: vec![Vec::new(); n],
            uniforms: Vec::new(),
        }
    }

    #[test]
    fn gate1_two_independent_improvements_taken_in_one_global_pass_vs_two_sequential() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        // Bookkeeping fixture (non-equivalent ops): two independent classes
        // `c1`, `c2` each have a strictly cheaper alternative under `eval`.
        let mut class_nodes = vec![
            vec![(NodeTag::Var(0), vec![])],
            vec![(NodeTag::Var(1), vec![])],
            vec![
                (NodeTag::Op(OpKind::Exp), vec![0]),
                (NodeTag::Op(OpKind::Mul), vec![0, 0]),
            ],
            vec![
                (NodeTag::Op(OpKind::Exp), vec![1]),
                (NodeTag::Op(OpKind::Mul), vec![1, 1]),
            ],
            vec![(NodeTag::Op(OpKind::Add), vec![2, 3])],
        ];
        let probe_view = make_synthetic_view(class_nodes.clone(), 4);
        let s_exp = CircuitMatrixCircuitEval::raw_sum_cost(
            &ce.init(&probe_view.circuit_for_sigma(&[0, 0, 0, 0, 0])),
        );
        let s_mul = CircuitMatrixCircuitEval::raw_sum_cost(
            &ce.init(&probe_view.circuit_for_sigma(&[0, 0, 1, 1, 0])),
        );
        if s_mul > s_exp {
            class_nodes[2].swap(0, 1);
            class_nodes[3].swap(0, 1);
        }
        let view = make_synthetic_view(class_nodes, 4);
        let init_sigma = vec![0, 0, 0, 0, 0];

        // Global with 1 pass takes BOTH independent swaps using 1 gradient!
        let g1 = run_global_refinement(
            &view,
            init_sigma.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 1,
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        assert_eq!(g1.gradients, 1, "1 global pass computes exactly 1 gradient");
        assert_eq!(g1.passes[0].simultaneous_changes, 2);
        assert!(g1.passes[0].accepted);
        assert_eq!(g1.commits, 1);
        assert_eq!(g1.sigma[2], 1);
        assert_eq!(g1.sigma[3], 1);
        assert_eq!(g1.dp_runs, 0);

        // Sequential needs 2 accepted steps (2 accepting gradients + 1 terminal NoChange probe).
        let seq = run_sequential_refinement(
            &view,
            init_sigma,
            &ce,
            SequentialConfig {
                max_steps: 10,
                ..SequentialConfig::default()
            },
            None,
        );
        assert_eq!(seq.commits, 2);
        assert_eq!(seq.gradients, 3);
        assert_eq!(seq.sigma, g1.sigma);
        assert!((seq.final_cost - g1.final_cost).abs() < 1e-5);
    }

    #[test]
    fn gate2_shared_producer_stays_live_then_disappears_with_exact_incremental_parity() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let view = make_synthetic_view(
            vec![
                vec![(NodeTag::Var(0), vec![])],
                vec![(NodeTag::Var(1), vec![])],
                vec![(NodeTag::Op(OpKind::Sin), vec![0])],
                vec![
                    (NodeTag::Op(OpKind::Mul), vec![2, 2]),
                    (NodeTag::Op(OpKind::Add), vec![0, 1]),
                ],
                vec![
                    (NodeTag::Op(OpKind::Add), vec![2, 1]),
                    (NodeTag::Op(OpKind::Add), vec![0, 1]),
                ],
                vec![(NodeTag::Op(OpKind::Add), vec![3, 4])],
            ],
            5,
        );

        let s0 = ce.init(&view.circuit_for_sigma(&[0, 0, 0, 0, 0, 0]));
        assert_eq!(s0.parents[2].len(), 2);

        let diff1 = CompoundCircuitDiff {
            new_circuit: view.circuit_for_sigma(&[0, 0, 0, 1, 0, 0]),
            directly_changed: vec![CircuitNodeId(3)],
        };
        let (s1_inc, m1) = ce.eval_compound_diff(&s0, &diff1, RefreshMode::Incremental);
        let s1_full = ce.init(&diff1.new_circuit);
        assert_ne!(s1_inc.active_slot[2], usize::MAX);
        assert_eq!(s1_inc.parents[2].len(), 1);
        assert_eq!(m1.departures, 0);
        assert!((s1_inc.total_cost - s1_full.total_cost).abs() < 1e-5);
        for &id in &s1_inc.active {
            for d in 0..EMBED_DIM {
                assert!((s1_inc.h_fwd[id.0][d] - s1_full.h_fwd[id.0][d]).abs() < 1e-5);
                assert!((s1_inc.h_bwd[id.0][d] - s1_full.h_bwd[id.0][d]).abs() < 1e-5);
            }
        }

        let diff2 = CompoundCircuitDiff {
            new_circuit: view.circuit_for_sigma(&[0, 0, 0, 1, 1, 0]),
            directly_changed: vec![CircuitNodeId(4)],
        };
        let (s2_inc, m2) = ce.eval_compound_diff(&s1_inc, &diff2, RefreshMode::Incremental);
        let s2_full = ce.init(&diff2.new_circuit);
        assert_eq!(s2_inc.active_slot[2], usize::MAX);
        assert_eq!(m2.departures, 1);
        assert!((s2_inc.total_cost - s2_full.total_cost).abs() < 1e-5);
    }

    #[test]
    fn dropping_a_branch_must_not_hide_a_cycle_from_the_next_gradient() {
        // Bookkeeping fixture. The batch drops c2 from the output and gives
        // c1 an edge back to c2. Both classes are still inputs to screening.
        let view = make_synthetic_view(
            vec![
                vec![(NodeTag::Var(0), vec![])],
                vec![
                    (NodeTag::Op(OpKind::Sin), vec![0]),
                    (NodeTag::Op(OpKind::Cos), vec![2]),
                ],
                vec![(NodeTag::Op(OpKind::Cos), vec![1])],
                vec![
                    (NodeTag::Op(OpKind::Add), vec![2, 0]),
                    (NodeTag::Op(OpKind::Sin), vec![0]),
                ],
            ],
            3,
        );
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };
        let drop = Trial {
            replacements: vec![(3, 1, -0.5), (1, 1, -0.25)],
        };
        let restore = Trial {
            replacements: vec![(3, 0, -0.5)],
        };
        for mode in [RefreshMode::Incremental, RefreshMode::Full] {
            let mut position = IncumbentPosition::new_frozen(&view, vec![0; 4], &ce);
            assert!(
                position
                    .verify_trial(&drop, CyclePolicy::Reject, mode, &ce)
                    .is_none()
            );
            for (trial, repairs, root) in [(&drop, 1, 1), (&restore, 0, 0)] {
                let verified = position
                    .verify_trial(trial, CyclePolicy::RepairToIncumbent, mode, &ce)
                    .expect("root edit must survive");
                assert_eq!(verified.repairs, repairs);
                position.commit_trial(verified, &ce);
                assert_eq!(position.sigma, [0, 0, 0, root]);
                let fresh = ce.init(&view.circuit_for_sigma(&position.sigma));
                assert_eq!(fresh.active, position.state.active);
                assert_eq!(
                    fresh.total_cost.to_bits(),
                    position.state.total_cost.to_bits()
                );
                assert_eq!(
                    ce.gradient_raw_sum(&fresh).d_h_fwd,
                    ce.gradient_raw_sum(&position.state).d_h_fwd
                );
                assert_eq!(
                    view.all_class_fwd_embeddings(&ce, &fresh, &position.sigma),
                    view.all_class_fwd_embeddings(&ce, &position.state, &position.sigma)
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "class 1 has no acyclic completion")]
    fn reject_a_class_without_an_acyclic_completion_even_if_dormant() {
        let view = make_synthetic_view(
            vec![
                vec![(NodeTag::Var(0), vec![])],
                vec![(NodeTag::Op(OpKind::Sin), vec![1])],
            ],
            0,
        );
        drop(view.deterministic_acyclic_completion());
    }

    #[test]
    fn gate3_simultaneous_swap_cycle_reconciliation_and_permutation_invariance() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let view = make_synthetic_view(
            vec![
                vec![(NodeTag::Var(0), vec![])],
                vec![
                    (NodeTag::Op(OpKind::Sin), vec![0]),
                    (NodeTag::Op(OpKind::Add), vec![2, 0]),
                ],
                vec![
                    (NodeTag::Op(OpKind::Cos), vec![0]),
                    (NodeTag::Op(OpKind::Add), vec![1, 0]),
                ],
                vec![(NodeTag::Op(OpKind::Add), vec![1, 2])],
            ],
            3,
        );
        let fallback = vec![0, 0, 0, 0];
        let mut both = vec![0, 1, 1, 0];
        let mut scratch = CycleScratch::new(4);
        assert!(view.find_cycle_classes_with_scratch(&both, &[], &mut scratch));
        let repairs = view.repair_cycles_to_fallback(&mut both, &fallback, &[(1, -0.5), (2, -0.2)]);
        assert_eq!(repairs, 1);
        assert!(!view.find_cycle_classes_with_scratch(&both, &[], &mut scratch));
        assert_eq!(both[1], 1);
        assert_eq!(both[2], 0);

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let s = a.push_binary(OpKind::Add, x, y);
        let c_half = a.push_const(0.5);
        let c_quarter = a.push_const(0.25);
        let t1 = a.push_binary(OpKind::Mul, s, c_half);
        let t2 = a.push_binary(OpKind::Mul, s, c_quarter);
        let root = a.push_binary(OpKind::Add, t1, t2);
        let mut opt = Optimizer::production().for_lattice(LatticeShape::new([64, 64]));
        let mut eg = opt.egraph();
        let ins = insert_with_witness(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let rc = ins.root;
        let _ = opt.run(&mut eg, rc);
        let g = eg.into_graph();

        let v1 = CompactGraphView::try_from_egraph(&g, rc, Vec::new()).unwrap();
        let c1 = v1.deterministic_acyclic_completion();
        let (w1, _) = v1.witness_from_inserted(&ins, &g, &c1);
        let r1 = run_global_refinement(&v1, w1, &ce, GlobalRefinementConfig::default(), None);

        let mut v2 = CompactGraphView::try_from_egraph(&g, rc, Vec::new()).unwrap();
        for cid in 0..v2.num_classes() {
            v2.class_nodes[cid].reverse();
            v2.class_tags[cid].reverse();
            v2.class_enodes[cid].reverse();
        }
        let c2 = v2.deterministic_acyclic_completion();
        let (w2, _) = v2.witness_from_inserted(&ins, &g, &c2);
        let r2 = run_global_refinement(&v2, w2, &ce, GlobalRefinementConfig::default(), None);
        assert!(
            (r1.final_cost - r2.final_cost).abs() < 1e-5,
            "enumeration order changed final cost: {} vs {}",
            r1.final_cost,
            r2.final_cost
        );
    }

    #[test]
    fn gate4_multipass_incremental_vs_full_drift_and_self_hosted_screener_parity() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let s = a.push_binary(OpKind::Add, x, y);
        let c_half = a.push_const(0.5);
        let c_quarter = a.push_const(0.25);
        let t1 = a.push_binary(OpKind::Mul, s, c_half);
        let t2 = a.push_binary(OpKind::Mul, s, c_quarter);
        let xx = a.push_binary(OpKind::Mul, x, x);
        let sum = a.push_binary(OpKind::Add, t1, t2);
        let root = a.push_binary(OpKind::Add, sum, xx);

        let mut opt = Optimizer::production().for_lattice(LatticeShape::new([64, 64]));
        let mut eg = opt.egraph();
        let ins = insert_with_witness(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let rc = ins.root;
        let _ = opt.run(&mut eg, rc);
        let g = eg.into_graph();

        let view = CompactGraphView::try_from_egraph(&g, rc, Vec::new()).unwrap();
        let comp = view.deterministic_acyclic_completion();
        let (witness, _) = view.witness_from_inserted(&ins, &g, &comp);

        let r0 = run_global_refinement(
            &view,
            witness.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 0,
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        assert_eq!(r0.gradients, 0);
        assert_eq!(r0.batch_evals, 0);
        assert_eq!(r0.commits, 0);
        assert_eq!(r0.dp_runs, 0);
        assert_eq!(r0.materializations, 0);

        let r_inc = run_global_refinement(
            &view,
            witness.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 3,
                refresh_mode: RefreshMode::Incremental,
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        let r_full = run_global_refinement(
            &view,
            witness.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 3,
                refresh_mode: RefreshMode::Full,
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        let mut scr = SelfHostedMoveScreener::compile(512);
        let mut r_jit = run_global_refinement(
            &view,
            witness,
            &ce,
            GlobalRefinementConfig {
                max_passes: 3,
                refresh_mode: RefreshMode::Incremental,
                ..GlobalRefinementConfig::default()
            },
            Some(&mut scr),
        );

        assert_eq!(r_inc.sigma, r_full.sigma);
        assert!((r_inc.final_cost - r_full.final_cost).abs() < 1e-5);
        assert_eq!(r_inc.sigma, r_jit.sigma);
        assert!(r_jit.screener_calls > 0);
        assert_eq!(r_jit.screener_fallbacks, 0);
        let (out_a, _) = r_jit.materialize_once();
        assert_eq!(r_jit.materializations, 1);
        assert!(!out_a.is_empty());
    }

    #[test]
    fn gate5_newly_reachable_inactive_class_and_rejected_compound_batch() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let view = make_synthetic_view(
            vec![
                vec![(NodeTag::Var(0), vec![])],
                vec![(NodeTag::Var(1), vec![])],
                vec![(NodeTag::Op(OpKind::Sin), vec![0])],
                vec![(NodeTag::Op(OpKind::Add), vec![2, 1])],
                vec![
                    (NodeTag::Op(OpKind::Add), vec![0, 1]),
                    (NodeTag::Op(OpKind::Mul), vec![3, 0]),
                ],
            ],
            4,
        );
        let s0 = ce.init(&view.circuit_for_sigma(&[0, 0, 0, 0, 0]));
        assert_eq!(s0.active_slot[2], usize::MAX);
        assert_eq!(s0.active_slot[3], usize::MAX);

        let diff = CompoundCircuitDiff {
            new_circuit: view.circuit_for_sigma(&[0, 0, 0, 0, 1]),
            directly_changed: vec![CircuitNodeId(4)],
        };
        let (s1_inc, m1) = ce.eval_compound_diff(&s0, &diff, RefreshMode::Incremental);
        let s1_full = ce.init(&diff.new_circuit);
        assert_eq!(m1.entrants, 2);
        assert_ne!(s1_inc.active_slot[2], usize::MAX);
        assert_ne!(s1_inc.active_slot[3], usize::MAX);
        assert!((s1_inc.total_cost - s1_full.total_cost).abs() < 1e-5);
        for &id in &s1_inc.active {
            for d in 0..EMBED_DIM {
                assert!((s1_inc.h_fwd[id.0][d] - s1_full.h_fwd[id.0][d]).abs() < 1e-5);
                assert!((s1_inc.h_bwd[id.0][d] - s1_full.h_bwd[id.0][d]).abs() < 1e-5);
            }
        }

        let mut alt_nodes = vec![
            vec![(NodeTag::Var(0), vec![])],
            vec![(NodeTag::Var(1), vec![])],
            vec![
                (NodeTag::Op(OpKind::Add), vec![0, 1]),
                (NodeTag::Op(OpKind::Sin), vec![0]),
            ],
            vec![(NodeTag::Op(OpKind::Mul), vec![2, 1])],
        ];
        let probe = make_synthetic_view(alt_nodes.clone(), 3);
        let c0 = CircuitMatrixCircuitEval::raw_sum_cost(
            &ce.init(&probe.circuit_for_sigma(&[0, 0, 0, 0])),
        );
        let c1 = CircuitMatrixCircuitEval::raw_sum_cost(
            &ce.init(&probe.circuit_for_sigma(&[0, 0, 1, 0])),
        );
        if c1 < c0 {
            alt_nodes[2].swap(0, 1);
        }
        let worse_view = make_synthetic_view(alt_nodes, 3);
        let init_sigma = vec![0, 0, 0, 0];
        let res = run_global_refinement(
            &worse_view,
            init_sigma.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 3,
                screening: ScreeningPolicy::Shuffled(42),
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        assert_eq!(res.sigma, init_sigma);
        assert_eq!(res.commits, 0);
        assert!(matches!(
            res.stop_reason,
            StopReason::RejectedBatch | StopReason::NoChange
        ));
        assert!((res.final_cost - res.initial_cost).abs() < 1e-6);
    }

    #[test]
    fn gate6_screener_scalar_vs_jit_exact_score_and_rank_parity() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };
        let mut scr = SelfHostedMoveScreener::compile(512);

        let mut batch = ScoringBatch::new();
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        };
        for _ in 0..64 {
            let mut g = [0.0f32; EMBED_DIM];
            let mut h_alt = [0.0f32; EMBED_DIM];
            let mut h_cur = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                g[d] = next_f();
                h_alt[d] = next_f();
                h_cur[d] = next_f();
            }
            batch.push(g, h_alt, h_cur);
        }

        let mut c_scalar = RunCounters::default();
        let mut c_jit = RunCounters::default();
        let scalar_scores = screen_scoring_batch(
            &batch,
            ScreeningPolicy::Gradient,
            &mut ScreeningBackend::Scalar,
            0,
            &mut c_scalar,
        );
        let jit_scores = screen_scoring_batch(
            &batch,
            ScreeningPolicy::Gradient,
            &mut ScreeningBackend::SelfHosted(&mut scr),
            0,
            &mut c_jit,
        );
        assert_eq!(c_scalar.screener_fallbacks, 1);
        assert_eq!(c_scalar.screener_calls, 0);
        assert_eq!(c_jit.screener_calls, 1);
        assert_eq!(c_jit.screener_lanes, 64);
        assert_eq!(c_jit.screener_fallbacks, 0);

        let max_err = scalar_scores
            .iter()
            .zip(jit_scores.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "screener max_err={max_err}");

        let mut ord_s: Vec<usize> = (0..64).collect();
        let mut ord_j: Vec<usize> = (0..64).collect();
        ord_s.sort_by(|&a, &b| scalar_scores[a].total_cmp(&scalar_scores[b]));
        ord_j.sort_by(|&a, &b| jit_scores[a].total_cmp(&jit_scores[b]));
        assert_eq!(ord_s, ord_j);

        let view = make_synthetic_view(
            vec![
                vec![(NodeTag::Var(0), vec![])],
                vec![
                    (NodeTag::Op(OpKind::Sin), vec![0]),
                    (NodeTag::Op(OpKind::Cos), vec![0]),
                ],
            ],
            1,
        );
        let r1 = run_global_refinement(
            &view,
            vec![0, 0],
            &ce,
            GlobalRefinementConfig {
                max_passes: 1,
                ..GlobalRefinementConfig::default()
            },
            Some(&mut scr),
        );
        assert_eq!(r1.gradients, 1);
        assert_eq!(r1.dp_runs, 0);
        assert!(r1.batch_evals <= 1);
        assert_eq!(
            r1.counters.full_circuit_builds, 1,
            "incremental mode must perform 0 full circuit builds per candidate"
        );
    }

    #[test]
    fn gate7_semantic_two_independent_improvements_and_overlay_zero_rebuilds() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        // Semantically equivalent alternatives: `(x + 0.0) + (y * 1.0)` vs `x + y`.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let z0 = a.push_const(0.0);
        let c1 = a.push_const(1.0);
        let x_plus_0 = a.push_binary(OpKind::Add, x, z0);
        let y_mul_1 = a.push_binary(OpKind::Mul, y, c1);
        let root = a.push_binary(OpKind::Add, x_plus_0, y_mul_1);

        let mut opt = Optimizer::production().for_lattice(LatticeShape::new([16, 16]));
        let mut eg = opt.egraph();
        let ins = insert_with_witness(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let rc = ins.root;
        let _ = opt.run(&mut eg, rc);
        let g = eg.into_graph();

        let view = CompactGraphView::try_from_egraph(&g, rc, Vec::new()).unwrap();
        let comp = view.deterministic_acyclic_completion();
        let (witness, _) = view.witness_from_inserted(&ins, &g, &comp);

        let mut r_inc = run_global_refinement(
            &view,
            witness.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 3,
                refresh_mode: RefreshMode::Incremental,
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        let r_full = run_global_refinement(
            &view,
            witness.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 3,
                refresh_mode: RefreshMode::Full,
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        assert_eq!(r_inc.sigma, r_full.sigma);
        assert_eq!(r_inc.counters.full_circuit_builds, 1);
        assert_eq!(
            r_inc.counters.overlay_trials,
            r_inc.counters.verified_trials
        );
        assert_eq!(
            r_full.counters.full_circuit_builds,
            1 + r_full.counters.verified_trials
        );
        assert!((r_inc.final_cost - r_full.final_cost).abs() < 1e-6);

        // Verify emitted arena matches source on a real 2D 16x16 lattice.
        let (out_a, out_r) = r_inc.try_materialize_once().unwrap();
        assert_eq!(r_inc.counters.materializations, 1);
        let shape = LatticeShape::new([16, 16]);
        let ck_src = pixelflow_codegen::jit_cache::FrameImages::new(None)
            .profile_extracted(a.term(root), shape)
            .unwrap();
        let ck_opt = pixelflow_codegen::jit_cache::FrameImages::new(None)
            .profile_extracted(out_a.term(out_r), shape)
            .unwrap();
        let origin = [0.0f32, 0.0f32];
        let mut buf_src = vec![0.0f32; 256];
        let mut buf_opt = vec![0.0f32; 256];
        let ctx = [std::ptr::null::<f32>(), origin.as_ptr()];
        unsafe {
            ck_src.code.call(ctx.as_ptr(), buf_src.as_mut_ptr(), 16);
            ck_opt.code.call(ctx.as_ptr(), buf_opt.as_mut_ptr(), 16);
        }
        for (&s, &o) in buf_src.iter().zip(buf_opt.iter()) {
            assert!((s - o).abs() < 1e-5, "numeric mismatch: src={s} opt={o}");
        }
    }

    #[test]
    fn gate8_sequential_topk_cyclic_and_misleading_gradient_plus_global_split_retry() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        // Class 0: Var(0)
        // Class 1: [Exp(0), Add(1, 0) /* self-cycle! */, Mul(0, 0)]
        // Class 2: [Exp(0), Sin(0)]
        // Class 3 (root): [Add(1, 2)]
        let mut class_nodes = vec![
            vec![(NodeTag::Var(0), vec![])],
            vec![
                (NodeTag::Op(OpKind::Exp), vec![0]),
                (NodeTag::Op(OpKind::Add), vec![1, 0]),
                (NodeTag::Op(OpKind::Mul), vec![0, 0]),
            ],
            vec![
                (NodeTag::Op(OpKind::Exp), vec![0]),
                (NodeTag::Op(OpKind::Sin), vec![0]),
            ],
            vec![(NodeTag::Op(OpKind::Add), vec![1, 2])],
        ];
        // Ensure Mul(0, 0) is strictly cheaper than Exp(0) on class 1, and
        // orient class 2 so index 1 is strictly WORSE than index 0.
        let probe = make_synthetic_view(class_nodes.clone(), 3);
        let c_base = CircuitMatrixCircuitEval::raw_sum_cost(
            &ce.init(&probe.circuit_for_sigma(&[0, 0, 0, 0])),
        );
        let c_c1 = CircuitMatrixCircuitEval::raw_sum_cost(
            &ce.init(&probe.circuit_for_sigma(&[0, 2, 0, 0])),
        );
        if c_c1 >= c_base {
            class_nodes[1].swap(0, 2);
        }
        let probe2 = make_synthetic_view(class_nodes.clone(), 3);
        let c_b2 = CircuitMatrixCircuitEval::raw_sum_cost(
            &ce.init(&probe2.circuit_for_sigma(&[0, 0, 0, 0])),
        );
        let c_c2 = CircuitMatrixCircuitEval::raw_sum_cost(
            &ce.init(&probe2.circuit_for_sigma(&[0, 0, 1, 0])),
        );
        if c_c2 < c_b2 {
            class_nodes[2].swap(0, 1);
        }
        let view = make_synthetic_view(class_nodes, 3);
        let init_sigma = vec![0, 0, 0, 0];

        // Sequential top-k inspects cyclic candidate + misleadingly ranked
        // candidates, rejects the cycle, commits the legal improving singleton,
        // and matches Full refresh bit-for-bit (including winner re-eval if later
        // trials overwrote scratch!).
        let mut scr = SelfHostedMoveScreener::compile(512);
        let seq_inc = run_sequential_refinement(
            &view,
            init_sigma.clone(),
            &ce,
            SequentialConfig {
                verify_k: 4,
                max_steps: 4,
                refresh_mode: RefreshMode::Incremental,
                screening: ScreeningPolicy::Shuffled(7),
                accept_tol: 1e-6,
            },
            Some(&mut scr),
        );
        let seq_full = run_sequential_refinement(
            &view,
            init_sigma.clone(),
            &ce,
            SequentialConfig {
                verify_k: 4,
                max_steps: 4,
                refresh_mode: RefreshMode::Full,
                screening: ScreeningPolicy::Shuffled(7),
                accept_tol: 1e-6,
            },
            None,
        );
        assert_eq!(seq_inc.sigma, seq_full.sigma);
        assert_eq!(seq_inc.commits, 1);
        assert_eq!(seq_inc.counters.full_circuit_builds, 1);
        assert!(
            seq_inc.screener_calls > 0,
            "sequential must use SelfHostedMoveScreener when provided"
        );
        assert_eq!(seq_inc.screener_fallbacks, 0);
        assert_eq!(seq_full.screener_calls, 0);
        assert!(seq_full.screener_fallbacks > 0);
        assert!((seq_inc.final_cost - seq_full.final_cost).abs() < 1e-6);

        // Global rejected batch: verify disabled retains incumbent caches untouched,
        // while enabled prefix-halving recovers the improving prefix!
        let g_no_split = run_global_refinement(
            &view,
            init_sigma.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 2,
                split_rejected_batch: false,
                screening: ScreeningPolicy::Gradient,
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        let g_split = run_global_refinement(
            &view,
            init_sigma.clone(),
            &ce,
            GlobalRefinementConfig {
                max_passes: 2,
                split_rejected_batch: true,
                screening: ScreeningPolicy::Gradient,
                ..GlobalRefinementConfig::default()
            },
            None,
        );
        assert!(g_split.final_cost <= g_no_split.final_cost + 1e-6);
        // Verify rejected pass leaves `state` identical to full `ce.init` of retained sigma.
        let ref_state = ce.init(&view.circuit_for_sigma(&g_no_split.sigma));
        assert!((g_no_split.state.total_cost - ref_state.total_cost).abs() < 1e-6);
        for &id in &g_no_split.state.active {
            for d in 0..EMBED_DIM {
                assert!((g_no_split.state.h_fwd[id.0][d] - ref_state.h_fwd[id.0][d]).abs() < 1e-6);
                assert!((g_no_split.state.h_bwd[id.0][d] - ref_state.h_bwd[id.0][d]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn gate9_eclass_union_remapping_and_interleaved_single_materialization() {
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        // Part A: E-class union changing compact IDs preserves witness and exact embeddings.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c0 = a.push_const(0.0);
        let x0 = a.push_binary(OpKind::Add, x, c0);
        let root = a.push_binary(OpKind::Mul, x0, y);

        let mut eg = EGraph::new();
        let ins = insert_with_witness(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let v_before = CompactGraphView::try_from_egraph(&eg, ins.root, Vec::new()).unwrap();
        let comp_b = v_before.deterministic_acyclic_completion();
        let (_sig_b, rep_b) = v_before.witness_from_inserted(&ins, &eg, &comp_b);
        assert_eq!(rep_b, 0);

        // Union `x + 0` with `x`, changing canonical class IDs and triggering a witness conflict!
        let c_x = ins
            .entries
            .iter()
            .find(|(_, _, n)| *n == ENode::Var(0))
            .unwrap()
            .0;
        let c_x0 = ins
            .entries
            .iter()
            .find(|(_, _, n)| {
                matches!(
                    n,
                    ENode::Op {
                        op: OpKind::Add,
                        ..
                    }
                )
            })
            .unwrap()
            .0;
        eg.union(c_x, c_x0);
        eg.rebuild();

        let v_after = CompactGraphView::try_from_egraph(&eg, ins.root, Vec::new()).unwrap();
        assert!(
            v_after.num_classes() < v_before.num_classes(),
            "union must shrink compact classes"
        );
        let comp_a = v_after.deterministic_acyclic_completion();
        let (sig_a, rep_a) = v_after.witness_from_inserted(&ins, &eg, &comp_a);
        assert!(
            rep_a >= 1,
            "merging two witness nodes into one canonical class must log a repair"
        );
        let st_a = ce.init(&v_after.circuit_for_sigma(&sig_a));
        assert!(CircuitMatrixCircuitEval::raw_sum_cost(&st_a).is_finite());

        // Part B: Multi-round interleaved refinement with ZERO inner materializations
        // and strictly ONE final materialization at the outer boundary!
        let mut a2 = ExprArena::new();
        let x = a2.push_var(0);
        let y = a2.push_var(1);
        let c1 = a2.push_const(0.5);
        let c2 = a2.push_const(0.25);
        let s = a2.push_binary(OpKind::Add, x, y);
        let p1 = a2.push_binary(OpKind::Mul, s, c1);
        let p2 = a2.push_binary(OpKind::Mul, s, c2);
        let root2 = a2.push_binary(OpKind::Add, p1, p2);

        let mut scr = SelfHostedMoveScreener::compile(512);
        let mut intl = run_interleaved_refinement(
            ProgramSpec {
                arena: &a2,
                root: root2,
                shape: LatticeShape::new([16, 16]),
            },
            &ce,
            InterleavedConfig {
                max_rounds: 4,
                commit_per_round: 12,
                max_commits: 48,
                refresh_mode: RefreshMode::Incremental,
                screening: ScreeningPolicy::Gradient,
                split_rejected_batch: true,
                accept_tol: 1e-6,
            },
            Some(&mut scr),
        )
        .unwrap();

        assert_eq!(
            intl.counters.materializations, 0,
            "interleaved run must perform 0 inner arena materializations"
        );
        assert!(intl.counters.rewrites_committed > 0);
        assert!(intl.counters.screener_calls > 0);
        assert_eq!(intl.counters.screener_fallbacks, 0);

        let (out_a, out_r) = intl.try_materialize_once().unwrap();
        assert_eq!(intl.counters.materializations, 1);

        // Expansion with 0 adoption budget (accept_tol = f64::INFINITY) preserves DAG unless repaired.
        let intl_no_adopt = run_interleaved_refinement(
            ProgramSpec {
                arena: &a2,
                root: root2,
                shape: LatticeShape::new([16, 16]),
            },
            &ce,
            InterleavedConfig {
                max_rounds: 2,
                commit_per_round: 6,
                max_commits: 12,
                accept_tol: f64::INFINITY,
                ..InterleavedConfig::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(intl_no_adopt.counters.commits, 0);
        assert_eq!(intl_no_adopt.counters.accepted_changes, 0);
        assert_eq!(intl_no_adopt.counters.materializations, 0);
        assert!(!out_a.is_empty());
        let _root = out_a.at(out_r);
    }

    #[test]
    fn gate10_typed_literals_lossless_and_unsupported_nodes_refused_explicitly() {
        // 1. Unsupported ENode variants MUST return Err(UnsupportedENode), never Var!
        let err_extent = try_enode_to_tag(&ENode::Extent(0));
        assert!(matches!(
            err_extent,
            Err(GlobalRefinementError::UnsupportedENode(_))
        ));

        // 2. Typed literals (`Lit::Mask(true)`, `Lit::Mask(false)`, `Lit::Int(-7)`)
        //    must round-trip losslessly through `insert_with_witness` -> `CompactGraphView` -> `try_to_arena`!
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let m_true = a.push_lit(Lit::Mask(true));
        let sel = a.push_ternary(OpKind::If, m_true, x, y);

        let mut eg = EGraph::new();
        let ins = insert_with_witness(a.term(sel), &mut eg, Vocabulary::Runtime).unwrap();
        let view = CompactGraphView::try_from_egraph(&eg, ins.root, Vec::new()).unwrap();
        let comp = view.deterministic_acyclic_completion();
        let (sig, repairs) = view.witness_from_inserted(&ins, &eg, &comp);
        assert_eq!(repairs, 0);
        let circ = view.circuit_for_sigma(&sig);
        let (out_a, out_r) = circ.try_to_arena().unwrap();
        assert!(
            out_a
                .dag()
                .iter()
                .any(|n| *n.get() == pixelflow_ir::ExprData::Const(Lit::Mask(true))),
            "Lit::Mask(true) must survive lossless round-trip without turning into 0.0"
        );
        let _root = out_a.at(out_r);

        // 3. Empty alternatives (single-choice classes) stop cleanly with NoChange & 0 commits.
        let (vocab, eval, cache) = eval_fixture();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };
        let r_empty = run_global_refinement(
            &view,
            sig.clone(),
            &ce,
            GlobalRefinementConfig::default(),
            None,
        );
        assert_eq!(r_empty.stop_reason, StopReason::NoChange);
        assert_eq!(r_empty.commits, 0);
        assert_eq!(r_empty.counters.full_circuit_builds, 1);

        // 4. Repeated identical runs are 100% deterministic.
        let r_rep1 = run_global_refinement(
            &view,
            sig.clone(),
            &ce,
            GlobalRefinementConfig::default(),
            None,
        );
        let r_rep2 =
            run_global_refinement(&view, sig, &ce, GlobalRefinementConfig::default(), None);
        assert_eq!(r_rep1.sigma, r_rep2.sigma);
        assert_eq!(r_rep1.final_cost.to_bits(), r_rep2.final_cost.to_bits());
    }
}
