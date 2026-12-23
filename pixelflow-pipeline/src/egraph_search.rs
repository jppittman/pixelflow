//! Unified incremental & differentiable e-graph extraction (`EGraphPosition`,
//! `IncrementalEvaluator`, `DifferentiableEvaluator`).
//!
//! Turns an e-graph into a differentiable search space where **every e-class
//! is a collection of competing implementations in the same learned vector
//! space**:
//! - `EGraphPosition` owns the current acyclic selection `σ(c)` over all
//!   e-classes, plus active reachability / sharing refcounts.
//! - `IncrementalEvaluator` (`init` / `delta` / `apply`) is implemented by
//!   `LatencyPriorIncremental`, `CriticalPathIncremental`, and
//!   `CircuitMatrixIncremental` over the exact same `EGraphPosition`.
//! - `DifferentiableEvaluator` adds `gradient(&state)` (one backward pass on
//!   the active subgraph giving `∇_{h_c} T̂` per active e-class `c`) so
//!   screening **any** legal e-graph move `(c -> alt)` — including topology
//!   changes — is a single `EMBED_DIM` dot product:
//!   `ΔT̂ ≈ ∇_{h_c} T̂ · (h_alt - h_{σ(c)})`.

use pixelflow_ir::{ExprArena, ExprId, OpKind};
use pixelflow_search::egraph::{CostModel, EClassId, EGraph, ENode, Extraction};

use crate::bitsliced_extract::{
    BitMask, BitSlicedEGraph, BitSlicedScratch, BitSlicedScratch64, CompactMove, quadratic_masks,
    truth_table_masks,
};
use crate::factor_pgo::{CircuitMatrixEvaluator, EMBED_DIM, KernelSummaryCache, NodeTag, OpVocab};

// ============================================================================
// Core Traits: Position owns the extraction; Evaluators consume moves
// ============================================================================

/// A legal e-graph move: replace e-class `class`'s selected representative
/// with its `alt_idx`-th e-node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub class: EClassId,
    pub alt_idx: usize,
}

/// Incremental cost evaluator over an [`EGraphPosition`].
///
/// Implemented uniformly by `LatencyPrior`, `CriticalPath`, and
/// `CircuitMatrixEvaluator` so search, evaluation, and move ordering can be
/// varied independently.
pub trait IncrementalEvaluator {
    type State;

    /// Initialize evaluator state from `pos`.
    fn init(&self, pos: &EGraphPosition<'_>) -> Self::State;

    /// Current scalar cost of `state` (lower is better).
    fn cost(&self, state: &Self::State) -> f64;

    /// Exact cost delta `new_cost - old_cost` for applying `mv` to `pos`
    /// (returns `None` if `mv` would introduce a cycle).
    fn delta(&self, pos: &EGraphPosition<'_>, state: &Self::State, mv: Move) -> Option<f64>;

    /// Commit `mv` (already applied to `new_pos`) into `state`.
    fn apply(&self, new_pos: &EGraphPosition<'_>, state: &mut Self::State, mv: Move);
}

/// An [`IncrementalEvaluator`] that also supplies a single-pass gradient for
/// `O(D)` dot-product move screening across all legal moves.
pub trait DifferentiableEvaluator: IncrementalEvaluator {
    type Gradient;

    /// Compute cost sensitivities with respect to every active e-class's
    /// embedding in a single backward pass.
    fn gradient(&self, pos: &EGraphPosition<'_>, state: &Self::State) -> Self::Gradient;

    /// Fast first-order screening estimate `∇_{h_c} T̂ · (h_alt - h_{σ(c)})`
    /// for any legal move `mv` (returns `None` if `alt` has no cached embedding).
    fn screen_move(
        &self,
        pos: &EGraphPosition<'_>,
        state: &Self::State,
        grad: &Self::Gradient,
        mv: Move,
    ) -> Option<f32>;
}

// ============================================================================
// EGraphPosition: owns the current extraction + acyclic e-class ordering
// ============================================================================

/// The search position inside a saturated [`EGraph`].
///
/// Maintains:
/// - `extraction`: valid acyclic `Extraction` for the root (backed by
///   `Extraction::try_swap` for cycle-safe moves).
/// - `active`: active reachable canonical e-classes in topological post-order
///   (children strictly before parents).
/// - `active_index`: `class_id -> position in active` (or `None` if inactive).
pub struct EGraphPosition<'g> {
    pub egraph: &'g EGraph,
    pub root: EClassId,
    pub extraction: Extraction<'g>,
    /// Active reachable canonical e-classes in post-order (children before parents).
    pub active: Vec<EClassId>,
    /// Reverse map: canonical `class.index()` -> index in `active` (`usize::MAX` if inactive).
    pub active_slot: Vec<usize>,
    /// Children of each active class's chosen node (as indices into `active`).
    pub active_children: Vec<Vec<usize>>,
    /// Parents (consumers) of each active class (as indices into `active`).
    pub active_parents: Vec<Vec<usize>>,
}

impl<'g> EGraphPosition<'g> {
    /// Bootstrap a fresh search position from `egraph` and `root` with zero
    /// prior cost-model bias.
    #[must_use]
    pub fn bootstrap(egraph: &'g EGraph, root: EClassId) -> Self {
        let extraction = Extraction::bootstrap(egraph, root);
        Self::from_extraction(egraph, root, extraction)
    }

    /// Build a position from an existing valid [`Extraction`].
    #[must_use]
    pub fn from_extraction(egraph: &'g EGraph, root: EClassId, extraction: Extraction<'g>) -> Self {
        let num_classes = egraph.num_classes();
        let active = extraction.active_classes();
        let mut active_slot = vec![usize::MAX; num_classes];
        for (slot, &c) in active.iter().enumerate() {
            active_slot[c.index()] = slot;
        }
        let m = active.len();
        let mut active_children = vec![Vec::new(); m];
        let mut active_parents = vec![Vec::new(); m];
        for (slot, &c) in active.iter().enumerate() {
            if let Some(nidx) = extraction.choice(c)
                && let Some(node) = egraph.nodes(c).nth(nidx)
            {
                for child in node.children() {
                    let cc = egraph.find(child);
                    let cslot = active_slot[cc.index()];
                    if cslot != usize::MAX {
                        active_children[slot].push(cslot);
                        active_parents[cslot].push(slot);
                    }
                }
            }
        }
        Self {
            egraph,
            root: egraph.find(root),
            extraction,
            active,
            active_slot,
            active_children,
            active_parents,
        }
    }

    /// Enumerate all legal single-class moves on active multi-node e-classes.
    #[must_use]
    pub fn legal_moves(&self) -> Vec<Move> {
        let mut moves = Vec::new();
        for &c in &self.active {
            let Some(cur) = self.extraction.choice(c) else {
                continue;
            };
            let count = self.egraph.nodes(c).count();
            if count <= 1 {
                continue;
            }
            for alt_idx in 0..count {
                if alt_idx != cur {
                    moves.push(Move { class: c, alt_idx });
                }
            }
        }
        moves
    }

    /// Try applying `mv`, returning the new cycle-checked position if legal.
    #[must_use]
    pub fn try_apply(&self, mv: Move) -> Option<Self> {
        let next_ex = self.extraction.try_swap(mv.class, mv.alt_idx)?;
        Some(Self::from_extraction(self.egraph, self.root, next_ex))
    }

    /// Simultaneously apply multiple distinct-e-class moves in one atomic
    /// compound step (no order-dependent intermediate cycles).
    #[must_use]
    pub fn try_apply_many(&self, moves: &[Move]) -> Option<Self> {
        let swaps: Vec<(EClassId, usize)> = moves.iter().map(|m| (m.class, m.alt_idx)).collect();
        let next_ex = self.extraction.try_swap_many(&swaps)?;
        Some(Self::from_extraction(self.egraph, self.root, next_ex))
    }

    /// Materialize the current position into an `(ExprArena, ExprId)`.
    #[must_use]
    pub fn to_arena(&self) -> (ExprArena, ExprId) {
        self.extraction.to_arena()
    }
}

fn enode_tag(node: &ENode) -> NodeTag {
    crate::global_refinement::try_enode_to_tag(node)
        .unwrap_or_else(|e| panic!("circuit evaluator cannot represent {node:?}: {e:?}"))
}

// ============================================================================
// Evaluator 1: LatencyPriorIncremental (exact DAG op-cost sum)
// ============================================================================

pub struct LatencyPriorIncremental {
    pub prior: CostModel,
}

#[derive(Clone, Debug)]
pub struct ScalarState {
    pub cost: f64,
}

impl LatencyPriorIncremental {
    fn score_pos(&self, pos: &EGraphPosition<'_>) -> f64 {
        let mut total = 0usize;
        for &c in &pos.active {
            if let Some(idx) = pos.extraction.choice(c)
                && let Some(node) = pos.egraph.nodes(c).nth(idx)
                && let ENode::Op { op, .. } = node
            {
                total += self.prior.cost(*op);
            }
        }
        total as f64
    }
}

impl IncrementalEvaluator for LatencyPriorIncremental {
    type State = ScalarState;

    fn init(&self, pos: &EGraphPosition<'_>) -> Self::State {
        ScalarState {
            cost: self.score_pos(pos),
        }
    }

    fn cost(&self, state: &Self::State) -> f64 {
        state.cost
    }

    fn delta(&self, pos: &EGraphPosition<'_>, state: &Self::State, mv: Move) -> Option<f64> {
        let next = pos.try_apply(mv)?;
        Some(self.score_pos(&next) - state.cost)
    }

    fn apply(&self, new_pos: &EGraphPosition<'_>, state: &mut Self::State, _mv: Move) {
        state.cost = self.score_pos(new_pos);
    }
}

// ============================================================================
// Evaluator 2: CriticalPathIncremental (exact max-plus DP)
// ============================================================================

pub struct CriticalPathIncremental {
    pub prior: CostModel,
}

impl CriticalPathIncremental {
    fn score_pos(&self, pos: &EGraphPosition<'_>) -> f64 {
        let m = pos.active.len();
        let mut dp = vec![0usize; m];
        for (slot, &c) in pos.active.iter().enumerate() {
            let self_cost = pos
                .extraction
                .choice(c)
                .and_then(|idx| pos.egraph.nodes(c).nth(idx))
                .map_or(0, |n| match n {
                    ENode::Op { op, .. } => self.prior.cost(*op),
                    _ => 0,
                });
            let max_child = pos.active_children[slot]
                .iter()
                .map(|&j| dp[j])
                .max()
                .unwrap_or(0);
            dp[slot] = max_child + self_cost;
        }
        dp.last().copied().unwrap_or(0) as f64
    }
}

impl IncrementalEvaluator for CriticalPathIncremental {
    type State = ScalarState;

    fn init(&self, pos: &EGraphPosition<'_>) -> Self::State {
        ScalarState {
            cost: self.score_pos(pos),
        }
    }

    fn cost(&self, state: &Self::State) -> f64 {
        state.cost
    }

    fn delta(&self, pos: &EGraphPosition<'_>, state: &Self::State, mv: Move) -> Option<f64> {
        let next = pos.try_apply(mv)?;
        Some(self.score_pos(&next) - state.cost)
    }

    fn apply(&self, new_pos: &EGraphPosition<'_>, state: &mut Self::State, _mv: Move) {
        state.cost = self.score_pos(new_pos);
    }
}

// ============================================================================
// Evaluator 3: CircuitMatrixIncremental (All-E-Node Embeddings + Differentiable)
// ============================================================================

/// Cached state for [`CircuitMatrixIncremental`]:
/// - `class_h_fwd[c.index()]`: forward embedding `h_{σ(c)}` for EVERY e-class `c`
///   in the e-graph (selected and unselected alike!).
/// - `enode_h_fwd[c.index()][node_idx]`: forward embedding `h_n` for EVERY
///   e-node `n` in the e-graph — so any move `(c -> alt)` immediately knows
///   `h_alt - h_{σ(c)}`!
/// - `active_h_bwd[slot]`: backward consumer context for every active e-class.
/// - `active_node_cost[slot]`: strictly-positive per-node `softplus` cost.
#[derive(Clone, Debug)]
pub struct CircuitEGraphState {
    /// Forward embedding `h_{σ(c)}` for every canonical e-class in the e-graph.
    pub class_h_fwd: Vec<[f32; EMBED_DIM]>,
    /// Forward embedding `h_n` for every e-node `n` in every e-class `c`.
    pub enode_h_fwd: Vec<Vec<[f32; EMBED_DIM]>>,
    /// Backward consumer context `h_bwd` for each active slot `0..pos.active.len()`.
    pub active_h_bwd: Vec<[f32; EMBED_DIM]>,
    /// Per-active-node logit `z_i` for exact gradient computation.
    pub active_node_z: Vec<f32>,
    /// Sum of strictly positive per-node costs `Σ softplus(z_i)`.
    pub total_cost: f32,
    /// Predicted log-time `ln(total_cost + eps)`.
    pub pred: f32,
}

/// Per-active-class gradient `∇_{h_c} T̂` computed in ONE backward pass.
#[derive(Clone, Debug)]
pub struct EGraphCostGrads {
    /// `∂T̂ / ∂h_fwd[slot]` for each active slot `0..pos.active.len()`.
    pub d_h_fwd: Vec<[f32; EMBED_DIM]>,
}

/// Reusable zero-allocation scratch buffers for [`CircuitMatrixIncremental::delta_from_bitsliced_u64`]
/// and [`CircuitMatrixIncremental::delta_from_compound_512`].
pub struct DeltaScratch {
    fwd_dirty_flag: Vec<bool>,
    fwd_dirty: Vec<usize>,
    fwd_computed: Vec<bool>,
    fwd_slot: Vec<usize>,
    fwd_vals: Vec<(usize, [f32; EMBED_DIM])>,
    bwd_dirty_flag: Vec<bool>,
    bwd_dirty: Vec<usize>,
    bwd_computed: Vec<bool>,
    bwd_slot: Vec<usize>,
    bwd_vals: Vec<(usize, [f32; EMBED_DIM])>,
    enter_list: Vec<usize>,
    leave_list: Vec<usize>,
    /// Per-compact-class override node for compound subsets (`usize::MAX` = unchanged).
    override_node: Vec<usize>,
}

impl DeltaScratch {
    #[must_use]
    pub fn new(c_len: usize) -> Self {
        Self {
            fwd_dirty_flag: vec![false; c_len],
            fwd_dirty: Vec::with_capacity(32),
            fwd_computed: vec![false; c_len],
            fwd_slot: vec![usize::MAX; c_len],
            fwd_vals: Vec::with_capacity(32),
            bwd_dirty_flag: vec![false; c_len],
            bwd_dirty: Vec::with_capacity(32),
            bwd_computed: vec![false; c_len],
            bwd_slot: vec![usize::MAX; c_len],
            bwd_vals: Vec::with_capacity(32),
            enter_list: Vec::with_capacity(16),
            leave_list: Vec::with_capacity(16),
            override_node: vec![usize::MAX; c_len],
        }
    }
}

/// Differentiable, all-e-node-cached evaluator backed by [`CircuitMatrixEvaluator`].
pub struct CircuitMatrixIncremental<'a> {
    pub eval: &'a CircuitMatrixEvaluator,
    pub vocab: &'a OpVocab,
    pub cache: &'a KernelSummaryCache,
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

const LOG_TIME_EPS: f32 = 1e-3;

#[inline]
fn matvec_add(out: &mut [f32; EMBED_DIM], w: &[[f32; EMBED_DIM]; EMBED_DIM], x: &[f32; EMBED_DIM]) {
    for i in 0..EMBED_DIM {
        let mut acc = out[i];
        let row = &w[i];
        for j in 0..EMBED_DIM {
            acc += row[j] * x[j];
        }
        out[i] = acc;
    }
}

#[inline]
fn matvec_t(w: &[[f32; EMBED_DIM]; EMBED_DIM], v: &[f32; EMBED_DIM]) -> [f32; EMBED_DIM] {
    let mut out = [0.0f32; EMBED_DIM];
    for r in 0..EMBED_DIM {
        let vr = v[r];
        let row = &w[r];
        for c in 0..EMBED_DIM {
            out[c] += vr * row[c];
        }
    }
    out
}

impl<'a> CircuitMatrixIncremental<'a> {
    /// Compute the forward embedding `h_n = F_θ(e_n, h_{σ(c_1)}, ...)` for a
    /// single e-node `node` given the current per-class embeddings `class_h`.
    fn eval_enode_fwd(
        &self,
        egraph: &EGraph,
        node: &ENode,
        class_h: &[[f32; EMBED_DIM]],
    ) -> [f32; EMBED_DIM] {
        let tag = enode_tag(node);
        let mut pre = self.eval.tag_embedding(tag, self.vocab, self.cache);
        let children: Vec<usize> = node
            .children()
            .into_iter()
            .map(|c| egraph.find(c).index())
            .collect();

        match (tag, children.as_slice()) {
            (NodeTag::Op(OpKind::Mul), &[x, y]) => {
                let hx = &class_h[x];
                let hy = &class_h[y];
                let mut s = [0.0f32; EMBED_DIM];
                let mut p = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    s[d] = hx[d] + hy[d];
                    p[d] = hx[d] * hy[d];
                }
                matvec_add(&mut pre, &self.eval.w_bc, &s);
                matvec_add(&mut pre, &self.eval.w_prod, &p);
            }
            (NodeTag::Op(OpKind::MulAdd), &[x, y, z]) => {
                let hx = &class_h[x];
                let hy = &class_h[y];
                let hz = &class_h[z];
                let mut s = [0.0f32; EMBED_DIM];
                let mut p = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    s[d] = hx[d] + hy[d];
                    p[d] = hx[d] * hy[d];
                }
                matvec_add(&mut pre, &self.eval.w_bc, &s);
                matvec_add(&mut pre, &self.eval.w_prod, &p);
                matvec_add(&mut pre, &self.eval.w_a, hz);
            }
            (_, kids) if !kids.is_empty() => {
                let mut sum_a = [0.0f32; EMBED_DIM];
                for &j in kids {
                    for d in 0..EMBED_DIM {
                        sum_a[d] += class_h[j][d];
                    }
                }
                matvec_add(&mut pre, &self.eval.w_a, &sum_a);
            }
            _ => {}
        }

        let mut out = [0.0f32; EMBED_DIM];
        for d in 0..EMBED_DIM {
            out[d] = pre[d].tanh();
        }
        out
    }

    /// Compute `h_bwd` for a single active slot in `pos` given `h_bwd` of all
    /// its parents (`pslot > slot`).
    fn eval_active_bwd_slot(
        &self,
        pos: &EGraphPosition<'_>,
        slot: usize,
        active_h_bwd: &[[f32; EMBED_DIM]],
    ) -> [f32; EMBED_DIM] {
        let egraph = pos.egraph;
        let c = pos.active[slot];
        let node = pos
            .extraction
            .choice(c)
            .and_then(|idx| egraph.nodes(c).nth(idx));
        let tag = enode_tag(node.expect("active circuit operand must have a selected e-node"));
        let mut pre = self.eval.tag_embedding(tag, self.vocab, self.cache);

        let mut sum_at = [0.0f32; EMBED_DIM];
        let mut sum_bct = [0.0f32; EMBED_DIM];
        let mut has_at = false;
        let mut has_bct = false;

        // Parents are appended in active order, once per use. Visit
        // each distinct parent once, then account for every operand.
        // In mul_add(x, y, x) the two edges from x are B and A.
        for uses in pos.active_parents[slot].chunk_by(|a, b| a == b) {
            let pslot = uses[0];
            let pc = pos.active[pslot];
            let pnode = pos
                .extraction
                .choice(pc)
                .and_then(|idx| pos.egraph.nodes(pc).nth(idx))
                .expect("an active consumer must have a selected e-node");
            let ptag = enode_tag(pnode);
            let pchildren = &pos.active_children[pslot];
            for (port, &child) in pchildren.iter().enumerate() {
                if child != slot {
                    continue;
                }
                let sum =
                    if ptag.channel(pchildren.len(), port) == crate::factor_pgo::InputChannel::A {
                        has_at = true;
                        &mut sum_at
                    } else {
                        has_bct = true;
                        &mut sum_bct
                    };
                for d in 0..EMBED_DIM {
                    sum[d] += active_h_bwd[pslot][d];
                }
            }
        }
        if has_at {
            matvec_add(&mut pre, &self.eval.w_at, &sum_at);
        }
        if has_bct {
            matvec_add(&mut pre, &self.eval.w_bct, &sum_bct);
        }
        let mut out = [0.0f32; EMBED_DIM];
        for d in 0..EMBED_DIM {
            out[d] = pre[d].tanh();
        }
        out
    }

    #[inline]
    fn eval_node_z(&self, hf: &[f32; EMBED_DIM], hb: &[f32; EMBED_DIM]) -> f32 {
        let mut z = self.eval.b_r2;
        for d in 0..EMBED_DIM {
            z += self.eval.w_lin_fwd[d] * hf[d] + self.eval.w_lin_bwd[d] * hb[d];
        }
        z
    }

    /// Check whether active class `c`'s parent multiset (by canonical `EClassId`)
    /// is identical between `old_pos` (at `old_slot`) and `new_pos` (at `new_slot`).
    #[inline]
    fn parents_identical(
        old_pos: &EGraphPosition<'_>,
        new_pos: &EGraphPosition<'_>,
        old_slot: usize,
        new_slot: usize,
    ) -> bool {
        let op = &old_pos.active_parents[old_slot];
        let np = &new_pos.active_parents[new_slot];
        if op.len() != np.len() {
            return false;
        }
        if op.is_empty() {
            return true;
        }
        if op.len() == 1 {
            return old_pos.active[op[0]] == new_pos.active[np[0]];
        }
        // Small fan-out: check every new parent exists in old parents with same multiplicity.
        // (For 2..8 parents this avoids any heap allocation.)
        for &ps in np {
            let pc = new_pos.active[ps];
            let new_cnt = np.iter().filter(|&&q| new_pos.active[q] == pc).count();
            let old_cnt = op.iter().filter(|&&q| old_pos.active[q] == pc).count();
            if new_cnt != old_cnt {
                return false;
            }
        }
        true
    }

    /// Sparse NNUE dirty-cone evaluation of moving from `old_pos`/`state` to
    /// `new_pos` via `mv`.
    ///
    /// Recomputes `h_fwd` ONLY for the forward dirty cone (changed class,
    /// newly activated classes, and their active ancestors) and `h_bwd` ONLY
    /// for the backward dirty cone (changed class, newly activated classes,
    /// classes whose parent set changed, and their active descendants).
    /// Does NOT touch `enode_h_fwd` (only updated on accepted moves in `apply`).
    fn sparse_delta_eval(
        &self,
        old_pos: &EGraphPosition<'_>,
        state: &CircuitEGraphState,
        new_pos: &EGraphPosition<'_>,
        mv: Move,
    ) -> f32 {
        let egraph = new_pos.egraph;
        let mv_canon = egraph.find(mv.class);
        let m = new_pos.active.len();

        // 1. Forward dirty cone: only recompute `h_fwd` for dirty active slots.
        let mut fwd_dirty = vec![false; m];
        let mut active_h_fwd = vec![[0.0f32; EMBED_DIM]; m];
        // Scratch overlay for dirty classes so `eval_enode_fwd` sees updated children
        // without cloning the entire `num_classes` table.
        let mut class_h_override: Vec<(usize, [f32; EMBED_DIM])> = Vec::new();

        for (slot, &c) in new_pos.active.iter().enumerate() {
            let old_slot = old_pos.active_slot[c.index()];
            let is_dirty = c == mv_canon
                || old_slot == usize::MAX
                || new_pos.active_children[slot]
                    .iter()
                    .any(|&cslot| fwd_dirty[cslot]);
            if is_dirty {
                fwd_dirty[slot] = true;
                let h = if let Some(idx) = new_pos.extraction.choice(c) {
                    if let Some(node) = egraph.nodes(c).nth(idx) {
                        self.eval_enode_fwd_active(new_pos, node, &active_h_fwd, &state.class_h_fwd)
                    } else {
                        [0.0f32; EMBED_DIM]
                    }
                } else {
                    [0.0f32; EMBED_DIM]
                };
                active_h_fwd[slot] = h;
                class_h_override.push((c.index(), h));
            } else {
                active_h_fwd[slot] = state.class_h_fwd[c.index()];
            }
        }
        let _ = class_h_override;

        // 2. Backward dirty cone: only recompute `h_bwd` for dirty active slots.
        let mut bwd_dirty = vec![false; m];
        let mut active_h_bwd = vec![[0.0f32; EMBED_DIM]; m];
        for slot in (0..m).rev() {
            let c = new_pos.active[slot];
            let old_slot = old_pos.active_slot[c.index()];
            let is_dirty = c == mv_canon
                || old_slot == usize::MAX
                || new_pos.active_parents[slot]
                    .iter()
                    .any(|&pslot| bwd_dirty[pslot])
                || !Self::parents_identical(old_pos, new_pos, old_slot, slot);
            if is_dirty {
                bwd_dirty[slot] = true;
                active_h_bwd[slot] = self.eval_active_bwd_slot(new_pos, slot, &active_h_bwd);
            } else {
                active_h_bwd[slot] = state.active_h_bwd[old_slot];
            }
        }

        // 3. Strictly-positive per-node readout (reuse cached `z` for clean slots!).
        let mut total_cost = 0.0f32;
        for slot in 0..m {
            let z = if fwd_dirty[slot] || bwd_dirty[slot] {
                self.eval_node_z(&active_h_fwd[slot], &active_h_bwd[slot])
            } else {
                let old_slot = old_pos.active_slot[new_pos.active[slot].index()];
                state.active_node_z[old_slot]
            };
            total_cost += softplus(z);
        }
        (total_cost + LOG_TIME_EPS).ln()
    }

    /// Evaluate `h_n` for an active node whose children are guaranteed to be
    /// active slots in `pos` (reading from `active_h_fwd` with fallback to `class_h`).
    fn eval_enode_fwd_active(
        &self,
        pos: &EGraphPosition<'_>,
        node: &ENode,
        active_h_fwd: &[[f32; EMBED_DIM]],
        fallback_class_h: &[[f32; EMBED_DIM]],
    ) -> [f32; EMBED_DIM] {
        let egraph = pos.egraph;
        let tag = enode_tag(node);
        let mut pre = self.eval.tag_embedding(tag, self.vocab, self.cache);
        let get_h = |c: EClassId| -> &[f32; EMBED_DIM] {
            let cid = egraph.find(c).index();
            let s = pos.active_slot[cid];
            if s != usize::MAX {
                &active_h_fwd[s]
            } else {
                &fallback_class_h[cid]
            }
        };
        let kids: Vec<EClassId> = node.children().into_iter().collect();
        match (tag, kids.as_slice()) {
            (NodeTag::Op(OpKind::Mul), &[x, y]) => {
                let hx = get_h(x);
                let hy = get_h(y);
                let mut s = [0.0f32; EMBED_DIM];
                let mut p = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    s[d] = hx[d] + hy[d];
                    p[d] = hx[d] * hy[d];
                }
                matvec_add(&mut pre, &self.eval.w_bc, &s);
                matvec_add(&mut pre, &self.eval.w_prod, &p);
            }
            (NodeTag::Op(OpKind::MulAdd), &[x, y, z]) => {
                let hx = get_h(x);
                let hy = get_h(y);
                let hz = get_h(z);
                let mut s = [0.0f32; EMBED_DIM];
                let mut p = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    s[d] = hx[d] + hy[d];
                    p[d] = hx[d] * hy[d];
                }
                matvec_add(&mut pre, &self.eval.w_bc, &s);
                matvec_add(&mut pre, &self.eval.w_prod, &p);
                matvec_add(&mut pre, &self.eval.w_a, hz);
            }
            (_, children) if !children.is_empty() => {
                let mut sum_a = [0.0f32; EMBED_DIM];
                for &j in children {
                    let hj = get_h(j);
                    for d in 0..EMBED_DIM {
                        sum_a[d] += hj[d];
                    }
                }
                matvec_add(&mut pre, &self.eval.w_a, &sum_a);
            }
            _ => {}
        }
        let mut out = [0.0f32; EMBED_DIM];
        for d in 0..EMBED_DIM {
            out[d] = pre[d].tanh();
        }
        out
    }

    /// Compute forward embeddings for ALL e-classes (using `pos.extraction` on
    /// active classes and a DFS backfill on inactive classes) and ALL
    /// e-nodes (selected AND unselected!).
    fn compute_full_state(&self, pos: &EGraphPosition<'_>) -> CircuitEGraphState {
        let egraph = pos.egraph;
        let num_classes = egraph.num_classes();
        let mut class_h_fwd = vec![[0.0f32; EMBED_DIM]; num_classes];

        // 1. Seed inactive e-classes referenced by any e-node in any active
        //    e-class (DFS backfill using each inactive class's first e-node).
        let mut seeded = vec![false; num_classes];
        for &c in &pos.active {
            seeded[c.index()] = true;
        }
        fn seed_inactive(
            this: &CircuitMatrixIncremental<'_>,
            egraph: &EGraph,
            c: EClassId,
            seeded: &mut [bool],
            class_h: &mut [[f32; EMBED_DIM]],
        ) {
            let canonical = egraph.find(c);
            let cid = canonical.index();
            if seeded[cid] {
                return;
            }
            // Mark visited first to break any cycles in inactive e-classes.
            seeded[cid] = true;
            if let Some(first) = egraph.nodes(canonical).next() {
                for child in first.children() {
                    seed_inactive(this, egraph, child, seeded, class_h);
                }
                class_h[cid] = this.eval_enode_fwd(egraph, first, class_h);
            }
        }
        for &c in &pos.active {
            for node in egraph.nodes(c) {
                for child in node.children() {
                    seed_inactive(self, egraph, child, &mut seeded, &mut class_h_fwd);
                }
            }
        }

        // 2. Exact topological forward sweep on all active e-classes.
        for &c in &pos.active {
            if let Some(idx) = pos.extraction.choice(c)
                && let Some(node) = egraph.nodes(c).nth(idx)
            {
                class_h_fwd[c.index()] = self.eval_enode_fwd(egraph, node, &class_h_fwd);
            }
        }

        // 3. Cache `h_n` for EVERY e-node (selected & unselected) in EVERY active e-class!
        let mut enode_h_fwd = vec![Vec::new(); num_classes];
        for &c in &pos.active {
            let cid = c.index();
            let nodes: Vec<[f32; EMBED_DIM]> = egraph
                .nodes(c)
                .map(|n| self.eval_enode_fwd(egraph, n, &class_h_fwd))
                .collect();
            enode_h_fwd[cid] = nodes;
        }

        // 4. Exact reverse-topological backward consumer sweep on active e-classes.
        let m = pos.active.len();
        let mut active_h_bwd = vec![[0.0f32; EMBED_DIM]; m];
        for slot in (0..m).rev() {
            active_h_bwd[slot] = self.eval_active_bwd_slot(pos, slot, &active_h_bwd);
        }

        // 5. Strictly-positive per-node readout `ln(Σ softplus(z_i) + eps)`.
        let mut active_node_z = Vec::with_capacity(m);
        let mut total_cost = 0.0f32;
        for slot in 0..m {
            let hf = &class_h_fwd[pos.active[slot].index()];
            let hb = &active_h_bwd[slot];
            let z = self.eval_node_z(hf, hb);
            active_node_z.push(z);
            total_cost += softplus(z);
        }
        let pred = (total_cost + LOG_TIME_EPS).ln();

        CircuitEGraphState {
            class_h_fwd,
            enode_h_fwd,
            active_h_bwd,
            active_node_z,
            total_cost,
            pred,
        }
    }

    /// Truly incremental `apply` for a single move (delegates to [`Self::apply_incremental_many`]).
    pub fn apply_incremental(
        &self,
        old_pos: &EGraphPosition<'_>,
        new_pos: &EGraphPosition<'_>,
        state: &mut CircuitEGraphState,
        mv: Move,
    ) {
        self.apply_incremental_many(old_pos, new_pos, state, &[mv]);
    }

    /// Truly incremental `apply` for any simultaneous compound move `swapped`:
    /// updates `class_h_fwd` ONLY on the forward dirty cone, `active_h_bwd` ONLY
    /// on the backward dirty cone, `active_node_z` ONLY on dirty slots, and
    /// `enode_h_fwd[cid]` ONLY for active classes that are newly activated or
    /// have a child whose `class_h_fwd` changed!
    pub fn apply_incremental_many(
        &self,
        old_pos: &EGraphPosition<'_>,
        new_pos: &EGraphPosition<'_>,
        state: &mut CircuitEGraphState,
        swapped: &[Move],
    ) {
        let egraph = new_pos.egraph;
        let num_classes = egraph.num_classes();
        let mut is_swapped = vec![false; num_classes];
        for mv in swapped {
            is_swapped[egraph.find(mv.class).index()] = true;
        }
        let m = new_pos.active.len();

        // 1. Seed any newly reachable inactive child classes.
        #[allow(clippy::too_many_arguments)]
        fn seed_inactive_if_missing(
            this: &CircuitMatrixIncremental<'_>,
            egraph: &EGraph,
            c: EClassId,
            active_slot: &[usize],
            seeded: &mut [bool],
            class_h: &mut [[f32; EMBED_DIM]],
        ) {
            let canonical = egraph.find(c);
            let cid = canonical.index();
            if seeded[cid] || active_slot[cid] != usize::MAX {
                return;
            }
            seeded[cid] = true;
            if let Some(first) = egraph.nodes(canonical).next() {
                for child in first.children() {
                    seed_inactive_if_missing(this, egraph, child, active_slot, seeded, class_h);
                }
                class_h[cid] = this.eval_enode_fwd(egraph, first, class_h);
            }
        }
        let mut has_new_active = false;
        for &c in &new_pos.active {
            if old_pos.active_slot[c.index()] == usize::MAX {
                has_new_active = true;
                break;
            }
        }
        if has_new_active {
            let mut seeded = vec![false; num_classes];
            for &c in &old_pos.active {
                seeded[c.index()] = true;
            }
            for (cid, h) in state.class_h_fwd.iter().enumerate() {
                if h.iter().any(|&v| v != 0.0) {
                    seeded[cid] = true;
                }
            }
            for &c in &new_pos.active {
                if old_pos.active_slot[c.index()] == usize::MAX {
                    for node in egraph.nodes(c) {
                        for child in node.children() {
                            seed_inactive_if_missing(
                                self,
                                egraph,
                                child,
                                &new_pos.active_slot,
                                &mut seeded,
                                &mut state.class_h_fwd,
                            );
                        }
                    }
                }
            }
        }

        // 2. Forward dirty cone.
        let mut fwd_dirty = vec![false; m];
        let mut class_fwd_changed = vec![false; num_classes];
        for (slot, &c) in new_pos.active.iter().enumerate() {
            let cid = c.index();
            let old_slot = old_pos.active_slot[cid];
            let is_dirty = is_swapped[cid]
                || old_slot == usize::MAX
                || new_pos.active_children[slot]
                    .iter()
                    .any(|&cslot| fwd_dirty[cslot]);
            if is_dirty {
                fwd_dirty[slot] = true;
                class_fwd_changed[cid] = true;
                if let Some(idx) = new_pos.extraction.choice(c)
                    && let Some(node) = egraph.nodes(c).nth(idx)
                {
                    state.class_h_fwd[cid] = self.eval_enode_fwd(egraph, node, &state.class_h_fwd);
                }
            }
        }

        // 3. Refresh `enode_h_fwd[cid]` only for newly active or child-changed classes.
        for &c in &new_pos.active {
            let cid = c.index();
            let needs_refresh = state.enode_h_fwd[cid].is_empty()
                || egraph.nodes(c).any(|n| {
                    n.children()
                        .into_iter()
                        .any(|ch| class_fwd_changed[egraph.find(ch).index()])
                });
            if needs_refresh {
                state.enode_h_fwd[cid] = egraph
                    .nodes(c)
                    .map(|n| self.eval_enode_fwd(egraph, n, &state.class_h_fwd))
                    .collect();
            }
        }

        // 4. Backward dirty cone.
        let mut bwd_dirty = vec![false; m];
        let mut new_h_bwd = vec![[0.0f32; EMBED_DIM]; m];
        for slot in (0..m).rev() {
            let c = new_pos.active[slot];
            let cid = c.index();
            let old_slot = old_pos.active_slot[cid];
            let is_dirty = is_swapped[cid]
                || old_slot == usize::MAX
                || new_pos.active_parents[slot]
                    .iter()
                    .any(|&pslot| bwd_dirty[pslot])
                || !Self::parents_identical(old_pos, new_pos, old_slot, slot);
            if is_dirty {
                bwd_dirty[slot] = true;
                new_h_bwd[slot] = self.eval_active_bwd_slot(new_pos, slot, &new_h_bwd);
            } else {
                new_h_bwd[slot] = state.active_h_bwd[old_slot];
            }
        }

        // 5. Update `active_node_z`, `total_cost`, `pred`.
        let mut new_z = Vec::with_capacity(m);
        let mut total_cost = 0.0f32;
        for slot in 0..m {
            let cid = new_pos.active[slot].index();
            let z = if fwd_dirty[slot] || bwd_dirty[slot] {
                self.eval_node_z(&state.class_h_fwd[cid], &new_h_bwd[slot])
            } else {
                state.active_node_z[old_pos.active_slot[cid]]
            };
            new_z.push(z);
            total_cost += softplus(z);
        }

        state.active_h_bwd = new_h_bwd;
        state.active_node_z = new_z;
        state.total_cost = total_cost;
        state.pred = (total_cost + LOG_TIME_EPS).ln();
    }

    /// **ZERO-`try_apply`, ZERO-ALLOCATION Sparse NNUE Delta (in RAW SUMMED COST
    /// `Σ softplus(z_i)`, NOT `ln`) for ANY simultaneous compound move subset!**
    ///
    /// Interpolating raw summed cost avoids the artificial nonlinear interactions
    /// that `ln(Σ)` injects between completely independent moves (`b_ij = 0`
    /// identically for non-interacting moves).
    #[allow(clippy::too_many_arguments)]
    pub fn delta_sum_from_compound_512(
        &self,
        old_pos: &EGraphPosition<'_>,
        state: &CircuitEGraphState,
        bs: &BitSlicedEGraph,
        choice: &[usize],
        scratch: &BitSlicedScratch,
        dscratch: &mut DeltaScratch,
        subset_moves: &[CompactMove],
        lane: usize,
    ) -> f64 {
        let log_delta = self.delta_from_compound_512(
            old_pos,
            state,
            bs,
            choice,
            scratch,
            dscratch,
            subset_moves,
            lane,
        );
        // Exact recovery of `new_total - state.total_cost` from `new_pred = ln(new_total + eps)`:
        let new_pred = state.pred as f64 + log_delta;
        let new_total = new_pred.exp() - f64::from(LOG_TIME_EPS);
        new_total - f64::from(state.total_cost)
    }

    /// **ZERO-`try_apply`, ZERO-ALLOCATION Sparse NNUE Delta for ANY simultaneous
    /// compound move subset `subset_moves` evaluated in lane `lane` of a 512-lane
    /// [`BitSlicedEGraph::eval_compound_batch_512`] pass!**
    #[allow(clippy::too_many_arguments)]
    pub fn delta_from_compound_512(
        &self,
        old_pos: &EGraphPosition<'_>,
        state: &CircuitEGraphState,
        bs: &BitSlicedEGraph,
        choice: &[usize],
        scratch: &BitSlicedScratch,
        dscratch: &mut DeltaScratch,
        subset_moves: &[CompactMove],
        lane: usize,
    ) -> f64 {
        if subset_moves.is_empty() {
            return 0.0;
        }
        let egraph = old_pos.egraph;
        for mv in subset_moves {
            dscratch.override_node[mv.class_idx] = mv.alt_node;
        }

        // 1. Collect forward dirty cone.
        dscratch.fwd_dirty.clear();
        dscratch.fwd_vals.clear();
        dscratch.enter_list.clear();
        dscratch.leave_list.clear();

        for &cid in &scratch.active_cids {
            if scratch.class_enter[cid].bit(lane) {
                dscratch.enter_list.push(cid);
                if !dscratch.fwd_dirty_flag[cid] {
                    dscratch.fwd_dirty_flag[cid] = true;
                    dscratch.fwd_dirty.push(cid);
                }
            } else if scratch.class_leave[cid].bit(lane) {
                dscratch.leave_list.push(cid);
            }
        }
        for mv in subset_moves {
            if scratch.class_active[mv.class_idx].bit(lane)
                && !dscratch.fwd_dirty_flag[mv.class_idx]
            {
                dscratch.fwd_dirty_flag[mv.class_idx] = true;
                dscratch.fwd_dirty.push(mv.class_idx);
            }
        }

        let mut head = 0usize;
        while head < dscratch.fwd_dirty.len() {
            let cid = dscratch.fwd_dirty[head];
            head += 1;
            for &p in &bs.parents_buf[bs.class_parents[cid].clone()] {
                if dscratch.fwd_dirty_flag[p] || !scratch.class_active[p].bit(lane) {
                    continue;
                }
                let pn = if dscratch.override_node[p] != usize::MAX {
                    dscratch.override_node[p]
                } else {
                    choice[p]
                };
                if bs.children_buf[bs.node_children[pn].clone()].contains(&cid) {
                    dscratch.fwd_dirty_flag[p] = true;
                    dscratch.fwd_dirty.push(p);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn compute_fwd_c(
            this: &CircuitMatrixIncremental<'_>,
            egraph: &EGraph,
            bs: &BitSlicedEGraph,
            choice: &[usize],
            override_node: &[usize],
            state: &CircuitEGraphState,
            cid: usize,
            fwd_dirty_flag: &[bool],
            fwd_computed: &mut [bool],
            fwd_slot: &mut [usize],
            fwd_vals: &mut Vec<(usize, [f32; EMBED_DIM])>,
        ) -> [f32; EMBED_DIM] {
            if !fwd_dirty_flag[cid] {
                return state.class_h_fwd[bs.orig_class[cid].index()];
            }
            if fwd_computed[cid] {
                return fwd_vals[fwd_slot[cid]].1;
            }
            let gn = if override_node[cid] != usize::MAX {
                override_node[cid]
            } else {
                choice[cid]
            };
            let local = gn - bs.class_nodes[cid].start;
            let node = egraph.nodes(bs.orig_class[cid]).nth(local);
            let tag = enode_tag(node.expect("active circuit operand must have a selected e-node"));
            let mut pre = this.eval.tag_embedding(tag, this.vocab, this.cache);
            let kids = &bs.children_buf[bs.node_children[gn].clone()];

            match (tag, kids) {
                (NodeTag::Op(OpKind::Mul), &[x, y]) => {
                    let hx = compute_fwd_c(
                        this,
                        egraph,
                        bs,
                        choice,
                        override_node,
                        state,
                        x,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let hy = compute_fwd_c(
                        this,
                        egraph,
                        bs,
                        choice,
                        override_node,
                        state,
                        y,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let mut s = [0.0f32; EMBED_DIM];
                    let mut p = [0.0f32; EMBED_DIM];
                    for d in 0..EMBED_DIM {
                        s[d] = hx[d] + hy[d];
                        p[d] = hx[d] * hy[d];
                    }
                    matvec_add(&mut pre, &this.eval.w_bc, &s);
                    matvec_add(&mut pre, &this.eval.w_prod, &p);
                }
                (NodeTag::Op(OpKind::MulAdd), &[x, y, z]) => {
                    let hx = compute_fwd_c(
                        this,
                        egraph,
                        bs,
                        choice,
                        override_node,
                        state,
                        x,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let hy = compute_fwd_c(
                        this,
                        egraph,
                        bs,
                        choice,
                        override_node,
                        state,
                        y,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let hz = compute_fwd_c(
                        this,
                        egraph,
                        bs,
                        choice,
                        override_node,
                        state,
                        z,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let mut s = [0.0f32; EMBED_DIM];
                    let mut p = [0.0f32; EMBED_DIM];
                    for d in 0..EMBED_DIM {
                        s[d] = hx[d] + hy[d];
                        p[d] = hx[d] * hy[d];
                    }
                    matvec_add(&mut pre, &this.eval.w_bc, &s);
                    matvec_add(&mut pre, &this.eval.w_prod, &p);
                    matvec_add(&mut pre, &this.eval.w_a, &hz);
                }
                (_, children) if !children.is_empty() => {
                    let mut sum_a = [0.0f32; EMBED_DIM];
                    for &j in children {
                        let hj = compute_fwd_c(
                            this,
                            egraph,
                            bs,
                            choice,
                            override_node,
                            state,
                            j,
                            fwd_dirty_flag,
                            fwd_computed,
                            fwd_slot,
                            fwd_vals,
                        );
                        for d in 0..EMBED_DIM {
                            sum_a[d] += hj[d];
                        }
                    }
                    matvec_add(&mut pre, &this.eval.w_a, &sum_a);
                }
                _ => {}
            }
            let mut out = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                out[d] = pre[d].tanh();
            }
            let idx = fwd_vals.len();
            fwd_vals.push((cid, out));
            fwd_slot[cid] = idx;
            fwd_computed[cid] = true;
            out
        }

        for i in 0..dscratch.fwd_dirty.len() {
            let cid = dscratch.fwd_dirty[i];
            let _ = compute_fwd_c(
                self,
                egraph,
                bs,
                choice,
                &dscratch.override_node,
                state,
                cid,
                &dscratch.fwd_dirty_flag,
                &mut dscratch.fwd_computed,
                &mut dscratch.fwd_slot,
                &mut dscratch.fwd_vals,
            );
        }

        // 2. Collect backward dirty cone.
        dscratch.bwd_dirty.clear();
        dscratch.bwd_vals.clear();
        let seed_bwd = |cid: usize, flag: &mut [bool], list: &mut Vec<usize>| {
            if scratch.class_active[cid].bit(lane) && !flag[cid] {
                flag[cid] = true;
                list.push(cid);
            }
        };
        for mv in subset_moves {
            seed_bwd(
                mv.class_idx,
                &mut dscratch.bwd_dirty_flag,
                &mut dscratch.bwd_dirty,
            );
            for &child in &bs.children_buf[bs.node_children[choice[mv.class_idx]].clone()] {
                seed_bwd(child, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
            }
            for &child in &bs.children_buf[bs.node_children[mv.alt_node].clone()] {
                seed_bwd(child, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
            }
        }
        for i in 0..dscratch.enter_list.len() {
            let cid = dscratch.enter_list[i];
            seed_bwd(cid, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
            let gn = if dscratch.override_node[cid] != usize::MAX {
                dscratch.override_node[cid]
            } else {
                choice[cid]
            };
            for &child in &bs.children_buf[bs.node_children[gn].clone()] {
                seed_bwd(child, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
            }
        }
        for i in 0..dscratch.leave_list.len() {
            let cid = dscratch.leave_list[i];
            for &child in &bs.children_buf[bs.node_children[choice[cid]].clone()] {
                seed_bwd(child, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
            }
        }

        let mut bhead = 0usize;
        while bhead < dscratch.bwd_dirty.len() {
            let cid = dscratch.bwd_dirty[bhead];
            bhead += 1;
            let gn = if dscratch.override_node[cid] != usize::MAX {
                dscratch.override_node[cid]
            } else {
                choice[cid]
            };
            for &child in &bs.children_buf[bs.node_children[gn].clone()] {
                if scratch.class_active[child].bit(lane) && !dscratch.bwd_dirty_flag[child] {
                    dscratch.bwd_dirty_flag[child] = true;
                    dscratch.bwd_dirty.push(child);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn compute_bwd_c(
            this: &CircuitMatrixIncremental<'_>,
            old_pos: &EGraphPosition<'_>,
            bs: &BitSlicedEGraph,
            choice: &[usize],
            override_node: &[usize],
            scratch: &BitSlicedScratch,
            lane: usize,
            state: &CircuitEGraphState,
            cid: usize,
            bwd_dirty_flag: &[bool],
            bwd_computed: &mut [bool],
            bwd_slot: &mut [usize],
            bwd_vals: &mut Vec<(usize, [f32; EMBED_DIM])>,
        ) -> [f32; EMBED_DIM] {
            if !bwd_dirty_flag[cid] {
                let old_s = old_pos.active_slot[bs.orig_class[cid].index()];
                return state.active_h_bwd[old_s];
            }
            if bwd_computed[cid] {
                return bwd_vals[bwd_slot[cid]].1;
            }
            let egraph = old_pos.egraph;
            let gn = if override_node[cid] != usize::MAX {
                override_node[cid]
            } else {
                choice[cid]
            };
            let local = gn - bs.class_nodes[cid].start;
            let node = egraph.nodes(bs.orig_class[cid]).nth(local);
            let tag = enode_tag(node.expect("active circuit operand must have a selected e-node"));
            let mut pre = this.eval.tag_embedding(tag, this.vocab, this.cache);

            let mut sum_at = [0.0f32; EMBED_DIM];
            let mut sum_bct = [0.0f32; EMBED_DIM];
            let mut has_at = false;
            let mut has_bct = false;

            for &p in &bs.parents_buf[bs.class_parents[cid].clone()] {
                if !scratch.class_active[p].bit(lane) {
                    continue;
                }
                let pgn = if override_node[p] != usize::MAX {
                    override_node[p]
                } else {
                    choice[p]
                };
                let pkids = &bs.children_buf[bs.node_children[pgn].clone()];
                if !pkids.contains(&cid) {
                    continue;
                }
                let plocal = pgn - bs.class_nodes[p].start;
                let pnode = egraph.nodes(bs.orig_class[p]).nth(plocal);
                let ptag =
                    enode_tag(pnode.expect("active circuit operand must have a selected e-node"));
                let hb_p = compute_bwd_c(
                    this,
                    old_pos,
                    bs,
                    choice,
                    override_node,
                    scratch,
                    lane,
                    state,
                    p,
                    bwd_dirty_flag,
                    bwd_computed,
                    bwd_slot,
                    bwd_vals,
                );
                for (pos_idx, &c) in pkids.iter().enumerate() {
                    if c != cid {
                        continue;
                    }
                    if ptag.channel(pkids.len(), pos_idx) != crate::factor_pgo::InputChannel::A {
                        has_bct = true;
                        for d in 0..EMBED_DIM {
                            sum_bct[d] += hb_p[d];
                        }
                    } else {
                        has_at = true;
                        for d in 0..EMBED_DIM {
                            sum_at[d] += hb_p[d];
                        }
                    }
                }
            }
            if has_at {
                matvec_add(&mut pre, &this.eval.w_at, &sum_at);
            }
            if has_bct {
                matvec_add(&mut pre, &this.eval.w_bct, &sum_bct);
            }
            let mut out = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                out[d] = pre[d].tanh();
            }
            let idx = bwd_vals.len();
            bwd_vals.push((cid, out));
            bwd_slot[cid] = idx;
            bwd_computed[cid] = true;
            out
        }

        for i in 0..dscratch.bwd_dirty.len() {
            let cid = dscratch.bwd_dirty[i];
            let _ = compute_bwd_c(
                self,
                old_pos,
                bs,
                choice,
                &dscratch.override_node,
                scratch,
                lane,
                state,
                cid,
                &dscratch.bwd_dirty_flag,
                &mut dscratch.bwd_computed,
                &mut dscratch.bwd_slot,
                &mut dscratch.bwd_vals,
            );
        }

        // 3. Pure O(|dirty| + |leave|) readout delta!
        let mut new_total = state.total_cost;
        for &cid in &dscratch.leave_list {
            let old_s = old_pos.active_slot[bs.orig_class[cid].index()];
            if old_s != usize::MAX {
                new_total -= softplus(state.active_node_z[old_s]);
            }
        }
        for &cid in &dscratch.fwd_dirty {
            let old_s = old_pos.active_slot[bs.orig_class[cid].index()];
            if old_s != usize::MAX {
                new_total -= softplus(state.active_node_z[old_s]);
            }
            let hf = &dscratch.fwd_vals[dscratch.fwd_slot[cid]].1;
            let hb = if dscratch.bwd_dirty_flag[cid] {
                &dscratch.bwd_vals[dscratch.bwd_slot[cid]].1
            } else {
                &state.active_h_bwd[old_s]
            };
            new_total += softplus(self.eval_node_z(hf, hb));
        }
        for &cid in &dscratch.bwd_dirty {
            if dscratch.fwd_dirty_flag[cid] {
                continue;
            }
            let old_s = old_pos.active_slot[bs.orig_class[cid].index()];
            if old_s != usize::MAX {
                new_total -= softplus(state.active_node_z[old_s]);
            }
            let hf = &state.class_h_fwd[bs.orig_class[cid].index()];
            let hb = &dscratch.bwd_vals[dscratch.bwd_slot[cid]].1;
            new_total += softplus(self.eval_node_z(hf, hb));
        }

        // 4. Reset ONLY touched entries!
        for &cid in &dscratch.fwd_dirty {
            dscratch.fwd_dirty_flag[cid] = false;
            dscratch.fwd_computed[cid] = false;
            dscratch.fwd_slot[cid] = usize::MAX;
        }
        for &cid in &dscratch.bwd_dirty {
            dscratch.bwd_dirty_flag[cid] = false;
            dscratch.bwd_computed[cid] = false;
            dscratch.bwd_slot[cid] = usize::MAX;
        }
        for mv in subset_moves {
            dscratch.override_node[mv.class_idx] = usize::MAX;
        }

        let new_pred = (new_total.max(0.0) + LOG_TIME_EPS).ln();
        f64::from(new_pred - state.pred)
    }

    /// **ZERO-`try_apply`, ZERO-ALLOCATION Sparse NNUE Delta directly from a
    /// packed 64-lane `u64` bit-sliced structural batch!**
    ///
    /// Reads `class_active`, `class_enter`, and `class_leave` straight out of
    /// `scratch` (already computed for up to 63 candidates simultaneously in one
    /// `u64` register), computes `h_fwd` ONLY on the forward dirty cone, `h_bwd`
    /// ONLY on the backward dirty cone, and updates `state.total_cost` in
    /// `O(|fwd_dirty| + |bwd_dirty| + |leave|)` time — ZERO `Extraction` cloning,
    /// ZERO `EGraphPosition` construction, ZERO heap allocations!
    #[allow(clippy::too_many_arguments)]
    pub fn delta_from_bitsliced_u64(
        &self,
        old_pos: &EGraphPosition<'_>,
        state: &CircuitEGraphState,
        bs: &BitSlicedEGraph,
        choice: &[usize],
        scratch: &BitSlicedScratch64,
        dscratch: &mut DeltaScratch,
        mv: CompactMove,
        lane: usize,
    ) -> f64 {
        let egraph = old_pos.egraph;
        let bit = 1u64 << lane;

        let sel_n = |cid: usize| -> usize {
            if cid == mv.class_idx {
                mv.alt_node
            } else {
                choice[cid]
            }
        };
        let is_active = |cid: usize| -> bool { (scratch.class_active[cid] & bit) != 0 };

        // 1. Collect forward dirty cone (BFS upward from `mv.class_idx` + entered classes).
        dscratch.fwd_dirty.clear();
        dscratch.fwd_vals.clear();
        dscratch.enter_list.clear();
        dscratch.leave_list.clear();

        for &cid in &scratch.active_cids {
            if (scratch.class_enter[cid] & bit) != 0 {
                dscratch.enter_list.push(cid);
                if !dscratch.fwd_dirty_flag[cid] {
                    dscratch.fwd_dirty_flag[cid] = true;
                    dscratch.fwd_dirty.push(cid);
                }
            } else if (scratch.class_leave[cid] & bit) != 0 {
                dscratch.leave_list.push(cid);
            }
        }
        if is_active(mv.class_idx) && !dscratch.fwd_dirty_flag[mv.class_idx] {
            dscratch.fwd_dirty_flag[mv.class_idx] = true;
            dscratch.fwd_dirty.push(mv.class_idx);
        }

        let mut head = 0usize;
        while head < dscratch.fwd_dirty.len() {
            let cid = dscratch.fwd_dirty[head];
            head += 1;
            for &p in &bs.parents_buf[bs.class_parents[cid].clone()] {
                if dscratch.fwd_dirty_flag[p] || !is_active(p) {
                    continue;
                }
                let pn = sel_n(p);
                if bs.children_buf[bs.node_children[pn].clone()].contains(&cid) {
                    dscratch.fwd_dirty_flag[p] = true;
                    dscratch.fwd_dirty.push(p);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn compute_fwd(
            this: &CircuitMatrixIncremental<'_>,
            egraph: &EGraph,
            bs: &BitSlicedEGraph,
            choice: &[usize],
            mv: CompactMove,
            state: &CircuitEGraphState,
            cid: usize,
            fwd_dirty_flag: &[bool],
            fwd_computed: &mut [bool],
            fwd_slot: &mut [usize],
            fwd_vals: &mut Vec<(usize, [f32; EMBED_DIM])>,
        ) -> [f32; EMBED_DIM] {
            if !fwd_dirty_flag[cid] {
                return state.class_h_fwd[bs.orig_class[cid].index()];
            }
            if fwd_computed[cid] {
                return fwd_vals[fwd_slot[cid]].1;
            }
            let gn = if cid == mv.class_idx {
                mv.alt_node
            } else {
                choice[cid]
            };
            let local = gn - bs.class_nodes[cid].start;
            let node = egraph.nodes(bs.orig_class[cid]).nth(local);
            let tag = enode_tag(node.expect("active circuit operand must have a selected e-node"));
            let mut pre = this.eval.tag_embedding(tag, this.vocab, this.cache);
            let kids = &bs.children_buf[bs.node_children[gn].clone()];

            match (tag, kids) {
                (NodeTag::Op(OpKind::Mul), &[x, y]) => {
                    let hx = compute_fwd(
                        this,
                        egraph,
                        bs,
                        choice,
                        mv,
                        state,
                        x,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let hy = compute_fwd(
                        this,
                        egraph,
                        bs,
                        choice,
                        mv,
                        state,
                        y,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let mut s = [0.0f32; EMBED_DIM];
                    let mut p = [0.0f32; EMBED_DIM];
                    for d in 0..EMBED_DIM {
                        s[d] = hx[d] + hy[d];
                        p[d] = hx[d] * hy[d];
                    }
                    matvec_add(&mut pre, &this.eval.w_bc, &s);
                    matvec_add(&mut pre, &this.eval.w_prod, &p);
                }
                (NodeTag::Op(OpKind::MulAdd), &[x, y, z]) => {
                    let hx = compute_fwd(
                        this,
                        egraph,
                        bs,
                        choice,
                        mv,
                        state,
                        x,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let hy = compute_fwd(
                        this,
                        egraph,
                        bs,
                        choice,
                        mv,
                        state,
                        y,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let hz = compute_fwd(
                        this,
                        egraph,
                        bs,
                        choice,
                        mv,
                        state,
                        z,
                        fwd_dirty_flag,
                        fwd_computed,
                        fwd_slot,
                        fwd_vals,
                    );
                    let mut s = [0.0f32; EMBED_DIM];
                    let mut p = [0.0f32; EMBED_DIM];
                    for d in 0..EMBED_DIM {
                        s[d] = hx[d] + hy[d];
                        p[d] = hx[d] * hy[d];
                    }
                    matvec_add(&mut pre, &this.eval.w_bc, &s);
                    matvec_add(&mut pre, &this.eval.w_prod, &p);
                    matvec_add(&mut pre, &this.eval.w_a, &hz);
                }
                (_, children) if !children.is_empty() => {
                    let mut sum_a = [0.0f32; EMBED_DIM];
                    for &j in children {
                        let hj = compute_fwd(
                            this,
                            egraph,
                            bs,
                            choice,
                            mv,
                            state,
                            j,
                            fwd_dirty_flag,
                            fwd_computed,
                            fwd_slot,
                            fwd_vals,
                        );
                        for d in 0..EMBED_DIM {
                            sum_a[d] += hj[d];
                        }
                    }
                    matvec_add(&mut pre, &this.eval.w_a, &sum_a);
                }
                _ => {}
            }
            let mut out = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                out[d] = pre[d].tanh();
            }
            let idx = fwd_vals.len();
            fwd_vals.push((cid, out));
            fwd_slot[cid] = idx;
            fwd_computed[cid] = true;
            out
        }

        for i in 0..dscratch.fwd_dirty.len() {
            let cid = dscratch.fwd_dirty[i];
            let _ = compute_fwd(
                self,
                egraph,
                bs,
                choice,
                mv,
                state,
                cid,
                &dscratch.fwd_dirty_flag,
                &mut dscratch.fwd_computed,
                &mut dscratch.fwd_slot,
                &mut dscratch.fwd_vals,
            );
        }

        // 2. Collect backward dirty cone.
        dscratch.bwd_dirty.clear();
        dscratch.bwd_vals.clear();
        let seed_bwd = |cid: usize, flag: &mut [bool], list: &mut Vec<usize>| {
            if (scratch.class_active[cid] & bit) != 0 && !flag[cid] {
                flag[cid] = true;
                list.push(cid);
            }
        };
        seed_bwd(
            mv.class_idx,
            &mut dscratch.bwd_dirty_flag,
            &mut dscratch.bwd_dirty,
        );
        for &child in &bs.children_buf[bs.node_children[choice[mv.class_idx]].clone()] {
            seed_bwd(child, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
        }
        for &child in &bs.children_buf[bs.node_children[mv.alt_node].clone()] {
            seed_bwd(child, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
        }
        for i in 0..dscratch.enter_list.len() {
            let cid = dscratch.enter_list[i];
            seed_bwd(cid, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
            for &child in &bs.children_buf[bs.node_children[sel_n(cid)].clone()] {
                seed_bwd(child, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
            }
        }
        for i in 0..dscratch.leave_list.len() {
            let cid = dscratch.leave_list[i];
            for &child in &bs.children_buf[bs.node_children[choice[cid]].clone()] {
                seed_bwd(child, &mut dscratch.bwd_dirty_flag, &mut dscratch.bwd_dirty);
            }
        }

        let mut bhead = 0usize;
        while bhead < dscratch.bwd_dirty.len() {
            let cid = dscratch.bwd_dirty[bhead];
            bhead += 1;
            let gn = sel_n(cid);
            for &child in &bs.children_buf[bs.node_children[gn].clone()] {
                if is_active(child) && !dscratch.bwd_dirty_flag[child] {
                    dscratch.bwd_dirty_flag[child] = true;
                    dscratch.bwd_dirty.push(child);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn compute_bwd(
            this: &CircuitMatrixIncremental<'_>,
            old_pos: &EGraphPosition<'_>,
            bs: &BitSlicedEGraph,
            choice: &[usize],
            scratch: &BitSlicedScratch64,
            mv: CompactMove,
            bit: u64,
            state: &CircuitEGraphState,
            cid: usize,
            bwd_dirty_flag: &[bool],
            bwd_computed: &mut [bool],
            bwd_slot: &mut [usize],
            bwd_vals: &mut Vec<(usize, [f32; EMBED_DIM])>,
        ) -> [f32; EMBED_DIM] {
            if !bwd_dirty_flag[cid] {
                let old_s = old_pos.active_slot[bs.orig_class[cid].index()];
                return state.active_h_bwd[old_s];
            }
            if bwd_computed[cid] {
                return bwd_vals[bwd_slot[cid]].1;
            }
            let egraph = old_pos.egraph;
            let gn = if cid == mv.class_idx {
                mv.alt_node
            } else {
                choice[cid]
            };
            let local = gn - bs.class_nodes[cid].start;
            let node = egraph.nodes(bs.orig_class[cid]).nth(local);
            let tag = enode_tag(node.expect("active circuit operand must have a selected e-node"));
            let mut pre = this.eval.tag_embedding(tag, this.vocab, this.cache);

            let mut sum_at = [0.0f32; EMBED_DIM];
            let mut sum_bct = [0.0f32; EMBED_DIM];
            let mut has_at = false;
            let mut has_bct = false;

            for &p in &bs.parents_buf[bs.class_parents[cid].clone()] {
                if (scratch.class_active[p] & bit) == 0 {
                    continue;
                }
                let pgn = if p == mv.class_idx {
                    mv.alt_node
                } else {
                    choice[p]
                };
                let pkids = &bs.children_buf[bs.node_children[pgn].clone()];
                let count = pkids.iter().filter(|&&c| c == cid).count();
                if count == 0 {
                    continue;
                }
                let plocal = pgn - bs.class_nodes[p].start;
                let pnode = egraph.nodes(bs.orig_class[p]).nth(plocal);
                let ptag =
                    enode_tag(pnode.expect("active circuit operand must have a selected e-node"));
                let hb_p = compute_bwd(
                    this,
                    old_pos,
                    bs,
                    choice,
                    scratch,
                    mv,
                    bit,
                    state,
                    p,
                    bwd_dirty_flag,
                    bwd_computed,
                    bwd_slot,
                    bwd_vals,
                );
                for (pos_idx, &c) in pkids.iter().enumerate() {
                    if c != cid {
                        continue;
                    }
                    if ptag.channel(pkids.len(), pos_idx) != crate::factor_pgo::InputChannel::A {
                        has_bct = true;
                        for d in 0..EMBED_DIM {
                            sum_bct[d] += hb_p[d];
                        }
                    } else {
                        has_at = true;
                        for d in 0..EMBED_DIM {
                            sum_at[d] += hb_p[d];
                        }
                    }
                }
            }
            if has_at {
                matvec_add(&mut pre, &this.eval.w_at, &sum_at);
            }
            if has_bct {
                matvec_add(&mut pre, &this.eval.w_bct, &sum_bct);
            }
            let mut out = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                out[d] = pre[d].tanh();
            }
            let idx = bwd_vals.len();
            bwd_vals.push((cid, out));
            bwd_slot[cid] = idx;
            bwd_computed[cid] = true;
            out
        }

        for i in 0..dscratch.bwd_dirty.len() {
            let cid = dscratch.bwd_dirty[i];
            let _ = compute_bwd(
                self,
                old_pos,
                bs,
                choice,
                scratch,
                mv,
                bit,
                state,
                cid,
                &dscratch.bwd_dirty_flag,
                &mut dscratch.bwd_computed,
                &mut dscratch.bwd_slot,
                &mut dscratch.bwd_vals,
            );
        }

        // 3. Pure O(|dirty| + |leave|) readout delta!
        let mut new_total = state.total_cost;
        for &cid in &dscratch.leave_list {
            let old_s = old_pos.active_slot[bs.orig_class[cid].index()];
            if old_s != usize::MAX {
                new_total -= softplus(state.active_node_z[old_s]);
            }
        }
        for &cid in &dscratch.fwd_dirty {
            let old_s = old_pos.active_slot[bs.orig_class[cid].index()];
            if old_s != usize::MAX {
                new_total -= softplus(state.active_node_z[old_s]);
            }
            let hf = &dscratch.fwd_vals[dscratch.fwd_slot[cid]].1;
            let hb = if dscratch.bwd_dirty_flag[cid] {
                &dscratch.bwd_vals[dscratch.bwd_slot[cid]].1
            } else {
                &state.active_h_bwd[old_s]
            };
            new_total += softplus(self.eval_node_z(hf, hb));
        }
        for &cid in &dscratch.bwd_dirty {
            if dscratch.fwd_dirty_flag[cid] {
                continue;
            }
            let old_s = old_pos.active_slot[bs.orig_class[cid].index()];
            if old_s != usize::MAX {
                new_total -= softplus(state.active_node_z[old_s]);
            }
            let hf = &state.class_h_fwd[bs.orig_class[cid].index()];
            let hb = &dscratch.bwd_vals[dscratch.bwd_slot[cid]].1;
            new_total += softplus(self.eval_node_z(hf, hb));
        }

        // 4. Reset ONLY the touched dirty flags (O(|fwd_dirty| + |bwd_dirty|))!
        for &cid in &dscratch.fwd_dirty {
            dscratch.fwd_dirty_flag[cid] = false;
            dscratch.fwd_computed[cid] = false;
            dscratch.fwd_slot[cid] = usize::MAX;
        }
        for &cid in &dscratch.bwd_dirty {
            dscratch.bwd_dirty_flag[cid] = false;
            dscratch.bwd_computed[cid] = false;
            dscratch.bwd_slot[cid] = usize::MAX;
        }

        let new_pred = (new_total.max(0.0) + LOG_TIME_EPS).ln();
        f64::from(new_pred - state.pred)
    }
}

impl IncrementalEvaluator for CircuitMatrixIncremental<'_> {
    type State = CircuitEGraphState;

    fn init(&self, pos: &EGraphPosition<'_>) -> Self::State {
        self.compute_full_state(pos)
    }

    fn cost(&self, state: &Self::State) -> f64 {
        f64::from(state.pred)
    }

    fn delta(&self, pos: &EGraphPosition<'_>, state: &Self::State, mv: Move) -> Option<f64> {
        let next = pos.try_apply(mv)?;
        let new_pred = self.sparse_delta_eval(pos, state, &next, mv);
        Some(f64::from(new_pred - state.pred))
    }

    fn apply(&self, new_pos: &EGraphPosition<'_>, state: &mut Self::State, _mv: Move) {
        // Re-sync cached state for the newly accepted position (once per step;
        // `delta` already handled the inner hot loop via sparse dirty cones).
        *state = self.compute_full_state(new_pos);
    }
}

impl DifferentiableEvaluator for CircuitMatrixIncremental<'_> {
    type Gradient = EGraphCostGrads;

    /// One backward pass on the active subgraph computing `∇_{h_c} T̂` for
    /// every active e-class `c`.
    fn gradient(&self, pos: &EGraphPosition<'_>, state: &Self::State) -> Self::Gradient {
        let m = pos.active.len();
        let inv_total = 1.0 / (state.total_cost + LOG_TIME_EPS);
        let mut d_h_fwd = vec![[0.0f32; EMBED_DIM]; m];
        for slot in 0..m {
            let dz = sigmoid(state.active_node_z[slot]) * inv_total;
            for d in 0..EMBED_DIM {
                d_h_fwd[slot][d] = dz * self.eval.w_lin_fwd[d];
            }
        }

        // Propagate `d_h_fwd` in reverse topological order through active edges!
        for slot in (0..m).rev() {
            let c = pos.active[slot];
            let hf = &state.class_h_fwd[c.index()];
            let mut d_pre = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                d_pre[d] = d_h_fwd[slot][d] * (1.0 - hf[d] * hf[d]);
            }
            let node = pos
                .extraction
                .choice(c)
                .and_then(|idx| pos.egraph.nodes(c).nth(idx));
            let tag = enode_tag(node.expect("active circuit operand must have a selected e-node"));
            let kids = &pos.active_children[slot];

            match (tag, kids.as_slice()) {
                (NodeTag::Op(OpKind::Mul), &[x, y]) => {
                    let hx = &state.class_h_fwd[pos.active[x].index()];
                    let hy = &state.class_h_fwd[pos.active[y].index()];
                    let dbc = matvec_t(&self.eval.w_bc, &d_pre);
                    let dprod = matvec_t(&self.eval.w_prod, &d_pre);
                    for d in 0..EMBED_DIM {
                        d_h_fwd[x][d] += dbc[d] + dprod[d] * hy[d];
                        d_h_fwd[y][d] += dbc[d] + dprod[d] * hx[d];
                    }
                }
                (NodeTag::Op(OpKind::MulAdd), &[x, y, z]) => {
                    let hx = &state.class_h_fwd[pos.active[x].index()];
                    let hy = &state.class_h_fwd[pos.active[y].index()];
                    let da = matvec_t(&self.eval.w_a, &d_pre);
                    let dbc = matvec_t(&self.eval.w_bc, &d_pre);
                    let dprod = matvec_t(&self.eval.w_prod, &d_pre);
                    for d in 0..EMBED_DIM {
                        d_h_fwd[x][d] += dbc[d] + dprod[d] * hy[d];
                        d_h_fwd[y][d] += dbc[d] + dprod[d] * hx[d];
                        d_h_fwd[z][d] += da[d];
                    }
                }
                (_, children) if !children.is_empty() => {
                    let da = matvec_t(&self.eval.w_a, &d_pre);
                    for &j in children {
                        for d in 0..EMBED_DIM {
                            d_h_fwd[j][d] += da[d];
                        }
                    }
                }
                _ => {}
            }
        }

        EGraphCostGrads { d_h_fwd }
    }

    /// Screen ANY legal move `(c -> alt)` — including topology changes — via
    /// a single `EMBED_DIM` dot product: `∇_{h_c} T̂ · (h_alt - h_{σ(c)})`!
    #[inline]
    fn screen_move(
        &self,
        pos: &EGraphPosition<'_>,
        state: &Self::State,
        grad: &Self::Gradient,
        mv: Move,
    ) -> Option<f32> {
        let cid = pos.egraph.find(mv.class).index();
        let slot = pos.active_slot[cid];
        if slot == usize::MAX {
            return None;
        }
        let h_alt = state.enode_h_fwd[cid].get(mv.alt_idx)?;
        let h_cur = &state.class_h_fwd[cid];
        let g = &grad.d_h_fwd[slot];
        let mut dot = 0.0f32;
        for d in 0..EMBED_DIM {
            dot += g[d] * (h_alt[d] - h_cur[d]);
        }
        Some(dot)
    }
}

/// Generic gradient-screened hill climber over ANY [`DifferentiableEvaluator`].
///
/// ```text
/// loop {
///     let grad = evaluator.gradient(&pos, &state);
///     let top_k = pos.legal_moves() ranked by evaluator.screen_move(...) .take(verify_k);
///     let best = top_k.map(|m| (m, evaluator.delta(&pos, &state, m))).min();
///     if !best.improves() { break; }
///     pos = pos.try_apply(best)?;
///     evaluator.apply(&pos, &mut state, best);
/// }
/// ```
pub fn run_differentiable_hill_climb<'g, E: DifferentiableEvaluator>(
    egraph: &'g EGraph,
    root: EClassId,
    evaluator: &E,
    verify_k: usize,
    max_steps: usize,
) -> (EGraphPosition<'g>, f64, usize) {
    let mut pos = EGraphPosition::bootstrap(egraph, root);
    let mut state = evaluator.init(&pos);
    let mut steps = 0usize;

    for _ in 0..max_steps {
        let grad = evaluator.gradient(&pos, &state);
        let mut ranked: Vec<(f32, Move)> = pos
            .legal_moves()
            .into_iter()
            .filter_map(|mv| {
                evaluator
                    .screen_move(&pos, &state, &grad, mv)
                    .map(|s| (s, mv))
            })
            .collect();
        if ranked.is_empty() {
            break;
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut best_delta = 0.0f64;
        let mut best_mv: Option<Move> = None;
        for &(_, mv) in ranked.iter().take(verify_k) {
            if let Some(d) = evaluator.delta(&pos, &state, mv)
                && d < best_delta
            {
                best_delta = d;
                best_mv = Some(mv);
            }
        }

        let Some(mv) = best_mv else {
            break;
        };
        let Some(next_pos) = pos.try_apply(mv) else {
            break;
        };
        pos = next_pos;
        evaluator.apply(&pos, &mut state, mv);
        steps += 1;
    }

    let final_cost = evaluator.cost(&state);
    (pos, final_cost, steps)
}

/// Telemetry and profiling metrics for higher-order extractors (Exp 8A / 8B / §13).
#[derive(Clone, Copy, Debug, Default)]
pub struct HigherOrderStats {
    pub init_us: f64,
    pub bs_build_us: f64,
    pub grad_screen_us: f64,
    pub bitsliced_us: f64,
    pub neural_eval_us: f64,
    pub interp_opt_us: f64,
    pub apply_us: f64,
    pub structural_batches: usize,
    pub valid_combinations: usize,
    pub rejected_cyclic: usize,
    pub neural_evals: usize,
    pub accepted_steps: usize,
    pub accepted_cardinality_sum: usize,
    pub multi_move_accepts: usize,
    pub local_minima_escaped: usize,
    pub unfavorable_move_in_win: usize,
    pub quad_pred_abs_err_sum: f64,
    pub quad_pred_count: usize,
    pub trust_ratio_sum: f64,
    pub trust_ratio_count: usize,
}

impl HigherOrderStats {
    pub fn add_assign(&mut self, o: Self) {
        self.init_us += o.init_us;
        self.bs_build_us += o.bs_build_us;
        self.grad_screen_us += o.grad_screen_us;
        self.bitsliced_us += o.bitsliced_us;
        self.neural_eval_us += o.neural_eval_us;
        self.interp_opt_us += o.interp_opt_us;
        self.apply_us += o.apply_us;
        self.structural_batches += o.structural_batches;
        self.valid_combinations += o.valid_combinations;
        self.rejected_cyclic += o.rejected_cyclic;
        self.neural_evals += o.neural_evals;
        self.accepted_steps += o.accepted_steps;
        self.accepted_cardinality_sum += o.accepted_cardinality_sum;
        self.multi_move_accepts += o.multi_move_accepts;
        self.local_minima_escaped += o.local_minima_escaped;
        self.unfavorable_move_in_win += o.unfavorable_move_in_win;
        self.quad_pred_abs_err_sum += o.quad_pred_abs_err_sum;
        self.quad_pred_count += o.quad_pred_count;
        self.trust_ratio_sum += o.trust_ratio_sum;
        self.trust_ratio_count += o.trust_ratio_count;
    }
}

/// Candidate move selection strategy (§10): always chooses distinct e-classes.
#[derive(Clone, Copy, Debug)]
pub enum CandidatePolicy {
    /// Half best predicted individual improvement (`s` most negative), half
    /// highest absolute sensitivity (`|s|` largest) — deliberately admitting
    /// individually unfavorable high-sensitivity moves for higher-order combos.
    MixedGradAndSensitivity,
    /// Uniformly random distinct-class moves (control baseline in §13).
    Random(u64),
}

/// Select up to `max_n` distinct-e-class candidate moves according to `policy`.
#[allow(clippy::too_many_arguments)]
fn select_distinct_candidates(
    pos: &EGraphPosition<'_>,
    state: &CircuitEGraphState,
    evaluator: &CircuitMatrixIncremental<'_>,
    bs: &BitSlicedEGraph,
    max_n: usize,
    policy: CandidatePolicy,
    step_idx: usize,
) -> Vec<CompactMove> {
    let egraph = pos.egraph;
    let legal = pos.legal_moves();
    if legal.is_empty() {
        return Vec::new();
    }

    let to_compact = |mv: Move| -> Option<CompactMove> {
        let canon = egraph.find(mv.class);
        let cid = bs.class_remap[canon.index()];
        if cid == usize::MAX {
            return None;
        }
        Some(CompactMove {
            class_idx: cid,
            orig_class: canon,
            alt_local_idx: mv.alt_idx,
            alt_node: bs.class_nodes[cid].start + mv.alt_idx,
        })
    };

    let mut chosen: Vec<CompactMove> = Vec::with_capacity(max_n);
    let mut used_class = vec![false; bs.num_classes()];

    match policy {
        CandidatePolicy::Random(seed) => {
            let mut rng =
                seed.wrapping_add((step_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1;
            let mut pool: Vec<CompactMove> = legal.into_iter().filter_map(to_compact).collect();
            for i in (1..pool.len()).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let j = (rng as usize) % (i + 1);
                pool.swap(i, j);
            }
            for cmv in pool {
                if !used_class[cmv.class_idx] {
                    used_class[cmv.class_idx] = true;
                    chosen.push(cmv);
                    if chosen.len() == max_n {
                        break;
                    }
                }
            }
        }
        CandidatePolicy::MixedGradAndSensitivity => {
            let grad = evaluator.gradient(pos, state);
            let mut scored: Vec<(f32, CompactMove)> = legal
                .into_iter()
                .filter_map(|mv| {
                    let s = evaluator.screen_move(pos, state, &grad, mv)?;
                    let cmv = to_compact(mv)?;
                    Some((s, cmv))
                })
                .collect();

            // First half: most negative predicted gradient `s`.
            let grad_quota = max_n.div_ceil(2);
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, cmv) in &scored {
                if !used_class[cmv.class_idx] {
                    used_class[cmv.class_idx] = true;
                    chosen.push(cmv);
                    if chosen.len() == grad_quota {
                        break;
                    }
                }
            }

            // Second half: highest absolute sensitivity `|s|` (includes unfavorable moves!).
            scored.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
            for &(_, cmv) in &scored {
                if chosen.len() == max_n {
                    break;
                }
                if !used_class[cmv.class_idx] {
                    used_class[cmv.class_idx] = true;
                    chosen.push(cmv);
                }
            }
        }
    }

    chosen
}

/// **Experiment 8A — Exhaustive 9-Move ($2^9 = 512$) Exact Combinatorial Extractor.**
///
/// Starts from `initial` (e.g. Production DP), selects up to 9 distinct-class
/// moves per step, encodes all $2^9 = 512$ subsets into ONE 512-lane bit-sliced
/// structural pass, evaluates all acyclic subsets via zero-alloc `delta_from_compound_512`,
/// and commits the best improving compound move atomically.
#[allow(clippy::too_many_arguments)]
pub fn run_exhaustive_9_extraction<'g>(
    egraph: &'g EGraph,
    root: EClassId,
    initial: Extraction<'g>,
    evaluator: &CircuitMatrixIncremental<'_>,
    policy: CandidatePolicy,
    max_steps: usize,
) -> (EGraphPosition<'g>, f64, HigherOrderStats) {
    use std::time::Instant;
    let mut stats = HigherOrderStats::default();

    let t0 = Instant::now();
    let mut pos = EGraphPosition::from_extraction(egraph, root, initial);
    let mut state = evaluator.init(&pos);
    stats.init_us += t0.elapsed().as_nanos() as f64 / 1000.0;

    let t1 = Instant::now();
    let prior = CostModel::latency_prior();
    let bs = BitSlicedEGraph::from_egraph(egraph, root, &prior);
    let mut choice = bs.selection_from_extraction(&pos.extraction);
    let mut scratch = BitSlicedScratch::new(bs.num_classes(), bs.num_nodes());
    let mut dscratch = DeltaScratch::new(bs.num_classes());
    stats.bs_build_us += t1.elapsed().as_nanos() as f64 / 1000.0;

    let mut subset_buf: Vec<CompactMove> = Vec::with_capacity(9);

    for step in 0..max_steps {
        let tg = Instant::now();
        let moves = select_distinct_candidates(&pos, &state, evaluator, &bs, 9, policy, step);
        stats.grad_screen_us += tg.elapsed().as_nanos() as f64 / 1000.0;
        let n = moves.len();
        if n == 0 {
            break;
        }

        let tb = Instant::now();
        let (num_lanes, lane_masks) = truth_table_masks(n);
        let valid_mask =
            bs.eval_compound_batch_512(&choice, &moves, &lane_masks, num_lanes, &mut scratch);
        stats.structural_batches += 1;
        stats.bitsliced_us += tb.elapsed().as_nanos() as f64 / 1000.0;

        let tn = Instant::now();
        let mut singleton_deltas = vec![None; n];
        let mut best_delta = -1e-6f64;
        let mut best_lane = 0usize;

        for lane in 1..num_lanes {
            if !valid_mask.bit(lane) {
                stats.rejected_cyclic += 1;
                continue;
            }
            stats.valid_combinations += 1;
            subset_buf.clear();
            for (i, &mv) in moves.iter().enumerate() {
                if (lane & (1 << i)) != 0 {
                    subset_buf.push(mv);
                }
            }
            let d = evaluator.delta_from_compound_512(
                &pos,
                &state,
                &bs,
                &choice,
                &scratch,
                &mut dscratch,
                &subset_buf,
                lane,
            );
            stats.neural_evals += 1;
            if subset_buf.len() == 1 {
                let idx = lane.trailing_zeros() as usize;
                singleton_deltas[idx] = Some(d);
            }
            if d < best_delta {
                best_delta = d;
                best_lane = lane;
            }
        }
        scratch.clear_compound(&choice, &moves);
        stats.neural_eval_us += tn.elapsed().as_nanos() as f64 / 1000.0;

        if best_lane == 0 {
            break;
        }

        let best_cmvs: Vec<CompactMove> = (0..n)
            .filter(|&i| (best_lane & (1 << i)) != 0)
            .map(|i| moves[i])
            .collect();
        let best_mvs: Vec<Move> = best_cmvs
            .iter()
            .map(|m| Move {
                class: m.orig_class,
                alt_idx: m.alt_local_idx,
            })
            .collect();

        let best_singleton = singleton_deltas
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if best_cmvs.len() >= 2 {
            stats.multi_move_accepts += 1;
            if best_singleton >= -1e-6 {
                stats.local_minima_escaped += 1;
            }
            if (0..n).any(|i| {
                (best_lane & (1 << i)) != 0 && singleton_deltas[i].is_some_and(|d| d > 1e-6)
            }) {
                stats.unfavorable_move_in_win += 1;
            }
        }

        let ta = Instant::now();
        let Some(next_pos) = pos.try_apply_many(&best_mvs) else {
            break;
        };
        evaluator.apply_incremental_many(&pos, &next_pos, &mut state, &best_mvs);
        pos = next_pos;
        for cmv in &best_cmvs {
            choice[cmv.class_idx] = cmv.alt_node;
        }
        stats.apply_us += ta.elapsed().as_nanos() as f64 / 1000.0;
        stats.accepted_steps += 1;
        stats.accepted_cardinality_sum += best_cmvs.len();
    }

    let final_cost = evaluator.cost(&state);
    (pos, final_cost, stats)
}

/// **Experiment 8B — Quadratic Interpolation over 31 Moves ($1 + 31 + 465 = 497$ lanes)**
/// (and when `extrapolate_quadratic == false`, **Best-of-Pairs Lookahead**).
///
/// Recovers exact Möbius-inversion coefficients:
///   `a_i = ΔT(e_i)`
///   `b_{ij} = ΔT(e_i + e_j) - ΔT(e_i) - ΔT(e_j)`
/// optimizes `T̃(x) = Σ a_i x_i + Σ_{i<j} b_{ij} x_i x_j` via multi-start
/// incremental bit-flip coordinate descent, validates proposed compound
/// combinations in ONE 512-lane bit-sliced pass + exact neural delta, and logs
/// quadratic prediction error and trust-region ratio `ρ`.
#[allow(clippy::too_many_arguments)]
pub fn run_quadratic_31_extraction<'g>(
    egraph: &'g EGraph,
    root: EClassId,
    initial: Extraction<'g>,
    evaluator: &CircuitMatrixIncremental<'_>,
    policy: CandidatePolicy,
    extrapolate_quadratic: bool,
    max_steps: usize,
) -> (EGraphPosition<'g>, f64, HigherOrderStats) {
    use std::time::Instant;
    let mut stats = HigherOrderStats::default();

    let t0 = Instant::now();
    let mut pos = EGraphPosition::from_extraction(egraph, root, initial);
    let mut state = evaluator.init(&pos);
    stats.init_us += t0.elapsed().as_nanos() as f64 / 1000.0;

    let t1 = Instant::now();
    let prior = CostModel::latency_prior();
    let bs = BitSlicedEGraph::from_egraph(egraph, root, &prior);
    let mut choice = bs.selection_from_extraction(&pos.extraction);
    let mut scratch = BitSlicedScratch::new(bs.num_classes(), bs.num_nodes());
    let mut dscratch = DeltaScratch::new(bs.num_classes());
    stats.bs_build_us += t1.elapsed().as_nanos() as f64 / 1000.0;

    for step in 0..max_steps {
        let tg = Instant::now();
        let moves = select_distinct_candidates(&pos, &state, evaluator, &bs, 31, policy, step);
        stats.grad_screen_us += tg.elapsed().as_nanos() as f64 / 1000.0;
        let n = moves.len();
        if n == 0 {
            break;
        }

        let tb = Instant::now();
        let (num_lanes, lane_masks, pairs) = quadratic_masks(n);
        let valid_mask =
            bs.eval_compound_batch_512(&choice, &moves, &lane_masks, num_lanes, &mut scratch);
        stats.structural_batches += 1;
        stats.bitsliced_us += tb.elapsed().as_nanos() as f64 / 1000.0;

        // Evaluate all valid singletons and pairs via zero-alloc NNUE delta.
        let tn = Instant::now();
        let mut a = vec![None::<f64>; n];
        let mut best_delta = -1e-6f64;
        let mut best_subset_bits: u32 = 0;

        for i in 0..n {
            let lane = 1 + i;
            if !valid_mask.bit(lane) {
                stats.rejected_cyclic += 1;
                continue;
            }
            stats.valid_combinations += 1;
            let d = evaluator.delta_sum_from_compound_512(
                &pos,
                &state,
                &bs,
                &choice,
                &scratch,
                &mut dscratch,
                &[moves[i]],
                lane,
            );
            stats.neural_evals += 1;
            a[i] = Some(d);
            if d < best_delta {
                best_delta = d;
                best_subset_bits = 1u32 << i;
            }
        }

        // Exact Möbius inversion for second-order interaction matrix `b[i][j]`.
        let mut b = vec![0.0f64; n * n];
        let mut pair_valid = vec![false; n * n];
        for &(i, j, lane) in &pairs {
            if !valid_mask.bit(lane) {
                stats.rejected_cyclic += 1;
                continue;
            }
            stats.valid_combinations += 1;
            let d_ij = evaluator.delta_sum_from_compound_512(
                &pos,
                &state,
                &bs,
                &choice,
                &scratch,
                &mut dscratch,
                &[moves[i], moves[j]],
                lane,
            );
            stats.neural_evals += 1;
            if let (Some(ai), Some(aj)) = (a[i], a[j]) {
                let bij = d_ij - ai - aj;
                b[i * n + j] = bij;
                b[j * n + i] = bij;
                pair_valid[i * n + j] = true;
                pair_valid[j * n + i] = true;
            }
            if d_ij < best_delta {
                best_delta = d_ij;
                best_subset_bits = (1u32 << i) | (1u32 << j);
            }
        }
        scratch.clear_compound(&choice, &moves);
        stats.neural_eval_us += tn.elapsed().as_nanos() as f64 / 1000.0;

        // Optimize quadratic pseudo-Boolean model `T̃(x) = Σ a_i x_i + Σ_{i<j} b_{ij} x_i x_j`
        // via multi-start incremental bit-flip coordinate descent!
        if extrapolate_quadratic && n >= 3 {
            let ti = Instant::now();
            let mut proposals: Vec<(u32, f64)> = Vec::new();
            let valid_i: Vec<usize> = (0..n).filter(|&i| a[i].is_some()).collect();

            // Multi-start: start from empty, best singleton, and top interacting pairs.
            let mut starts: Vec<u32> = vec![0u32];
            for &i in &valid_i {
                starts.push(1u32 << i);
            }
            // Add top-16 strongest negative-interaction pairs as seeds!
            let mut strong_pairs: Vec<(f64, usize, usize)> = pairs
                .iter()
                .filter_map(|&(i, j, _)| {
                    if pair_valid[i * n + j] && b[i * n + j] < -1e-6 {
                        Some((b[i * n + j], i, j))
                    } else {
                        None
                    }
                })
                .collect();
            strong_pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
            for &(_, i, j) in strong_pairs.iter().take(16) {
                starts.push((1u32 << i) | (1u32 << j));
            }

            let eval_quad = |bits: u32| -> f64 {
                let mut val = 0.0f64;
                for &i in &valid_i {
                    if (bits & (1u32 << i)) != 0 {
                        val += a[i].unwrap_or(0.0);
                        for &j in &valid_i {
                            if j > i && (bits & (1u32 << j)) != 0 {
                                val += b[i * n + j];
                            }
                        }
                    }
                }
                val
            };

            for start_bits in starts {
                let mut x = start_bits;
                // Trust-region cap: up to 6 simultaneous moves per step.
                for _ in 0..8 {
                    let cur_card = x.count_ones();
                    let mut best_flip_delta = -1e-7f64;
                    let mut best_flip_i = usize::MAX;
                    for &i in &valid_i {
                        let xi_on = (x & (1u32 << i)) != 0;
                        if !xi_on && cur_card >= 6 {
                            continue;
                        }
                        // Only add `i` if pairwise-compatible with currently active vars.
                        if !xi_on
                            && valid_i.iter().any(|&j| {
                                j != i && (x & (1u32 << j)) != 0 && !pair_valid[i * n + j]
                            })
                        {
                            continue;
                        }
                        let mut marg = a[i].unwrap_or(0.0);
                        for &j in &valid_i {
                            if j != i && (x & (1u32 << j)) != 0 {
                                marg += b[i * n + j];
                            }
                        }
                        let flip_d = if xi_on { -marg } else { marg };
                        if flip_d < best_flip_delta {
                            best_flip_delta = flip_d;
                            best_flip_i = i;
                        }
                    }
                    if best_flip_i == usize::MAX {
                        break;
                    }
                    x ^= 1u32 << best_flip_i;
                }
                // Keep novel higher-order proposals (`|x| >= 3`).
                if x.count_ones() >= 3 && !proposals.iter().any(|&(p, _)| p == x) {
                    let qval = eval_quad(x);
                    if qval < best_delta {
                        proposals.push((x, qval));
                    }
                }
            }
            proposals.sort_by(|u, v| u.1.total_cmp(&v.1));
            proposals.truncate(32);
            stats.interp_opt_us += ti.elapsed().as_nanos() as f64 / 1000.0;

            // Validate ALL proposed compound subsets in ONE 512-lane bit-sliced pass!
            if !proposals.is_empty() {
                let tb2 = Instant::now();
                let v_lanes = proposals.len() + 1;
                let mut v_masks = vec![BitMask::ZERO; n];
                for (p_idx, &(bits, _)) in proposals.iter().enumerate() {
                    let lane = p_idx + 1;
                    #[allow(clippy::needless_range_loop)]
                    for i in 0..n {
                        if (bits & (1u32 << i)) != 0 {
                            v_masks[i].set_bit(lane);
                        }
                    }
                }
                let v_valid =
                    bs.eval_compound_batch_512(&choice, &moves, &v_masks, v_lanes, &mut scratch);
                stats.structural_batches += 1;
                stats.bitsliced_us += tb2.elapsed().as_nanos() as f64 / 1000.0;

                let tn2 = Instant::now();
                let mut subset_buf = Vec::with_capacity(8);
                for (p_idx, &(bits, pred_delta)) in proposals.iter().enumerate() {
                    let lane = p_idx + 1;
                    if !v_valid.bit(lane) {
                        stats.rejected_cyclic += 1;
                        continue;
                    }
                    stats.valid_combinations += 1;
                    subset_buf.clear();
                    #[allow(clippy::needless_range_loop)]
                    for i in 0..n {
                        if (bits & (1u32 << i)) != 0 {
                            subset_buf.push(moves[i]);
                        }
                    }
                    let actual_delta = evaluator.delta_sum_from_compound_512(
                        &pos,
                        &state,
                        &bs,
                        &choice,
                        &scratch,
                        &mut dscratch,
                        &subset_buf,
                        lane,
                    );
                    stats.neural_evals += 1;
                    stats.quad_pred_abs_err_sum += (pred_delta - actual_delta).abs();
                    stats.quad_pred_count += 1;
                    if pred_delta < -1e-6 {
                        stats.trust_ratio_sum += actual_delta / pred_delta;
                        stats.trust_ratio_count += 1;
                    }
                    if actual_delta < best_delta {
                        best_delta = actual_delta;
                        best_subset_bits = bits;
                    }
                }
                scratch.clear_compound(&choice, &moves);
                stats.neural_eval_us += tn2.elapsed().as_nanos() as f64 / 1000.0;
            }
        }

        if best_subset_bits == 0 {
            break;
        }

        let best_cmvs: Vec<CompactMove> = (0..n)
            .filter(|&i| (best_subset_bits & (1u32 << i)) != 0)
            .map(|i| moves[i])
            .collect();
        let best_mvs: Vec<Move> = best_cmvs
            .iter()
            .map(|m| Move {
                class: m.orig_class,
                alt_idx: m.alt_local_idx,
            })
            .collect();

        let best_singleton = a.iter().flatten().copied().fold(f64::INFINITY, f64::min);
        if best_cmvs.len() >= 2 {
            stats.multi_move_accepts += 1;
            if best_singleton >= -1e-6 {
                stats.local_minima_escaped += 1;
            }
            if (0..n)
                .any(|i| (best_subset_bits & (1u32 << i)) != 0 && a[i].is_some_and(|d| d > 1e-6))
            {
                stats.unfavorable_move_in_win += 1;
            }
        }

        let ta = Instant::now();
        let Some(next_pos) = pos.try_apply_many(&best_mvs) else {
            break;
        };
        evaluator.apply_incremental_many(&pos, &next_pos, &mut state, &best_mvs);
        pos = next_pos;
        for cmv in &best_cmvs {
            choice[cmv.class_idx] = cmv.alt_node;
        }
        stats.apply_us += ta.elapsed().as_nanos() as f64 / 1000.0;
        stats.accepted_steps += 1;
        stats.accepted_cardinality_sum += best_cmvs.len();
    }

    let final_cost = evaluator.cost(&state);
    (pos, final_cost, stats)
}

/// First-order gradient-guided neural hill climber starting from an arbitrary
/// `initial` [`Extraction`] (e.g. Production DP), returning [`HigherOrderStats`]
#[allow(clippy::too_many_arguments)]
/// for direct apples-to-apples comparison with Exp 8A and Exp 8B.
#[must_use]
pub fn run_first_order_from_extraction<'g>(
    egraph: &'g EGraph,
    root: EClassId,
    initial: Extraction<'g>,
    evaluator: &CircuitMatrixIncremental<'_>,
    verify_k: usize,
    max_steps: usize,
) -> (EGraphPosition<'g>, f64, HigherOrderStats) {
    use std::time::Instant;
    let mut stats = HigherOrderStats::default();

    let t0 = Instant::now();
    let mut pos = EGraphPosition::from_extraction(egraph, root, initial);
    let mut state = evaluator.init(&pos);
    stats.init_us += t0.elapsed().as_nanos() as f64 / 1000.0;

    let t1 = Instant::now();
    let prior = CostModel::latency_prior();
    let bs = BitSlicedEGraph::from_egraph(egraph, root, &prior);
    let mut choice = bs.selection_from_extraction(&pos.extraction);
    let mut scratch = BitSlicedScratch64::new(bs.num_classes(), bs.num_nodes());
    let mut dscratch = DeltaScratch::new(bs.num_classes());
    stats.bs_build_us += t1.elapsed().as_nanos() as f64 / 1000.0;

    let batch_k = verify_k.min(63);
    let mut compact_batch = Vec::with_capacity(batch_k);

    for _ in 0..max_steps {
        let tg = Instant::now();
        let grad = evaluator.gradient(&pos, &state);
        let mut ranked: Vec<(f32, Move)> = pos
            .legal_moves()
            .into_iter()
            .filter_map(|mv| {
                evaluator
                    .screen_move(&pos, &state, &grad, mv)
                    .map(|s| (s, mv))
            })
            .collect();
        if ranked.is_empty() {
            stats.grad_screen_us += tg.elapsed().as_nanos() as f64 / 1000.0;
            break;
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

        compact_batch.clear();
        for &(_, mv) in ranked.iter().take(batch_k) {
            let canon = egraph.find(mv.class);
            let cid = bs.class_remap[canon.index()];
            if cid != usize::MAX {
                compact_batch.push(CompactMove {
                    class_idx: cid,
                    orig_class: canon,
                    alt_local_idx: mv.alt_idx,
                    alt_node: bs.class_nodes[cid].start + mv.alt_idx,
                });
            }
        }
        stats.grad_screen_us += tg.elapsed().as_nanos() as f64 / 1000.0;

        let tb = Instant::now();
        let valid_mask = bs.eval_batch_structural_u64(&choice, &compact_batch, &mut scratch);
        stats.structural_batches += 1;
        stats.bitsliced_us += tb.elapsed().as_nanos() as f64 / 1000.0;

        let tn = Instant::now();
        let mut best_delta = -1e-6f64;
        let mut best_choice_update: Option<(usize, usize, Move)> = None;
        for (i, &cmv) in compact_batch.iter().enumerate() {
            let lane = i + 1;
            if ((valid_mask >> lane) & 1) == 0 {
                stats.rejected_cyclic += 1;
                continue;
            }
            stats.valid_combinations += 1;
            let d = evaluator.delta_from_bitsliced_u64(
                &pos,
                &state,
                &bs,
                &choice,
                &scratch,
                &mut dscratch,
                cmv,
                lane,
            );
            stats.neural_evals += 1;
            if d < best_delta {
                best_delta = d;
                best_choice_update = Some((
                    cmv.class_idx,
                    cmv.alt_node,
                    Move {
                        class: cmv.orig_class,
                        alt_idx: cmv.alt_local_idx,
                    },
                ));
            }
        }
        scratch.clear_touched(&choice, &compact_batch);
        stats.neural_eval_us += tn.elapsed().as_nanos() as f64 / 1000.0;

        let Some((cid, alt_node, mv)) = best_choice_update else {
            break;
        };
        let ta = Instant::now();
        let Some(next_pos) = pos.try_apply(mv) else {
            break;
        };
        evaluator.apply_incremental(&pos, &next_pos, &mut state, mv);
        pos = next_pos;
        choice[cid] = alt_node;
        stats.apply_us += ta.elapsed().as_nanos() as f64 / 1000.0;
        stats.accepted_steps += 1;
        stats.accepted_cardinality_sum += 1;
    }

    let final_cost = evaluator.cost(&state);
    (pos, final_cost, stats)
}

/// Exact phase-level timing breakdown (µs) for [`run_bitsliced_differentiable_hill_climb_profiled`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HillClimbProfile {
    pub init_us: f64,
    pub bs_build_us: f64,
    pub grad_screen_us: f64,
    pub bitsliced_us: f64,
    pub delta_us: f64,
    pub apply_us: f64,
    pub steps: usize,
    pub valid_candidates: usize,
    pub cyclic_candidates: usize,
}

impl HillClimbProfile {
    pub fn add_assign(&mut self, other: Self) {
        self.init_us += other.init_us;
        self.bs_build_us += other.bs_build_us;
        self.grad_screen_us += other.grad_screen_us;
        self.bitsliced_us += other.bitsliced_us;
        self.delta_us += other.delta_us;
        self.apply_us += other.apply_us;
        self.steps += other.steps;
        self.valid_candidates += other.valid_candidates;
        self.cyclic_candidates += other.cyclic_candidates;
    }
}

/// Profiled version of [`run_bitsliced_differentiable_hill_climb`].
#[must_use]
pub fn run_bitsliced_differentiable_hill_climb_profiled<'g>(
    egraph: &'g EGraph,
    root: EClassId,
    evaluator: &CircuitMatrixIncremental<'_>,
    verify_k: usize,
    max_steps: usize,
) -> (EGraphPosition<'g>, f64, HillClimbProfile) {
    use std::time::Instant;
    let mut prof = HillClimbProfile::default();

    let t0 = Instant::now();
    let mut pos = EGraphPosition::bootstrap(egraph, root);
    let mut state = evaluator.init(&pos);
    prof.init_us += t0.elapsed().as_nanos() as f64 / 1000.0;

    let t1 = Instant::now();
    let prior = CostModel::latency_prior();
    let bs = BitSlicedEGraph::from_egraph(egraph, root, &prior);
    let mut choice = bs.selection_from_extraction(&pos.extraction);
    let mut scratch = BitSlicedScratch64::new(bs.num_classes(), bs.num_nodes());
    let mut dscratch = DeltaScratch::new(bs.num_classes());
    prof.bs_build_us += t1.elapsed().as_nanos() as f64 / 1000.0;

    let batch_k = verify_k.min(63);
    let mut compact_batch = Vec::with_capacity(batch_k);

    for _ in 0..max_steps {
        let tg = Instant::now();
        let grad = evaluator.gradient(&pos, &state);
        let mut ranked: Vec<(f32, Move)> = pos
            .legal_moves()
            .into_iter()
            .filter_map(|mv| {
                evaluator
                    .screen_move(&pos, &state, &grad, mv)
                    .map(|s| (s, mv))
            })
            .collect();
        if ranked.is_empty() {
            prof.grad_screen_us += tg.elapsed().as_nanos() as f64 / 1000.0;
            break;
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

        compact_batch.clear();
        for &(_, mv) in ranked.iter().take(batch_k) {
            let canon = egraph.find(mv.class);
            let cid = bs.class_remap[canon.index()];
            if cid != usize::MAX {
                let alt_node = bs.class_nodes[cid].start + mv.alt_idx;
                compact_batch.push(CompactMove {
                    class_idx: cid,
                    orig_class: canon,
                    alt_local_idx: mv.alt_idx,
                    alt_node,
                });
            }
        }
        prof.grad_screen_us += tg.elapsed().as_nanos() as f64 / 1000.0;

        let tb = Instant::now();
        let valid_mask = bs.eval_batch_structural_u64(&choice, &compact_batch, &mut scratch);
        prof.bitsliced_us += tb.elapsed().as_nanos() as f64 / 1000.0;

        let td = Instant::now();
        let mut best_delta = 0.0f64;
        let mut best_choice_update: Option<(usize, usize, Move)> = None;
        for (i, &cmv) in compact_batch.iter().enumerate() {
            let lane = i + 1;
            if ((valid_mask >> lane) & 1) == 0 {
                prof.cyclic_candidates += 1;
                continue;
            }
            prof.valid_candidates += 1;
            let d = evaluator.delta_from_bitsliced_u64(
                &pos,
                &state,
                &bs,
                &choice,
                &scratch,
                &mut dscratch,
                cmv,
                lane,
            );
            if d < best_delta {
                best_delta = d;
                best_choice_update = Some((
                    cmv.class_idx,
                    cmv.alt_node,
                    Move {
                        class: cmv.orig_class,
                        alt_idx: cmv.alt_local_idx,
                    },
                ));
            }
        }
        scratch.clear_touched(&choice, &compact_batch);
        prof.delta_us += td.elapsed().as_nanos() as f64 / 1000.0;

        let Some((cid, alt_node, mv)) = best_choice_update else {
            break;
        };
        let ta = Instant::now();
        let Some(next_pos) = pos.try_apply(mv) else {
            break;
        };
        evaluator.apply_incremental(&pos, &next_pos, &mut state, mv);
        pos = next_pos;
        choice[cid] = alt_node;
        prof.apply_us += ta.elapsed().as_nanos() as f64 / 1000.0;
        prof.steps += 1;
    }

    let final_cost = evaluator.cost(&state);
    (pos, final_cost, prof)
}

/// Hybrid **Packed 64-Lane `u64` Bit-Sliced GF(2) + Differentiable Hill Climber**:
///
/// 1. `CircuitMatrixIncremental::gradient` + `screen_move` (`∇_{h_c} T̂ · (h_alt - h_{σ(c)})`)
///    ranks all legal moves in `O(D)` per move.
/// 2. **ONE single-register `u64` bit-sliced GF(2) pass** (`eval_batch_structural_u64`)
///    evaluates up to **63** shortlisted moves simultaneously — exact cycle check,
///    exact active reachability, exact entering/leaving sets!
/// 3. **ZERO `pos.try_apply(mv)` and ZERO heap allocations on candidate moves!**
///    Calls `delta_from_bitsliced_u64` directly on the packed `u64` bitmasks.
/// 4. Truly incremental `apply_incremental` updates only the dirty cone and
///    affected `enode_h_fwd` entries ONCE per accepted step!
#[must_use]
pub fn run_bitsliced_differentiable_hill_climb<'g>(
    egraph: &'g EGraph,
    root: EClassId,
    evaluator: &CircuitMatrixIncremental<'_>,
    verify_k: usize,
    max_steps: usize,
) -> (EGraphPosition<'g>, f64, usize) {
    let (pos, cost, prof) = run_bitsliced_differentiable_hill_climb_profiled(
        egraph, root, evaluator, verify_k, max_steps,
    );
    (pos, cost, prof.steps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::LatticeShape;
    use pixelflow_search::egraph::{Optimizer, Vocabulary, insert};

    #[test]
    #[should_panic(expected = "circuit evaluator cannot represent")]
    fn unsupported_leaf_is_not_priced_as_a_variable() {
        let _ = enode_tag(&ENode::Extent(0));
    }

    #[test]
    fn repeated_inputs_keep_their_consumer_channels() {
        use crate::factor_pgo::{CircuitMatrices, FactorDag};
        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 42);
        let cache = KernelSummaryCache::new();
        let cm = CircuitMatrixIncremental {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        for ports in [[0, 1, 0], [0, 1, 1], [0, 0, 1], [0, 0, 0]] {
            let mut arena = ExprArena::new();
            let [left, right, addend] = ports.map(|v| arena.push_var(v));
            let root = arena.push_ternary(OpKind::MulAdd, left, right, addend);
            let mut builder = Optimizer::production().egraph();
            let rc = insert(arena.term(root), &mut builder, Vocabulary::Runtime).unwrap();
            let graph = builder.into_graph();
            let pos = EGraphPosition::bootstrap(&graph, rc);
            let (selected, r) = pos.to_arena();
            let dag = FactorDag::from_arena(&selected, r);
            let edges = CircuitMatrices::from_dag(&dag);
            let parent = pos.active.len() - 1;
            assert_eq!(dag.nodes.len(), pos.active.len());
            assert_eq!(dag.nodes[parent].tag, NodeTag::Op(OpKind::MulAdd));
            // Derive the expected use counts from operand positions,
            // independently of the forward and reverse traversal code.
            for slot in 0..parent {
                let NodeTag::Var(v) = dag.nodes[slot].tag else {
                    panic!("expected input")
                };
                assert_eq!(edges.a_out[slot], vec![parent; usize::from(ports[2] == v)]);
                assert_eq!(edges.b_out[slot], vec![parent; usize::from(ports[0] == v)]);
                assert_eq!(edges.c_out[slot], vec![parent; usize::from(ports[1] == v)]);
            }
            let reference = eval.forward(&edges, &vocab);
            let state = cm.init(&pos);
            for (slot, (actual, expected)) in
                state.active_h_bwd.iter().zip(&reference.h_bwd).enumerate()
            {
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| (a - b).abs() < 1e-6),
                    "wrong consumer embedding at {slot} for {ports:?}"
                );
            }
            assert!((state.pred - reference.pred).abs() < 1e-6, "{ports:?}");
        }
    }

    fn saturated_test_egraph() -> (EGraph, EClassId) {
        // `(X + Y) * 0.5 + (X + Y) * 0.25 + X * X` — gives rich algebraic swaps!
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c1 = a.push_const(0.5);
        let c2 = a.push_const(0.25);
        let s = a.push_binary(OpKind::Add, x, y);
        let t1 = a.push_binary(OpKind::Mul, s, c1);
        let t2 = a.push_binary(OpKind::Mul, s, c2);
        let sum = a.push_binary(OpKind::Add, t1, t2);
        let xx = a.push_binary(OpKind::Mul, x, x);
        let root = a.push_binary(OpKind::Add, sum, xx);

        let mut opt = Optimizer::production().for_lattice(LatticeShape::new([64, 64]));
        let mut eg = opt.egraph();
        let rc = insert(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, rc);
        (eg.into_graph(), rc)
    }

    #[test]
    fn all_three_incremental_evaluators_and_dot_product_screening_work() {
        let (egraph, root) = saturated_test_egraph();
        let pos = EGraphPosition::bootstrap(&egraph, root);
        let moves = pos.legal_moves();
        assert!(
            !moves.is_empty(),
            "expected legal moves in saturated e-graph"
        );

        // 1. LatencyPriorIncremental
        let lp = LatencyPriorIncremental {
            prior: CostModel::latency_prior(),
        };
        let lp_state = lp.init(&pos);
        assert!(lp.cost(&lp_state) > 0.0);

        // 2. CriticalPathIncremental
        let cp = CriticalPathIncremental {
            prior: CostModel::latency_prior(),
        };
        let cp_state = cp.init(&pos);
        assert!(cp.cost(&cp_state) > 0.0);

        // 3. CircuitMatrixIncremental + DifferentiableEvaluator dot-product screening
        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 42);
        let cache = KernelSummaryCache::new();
        let cm = CircuitMatrixIncremental {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };
        let cm_state = cm.init(&pos);
        let grad = cm.gradient(&pos, &cm_state);

        let mut screened = 0usize;
        let mut checked_deltas = 0usize;
        for &mv in &moves {
            if let Some(s) = cm.screen_move(&pos, &cm_state, &grad, mv) {
                assert!(s.is_finite());
                screened += 1;
            }
            if let Some(next) = pos.try_apply(mv) {
                let inc_delta = cm
                    .delta(&pos, &cm_state, mv)
                    .expect("delta matches try_apply");
                let full_delta = f64::from(cm.compute_full_state(&next).pred - cm_state.pred);
                assert!(
                    (inc_delta - full_delta).abs() < 1e-5,
                    "sparse NNUE delta mismatch for {mv:?}: inc={inc_delta} vs full={full_delta}"
                );
                checked_deltas += 1;
            }
        }
        assert_eq!(
            screened,
            moves.len(),
            "every legal move should be screenable via dot product"
        );
        assert!(
            checked_deltas > 0,
            "expected at least one legal acyclic move"
        );

        // Run the generic differentiable hill climber AND the packed u64 bit-sliced version!
        let bs = BitSlicedEGraph::from_egraph(&egraph, root, &CostModel::latency_prior());
        let choice = bs.selection_from_extraction(&pos.extraction);
        let (_, cmoves) = bs.active_and_legal_moves(&choice);
        let mut scratch64 = BitSlicedScratch64::new(bs.num_classes(), bs.num_nodes());
        let mut dscratch = DeltaScratch::new(bs.num_classes());
        for chunk in cmoves.chunks(63) {
            let valid_mask = bs.eval_batch_structural_u64(&choice, chunk, &mut scratch64);
            for (i, &cmv) in chunk.iter().enumerate() {
                let lane = i + 1;
                if ((valid_mask >> lane) & 1) != 0 {
                    let bs_delta = cm.delta_from_bitsliced_u64(
                        &pos,
                        &cm_state,
                        &bs,
                        &choice,
                        &scratch64,
                        &mut dscratch,
                        cmv,
                        lane,
                    );
                    let scalar_mv = Move {
                        class: cmv.orig_class,
                        alt_idx: cmv.alt_local_idx,
                    };
                    let next = pos.try_apply(scalar_mv).unwrap();
                    let full_state = cm.compute_full_state(&next);
                    let full_delta = f64::from(full_state.pred - cm_state.pred);
                    assert!(
                        (bs_delta - full_delta).abs() < 1e-5,
                        "packed u64 zero-try_apply delta mismatch for {cmv:?}: bs={bs_delta} vs full={full_delta}"
                    );
                    // Also verify `apply_incremental` matches `compute_full_state`!
                    let mut inc_state = cm_state.clone();
                    cm.apply_incremental(&pos, &next, &mut inc_state, scalar_mv);
                    assert!(
                        (inc_state.pred - full_state.pred).abs() < 1e-5,
                        "apply_incremental pred mismatch for {cmv:?}: inc={} vs full={}",
                        inc_state.pred,
                        full_state.pred
                    );
                }
            }
            scratch64.clear_touched(&choice, chunk);
        }

        let (final_pos, final_cost, _steps) =
            run_differentiable_hill_climb(&egraph, root, &cm, 8, 12);
        let (bs_pos, bs_cost, _bs_steps) =
            run_bitsliced_differentiable_hill_climb(&egraph, root, &cm, 8, 12);
        assert!(final_cost <= cm.cost(&cm_state) + 1e-6);
        assert!(
            (bs_cost - final_cost).abs() < 1e-5,
            "packed bit-sliced hill climb diverged: bs={bs_cost} vs scalar={final_cost}"
        );
        let (out_a, out_r) = bs_pos.to_arena();
        assert!(!out_a.is_empty());
        let _ = (final_pos, out_r);
    }

    #[test]
    fn compound_512_exhaustive_subsets_match_full_recomputation() {
        let (egraph, root) = saturated_test_egraph();
        let pos = EGraphPosition::bootstrap(&egraph, root);
        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 42);
        let cache = KernelSummaryCache::new();
        let cm = CircuitMatrixIncremental {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };
        let state = cm.init(&pos);
        let bs = BitSlicedEGraph::from_egraph(&egraph, root, &CostModel::latency_prior());
        let choice = bs.selection_from_extraction(&pos.extraction);
        let (_, all_moves) = bs.active_and_legal_moves(&choice);

        // Pick up to 6 distinct-class moves (2^6 = 64 compound subsets!).
        let mut distinct: Vec<CompactMove> = Vec::new();
        for mv in all_moves {
            if !distinct.iter().any(|d| d.class_idx == mv.class_idx) {
                distinct.push(mv);
                if distinct.len() == 6 {
                    break;
                }
            }
        }
        assert!(distinct.len() >= 3, "need at least 3 distinct-class moves");

        let (num_lanes, lane_masks) = truth_table_masks(distinct.len());
        let mut scratch = BitSlicedScratch::new(bs.num_classes(), bs.num_nodes());
        let mut dscratch = DeltaScratch::new(bs.num_classes());
        let valid_mask =
            bs.eval_compound_batch_512(&choice, &distinct, &lane_masks, num_lanes, &mut scratch);

        let mut checked_compound = 0usize;
        for lane in 1..num_lanes {
            let subset_cmv: Vec<CompactMove> = (0..distinct.len())
                .filter(|&i| (lane & (1 << i)) != 0)
                .map(|i| distinct[i])
                .collect();
            let subset_mv: Vec<Move> = subset_cmv
                .iter()
                .map(|m| Move {
                    class: m.orig_class,
                    alt_idx: m.alt_local_idx,
                })
                .collect();
            let bs_valid = valid_mask.bit(lane);
            let next_opt = pos.try_apply_many(&subset_mv);
            assert_eq!(
                bs_valid,
                next_opt.is_some(),
                "compound cycle-check mismatch on lane {lane} (|S|={})",
                subset_cmv.len()
            );
            if let Some(next) = next_opt {
                let inc_delta = cm.delta_from_compound_512(
                    &pos,
                    &state,
                    &bs,
                    &choice,
                    &scratch,
                    &mut dscratch,
                    &subset_cmv,
                    lane,
                );
                let full_state = cm.compute_full_state(&next);
                let full_delta = f64::from(full_state.pred - state.pred);
                assert!(
                    (inc_delta - full_delta).abs() < 1e-5,
                    "compound delta mismatch on lane {lane} (|S|={}): inc={inc_delta} vs full={full_delta}",
                    subset_cmv.len()
                );
                if subset_cmv.len() >= 2 && checked_compound < 8 {
                    let mut applied = state.clone();
                    cm.apply_incremental_many(&pos, &next, &mut applied, &subset_mv);
                    assert!(
                        (applied.pred - full_state.pred).abs() < 1e-5,
                        "apply_incremental_many mismatch on lane {lane}"
                    );
                }
                if subset_cmv.len() >= 2 {
                    checked_compound += 1;
                }
            }
        }
        scratch.clear_compound(&choice, &distinct);
        assert!(
            checked_compound > 0,
            "expected valid compound moves with |S| >= 2"
        );
    }
}
