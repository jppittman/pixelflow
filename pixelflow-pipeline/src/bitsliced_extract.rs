//! Bit-sliced Boolean Structural Extraction Engine (GF(2) parallel e-graph moves).
//!
//! Reformulates e-graph structural extraction — reachability, cycle checking,
//! sharing accounting, and entering/leaving node sets — as packed, parallel
//! Boolean algebra over `W` simultaneous hypothetical extractions (`Mask = [u64; WORDS]`,
//! e.g., `W = 64` or `W = 512` lanes):
//!
//! - Lane `0` is the current base extraction `s ∈ F_2^N`.
//! - Lanes `1..W` are candidate single-class swaps `s ⊕ δ_w` (2 bit-flips each).
//! - Active reachability `a = P(s)` is computed across all `W` lanes in parallel
//!   by worklist-driven bit-sliced `AND` / `OR` propagation.
//! - Acyclicity `valid = acyclic[root]` is computed across all `W` lanes in parallel
//!   by bottom-up bit-sliced `AND` / `OR` peeling (exact cycle detection!).
//! - Exact Boolean derivatives give the entering and leaving node/class sets
//!   for all `W - 1` candidates simultaneously:
//!   `Δa = P(s) ⊕ P(s ⊕ δ)`
//!   `enter = P(s ⊕ δ) & !P(s)`
//!   `leave = P(s) & !P(s ⊕ δ)`
//!
//! This eliminates per-candidate `Extraction` cloning, scalar DFS cycle checks,
//! and scalar reachability walks for both handcrafted evaluators (`LatencyPrior`)
//! and the learned `CircuitMatrixIncremental` evaluator.

use std::ops::Range;

use pixelflow_core::{Bits, Kernel, Manifold, PlaneRegion, WordParam, WordValues};
use pixelflow_search::egraph::native::{CostModel, EClassId, EGraph, ENode, Extraction};

/// Number of `u64` words per bit-sliced lane pack (`8 × 64 = 512` parallel lanes,
/// mapping directly to 1× AVX-512 `zmm` or 4× NEON `v128` registers).
pub const MASK_WORDS: usize = 8;
/// Total parallel hypothetical extractions per batch (lane 0 = base, lanes 1..512 = candidates).
pub const MAX_LANES: usize = MASK_WORDS * 64;
/// Maximum candidate moves evaluated in a single bit-sliced pass (`511`).
pub const MAX_BATCH_MOVES: usize = MAX_LANES - 1;

/// Packed 512-bit Boolean vector representing one Boolean variable across 512
/// simultaneous hypothetical extractions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(align(64))]
pub struct BitMask(pub [u64; MASK_WORDS]);

impl BitMask {
    pub const ZERO: Self = Self([0u64; MASK_WORDS]);

    #[inline]
    #[must_use]
    pub fn all_lanes(num_lanes: usize) -> Self {
        let mut w = [0u64; MASK_WORDS];
        let mut rem = num_lanes.min(MAX_LANES);
        for slot in &mut w {
            if rem >= 64 {
                *slot = u64::MAX;
                rem -= 64;
            } else if rem > 0 {
                *slot = (1u64 << rem) - 1;
                rem = 0;
            }
        }
        Self(w)
    }

    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        (self.0[0]
            | self.0[1]
            | self.0[2]
            | self.0[3]
            | self.0[4]
            | self.0[5]
            | self.0[6]
            | self.0[7])
            == 0
    }

    #[inline]
    #[must_use]
    pub fn bit(&self, lane: usize) -> bool {
        ((self.0[lane >> 6] >> (lane & 63)) & 1) != 0
    }

    #[inline]
    pub fn flip_bit(&mut self, lane: usize) {
        self.0[lane >> 6] ^= 1u64 << (lane & 63);
    }

    #[inline]
    pub fn set_bit(&mut self, lane: usize) {
        self.0[lane >> 6] |= 1u64 << (lane & 63);
    }

    #[inline]
    #[must_use]
    pub fn broadcast_lane0(&self, all_mask: Self) -> Self {
        if (self.0[0] & 1) != 0 {
            all_mask
        } else {
            Self::ZERO
        }
    }

    #[inline]
    #[must_use]
    pub fn and(self, rhs: Self) -> Self {
        let mut out = [0u64; MASK_WORDS];
        for i in 0..MASK_WORDS {
            out[i] = self.0[i] & rhs.0[i];
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    pub fn or(self, rhs: Self) -> Self {
        let mut out = [0u64; MASK_WORDS];
        for i in 0..MASK_WORDS {
            out[i] = self.0[i] | rhs.0[i];
        }
        Self(out)
    }

    #[inline]
    #[must_use]
    pub fn xor(self, rhs: Self) -> Self {
        let mut out = [0u64; MASK_WORDS];
        for i in 0..MASK_WORDS {
            out[i] = self.0[i] ^ rhs.0[i];
        }
        Self(out)
    }

    /// `self & !rhs`
    #[inline]
    #[must_use]
    pub fn and_not(self, rhs: Self) -> Self {
        let mut out = [0u64; MASK_WORDS];
        for i in 0..MASK_WORDS {
            out[i] = self.0[i] & !rhs.0[i];
        }
        Self(out)
    }

    #[inline]
    pub fn or_assign(&mut self, rhs: Self) {
        for i in 0..MASK_WORDS {
            self.0[i] |= rhs.0[i];
        }
    }

    #[inline]
    pub fn and_assign(&mut self, rhs: Self) {
        for i in 0..MASK_WORDS {
            self.0[i] &= rhs.0[i];
        }
    }

    /// Iterate over every set bit index `lane` in `self` using `trailing_zeros()`.
    #[inline]
    pub fn for_each_set_bit(self, mut f: impl FnMut(usize)) {
        for (wi, &word) in self.0.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                f(base + tz);
                w &= w - 1;
            }
        }
    }
}

/// A compact candidate swap inside [`BitSlicedEGraph`]: switch `class_idx` to
/// its `alt_local_idx`-th e-node (global node index `alt_node`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactMove {
    pub class_idx: usize,
    pub orig_class: EClassId,
    pub alt_local_idx: usize,
    pub alt_node: usize,
}

/// Result of evaluating a batch of `k <= 511` candidate moves in parallel via
/// bit-sliced Boolean algebra.
pub struct BatchStructuralResult {
    /// Number of candidate moves in lanes `1..=num_moves`.
    pub num_moves: usize,
    /// Bit `w` is `1` iff extraction `w` is acyclic (valid).
    pub valid_mask: BitMask,
    /// Per-compact-class active reachability bitmask `a[c]` across lanes `0..=num_moves`.
    pub class_active: Vec<BitMask>,
    /// Per-compact-class entering bitmask `a[c] & !base_a[c] & valid_mask`.
    pub class_enter: Vec<BitMask>,
    /// Per-compact-class leaving bitmask `base_a[c] & !a[c] & valid_mask`.
    pub class_leave: Vec<BitMask>,
    /// Per-global-node entering bitmask `(a[c] & sel[n]) & !base_u[n] & valid_mask`.
    pub node_enter: Vec<BitMask>,
    /// Per-global-node leaving bitmask `base_u[n] & !(a[c] & sel[n]) & valid_mask`.
    pub node_leave: Vec<BitMask>,
}

/// Static flat CSR representation of a saturated [`EGraph`] for bit-sliced
/// Boolean extraction. Built once per e-graph; zero allocations in the hot loop.
pub struct BitSlicedEGraph {
    /// Compact canonical e-class index -> original `EClassId`.
    pub orig_class: Vec<EClassId>,
    /// Original `EClassId::index()` -> compact class index (`usize::MAX` if non-canonical).
    pub class_remap: Vec<usize>,
    /// Compact root class index.
    pub root_cid: usize,
    /// For each compact class `c`, range of its e-nodes in `node_*` arrays.
    pub class_nodes: Vec<Range<usize>>,
    /// For each global node `n`, its owning compact class `c`.
    pub node_class: Vec<usize>,
    /// For each global node `n`, range of its child compact class IDs in `children_buf`.
    pub node_children: Vec<Range<usize>>,
    /// Flat child compact class IDs for all e-nodes.
    pub children_buf: Vec<usize>,
    /// Reverse CSR: for each compact class `c`, range of parent compact classes
    /// (deduplicated) that have an e-node referencing `c`.
    pub class_parents: Vec<Range<usize>>,
    /// Flat parent compact class IDs for reverse worklist acyclicity peeling.
    pub parents_buf: Vec<usize>,
    /// Additive `LatencyPrior` op cost for each global node `n`.
    pub node_op_cost: Vec<i32>,
}

/// Reusable scratch buffers for zero-allocation 64-lane (`u64`) bit-sliced
/// structural evaluation — 1 CPU register per class/node for up to 63 moves!
pub struct BitSlicedScratch64 {
    sel: Vec<u64>,
    pub class_active: Vec<u64>,
    pub class_enter: Vec<u64>,
    pub class_leave: Vec<u64>,
    frontier: Vec<u64>,
    next_frontier: Vec<u64>,
    acyclic: Vec<u64>,
    active_work: Vec<usize>,
    next_work: Vec<usize>,
    pub active_cids: Vec<usize>,
    in_queue: Vec<bool>,
}

impl BitSlicedScratch64 {
    #[must_use]
    pub fn new(c_len: usize, n_len: usize) -> Self {
        Self {
            sel: vec![0u64; n_len],
            class_active: vec![0u64; c_len],
            class_enter: vec![0u64; c_len],
            class_leave: vec![0u64; c_len],
            frontier: vec![0u64; c_len],
            next_frontier: vec![0u64; c_len],
            acyclic: vec![0u64; c_len],
            active_work: Vec::with_capacity(c_len),
            next_work: Vec::with_capacity(c_len),
            active_cids: Vec::with_capacity(c_len),
            in_queue: vec![false; c_len],
        }
    }

    /// Clear only the touched entries from the previous `eval_batch_structural_u64` call.
    pub fn clear_touched(&mut self, choice: &[usize], moves: &[CompactMove]) {
        for &cid in &self.active_cids {
            self.class_active[cid] = 0;
            self.class_enter[cid] = 0;
            self.class_leave[cid] = 0;
            self.acyclic[cid] = 0;
        }
        for &cur_n in choice {
            self.sel[cur_n] = 0;
        }
        for mv in moves {
            self.sel[mv.alt_node] = 0;
        }
    }
}

/// Reusable scratch buffers for zero-allocation bit-sliced batch evaluation.
pub struct BitSlicedScratch {
    sel: Vec<BitMask>,
    pub class_active: Vec<BitMask>,
    pub class_enter: Vec<BitMask>,
    pub class_leave: Vec<BitMask>,
    frontier: Vec<BitMask>,
    next_frontier: Vec<BitMask>,
    acyclic: Vec<BitMask>,
    active_work: Vec<usize>,
    next_work: Vec<usize>,
    pub active_cids: Vec<usize>,
    in_queue: Vec<bool>,
    deltas: Vec<i32>,
}

impl BitSlicedScratch {
    #[must_use]
    pub fn new(c_len: usize, n_len: usize) -> Self {
        Self {
            sel: vec![BitMask::ZERO; n_len],
            class_active: vec![BitMask::ZERO; c_len],
            class_enter: vec![BitMask::ZERO; c_len],
            class_leave: vec![BitMask::ZERO; c_len],
            frontier: vec![BitMask::ZERO; c_len],
            next_frontier: vec![BitMask::ZERO; c_len],
            acyclic: vec![BitMask::ZERO; c_len],
            active_work: Vec::with_capacity(c_len),
            next_work: Vec::with_capacity(c_len),
            active_cids: Vec::with_capacity(c_len),
            in_queue: vec![false; c_len],
            deltas: vec![0i32; MAX_LANES],
        }
    }

    /// Clear only the touched entries from [`BitSlicedEGraph::eval_compound_batch_512`].
    pub fn clear_compound(&mut self, choice: &[usize], moves: &[CompactMove]) {
        for &cid in &self.active_cids {
            self.class_active[cid] = BitMask::ZERO;
            self.class_enter[cid] = BitMask::ZERO;
            self.class_leave[cid] = BitMask::ZERO;
            self.acyclic[cid] = BitMask::ZERO;
        }
        for &cur_n in choice {
            self.sel[cur_n] = BitMask::ZERO;
        }
        for mv in moves {
            self.sel[mv.alt_node] = BitMask::ZERO;
        }
    }
}

/// Which of a list of moves are made in which lane: bit `w` of `masks[i]` is
/// set iff lane `w` makes move `i`. Lane `0` makes none, so it is the incumbent.
#[derive(Clone, Debug)]
pub struct SubsetLanes {
    /// Lanes in use, `1..=MAX_LANES`.
    pub count: usize,
    pub masks: Vec<BitMask>,
}

/// Simultaneous edits of one incumbent selection, one subset of `moves` per lane.
#[derive(Clone, Copy)]
pub struct CompoundBatch<'a> {
    /// The incumbent's selected node of each compact class.
    pub choice: &'a [usize],
    /// Must target distinct `class_idx` values.
    pub moves: &'a [CompactMove],
    pub lanes: &'a SubsetLanes,
}

/// The `n <= 9` truth table, for exhaustive `2^n <= 512` subset enumeration:
/// lane `j` has move `i` active iff `(j & (1 << i)) != 0`.
#[must_use]
pub fn truth_table_masks(n: usize) -> SubsetLanes {
    debug_assert!(n <= 9);
    let count = 1usize << n;
    let mut masks = vec![BitMask::ZERO; n];
    for (i, mask) in masks.iter_mut().enumerate() {
        for lane in 0..count {
            if (lane & (1 << i)) != 0 {
                mask.set_bit(lane);
            }
        }
    }
    SubsetLanes { count, masks }
}

/// Build the `n <= 31` quadratic-interpolation lanes (`1 + n + n*(n-1)/2 <= 497` of them):
/// - lane `0`: incumbent
/// - lane `1 + i`: singleton `e_i`
/// - lane `pair_lanes[k]`: pair `e_i + e_j` (`i < j`), returned as `(i, j, lane)`.
#[must_use]
pub fn quadratic_masks(n: usize) -> (SubsetLanes, Vec<(usize, usize, usize)>) {
    debug_assert!(n <= 31);
    let mut masks = vec![BitMask::ZERO; n];
    for (i, mask) in masks.iter_mut().enumerate() {
        mask.set_bit(1 + i);
    }
    let mut pairs = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    let mut lane = 1 + n;
    for i in 0..n {
        for j in (i + 1)..n {
            masks[i].set_bit(lane);
            masks[j].set_bit(lane);
            pairs.push((i, j, lane));
            lane += 1;
        }
    }
    (SubsetLanes { count: lane, masks }, pairs)
}

impl BitSlicedEGraph {
    /// Compile a saturated `egraph` + `root` into a flat CSR Boolean circuit.
    ///
    /// Discovers all canonical e-classes reachable from `root` through ANY
    /// e-node (not just the current extraction) so every possible legal move
    /// lives inside the compact index space `0..num_classes`.
    #[must_use]
    pub fn from_egraph(egraph: &EGraph, root: EClassId, prior: &CostModel) -> Self {
        let total_ids = egraph.num_classes();
        let mut class_remap = vec![usize::MAX; total_ids];
        let mut orig_class = Vec::new();
        let mut stack = vec![egraph.find(root)];

        // BFS/DFS over the full e-graph from root to collect all reachable canonical classes.
        while let Some(c) = stack.pop() {
            let canon = egraph.find(c);
            if class_remap[canon.index()] != usize::MAX {
                continue;
            }
            let cid = orig_class.len();
            class_remap[canon.index()] = cid;
            orig_class.push(canon);
            for node in egraph.nodes(canon) {
                for child in node.children() {
                    let cc = egraph.find(child);
                    if class_remap[cc.index()] == usize::MAX {
                        stack.push(cc);
                    }
                }
            }
        }

        let num_classes = orig_class.len();
        let root_cid = class_remap[egraph.find(root).index()];
        let mut class_nodes = Vec::with_capacity(num_classes);
        let mut node_class = Vec::new();
        let mut node_children = Vec::new();
        let mut children_buf = Vec::new();
        let mut node_op_cost = Vec::new();
        let mut parent_lists: Vec<Vec<usize>> = vec![Vec::new(); num_classes];
        let mut last_parent = vec![usize::MAX; num_classes];

        for (cid, &canon) in orig_class.iter().enumerate() {
            let n_start = node_class.len();
            for node in egraph.nodes(canon) {
                node_class.push(cid);
                let c_start = children_buf.len();
                for child in node.children() {
                    let cc = egraph.find(child);
                    let child_cid = class_remap[cc.index()];
                    debug_assert_ne!(child_cid, usize::MAX);
                    children_buf.push(child_cid);
                    if last_parent[child_cid] != cid {
                        last_parent[child_cid] = cid;
                        parent_lists[child_cid].push(cid);
                    }
                }
                node_children.push(c_start..children_buf.len());
                let cost = match node {
                    ENode::Op { op, .. } => prior.cost(*op) as i32,
                    ENode::Derivative { .. } => prior.cost(pixelflow_ir::OpKind::Dwrt) as i32,
                    _ => 0,
                };
                node_op_cost.push(cost);
            }
            class_nodes.push(n_start..node_class.len());
        }

        let mut class_parents = Vec::with_capacity(num_classes);
        let mut parents_buf = Vec::new();
        for plist in parent_lists {
            let p_start = parents_buf.len();
            parents_buf.extend(plist);
            class_parents.push(p_start..parents_buf.len());
        }

        Self {
            orig_class,
            class_remap,
            root_cid,
            class_nodes,
            node_class,
            node_children,
            children_buf,
            class_parents,
            parents_buf,
            node_op_cost,
        }
    }

    #[inline]
    #[must_use]
    pub fn num_classes(&self) -> usize {
        self.orig_class.len()
    }

    #[inline]
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.node_class.len()
    }

    /// Build the initial selection vector `choice_node[cid] = global node idx`
    /// from a valid [`Extraction`] (falling back to the first e-node for
    /// currently inactive classes).
    #[must_use]
    pub fn selection_from_extraction(&self, ex: &Extraction<'_>) -> Vec<usize> {
        let mut choice = Vec::with_capacity(self.num_classes());
        for (cid, &canon) in self.orig_class.iter().enumerate() {
            let local_idx = ex.choice(canon).unwrap_or(0);
            let range = &self.class_nodes[cid];
            let global_n = (range.start + local_idx).min(range.end.saturating_sub(1));
            choice.push(global_n);
        }
        choice
    }

    /// Compute the active class mask (lane 0 only) and list all legal single-class
    /// moves on active multi-node e-classes for the current selection `choice`.
    #[must_use]
    pub fn active_and_legal_moves(&self, choice: &[usize]) -> (Vec<bool>, Vec<CompactMove>) {
        let c_len = self.num_classes();
        let mut active = vec![false; c_len];
        let mut stack = vec![self.root_cid];
        active[self.root_cid] = true;
        while let Some(cid) = stack.pop() {
            let n = choice[cid];
            for &child in &self.children_buf[self.node_children[n].clone()] {
                if !active[child] {
                    active[child] = true;
                    stack.push(child);
                }
            }
        }

        let mut moves = Vec::new();
        for cid in 0..c_len {
            if !active[cid] {
                continue;
            }
            let range = self.class_nodes[cid].clone();
            if range.len() <= 1 {
                continue;
            }
            let cur = choice[cid];
            let orig = self.orig_class[cid];
            for (local_idx, global_n) in range.enumerate() {
                if global_n != cur {
                    moves.push(CompactMove {
                        class_idx: cid,
                        orig_class: orig,
                        alt_local_idx: local_idx,
                        alt_node: global_n,
                    });
                }
            }
        }
        (active, moves)
    }

    /// Evaluate up to `MAX_BATCH_MOVES` (`511`) candidate moves simultaneously
    /// in a single bit-sliced Boolean pass!
    ///
    /// Returns exact cycle validity (`valid_mask`) and exact Boolean derivatives
    /// (`class_enter`, `class_leave`, `node_enter`, `node_leave`) for all
    /// `moves.len()` candidates at once.
    #[must_use]
    pub fn eval_batch_structural(
        &self,
        choice: &[usize],
        moves: &[CompactMove],
    ) -> BatchStructuralResult {
        debug_assert!(moves.len() <= MAX_BATCH_MOVES);
        let num_moves = moves.len();
        let num_lanes = num_moves + 1; // lane 0 = base, lanes 1..=num_moves = candidates
        let all_mask = BitMask::all_lanes(num_lanes);
        let c_len = self.num_classes();
        let n_len = self.num_nodes();

        // 1. Construct bit-sliced selection vector `s ⊕ δ_w` (2 bit-flips per candidate!).
        let mut sel = vec![BitMask::ZERO; n_len];
        for &cur_n in choice {
            sel[cur_n] = all_mask;
        }
        for (i, mv) in moves.iter().enumerate() {
            let lane = i + 1;
            let cur_n = choice[mv.class_idx];
            sel[cur_n].flip_bit(lane);
            sel[mv.alt_node].flip_bit(lane);
        }

        // 2. Worklist-driven bit-sliced active reachability:
        //    `a[root] = ALL`, `a[child] |= a[parent] & sel[parent_node]`.
        let mut class_active = vec![BitMask::ZERO; c_len];
        let mut frontier = vec![BitMask::ZERO; c_len];
        let mut next_frontier = vec![BitMask::ZERO; c_len];
        let mut active_work = Vec::with_capacity(c_len);
        let mut next_work = Vec::with_capacity(c_len);

        class_active[self.root_cid] = all_mask;
        frontier[self.root_cid] = all_mask;
        active_work.push(self.root_cid);

        while !active_work.is_empty() {
            next_work.clear();
            for &cid in &active_work {
                let fmask = frontier[cid];
                frontier[cid] = BitMask::ZERO;
                if fmask.is_zero() {
                    continue;
                }
                for n in self.class_nodes[cid].clone() {
                    let fire = fmask.and(sel[n]);
                    if fire.is_zero() {
                        continue;
                    }
                    for &child in &self.children_buf[self.node_children[n].clone()] {
                        let newly = fire.and_not(class_active[child]);
                        if !newly.is_zero() {
                            class_active[child].or_assign(newly);
                            if next_frontier[child].is_zero() {
                                next_work.push(child);
                            }
                            next_frontier[child].or_assign(newly);
                        }
                    }
                }
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
            std::mem::swap(&mut active_work, &mut next_work);
        }

        // 3. Exact bit-sliced acyclicity (bottom-up peeling across all `W` lanes!).
        //    Only inspect classes active in at least one lane.
        let active_cids: Vec<usize> = (0..c_len)
            .filter(|&cid| !class_active[cid].is_zero())
            .collect();
        let mut acyclic = vec![BitMask::ZERO; c_len];

        // Seed leaves immediately.
        for &cid in &active_cids {
            let ac = class_active[cid];
            for n in self.class_nodes[cid].clone() {
                if self.node_children[n].is_empty() {
                    acyclic[cid].or_assign(ac.and(sel[n]));
                }
            }
        }

        loop {
            let mut changed = false;
            for &cid in &active_cids {
                let need = class_active[cid].and_not(acyclic[cid]);
                if need.is_zero() {
                    continue;
                }
                let mut gained = BitMask::ZERO;
                for n in self.class_nodes[cid].clone() {
                    let mut cand = need.and(sel[n]);
                    if cand.is_zero() {
                        continue;
                    }
                    for &child in &self.children_buf[self.node_children[n].clone()] {
                        cand.and_assign(acyclic[child]);
                        if cand.is_zero() {
                            break;
                        }
                    }
                    gained.or_assign(cand);
                }
                if !gained.is_zero() {
                    acyclic[cid].or_assign(gained);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let valid_mask = acyclic[self.root_cid];

        // 4. Exact Boolean derivatives: `enter = P(s ⊕ δ) & !P(s)`, `leave = P(s) & !P(s ⊕ δ)`.
        let mut class_enter = vec![BitMask::ZERO; c_len];
        let mut class_leave = vec![BitMask::ZERO; c_len];
        for &cid in &active_cids {
            let a = class_active[cid];
            let base = a.broadcast_lane0(all_mask);
            class_enter[cid] = a.and_not(base).and(valid_mask);
            class_leave[cid] = base.and_not(a).and(valid_mask);
        }

        let mut node_enter = vec![BitMask::ZERO; n_len];
        let mut node_leave = vec![BitMask::ZERO; n_len];
        for &cid in &active_cids {
            let a = class_active[cid];
            for n in self.class_nodes[cid].clone() {
                let u = a.and(sel[n]);
                if u.is_zero() {
                    continue;
                }
                let base_u = u.broadcast_lane0(all_mask);
                node_enter[n] = u.and_not(base_u).and(valid_mask);
                node_leave[n] = base_u.and_not(u).and(valid_mask);
            }
        }

        BatchStructuralResult {
            num_moves,
            valid_mask,
            class_active,
            class_enter,
            class_leave,
            node_enter,
            node_leave,
        }
    }

    /// Exact DAG-sharing-aware `LatencyPrior` cost delta for ALL `moves.len()`
    /// candidates simultaneously! Returns `None` for cyclic moves, `Some(delta)`
    /// for acyclic moves.
    #[must_use]
    pub fn eval_batch_latency_prior(
        &self,
        choice: &[usize],
        moves: &[CompactMove],
    ) -> Vec<Option<i32>> {
        let res = self.eval_batch_structural(choice, moves);
        let mut deltas = vec![0i32; moves.len() + 1];

        for n in 0..self.num_nodes() {
            let cost = self.node_op_cost[n];
            if cost == 0 {
                continue;
            }
            let ent = res.node_enter[n];
            if !ent.is_zero() {
                ent.for_each_set_bit(|lane| deltas[lane] += cost);
            }
            let lv = res.node_leave[n];
            if !lv.is_zero() {
                lv.for_each_set_bit(|lane| deltas[lane] -= cost);
            }
        }

        (1..=moves.len())
            .map(|lane| {
                if res.valid_mask.bit(lane) {
                    Some(deltas[lane])
                } else {
                    None
                }
            })
            .collect()
    }

    /// Zero-allocation fast path: evaluate up to `511` candidate moves
    /// simultaneously using reusable `scratch` and parent-worklist acyclicity
    /// peeling, returning `(best_move_idx_in_slice, best_delta)` if any valid
    /// move strictly improves `LatencyPrior` cost.
    pub fn find_best_latency_move_in_batch(
        &self,
        choice: &[usize],
        moves: &[CompactMove],
        scratch: &mut BitSlicedScratch,
    ) -> Option<(usize, i32)> {
        debug_assert!(moves.len() <= MAX_BATCH_MOVES);
        let num_moves = moves.len();
        if num_moves == 0 {
            return None;
        }
        let num_lanes = num_moves + 1;
        let all_mask = BitMask::all_lanes(num_lanes);

        // 1. Set base `sel` bits + flip `2 * num_moves` bits (and restore at end!).
        for &cur_n in choice {
            scratch.sel[cur_n] = all_mask;
        }
        for (i, mv) in moves.iter().enumerate() {
            let lane = i + 1;
            scratch.sel[choice[mv.class_idx]].flip_bit(lane);
            scratch.sel[mv.alt_node].flip_bit(lane);
        }

        // 2. Worklist-driven bit-sliced active reachability.
        scratch.active_cids.clear();
        scratch.active_work.clear();
        scratch.next_work.clear();
        scratch.class_active[self.root_cid] = all_mask;
        scratch.frontier[self.root_cid] = all_mask;
        scratch.active_cids.push(self.root_cid);
        scratch.active_work.push(self.root_cid);

        while !scratch.active_work.is_empty() {
            scratch.next_work.clear();
            for wi in 0..scratch.active_work.len() {
                let cid = scratch.active_work[wi];
                let fmask = scratch.frontier[cid];
                scratch.frontier[cid] = BitMask::ZERO;
                if fmask.is_zero() {
                    continue;
                }
                for n in self.class_nodes[cid].clone() {
                    let fire = fmask.and(scratch.sel[n]);
                    if fire.is_zero() {
                        continue;
                    }
                    for &child in &self.children_buf[self.node_children[n].clone()] {
                        let was_zero = scratch.class_active[child].is_zero();
                        let newly = fire.and_not(scratch.class_active[child]);
                        if !newly.is_zero() {
                            if was_zero {
                                scratch.active_cids.push(child);
                            }
                            scratch.class_active[child].or_assign(newly);
                            if scratch.next_frontier[child].is_zero() {
                                scratch.next_work.push(child);
                            }
                            scratch.next_frontier[child].or_assign(newly);
                        }
                    }
                }
            }
            std::mem::swap(&mut scratch.frontier, &mut scratch.next_frontier);
            std::mem::swap(&mut scratch.active_work, &mut scratch.next_work);
        }

        // 3. Worklist-driven bottom-up bit-sliced acyclicity peeling!
        scratch.active_work.clear();
        for &cid in &scratch.active_cids {
            let ac = scratch.class_active[cid];
            let mut leaf_ok = BitMask::ZERO;
            for n in self.class_nodes[cid].clone() {
                if self.node_children[n].is_empty() {
                    leaf_ok.or_assign(ac.and(scratch.sel[n]));
                }
            }
            if !leaf_ok.is_zero() {
                scratch.acyclic[cid] = leaf_ok;
                for &p in &self.parents_buf[self.class_parents[cid].clone()] {
                    if !scratch.class_active[p].is_zero() && !scratch.in_queue[p] {
                        scratch.in_queue[p] = true;
                        scratch.active_work.push(p);
                    }
                }
            }
        }

        let mut head = 0usize;
        while head < scratch.active_work.len() {
            let cid = scratch.active_work[head];
            head += 1;
            scratch.in_queue[cid] = false;

            let need = scratch.class_active[cid].and_not(scratch.acyclic[cid]);
            if need.is_zero() {
                continue;
            }
            let mut gained = BitMask::ZERO;
            for n in self.class_nodes[cid].clone() {
                let mut cand = need.and(scratch.sel[n]);
                if cand.is_zero() {
                    continue;
                }
                for &child in &self.children_buf[self.node_children[n].clone()] {
                    cand.and_assign(scratch.acyclic[child]);
                    if cand.is_zero() {
                        break;
                    }
                }
                gained.or_assign(cand);
            }
            if !gained.is_zero() {
                scratch.acyclic[cid].or_assign(gained);
                for &p in &self.parents_buf[self.class_parents[cid].clone()] {
                    if !scratch.class_active[p].is_zero() && !scratch.in_queue[p] {
                        scratch.in_queue[p] = true;
                        scratch.active_work.push(p);
                    }
                }
            }
        }

        let valid_mask = scratch.acyclic[self.root_cid];

        // 4. Accumulate exact Boolean-derivative `LatencyPrior` deltas directly!
        for d in &mut scratch.deltas[..num_lanes] {
            *d = 0;
        }
        for &cid in &scratch.active_cids {
            let a = scratch.class_active[cid];
            for n in self.class_nodes[cid].clone() {
                let cost = self.node_op_cost[n];
                if cost == 0 {
                    continue;
                }
                let u = a.and(scratch.sel[n]);
                if u.is_zero() {
                    continue;
                }
                let base_u = u.broadcast_lane0(all_mask);
                let ent = u.and_not(base_u).and(valid_mask);
                if !ent.is_zero() {
                    ent.for_each_set_bit(|lane| scratch.deltas[lane] += cost);
                }
                let lv = base_u.and_not(u).and(valid_mask);
                if !lv.is_zero() {
                    lv.for_each_set_bit(|lane| scratch.deltas[lane] -= cost);
                }
            }
        }

        let mut best: Option<(usize, i32)> = None;
        for i in 0..num_moves {
            let lane = i + 1;
            if valid_mask.bit(lane) {
                let d = scratch.deltas[lane];
                if d < best.map_or(0, |(_, bd)| bd) {
                    best = Some((i, d));
                }
            }
        }

        // 5. Reset ONLY the touched entries in scratch (O(|active_cids| + |choice|))!
        for &cid in &scratch.active_cids {
            scratch.class_active[cid] = BitMask::ZERO;
            scratch.acyclic[cid] = BitMask::ZERO;
        }
        for &cur_n in choice {
            scratch.sel[cur_n] = BitMask::ZERO;
        }
        for mv in moves {
            scratch.sel[mv.alt_node] = BitMask::ZERO;
        }

        best
    }

    /// Lightweight zero-allocation fast path for hybrid extractors:
    /// runs ONE bit-sliced GF(2) pass over up to `511` candidate moves and
    /// returns `valid_mask` (bit `i + 1` is `1` iff `moves[i]` is acyclic!).
    ///
    /// Eliminates scalar `Extraction` cloning and scalar DFS cycle checks on
    /// rejected/cyclic candidates in `run_bitsliced_differentiable_hill_climb`.
    pub fn check_batch_validity(
        &self,
        choice: &[usize],
        moves: &[CompactMove],
        scratch: &mut BitSlicedScratch,
    ) -> BitMask {
        debug_assert!(moves.len() <= MAX_BATCH_MOVES);
        let num_moves = moves.len();
        if num_moves == 0 {
            return BitMask::all_lanes(1);
        }
        let num_lanes = num_moves + 1;
        let all_mask = BitMask::all_lanes(num_lanes);

        for &cur_n in choice {
            scratch.sel[cur_n] = all_mask;
        }
        for (i, mv) in moves.iter().enumerate() {
            let lane = i + 1;
            scratch.sel[choice[mv.class_idx]].flip_bit(lane);
            scratch.sel[mv.alt_node].flip_bit(lane);
        }

        // Reachability worklist.
        scratch.active_cids.clear();
        scratch.active_work.clear();
        scratch.next_work.clear();
        scratch.class_active[self.root_cid] = all_mask;
        scratch.frontier[self.root_cid] = all_mask;
        scratch.active_cids.push(self.root_cid);
        scratch.active_work.push(self.root_cid);

        while !scratch.active_work.is_empty() {
            scratch.next_work.clear();
            for wi in 0..scratch.active_work.len() {
                let cid = scratch.active_work[wi];
                let fmask = scratch.frontier[cid];
                scratch.frontier[cid] = BitMask::ZERO;
                if fmask.is_zero() {
                    continue;
                }
                for n in self.class_nodes[cid].clone() {
                    let fire = fmask.and(scratch.sel[n]);
                    if fire.is_zero() {
                        continue;
                    }
                    for &child in &self.children_buf[self.node_children[n].clone()] {
                        let was_zero = scratch.class_active[child].is_zero();
                        let newly = fire.and_not(scratch.class_active[child]);
                        if !newly.is_zero() {
                            if was_zero {
                                scratch.active_cids.push(child);
                            }
                            scratch.class_active[child].or_assign(newly);
                            if scratch.next_frontier[child].is_zero() {
                                scratch.next_work.push(child);
                            }
                            scratch.next_frontier[child].or_assign(newly);
                        }
                    }
                }
            }
            std::mem::swap(&mut scratch.frontier, &mut scratch.next_frontier);
            std::mem::swap(&mut scratch.active_work, &mut scratch.next_work);
        }

        // Bottom-up parent-worklist acyclicity peeling.
        scratch.active_work.clear();
        for &cid in &scratch.active_cids {
            let ac = scratch.class_active[cid];
            let mut leaf_ok = BitMask::ZERO;
            for n in self.class_nodes[cid].clone() {
                if self.node_children[n].is_empty() {
                    leaf_ok.or_assign(ac.and(scratch.sel[n]));
                }
            }
            if !leaf_ok.is_zero() {
                scratch.acyclic[cid] = leaf_ok;
                for &p in &self.parents_buf[self.class_parents[cid].clone()] {
                    if !scratch.class_active[p].is_zero() && !scratch.in_queue[p] {
                        scratch.in_queue[p] = true;
                        scratch.active_work.push(p);
                    }
                }
            }
        }

        let mut head = 0usize;
        while head < scratch.active_work.len() {
            let cid = scratch.active_work[head];
            head += 1;
            scratch.in_queue[cid] = false;

            let need = scratch.class_active[cid].and_not(scratch.acyclic[cid]);
            if need.is_zero() {
                continue;
            }
            let mut gained = BitMask::ZERO;
            for n in self.class_nodes[cid].clone() {
                let mut cand = need.and(scratch.sel[n]);
                if cand.is_zero() {
                    continue;
                }
                for &child in &self.children_buf[self.node_children[n].clone()] {
                    cand.and_assign(scratch.acyclic[child]);
                    if cand.is_zero() {
                        break;
                    }
                }
                gained.or_assign(cand);
            }
            if !gained.is_zero() {
                scratch.acyclic[cid].or_assign(gained);
                for &p in &self.parents_buf[self.class_parents[cid].clone()] {
                    if !scratch.class_active[p].is_zero() && !scratch.in_queue[p] {
                        scratch.in_queue[p] = true;
                        scratch.active_work.push(p);
                    }
                }
            }
        }

        let valid_mask = scratch.acyclic[self.root_cid];

        for &cid in &scratch.active_cids {
            scratch.class_active[cid] = BitMask::ZERO;
            scratch.acyclic[cid] = BitMask::ZERO;
        }
        for &cur_n in choice {
            scratch.sel[cur_n] = BitMask::ZERO;
        }
        for mv in moves {
            scratch.sel[mv.alt_node] = BitMask::ZERO;
        }

        valid_mask
    }

    /// **512-lane compound-move structural engine** powering both:
    /// - Experiment 8A (exhaustive `2^9 = 512` subsets via [`truth_table_masks`]),
    /// - Experiment 8B (quadratic `1 + 31 + 465 = 497` singletons + pairs via [`quadratic_masks`]),
    /// - Arbitrary compound-move validation batches (up to 511 compound subsets at once).
    ///
    /// Populates `scratch.active_cids`, `scratch.class_active`, `scratch.class_enter`,
    /// and `scratch.class_leave`, and returns `valid_mask: BitMask`.
    /// Caller must call `scratch.clear_compound(choice, moves)` when done reading.
    pub fn eval_compound_batch_512(
        &self,
        batch: &CompoundBatch<'_>,
        scratch: &mut BitSlicedScratch,
    ) -> BitMask {
        let CompoundBatch {
            choice,
            moves,
            lanes,
        } = *batch;
        let SubsetLanes {
            count: num_lanes,
            ref masks,
        } = *lanes;
        debug_assert_eq!(moves.len(), masks.len());
        debug_assert!((1..=MAX_LANES).contains(&num_lanes));
        let all_mask = BitMask::all_lanes(num_lanes);

        // 1. Encode ALL `num_lanes` compound subsets in `2 * moves.len()` bitwise ops!
        for &cur_n in choice {
            scratch.sel[cur_n] = all_mask;
        }
        for (mv, &lmask) in moves.iter().zip(masks) {
            let cur_n = choice[mv.class_idx];
            scratch.sel[cur_n] = scratch.sel[cur_n].and_not(lmask);
            scratch.sel[mv.alt_node].or_assign(lmask);
        }

        // 2. Worklist-driven 512-lane bit-sliced active reachability.
        scratch.active_cids.clear();
        scratch.active_work.clear();
        scratch.next_work.clear();
        scratch.class_active[self.root_cid] = all_mask;
        scratch.frontier[self.root_cid] = all_mask;
        scratch.active_cids.push(self.root_cid);
        scratch.active_work.push(self.root_cid);

        while !scratch.active_work.is_empty() {
            scratch.next_work.clear();
            for wi in 0..scratch.active_work.len() {
                let cid = scratch.active_work[wi];
                let fmask = scratch.frontier[cid];
                scratch.frontier[cid] = BitMask::ZERO;
                if fmask.is_zero() {
                    continue;
                }
                for n in self.class_nodes[cid].clone() {
                    let fire = fmask.and(scratch.sel[n]);
                    if fire.is_zero() {
                        continue;
                    }
                    for &child in &self.children_buf[self.node_children[n].clone()] {
                        let was_zero = scratch.class_active[child].is_zero();
                        let newly = fire.and_not(scratch.class_active[child]);
                        if !newly.is_zero() {
                            if was_zero {
                                scratch.active_cids.push(child);
                            }
                            scratch.class_active[child].or_assign(newly);
                            if scratch.next_frontier[child].is_zero() {
                                scratch.next_work.push(child);
                            }
                            scratch.next_frontier[child].or_assign(newly);
                        }
                    }
                }
            }
            std::mem::swap(&mut scratch.frontier, &mut scratch.next_frontier);
            std::mem::swap(&mut scratch.active_work, &mut scratch.next_work);
        }

        // 3. Worklist-driven 512-lane bottom-up acyclicity peeling.
        scratch.active_work.clear();
        for &cid in &scratch.active_cids {
            let ac = scratch.class_active[cid];
            let mut leaf_ok = BitMask::ZERO;
            for n in self.class_nodes[cid].clone() {
                if self.node_children[n].is_empty() {
                    leaf_ok.or_assign(ac.and(scratch.sel[n]));
                }
            }
            if !leaf_ok.is_zero() {
                scratch.acyclic[cid] = leaf_ok;
                for &p in &self.parents_buf[self.class_parents[cid].clone()] {
                    if !scratch.class_active[p].is_zero() && !scratch.in_queue[p] {
                        scratch.in_queue[p] = true;
                        scratch.active_work.push(p);
                    }
                }
            }
        }

        let mut head = 0usize;
        while head < scratch.active_work.len() {
            let cid = scratch.active_work[head];
            head += 1;
            scratch.in_queue[cid] = false;

            let need = scratch.class_active[cid].and_not(scratch.acyclic[cid]);
            if need.is_zero() {
                continue;
            }
            let mut gained = BitMask::ZERO;
            for n in self.class_nodes[cid].clone() {
                let mut cand = need.and(scratch.sel[n]);
                if cand.is_zero() {
                    continue;
                }
                for &child in &self.children_buf[self.node_children[n].clone()] {
                    cand.and_assign(scratch.acyclic[child]);
                    if cand.is_zero() {
                        break;
                    }
                }
                gained.or_assign(cand);
            }
            if !gained.is_zero() {
                scratch.acyclic[cid].or_assign(gained);
                for &p in &self.parents_buf[self.class_parents[cid].clone()] {
                    if !scratch.class_active[p].is_zero() && !scratch.in_queue[p] {
                        scratch.in_queue[p] = true;
                        scratch.active_work.push(p);
                    }
                }
            }
        }

        let valid_mask = scratch.acyclic[self.root_cid];

        // 4. Exact Boolean derivatives (`enter`, `leave`) across all 512 lanes!
        for &cid in &scratch.active_cids {
            let a = scratch.class_active[cid];
            let base = a.broadcast_lane0(all_mask);
            scratch.class_enter[cid] = a.and_not(base).and(valid_mask);
            scratch.class_leave[cid] = base.and_not(a).and(valid_mask);
        }

        valid_mask
    }

    /// Single-register (`u64`) packed bit-sliced structural pass for up to **63**
    /// candidate moves simultaneously!
    ///
    /// Populates `scratch.active_cids`, `scratch.class_active`, `scratch.class_enter`,
    /// and `scratch.class_leave` (leaving them live for the caller to read directly
    /// with ZERO `Extraction` cloning!), and returns `valid_mask: u64`.
    /// Caller must call `scratch.clear_touched(choice, moves)` when done reading.
    pub fn eval_batch_structural_u64(
        &self,
        choice: &[usize],
        moves: &[CompactMove],
        scratch: &mut BitSlicedScratch64,
    ) -> u64 {
        debug_assert!(moves.len() <= 63);
        let num_moves = moves.len();
        if num_moves == 0 {
            return 1u64;
        }
        let num_lanes = num_moves + 1;
        let all_mask: u64 = if num_lanes >= 64 {
            u64::MAX
        } else {
            (1u64 << num_lanes) - 1
        };

        // 1. Pack selection bits `s ⊕ δ` into single `u64` registers!
        for &cur_n in choice {
            scratch.sel[cur_n] = all_mask;
        }
        for (i, mv) in moves.iter().enumerate() {
            let bit = 1u64 << (i + 1);
            scratch.sel[choice[mv.class_idx]] ^= bit;
            scratch.sel[mv.alt_node] ^= bit;
        }

        // 2. Worklist-driven single-instruction `u64` reachability.
        scratch.active_cids.clear();
        scratch.active_work.clear();
        scratch.next_work.clear();
        scratch.class_active[self.root_cid] = all_mask;
        scratch.frontier[self.root_cid] = all_mask;
        scratch.active_cids.push(self.root_cid);
        scratch.active_work.push(self.root_cid);

        while !scratch.active_work.is_empty() {
            scratch.next_work.clear();
            for wi in 0..scratch.active_work.len() {
                let cid = scratch.active_work[wi];
                let fmask = scratch.frontier[cid];
                scratch.frontier[cid] = 0;
                if fmask == 0 {
                    continue;
                }
                for n in self.class_nodes[cid].clone() {
                    let fire = fmask & scratch.sel[n];
                    if fire == 0 {
                        continue;
                    }
                    for &child in &self.children_buf[self.node_children[n].clone()] {
                        let prev = scratch.class_active[child];
                        let newly = fire & !prev;
                        if newly != 0 {
                            if prev == 0 {
                                scratch.active_cids.push(child);
                            }
                            scratch.class_active[child] = prev | newly;
                            if scratch.next_frontier[child] == 0 {
                                scratch.next_work.push(child);
                            }
                            scratch.next_frontier[child] |= newly;
                        }
                    }
                }
            }
            std::mem::swap(&mut scratch.frontier, &mut scratch.next_frontier);
            std::mem::swap(&mut scratch.active_work, &mut scratch.next_work);
        }

        // 3. Worklist-driven single-instruction `u64` acyclicity peeling!
        scratch.active_work.clear();
        for &cid in &scratch.active_cids {
            let ac = scratch.class_active[cid];
            let mut leaf_ok = 0u64;
            for n in self.class_nodes[cid].clone() {
                if self.node_children[n].is_empty() {
                    leaf_ok |= ac & scratch.sel[n];
                }
            }
            if leaf_ok != 0 {
                scratch.acyclic[cid] = leaf_ok;
                for &p in &self.parents_buf[self.class_parents[cid].clone()] {
                    if scratch.class_active[p] != 0 && !scratch.in_queue[p] {
                        scratch.in_queue[p] = true;
                        scratch.active_work.push(p);
                    }
                }
            }
        }

        let mut head = 0usize;
        while head < scratch.active_work.len() {
            let cid = scratch.active_work[head];
            head += 1;
            scratch.in_queue[cid] = false;

            let need = scratch.class_active[cid] & !scratch.acyclic[cid];
            if need == 0 {
                continue;
            }
            let mut gained = 0u64;
            for n in self.class_nodes[cid].clone() {
                let mut cand = need & scratch.sel[n];
                if cand == 0 {
                    continue;
                }
                for &child in &self.children_buf[self.node_children[n].clone()] {
                    cand &= scratch.acyclic[child];
                    if cand == 0 {
                        break;
                    }
                }
                gained |= cand;
            }
            if gained != 0 {
                scratch.acyclic[cid] |= gained;
                for &p in &self.parents_buf[self.class_parents[cid].clone()] {
                    if scratch.class_active[p] != 0 && !scratch.in_queue[p] {
                        scratch.in_queue[p] = true;
                        scratch.active_work.push(p);
                    }
                }
            }
        }

        let valid_mask = scratch.acyclic[self.root_cid];

        // 4. Exact Boolean derivatives (`enter`, `leave`) in 2 instructions per active class!
        for &cid in &scratch.active_cids {
            let a = scratch.class_active[cid];
            let base = if (a & 1) != 0 { all_mask } else { 0u64 };
            scratch.class_enter[cid] = (a & !base) & valid_mask;
            scratch.class_leave[cid] = (base & !a) & valid_mask;
        }

        valid_mask
    }

    /// Current exact DAG `LatencyPrior` cost of `choice`.
    #[must_use]
    pub fn latency_prior_cost(&self, choice: &[usize]) -> i32 {
        let (active, _) = self.active_and_legal_moves(choice);
        let mut total = 0i32;
        for (cid, &is_act) in active.iter().enumerate() {
            if is_act {
                total += self.node_op_cost[choice[cid]];
            }
        }
        total
    }
}

/// Full steepest-descent DAG hill climber powered by the **bit-sliced Boolean
/// extraction engine**! Evaluates up to **511 legal moves in parallel** per
/// bit-sliced pass with exact cycle checking, exact DAG sharing accounting,
/// and zero heap allocations in the inner loop.
#[must_use]
pub fn run_bitsliced_latency_hill_climb<'g>(
    egraph: &'g EGraph,
    root: EClassId,
    prior: &CostModel,
    max_steps: usize,
) -> (Extraction<'g>, i32, usize) {
    let mut ex = Extraction::bootstrap(egraph, root);
    let bs = BitSlicedEGraph::from_egraph(egraph, root, prior);
    let mut choice = bs.selection_from_extraction(&ex);
    let mut scratch = BitSlicedScratch::new(bs.num_classes(), bs.num_nodes());
    let mut steps = 0usize;

    for _ in 0..max_steps {
        let (_, moves) = bs.active_and_legal_moves(&choice);
        if moves.is_empty() {
            break;
        }
        let mut best_delta = 0i32;
        let mut best_mv: Option<CompactMove> = None;

        for chunk in moves.chunks(MAX_BATCH_MOVES) {
            if let Some((idx, d)) = bs.find_best_latency_move_in_batch(&choice, chunk, &mut scratch)
                && d < best_delta
            {
                best_delta = d;
                best_mv = Some(chunk[idx]);
            }
        }

        let Some(mv) = best_mv else {
            break;
        };
        choice[mv.class_idx] = mv.alt_node;
        if let Some(next_ex) = ex.try_swap(mv.orig_class, mv.alt_local_idx) {
            ex = next_ex;
            steps += 1;
        } else {
            break;
        }
    }

    let final_cost = bs.latency_prior_cost(&choice);
    (ex, final_cost, steps)
}

// ============================================================================
// Self-Hosted Compiler Kernel: Bit-Sliced GF(2) Reachability + Boolean
// Derivatives compiled by PixelFlow's own JIT (`Bits` + `WordParam` + `Manifold`)
// ============================================================================

/// Number of `u32` words per lattice row in the PixelFlow-JIT-compiled
/// bit-sliced reachability kernel (`16 × 32 = 512` parallel extractions!).
pub const JIT_WORDS: usize = 16;

/// A self-hosted PixelFlow [`Manifold`] that executes 512-lane bit-sliced GF(2)
/// e-graph reachability and exact Boolean derivatives (`enter` / `leave`) as
/// native PixelFlow JIT-compiled SIMD machine code (`NEON` / `AVX2` / `AVX-512`),
/// with `WordValues` rebound in place per step (zero recompilation).
pub struct CompiledBitSlicedReachability {
    num_classes: usize,
    num_nodes: usize,
    root_cid: usize,
    active_param: WordParam,
    sel_param: WordParam,
    base_param: WordParam,
    valid_param: WordParam,
    step_manifold: Manifold,
    enter_manifold: Manifold,
    leave_manifold: Manifold,
}

impl CompiledBitSlicedReachability {
    /// Compile the e-graph's reverse-edge reachability circuit and Boolean
    /// derivative kernels once through PixelFlow's JIT.
    #[must_use]
    pub fn compile(bs: &BitSlicedEGraph) -> Self {
        let c_len = bs.num_classes();
        let n_len = bs.num_nodes();

        // Collect all incoming `(parent_class, parent_node)` edges for each class.
        let mut incoming: Vec<Vec<(u32, u32)>> = vec![Vec::new(); c_len];
        for n in 0..n_len {
            let pc = bs.node_class[n] as u32;
            for &child in &bs.children_buf[bs.node_children[n].clone()] {
                incoming[child].push((pc, n as u32));
            }
        }
        let max_in = incoming.iter().map(Vec::len).max().unwrap_or(0).max(1);

        // Sentinel row `n_len` in `sel_param` is always `0` so padded slots contribute `0`.
        let mut pclass_words = vec![0u32; max_in * c_len];
        let mut pnode_words = vec![n_len as u32; max_in * c_len];
        for (cid, edges) in incoming.iter().enumerate() {
            for (k, &(pc, pn)) in edges.iter().enumerate() {
                pclass_words[cid * max_in + k] = pc;
                pnode_words[cid * max_in + k] = pn;
            }
        }

        let pclass_param = WordParam::new([max_in as u32, c_len as u32]);
        let pnode_param = WordParam::new([max_in as u32, c_len as u32]);
        let active_param = WordParam::new([JIT_WORDS as u32, c_len as u32]);
        let sel_param = WordParam::new([JIT_WORDS as u32, (n_len + 1) as u32]);
        let base_param = WordParam::new([JIT_WORDS as u32, c_len as u32]);
        let valid_param = WordParam::new([JIT_WORDS as u32, 1]);

        let col = Kernel::x().floor();
        let row = Kernel::y().floor();

        // Step kernel: `active'(x, c) = active(x, c) | OR_{k} (active(x, pc_k) & sel(x, pn_k))`
        let propagated = Bits::or_over(0..max_in as u32, |k| {
            let pc = pclass_param.at(k, &row).int().to_real();
            let pn = pnode_param.at(k, &row).int().to_real();
            active_param.at(&col, &pc).and(&sel_param.at(&col, &pn))
        });
        let step_expr = active_param.at(&col, &row).or(&propagated).into_kernel();
        let step_kernel =
            pclass_param.capture(pnode_param.capture(step_expr, &pnode_words), &pclass_words);
        let step_manifold = Manifold::compile(&step_kernel, [JIT_WORDS as u32, c_len as u32]);

        // Boolean derivative kernels:
        //   `enter = cur & !base & valid`
        //   `leave = base & !cur & valid`
        let cur = active_param.at(&col, &row);
        let base = base_param.at(&col, &row);
        let valid = valid_param.at(&col, &Kernel::constant(0.0));
        let all_ones = Bits::constant(u32::MAX);

        let enter_expr = cur.and(&base.xor(&all_ones)).and(&valid).into_kernel();
        let leave_expr = base.and(&cur.xor(&all_ones)).and(&valid).into_kernel();
        let enter_manifold = Manifold::compile(&enter_expr, [JIT_WORDS as u32, c_len as u32]);
        let leave_manifold = Manifold::compile(&leave_expr, [JIT_WORDS as u32, c_len as u32]);

        Self {
            num_classes: c_len,
            num_nodes: n_len,
            root_cid: bs.root_cid,
            active_param,
            sel_param,
            base_param,
            valid_param,
            step_manifold,
            enter_manifold,
            leave_manifold,
        }
    }

    /// Run bit-sliced reachability to fixed point on PixelFlow's JIT, then
    /// compute exact Boolean derivatives (`enter`, `leave`) given `valid_mask`.
    ///
    /// Returns `(class_active, class_enter, class_leave)` as `[BitMask; C]`.
    #[must_use]
    pub fn run_reachability_and_derivatives(
        &self,
        choice: &[usize],
        moves: &[CompactMove],
        valid_mask: BitMask,
    ) -> (Vec<BitMask>, Vec<BitMask>, Vec<BitMask>) {
        let num_lanes = moves.len() + 1;
        let all_mask = BitMask::all_lanes(num_lanes);

        // Pack `sel` into `[JIT_WORDS * (num_nodes + 1)]` `u32` words (row `num_nodes` = 0).
        let mut sel_masks = vec![BitMask::ZERO; self.num_nodes + 1];
        for &cur_n in choice {
            sel_masks[cur_n] = all_mask;
        }
        for (i, mv) in moves.iter().enumerate() {
            let lane = i + 1;
            sel_masks[choice[mv.class_idx]].flip_bit(lane);
            sel_masks[mv.alt_node].flip_bit(lane);
        }
        let sel_u32 = pack_masks_u32(&sel_masks);
        let sel_vals = WordValues::new(&sel_u32);

        // Initialize `active[root] = all_mask`, all other classes = 0.
        let mut act_u32 = vec![0u32; self.num_classes * JIT_WORDS];
        write_mask_u32(
            &mut act_u32[self.root_cid * JIT_WORDS..(self.root_cid + 1) * JIT_WORDS],
            all_mask,
        );
        let mut act_vals = WordValues::new(&act_u32);
        let mut next_u32 = vec![0u32; self.num_classes * JIT_WORDS];

        // Iterate the PixelFlow-JIT-compiled step manifold until fixed point!
        let region = PlaneRegion::rows(JIT_WORDS, 0, self.num_classes);
        loop {
            {
                let bound = self.step_manifold.with_inputs(&[
                    self.active_param.snapshot(&act_vals),
                    self.sel_param.snapshot(&sel_vals),
                ]);
                bound.collapse_int_rows(region, &mut next_u32, JIT_WORDS);
            }
            if next_u32 == act_u32 {
                break;
            }
            for (idx, &w) in next_u32.iter().enumerate() {
                if w != act_u32[idx] {
                    act_u32[idx] = w;
                    act_vals.set(idx, w);
                }
            }
        }

        // Build `base` (broadcast of lane 0) and `valid` tables, then invoke
        // the PixelFlow-JIT-compiled `enter` and `leave` derivative manifolds!
        let class_active = unpack_masks_u32(&act_u32, self.num_classes);
        let base_masks: Vec<BitMask> = class_active
            .iter()
            .map(|m| m.broadcast_lane0(all_mask))
            .collect();
        let base_vals = WordValues::new(&pack_masks_u32(&base_masks));
        let mut valid_u32 = [0u32; JIT_WORDS];
        write_mask_u32(&mut valid_u32, valid_mask);
        let valid_vals = WordValues::new(&valid_u32);

        let mut enter_u32 = vec![0u32; self.num_classes * JIT_WORDS];
        let mut leave_u32 = vec![0u32; self.num_classes * JIT_WORDS];
        {
            let inputs = [
                self.active_param.snapshot(&act_vals),
                self.base_param.snapshot(&base_vals),
                self.valid_param.snapshot(&valid_vals),
            ];
            self.enter_manifold.with_inputs(&inputs).collapse_int_rows(
                region,
                &mut enter_u32,
                JIT_WORDS,
            );
            self.leave_manifold.with_inputs(&inputs).collapse_int_rows(
                region,
                &mut leave_u32,
                JIT_WORDS,
            );
        }

        let class_enter = unpack_masks_u32(&enter_u32, self.num_classes);
        let class_leave = unpack_masks_u32(&leave_u32, self.num_classes);
        (class_active, class_enter, class_leave)
    }
}

#[inline]
fn write_mask_u32(dst: &mut [u32], m: BitMask) {
    for i in 0..MASK_WORDS {
        dst[2 * i] = m.0[i] as u32;
        dst[2 * i + 1] = (m.0[i] >> 32) as u32;
    }
}

fn pack_masks_u32(masks: &[BitMask]) -> Vec<u32> {
    let mut out = vec![0u32; masks.len() * JIT_WORDS];
    for (r, &m) in masks.iter().enumerate() {
        write_mask_u32(&mut out[r * JIT_WORDS..(r + 1) * JIT_WORDS], m);
    }
    out
}

fn unpack_masks_u32(src: &[u32], rows: usize) -> Vec<BitMask> {
    let mut out = vec![BitMask::ZERO; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let base = r * JIT_WORDS;
        let mut w = [0u64; MASK_WORDS];
        for i in 0..MASK_WORDS {
            let lo = u64::from(src[base + 2 * i]);
            let hi = u64::from(src[base + 2 * i + 1]);
            w[i] = lo | (hi << 32);
        }
        *slot = BitMask(w);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph_search::{
        EGraphPosition, IncrementalEvaluator, LatencyPriorIncremental, Move,
    };
    use pixelflow_ir::{ExprArena, LatticeShape, OpKind};
    use pixelflow_search::egraph::native::{Optimizer, Vocabulary, insert};

    fn rich_saturated_egraph() -> (EGraph, EClassId) {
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
        let yy = a.push_binary(OpKind::Mul, y, y);
        let r2 = a.push_binary(OpKind::Add, xx, yy);
        let zero = a.push_const(0.0);
        let r2_plus_0 = a.push_binary(OpKind::Add, r2, zero);
        let root = a.push_binary(OpKind::Add, sum, r2_plus_0);

        let mut opt = Optimizer::production().for_lattice(LatticeShape::new([64, 64]));
        let mut eg = opt.egraph();
        let rc = insert(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, rc);
        (eg.into_graph(), rc)
    }

    #[test]
    fn bitsliced_engine_matches_scalar_cycle_reachability_and_cost_exactly() {
        let (egraph, root) = rich_saturated_egraph();
        let prior = CostModel::latency_prior();
        let pos = EGraphPosition::bootstrap(&egraph, root);
        let lp = LatencyPriorIncremental {
            prior: prior.clone(),
        };
        let lp_state = lp.init(&pos);

        let bs = BitSlicedEGraph::from_egraph(&egraph, root, &prior);
        let choice = bs.selection_from_extraction(&pos.extraction);
        let (_, moves) = bs.active_and_legal_moves(&choice);
        assert!(!moves.is_empty());

        let mut checked_valid = 0usize;
        let mut checked_cyclic = 0usize;

        for chunk in moves.chunks(MAX_BATCH_MOVES) {
            let res = bs.eval_batch_structural(&choice, chunk);
            let deltas = bs.eval_batch_latency_prior(&choice, chunk);

            for (i, &mv) in chunk.iter().enumerate() {
                let lane = i + 1;
                let scalar_mv = Move {
                    class: mv.orig_class,
                    alt_idx: mv.alt_local_idx,
                };
                let scalar_delta = lp.delta(&pos, &lp_state, scalar_mv);
                let bs_valid = res.valid_mask.bit(lane);

                assert_eq!(
                    bs_valid,
                    scalar_delta.is_some(),
                    "cycle-check mismatch for {mv:?}: bitsliced={bs_valid}, scalar={}",
                    scalar_delta.is_some()
                );

                if let Some(sd) = scalar_delta {
                    checked_valid += 1;
                    let bd = deltas[i].expect("valid lane must have delta") as f64;
                    assert!(
                        (bd - sd).abs() < 1e-6,
                        "LatencyPrior delta mismatch for {mv:?}: bitsliced={bd}, scalar={sd}"
                    );

                    // Verify exact entering/leaving class sets against scalar `active_classes()`!
                    let next_pos = pos.try_apply(scalar_mv).unwrap();
                    for (cid, &orig_c) in bs.orig_class.iter().enumerate() {
                        let was_active = pos.active_slot[orig_c.index()] != usize::MAX;
                        let now_active = next_pos.active_slot[orig_c.index()] != usize::MAX;
                        assert_eq!(res.class_active[cid].bit(lane), now_active);
                        assert_eq!(res.class_enter[cid].bit(lane), now_active && !was_active);
                        assert_eq!(res.class_leave[cid].bit(lane), was_active && !now_active);
                    }
                } else {
                    checked_cyclic += 1;
                    assert!(deltas[i].is_none());
                }
            }
        }

        assert!(checked_valid > 0, "expected acyclic moves");
        assert!(
            checked_cyclic > 0,
            "expected cyclic moves in saturated e-graph"
        );

        // Verify steepest-descent bit-sliced hill climber strictly improves cost!
        let init_cost = bs.latency_prior_cost(&choice);
        let (final_ex, final_cost, steps) =
            run_bitsliced_latency_hill_climb(&egraph, root, &prior, 32);
        assert!(final_cost <= init_cost);
        assert!(steps > 0);
        let (out_a, _) = final_ex.to_arena();
        assert!(!out_a.is_empty());
    }

    #[test]
    fn pixelflow_jit_compiled_bitsliced_reachability_and_derivatives_match_exact() {
        let (egraph, root) = rich_saturated_egraph();
        let prior = CostModel::latency_prior();
        let pos = EGraphPosition::bootstrap(&egraph, root);
        let bs = BitSlicedEGraph::from_egraph(&egraph, root, &prior);
        let choice = bs.selection_from_extraction(&pos.extraction);
        let (_, moves) = bs.active_and_legal_moves(&choice);
        let batch = &moves[..moves.len().min(MAX_BATCH_MOVES)];
        assert!(!batch.is_empty());

        // Reference: Rust bit-sliced structural engine.
        let ref_res = bs.eval_batch_structural(&choice, batch);

        // Self-hosted: PixelFlow JIT-compiled `Manifold` over `Bits` + `WordParam`!
        let compiled = CompiledBitSlicedReachability::compile(&bs);
        let (jit_active, jit_enter, jit_leave) =
            compiled.run_reachability_and_derivatives(&choice, batch, ref_res.valid_mask);

        assert_eq!(
            jit_active, ref_res.class_active,
            "JIT reachability mismatch"
        );
        assert_eq!(
            jit_enter, ref_res.class_enter,
            "JIT enter derivative mismatch"
        );
        assert_eq!(
            jit_leave, ref_res.class_leave,
            "JIT leave derivative mismatch"
        );
    }
}
