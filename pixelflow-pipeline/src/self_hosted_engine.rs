//! Zero-recompile, self-hosted PixelFlow compiler engine.
//!
//! Compiles PixelFlow's own e-graph extraction primitives **once** at startup
//! (Stage 0 bootstrap) onto PixelFlow's JIT (`NEON` / `AVX2` / `AVX-512`) with
//! fixed bucket capacity and **all** topology and state tables bound at runtime
//! via [`WordParam::snapshot`] / [`DiscreteParam::snapshot`]. Switching between
//! distinct e-graphs requires **zero recompilation** and **zero per-step heap
//! allocations**.
//!
//! Two self-hosted components live here:
//!
//! 1. [`SelfHostedStructuralEngine`] — self-hosts all three 512-lane (`JIT_WORDS = 16`)
//!    GF(2) structural passes on PixelFlow's JIT:
//!    - Reachability step: `active' = active | OR_k (active[pc_k] & sel[pn_k])`
//!    - Acyclicity peeling step: `acyclic' = acyclic | (active & OR_j (sel[cn_j] & AND_a acyclic[ch_{a, cn_j}]))`
//!    - Exact Boolean derivatives: `enter = cur & !base & valid`, `leave = base & !cur & valid`
//! 2. [`SelfHostedMoveScreener`] — self-hosts batched `EMBED_DIM` dot-product
//!    move screening `ΔT̂_m = Σ_d g[m, d] * (h_alt[m, d] - h_cur[m, d])` across
//!    `M` candidate moves in parallel (SIMD-vectorized along the move axis).

use std::sync::Arc;

use pixelflow_core::{Bits, DiscreteParam, Kernel, Manifold, PlaneRegion, WordParam, WordValues};

use crate::bitsliced_extract::{
    BitMask, BitSlicedEGraph, CompactMove, JIT_WORDS, MASK_WORDS, MAX_BATCH_MOVES,
};
use crate::egraph_search::{CircuitEGraphState, EGraphCostGrads, EGraphPosition, Move};
use crate::factor_pgo::EMBED_DIM;

/// Fixed bucket capacity for a [`SelfHostedStructuralEngine`].
///
/// Any [`BitSlicedEGraph`] whose dimensions fit within this capacity can be
/// loaded and evaluated with **zero recompilation**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineCapacity {
    /// Maximum number of compact e-classes (`C <= max_classes`).
    pub max_classes: usize,
    /// Maximum number of global e-nodes (`N <= max_nodes`).
    pub max_nodes: usize,
    /// Maximum incoming `(parent_class, parent_node)` edges per class.
    pub max_in_deg: usize,
    /// Maximum e-nodes belonging to a single e-class.
    pub max_class_nodes: usize,
    /// Maximum child arity of any e-node (e.g., 3 for `MulAdd`, 4 for `Select`).
    pub max_arity: usize,
}

impl EngineCapacity {
    /// Compute a bucket capacity large enough to fit all provided e-graphs,
    /// with every dimension clamped to at least `1`.
    #[must_use]
    pub fn for_egraphs(egraphs: &[&BitSlicedEGraph]) -> Self {
        let mut max_classes = 1usize;
        let mut max_nodes = 1usize;
        let mut max_in_deg = 1usize;
        let mut max_class_nodes = 1usize;
        let mut max_arity = 1usize;

        for bs in egraphs {
            let c_len = bs.num_classes();
            let n_len = bs.num_nodes();
            max_classes = max_classes.max(c_len);
            max_nodes = max_nodes.max(n_len);

            let mut in_deg = vec![0usize; c_len];
            for n in 0..n_len {
                let kids = &bs.children_buf[bs.node_children[n].clone()];
                max_arity = max_arity.max(kids.len());
                for &child in kids {
                    in_deg[child] += 1;
                }
            }
            if let Some(&d) = in_deg.iter().max() {
                max_in_deg = max_in_deg.max(d);
            }
            for range in &bs.class_nodes {
                max_class_nodes = max_class_nodes.max(range.len());
            }
        }

        Self {
            max_classes,
            max_nodes,
            max_in_deg,
            max_class_nodes,
            max_arity,
        }
    }

    /// Returns `true` iff `bs` fits within this bucket capacity.
    #[must_use]
    pub fn fits(&self, bs: &BitSlicedEGraph) -> bool {
        let req = Self::for_egraphs(&[bs]);
        req.max_classes <= self.max_classes
            && req.max_nodes <= self.max_nodes
            && req.max_in_deg <= self.max_in_deg
            && req.max_class_nodes <= self.max_class_nodes
            && req.max_arity <= self.max_arity
    }
}

/// Output of [`SelfHostedStructuralEngine::eval_batch_structural`].
pub struct SelfHostedStructuralResult {
    /// Number of candidate moves in lanes `1..=num_moves`.
    pub num_moves: usize,
    /// Bit `w` is `1` iff extraction `w` is acyclic (valid).
    pub valid_mask: BitMask,
    /// Per-compact-class active reachability bitmask across lanes `0..=num_moves`.
    pub class_active: Vec<BitMask>,
    /// Per-compact-class entering bitmask `cur & !base & valid`.
    pub class_enter: Vec<BitMask>,
    /// Per-compact-class leaving bitmask `base & !cur & valid`.
    pub class_leave: Vec<BitMask>,
    /// Number of JIT reachability fixed-point iterations executed.
    pub reach_iters: usize,
    /// Number of JIT acyclicity peeling fixed-point iterations executed.
    pub acyclic_iters: usize,
}

/// Zero-recompile, self-hosted 512-lane GF(2) e-graph structural engine.
///
/// Compiles four resident PixelFlow [`Manifold`]s **once** at construction
/// (`reach_manifold`, `acyclic_manifold`, `enter_manifold`, `leave_manifold`).
/// All topology tables (`pclass`, `pnode`, `class_node`, `node_child`) and
/// state tables (`active`, `acyclic`, `sel`, `base`, `valid`) are bound at
/// runtime via [`WordParam::snapshot`].
pub struct SelfHostedStructuralEngine {
    cap: EngineCapacity,

    // Runtime-bound topology WordParams (rebound per e-graph, zero recompile).
    pclass_param: WordParam,
    pnode_param: WordParam,
    class_node_param: WordParam,
    node_child_param: WordParam,

    // Runtime-bound state WordParams (rebound per step, zero recompile).
    active_param: WordParam,
    acyclic_param: WordParam,
    sel_param: WordParam,
    base_param: WordParam,
    valid_param: WordParam,

    // Resident JIT-compiled manifolds (compiled ONCE at startup).
    reach_manifold: Manifold,
    acyclic_manifold: Manifold,
    enter_manifold: Manifold,
    leave_manifold: Manifold,

    // Loaded e-graph metadata.
    loaded_classes: usize,
    loaded_nodes: usize,
    loaded_root_cid: usize,

    // Reusable WordValues + scratch buffers (zero per-step allocations).
    pclass_vals: WordValues,
    pnode_vals: WordValues,
    class_node_vals: WordValues,
    node_child_vals: WordValues,
    active_vals: WordValues,
    acyclic_vals: WordValues,
    sel_vals: WordValues,
    base_vals: WordValues,
    valid_vals: WordValues,

    active_u32: Vec<u32>,
    acyclic_u32: Vec<u32>,
    next_u32: Vec<u32>,
    enter_u32: Vec<u32>,
    leave_u32: Vec<u32>,
}

impl SelfHostedStructuralEngine {
    /// Compile all four structural kernels **once** for the given bucket
    /// capacity using PixelFlow's deterministic Stage 0 JIT compiler.
    #[must_use]
    pub fn compile(cap: EngineCapacity) -> Self {
        assert!(cap.max_classes > 0, "max_classes must be > 0");
        assert!(cap.max_nodes > 0, "max_nodes must be > 0");
        assert!(cap.max_in_deg > 0, "max_in_deg must be > 0");
        assert!(cap.max_class_nodes > 0, "max_class_nodes must be > 0");
        assert!(cap.max_arity > 0, "max_arity must be > 0");

        let c_max = cap.max_classes as u32;
        let n_max = cap.max_nodes as u32;
        let in_max = cap.max_in_deg as u32;
        let cn_max = cap.max_class_nodes as u32;
        let arity_max = cap.max_arity as u32;
        let words = JIT_WORDS as u32;

        // Topology tables (bound at runtime via WordParam::snapshot).
        let pclass_param = WordParam::new([in_max, c_max]);
        let pnode_param = WordParam::new([in_max, c_max]);
        let class_node_param = WordParam::new([cn_max, c_max]);
        let node_child_param = WordParam::new([arity_max, n_max + 1]);

        // State tables (bound at runtime via WordParam::snapshot).
        // `sel_param` row `max_nodes` is the all-zeros sentinel.
        // `acyclic_param` row `max_classes` is the all-ones sentinel.
        let active_param = WordParam::new([words, c_max]);
        let acyclic_param = WordParam::new([words, c_max + 1]);
        let sel_param = WordParam::new([words, n_max + 1]);
        let base_param = WordParam::new([words, c_max]);
        let valid_param = WordParam::new([words, 1]);

        let col = Kernel::x().floor();
        let row = Kernel::y().floor();
        let extent = [words, c_max];

        // 1. Reachability step:
        //    `active'(x, c) = active(x, c) | OR_k (active(x, pc_k) & sel(x, pn_k))`
        let reach_prop = Bits::or_over(0..in_max, |k| {
            let pc = pclass_param.at(k, &row).int().to_real();
            let pn = pnode_param.at(k, &row).int().to_real();
            active_param.at(&col, &pc).and(&sel_param.at(&col, &pn))
        });
        let reach_expr = active_param.at(&col, &row).or(&reach_prop).into_kernel();
        let reach_manifold = Manifold::compile_regions(&reach_expr, extent, []);

        // 2. Acyclicity peeling step:
        //    `acyclic'(x, c) = acyclic(x, c) | (active(x, c) & OR_j (sel(x, cn_j) & AND_a acyclic(x, ch_{a, cn_j})))`
        //    Leaves have all `arity_max` child entries pointing to sentinel row `max_classes` (all 1s),
        //    so leaves peel automatically on iteration 1.
        let acyclic_prop = Bits::or_over(0..cn_max, |j| {
            let n = class_node_param.at(j, &row).int().to_real();
            let mut term = sel_param.at(&col, &n);
            for a in 0..cap.max_arity {
                let ch = node_child_param
                    .at(&Kernel::constant(a as f32), &n)
                    .int()
                    .to_real();
                term = term.and(&acyclic_param.at(&col, &ch));
            }
            term
        });
        let acyclic_expr = acyclic_param
            .at(&col, &row)
            .or(&active_param.at(&col, &row).and(&acyclic_prop))
            .into_kernel();
        let acyclic_manifold = Manifold::compile_regions(&acyclic_expr, extent, []);

        // 3. Exact Boolean derivatives:
        //    `enter = cur & !base & valid`
        //    `leave = base & !cur & valid`
        let cur = active_param.at(&col, &row);
        let base = base_param.at(&col, &row);
        let valid = valid_param.at(&col, &Kernel::constant(0.0));
        let all_ones = Bits::constant(u32::MAX);

        let enter_expr = cur.and(&base.xor(&all_ones)).and(&valid).into_kernel();
        let leave_expr = base.and(&cur.xor(&all_ones)).and(&valid).into_kernel();
        let enter_manifold = Manifold::compile_regions(&enter_expr, extent, []);
        let leave_manifold = Manifold::compile_regions(&leave_expr, extent, []);

        // Pre-allocate reusable WordValues buffers with sentinel rows initialized.
        let pclass_vals = WordValues::new(&vec![0u32; cap.max_in_deg * cap.max_classes]);
        let pnode_vals = WordValues::new(&vec![n_max; cap.max_in_deg * cap.max_classes]);
        let class_node_vals = WordValues::new(&vec![n_max; cap.max_class_nodes * cap.max_classes]);
        let node_child_vals = WordValues::new(&vec![c_max; cap.max_arity * (cap.max_nodes + 1)]);

        let active_vals = WordValues::new(&vec![0u32; JIT_WORDS * cap.max_classes]);
        let mut acyclic_init = vec![0u32; JIT_WORDS * (cap.max_classes + 1)];
        // Sentinel row `max_classes` is permanently all-ones (`u32::MAX`).
        for w in &mut acyclic_init[JIT_WORDS * cap.max_classes..] {
            *w = u32::MAX;
        }
        let acyclic_vals = WordValues::new(&acyclic_init);
        let sel_vals = WordValues::new(&vec![0u32; JIT_WORDS * (cap.max_nodes + 1)]);
        let base_vals = WordValues::new(&vec![0u32; JIT_WORDS * cap.max_classes]);
        let valid_vals = WordValues::new(&[0u32; JIT_WORDS]);

        let active_u32 = vec![0u32; JIT_WORDS * cap.max_classes];
        let acyclic_u32 = vec![0u32; JIT_WORDS * cap.max_classes];
        let next_u32 = vec![0u32; JIT_WORDS * cap.max_classes];
        let enter_u32 = vec![0u32; JIT_WORDS * cap.max_classes];
        let leave_u32 = vec![0u32; JIT_WORDS * cap.max_classes];

        Self {
            cap,
            pclass_param,
            pnode_param,
            class_node_param,
            node_child_param,
            active_param,
            acyclic_param,
            sel_param,
            base_param,
            valid_param,
            reach_manifold,
            acyclic_manifold,
            enter_manifold,
            leave_manifold,
            loaded_classes: 0,
            loaded_nodes: 0,
            loaded_root_cid: 0,
            pclass_vals,
            pnode_vals,
            class_node_vals,
            node_child_vals,
            active_vals,
            acyclic_vals,
            sel_vals,
            base_vals,
            valid_vals,
            active_u32,
            acyclic_u32,
            next_u32,
            enter_u32,
            leave_u32,
        }
    }

    /// The fixed bucket capacity this engine was compiled for.
    #[must_use]
    pub fn capacity(&self) -> EngineCapacity {
        self.cap
    }

    /// Return the memory addresses of every resident compiled kernel across all
    /// four manifolds (`reach`, `acyclic`, `enter`, `leave`).
    ///
    /// Calling this before and after switching e-graphs verifies **zero
    /// recompilation** (identical pointers, non-empty).
    #[must_use]
    pub fn resident_entry_addrs(&self) -> Vec<usize> {
        let mut addrs = Vec::with_capacity(4);
        for m in [
            &self.reach_manifold,
            &self.acyclic_manifold,
            &self.enter_manifold,
            &self.leave_manifold,
        ] {
            for entry in m.resident_entries() {
                addrs.push(std::ptr::from_ref(entry) as usize);
            }
        }
        addrs
    }

    /// Bind an e-graph's topology tables into the reusable [`WordValues`]
    /// buffers in place — **zero recompilation**.
    ///
    /// # Panics
    ///
    /// Panics if `bs` exceeds this engine's [`EngineCapacity`].
    pub fn load_egraph(&mut self, bs: &BitSlicedEGraph) {
        let c_len = bs.num_classes();
        let n_len = bs.num_nodes();
        assert!(
            c_len <= self.cap.max_classes,
            "e-graph classes {c_len} > max_classes {}",
            self.cap.max_classes
        );
        assert!(
            n_len <= self.cap.max_nodes,
            "e-graph nodes {n_len} > max_nodes {}",
            self.cap.max_nodes
        );

        let n_sentinel = self.cap.max_nodes as u32;
        let c_sentinel = self.cap.max_classes as u32;

        // 1. Incoming `(parent_class, parent_node)` edges for reachability.
        let mut incoming: Vec<Vec<(u32, u32)>> = vec![Vec::new(); c_len];
        for n in 0..n_len {
            let pc = bs.node_class[n] as u32;
            let kids = &bs.children_buf[bs.node_children[n].clone()];
            assert!(
                kids.len() <= self.cap.max_arity,
                "e-node {n} arity {} > max_arity {}",
                kids.len(),
                self.cap.max_arity
            );
            for &child in kids {
                incoming[child].push((pc, n as u32));
            }
        }

        #[allow(clippy::needless_range_loop)]
        for cid in 0..self.cap.max_classes {
            let row_base = cid * self.cap.max_in_deg;
            let edges: &[(u32, u32)] = if cid < c_len { &incoming[cid] } else { &[] };
            assert!(
                edges.len() <= self.cap.max_in_deg,
                "class {cid} in-degree {} > max_in_deg {}",
                edges.len(),
                self.cap.max_in_deg
            );
            for k in 0..self.cap.max_in_deg {
                let (pc, pn) = edges.get(k).copied().unwrap_or((0, n_sentinel));
                self.pclass_vals.set(row_base + k, pc);
                self.pnode_vals.set(row_base + k, pn);
            }
        }

        // 2. Class-to-node table for acyclicity peeling.
        #[allow(clippy::needless_range_loop)]
        for cid in 0..self.cap.max_classes {
            let row_base = cid * self.cap.max_class_nodes;
            let nodes_range = if cid < c_len {
                bs.class_nodes[cid].clone()
            } else {
                0..0
            };
            let count = nodes_range.len();
            assert!(
                count <= self.cap.max_class_nodes,
                "class {cid} node count {count} > max_class_nodes {}",
                self.cap.max_class_nodes
            );
            for j in 0..self.cap.max_class_nodes {
                let node_id = if j < count {
                    (nodes_range.start + j) as u32
                } else {
                    n_sentinel
                };
                self.class_node_vals.set(row_base + j, node_id);
            }
        }

        // 3. Node-to-child table for acyclicity peeling (padded with `c_sentinel`).
        for n in 0..=self.cap.max_nodes {
            let row_base = n * self.cap.max_arity;
            let kids: &[usize] = if n < n_len {
                &bs.children_buf[bs.node_children[n].clone()]
            } else {
                &[]
            };
            for a in 0..self.cap.max_arity {
                let ch = kids.get(a).map_or(c_sentinel, |&c| c as u32);
                self.node_child_vals.set(row_base + a, ch);
            }
        }

        self.loaded_classes = c_len;
        self.loaded_nodes = n_len;
        self.loaded_root_cid = bs.root_cid;
    }

    /// Execute a single JIT reachability step on the currently bound state tables.
    /// Useful for micro-benchmarking per-step JIT execution latency.
    pub fn step_reachability_once(&mut self) {
        let region = PlaneRegion::rows(JIT_WORDS, 0, self.cap.max_classes);
        let bound = self.reach_manifold.with_inputs(&[
            self.pclass_param.snapshot(&self.pclass_vals),
            self.pnode_param.snapshot(&self.pnode_vals),
            self.active_param.snapshot(&self.active_vals),
            self.sel_param.snapshot(&self.sel_vals),
        ]);
        bound.collapse_int_rows(region, &mut self.next_u32, JIT_WORDS);
    }

    /// Execute a single JIT acyclicity peeling step on the currently bound state tables.
    /// Useful for micro-benchmarking per-step JIT execution latency.
    pub fn step_acyclic_once(&mut self) {
        let region = PlaneRegion::rows(JIT_WORDS, 0, self.cap.max_classes);
        let bound = self.acyclic_manifold.with_inputs(&[
            self.class_node_param.snapshot(&self.class_node_vals),
            self.node_child_param.snapshot(&self.node_child_vals),
            self.active_param.snapshot(&self.active_vals),
            self.acyclic_param.snapshot(&self.acyclic_vals),
            self.sel_param.snapshot(&self.sel_vals),
        ]);
        bound.collapse_int_rows(region, &mut self.next_u32, JIT_WORDS);
    }

    /// Run all three self-hosted 512-lane GF(2) structural passes (reachability
    /// to fixed point, acyclicity peeling to fixed point, and exact Boolean
    /// derivatives `enter` / `leave`) for the currently loaded e-graph.
    pub fn eval_batch_structural(
        &mut self,
        choice: &[usize],
        moves: &[CompactMove],
    ) -> SelfHostedStructuralResult {
        debug_assert!(moves.len() <= MAX_BATCH_MOVES);
        let c_len = self.loaded_classes;
        let n_len = self.loaded_nodes;
        let root_cid = self.loaded_root_cid;
        let num_moves = moves.len();
        let num_lanes = num_moves + 1;
        let all_mask = BitMask::all_lanes(num_lanes);
        let region = PlaneRegion::rows(JIT_WORDS, 0, self.cap.max_classes);
        let active_words = c_len * JIT_WORDS;

        // 1. Pack `sel` into `sel_vals` (rows `0..n_len`; row `max_nodes` stays 0).
        let mut sel_masks = vec![BitMask::ZERO; n_len];
        for &cur_n in choice {
            sel_masks[cur_n] = all_mask;
        }
        for (i, mv) in moves.iter().enumerate() {
            let lane = i + 1;
            sel_masks[choice[mv.class_idx]].flip_bit(lane);
            sel_masks[mv.alt_node].flip_bit(lane);
        }
        #[allow(clippy::needless_range_loop)]
        for n in 0..n_len {
            write_mask_to_word_values(&mut self.sel_vals, n * JIT_WORDS, sel_masks[n]);
        }
        for n in n_len..=self.cap.max_nodes {
            for w in 0..JIT_WORDS {
                self.sel_vals.set(n * JIT_WORDS + w, 0);
            }
        }

        // 2. Initialize `active[root] = all_mask`, all other classes = 0.
        self.active_u32.fill(0);
        write_mask_u32(
            &mut self.active_u32[root_cid * JIT_WORDS..(root_cid + 1) * JIT_WORDS],
            all_mask,
        );
        for (idx, &w) in self.active_u32.iter().enumerate() {
            self.active_vals.set(idx, w);
        }

        // 3. Reachability fixed-point loop on PixelFlow's JIT.
        let mut reach_iters = 0usize;
        loop {
            reach_iters += 1;
            self.step_reachability_once();
            if self.next_u32[..active_words] == self.active_u32[..active_words] {
                break;
            }
            for idx in 0..active_words {
                let w = self.next_u32[idx];
                if w != self.active_u32[idx] {
                    self.active_u32[idx] = w;
                    self.active_vals.set(idx, w);
                }
            }
        }

        // 4. Initialize `acyclic[0..max_classes] = 0` (row `max_classes` stays `u32::MAX`).
        self.acyclic_u32.fill(0);
        for idx in 0..(self.cap.max_classes * JIT_WORDS) {
            self.acyclic_vals.set(idx, 0);
        }

        // 5. Acyclicity peeling fixed-point loop on PixelFlow's JIT.
        let mut acyclic_iters = 0usize;
        loop {
            acyclic_iters += 1;
            self.step_acyclic_once();
            if self.next_u32[..active_words] == self.acyclic_u32[..active_words] {
                break;
            }
            for idx in 0..active_words {
                let w = self.next_u32[idx];
                if w != self.acyclic_u32[idx] {
                    self.acyclic_u32[idx] = w;
                    self.acyclic_vals.set(idx, w);
                }
            }
        }

        let valid_mask = read_mask_u32(&self.acyclic_u32[root_cid * JIT_WORDS..]);
        let class_active = unpack_masks_u32(&self.active_u32, c_len);

        // 6. Exact Boolean derivatives (`enter`, `leave`) on PixelFlow's JIT.
        #[allow(clippy::needless_range_loop)]
        for cid in 0..c_len {
            let base_m = class_active[cid].broadcast_lane0(all_mask);
            write_mask_to_word_values(&mut self.base_vals, cid * JIT_WORDS, base_m);
        }
        for cid in c_len..self.cap.max_classes {
            for w in 0..JIT_WORDS {
                self.base_vals.set(cid * JIT_WORDS + w, 0);
            }
        }
        write_mask_to_word_values(&mut self.valid_vals, 0, valid_mask);

        {
            let inputs = [
                self.active_param.snapshot(&self.active_vals),
                self.base_param.snapshot(&self.base_vals),
                self.valid_param.snapshot(&self.valid_vals),
            ];
            self.enter_manifold.with_inputs(&inputs).collapse_int_rows(
                region,
                &mut self.enter_u32,
                JIT_WORDS,
            );
            self.leave_manifold.with_inputs(&inputs).collapse_int_rows(
                region,
                &mut self.leave_u32,
                JIT_WORDS,
            );
        }

        let class_enter = unpack_masks_u32(&self.enter_u32, c_len);
        let class_leave = unpack_masks_u32(&self.leave_u32, c_len);

        SelfHostedStructuralResult {
            num_moves,
            valid_mask,
            class_active,
            class_enter,
            class_leave,
            reach_iters,
            acyclic_iters,
        }
    }
}

/// Zero-recompile, self-hosted batched dot-product move screener.
///
/// Compiles a single PixelFlow [`Manifold`] once for up to `max_moves`
/// candidate moves in parallel, using Structure-of-Arrays `[max_moves, EMBED_DIM]`
/// layout so SIMD lanes load `g`, `h_alt`, and `h_cur` contiguously across
/// candidate moves:
///
/// `ΔT̂_m = Σ_{d=0}^{EMBED_DIM-1} g[m, d] * (h_alt[m, d] - h_cur[m, d])`
pub struct SelfHostedMoveScreener {
    max_moves: usize,
    g_param: DiscreteParam,
    h_alt_param: DiscreteParam,
    h_cur_param: DiscreteParam,
    screen_manifold: Manifold,
    g_buf: Arc<Vec<f32>>,
    h_alt_buf: Arc<Vec<f32>>,
    h_cur_buf: Arc<Vec<f32>>,
    out_buf: Vec<f32>,
}

impl SelfHostedMoveScreener {
    /// Compile the batched dot-product screening kernel **once** for up to
    /// `max_moves` candidate moves.
    #[must_use]
    pub fn compile(max_moves: usize) -> Self {
        assert!(max_moves > 0, "max_moves must be > 0");
        let m_u32 = max_moves as u32;
        let d_u32 = EMBED_DIM as u32;

        // SoA layout: `[max_moves, EMBED_DIM]` so column `X = move` is unit-stride!
        let g_param = DiscreteParam::new([m_u32, d_u32]);
        let h_alt_param = DiscreteParam::new([m_u32, d_u32]);
        let h_cur_param = DiscreteParam::new([m_u32, d_u32]);

        let col = Kernel::x().floor();
        let dot_expr = Kernel::sum_over(d_u32, |d| {
            let g = g_param.nearest().at(&col, d);
            let ha = h_alt_param.nearest().at(&col, d);
            let hc = h_cur_param.nearest().at(&col, d);
            g.mul(&ha.sub(&hc))
        });

        let screen_manifold = Manifold::compile_regions(&dot_expr, [m_u32, 1], []);

        let total = max_moves * EMBED_DIM;
        Self {
            max_moves,
            g_param,
            h_alt_param,
            h_cur_param,
            screen_manifold,
            g_buf: Arc::new(vec![0.0f32; total]),
            h_alt_buf: Arc::new(vec![0.0f32; total]),
            h_cur_buf: Arc::new(vec![0.0f32; total]),
            out_buf: vec![0.0f32; max_moves],
        }
    }

    /// Maximum number of candidate moves per batch.
    #[must_use]
    pub fn max_moves(&self) -> usize {
        self.max_moves
    }

    /// Memory addresses of the resident compiled kernel(s) for zero-recompilation checks.
    #[must_use]
    pub fn resident_entry_addrs(&self) -> Vec<usize> {
        self.screen_manifold
            .resident_entries()
            .map(|e| std::ptr::from_ref(e) as usize)
            .collect()
    }

    /// Execute the JIT screening kernel on the already-packed SoA buffers.
    pub fn collapse_packed(&mut self) -> &[f32] {
        let region = PlaneRegion::rows(self.max_moves, 0, 1);
        let bound = self.screen_manifold.with_inputs(&[
            self.g_param.snapshot(Arc::clone(&self.g_buf)),
            self.h_alt_param.snapshot(Arc::clone(&self.h_alt_buf)),
            self.h_cur_param.snapshot(Arc::clone(&self.h_cur_buf)),
        ]);
        bound.collapse_rows(region, &mut self.out_buf, self.max_moves);
        &self.out_buf
    }

    /// Pack `(g, h_alt, h_cur)` for up to `max_moves` candidate moves from
    /// [`CircuitEGraphState`] + [`EGraphCostGrads`] and compute all dot-product
    /// screening scores on PixelFlow's JIT in one call.
    ///
    /// Returns `Some(score)` for each active move and `None` for inactive/invalid moves.
    pub fn screen_batch(
        &mut self,
        pos: &EGraphPosition<'_>,
        state: &CircuitEGraphState,
        grad: &EGraphCostGrads,
        moves: &[Move],
    ) -> Vec<Option<f32>> {
        assert!(
            moves.len() <= self.max_moves,
            "moves.len() {} > max_moves {}",
            moves.len(),
            self.max_moves
        );
        let stride = self.max_moves;
        let g_slice = Arc::get_mut(&mut self.g_buf).expect("g_buf snapshot still alive");
        let ha_slice = Arc::get_mut(&mut self.h_alt_buf).expect("h_alt_buf snapshot still alive");
        let hc_slice = Arc::get_mut(&mut self.h_cur_buf).expect("h_cur_buf snapshot still alive");

        let mut valid_flags = vec![false; moves.len()];
        for (m, &mv) in moves.iter().enumerate() {
            let cid = pos.egraph.find(mv.class).index();
            let slot = pos.active_slot[cid];
            if slot == usize::MAX {
                continue;
            }
            let Some(h_alt) = state.enode_h_fwd[cid].get(mv.alt_idx) else {
                continue;
            };
            let h_cur = &state.class_h_fwd[cid];
            let g = &grad.d_h_fwd[slot];
            valid_flags[m] = true;
            for d in 0..EMBED_DIM {
                let idx = d * stride + m;
                g_slice[idx] = g[d];
                ha_slice[idx] = h_alt[d];
                hc_slice[idx] = h_cur[d];
            }
        }

        let scores = self.collapse_packed();
        valid_flags
            .into_iter()
            .enumerate()
            .map(|(m, ok)| ok.then_some(scores[m]))
            .collect()
    }

    /// Pack arbitrary `(g, h_alt, h_cur)` embedding triples (e.g. prospective
    /// `RewriteAction` previews during gradient-guided saturation) and compute
    /// all `g · (h_alt - h_cur)` dot products in one PixelFlow JIT call!
    pub fn screen_vectors(
        &mut self,
        g: &[[f32; EMBED_DIM]],
        h_alt: &[[f32; EMBED_DIM]],
        h_cur: &[[f32; EMBED_DIM]],
    ) -> Vec<f32> {
        let count = g.len();
        debug_assert_eq!(count, h_alt.len());
        debug_assert_eq!(count, h_cur.len());
        assert!(
            count <= self.max_moves,
            "count {count} > max_moves {}",
            self.max_moves
        );
        let stride = self.max_moves;
        let g_slice = Arc::get_mut(&mut self.g_buf).expect("g_buf snapshot still alive");
        let ha_slice = Arc::get_mut(&mut self.h_alt_buf).expect("h_alt_buf snapshot still alive");
        let hc_slice = Arc::get_mut(&mut self.h_cur_buf).expect("h_cur_buf snapshot still alive");
        for m in 0..count {
            for d in 0..EMBED_DIM {
                let idx = d * stride + m;
                g_slice[idx] = g[m][d];
                ha_slice[idx] = h_alt[m][d];
                hc_slice[idx] = h_cur[m][d];
            }
        }
        let scores = self.collapse_packed();
        scores[..count].to_vec()
    }
}

#[inline]
fn write_mask_u32(dst: &mut [u32], m: BitMask) {
    for i in 0..MASK_WORDS {
        dst[2 * i] = m.0[i] as u32;
        dst[2 * i + 1] = (m.0[i] >> 32) as u32;
    }
}

#[inline]
fn write_mask_to_word_values(vals: &mut WordValues, base: usize, m: BitMask) {
    #[allow(clippy::needless_range_loop)]
    for i in 0..MASK_WORDS {
        vals.set(base + 2 * i, m.0[i] as u32);
        vals.set(base + 2 * i + 1, (m.0[i] >> 32) as u32);
    }
}

#[inline]
fn read_mask_u32(src: &[u32]) -> BitMask {
    let mut w = [0u64; MASK_WORDS];
    for i in 0..MASK_WORDS {
        let lo = u64::from(src[2 * i]);
        let hi = u64::from(src[2 * i + 1]);
        w[i] = lo | (hi << 32);
    }
    BitMask(w)
}

fn unpack_masks_u32(src: &[u32], rows: usize) -> Vec<BitMask> {
    let mut out = vec![BitMask::ZERO; rows];
    for r in 0..rows {
        out[r] = read_mask_u32(&src[r * JIT_WORDS..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{ExprArena, LatticeShape, OpKind};
    use pixelflow_search::egraph::{CostModel, EClassId, EGraph, Optimizer, Vocabulary, insert};

    use crate::egraph_search::{
        CircuitMatrixIncremental, DifferentiableEvaluator, IncrementalEvaluator,
    };
    use crate::factor_pgo::{CircuitMatrixEvaluator, KernelSummaryCache, OpVocab};

    /// Distinct saturated e-graph #1: bilinear + quadratic sum with zero identity.
    fn saturated_egraph_a() -> (EGraph, EClassId) {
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

    /// Distinct saturated e-graph #2: Horner cubic + 3D dot product with FMA opportunities.
    fn saturated_egraph_b() -> (EGraph, EClassId) {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let z = a.push_var(2);
        let c1 = a.push_const(1.5);
        let c2 = a.push_const(0.75);
        let c3 = a.push_const(0.125);
        // x * (x * (x * c1 + c2) + c3) + (x * y + y * z)
        let p1 = a.push_binary(OpKind::Mul, x, c1);
        let p2 = a.push_binary(OpKind::Add, p1, c2);
        let p3 = a.push_binary(OpKind::Mul, x, p2);
        let p4 = a.push_binary(OpKind::Add, p3, c3);
        let poly = a.push_binary(OpKind::Mul, x, p4);
        let one = a.push_const(1.0);
        let poly_id = a.push_binary(OpKind::Mul, poly, one);
        let xy = a.push_binary(OpKind::Mul, x, y);
        let yz = a.push_binary(OpKind::Mul, y, z);
        let cross = a.push_binary(OpKind::Add, xy, yz);
        let root = a.push_binary(OpKind::Add, poly_id, cross);

        let mut opt = Optimizer::production().for_lattice(LatticeShape::new([64, 64]));
        let mut eg = opt.egraph();
        let rc = insert(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, rc);
        (eg.into_graph(), rc)
    }

    #[test]
    fn self_hosted_structural_engine_bit_exact_and_zero_recompile_across_two_egraphs() {
        let prior = CostModel::latency_prior();
        let (eg_a, root_a) = saturated_egraph_a();
        let (eg_b, root_b) = saturated_egraph_b();

        let bs_a = BitSlicedEGraph::from_egraph(&eg_a, root_a, &prior);
        let bs_b = BitSlicedEGraph::from_egraph(&eg_b, root_b, &prior);
        let cap = EngineCapacity::for_egraphs(&[&bs_a, &bs_b]);

        // Compile ONCE at startup for fixed bucket capacity!
        let mut engine = SelfHostedStructuralEngine::compile(cap);
        let addrs_before = engine.resident_entry_addrs();
        assert_eq!(
            addrs_before.len(),
            4,
            "expected 4 resident manifolds (reach, acyclic, enter, leave)"
        );

        for (label, eg, root, bs) in [
            ("egraph_a", &eg_a, root_a, &bs_a),
            ("egraph_b", &eg_b, root_b, &bs_b),
        ] {
            let pos = EGraphPosition::bootstrap(eg, root);
            let choice = bs.selection_from_extraction(&pos.extraction);
            let (_, moves) = bs.active_and_legal_moves(&choice);
            let batch = &moves[..moves.len().min(MAX_BATCH_MOVES)];
            assert!(!batch.is_empty(), "{label}: expected non-empty moves");

            // Reference: Rust CPU bit-sliced engine.
            let ref_res = bs.eval_batch_structural(&choice, batch);

            // Confirm the test exercises BOTH acyclic and cyclic moves!
            let acyclic_count = (1..=batch.len())
                .filter(|&lane| ref_res.valid_mask.bit(lane))
                .count();
            let cyclic_count = batch.len() - acyclic_count;
            assert!(acyclic_count > 0, "{label}: expected acyclic moves");
            assert!(cyclic_count > 0, "{label}: expected cyclic moves");

            // Self-hosted JIT engine: bind topology tables and run all 3 passes.
            engine.load_egraph(bs);
            let jit_res = engine.eval_batch_structural(&choice, batch);

            assert_eq!(
                jit_res.valid_mask, ref_res.valid_mask,
                "{label}: valid_mask (acyclicity) mismatch"
            );
            assert_eq!(
                jit_res.class_active, ref_res.class_active,
                "{label}: class_active (reachability) mismatch"
            );
            assert_eq!(
                jit_res.class_enter, ref_res.class_enter,
                "{label}: class_enter (Boolean derivative) mismatch"
            );
            assert_eq!(
                jit_res.class_leave, ref_res.class_leave,
                "{label}: class_leave (Boolean derivative) mismatch"
            );

            // Verify ZERO recompilation: resident_entries() pointers are unchanged!
            let addrs_after = engine.resident_entry_addrs();
            assert_eq!(
                addrs_after, addrs_before,
                "{label}: resident_entries() changed — unexpected recompilation!"
            );
        }
    }

    #[test]
    fn self_hosted_move_screener_matches_circuit_matrix_screen_move() {
        let (eg_a, root_a) = saturated_egraph_a();
        let (eg_b, root_b) = saturated_egraph_b();

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 42);
        let cache = KernelSummaryCache::new();
        let cm = CircuitMatrixIncremental {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let mut screener = SelfHostedMoveScreener::compile(512);
        let addrs_before = screener.resident_entry_addrs();
        assert_eq!(
            addrs_before.len(),
            1,
            "expected 1 resident screener manifold"
        );

        for (label, eg, root) in [("egraph_a", &eg_a, root_a), ("egraph_b", &eg_b, root_b)] {
            let pos = EGraphPosition::bootstrap(eg, root);
            let state = cm.init(&pos);
            let grad = cm.gradient(&pos, &state);
            let moves = pos.legal_moves();
            let batch = &moves[..moves.len().min(screener.max_moves())];
            assert!(!batch.is_empty(), "{label}: expected legal moves");

            let jit_scores = screener.screen_batch(&pos, &state, &grad, batch);
            let mut max_err = 0.0f32;
            let mut compared = 0usize;

            for (i, &mv) in batch.iter().enumerate() {
                let ref_score = cm.screen_move(&pos, &state, &grad, mv);
                match (jit_scores[i], ref_score) {
                    (Some(j), Some(r)) => {
                        let err = (j - r).abs();
                        max_err = max_err.max(err);
                        assert!(
                            err < 1e-5,
                            "{label}: move {i} mismatch: jit={j}, ref={r}, err={err}"
                        );
                        compared += 1;
                    }
                    (None, None) => {}
                    (j, r) => panic!("{label}: move {i} Option mismatch: jit={j:?}, ref={r:?}"),
                }
            }

            assert!(compared > 0, "{label}: expected at least one scored move");
            assert_eq!(
                screener.resident_entry_addrs(),
                addrs_before,
                "{label}: screener recompiled unexpectedly!"
            );
        }
    }
}
