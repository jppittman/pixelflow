//! Self-hosted finite-arithmetic compiler passes built on PR #1622 primitives:
//!
//! 1. [`SelfHostedBitMatrixReachability`] — Boolean reachability via 8×8 packed
//!    bit-matrix products (`BitMatrix::or_of_ands` / `OpKind::BitMatOr`),
//!    evaluating `4 * word_lanes` independent reachability seeds simultaneously
//!    (4 packed 8-node bytes per `u32` lane) with zero recompilation across
//!    distinct graphs. Includes an explicit `BitMatrix::xor_of_ands` control to
//!    verify that OR preserves multi-path diamonds where XOR cancels paths.
//! 2. [`SelfHostedTropicalSlackEngine`] — Forward arrival (`fwd[c]`), backward
//!    context (`bwd[c]`), and exact per-e-node completion cost / slack in the
//!    tropical `(UMin, UAddSat)` semiring (`Cost`, `Cost::add`, `Cost::min`,
//!    `Cost::min_over`, `Cost::sum_over`). `u32::MAX` denotes "impossible /
//!    cyclic / unreachable" and stays saturated under addition without wrapping.
//!    Evaluates `cost_lanes` distinct cost tables in parallel with zero
//!    recompilation across distinct e-graphs.

use std::collections::HashMap;

use pixelflow_core::{BitMatrix, Bits, Cost, Kernel, Manifold, PlaneRegion, WordParam, WordValues};
use pixelflow_ir::{ExprData, OpKind};

use crate::bitsliced_extract::BitSlicedEGraph;
use crate::global_refinement::CompactGraphView;

/// Exact IR op and fold-monoid counts observed in a [`Kernel`]'s term graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pr1622OpTrace {
    pub bit_mat_or: usize,
    pub bit_mat_xor: usize,
    pub u_add_sat: usize,
    pub u_min: usize,
    pub fold_umin: usize,
    pub fold_saturating_sum: usize,
}

impl Pr1622OpTrace {
    /// Walk `kernel.term()` once and count every PR #1622 primitive op and fold.
    #[must_use]
    pub fn of_kernel(kernel: &Kernel) -> Self {
        let mut trace = Self::default();
        for node in kernel.term().node().dag().iter() {
            match node.get() {
                ExprData::Op(OpKind::BitMatOr) => trace.bit_mat_or += 1,
                ExprData::Op(OpKind::BitMatXor) => trace.bit_mat_xor += 1,
                ExprData::Op(OpKind::UAddSat) => trace.u_add_sat += 1,
                ExprData::Op(OpKind::UMin) => trace.u_min += 1,
                ExprData::Reduce(header) => {
                    let dbg = format!("{:?}", header.fold().monoid());
                    if dbg.contains("UMin") {
                        trace.fold_umin += 1;
                    } else if dbg.contains("UAddSat") {
                        trace.fold_saturating_sum += 1;
                    }
                }
                _ => {}
            }
        }
        trace
    }
}

// ============================================================================
// 1. Self-Hosted 8x8 BitMatrix Reachability (BitMatrix::or_of_ands)
// ============================================================================

/// Fixed bucket capacity for [`SelfHostedBitMatrixReachability`].
///
/// Any graph with `num_nodes <= max_blocks * 8` and per-destination-block
/// incoming block degree `<= max_block_in_deg` can be loaded with **zero
/// recompilation**, evaluating up to `word_lanes * 4` independent reachability
/// seeds simultaneously (4 packed 8-node bytes per `u32` lane).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitMatrixCapacity {
    /// Maximum number of 8-node blocks (`max_nodes = max_blocks * 8`).
    pub max_blocks: usize,
    /// Maximum number of incoming non-zero 8×8 source blocks per destination block.
    pub max_block_in_deg: usize,
    /// Number of `u32` lanes along X (`max_seeds = word_lanes * 4`).
    pub word_lanes: usize,
}

impl BitMatrixCapacity {
    /// Maximum independent seeds evaluated in a single JIT sweep (`4 * word_lanes`).
    #[inline]
    #[must_use]
    pub const fn max_seeds(&self) -> usize {
        self.word_lanes * 4
    }

    /// Maximum graph nodes (`8 * max_blocks`).
    #[inline]
    #[must_use]
    pub const fn max_nodes(&self) -> usize {
        self.max_blocks * 8
    }
}

/// Zero-recompile self-hosted Boolean reachability engine using PR #1622's
/// `BitMatrix::or_of_ands` (`OpKind::BitMatOr`), alongside a labeled
/// `BitMatrix::xor_of_ands` (`OpKind::BitMatXor`) control for diamond-cancellation
/// verification.
pub struct SelfHostedBitMatrixReachability {
    cap: BitMatrixCapacity,

    // Runtime-bound block-adjacency WordParams (rebound per graph, zero recompile).
    src_block_param: WordParam,
    mat_lo_param: WordParam,
    mat_hi_param: WordParam,

    // Runtime-bound state WordParam: `[word_lanes, max_blocks + 1]`.
    // Row `max_blocks` is the permanently-zero sentinel block.
    state_param: WordParam,

    // Resident compiled manifolds (compiled ONCE at startup).
    or_kernel: Kernel,
    xor_control_kernel: Kernel,
    or_manifold: Manifold,
    xor_control_manifold: Manifold,

    // Loaded graph state & reusable buffers (zero per-step allocations).
    loaded_nodes: usize,
    loaded_blocks: usize,

    src_block_vals: WordValues,
    mat_lo_vals: WordValues,
    mat_hi_vals: WordValues,
    state_vals: WordValues,

    state_u32: Vec<u32>,
    next_u32: Vec<u32>,
}

impl SelfHostedBitMatrixReachability {
    /// Compile the `or_of_ands` reachability manifold (and its labeled
    /// `xor_of_ands` control) **once** for `cap`.
    #[must_use]
    pub fn compile(cap: BitMatrixCapacity) -> Self {
        assert!(cap.max_blocks > 0, "max_blocks must be > 0");
        assert!(cap.max_block_in_deg > 0, "max_block_in_deg must be > 0");
        assert!(cap.word_lanes > 0, "word_lanes must be > 0");

        let b_max = cap.max_blocks as u32;
        let in_max = cap.max_block_in_deg as u32;
        let w_lanes = cap.word_lanes as u32;

        let src_block_param = WordParam::new([in_max, b_max]);
        let mat_lo_param = WordParam::new([in_max, b_max]);
        let mat_hi_param = WordParam::new([in_max, b_max]);
        let state_param = WordParam::new([w_lanes, b_max + 1]);

        let col = Kernel::x().floor();
        let row = Kernel::y().floor();
        let extent = [w_lanes, b_max];

        // Boolean semiring reachability step:
        //   state'(x, r) = state(x, r) | OR_k (A_{r, src(k,r)} ·_OR state(x, src(k,r)))
        let or_step = Bits::or_over(0..in_max, |k| {
            let src = src_block_param.at(k, &row).int().to_real();
            let m0 = mat_lo_param.at(k, &row);
            let m1 = mat_hi_param.at(k, &row);
            let x_vec = state_param.at(&col, &src);
            BitMatrix::from_words([m0, m1]).or_of_ands(&x_vec)
        });
        let or_kernel = state_param.at(&col, &row).or(&or_step).into_kernel();
        let or_manifold = Manifold::compile_regions(&or_kernel, extent, []);

        // Labeled GF(2) XOR control (demonstrates path cancellation on diamonds):
        //   step_xor(x, r) = XOR_k (A_{r, src(k,r)} ·_XOR state(x, src(k,r)))
        let xor_step = Bits::xor_over(0..in_max, |k| {
            let src = src_block_param.at(k, &row).int().to_real();
            let m0 = mat_lo_param.at(k, &row);
            let m1 = mat_hi_param.at(k, &row);
            let x_vec = state_param.at(&col, &src);
            BitMatrix::from_words([m0, m1]).xor_of_ands(&x_vec)
        });
        let xor_control_kernel = xor_step.into_kernel();
        let xor_control_manifold = Manifold::compile_regions(&xor_control_kernel, extent, []);

        let src_block_vals = WordValues::new(&vec![b_max; cap.max_block_in_deg * cap.max_blocks]);
        let mat_lo_vals = WordValues::new(&vec![0u32; cap.max_block_in_deg * cap.max_blocks]);
        let mat_hi_vals = WordValues::new(&vec![0u32; cap.max_block_in_deg * cap.max_blocks]);
        let state_vals = WordValues::new(&vec![0u32; cap.word_lanes * (cap.max_blocks + 1)]);

        let state_u32 = vec![0u32; cap.word_lanes * cap.max_blocks];
        let next_u32 = vec![0u32; cap.word_lanes * cap.max_blocks];

        Self {
            cap,
            src_block_param,
            mat_lo_param,
            mat_hi_param,
            state_param,
            or_kernel,
            xor_control_kernel,
            or_manifold,
            xor_control_manifold,
            loaded_nodes: 0,
            loaded_blocks: 0,
            src_block_vals,
            mat_lo_vals,
            mat_hi_vals,
            state_vals,
            state_u32,
            next_u32,
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> BitMatrixCapacity {
        self.cap
    }

    /// Inspect PR #1622 IR ops emitted inside the `or_of_ands` reachability kernel.
    #[must_use]
    pub fn or_ir_trace(&self) -> Pr1622OpTrace {
        Pr1622OpTrace::of_kernel(&self.or_kernel)
    }

    /// Inspect PR #1622 IR ops emitted inside the labeled `xor_of_ands` control kernel.
    #[must_use]
    pub fn xor_control_ir_trace(&self) -> Pr1622OpTrace {
        Pr1622OpTrace::of_kernel(&self.xor_control_kernel)
    }

    /// Resident compiled kernel entry addresses for verifying zero recompilation.
    #[must_use]
    pub fn resident_entry_addrs(&self) -> Vec<usize> {
        let mut addrs = Vec::new();
        for entry in self.or_manifold.resident_entries() {
            addrs.push(std::ptr::from_ref(entry) as usize);
        }
        addrs
    }

    /// Load an arbitrary directed graph `(num_nodes, edges: (u, v))` into the
    /// reusable 8×8 block-matrix tables — **zero recompilation**.
    ///
    /// An edge `(u, v)` means reachability flows from `u` to `v` (column `u % 8`
    /// sets bit `v % 8` in block `(dst = v / 8, src = u / 8)`).
    pub fn load_directed_graph(&mut self, num_nodes: usize, edges: &[(usize, usize)]) {
        let num_blocks = num_nodes.div_ceil(8).max(1);
        assert!(
            num_blocks <= self.cap.max_blocks,
            "graph blocks {num_blocks} > max_blocks {}",
            self.cap.max_blocks
        );

        // Group edges into sparse `(dst_block, src_block) -> [u8; 8]` columns.
        let mut incoming_blocks: Vec<HashMap<usize, [u8; 8]>> = vec![HashMap::new(); num_blocks];
        for &(u, v) in edges {
            assert!(
                u < num_nodes && v < num_nodes,
                "edge ({u}, {v}) out of range {num_nodes}"
            );
            let sb = u / 8;
            let sc = u % 8;
            let db = v / 8;
            let dr = v % 8;
            let cols = incoming_blocks[db].entry(sb).or_insert([0u8; 8]);
            cols[sc] |= 1u8 << dr;
        }

        let sentinel_block = self.cap.max_blocks as u32;
        for db in 0..self.cap.max_blocks {
            let row_base = db * self.cap.max_block_in_deg;
            let mut entries: Vec<(usize, [u8; 8])> = incoming_blocks
                .get(db)
                .map(|m| m.iter().map(|(&sb, &c)| (sb, c)).collect())
                .unwrap_or_default();
            entries.sort_unstable_by_key(|&(sb, _)| sb);
            assert!(
                entries.len() <= self.cap.max_block_in_deg,
                "dst block {db} incoming block degree {} > max_block_in_deg {}",
                entries.len(),
                self.cap.max_block_in_deg
            );
            for k in 0..self.cap.max_block_in_deg {
                if let Some((sb, cols)) = entries.get(k) {
                    let [lo, hi] = BitMatrix::pack(*cols);
                    self.src_block_vals.set(row_base + k, *sb as u32);
                    self.mat_lo_vals.set(row_base + k, lo);
                    self.mat_hi_vals.set(row_base + k, hi);
                } else {
                    self.src_block_vals.set(row_base + k, sentinel_block);
                    self.mat_lo_vals.set(row_base + k, 0);
                    self.mat_hi_vals.set(row_base + k, 0);
                }
            }
        }

        self.loaded_nodes = num_nodes;
        self.loaded_blocks = num_blocks;
    }

    /// Load the directed parent->child DAG of a selected e-graph extraction
    /// `(view, sigma)` into the block-matrix tables (zero recompilation).
    pub fn load_egraph_extraction(&mut self, view: &CompactGraphView, sigma: &[usize]) {
        let mut edges = Vec::new();
        for (cid, &nidx) in sigma.iter().enumerate() {
            for &ch in &view.class_nodes[cid][nidx].1 {
                edges.push((cid, ch));
            }
        }
        self.load_directed_graph(view.num_classes(), &edges);
    }

    /// Propagate up to `4 * word_lanes` independent seed sets to fixed point
    /// using `BitMatrix::or_of_ands` on PixelFlow's JIT.
    ///
    /// Returns `(reachable_per_seed, iterations)` where `reachable_per_seed[s][u]`
    /// is `true` iff node `u` is reachable from `seeds[s]`.
    pub fn solve_multi_seed(&mut self, seeds: &[&[usize]]) -> (Vec<Vec<bool>>, usize) {
        assert!(
            seeds.len() <= self.cap.max_seeds(),
            "seed count {} > max_seeds {}",
            seeds.len(),
            self.cap.max_seeds()
        );

        let w_lanes = self.cap.word_lanes;
        let active_words = self.loaded_blocks * w_lanes;
        self.state_u32.fill(0);

        for (s_idx, seed_nodes) in seeds.iter().enumerate() {
            let word_lane = s_idx / 4;
            let byte_shift = (s_idx % 4) * 8;
            for &node in *seed_nodes {
                let b = node / 8;
                let bit = node % 8;
                self.state_u32[b * w_lanes + word_lane] |= 1u32 << (byte_shift + bit);
            }
        }
        for (idx, &w) in self.state_u32.iter().enumerate() {
            self.state_vals.set(idx, w);
        }

        let mut iters = 0usize;
        loop {
            iters += 1;
            self.step_or_once();
            if self.next_u32[..active_words] == self.state_u32[..active_words] {
                break;
            }
            for idx in 0..active_words {
                let w = self.next_u32[idx];
                if w != self.state_u32[idx] {
                    self.state_u32[idx] = w;
                    self.state_vals.set(idx, w);
                }
            }
        }

        let mut out = vec![vec![false; self.loaded_nodes]; seeds.len()];
        for (s_idx, reach) in out.iter_mut().enumerate() {
            let word_lane = s_idx / 4;
            let byte_shift = (s_idx % 4) * 8;
            for (node, slot) in reach.iter_mut().enumerate() {
                let b = node / 8;
                let bit = node % 8;
                let w = self.state_u32[b * w_lanes + word_lane];
                *slot = ((w >> (byte_shift + bit)) & 1) != 0;
            }
        }
        (out, iters)
    }

    /// Execute `steps` exact hops using either `or_of_ands` (`use_xor = false`)
    /// or `xor_of_ands` (`use_xor = true`) from `seeds` — directly exposing
    /// path cancellation when two distinct `steps`-length paths reach the same
    /// node.
    pub fn multi_hop_step(
        &mut self,
        seeds: &[&[usize]],
        steps: usize,
        use_xor: bool,
    ) -> Vec<Vec<bool>> {
        assert!(seeds.len() <= self.cap.max_seeds());
        let w_lanes = self.cap.word_lanes;
        let active_words = self.loaded_blocks * w_lanes;
        self.state_u32.fill(0);

        for (s_idx, seed_nodes) in seeds.iter().enumerate() {
            let word_lane = s_idx / 4;
            let byte_shift = (s_idx % 4) * 8;
            for &node in *seed_nodes {
                let b = node / 8;
                let bit = node % 8;
                self.state_u32[b * w_lanes + word_lane] |= 1u32 << (byte_shift + bit);
            }
        }
        for (idx, &w) in self.state_u32.iter().enumerate() {
            self.state_vals.set(idx, w);
        }

        for _ in 0..steps {
            if use_xor {
                self.step_xor_control_once();
            } else {
                self.step_or_once();
            }
            for idx in 0..active_words {
                self.state_u32[idx] = self.next_u32[idx];
                self.state_vals.set(idx, self.next_u32[idx]);
            }
        }

        let mut out = vec![vec![false; self.loaded_nodes]; seeds.len()];
        for (s_idx, reach) in out.iter_mut().enumerate() {
            let word_lane = s_idx / 4;
            let byte_shift = (s_idx % 4) * 8;
            for (node, slot) in reach.iter_mut().enumerate() {
                let b = node / 8;
                let bit = node % 8;
                let w = self.state_u32[b * w_lanes + word_lane];
                *slot = ((w >> (byte_shift + bit)) & 1) != 0;
            }
        }
        out
    }

    fn step_or_once(&mut self) {
        let region = PlaneRegion::rows(self.cap.word_lanes, 0, self.loaded_blocks);
        let bindings = [
            self.src_block_param.snapshot(&self.src_block_vals),
            self.mat_lo_param.snapshot(&self.mat_lo_vals),
            self.mat_hi_param.snapshot(&self.mat_hi_vals),
            self.state_param.snapshot(&self.state_vals),
        ];
        self.or_manifold.with_inputs(&bindings).collapse_int_rows(
            region,
            &mut self.next_u32,
            self.cap.word_lanes,
        );
    }

    fn step_xor_control_once(&mut self) {
        let region = PlaneRegion::rows(self.cap.word_lanes, 0, self.loaded_blocks);
        let bindings = [
            self.src_block_param.snapshot(&self.src_block_vals),
            self.mat_lo_param.snapshot(&self.mat_lo_vals),
            self.mat_hi_param.snapshot(&self.mat_hi_vals),
            self.state_param.snapshot(&self.state_vals),
        ];
        self.xor_control_manifold
            .with_inputs(&bindings)
            .collapse_int_rows(region, &mut self.next_u32, self.cap.word_lanes);
    }
}

/// Scalar BFS reachability reference for exact parity verification.
#[must_use]
pub fn scalar_reachability(
    num_nodes: usize,
    edges: &[(usize, usize)],
    seeds: &[usize],
) -> Vec<bool> {
    let mut adj = vec![Vec::new(); num_nodes];
    for &(u, v) in edges {
        adj[u].push(v);
    }
    let mut visited = vec![false; num_nodes];
    let mut stack = Vec::new();
    for &s in seeds {
        if !visited[s] {
            visited[s] = true;
            stack.push(s);
        }
    }
    while let Some(u) = stack.pop() {
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    visited
}

// ============================================================================
// 2. Self-Hosted Tropical Slack Passes via Cost (UMin + UAddSat)
// ============================================================================

/// Fixed CSR tile width for [`SelfHostedTropicalSlackEngine`] so power-law hub
/// classes (e.g. `Var(0)` with thousands of consumers) run in `O(E)` linear time
/// instead of `O(C * max_in_deg)` quadratic sentinel padding.
pub const SLACK_CHUNK_TILE: usize = 8;

/// Fixed bucket capacity for [`SelfHostedTropicalSlackEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlackCapacity {
    pub max_classes: usize,
    pub max_nodes: usize,
    /// Maximum 8-node forward CSR chunks (`Σ_c ceil(|nodes(c)| / 8)`).
    pub max_fwd_chunks: usize,
    /// Maximum 8-edge backward CSR chunks (`Σ_c ceil(in_deg(c) / 8)`).
    pub max_bwd_chunks: usize,
    pub max_arity: usize,
    /// Number of independent cost models / weight tables evaluated in parallel along X.
    pub cost_lanes: usize,
}

impl SlackCapacity {
    /// Compute CSR-tiled capacity covering all provided [`BitSlicedEGraph`]s
    /// with `cost_lanes` parallel lanes.
    #[must_use]
    pub fn for_egraphs(egraphs: &[&BitSlicedEGraph], cost_lanes: usize) -> Self {
        let mut max_classes = 1usize;
        let mut max_nodes = 1usize;
        let mut max_fwd_chunks = 1usize;
        let mut max_bwd_chunks = 1usize;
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
            let fwd_chunks: usize = bs
                .class_nodes
                .iter()
                .map(|r| r.len().div_ceil(SLACK_CHUNK_TILE))
                .sum();
            let bwd_chunks: usize = in_deg.iter().map(|&d| d.div_ceil(SLACK_CHUNK_TILE)).sum();
            max_fwd_chunks = max_fwd_chunks.max(fwd_chunks.max(1));
            max_bwd_chunks = max_bwd_chunks.max(bwd_chunks.max(1));
        }

        Self {
            max_classes,
            max_nodes,
            max_fwd_chunks,
            max_bwd_chunks,
            max_arity,
            cost_lanes: cost_lanes.max(1),
        }
    }
}

/// Exact output of one tropical `(UMin, UAddSat)` slack solve for a single cost lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TropicalSlackLane {
    /// Optimal bottom-up subtree cost per e-class (`u32::MAX` if cyclic/unreachable).
    pub fwd_cost: Vec<u32>,
    /// Optimal top-down context cost from root to each e-class (`u32::MAX` if unreachable).
    pub bwd_cost: Vec<u32>,
    /// Minimum total root cost forced through each e-class (`bwd[c] +_sat fwd[c]`).
    pub through_class: Vec<u32>,
    /// Exact optimality slack per e-class (`through_class[c] - opt_root`, or `u32::MAX`).
    pub class_slack: Vec<u32>,
    /// Minimum total root cost forced through each e-node (`bwd[cls(n)] +_sat own(n) +_sat Σ fwd[ch]`).
    pub through_node: Vec<u32>,
    /// Exact optimality slack per e-node (`through_node[n] - opt_root`, or `u32::MAX`).
    pub node_slack: Vec<u32>,
    /// Optimal root cost `fwd_cost[root]`.
    pub opt_root_cost: u32,
}

/// Output across all evaluated cost lanes.
#[derive(Clone, Debug)]
pub struct TropicalSlackResult {
    pub lanes: Vec<TropicalSlackLane>,
    pub fwd_iters: usize,
    pub bwd_iters: usize,
}

/// Output of forward-only multi-lane tropical `(UMin, UAddSat)` DP across up to
/// `cost_lanes` parallel cost models (used when extracting argmin selections
/// without paying for backward slack sweeps).
#[derive(Clone, Debug)]
pub struct TropicalFwdResult {
    /// Per-lane optimal bottom-up subtree cost `fwd_cost[cid]` (`u32::MAX` if cyclic/unreachable).
    pub fwd_costs: Vec<Vec<u32>>,
    /// Number of synchronous CSR-chunk sweeps until fixed point.
    pub fwd_iters: usize,
}

/// Extract a **provably acyclic** argmin selection `sigma[0..C]` from a solved
/// tropical forward table `fwd_cost` + strictly positive `node_costs` (`>= 1`).
///
/// Proof of acyclicity: if every e-node has `node_costs[n] >= 1` and
/// `fwd_cost[root] < u32::MAX`, then every achieving node `n* ∈ c` with
/// `node_costs[n*] +_sat Σ fwd_cost[ch] == fwd_cost[c]` satisfies
/// `fwd_cost[ch] <= fwd_cost[c] - node_costs[n*] < fwd_cost[c]` strictly for
/// every child `ch`, making `fwd_cost` a strict topological Lyapunov potential.
///
/// Tie-breaking: prefers `incumbent_sigma[cid]` when it achieves `fwd_cost[cid]`
/// (preventing zero-gain churn), otherwise picks the lowest deterministic local
/// e-node index achieving `fwd_cost[cid]`.
///
/// Returns `None` if `fwd_cost[bs.root_cid] == u32::MAX` (e.g., saturating overflow
/// or no finite acyclic extraction exists).
#[must_use]
pub fn extract_argmin_sigma(
    bs: &BitSlicedEGraph,
    fwd_cost: &[u32],
    node_costs: &[u32],
    incumbent_sigma: &[usize],
) -> Option<Vec<usize>> {
    let c_len = bs.num_classes();
    if fwd_cost.get(bs.root_cid).copied().unwrap_or(u32::MAX) == u32::MAX {
        return None;
    }
    let mut sigma = incumbent_sigma.to_vec();
    debug_assert_eq!(sigma.len(), c_len);

    for cid in 0..c_len {
        let target = fwd_cost[cid];
        if target == u32::MAX {
            continue;
        }
        let range = bs.class_nodes[cid].clone();
        let inc_local = incumbent_sigma[cid];
        let inc_node = range.start + inc_local;
        let eval_node = |n: usize| -> u32 {
            let mut sum = node_costs[n];
            for &ch in &bs.children_buf[bs.node_children[n].clone()] {
                sum = sum.saturating_add(fwd_cost[ch]);
            }
            sum
        };
        if inc_node < range.end && eval_node(inc_node) == target {
            sigma[cid] = inc_local;
            continue;
        }
        for (local_idx, n) in range.enumerate() {
            if eval_node(n) == target {
                sigma[cid] = local_idx;
                break;
            }
        }
    }
    Some(sigma)
}

/// Extract a **provably acyclic** argmin selection `sigma[0..C]` from a solved
/// Min-Max-Plus critical-path forward table `fwd_cp[c]` + strictly positive
/// `node_costs` (`>= 1`), where `node_val(n) = node_costs[n] +_sat max_{ch} fwd_cp[ch]`.
///
/// Proof of acyclicity: for any achieving node `n* ∈ c` with `fwd_cp[c] < u32::MAX`,
/// every child `ch` satisfies `fwd_cp[ch] <= max_j fwd_cp[j] = fwd_cp[c] - node_costs[n*] < fwd_cp[c]`.
/// Unlike additive tree-cost DP, critical-path depth never multiplies across
/// shared DAG fan-out and therefore never overflows `u32::MAX` on deep shared DAGs.
#[must_use]
pub fn extract_argmin_sigma_critical_path(
    bs: &BitSlicedEGraph,
    fwd_cp: &[u32],
    node_costs: &[u32],
    incumbent_sigma: &[usize],
) -> Option<Vec<usize>> {
    let c_len = bs.num_classes();
    if fwd_cp.get(bs.root_cid).copied().unwrap_or(u32::MAX) == u32::MAX {
        return None;
    }
    let mut sigma = incumbent_sigma.to_vec();
    debug_assert_eq!(sigma.len(), c_len);

    for cid in 0..c_len {
        let target = fwd_cp[cid];
        if target == u32::MAX {
            continue;
        }
        let range = bs.class_nodes[cid].clone();
        let inc_local = incumbent_sigma[cid];
        let inc_node = range.start + inc_local;
        let eval_node = |n: usize| -> u32 {
            let mut max_ch = 0u32;
            for &ch in &bs.children_buf[bs.node_children[n].clone()] {
                max_ch = max_ch.max(fwd_cp[ch]);
            }
            node_costs[n].saturating_add(max_ch)
        };
        if inc_node < range.end && eval_node(inc_node) == target {
            sigma[cid] = inc_local;
            continue;
        }
        for (local_idx, n) in range.enumerate() {
            if eval_node(n) == target {
                sigma[cid] = local_idx;
                break;
            }
        }
    }
    Some(sigma)
}

/// Exact scalar Min-Max-Plus critical-path DP reference:
/// `fwd_cp[c] = min_{n ∈ c} (node_costs[n] +_sat max_{ch ∈ children(n)} fwd_cp[ch])`.
#[must_use]
pub fn scalar_tropical_critical_path(bs: &BitSlicedEGraph, node_costs: &[u32]) -> Vec<u32> {
    let c_len = bs.num_classes();
    let n_len = bs.num_nodes();
    assert_eq!(node_costs.len(), n_len);
    let mut fwd_cp = vec![u32::MAX; c_len];
    loop {
        let mut changed = false;
        for n in 0..n_len {
            let cid = bs.node_class[n];
            let mut max_ch = 0u32;
            for &ch in &bs.children_buf[bs.node_children[n].clone()] {
                max_ch = max_ch.max(fwd_cp[ch]);
            }
            let cand = node_costs[n].saturating_add(max_ch);
            if cand < fwd_cp[cid] {
                fwd_cp[cid] = cand;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    fwd_cp
}

/// Zero-recompile self-hosted tropical `(UMin, UAddSat)` forward/backward slack
/// engine built on PR #1622's [`Cost`] algebra with `O(E)` CSR-tiled chunks
/// (`SLACK_CHUNK_TILE = 8`) so hub classes never trigger quadratic padding.
///
/// Compiles three resident manifolds once at construction:
/// - `fwd_manifold`: forward arrival per 8-node chunk (`Cost::min_over` + `Cost::add` + `Cost::min`)
/// - `bwd_manifold`: backward context per 8-edge chunk (`Cost::min_over` + `Cost::add` + `Cost::min`)
/// - `through_node_manifold`: exact per-e-node completion cost (`Cost::sum_over` + `Cost::add`)
pub struct SelfHostedTropicalSlackEngine {
    cap: SlackCapacity,

    // Runtime-bound CSR-tiled topology WordParams (rebound per e-graph, zero recompile).
    fwd_chunk_node_param: WordParam,
    fwd_chunk_owner_param: WordParam,
    node_child_param: WordParam,
    node_class_param: WordParam,
    bwd_chunk_pclass_param: WordParam,
    bwd_chunk_pnode_param: WordParam,
    bwd_chunk_owner_param: WordParam,
    bwd_chunk_sib_params: Vec<WordParam>,

    // Runtime-bound cost & state WordParams.
    node_cost_param: WordParam,
    fwd_param: WordParam,
    bwd_param: WordParam,

    // Resident kernels & JIT manifolds (compiled ONCE).
    fwd_kernel: Kernel,
    fwd_cp_kernel: Kernel,
    bwd_kernel: Kernel,
    through_node_kernel: Kernel,
    fwd_manifold: Manifold,
    fwd_cp_manifold: Manifold,
    bwd_manifold: Manifold,
    through_node_manifold: Manifold,

    // Loaded e-graph metadata & chunk->owner maps.
    loaded_classes: usize,
    loaded_nodes: usize,
    loaded_root_cid: usize,
    loaded_fwd_chunks: usize,
    loaded_bwd_chunks: usize,
    fwd_chunk_owner: Vec<usize>,
    bwd_chunk_owner: Vec<usize>,

    // Reusable WordValues & scratch buffers (zero per-step allocations).
    fwd_chunk_node_vals: WordValues,
    fwd_chunk_owner_vals: WordValues,
    node_child_vals: WordValues,
    node_class_vals: WordValues,
    bwd_chunk_pclass_vals: WordValues,
    bwd_chunk_pnode_vals: WordValues,
    bwd_chunk_owner_vals: WordValues,
    bwd_chunk_sib_vals: Vec<WordValues>,

    node_cost_vals: WordValues,
    fwd_vals: WordValues,
    bwd_vals: WordValues,

    fwd_u32: Vec<u32>,
    bwd_u32: Vec<u32>,
    chunk_out_u32: Vec<u32>,
    through_node_u32: Vec<u32>,
}

impl SelfHostedTropicalSlackEngine {
    /// Compile all three CSR-tiled tropical `Cost` (`UMin` + `UAddSat`)
    /// manifolds **once** for `cap`.
    #[must_use]
    pub fn compile(cap: SlackCapacity) -> Self {
        assert!(cap.max_classes > 0, "max_classes must be > 0");
        assert!(cap.max_nodes > 0, "max_nodes must be > 0");
        assert!(cap.max_fwd_chunks > 0, "max_fwd_chunks must be > 0");
        assert!(cap.max_bwd_chunks > 0, "max_bwd_chunks must be > 0");
        assert!(cap.max_arity > 0, "max_arity must be > 0");
        assert!(cap.cost_lanes > 0, "cost_lanes must be > 0");

        let c_max = cap.max_classes as u32;
        let n_max = cap.max_nodes as u32;
        let fc_max = cap.max_fwd_chunks as u32;
        let bc_max = cap.max_bwd_chunks as u32;
        let tile = SLACK_CHUNK_TILE as u32;
        let arity_max = cap.max_arity as u32;
        let lanes = cap.cost_lanes as u32;
        let num_sibs = cap.max_arity.saturating_sub(1);

        let fwd_chunk_node_param = WordParam::new([tile, fc_max]);
        let fwd_chunk_owner_param = WordParam::new([1, fc_max]);
        let node_child_param = WordParam::new([arity_max, n_max + 1]);
        let node_class_param = WordParam::new([1, n_max]);
        let bwd_chunk_pclass_param = WordParam::new([tile, bc_max]);
        let bwd_chunk_pnode_param = WordParam::new([tile, bc_max]);
        let bwd_chunk_owner_param = WordParam::new([1, bc_max]);
        let bwd_chunk_sib_params: Vec<WordParam> = (0..num_sibs)
            .map(|_| WordParam::new([tile, bc_max]))
            .collect();

        let node_cost_param = WordParam::new([lanes, n_max + 1]);
        let fwd_param = WordParam::new([lanes, c_max + 1]);
        let bwd_param = WordParam::new([lanes, c_max + 1]);

        let col = Kernel::x().floor();
        let row = Kernel::y().floor();

        // 1. Forward arrival chunk step (`O(C + N/8)` chunks of fixed width 8):
        let fwd_owner = fwd_chunk_owner_param
            .at(&Kernel::constant(0.0), &row)
            .int()
            .to_real();
        let best_in_chunk = Cost::min_over(0..tile, |j| {
            let n = fwd_chunk_node_param.at(j, &row).int().to_real();
            let mut total = node_cost_param.at(&col, &n).cost();
            for a in 0..cap.max_arity {
                let ch = node_child_param
                    .at(&Kernel::constant(a as f32), &n)
                    .int()
                    .to_real();
                total = total.add(&fwd_param.at(&col, &ch).cost());
            }
            total
        });
        let fwd_kernel = fwd_param
            .at(&col, &fwd_owner)
            .cost()
            .min(&best_in_chunk)
            .bits()
            .into_kernel();
        let fwd_manifold = Manifold::compile_regions(&fwd_kernel, [lanes, fc_max], []);

        // 1b. Forward critical-path arrival chunk step (Min-Max-Plus semiring):
        //     `own +_sat umax(fwd[ch_0], ..., fwd[ch_{k-1}])`, using the exact
        //     order-reversing involution `umax(a, b) = ~umin(~a, ~b)` via
        //     `Bits::xor(&Bits::constant(u32::MAX))` + `Cost::min`. Preserves
        //     `0` as identity for empty slots and `u32::MAX` as impossible sentinel!
        let all_ones = Bits::constant(u32::MAX);
        let best_cp_in_chunk = Cost::min_over(0..tile, |j| {
            let n = fwd_chunk_node_param.at(j, &row).int().to_real();
            let own = node_cost_param.at(&col, &n).cost();
            let mut inv_max_ch = Cost::constant(u32::MAX);
            for a in 0..cap.max_arity {
                let ch = node_child_param
                    .at(&Kernel::constant(a as f32), &n)
                    .int()
                    .to_real();
                let inv_ch = fwd_param.at(&col, &ch).xor(&all_ones).cost();
                inv_max_ch = inv_max_ch.min(&inv_ch);
            }
            let max_ch = inv_max_ch.bits().xor(&all_ones).cost();
            own.add(&max_ch)
        });
        let fwd_cp_kernel = fwd_param
            .at(&col, &fwd_owner)
            .cost()
            .min(&best_cp_in_chunk)
            .bits()
            .into_kernel();
        let fwd_cp_manifold = Manifold::compile_regions(&fwd_cp_kernel, [lanes, fc_max], []);

        // 2. Backward context chunk step (`O(C + E/8)` chunks of fixed width 8):
        let bwd_owner = bwd_chunk_owner_param
            .at(&Kernel::constant(0.0), &row)
            .int()
            .to_real();
        let best_from_parents = Cost::min_over(0..tile, |k| {
            let pc = bwd_chunk_pclass_param.at(k, &row).int().to_real();
            let pn = bwd_chunk_pnode_param.at(k, &row).int().to_real();
            let mut total = bwd_param
                .at(&col, &pc)
                .cost()
                .add(&node_cost_param.at(&col, &pn).cost());
            for sib_param in &bwd_chunk_sib_params {
                let sc = sib_param.at(k, &row).int().to_real();
                total = total.add(&fwd_param.at(&col, &sc).cost());
            }
            total
        });
        let bwd_kernel = bwd_param
            .at(&col, &bwd_owner)
            .cost()
            .min(&best_from_parents)
            .bits()
            .into_kernel();
        let bwd_manifold = Manifold::compile_regions(&bwd_kernel, [lanes, bc_max], []);

        // 3. Exact per-e-node completion cost (`Cost::sum_over` + `Cost::add`):
        let cls = node_class_param
            .at(&Kernel::constant(0.0), &row)
            .int()
            .to_real();
        let own = node_cost_param.at(&col, &row).cost();
        let children_sum = Cost::sum_over(0..arity_max, |a| {
            let ch = node_child_param.at(a, &row).int().to_real();
            fwd_param.at(&col, &ch).cost()
        });
        let through_node_kernel = bwd_param
            .at(&col, &cls)
            .cost()
            .add(&own)
            .add(&children_sum)
            .bits()
            .into_kernel();
        let through_node_manifold =
            Manifold::compile_regions(&through_node_kernel, [lanes, n_max], []);

        // Pre-allocate reusable WordValues buffers with sentinel rows initialized.
        let fwd_chunk_node_vals =
            WordValues::new(&vec![n_max; SLACK_CHUNK_TILE * cap.max_fwd_chunks]);
        let fwd_chunk_owner_vals = WordValues::new(&vec![c_max; cap.max_fwd_chunks]);
        let node_child_vals = WordValues::new(&vec![c_max; cap.max_arity * (cap.max_nodes + 1)]);
        let node_class_vals = WordValues::new(&vec![c_max; cap.max_nodes]);
        let bwd_chunk_pclass_vals =
            WordValues::new(&vec![c_max; SLACK_CHUNK_TILE * cap.max_bwd_chunks]);
        let bwd_chunk_pnode_vals =
            WordValues::new(&vec![n_max; SLACK_CHUNK_TILE * cap.max_bwd_chunks]);
        let bwd_chunk_owner_vals = WordValues::new(&vec![c_max; cap.max_bwd_chunks]);
        let bwd_chunk_sib_vals = (0..num_sibs)
            .map(|_| WordValues::new(&vec![c_max; SLACK_CHUNK_TILE * cap.max_bwd_chunks]))
            .collect();

        let mut node_cost_init = vec![u32::MAX; cap.cost_lanes * (cap.max_nodes + 1)];
        for w in &mut node_cost_init[..cap.cost_lanes * cap.max_nodes] {
            *w = 0;
        }
        let node_cost_vals = WordValues::new(&node_cost_init);

        let mut fwd_init = vec![u32::MAX; cap.cost_lanes * (cap.max_classes + 1)];
        for w in &mut fwd_init[cap.cost_lanes * cap.max_classes..] {
            *w = 0;
        }
        let fwd_vals = WordValues::new(&fwd_init);
        let bwd_vals = WordValues::new(&vec![u32::MAX; cap.cost_lanes * (cap.max_classes + 1)]);

        let max_chunks = cap.max_fwd_chunks.max(cap.max_bwd_chunks);
        let fwd_u32 = vec![u32::MAX; cap.cost_lanes * cap.max_classes];
        let bwd_u32 = vec![u32::MAX; cap.cost_lanes * cap.max_classes];
        let chunk_out_u32 = vec![u32::MAX; cap.cost_lanes * max_chunks];
        let through_node_u32 = vec![u32::MAX; cap.cost_lanes * cap.max_nodes];

        Self {
            cap,
            fwd_chunk_node_param,
            fwd_chunk_owner_param,
            node_child_param,
            node_class_param,
            bwd_chunk_pclass_param,
            bwd_chunk_pnode_param,
            bwd_chunk_owner_param,
            bwd_chunk_sib_params,
            node_cost_param,
            fwd_param,
            bwd_param,
            fwd_kernel,
            fwd_cp_kernel,
            bwd_kernel,
            through_node_kernel,
            fwd_manifold,
            fwd_cp_manifold,
            bwd_manifold,
            through_node_manifold,
            loaded_classes: 0,
            loaded_nodes: 0,
            loaded_root_cid: 0,
            loaded_fwd_chunks: 0,
            loaded_bwd_chunks: 0,
            fwd_chunk_owner: Vec::with_capacity(cap.max_fwd_chunks),
            bwd_chunk_owner: Vec::with_capacity(cap.max_bwd_chunks),
            fwd_chunk_node_vals,
            fwd_chunk_owner_vals,
            node_child_vals,
            node_class_vals,
            bwd_chunk_pclass_vals,
            bwd_chunk_pnode_vals,
            bwd_chunk_owner_vals,
            bwd_chunk_sib_vals,
            node_cost_vals,
            fwd_vals,
            bwd_vals,
            fwd_u32,
            bwd_u32,
            chunk_out_u32,
            through_node_u32,
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> SlackCapacity {
        self.cap
    }

    /// Combined PR #1622 IR op counts across `fwd`, `fwd_cp`, `bwd`, and `through_node` kernels.
    #[must_use]
    pub fn ir_trace(&self) -> Pr1622OpTrace {
        let a = Pr1622OpTrace::of_kernel(&self.fwd_kernel);
        let a_cp = Pr1622OpTrace::of_kernel(&self.fwd_cp_kernel);
        let b = Pr1622OpTrace::of_kernel(&self.bwd_kernel);
        let c = Pr1622OpTrace::of_kernel(&self.through_node_kernel);
        Pr1622OpTrace {
            bit_mat_or: a.bit_mat_or + a_cp.bit_mat_or + b.bit_mat_or + c.bit_mat_or,
            bit_mat_xor: a.bit_mat_xor + a_cp.bit_mat_xor + b.bit_mat_xor + c.bit_mat_xor,
            u_add_sat: a.u_add_sat + a_cp.u_add_sat + b.u_add_sat + c.u_add_sat,
            u_min: a.u_min + a_cp.u_min + b.u_min + c.u_min,
            fold_umin: a.fold_umin + a_cp.fold_umin + b.fold_umin + c.fold_umin,
            fold_saturating_sum: a.fold_saturating_sum
                + a_cp.fold_saturating_sum
                + b.fold_saturating_sum
                + c.fold_saturating_sum,
        }
    }

    /// Resident compiled kernel entry addresses across all four manifolds
    /// (verify zero recompilation across distinct e-graphs).
    #[must_use]
    pub fn resident_entry_addrs(&self) -> Vec<usize> {
        let mut addrs = Vec::with_capacity(4);
        for m in [
            &self.fwd_manifold,
            &self.fwd_cp_manifold,
            &self.bwd_manifold,
            &self.through_node_manifold,
        ] {
            for entry in m.resident_entries() {
                addrs.push(std::ptr::from_ref(entry) as usize);
            }
        }
        addrs
    }

    /// Bind an e-graph's CSR-tiled topology into the reusable [`WordValues`]
    /// tables in place — **zero recompilation**.
    pub fn load_egraph(&mut self, bs: &BitSlicedEGraph) {
        let c_len = bs.num_classes();
        let n_len = bs.num_nodes();
        assert!(c_len <= self.cap.max_classes);
        assert!(n_len <= self.cap.max_nodes);

        let c_sentinel = self.cap.max_classes as u32;
        let n_sentinel = self.cap.max_nodes as u32;
        let num_sibs = self.cap.max_arity.saturating_sub(1);

        // 1. Pack forward e-nodes into 8-node CSR chunks (`O(C + N/8)`).
        self.fwd_chunk_owner.clear();
        for (cid, range) in bs.class_nodes.iter().enumerate() {
            let mut start = range.start;
            while start < range.end {
                let chunk_idx = self.fwd_chunk_owner.len();
                assert!(chunk_idx < self.cap.max_fwd_chunks);
                self.fwd_chunk_owner.push(cid);
                self.fwd_chunk_owner_vals.set(chunk_idx, cid as u32);
                let base = chunk_idx * SLACK_CHUNK_TILE;
                let end = (start + SLACK_CHUNK_TILE).min(range.end);
                for j in 0..SLACK_CHUNK_TILE {
                    let nid = if start + j < end {
                        (start + j) as u32
                    } else {
                        n_sentinel
                    };
                    self.fwd_chunk_node_vals.set(base + j, nid);
                }
                start = end;
            }
        }
        self.loaded_fwd_chunks = self.fwd_chunk_owner.len();

        // 2. Node -> children & node -> class + incoming `(parent_class, parent_node, siblings)` edges.
        let mut incoming: Vec<Vec<(u32, u32, Vec<u32>)>> = vec![Vec::new(); c_len];
        for n in 0..n_len {
            let pc = bs.node_class[n] as u32;
            self.node_class_vals.set(n, pc);
            let kids = &bs.children_buf[bs.node_children[n].clone()];
            assert!(kids.len() <= self.cap.max_arity);
            let base = n * self.cap.max_arity;
            for a in 0..self.cap.max_arity {
                let ch = kids.get(a).map_or(c_sentinel, |&c| c as u32);
                self.node_child_vals.set(base + a, ch);
            }
            for (slot, &child) in kids.iter().enumerate() {
                let mut sibs = Vec::with_capacity(num_sibs);
                for (other_slot, &other_ch) in kids.iter().enumerate() {
                    if other_slot != slot {
                        sibs.push(other_ch as u32);
                    }
                }
                incoming[child].push((pc, n as u32, sibs));
            }
        }
        for n in n_len..self.cap.max_nodes {
            self.node_class_vals.set(n, c_sentinel);
        }
        for n in n_len..=self.cap.max_nodes {
            let base = n * self.cap.max_arity;
            for a in 0..self.cap.max_arity {
                self.node_child_vals.set(base + a, c_sentinel);
            }
        }

        // 3. Pack incoming parent edges into 8-edge CSR chunks (`O(C + E/8)`).
        self.bwd_chunk_owner.clear();
        for (cid, edges) in incoming.iter().enumerate() {
            let mut start = 0usize;
            while start < edges.len() {
                let chunk_idx = self.bwd_chunk_owner.len();
                assert!(chunk_idx < self.cap.max_bwd_chunks);
                self.bwd_chunk_owner.push(cid);
                self.bwd_chunk_owner_vals.set(chunk_idx, cid as u32);
                let base = chunk_idx * SLACK_CHUNK_TILE;
                let end = (start + SLACK_CHUNK_TILE).min(edges.len());
                for k in 0..SLACK_CHUNK_TILE {
                    if start + k < end {
                        let (pc, pn, ref sibs) = edges[start + k];
                        self.bwd_chunk_pclass_vals.set(base + k, pc);
                        self.bwd_chunk_pnode_vals.set(base + k, pn);
                        for (s, sib_vals) in self.bwd_chunk_sib_vals.iter_mut().enumerate() {
                            let sc = sibs.get(s).copied().unwrap_or(c_sentinel);
                            sib_vals.set(base + k, sc);
                        }
                    } else {
                        self.bwd_chunk_pclass_vals.set(base + k, c_sentinel);
                        self.bwd_chunk_pnode_vals.set(base + k, n_sentinel);
                        for sib_vals in &mut self.bwd_chunk_sib_vals {
                            sib_vals.set(base + k, c_sentinel);
                        }
                    }
                }
                start = end;
            }
        }
        self.loaded_bwd_chunks = self.bwd_chunk_owner.len();

        self.loaded_classes = c_len;
        self.loaded_nodes = n_len;
        self.loaded_root_cid = bs.root_cid;
    }

    /// Solve **forward-only** tropical `(UMin, UAddSat)` optimal subtree costs
    /// for up to `cost_lanes` cost models **simultaneously** on PixelFlow's JIT
    /// (zero recompilation, zero backward/slack sweep overhead).
    pub fn solve_fwd_multi_lane(&mut self, node_costs_per_lane: &[&[u32]]) -> TropicalFwdResult {
        self.solve_fwd_inner(node_costs_per_lane, false)
    }

    /// Solve **forward-only Min-Max-Plus critical-path** optimal depths
    /// (`own +_sat max_{ch} fwd_cp[ch]`) for up to `cost_lanes` cost models
    /// **simultaneously** on PixelFlow's JIT (zero recompilation; never
    /// overflows `u32::MAX` on deeply shared DAGs).
    pub fn solve_fwd_critical_path_multi_lane(
        &mut self,
        node_costs_per_lane: &[&[u32]],
    ) -> TropicalFwdResult {
        self.solve_fwd_inner(node_costs_per_lane, true)
    }

    fn solve_fwd_inner(
        &mut self,
        node_costs_per_lane: &[&[u32]],
        critical_path: bool,
    ) -> TropicalFwdResult {
        let num_lanes = node_costs_per_lane.len();
        assert!(
            num_lanes > 0 && num_lanes <= self.cap.cost_lanes,
            "lane count {num_lanes} out of range 1..={}",
            self.cap.cost_lanes
        );
        let lanes = self.cap.cost_lanes;
        let c_len = self.loaded_classes;
        let n_len = self.loaded_nodes;

        for n in 0..n_len {
            let row = n * lanes;
            for l in 0..lanes {
                let c = node_costs_per_lane.get(l).map_or(u32::MAX, |lane| lane[n]);
                self.node_cost_vals.set(row + l, c);
            }
        }
        for n in n_len..=self.cap.max_nodes {
            let row = n * lanes;
            for l in 0..lanes {
                self.node_cost_vals.set(row + l, u32::MAX);
            }
        }

        self.fwd_u32[..c_len * lanes].fill(u32::MAX);
        for idx in 0..(c_len * lanes) {
            self.fwd_vals.set(idx, u32::MAX);
        }

        let mut fwd_iters = 0usize;
        if self.loaded_fwd_chunks > 0 {
            loop {
                fwd_iters += 1;
                if critical_path {
                    self.step_fwd_cp_chunks_once();
                } else {
                    self.step_fwd_chunks_once();
                }
                let mut changed = false;
                for (chunk_idx, &owner) in self.fwd_chunk_owner.iter().enumerate() {
                    let src_base = chunk_idx * lanes;
                    let dst_base = owner * lanes;
                    for l in 0..num_lanes {
                        let v = self.chunk_out_u32[src_base + l];
                        if v < self.fwd_u32[dst_base + l] {
                            self.fwd_u32[dst_base + l] = v;
                            self.fwd_vals.set(dst_base + l, v);
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let mut fwd_costs = Vec::with_capacity(num_lanes);
        for l in 0..num_lanes {
            let mut lane_fwd = Vec::with_capacity(c_len);
            for cid in 0..c_len {
                lane_fwd.push(self.fwd_u32[cid * lanes + l]);
            }
            fwd_costs.push(lane_fwd);
        }

        TropicalFwdResult {
            fwd_costs,
            fwd_iters,
        }
    }

    /// Solve forward arrival, backward context, and exact per-class / per-node
    /// slack for up to `cost_lanes` cost models **simultaneously** on PixelFlow's
    /// JIT using `Cost` (`UMin` + `UAddSat`).
    pub fn solve_slack_multi_lane(
        &mut self,
        node_costs_per_lane: &[&[u32]],
    ) -> TropicalSlackResult {
        let num_lanes = node_costs_per_lane.len();
        assert!(
            num_lanes > 0 && num_lanes <= self.cap.cost_lanes,
            "lane count {num_lanes} out of range 1..={}",
            self.cap.cost_lanes
        );
        let lanes = self.cap.cost_lanes;
        let c_len = self.loaded_classes;
        let n_len = self.loaded_nodes;

        // 1. Bind per-lane e-node own costs (sentinel row `max_nodes` stays `u32::MAX`).
        for n in 0..n_len {
            let row = n * lanes;
            for l in 0..lanes {
                let c = node_costs_per_lane.get(l).map_or(u32::MAX, |lane| lane[n]);
                self.node_cost_vals.set(row + l, c);
            }
        }
        for n in n_len..=self.cap.max_nodes {
            let row = n * lanes;
            for l in 0..lanes {
                self.node_cost_vals.set(row + l, u32::MAX);
            }
        }

        // 2. Forward arrival fixed point (`O(C + N/8)` chunks per sweep).
        self.fwd_u32[..c_len * lanes].fill(u32::MAX);
        for idx in 0..(c_len * lanes) {
            self.fwd_vals.set(idx, u32::MAX);
        }

        let mut fwd_iters = 0usize;
        if self.loaded_fwd_chunks > 0 {
            loop {
                fwd_iters += 1;
                self.step_fwd_chunks_once();
                let mut changed = false;
                for (chunk_idx, &owner) in self.fwd_chunk_owner.iter().enumerate() {
                    let src_base = chunk_idx * lanes;
                    let dst_base = owner * lanes;
                    for l in 0..num_lanes {
                        let v = self.chunk_out_u32[src_base + l];
                        if v < self.fwd_u32[dst_base + l] {
                            self.fwd_u32[dst_base + l] = v;
                            self.fwd_vals.set(dst_base + l, v);
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        // 3. Backward context fixed point (`O(C + E/8)` chunks per sweep).
        self.bwd_u32[..c_len * lanes].fill(u32::MAX);
        for l in 0..num_lanes {
            self.bwd_u32[self.loaded_root_cid * lanes + l] = 0;
        }
        for (idx, &v) in self.bwd_u32[..c_len * lanes].iter().enumerate() {
            self.bwd_vals.set(idx, v);
        }

        let mut bwd_iters = 0usize;
        if self.loaded_bwd_chunks > 0 {
            loop {
                bwd_iters += 1;
                self.step_bwd_chunks_once();
                let mut changed = false;
                for (chunk_idx, &owner) in self.bwd_chunk_owner.iter().enumerate() {
                    let src_base = chunk_idx * lanes;
                    let dst_base = owner * lanes;
                    for l in 0..num_lanes {
                        let v = self.chunk_out_u32[src_base + l];
                        if v < self.bwd_u32[dst_base + l] {
                            self.bwd_u32[dst_base + l] = v;
                            self.bwd_vals.set(dst_base + l, v);
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        // 4. Exact per-e-node completion cost (`bwd[cls] +_sat own +_sat Σ fwd[ch]`) in ONE JIT pass.
        self.eval_through_node_once();

        // 5. Unpack per-lane results and compute exact slacks.
        let mut out_lanes = Vec::with_capacity(num_lanes);
        for l in 0..num_lanes {
            let mut fwd_cost = Vec::with_capacity(c_len);
            let mut bwd_cost = Vec::with_capacity(c_len);
            let mut through_class = Vec::with_capacity(c_len);
            for cid in 0..c_len {
                let f = self.fwd_u32[cid * lanes + l];
                let b = self.bwd_u32[cid * lanes + l];
                fwd_cost.push(f);
                bwd_cost.push(b);
                through_class.push(b.saturating_add(f));
            }
            let opt_root_cost = fwd_cost[self.loaded_root_cid];
            let class_slack = through_class
                .iter()
                .map(|&t| {
                    if t == u32::MAX || opt_root_cost == u32::MAX {
                        u32::MAX
                    } else {
                        t.saturating_sub(opt_root_cost)
                    }
                })
                .collect();

            let mut through_node = Vec::with_capacity(n_len);
            let mut node_slack = Vec::with_capacity(n_len);
            for n in 0..n_len {
                let t = self.through_node_u32[n * lanes + l];
                through_node.push(t);
                node_slack.push(if t == u32::MAX || opt_root_cost == u32::MAX {
                    u32::MAX
                } else {
                    t.saturating_sub(opt_root_cost)
                });
            }

            out_lanes.push(TropicalSlackLane {
                fwd_cost,
                bwd_cost,
                through_class,
                class_slack,
                through_node,
                node_slack,
                opt_root_cost,
            });
        }

        TropicalSlackResult {
            lanes: out_lanes,
            fwd_iters,
            bwd_iters,
        }
    }

    fn step_fwd_chunks_once(&mut self) {
        let region = PlaneRegion::rows(self.cap.cost_lanes, 0, self.loaded_fwd_chunks);
        let bindings = [
            self.fwd_chunk_node_param
                .snapshot(&self.fwd_chunk_node_vals),
            self.fwd_chunk_owner_param
                .snapshot(&self.fwd_chunk_owner_vals),
            self.node_child_param.snapshot(&self.node_child_vals),
            self.node_cost_param.snapshot(&self.node_cost_vals),
            self.fwd_param.snapshot(&self.fwd_vals),
        ];
        self.fwd_manifold.with_inputs(&bindings).collapse_int_rows(
            region,
            &mut self.chunk_out_u32,
            self.cap.cost_lanes,
        );
    }

    fn step_fwd_cp_chunks_once(&mut self) {
        let region = PlaneRegion::rows(self.cap.cost_lanes, 0, self.loaded_fwd_chunks);
        let bindings = [
            self.fwd_chunk_node_param
                .snapshot(&self.fwd_chunk_node_vals),
            self.fwd_chunk_owner_param
                .snapshot(&self.fwd_chunk_owner_vals),
            self.node_child_param.snapshot(&self.node_child_vals),
            self.node_cost_param.snapshot(&self.node_cost_vals),
            self.fwd_param.snapshot(&self.fwd_vals),
        ];
        self.fwd_cp_manifold
            .with_inputs(&bindings)
            .collapse_int_rows(region, &mut self.chunk_out_u32, self.cap.cost_lanes);
    }

    fn step_bwd_chunks_once(&mut self) {
        let region = PlaneRegion::rows(self.cap.cost_lanes, 0, self.loaded_bwd_chunks);
        let mut bindings = Vec::with_capacity(6 + self.bwd_chunk_sib_params.len());
        bindings.push(
            self.bwd_chunk_pclass_param
                .snapshot(&self.bwd_chunk_pclass_vals),
        );
        bindings.push(
            self.bwd_chunk_pnode_param
                .snapshot(&self.bwd_chunk_pnode_vals),
        );
        bindings.push(
            self.bwd_chunk_owner_param
                .snapshot(&self.bwd_chunk_owner_vals),
        );
        bindings.push(self.node_cost_param.snapshot(&self.node_cost_vals));
        bindings.push(self.fwd_param.snapshot(&self.fwd_vals));
        bindings.push(self.bwd_param.snapshot(&self.bwd_vals));
        for (p, v) in self
            .bwd_chunk_sib_params
            .iter()
            .zip(self.bwd_chunk_sib_vals.iter())
        {
            bindings.push(p.snapshot(v));
        }
        self.bwd_manifold.with_inputs(&bindings).collapse_int_rows(
            region,
            &mut self.chunk_out_u32,
            self.cap.cost_lanes,
        );
    }

    fn eval_through_node_once(&mut self) {
        let region = PlaneRegion::rows(self.cap.cost_lanes, 0, self.loaded_nodes);
        let bindings = [
            self.node_class_param.snapshot(&self.node_class_vals),
            self.node_child_param.snapshot(&self.node_child_vals),
            self.node_cost_param.snapshot(&self.node_cost_vals),
            self.fwd_param.snapshot(&self.fwd_vals),
            self.bwd_param.snapshot(&self.bwd_vals),
        ];
        self.through_node_manifold
            .with_inputs(&bindings)
            .collapse_int_rows(region, &mut self.through_node_u32, self.cap.cost_lanes);
    }
}

/// Exact scalar tropical `(min, saturating_add)` slack reference for bit-exact
/// parity verification against [`SelfHostedTropicalSlackEngine`].
#[must_use]
pub fn scalar_tropical_slack(bs: &BitSlicedEGraph, node_costs: &[u32]) -> TropicalSlackLane {
    let c_len = bs.num_classes();
    let n_len = bs.num_nodes();
    assert_eq!(node_costs.len(), n_len);

    // 1. Forward arrival fixed point.
    let mut fwd_cost = vec![u32::MAX; c_len];
    loop {
        let mut changed = false;
        for n in 0..n_len {
            let cid = bs.node_class[n];
            let mut sum = node_costs[n];
            for &ch in &bs.children_buf[bs.node_children[n].clone()] {
                sum = sum.saturating_add(fwd_cost[ch]);
            }
            if sum < fwd_cost[cid] {
                fwd_cost[cid] = sum;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 2. Backward context fixed point.
    let mut bwd_cost = vec![u32::MAX; c_len];
    bwd_cost[bs.root_cid] = 0;
    loop {
        let mut changed = false;
        for n in 0..n_len {
            let pc = bs.node_class[n];
            let pb = bwd_cost[pc];
            if pb == u32::MAX {
                continue;
            }
            let kids = &bs.children_buf[bs.node_children[n].clone()];
            let base = pb.saturating_add(node_costs[n]);
            for (slot, &child) in kids.iter().enumerate() {
                let mut cand = base;
                for (other_slot, &other_ch) in kids.iter().enumerate() {
                    if other_slot != slot {
                        cand = cand.saturating_add(fwd_cost[other_ch]);
                    }
                }
                if cand < bwd_cost[child] {
                    bwd_cost[child] = cand;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let opt_root_cost = fwd_cost[bs.root_cid];
    let through_class: Vec<u32> = (0..c_len)
        .map(|c| bwd_cost[c].saturating_add(fwd_cost[c]))
        .collect();
    let class_slack: Vec<u32> = through_class
        .iter()
        .map(|&t| {
            if t == u32::MAX || opt_root_cost == u32::MAX {
                u32::MAX
            } else {
                t.saturating_sub(opt_root_cost)
            }
        })
        .collect();

    let mut through_node = Vec::with_capacity(n_len);
    let mut node_slack = Vec::with_capacity(n_len);
    for n in 0..n_len {
        let mut sum = bwd_cost[bs.node_class[n]].saturating_add(node_costs[n]);
        for &ch in &bs.children_buf[bs.node_children[n].clone()] {
            sum = sum.saturating_add(fwd_cost[ch]);
        }
        through_node.push(sum);
        node_slack.push(if sum == u32::MAX || opt_root_cost == u32::MAX {
            u32::MAX
        } else {
            sum.saturating_sub(opt_root_cost)
        });
    }

    TropicalSlackLane {
        fwd_cost,
        bwd_cost,
        through_class,
        class_slack,
        through_node,
        node_slack,
        opt_root_cost,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{ExprArena, LatticeShape};
    use pixelflow_search::egraph::{CostModel, EGraph, Extraction, Optimizer, Vocabulary, insert};

    #[test]
    fn gate1_ir_op_trace_emits_all_four_pr1622_primitives() {
        let reach = SelfHostedBitMatrixReachability::compile(BitMatrixCapacity {
            max_blocks: 2,
            max_block_in_deg: 2,
            word_lanes: 4,
        });
        let or_tr = reach.or_ir_trace();
        let xor_tr = reach.xor_control_ir_trace();
        assert!(
            or_tr.bit_mat_or > 0,
            "reachability kernel must emit BitMatOr: {or_tr:?}"
        );
        assert_eq!(
            or_tr.bit_mat_xor, 0,
            "reachability kernel must NOT emit BitMatXor"
        );
        assert!(
            xor_tr.bit_mat_xor > 0,
            "XOR control must emit BitMatXor: {xor_tr:?}"
        );

        let slack = SelfHostedTropicalSlackEngine::compile(SlackCapacity {
            max_classes: 8,
            max_nodes: 16,
            max_fwd_chunks: 4,
            max_bwd_chunks: 4,
            max_arity: 3,
            cost_lanes: 4,
        });
        let sl_tr = slack.ir_trace();
        assert!(
            sl_tr.u_add_sat > 0,
            "slack kernels must emit UAddSat: {sl_tr:?}"
        );
        assert!(sl_tr.u_min > 0, "slack kernels must emit UMin: {sl_tr:?}");
        assert!(
            sl_tr.fold_umin > 0,
            "slack kernels must emit Monoid::UMIN fold: {sl_tr:?}"
        );
        assert!(
            sl_tr.fold_saturating_sum > 0,
            "slack kernels must emit Monoid::SATURATING_SUM fold: {sl_tr:?}"
        );
    }

    #[test]
    fn gate2_bitmatrix_or_vs_xor_diamond_and_2048_cases() {
        let mut engine = SelfHostedBitMatrixReachability::compile(BitMatrixCapacity {
            max_blocks: 4,
            max_block_in_deg: 4,
            word_lanes: 4,
        });

        // Explicit 4-node diamond: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3.
        // At 2 hops from node 0: OR reaches node 3 (1 | 1 = 1), XOR cancels it (1 ^ 1 = 0)!
        let diamond_edges = [(0, 1), (0, 2), (1, 3), (2, 3)];
        engine.load_directed_graph(4, &diamond_edges);
        let hop2_or = engine.multi_hop_step(&[&[0]], 2, false);
        let hop2_xor = engine.multi_hop_step(&[&[0]], 2, true);
        assert!(
            hop2_or[0][3],
            "or_of_ands must keep diamond target reachable"
        );
        assert!(
            !hop2_xor[0][3],
            "xor_of_ands must cancel two equal-length paths"
        );

        // 2,048 randomized directed graphs (8..=24 nodes, multi-block, cycles, diamonds):
        // verify 100% bit-exact agreement with scalar BFS AND count 2-hop OR-vs-XOR cancellations.
        let mut rng: u64 = 0x1622_0000_2048_CAFE;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut xor_disagreements = 0usize;
        for case in 0..2048usize {
            let n = 8 + (next_u64() as usize % 17); // 8..=24 nodes (1..=3 blocks)
            let edge_count = n + (next_u64() as usize % (n * 2));
            let mut edges = Vec::with_capacity(edge_count);
            for _ in 0..edge_count {
                let u = (next_u64() as usize) % n;
                let v = (next_u64() as usize) % n;
                edges.push((u, v));
            }
            engine.load_directed_graph(n, &edges);

            let s0 = (next_u64() as usize) % n;
            let s1 = (next_u64() as usize) % n;
            let (reach_jit, _) = engine.solve_multi_seed(&[&[s0], &[s1]]);
            let ref0 = scalar_reachability(n, &edges, &[s0]);
            let ref1 = scalar_reachability(n, &edges, &[s1]);
            assert_eq!(
                reach_jit[0], ref0,
                "reachability mismatch on case {case} seed 0"
            );
            assert_eq!(
                reach_jit[1], ref1,
                "reachability mismatch on case {case} seed 1"
            );

            // Compare 2-hop OR vs XOR on seed 0.
            let h2_or = engine.multi_hop_step(&[&[s0]], 2, false);
            let h2_xor = engine.multi_hop_step(&[&[s0]], 2, true);
            if h2_or[0] != h2_xor[0] {
                xor_disagreements += 1;
            }
        }
        assert!(
            xor_disagreements > 100,
            "expected hundreds of diamond XOR path cancellations across 2,048 cases, got {xor_disagreements}"
        );
    }

    #[test]
    fn gate3_bitmatrix_reachability_zero_recompile_on_real_egraphs() {
        let build_graph = |mul_factor: f32| -> (CompactGraphView, Vec<usize>) {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let c1 = a.push_const(mul_factor);
            let c2 = a.push_const(0.25);
            let s = a.push_binary(OpKind::Add, x, y);
            let p1 = a.push_binary(OpKind::Mul, s, c1);
            let p2 = a.push_binary(OpKind::Mul, s, c2);
            let r = a.push_binary(OpKind::Add, p1, p2);
            let mut opt = Optimizer::production().for_lattice(LatticeShape::new([16, 16]));
            let mut eg = opt.egraph();
            let rc = insert(a.term(r), &mut eg, Vocabulary::Runtime).unwrap();
            let _ = opt.run(&mut eg, rc);
            let g = eg.into_graph();
            let view = CompactGraphView::try_from_egraph(&g, rc, Vec::new()).unwrap();
            let sig = view.deterministic_acyclic_completion();
            (view, sig)
        };

        let (v1, s1) = build_graph(0.5);
        let (v2, s2) = build_graph(1.75);
        let max_blocks = v1.num_classes().max(v2.num_classes()).div_ceil(8).max(1);

        let mut engine = SelfHostedBitMatrixReachability::compile(BitMatrixCapacity {
            max_blocks,
            max_block_in_deg: max_blocks.max(4),
            word_lanes: 4,
        });
        let addrs_before = engine.resident_entry_addrs();
        assert!(!addrs_before.is_empty());

        for (view, sig) in [(&v1, &s1), (&v2, &s2)] {
            engine.load_egraph_extraction(view, sig);
            let (reach_jit, _) = engine.solve_multi_seed(&[&[view.root_cid]]);
            let mut edges = Vec::new();
            for (cid, &nidx) in sig.iter().enumerate() {
                for &ch in &view.class_nodes[cid][nidx].1 {
                    edges.push((cid, ch));
                }
            }
            let reach_ref = scalar_reachability(view.num_classes(), &edges, &[view.root_cid]);
            assert_eq!(reach_jit[0], reach_ref);
        }

        assert_eq!(
            addrs_before,
            engine.resident_entry_addrs(),
            "switching e-graphs must perform zero recompilation"
        );
    }

    #[test]
    fn gate4_tropical_slack_saturation_cycles_and_multi_lane_cost_models() {
        // Real e-graph with cycles + sharing + multiple alternatives.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c1 = a.push_const(0.5);
        let c2 = a.push_const(0.25);
        let s = a.push_binary(OpKind::Add, x, y);
        let t1 = a.push_binary(OpKind::Mul, s, c1);
        let t2 = a.push_binary(OpKind::Mul, s, c2);
        let root = a.push_binary(OpKind::Add, t1, t2);

        let mut opt = Optimizer::production().for_lattice(LatticeShape::new([16, 16]));
        let mut eg = opt.egraph();
        let rc = insert(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, rc);
        let g = eg.into_graph();
        let prior = CostModel::latency_prior();
        let bs = BitSlicedEGraph::from_egraph(&g, rc, &prior);
        let n_len = bs.num_nodes();

        // 4 distinct cost models evaluated SIMULTANEOUSLY across 4 lanes:
        //   Lane 0: LatencyPrior
        //   Lane 1: Unit op cost (1 per non-leaf, 0 per leaf)
        //   Lane 2: Near-u32::MAX saturation stress (u32::MAX / 2 + 17 -> MUST saturate to u32::MAX, never wrap!)
        //   Lane 3: Random per-node costs in 0..50
        let mut c_prior = vec![0u32; n_len];
        let mut c_unit = vec![0u32; n_len];
        let mut c_sat = vec![0u32; n_len];
        let mut c_rand = vec![0u32; n_len];
        for n in 0..n_len {
            let cid = bs.node_class[n];
            let local_idx = n - bs.class_nodes[cid].start;
            let orig_c = bs.orig_class[cid];
            let node = g.nodes(orig_c).nth(local_idx).unwrap();
            let op_cost = match node {
                pixelflow_search::egraph::ENode::Op { op, .. } => prior.cost(*op) as u32,
                _ => 0,
            };
            c_prior[n] = op_cost;
            c_unit[n] = u32::from(op_cost > 0);
            c_sat[n] = if op_cost > 0 { u32::MAX / 2 + 17 } else { 0 };
            c_rand[n] = ((n as u32).wrapping_mul(2_654_435_761) >> 26) + u32::from(op_cost > 0);
        }

        let cap = SlackCapacity::for_egraphs(&[&bs], 4);
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);
        engine.load_egraph(&bs);
        let res = engine.solve_slack_multi_lane(&[&c_prior, &c_unit, &c_sat, &c_rand]);

        for (lane_idx, costs) in [
            c_prior.as_slice(),
            c_unit.as_slice(),
            c_sat.as_slice(),
            c_rand.as_slice(),
        ]
        .into_iter()
        .enumerate()
        {
            let expected = scalar_tropical_slack(&bs, costs);
            assert_eq!(
                res.lanes[lane_idx], expected,
                "tropical slack mismatch on lane {lane_idx}"
            );
        }

        // Verify Lane 2 actually hit u32::MAX saturation without wrapping to a tiny number!
        assert_eq!(res.lanes[2].opt_root_cost, u32::MAX);

        // Verify every e-node chosen by optimal DP on Lane 0 has exact slack == 0?
        // Note: DP ties with critical path, while opt_root_cost matches exact min-plus DP tree cost!
        let dp_ex = Extraction::from_dp(&g, rc, &prior);
        fn tree_cost(
            g: &EGraph,
            ex: &Extraction<'_>,
            c: pixelflow_search::egraph::EClassId,
            prior: &CostModel,
        ) -> u32 {
            let canon = g.find(c);
            let nidx = ex.choice(canon).unwrap();
            let node = g.nodes(canon).nth(nidx).unwrap();
            let mut cost = match node {
                pixelflow_search::egraph::ENode::Op { op, .. } => prior.cost(*op) as u32,
                _ => 0,
            };
            for ch in node.children() {
                cost = cost.saturating_add(tree_cost(g, ex, ch, prior));
            }
            cost
        }
        let root_dp_cost = tree_cost(&g, &dp_ex, rc, &prior);
        assert_eq!(res.lanes[0].opt_root_cost, root_dp_cost);
    }

    #[test]
    fn gate5_tropical_slack_zero_recompile_across_two_egraphs() {
        let prior = CostModel::latency_prior();
        let make_bs = |scale: f32| -> (EGraph, BitSlicedEGraph) {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let c = a.push_const(scale);
            let t = a.push_binary(OpKind::Mul, x, c);
            let r = a.push_binary(OpKind::Add, t, y);
            let mut opt = Optimizer::production().for_lattice(LatticeShape::new([16, 16]));
            let mut eg = opt.egraph();
            let rc = insert(a.term(r), &mut eg, Vocabulary::Runtime).unwrap();
            let _ = opt.run(&mut eg, rc);
            let g = eg.into_graph();
            let bs = BitSlicedEGraph::from_egraph(&g, rc, &prior);
            (g, bs)
        };

        let (g1, bs1) = make_bs(0.5);
        let (g2, bs2) = make_bs(2.0);
        let cap = SlackCapacity::for_egraphs(&[&bs1, &bs2], 2);
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);
        let addrs_before = engine.resident_entry_addrs();
        assert_eq!(addrs_before.len(), 4);

        for (g, bs) in [(&g1, &bs1), (&g2, &bs2)] {
            let costs: Vec<u32> = (0..bs.num_nodes())
                .map(|n| {
                    let cid = bs.node_class[n];
                    let local_idx = n - bs.class_nodes[cid].start;
                    let orig_c = bs.orig_class[cid];
                    let node = g.nodes(orig_c).nth(local_idx).unwrap();
                    match node {
                        pixelflow_search::egraph::ENode::Op { op, .. } => prior.cost(*op) as u32,
                        _ => 0,
                    }
                })
                .collect();
            let unit: Vec<u32> = costs.iter().map(|&c| u32::from(c > 0)).collect();
            engine.load_egraph(bs);
            let res = engine.solve_slack_multi_lane(&[&costs, &unit]);
            assert_eq!(res.lanes[0], scalar_tropical_slack(bs, &costs));
            assert_eq!(res.lanes[1], scalar_tropical_slack(bs, &unit));
        }

        assert_eq!(
            addrs_before,
            engine.resident_entry_addrs(),
            "switching e-graphs in tropical slack engine must perform zero recompilation"
        );
    }

    #[test]
    fn gate6_tropical_critical_path_parity_and_deep_dag_no_overflow() {
        // Build a 36-level shared diamond DAG (`2^36 = 6.87e10 > u32::MAX` tree paths!).
        // Min-Sum tree cost MUST saturate `u32::MAX` even at weight=1, while
        // self-hosted Min-Max-Plus critical path MUST compute exact depth `37`!
        let mut a = ExprArena::new();
        let mut cur = a.push_var(0);
        for _ in 0..36 {
            cur = a.push_binary(OpKind::Add, cur, cur);
        }
        let mut eg = EGraph::new();
        let rc = insert(a.term(cur), &mut eg, Vocabulary::Runtime).unwrap();
        let prior = CostModel::latency_prior();
        let bs = BitSlicedEGraph::from_egraph(&eg, rc, &prior);

        let cap = SlackCapacity::for_egraphs(&[&bs], 2);
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);
        engine.load_egraph(&bs);

        let unit = vec![1u32; bs.num_nodes()];
        let weighted: Vec<u32> = (0..bs.num_nodes()).map(|n| 1 + (n as u32 % 5)).collect();

        // Additive Min-Sum saturates `u32::MAX` on `2^36` tree paths:
        let sum_res = engine.solve_fwd_multi_lane(&[&unit, &weighted]);
        assert_eq!(sum_res.fwd_costs[0][bs.root_cid], u32::MAX);

        // Self-hosted Min-Max-Plus critical path stays completely finite & bit-exact!
        let cp_res = engine.solve_fwd_critical_path_multi_lane(&[&unit, &weighted]);
        let ref0 = scalar_tropical_critical_path(&bs, &unit);
        let ref1 = scalar_tropical_critical_path(&bs, &weighted);
        assert_eq!(cp_res.fwd_costs[0], ref0);
        assert_eq!(cp_res.fwd_costs[1], ref1);
        assert_eq!(cp_res.fwd_costs[0][bs.root_cid], 37);
        assert!(cp_res.fwd_costs[1][bs.root_cid] < u32::MAX);

        let inc = vec![0usize; bs.num_classes()];
        let sigma = extract_argmin_sigma_critical_path(&bs, &cp_res.fwd_costs[1], &weighted, &inc)
            .expect("critical-path argmin must succeed on deep shared DAG");
        assert_eq!(sigma.len(), bs.num_classes());
    }
}
