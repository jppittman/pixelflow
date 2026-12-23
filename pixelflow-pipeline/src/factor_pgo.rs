//! Backprop PGO v2 (Experiment 1): learning representations directly from
//! polynomial / expression DAG factorizations.
//!
//! Instead of hand-engineering performance features (critical-path depth,
//! register pressure, spill counts), [`RecursiveDagEncoder`] evaluates a
//! learned recursive algebra bottom-up over an [`ExprArena`] DAG, accumulates
//! node embeddings across unique DAG nodes (an NNUE-style accumulator), and
//! trains end-to-end by exact reverse-mode backpropagation on paired JIT
//! execution measurements.
//!
//! Includes three baselines for apples-to-apples comparison on held-out
//! expression families:
//! - [`op_count`]: naive reachable non-leaf op count.
//! - [`latency_prior_cost`]: PixelFlow's production additive
//!   [`latency_prior_cycles`] sum over unique DAG nodes.
//! - [`LearnedOpWeights`]: learned linear per-op weights (`wᵀ counts`, the
//!   fixed-schedule additive `vᵀ M w` baseline) trained on the same paired
//!   measurements.

use std::cell::RefCell;
use std::collections::HashMap;

use pixelflow_ir::arena::UniformDecl;
use pixelflow_ir::kind::OpMap;
use pixelflow_ir::{ExprArena, ExprData, ExprId, Kernel, KernelKey, OpKind};
use pixelflow_search::egraph::{CostModel, FactorCostModel};

use crate::poly::{PolyForm, build as build_poly};

/// Embedding width `D` for each DAG node.
pub const EMBED_DIM: usize = 16;

/// Hidden width `H` for the readout MLP.
pub const READOUT_HIDDEN: usize = 16;

/// Number of coordinate/var leaf slots (`X = 0`, `Y = 1`, plus two spare).
const VAR_SLOTS: usize = 4;

/// Raw numeric features extracted from a scalar literal (no perf heuristics).
const CONST_FEATS: usize = 4;

/// Fixed scale on the DAG sum accumulator so readout pre-activations stay
/// well-conditioned across DAGs of 5..60 nodes.
const ACC_SCALE: f32 = 1.0 / 16.0;

/// Dense index table mapping every `OpKind` to `0..op_vocab_size()`.
pub struct OpVocab {
    to_idx: OpMap<usize>,
    count: usize,
}

impl OpVocab {
    /// Build the canonical dense index table from `OpKind::all()`.
    #[must_use]
    pub fn build() -> Self {
        let mut idx = 0usize;
        let to_idx = OpMap::from_fn(|_| {
            let cur = idx;
            idx += 1;
            cur
        });
        Self { to_idx, count: idx }
    }

    /// Number of distinct `OpKind` variants.
    #[must_use]
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether the vocabulary is empty (always false).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Dense index for `op`.
    #[inline]
    #[must_use]
    pub fn index(&self, op: OpKind) -> usize {
        self.to_idx[op]
    }
}

/// Tag for a single node in a [`FactorDag`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NodeTag {
    /// Coordinate or binder variable.
    Var(u8),
    /// Runtime uniform parameter (`ExprData::Param(slot)`).
    Param(u8),
    /// Lattice-invariant runtime uniform (`ExprData::Uniform(id)` / `ENode::Uniform(decl)`).
    Uniform(UniformDecl),
    /// Scalar real constant literal (`Lit::Real`).
    Const(f32),
    /// 32-bit word constant literal (`Lit::Int`).
    Int(i32),
    /// Boolean mask constant literal (`Lit::Mask`).
    Mask(bool),
    /// Primitive IR operation.
    Op(OpKind),
    /// Opaque named kernel (`ExprData::Ref` or `ExprData::Apply`), evaluated
    /// through the exact same interface as primitive IR ops.
    Kernel(KernelKey),
}

/// One node in topological (children-before-parents) order.
#[derive(Clone, Debug)]
pub struct FactorNode {
    /// Operator or leaf identity.
    pub tag: NodeTag,
    /// Indices of child nodes in [`FactorDag::nodes`] (always `< self_idx`).
    pub children: Vec<usize>,
    /// Number of parent edges in the reachable DAG referencing this node.
    pub fanout: usize,
}

/// Reachable expression DAG extracted from `(ExprArena, ExprId)` in
/// topological order (leaves first, root last).
#[derive(Clone, Debug)]
pub struct FactorDag {
    /// Nodes in bottom-up topological order; the root is `nodes.len() - 1`.
    pub nodes: Vec<FactorNode>,
    /// Reachable opaque callee kernels referenced by `NodeTag::Kernel(key)`.
    pub callees: HashMap<KernelKey, FactorDag>,
}

impl FactorDag {
    /// Extract the reachable DAG rooted at `root` from `arena` in post-order
    /// (children strictly before parents).
    #[must_use]
    pub fn from_arena(arena: &ExprArena, root: ExprId) -> Self {
        fn visit(
            arena: &ExprArena,
            eid: ExprId,
            id_to_idx: &mut HashMap<ExprId, usize>,
            nodes: &mut Vec<FactorNode>,
            callees: &mut HashMap<KernelKey, FactorDag>,
        ) -> usize {
            if let Some(&idx) = id_to_idx.get(&eid) {
                return idx;
            }
            let node = arena.at(eid);
            let tag = match node.get() {
                ExprData::Var(v) => NodeTag::Var(*v),
                ExprData::Param(p) => NodeTag::Param(*p),
                ExprData::Uniform(u) => NodeTag::Uniform(arena.uniforms()[u.0 as usize]),
                ExprData::Const(pixelflow_ir::Lit::Real(v)) => NodeTag::Const(*v),
                ExprData::Const(pixelflow_ir::Lit::Int(v)) => NodeTag::Int(*v),
                ExprData::Const(pixelflow_ir::Lit::Mask(b)) => NodeTag::Mask(*b),
                ExprData::Op(op) => NodeTag::Op(*op),
                ExprData::Ref(kref) | ExprData::Apply(kref) => {
                    let key = kref.key();
                    callees.entry(key).or_insert_with(|| {
                        let mut sub_arena = ExprArena::new();
                        let sub_root = sub_arena.splice_term(kref.kernel().term());
                        FactorDag::from_arena(&sub_arena, sub_root)
                    });
                    NodeTag::Kernel(key)
                }
                _ => NodeTag::Op(node.get().kind()),
            };
            let child_ids: Vec<ExprId> = node.children().map(|c| arena.id_of(c)).collect();
            let mut children = Vec::with_capacity(child_ids.len());
            for cid in child_ids {
                let cidx = visit(arena, cid, id_to_idx, nodes, callees);
                nodes[cidx].fanout += 1;
                children.push(cidx);
            }
            let my_idx = nodes.len();
            id_to_idx.insert(eid, my_idx);
            nodes.push(FactorNode {
                tag,
                children,
                fanout: 0,
            });
            my_idx
        }

        let mut id_to_idx: HashMap<ExprId, usize> = HashMap::new();
        let mut nodes: Vec<FactorNode> = Vec::new();
        let mut callees: HashMap<KernelKey, FactorDag> = HashMap::new();
        visit(arena, root, &mut id_to_idx, &mut nodes, &mut callees);
        Self { nodes, callees }
    }

    /// Count of unique reachable non-leaf operation nodes (including callee bodies).
    #[must_use]
    pub fn op_count(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| match n.tag {
                NodeTag::Op(_) => 1,
                NodeTag::Kernel(k) => self.callees.get(&k).map_or(1, FactorDag::op_count),
                NodeTag::Var(_)
                | NodeTag::Param(_)
                | NodeTag::Uniform(_)
                | NodeTag::Const(_)
                | NodeTag::Int(_)
                | NodeTag::Mask(_) => 0,
            })
            .sum()
    }

    /// Sum of PixelFlow's production `CostModel::latency_prior()` over unique
    /// reachable operation nodes (including callee bodies).
    #[must_use]
    pub fn latency_prior_cost(&self) -> f32 {
        let model = CostModel::latency_prior();
        self.nodes
            .iter()
            .map(|n| match n.tag {
                NodeTag::Op(op) => model.cost(op) as f32,
                NodeTag::Kernel(k) => self
                    .callees
                    .get(&k)
                    .map_or(0.0, FactorDag::latency_prior_cost),
                NodeTag::Var(_)
                | NodeTag::Param(_)
                | NodeTag::Uniform(_)
                | NodeTag::Const(_)
                | NodeTag::Int(_)
                | NodeTag::Mask(_) => 0.0,
            })
            .sum()
    }

    /// Sparse `(op_idx, count)` histogram for additive linear baselines.
    #[must_use]
    pub fn op_histogram(&self, vocab: &OpVocab) -> Vec<(usize, f32)> {
        fn accum(dag: &FactorDag, vocab: &OpVocab, counts: &mut [f32]) {
            for n in &dag.nodes {
                match n.tag {
                    NodeTag::Op(op) => counts[vocab.index(op)] += 1.0,
                    NodeTag::Var(_) => counts[vocab.index(OpKind::Var)] += 1.0,
                    NodeTag::Param(_) => counts[vocab.index(OpKind::Param)] += 1.0,
                    NodeTag::Uniform(_) => counts[vocab.index(OpKind::Uniform)] += 1.0,
                    NodeTag::Const(_) | NodeTag::Int(_) | NodeTag::Mask(_) => {
                        counts[vocab.index(OpKind::Const)] += 1.0
                    }
                    NodeTag::Kernel(k) => {
                        if let Some(sub) = dag.callees.get(&k) {
                            accum(sub, vocab, counts);
                        }
                    }
                }
            }
        }
        let mut counts = vec![0.0f32; vocab.len()];
        accum(self, vocab, &mut counts);
        counts
            .into_iter()
            .enumerate()
            .filter(|&(_, c)| c > 0.0)
            .collect()
    }
}

/// Returns true when the physical binary operation is symmetric in its two
/// operands (Handoff III §5.3).
#[inline]
fn is_commutative_binary(op: OpKind) -> bool {
    matches!(
        op,
        OpKind::Add
            | OpKind::Mul
            | OpKind::Min
            | OpKind::Max
            | OpKind::BitAnd
            | OpKind::BitOr
            | OpKind::IAdd
    )
}

/// Raw numeric features for a constant literal (no hand-authored perf rules).
#[inline]
fn raw_const_feats(c: f32) -> [f32; CONST_FEATS] {
    let clamped = c.clamp(-10.0, 10.0) * 0.1;
    let log_mag = (c.abs() + 1e-6).ln() * 0.1;
    let is_zero = if c == 0.0 { 1.0 } else { 0.0 };
    let is_one = if (c - 1.0).abs() < 1e-6 { 1.0 } else { 0.0 };
    [clamped, log_mag, is_zero, is_one]
}

// ============================================================================
// Pairwise Huber loss (scale-invariant log-speedup supervision)
// ============================================================================

/// Smooth Huber loss on `err = pred_diff - target_log_ratio` with threshold
/// `delta`, returning `(loss, d_loss / d_pred_diff)`.
#[inline]
#[must_use]
pub fn huber_loss_and_grad(pred_diff: f32, target: f32, delta: f32) -> (f32, f32) {
    let err = pred_diff - target;
    let abs_err = err.abs();
    if abs_err <= delta {
        (0.5 * err * err, err)
    } else {
        (delta * (abs_err - 0.5 * delta), delta * err.signum())
    }
}

// ============================================================================
// Baseline: Learned linear per-op weights (`wᵀ counts`)
// ============================================================================

/// Additive per-op linear cost model trained on paired timings.
///
/// This is the fixed-schedule `vᵀ M w` baseline: it learns exact target-CPU
/// op prices from data, but is structurally blind to associativity, critical
/// path depth, and op-chaining.
#[derive(Clone, Debug)]
pub struct LearnedOpWeights {
    weights: Vec<f32>,
}

impl LearnedOpWeights {
    /// Initialize weights to zero.
    #[must_use]
    pub fn new(vocab: &OpVocab) -> Self {
        Self {
            weights: vec![0.0; vocab.len()],
        }
    }

    /// Predict scalar cost for `dag`.
    #[must_use]
    pub fn predict(&self, dag: &FactorDag, vocab: &OpVocab) -> f32 {
        dag.op_histogram(vocab)
            .into_iter()
            .map(|(i, c)| self.weights[i] * c)
            .sum()
    }

    /// Fit weights on `(left_dag, right_dag, target_log_ratio)` pairs using
    /// Adam + L2 regularization on pairwise Huber loss.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        &mut self,
        pairs: &[(&FactorDag, &FactorDag, f32)],
        vocab: &OpVocab,
        epochs: usize,
        lr: f32,
        l2: f32,
    ) {
        let n = self.weights.len();
        let mut m = vec![0.0f32; n];
        let mut v = vec![0.0f32; n];
        let mut step = 0u32;

        // Precompute difference histograms `h(right) - h(left)`.
        let diffs: Vec<(Vec<(usize, f32)>, f32)> = pairs
            .iter()
            .map(|&(l, r, target)| {
                let mut diff = vec![0.0f32; n];
                for (i, c) in l.op_histogram(vocab) {
                    diff[i] -= c;
                }
                for (i, c) in r.op_histogram(vocab) {
                    diff[i] += c;
                }
                let sparse: Vec<(usize, f32)> = diff
                    .into_iter()
                    .enumerate()
                    .filter(|&(_, d)| d.abs() > 0.0)
                    .collect();
                (sparse, target)
            })
            .collect();

        if diffs.is_empty() {
            return;
        }
        let inv_n = 1.0 / diffs.len() as f32;

        for _ in 0..epochs {
            let mut grad = vec![0.0f32; n];
            for (sparse, target) in &diffs {
                let pred_diff: f32 = sparse.iter().map(|&(i, d)| self.weights[i] * d).sum();
                let (_, g) = huber_loss_and_grad(pred_diff, *target, 0.25);
                for &(i, d) in sparse {
                    grad[i] += g * d * inv_n;
                }
            }
            step += 1;
            let b1 = 0.9f32;
            let b2 = 0.999f32;
            let bc1 = 1.0 - b1.powi(step as i32);
            let bc2 = 1.0 - b2.powi(step as i32);
            for i in 0..n {
                let gi = grad[i] + l2 * self.weights[i];
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                self.weights[i] -= lr * mh / (vh.sqrt() + 1e-8);
            }
        }
    }
}

// ============================================================================
// Recursive DAG Factorization Encoder (Handoff III §5.2 + §7.1)
// ============================================================================

/// Tiny deterministic xorshift64 PRNG for reproducible weight initialization
/// and shuffling without external crate dependencies.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Seed the PRNG (zero is remapped to a non-zero constant).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Next pseudorandom `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform float in `[-scale, scale]`.
    #[inline]
    pub fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Learned recursive algebra over expression DAGs.
///
/// Evaluates bottom-up:
/// - `Var(v)` -> `tanh(e_var[v])`
/// - `Const(c)` -> `tanh(w_const * raw_const_feats(c) + b_const)`
/// - `Op(op, children)` -> `tanh(combine_op(children) + e_op[op])`
///
/// Readout combines the root embedding `h[root]` (captures critical path,
/// associativity, and op-chaining) with the NNUE-style DAG sum accumulator
/// `ACC_SCALE * Σ_{u ∈ DAG} h[u]` (captures total work and CSE sharing).
#[derive(Clone, Debug)]
pub struct RecursiveDagEncoder {
    /// Per-variable leaf embeddings.
    pub e_var: [[f32; EMBED_DIM]; VAR_SLOTS],
    /// Constant projection weights `[EMBED_DIM][CONST_FEATS]`.
    pub w_const: [[f32; CONST_FEATS]; EMBED_DIM],
    /// Constant bias.
    pub b_const: [f32; EMBED_DIM],
    /// Per-op learned embeddings (indexed by `OpVocab::index`).
    pub e_op: Vec<[f32; EMBED_DIM]>,
    /// Unary / first-operand linear map.
    pub w_1: [[f32; EMBED_DIM]; EMBED_DIM],
    /// Second-operand linear map (non-commutative binary / ternary).
    pub w_2: [[f32; EMBED_DIM]; EMBED_DIM],
    /// Third-operand linear map (`MulAdd` addend, `Select` false arm).
    pub w_3: [[f32; EMBED_DIM]; EMBED_DIM],
    /// Symmetric binary sum map (`h_a + h_b` for commutative ops & `MulAdd`).
    pub w_sym: [[f32; EMBED_DIM]; EMBED_DIM],
    /// Bilinear interaction map (`h_a ⊙ h_b` for binary ops & `MulAdd`).
    pub w_prod: [[f32; EMBED_DIM]; EMBED_DIM],
    /// Readout layer 1 weights `[READOUT_HIDDEN][2 * EMBED_DIM]`.
    pub w_r1: [[f32; 2 * EMBED_DIM]; READOUT_HIDDEN],
    /// Readout layer 1 bias.
    pub b_r1: [f32; READOUT_HIDDEN],
    /// Readout scalar head weights.
    pub w_r2: [f32; READOUT_HIDDEN],
    /// Readout scalar bias.
    pub b_r2: f32,
}

/// Cached activations from a forward pass, used by [`RecursiveDagEncoder::backward`].
#[derive(Clone, Debug)]
pub struct ForwardCache {
    /// Post-`tanh` embedding for each node in topological order.
    pub h: Vec<[f32; EMBED_DIM]>,
    /// Readout input `[h_root, acc * ACC_SCALE]`.
    pub readout_in: [f32; 2 * EMBED_DIM],
    /// Post-`tanh` readout hidden activations.
    pub z1: [f32; READOUT_HIDDEN],
    /// Scalar predicted cost.
    pub pred: f32,
}

/// Gradient accumulator matching every parameter of [`RecursiveDagEncoder`].
#[derive(Clone, Debug)]
pub struct EncoderGrads {
    pub e_var: [[f32; EMBED_DIM]; VAR_SLOTS],
    pub w_const: [[f32; CONST_FEATS]; EMBED_DIM],
    pub b_const: [f32; EMBED_DIM],
    pub e_op: Vec<[f32; EMBED_DIM]>,
    pub w_1: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_2: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_3: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_sym: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_prod: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_r1: [[f32; 2 * EMBED_DIM]; READOUT_HIDDEN],
    pub b_r1: [f32; READOUT_HIDDEN],
    pub w_r2: [f32; READOUT_HIDDEN],
    pub b_r2: f32,
}

impl EncoderGrads {
    /// Allocate a zeroed gradient buffer matching `vocab_len`.
    #[must_use]
    pub fn zeros(vocab_len: usize) -> Self {
        Self {
            e_var: [[0.0; EMBED_DIM]; VAR_SLOTS],
            w_const: [[0.0; CONST_FEATS]; EMBED_DIM],
            b_const: [0.0; EMBED_DIM],
            e_op: vec![[0.0; EMBED_DIM]; vocab_len],
            w_1: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_2: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_3: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_sym: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_prod: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_r1: [[0.0; 2 * EMBED_DIM]; READOUT_HIDDEN],
            b_r1: [0.0; READOUT_HIDDEN],
            w_r2: [0.0; READOUT_HIDDEN],
            b_r2: 0.0,
        }
    }

    /// Zero all accumulated gradients in place.
    pub fn zero(&mut self) {
        self.e_var = [[0.0; EMBED_DIM]; VAR_SLOTS];
        self.w_const = [[0.0; CONST_FEATS]; EMBED_DIM];
        self.b_const = [0.0; EMBED_DIM];
        self.e_op.fill([0.0; EMBED_DIM]);
        self.w_1 = [[0.0; EMBED_DIM]; EMBED_DIM];
        self.w_2 = [[0.0; EMBED_DIM]; EMBED_DIM];
        self.w_3 = [[0.0; EMBED_DIM]; EMBED_DIM];
        self.w_sym = [[0.0; EMBED_DIM]; EMBED_DIM];
        self.w_prod = [[0.0; EMBED_DIM]; EMBED_DIM];
        self.w_r1 = [[0.0; 2 * EMBED_DIM]; READOUT_HIDDEN];
        self.b_r1 = [0.0; READOUT_HIDDEN];
        self.w_r2 = [0.0; READOUT_HIDDEN];
        self.b_r2 = 0.0;
    }

    /// Scale all gradients by `s`.
    pub fn scale(&mut self, s: f32) {
        for v in self.as_flat_mut() {
            *v *= s;
        }
    }

    /// Visit every gradient scalar mutably in a fixed canonical order.
    fn as_flat_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.e_var
            .iter_mut()
            .flatten()
            .chain(self.w_const.iter_mut().flatten())
            .chain(self.b_const.iter_mut())
            .chain(self.e_op.iter_mut().flatten())
            .chain(self.w_1.iter_mut().flatten())
            .chain(self.w_2.iter_mut().flatten())
            .chain(self.w_3.iter_mut().flatten())
            .chain(self.w_sym.iter_mut().flatten())
            .chain(self.w_prod.iter_mut().flatten())
            .chain(self.w_r1.iter_mut().flatten())
            .chain(self.b_r1.iter_mut())
            .chain(self.w_r2.iter_mut())
            .chain(std::iter::once(&mut self.b_r2))
    }

    /// Visit every gradient scalar immutably in the same canonical order.
    fn as_flat(&self) -> impl Iterator<Item = f32> + '_ {
        self.e_var
            .iter()
            .flatten()
            .chain(self.w_const.iter().flatten())
            .chain(self.b_const.iter())
            .chain(self.e_op.iter().flatten())
            .chain(self.w_1.iter().flatten())
            .chain(self.w_2.iter().flatten())
            .chain(self.w_3.iter().flatten())
            .chain(self.w_sym.iter().flatten())
            .chain(self.w_prod.iter().flatten())
            .chain(self.w_r1.iter().flatten())
            .chain(self.b_r1.iter())
            .chain(self.w_r2.iter())
            .chain(std::iter::once(&self.b_r2))
            .copied()
    }
}

#[inline]
fn matvec_add<const M: usize, const N: usize>(out: &mut [f32; M], w: &[[f32; N]; M], x: &[f32; N]) {
    for i in 0..M {
        let mut acc = out[i];
        let row = &w[i];
        for j in 0..N {
            acc += row[j] * x[j];
        }
        out[i] = acc;
    }
}

#[inline]
fn matvec_backward<const M: usize, const N: usize>(
    d_out: &[f32; M],
    w: &[[f32; N]; M],
    x: &[f32; N],
    dw: &mut [[f32; N]; M],
    dx: &mut [f32; N],
) {
    for i in 0..M {
        let di = d_out[i];
        let w_row = &w[i];
        let dw_row = &mut dw[i];
        for j in 0..N {
            dw_row[j] += di * x[j];
            dx[j] += di * w_row[j];
        }
    }
}

impl RecursiveDagEncoder {
    /// Initialize with Xavier-scaled random weights.
    #[must_use]
    pub fn new(vocab: &OpVocab, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d_scale = (1.0 / (EMBED_DIM as f32)).sqrt() * 0.7;
        let r1_scale = (1.0 / ((2 * EMBED_DIM) as f32)).sqrt();
        let r2_scale = (1.0 / (READOUT_HIDDEN as f32)).sqrt();

        fn init_mat(rng: &mut Rng, scale: f32) -> [[f32; EMBED_DIM]; EMBED_DIM] {
            let mut m = [[0.0f32; EMBED_DIM]; EMBED_DIM];
            for row in &mut m {
                for cell in row {
                    *cell = rng.next_f32(scale);
                }
            }
            m
        }

        let mut e_var = [[0.0f32; EMBED_DIM]; VAR_SLOTS];
        for row in &mut e_var {
            for cell in row {
                *cell = rng.next_f32(0.5);
            }
        }

        let mut w_const = [[0.0f32; CONST_FEATS]; EMBED_DIM];
        for row in &mut w_const {
            for cell in row {
                *cell = rng.next_f32(0.5);
            }
        }

        let mut e_op = vec![[0.0f32; EMBED_DIM]; vocab.len()];
        for row in &mut e_op {
            for cell in row {
                *cell = rng.next_f32(0.4);
            }
        }

        let mut w_r1 = [[0.0f32; 2 * EMBED_DIM]; READOUT_HIDDEN];
        for row in &mut w_r1 {
            for cell in row {
                *cell = rng.next_f32(r1_scale);
            }
        }

        let mut w_r2 = [0.0f32; READOUT_HIDDEN];
        for cell in &mut w_r2 {
            *cell = rng.next_f32(r2_scale);
        }

        Self {
            e_var,
            w_const,
            b_const: [0.0; EMBED_DIM],
            e_op,
            w_1: init_mat(&mut rng, d_scale),
            w_2: init_mat(&mut rng, d_scale),
            w_3: init_mat(&mut rng, d_scale),
            w_sym: init_mat(&mut rng, d_scale),
            w_prod: init_mat(&mut rng, d_scale),
            w_r1,
            b_r1: [0.0; READOUT_HIDDEN],
            w_r2,
            b_r2: 0.0,
        }
    }

    /// Total number of trainable scalar parameters.
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.as_flat().count()
    }

    fn as_flat_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.e_var
            .iter_mut()
            .flatten()
            .chain(self.w_const.iter_mut().flatten())
            .chain(self.b_const.iter_mut())
            .chain(self.e_op.iter_mut().flatten())
            .chain(self.w_1.iter_mut().flatten())
            .chain(self.w_2.iter_mut().flatten())
            .chain(self.w_3.iter_mut().flatten())
            .chain(self.w_sym.iter_mut().flatten())
            .chain(self.w_prod.iter_mut().flatten())
            .chain(self.w_r1.iter_mut().flatten())
            .chain(self.b_r1.iter_mut())
            .chain(self.w_r2.iter_mut())
            .chain(std::iter::once(&mut self.b_r2))
    }

    fn as_flat(&self) -> impl Iterator<Item = f32> + '_ {
        self.e_var
            .iter()
            .flatten()
            .chain(self.w_const.iter().flatten())
            .chain(self.b_const.iter())
            .chain(self.e_op.iter().flatten())
            .chain(self.w_1.iter().flatten())
            .chain(self.w_2.iter().flatten())
            .chain(self.w_3.iter().flatten())
            .chain(self.w_sym.iter().flatten())
            .chain(self.w_prod.iter().flatten())
            .chain(self.w_r1.iter().flatten())
            .chain(self.b_r1.iter())
            .chain(self.w_r2.iter())
            .chain(std::iter::once(&self.b_r2))
            .copied()
    }

    /// Evaluate the recursive DAG encoder and return cached activations.
    #[must_use]
    pub fn forward(&self, dag: &FactorDag, vocab: &OpVocab) -> ForwardCache {
        let n = dag.nodes.len();
        let mut h = vec![[0.0f32; EMBED_DIM]; n];
        let mut acc = [0.0f32; EMBED_DIM];

        for (u, node) in dag.nodes.iter().enumerate() {
            let pre = match node.tag {
                NodeTag::Var(v) | NodeTag::Param(v) => self.e_var[(v as usize) % VAR_SLOTS],
                NodeTag::Uniform(_) => self.e_op[vocab.index(OpKind::Uniform)],
                NodeTag::Const(c) => {
                    let mut p = self.b_const;
                    let cf = raw_const_feats(c);
                    matvec_add(&mut p, &self.w_const, &cf);
                    p
                }
                NodeTag::Int(i) => {
                    let mut p = self.b_const;
                    let cf = raw_const_feats(i as f32);
                    matvec_add(&mut p, &self.w_const, &cf);
                    p
                }
                NodeTag::Mask(b) => {
                    let mut p = self.b_const;
                    let cf = raw_const_feats(if b { 1.0 } else { 0.0 });
                    matvec_add(&mut p, &self.w_const, &cf);
                    p
                }
                NodeTag::Kernel(_) => {
                    let mut pre = [0.0f32; EMBED_DIM];
                    let mut s = [0.0f32; EMBED_DIM];
                    for &c in &node.children {
                        for i in 0..EMBED_DIM {
                            s[i] += h[c][i];
                        }
                    }
                    matvec_add(&mut pre, &self.w_sym, &s);
                    pre
                }
                NodeTag::Op(op) => {
                    let mut pre = self.e_op[vocab.index(op)];
                    match node.children.as_slice() {
                        [] => {}
                        [a] => {
                            matvec_add(&mut pre, &self.w_1, &h[*a]);
                        }
                        [a, b] if is_commutative_binary(op) => {
                            let ha = &h[*a];
                            let hb = &h[*b];
                            let mut s = [0.0f32; EMBED_DIM];
                            let mut p = [0.0f32; EMBED_DIM];
                            for i in 0..EMBED_DIM {
                                s[i] = ha[i] + hb[i];
                                p[i] = ha[i] * hb[i];
                            }
                            matvec_add(&mut pre, &self.w_sym, &s);
                            matvec_add(&mut pre, &self.w_prod, &p);
                        }
                        [a, b] => {
                            let ha = &h[*a];
                            let hb = &h[*b];
                            let mut p = [0.0f32; EMBED_DIM];
                            for i in 0..EMBED_DIM {
                                p[i] = ha[i] * hb[i];
                            }
                            matvec_add(&mut pre, &self.w_1, ha);
                            matvec_add(&mut pre, &self.w_2, hb);
                            matvec_add(&mut pre, &self.w_prod, &p);
                        }
                        [a, b, c] if op == OpKind::MulAdd => {
                            let ha = &h[*a];
                            let hb = &h[*b];
                            let hc = &h[*c];
                            let mut s = [0.0f32; EMBED_DIM];
                            let mut p = [0.0f32; EMBED_DIM];
                            for i in 0..EMBED_DIM {
                                s[i] = ha[i] + hb[i];
                                p[i] = ha[i] * hb[i];
                            }
                            matvec_add(&mut pre, &self.w_sym, &s);
                            matvec_add(&mut pre, &self.w_prod, &p);
                            matvec_add(&mut pre, &self.w_3, hc);
                        }
                        [a, b, c] => {
                            matvec_add(&mut pre, &self.w_1, &h[*a]);
                            matvec_add(&mut pre, &self.w_2, &h[*b]);
                            matvec_add(&mut pre, &self.w_3, &h[*c]);
                        }
                        many => {
                            let mut s = [0.0f32; EMBED_DIM];
                            for &c in many {
                                for i in 0..EMBED_DIM {
                                    s[i] += h[c][i];
                                }
                            }
                            matvec_add(&mut pre, &self.w_sym, &s);
                        }
                    }
                    pre
                }
            };

            let mut hu = [0.0f32; EMBED_DIM];
            for i in 0..EMBED_DIM {
                let t = pre[i].tanh();
                hu[i] = t;
                acc[i] += t;
            }
            h[u] = hu;
        }

        let mut readout_in = [0.0f32; 2 * EMBED_DIM];
        if let Some(root_h) = h.last() {
            readout_in[..EMBED_DIM].copy_from_slice(root_h);
        }
        for i in 0..EMBED_DIM {
            readout_in[EMBED_DIM + i] = acc[i] * ACC_SCALE;
        }

        let mut z1_pre = self.b_r1;
        matvec_add(&mut z1_pre, &self.w_r1, &readout_in);
        let mut z1 = [0.0f32; READOUT_HIDDEN];
        let mut pred = self.b_r2;
        for i in 0..READOUT_HIDDEN {
            let t = z1_pre[i].tanh();
            z1[i] = t;
            pred += self.w_r2[i] * t;
        }

        ForwardCache {
            h,
            readout_in,
            z1,
            pred,
        }
    }

    /// Inference-only scalar prediction (fast path without gradient cache).
    #[must_use]
    pub fn predict(&self, dag: &FactorDag, vocab: &OpVocab) -> f32 {
        self.forward(dag, vocab).pred
    }

    /// Exact reverse-mode backpropagation through the readout and arbitrary DAG.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        dag: &FactorDag,
        cache: &ForwardCache,
        d_pred: f32,
        vocab: &OpVocab,
        grads: &mut EncoderGrads,
    ) {
        let n = dag.nodes.len();
        if n == 0 {
            return;
        }

        // Readout layer 2 backward.
        grads.b_r2 += d_pred;
        let mut d_z1_pre = [0.0f32; READOUT_HIDDEN];
        for i in 0..READOUT_HIDDEN {
            grads.w_r2[i] += d_pred * cache.z1[i];
            let dtanh = 1.0 - cache.z1[i] * cache.z1[i];
            d_z1_pre[i] = d_pred * self.w_r2[i] * dtanh;
            grads.b_r1[i] += d_z1_pre[i];
        }

        // Readout layer 1 backward.
        let mut d_readout_in = [0.0f32; 2 * EMBED_DIM];
        matvec_backward(
            &d_z1_pre,
            &self.w_r1,
            &cache.readout_in,
            &mut grads.w_r1,
            &mut d_readout_in,
        );

        // Scatter gradients into per-node `d_h`: root + accumulator.
        let mut d_h = vec![[0.0f32; EMBED_DIM]; n];
        for i in 0..EMBED_DIM {
            d_h[n - 1][i] += d_readout_in[i];
            let d_acc_i = d_readout_in[EMBED_DIM + i] * ACC_SCALE;
            for node_dh in &mut d_h {
                node_dh[i] += d_acc_i;
            }
        }

        // Reverse topological walk over the DAG (handles arbitrary fan-out).
        for u in (0..n).rev() {
            let hu = &cache.h[u];
            let dhu = &d_h[u];
            let mut d_pre = [0.0f32; EMBED_DIM];
            for i in 0..EMBED_DIM {
                d_pre[i] = dhu[i] * (1.0 - hu[i] * hu[i]);
            }

            let node = &dag.nodes[u];
            match node.tag {
                NodeTag::Var(v) | NodeTag::Param(v) => {
                    let slot = (v as usize) % VAR_SLOTS;
                    for i in 0..EMBED_DIM {
                        grads.e_var[slot][i] += d_pre[i];
                    }
                }
                NodeTag::Uniform(_) => {
                    let oi = vocab.index(OpKind::Uniform);
                    for i in 0..EMBED_DIM {
                        grads.e_op[oi][i] += d_pre[i];
                    }
                }
                NodeTag::Const(c) => {
                    let cf = raw_const_feats(c);
                    let mut d_cf = [0.0f32; CONST_FEATS];
                    for i in 0..EMBED_DIM {
                        grads.b_const[i] += d_pre[i];
                    }
                    matvec_backward(&d_pre, &self.w_const, &cf, &mut grads.w_const, &mut d_cf);
                }
                NodeTag::Int(v) => {
                    let cf = raw_const_feats(v as f32);
                    let mut d_cf = [0.0f32; CONST_FEATS];
                    for i in 0..EMBED_DIM {
                        grads.b_const[i] += d_pre[i];
                    }
                    matvec_backward(&d_pre, &self.w_const, &cf, &mut grads.w_const, &mut d_cf);
                }
                NodeTag::Mask(b) => {
                    let cf = raw_const_feats(if b { 1.0 } else { 0.0 });
                    let mut d_cf = [0.0f32; CONST_FEATS];
                    for i in 0..EMBED_DIM {
                        grads.b_const[i] += d_pre[i];
                    }
                    matvec_backward(&d_pre, &self.w_const, &cf, &mut grads.w_const, &mut d_cf);
                }
                NodeTag::Kernel(_) => {
                    let mut s = [0.0f32; EMBED_DIM];
                    for &c in &node.children {
                        for i in 0..EMBED_DIM {
                            s[i] += cache.h[c][i];
                        }
                    }
                    let mut d_s = [0.0f32; EMBED_DIM];
                    matvec_backward(&d_pre, &self.w_sym, &s, &mut grads.w_sym, &mut d_s);
                    for &c in &node.children {
                        for i in 0..EMBED_DIM {
                            d_h[c][i] += d_s[i];
                        }
                    }
                }
                NodeTag::Op(op) => {
                    let op_idx = vocab.index(op);
                    for i in 0..EMBED_DIM {
                        grads.e_op[op_idx][i] += d_pre[i];
                    }
                    match node.children.as_slice() {
                        [] => {}
                        [a] => {
                            let mut d_ha = [0.0f32; EMBED_DIM];
                            matvec_backward(
                                &d_pre,
                                &self.w_1,
                                &cache.h[*a],
                                &mut grads.w_1,
                                &mut d_ha,
                            );
                            for i in 0..EMBED_DIM {
                                d_h[*a][i] += d_ha[i];
                            }
                        }
                        [a, b] if is_commutative_binary(op) => {
                            let ha = &cache.h[*a];
                            let hb = &cache.h[*b];
                            let mut s = [0.0f32; EMBED_DIM];
                            let mut p = [0.0f32; EMBED_DIM];
                            for i in 0..EMBED_DIM {
                                s[i] = ha[i] + hb[i];
                                p[i] = ha[i] * hb[i];
                            }
                            let mut d_s = [0.0f32; EMBED_DIM];
                            let mut d_p = [0.0f32; EMBED_DIM];
                            matvec_backward(&d_pre, &self.w_sym, &s, &mut grads.w_sym, &mut d_s);
                            matvec_backward(&d_pre, &self.w_prod, &p, &mut grads.w_prod, &mut d_p);
                            for i in 0..EMBED_DIM {
                                d_h[*a][i] += d_s[i] + d_p[i] * hb[i];
                                d_h[*b][i] += d_s[i] + d_p[i] * ha[i];
                            }
                        }
                        [a, b] => {
                            let ha = &cache.h[*a];
                            let hb = &cache.h[*b];
                            let mut p = [0.0f32; EMBED_DIM];
                            for i in 0..EMBED_DIM {
                                p[i] = ha[i] * hb[i];
                            }
                            let mut d_ha = [0.0f32; EMBED_DIM];
                            let mut d_hb = [0.0f32; EMBED_DIM];
                            let mut d_p = [0.0f32; EMBED_DIM];
                            matvec_backward(&d_pre, &self.w_1, ha, &mut grads.w_1, &mut d_ha);
                            matvec_backward(&d_pre, &self.w_2, hb, &mut grads.w_2, &mut d_hb);
                            matvec_backward(&d_pre, &self.w_prod, &p, &mut grads.w_prod, &mut d_p);
                            for i in 0..EMBED_DIM {
                                d_h[*a][i] += d_ha[i] + d_p[i] * hb[i];
                                d_h[*b][i] += d_hb[i] + d_p[i] * ha[i];
                            }
                        }
                        [a, b, c] if op == OpKind::MulAdd => {
                            let ha = &cache.h[*a];
                            let hb = &cache.h[*b];
                            let hc = &cache.h[*c];
                            let mut s = [0.0f32; EMBED_DIM];
                            let mut p = [0.0f32; EMBED_DIM];
                            for i in 0..EMBED_DIM {
                                s[i] = ha[i] + hb[i];
                                p[i] = ha[i] * hb[i];
                            }
                            let mut d_s = [0.0f32; EMBED_DIM];
                            let mut d_p = [0.0f32; EMBED_DIM];
                            let mut d_hc = [0.0f32; EMBED_DIM];
                            matvec_backward(&d_pre, &self.w_sym, &s, &mut grads.w_sym, &mut d_s);
                            matvec_backward(&d_pre, &self.w_prod, &p, &mut grads.w_prod, &mut d_p);
                            matvec_backward(&d_pre, &self.w_3, hc, &mut grads.w_3, &mut d_hc);
                            for i in 0..EMBED_DIM {
                                d_h[*a][i] += d_s[i] + d_p[i] * hb[i];
                                d_h[*b][i] += d_s[i] + d_p[i] * ha[i];
                                d_h[*c][i] += d_hc[i];
                            }
                        }
                        [a, b, c] => {
                            let mut d_ha = [0.0f32; EMBED_DIM];
                            let mut d_hb = [0.0f32; EMBED_DIM];
                            let mut d_hc = [0.0f32; EMBED_DIM];
                            matvec_backward(
                                &d_pre,
                                &self.w_1,
                                &cache.h[*a],
                                &mut grads.w_1,
                                &mut d_ha,
                            );
                            matvec_backward(
                                &d_pre,
                                &self.w_2,
                                &cache.h[*b],
                                &mut grads.w_2,
                                &mut d_hb,
                            );
                            matvec_backward(
                                &d_pre,
                                &self.w_3,
                                &cache.h[*c],
                                &mut grads.w_3,
                                &mut d_hc,
                            );
                            for i in 0..EMBED_DIM {
                                d_h[*a][i] += d_ha[i];
                                d_h[*b][i] += d_hb[i];
                                d_h[*c][i] += d_hc[i];
                            }
                        }
                        many => {
                            let mut s = [0.0f32; EMBED_DIM];
                            for &c in many {
                                for i in 0..EMBED_DIM {
                                    s[i] += cache.h[c][i];
                                }
                            }
                            let mut d_s = [0.0f32; EMBED_DIM];
                            matvec_backward(&d_pre, &self.w_sym, &s, &mut grads.w_sym, &mut d_s);
                            for &c in many {
                                for i in 0..EMBED_DIM {
                                    d_h[c][i] += d_s[i];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Train on paired `(left, right, ln(t_right / t_left))` measurements
    /// using mini-batch Adam with weight decay and exact antisymmetry
    /// augmentation.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_pairs(
        &mut self,
        pairs: &[(&FactorDag, &FactorDag, f32)],
        vocab: &OpVocab,
        epochs: usize,
        lr: f32,
        weight_decay: f32,
        seed: u64,
    ) {
        if pairs.is_empty() {
            return;
        }
        let pcount = self.param_count();
        let mut m = vec![0.0f32; pcount];
        let mut v = vec![0.0f32; pcount];
        let mut grads = EncoderGrads::zeros(vocab.len());
        let mut rng = Rng::new(seed);
        let mut order: Vec<usize> = (0..pairs.len()).collect();
        let batch_size = 16usize.min(pairs.len());
        let mut step = 0u32;

        for _ in 0..epochs {
            rng.shuffle(&mut order);
            for chunk in order.chunks(batch_size) {
                grads.zero();
                for &idx in chunk {
                    let (left, right, target) = pairs[idx];
                    let c_l = self.forward(left, vocab);
                    let c_r = self.forward(right, vocab);
                    let pred_diff = c_r.pred - c_l.pred;
                    let (_, g) = huber_loss_and_grad(pred_diff, target, 0.25);
                    self.backward(right, &c_r, g, vocab, &mut grads);
                    self.backward(left, &c_l, -g, vocab, &mut grads);
                }
                grads.scale(1.0 / chunk.len() as f32);

                step += 1;
                let b1 = 0.9f32;
                let b2 = 0.999f32;
                let bc1 = 1.0 - b1.powi(step as i32);
                let bc2 = 1.0 - b2.powi(step as i32);

                for ((param, grad), (mi, vi)) in self
                    .as_flat_mut()
                    .zip(grads.as_flat())
                    .zip(m.iter_mut().zip(v.iter_mut()))
                {
                    let g = grad + weight_decay * *param;
                    *mi = b1 * *mi + (1.0 - b1) * g;
                    *vi = b2 * *vi + (1.0 - b2) * g * g;
                    let mh = *mi / bc1;
                    let vh = *vi / bc2;
                    *param -= lr * mh / (vh.sqrt() + 1e-8);
                }
            }
        }
    }
}

// ============================================================================
// Nilpotent Circuit Matrices: z = A z + (B z) ⊙ (C z) + D x + b
// ============================================================================

/// Sparse strictly-lower-triangular circuit matrices extracted directly from
/// a [`FactorDag`].
///
/// Every intermediate node `i` satisfies `j < i` for every incoming edge
/// `(i, j)` in `A`, `B`, `C`, so `A`, `B`, `C` are strictly lower-triangular
/// (nilpotent) and `Aᵀ`, `Bᵀ`, `Cᵀ` are strictly upper-triangular (nilpotent).
#[derive(Clone, Debug)]
pub struct CircuitMatrices {
    /// Number of nodes `N` in the circuit.
    pub num_nodes: usize,
    /// Output (root) node index.
    pub root: usize,
    /// Per-node operator/leaf tag (supplies `D x` and `b` at leaves, op kind at internals).
    pub tags: Vec<NodeTag>,
    /// Linear dependency matrix `A`: `a_in[i]` lists `j < i` with `A[i, j] = 1`.
    pub a_in: Vec<Vec<usize>>,
    /// Left multiplicative operand matrix `B`: `b_in[i]` lists `j < i` with `B[i, j] = 1`.
    pub b_in: Vec<Vec<usize>>,
    /// Right multiplicative operand matrix `C`: `c_in[i]` lists `j < i` with `C[i, j] = 1`.
    pub c_in: Vec<Vec<usize>>,
    /// Transpose `Aᵀ`: `a_out[j]` lists `i > j` with `A[i, j] = 1`.
    pub a_out: Vec<Vec<usize>>,
    /// Transpose `Bᵀ`: `b_out[j]` lists `i > j` with `B[i, j] = 1`.
    pub b_out: Vec<Vec<usize>>,
    /// Transpose `Cᵀ`: `c_out[j]` lists `i > j` with `C[i, j] = 1`.
    pub c_out: Vec<Vec<usize>>,
    /// Opaque callee circuits referenced by `NodeTag::Kernel(key)`.
    pub callees: HashMap<KernelKey, CircuitMatrices>,
}

impl CircuitMatrices {
    /// Build the nilpotent circuit matrices `(A, B, C, D, b)` from `dag`.
    #[must_use]
    pub fn from_dag(dag: &FactorDag) -> Self {
        let n = dag.nodes.len();
        let mut tags = Vec::with_capacity(n);
        let mut a_in = vec![Vec::new(); n];
        let mut b_in = vec![Vec::new(); n];
        let mut c_in = vec![Vec::new(); n];
        let mut a_out = vec![Vec::new(); n];
        let mut b_out = vec![Vec::new(); n];
        let mut c_out = vec![Vec::new(); n];

        for (i, node) in dag.nodes.iter().enumerate() {
            tags.push(node.tag);
            match node.tag {
                NodeTag::Op(op) => match (op, node.children.as_slice()) {
                    // Pure multiplicative bilinear node: z_i = (B z)_i ⊙ (C z)_i
                    (OpKind::Mul, &[x, y]) => {
                        b_in[i].push(x);
                        c_in[i].push(y);
                        b_out[x].push(i);
                        c_out[y].push(i);
                    }
                    // Fused multiply-add: z_i = (A z)_i + (B z)_i ⊙ (C z)_i
                    (OpKind::MulAdd, &[x, y, z]) => {
                        b_in[i].push(x);
                        c_in[i].push(y);
                        a_in[i].push(z);
                        b_out[x].push(i);
                        c_out[y].push(i);
                        a_out[z].push(i);
                    }
                    // Linear / general dependencies go into A.
                    (_, children) => {
                        for &j in children {
                            a_in[i].push(j);
                            a_out[j].push(i);
                        }
                    }
                },
                NodeTag::Kernel(_) => {
                    // Arguments to `Apply(K, args)` enter `K` via `A`, the exact
                    // same edge interface as any unary/binary IR op.
                    for &j in &node.children {
                        a_in[i].push(j);
                        a_out[j].push(i);
                    }
                }
                NodeTag::Var(_)
                | NodeTag::Param(_)
                | NodeTag::Uniform(_)
                | NodeTag::Const(_)
                | NodeTag::Int(_)
                | NodeTag::Mask(_) => {}
            }
        }

        let callees = dag
            .callees
            .iter()
            .map(|(&k, sub)| (k, CircuitMatrices::from_dag(sub)))
            .collect();

        Self {
            num_nodes: n,
            root: n.saturating_sub(1),
            tags,
            a_in,
            b_in,
            c_in,
            a_out,
            b_out,
            c_out,
            callees,
        }
    }

    /// Conjugate all matrices by a node permutation `old_to_new` (where
    /// `new_idx = old_to_new[old_idx]`). Used to verify permutation invariance.
    #[must_use]
    pub fn permute(&self, old_to_new: &[usize]) -> Self {
        let n = self.num_nodes;
        assert_eq!(old_to_new.len(), n);
        let mut tags = vec![NodeTag::Var(0); n];
        let mut a_in = vec![Vec::new(); n];
        let mut b_in = vec![Vec::new(); n];
        let mut c_in = vec![Vec::new(); n];
        let mut a_out = vec![Vec::new(); n];
        let mut b_out = vec![Vec::new(); n];
        let mut c_out = vec![Vec::new(); n];

        for old_i in 0..n {
            let ni = old_to_new[old_i];
            tags[ni] = self.tags[old_i];
            for &old_j in &self.a_in[old_i] {
                let nj = old_to_new[old_j];
                a_in[ni].push(nj);
                a_out[nj].push(ni);
            }
            for &old_j in &self.b_in[old_i] {
                let nj = old_to_new[old_j];
                b_in[ni].push(nj);
                b_out[nj].push(ni);
            }
            for &old_j in &self.c_in[old_i] {
                let nj = old_to_new[old_j];
                c_in[ni].push(nj);
                c_out[nj].push(ni);
            }
        }

        Self {
            num_nodes: n,
            root: old_to_new[self.root],
            tags,
            a_in,
            b_in,
            c_in,
            a_out,
            b_out,
            c_out,
            callees: self.callees.clone(),
        }
    }
}

/// Cache of precomputed `EMBED_DIM` summary embeddings for opaque callee
/// kernels, keyed by [`KernelKey`]. Lets any caller evaluate `Apply(K, args)`
/// in `O(1)` — the exact same speed as a primitive IR op.
pub type KernelSummaryCache = HashMap<KernelKey, [f32; EMBED_DIM]>;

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

/// Floor inside `ln(Σ_i softplus(...) + LOG_TIME_EPS)` so empty/tiny circuits
/// never take `ln(0)`.
const LOG_TIME_EPS: f32 = 1e-3;

/// Persistent evaluation state for NNUE-style incremental `cost_delta` updates
/// (Handoff III §7).
///
/// Stores each node's forward and backward embeddings plus per-node strictly
/// positive cost `c_i = softplus(w_lin_fwd · h_fwd[i] + w_lin_bwd · h_bwd[i] + b_r2)`
/// and the scalar accumulator `total_cost = Σ c_i`. Predicted log-time is
/// `ln(total_cost + LOG_TIME_EPS)`, making negative-cost reward hacking
/// mathematically impossible during adversarial e-graph extraction.
#[derive(Clone, Debug)]
pub struct IncrementalCircuitState {
    pub h_fwd: Vec<[f32; EMBED_DIM]>,
    pub h_bwd: Vec<[f32; EMBED_DIM]>,
    pub node_cost: Vec<f32>,
    pub total_cost: f32,
    pub pred: f32,
}

/// Low-rank factored sensitivities of predicted cost `T̂` with respect to the
/// circuit inputs `(A, B, C, e_node)`, computed in a single `O(|E|)` backward
/// pass with evaluator weights `θ` frozen.
///
/// Any candidate edge edit `ΔA[i,j]`, `ΔB[i,j]`, `ΔC[i,j]` or node/callee
/// swap `Δe[i]` is scored in `O(D)` (~5–10 ns) via sparse inner products
/// without running the neural network again.
#[derive(Clone, Debug)]
pub struct CircuitInputGrads {
    /// `∂T̂ / ∂e_node[i]` for every node `i` (combines forward and backward sweeps).
    pub d_node_bias: Vec<[f32; EMBED_DIM]>,
    /// `W_Aᵀ d_pre_fwd[i]` — pairs with `h_fwd[j]` for forward `∂T̂ / ∂A[i,j]`.
    pub d_sum_a: Vec<[f32; EMBED_DIM]>,
    /// `W_Atᵀ d_pre_bwd[j]` — pairs with `h_bwd[i]` for backward `∂T̂ / ∂A[i,j]`.
    pub d_sum_at: Vec<[f32; EMBED_DIM]>,
    /// Forward sensitivity of `(B h_fwd)[i]` — pairs with `h_fwd[j]` for `∂T̂ / ∂B[i,j]`.
    pub d_bh: Vec<[f32; EMBED_DIM]>,
    /// Forward sensitivity of `(C h_fwd)[i]` — pairs with `h_fwd[j]` for `∂T̂ / ∂C[i,j]`.
    pub d_ch: Vec<[f32; EMBED_DIM]>,
    /// `W_BCtᵀ d_pre_bwd[j]` — pairs with `h_bwd[i]` for backward `∂T̂ / ∂B[i,j]` and `∂T̂ / ∂C[i,j]`.
    pub d_sum_bct: Vec<[f32; EMBED_DIM]>,
    /// Cached `h_fwd` from the forward pass.
    pub h_fwd: Vec<[f32; EMBED_DIM]>,
    /// Cached `h_bwd` from the backward pass.
    pub h_bwd: Vec<[f32; EMBED_DIM]>,
    /// Baseline predicted cost `T̂` of the unmodified circuit.
    pub base_pred: f32,
}

impl CircuitInputGrads {
    /// Exact partial derivative `∂T̂ / ∂A[i, j]` for any edge `(i, j)` (existing
    /// or proposed).
    #[inline]
    #[must_use]
    pub fn grad_a(&self, i: usize, j: usize) -> f32 {
        let mut s = 0.0f32;
        for d in 0..EMBED_DIM {
            s += self.d_sum_a[i][d] * self.h_fwd[j][d] + self.d_sum_at[j][d] * self.h_bwd[i][d];
        }
        s
    }

    /// Exact partial derivative `∂T̂ / ∂B[i, j]` for any edge `(i, j)`.
    #[inline]
    #[must_use]
    pub fn grad_b(&self, i: usize, j: usize) -> f32 {
        let mut s = 0.0f32;
        for d in 0..EMBED_DIM {
            s += self.d_bh[i][d] * self.h_fwd[j][d] + self.d_sum_bct[j][d] * self.h_bwd[i][d];
        }
        s
    }

    /// Exact partial derivative `∂T̂ / ∂C[i, j]` for any edge `(i, j)`.
    #[inline]
    #[must_use]
    pub fn grad_c(&self, i: usize, j: usize) -> f32 {
        let mut s = 0.0f32;
        for d in 0..EMBED_DIM {
            s += self.d_ch[i][d] * self.h_fwd[j][d] + self.d_sum_bct[j][d] * self.h_bwd[i][d];
        }
        s
    }

    /// First-order Taylor estimate `⟨∇_A T̂, ΔA⟩ + ⟨∇_B T̂, ΔB⟩ + ⟨∇_C T̂, ΔC⟩`
    /// for a sparse edge-rewiring rewrite where each tuple is `(i, j, delta)`
    /// (`delta = +1.0` to add edge `j -> i`, `-1.0` to delete edge `j -> i`).
    #[must_use]
    pub fn estimate_edge_edits(
        &self,
        delta_a: &[(usize, usize, f32)],
        delta_b: &[(usize, usize, f32)],
        delta_c: &[(usize, usize, f32)],
    ) -> f32 {
        let mut s = 0.0f32;
        for &(i, j, d) in delta_a {
            s += d * self.grad_a(i, j);
        }
        for &(i, j, d) in delta_b {
            s += d * self.grad_b(i, j);
        }
        for &(i, j, d) in delta_c {
            s += d * self.grad_c(i, j);
        }
        s
    }

    /// First-order Taylor estimate `⟨∂T̂/∂e[i], e(new_tag) - e(old_tag)⟩` for
    /// swapping node `i`'s operator or opaque callee kernel.
    #[inline]
    #[must_use]
    pub fn estimate_node_swap(
        &self,
        i: usize,
        old_bias: &[f32; EMBED_DIM],
        new_bias: &[f32; EMBED_DIM],
    ) -> f32 {
        let mut s = 0.0f32;
        let g = &self.d_node_bias[i];
        for d in 0..EMBED_DIM {
            s += g[d] * (new_bias[d] - old_bias[d]);
        }
        s
    }
}

/// Statistics returned alongside an incremental delta evaluation.
#[derive(Clone, Copy, Debug)]
pub struct DeltaEvalReport {
    /// New predicted cost after the local edit.
    pub new_pred: f32,
    /// `new_pred - old_pred`.
    pub cost_delta: f32,
    /// Number of nodes recomputed in the forward cone.
    pub fwd_recomputed: usize,
    /// Number of nodes recomputed in the backward cone.
    pub bwd_recomputed: usize,
    /// Total nodes in the circuit.
    pub total_nodes: usize,
}

/// [`FactorCostModel`] adapter around [`CircuitMatrixEvaluator`] with a
/// per-model [`KernelSummaryCache`].
///
/// Implements the exact same trait as [`CostModel`] in `pixelflow-search`:
/// both `OpKind` and `Kernel` summarize to `[f32; EMBED_DIM]`, and
/// `score_arena` scores any DAG mixing primitive ops and opaque `Apply` calls.
pub struct CircuitCostModel {
    evaluator: CircuitMatrixEvaluator,
    vocab: OpVocab,
    cache: RefCell<KernelSummaryCache>,
}

impl CircuitCostModel {
    /// Wrap a trained `evaluator` and `vocab` with an empty summary cache.
    #[must_use]
    pub fn new(evaluator: CircuitMatrixEvaluator, vocab: OpVocab) -> Self {
        Self {
            evaluator,
            vocab,
            cache: RefCell::new(KernelSummaryCache::new()),
        }
    }

    /// Borrow the underlying evaluator.
    #[must_use]
    pub fn evaluator(&self) -> &CircuitMatrixEvaluator {
        &self.evaluator
    }

    /// Number of cached callee kernel summaries.
    #[must_use]
    pub fn cached_kernels(&self) -> usize {
        self.cache.borrow().len()
    }
}

impl FactorCostModel for CircuitCostModel {
    type Summary = [f32; EMBED_DIM];

    fn summarize_op(&self, op: OpKind) -> Self::Summary {
        self.evaluator.e_op[self.vocab.index(op)]
    }

    fn summarize_kernel(&self, kernel: &Kernel) -> Self::Summary {
        let key = kernel.term().key();
        if let Some(&cached) = self.cache.borrow().get(&key) {
            return cached;
        }
        let mut arena = ExprArena::new();
        let root = arena.splice_term(kernel.term());
        let dag = FactorDag::from_arena(&arena, root);
        let circuit = CircuitMatrices::from_dag(&dag);
        let summary = self.evaluator.summarize_kernel(&circuit, &self.vocab);
        self.cache.borrow_mut().insert(key, summary);
        summary
    }

    fn score_arena(&self, arena: &ExprArena, root: ExprId) -> f64 {
        let dag = FactorDag::from_arena(arena, root);
        let circuit = CircuitMatrices::from_dag(&dag);
        let mut cache = self.cache.borrow_mut();
        f64::from(
            self.evaluator
                .predict_with_cache(&circuit, &self.vocab, &mut cache),
        )
    }
}

/// Bidirectional evaluator operating directly on the nilpotent circuit
/// matrices `(A, B, C, D, b)` and their transposes `(Aᵀ, Bᵀ, Cᵀ)`.
///
/// - **Forward nilpotent sweep** (`0..N`) solves
///   `h_fwd = tanh(e_node + W_A (A h_fwd) + W_BC (B h_fwd + C h_fwd) + W_prod ((B h_fwd) ⊙ (C h_fwd)))`,
///   capturing ancestor depth, associativity, and FMA chaining.
/// - **Backward transpose sweep** (`N-1..0`) solves
///   `h_bwd = tanh(e_node + W_At (Aᵀ h_bwd) + W_BCt ((Bᵀ + Cᵀ) h_bwd))`,
///   capturing fan-out, CSE sharing, and downstream consumer pressure.
/// - **Permutation-invariant readout** pools `[h_fwd[root], Σ h_fwd, Σ h_bwd]`.
#[derive(Clone, Debug)]
pub struct CircuitMatrixEvaluator {
    pub e_var: [[f32; EMBED_DIM]; VAR_SLOTS],
    pub w_const: [[f32; CONST_FEATS]; EMBED_DIM],
    pub b_const: [f32; EMBED_DIM],
    pub e_op: Vec<[f32; EMBED_DIM]>,
    pub w_a: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_bc: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_prod: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_at: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_bct: [[f32; EMBED_DIM]; EMBED_DIM],
    /// Projects a callee kernel's `[h_fwd[root], Σ h_fwd, Σ h_bwd]` summary
    /// into the exact same `EMBED_DIM` space as `e_op[op]`.
    pub w_call: [[f32; 3 * EMBED_DIM]; EMBED_DIM],
    pub b_call: [f32; EMBED_DIM],
    /// Extensive (unbounded linear) readout weights over `acc_fwd * ACC_SCALE`
    /// and `acc_bwd * ACC_SCALE` — lets the model represent additive throughput
    /// scaling without saturating through `tanh` (zero hardcoded priors).
    pub w_lin_fwd: [f32; EMBED_DIM],
    pub w_lin_bwd: [f32; EMBED_DIM],
    /// Intensive (scale-free) readout MLP over `[h_fwd[root], mean_fwd, mean_bwd]`.
    pub w_r1: [[f32; 3 * EMBED_DIM]; READOUT_HIDDEN],
    pub b_r1: [f32; READOUT_HIDDEN],
    pub w_r2: [f32; READOUT_HIDDEN],
    pub b_r2: f32,
}

/// Cached activations for [`CircuitMatrixEvaluator::backward`].
#[derive(Clone, Debug)]
pub struct CircuitForwardCache {
    pub h_fwd: Vec<[f32; EMBED_DIM]>,
    pub h_bwd: Vec<[f32; EMBED_DIM]>,
    pub node_z: Vec<f32>,
    pub total_cost: f32,
    pub readout_in: [f32; 3 * EMBED_DIM],
    pub pred: f32,
    /// Recursive forward caches for opaque callee kernels referenced in this circuit.
    pub callee_caches: HashMap<KernelKey, CircuitForwardCache>,
    /// Projected `EMBED_DIM` summary per callee kernel (`w_call * callee.readout_in + b_call`).
    pub callee_summaries: HashMap<KernelKey, [f32; EMBED_DIM]>,
}

/// Gradient accumulator for [`CircuitMatrixEvaluator`].
#[derive(Clone, Debug)]
pub struct CircuitGrads {
    pub e_var: [[f32; EMBED_DIM]; VAR_SLOTS],
    pub w_const: [[f32; CONST_FEATS]; EMBED_DIM],
    pub b_const: [f32; EMBED_DIM],
    pub e_op: Vec<[f32; EMBED_DIM]>,
    pub w_a: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_bc: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_prod: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_at: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_bct: [[f32; EMBED_DIM]; EMBED_DIM],
    pub w_call: [[f32; 3 * EMBED_DIM]; EMBED_DIM],
    pub b_call: [f32; EMBED_DIM],
    pub w_lin_fwd: [f32; EMBED_DIM],
    pub w_lin_bwd: [f32; EMBED_DIM],
    pub w_r1: [[f32; 3 * EMBED_DIM]; READOUT_HIDDEN],
    pub b_r1: [f32; READOUT_HIDDEN],
    pub w_r2: [f32; READOUT_HIDDEN],
    pub b_r2: f32,
}

impl CircuitGrads {
    #[must_use]
    pub fn zeros(vocab_len: usize) -> Self {
        Self {
            e_var: [[0.0; EMBED_DIM]; VAR_SLOTS],
            w_const: [[0.0; CONST_FEATS]; EMBED_DIM],
            b_const: [0.0; EMBED_DIM],
            e_op: vec![[0.0; EMBED_DIM]; vocab_len],
            w_a: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_bc: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_prod: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_at: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_bct: [[0.0; EMBED_DIM]; EMBED_DIM],
            w_call: [[0.0; 3 * EMBED_DIM]; EMBED_DIM],
            b_call: [0.0; EMBED_DIM],
            w_lin_fwd: [0.0; EMBED_DIM],
            w_lin_bwd: [0.0; EMBED_DIM],
            w_r1: [[0.0; 3 * EMBED_DIM]; READOUT_HIDDEN],
            b_r1: [0.0; READOUT_HIDDEN],
            w_r2: [0.0; READOUT_HIDDEN],
            b_r2: 0.0,
        }
    }

    pub fn zero(&mut self) {
        for v in self.as_flat_mut() {
            *v = 0.0;
        }
    }

    pub fn scale(&mut self, s: f32) {
        for v in self.as_flat_mut() {
            *v *= s;
        }
    }

    fn as_flat_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.e_var
            .iter_mut()
            .flatten()
            .chain(self.w_const.iter_mut().flatten())
            .chain(self.b_const.iter_mut())
            .chain(self.e_op.iter_mut().flatten())
            .chain(self.w_a.iter_mut().flatten())
            .chain(self.w_bc.iter_mut().flatten())
            .chain(self.w_prod.iter_mut().flatten())
            .chain(self.w_at.iter_mut().flatten())
            .chain(self.w_bct.iter_mut().flatten())
            .chain(self.w_call.iter_mut().flatten())
            .chain(self.b_call.iter_mut())
            .chain(self.w_lin_fwd.iter_mut())
            .chain(self.w_lin_bwd.iter_mut())
            .chain(self.w_r1.iter_mut().flatten())
            .chain(self.b_r1.iter_mut())
            .chain(self.w_r2.iter_mut())
            .chain(std::iter::once(&mut self.b_r2))
    }

    fn as_flat(&self) -> impl Iterator<Item = f32> + '_ {
        self.e_var
            .iter()
            .flatten()
            .chain(self.w_const.iter().flatten())
            .chain(self.b_const.iter())
            .chain(self.e_op.iter().flatten())
            .chain(self.w_a.iter().flatten())
            .chain(self.w_bc.iter().flatten())
            .chain(self.w_prod.iter().flatten())
            .chain(self.w_at.iter().flatten())
            .chain(self.w_bct.iter().flatten())
            .chain(self.w_call.iter().flatten())
            .chain(self.b_call.iter())
            .chain(self.w_lin_fwd.iter())
            .chain(self.w_lin_bwd.iter())
            .chain(self.w_r1.iter().flatten())
            .chain(self.b_r1.iter())
            .chain(self.w_r2.iter())
            .chain(std::iter::once(&self.b_r2))
            .copied()
    }
}

impl CircuitMatrixEvaluator {
    /// Initialize with Xavier-scaled random weights.
    #[must_use]
    pub fn new(vocab: &OpVocab, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d_scale = (1.0 / (EMBED_DIM as f32)).sqrt() * 0.6;
        let r1_scale = (1.0 / ((3 * EMBED_DIM) as f32)).sqrt();
        let r2_scale = (1.0 / (READOUT_HIDDEN as f32)).sqrt();

        fn init_mat(rng: &mut Rng, scale: f32) -> [[f32; EMBED_DIM]; EMBED_DIM] {
            let mut m = [[0.0f32; EMBED_DIM]; EMBED_DIM];
            for row in &mut m {
                for cell in row {
                    *cell = rng.next_f32(scale);
                }
            }
            m
        }

        let mut e_var = [[0.0f32; EMBED_DIM]; VAR_SLOTS];
        for row in &mut e_var {
            for cell in row {
                *cell = rng.next_f32(0.5);
            }
        }
        let mut w_const = [[0.0f32; CONST_FEATS]; EMBED_DIM];
        for row in &mut w_const {
            for cell in row {
                *cell = rng.next_f32(0.5);
            }
        }
        let mut e_op = vec![[0.0f32; EMBED_DIM]; vocab.len()];
        for row in &mut e_op {
            for cell in row {
                *cell = rng.next_f32(0.4);
            }
        }
        let mut w_call = [[0.0f32; 3 * EMBED_DIM]; EMBED_DIM];
        for row in &mut w_call {
            for cell in row {
                *cell = rng.next_f32(r1_scale);
            }
        }
        let mut w_r1 = [[0.0f32; 3 * EMBED_DIM]; READOUT_HIDDEN];
        for row in &mut w_r1 {
            for cell in row {
                *cell = rng.next_f32(r1_scale);
            }
        }
        let mut w_r2 = [0.0f32; READOUT_HIDDEN];
        for cell in &mut w_r2 {
            *cell = rng.next_f32(r2_scale);
        }

        let mut w_lin_fwd = [0.0f32; EMBED_DIM];
        let mut w_lin_bwd = [0.0f32; EMBED_DIM];
        for i in 0..EMBED_DIM {
            w_lin_fwd[i] = rng.next_f32(r2_scale);
            w_lin_bwd[i] = rng.next_f32(r2_scale);
        }

        Self {
            e_var,
            w_const,
            b_const: [0.0; EMBED_DIM],
            e_op,
            w_a: init_mat(&mut rng, d_scale),
            w_bc: init_mat(&mut rng, d_scale),
            w_prod: init_mat(&mut rng, d_scale),
            w_at: init_mat(&mut rng, d_scale),
            w_bct: init_mat(&mut rng, d_scale),
            w_call,
            b_call: [0.0; EMBED_DIM],
            w_lin_fwd,
            w_lin_bwd,
            w_r1,
            b_r1: [0.0; READOUT_HIDDEN],
            w_r2,
            b_r2: 0.0,
        }
    }

    /// Total trainable scalar parameters.
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.as_flat().count()
    }

    fn as_flat_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.e_var
            .iter_mut()
            .flatten()
            .chain(self.w_const.iter_mut().flatten())
            .chain(self.b_const.iter_mut())
            .chain(self.e_op.iter_mut().flatten())
            .chain(self.w_a.iter_mut().flatten())
            .chain(self.w_bc.iter_mut().flatten())
            .chain(self.w_prod.iter_mut().flatten())
            .chain(self.w_at.iter_mut().flatten())
            .chain(self.w_bct.iter_mut().flatten())
            .chain(self.w_call.iter_mut().flatten())
            .chain(self.b_call.iter_mut())
            .chain(self.w_lin_fwd.iter_mut())
            .chain(self.w_lin_bwd.iter_mut())
            .chain(self.w_r1.iter_mut().flatten())
            .chain(self.b_r1.iter_mut())
            .chain(self.w_r2.iter_mut())
            .chain(std::iter::once(&mut self.b_r2))
    }

    fn as_flat(&self) -> impl Iterator<Item = f32> + '_ {
        self.e_var
            .iter()
            .flatten()
            .chain(self.w_const.iter().flatten())
            .chain(self.b_const.iter())
            .chain(self.e_op.iter().flatten())
            .chain(self.w_a.iter().flatten())
            .chain(self.w_bc.iter().flatten())
            .chain(self.w_prod.iter().flatten())
            .chain(self.w_at.iter().flatten())
            .chain(self.w_bct.iter().flatten())
            .chain(self.w_call.iter().flatten())
            .chain(self.b_call.iter())
            .chain(self.w_lin_fwd.iter())
            .chain(self.w_lin_bwd.iter())
            .chain(self.w_r1.iter().flatten())
            .chain(self.b_r1.iter())
            .chain(self.w_r2.iter())
            .chain(std::iter::once(&self.b_r2))
            .copied()
    }

    #[inline]
    fn project_summary(&self, readout_in: &[f32; 3 * EMBED_DIM]) -> [f32; EMBED_DIM] {
        let mut out = self.b_call;
        matvec_add(&mut out, &self.w_call, readout_in);
        out
    }

    /// Compute the `EMBED_DIM` summary embedding of a kernel circuit once,
    /// in the exact same vector space as `e_op[op]`.
    #[must_use]
    pub fn summarize_kernel(&self, circuit: &CircuitMatrices, vocab: &OpVocab) -> [f32; EMBED_DIM] {
        let cache = self.forward(circuit, vocab);
        self.project_summary(&cache.readout_in)
    }

    #[inline]
    fn node_bias(
        &self,
        tag: NodeTag,
        vocab: &OpVocab,
        callee_summaries: &KernelSummaryCache,
    ) -> [f32; EMBED_DIM] {
        match tag {
            NodeTag::Var(v) => self.e_var[(v as usize) % VAR_SLOTS],
            NodeTag::Param(_) => self.e_op[vocab.index(OpKind::Param)],
            NodeTag::Uniform(_) => self.e_op[vocab.index(OpKind::Uniform)],
            NodeTag::Const(c) => {
                let mut p = self.b_const;
                let cf = raw_const_feats(c);
                matvec_add(&mut p, &self.w_const, &cf);
                p
            }
            NodeTag::Int(i) => {
                let mut p = self.b_const;
                let cf = raw_const_feats(i as f32);
                matvec_add(&mut p, &self.w_const, &cf);
                p
            }
            NodeTag::Mask(b) => {
                let mut p = self.b_const;
                let cf = raw_const_feats(if b { 1.0 } else { 0.0 });
                matvec_add(&mut p, &self.w_const, &cf);
                p
            }
            NodeTag::Op(op) => self.e_op[vocab.index(op)],
            NodeTag::Kernel(key) => callee_summaries.get(&key).copied().unwrap_or(self.b_call),
        }
    }

    /// Evaluate the bidirectional nilpotent circuit operator (recursively
    /// summarizing any opaque callee kernels referenced by `NodeTag::Kernel`).
    #[must_use]
    pub fn forward(&self, circuit: &CircuitMatrices, vocab: &OpVocab) -> CircuitForwardCache {
        let mut callee_caches = HashMap::with_capacity(circuit.callees.len());
        let mut callee_summaries = HashMap::with_capacity(circuit.callees.len());
        for (&key, sub) in &circuit.callees {
            let sub_cache = self.forward(sub, vocab);
            let summary = self.project_summary(&sub_cache.readout_in);
            callee_summaries.insert(key, summary);
            callee_caches.insert(key, sub_cache);
        }
        self.forward_with_summaries(circuit, vocab, callee_caches, callee_summaries)
    }

    /// Fast `O(1)`-per-call-site inference using precomputed callee summaries
    /// from `cache` (computing and inserting any cache misses on demand).
    #[must_use]
    pub fn predict_with_cache(
        &self,
        circuit: &CircuitMatrices,
        vocab: &OpVocab,
        cache: &mut KernelSummaryCache,
    ) -> f32 {
        for (&key, sub) in &circuit.callees {
            cache
                .entry(key)
                .or_insert_with(|| self.summarize_kernel(sub, vocab));
        }
        let n = circuit.num_nodes;
        let mut h_fwd = vec![[0.0f32; EMBED_DIM]; n];
        let mut h_bwd = vec![[0.0f32; EMBED_DIM]; n];
        let mut acc_fwd = [0.0f32; EMBED_DIM];
        let mut acc_bwd = [0.0f32; EMBED_DIM];

        for i in 0..n {
            let mut pre = self.node_bias(circuit.tags[i], vocab, cache);
            if !circuit.a_in[i].is_empty() {
                let mut sum_a = [0.0f32; EMBED_DIM];
                for &j in &circuit.a_in[i] {
                    for d in 0..EMBED_DIM {
                        sum_a[d] += h_fwd[j][d];
                    }
                }
                matvec_add(&mut pre, &self.w_a, &sum_a);
            }
            if !circuit.b_in[i].is_empty() || !circuit.c_in[i].is_empty() {
                let mut bh = [0.0f32; EMBED_DIM];
                for &j in &circuit.b_in[i] {
                    for d in 0..EMBED_DIM {
                        bh[d] += h_fwd[j][d];
                    }
                }
                let mut ch = [0.0f32; EMBED_DIM];
                for &j in &circuit.c_in[i] {
                    for d in 0..EMBED_DIM {
                        ch[d] += h_fwd[j][d];
                    }
                }
                let mut bc_sum = [0.0f32; EMBED_DIM];
                let mut bc_prod = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    bc_sum[d] = bh[d] + ch[d];
                    bc_prod[d] = bh[d] * ch[d];
                }
                matvec_add(&mut pre, &self.w_bc, &bc_sum);
                matvec_add(&mut pre, &self.w_prod, &bc_prod);
            }
            let mut hi = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                let t = pre[d].tanh();
                hi[d] = t;
                acc_fwd[d] += t;
            }
            h_fwd[i] = hi;
        }

        for i in (0..n).rev() {
            let mut pre = self.node_bias(circuit.tags[i], vocab, cache);
            if !circuit.a_out[i].is_empty() {
                let mut sum_at = [0.0f32; EMBED_DIM];
                for &p in &circuit.a_out[i] {
                    for d in 0..EMBED_DIM {
                        sum_at[d] += h_bwd[p][d];
                    }
                }
                matvec_add(&mut pre, &self.w_at, &sum_at);
            }
            if !circuit.b_out[i].is_empty() || !circuit.c_out[i].is_empty() {
                let mut sum_bct = [0.0f32; EMBED_DIM];
                for &p in circuit.b_out[i].iter().chain(circuit.c_out[i].iter()) {
                    for d in 0..EMBED_DIM {
                        sum_bct[d] += h_bwd[p][d];
                    }
                }
                matvec_add(&mut pre, &self.w_bct, &sum_bct);
            }
            let mut hi = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                let t = pre[d].tanh();
                hi[d] = t;
                acc_bwd[d] += t;
            }
            h_bwd[i] = hi;
        }

        let mut total_cost = 0.0f32;
        for i in 0..n {
            total_cost += self.eval_node_cost(&h_fwd[i], &h_bwd[i]);
        }
        (total_cost + LOG_TIME_EPS).ln()
    }

    fn forward_with_summaries(
        &self,
        circuit: &CircuitMatrices,
        vocab: &OpVocab,
        callee_caches: HashMap<KernelKey, CircuitForwardCache>,
        callee_summaries: KernelSummaryCache,
    ) -> CircuitForwardCache {
        let n = circuit.num_nodes;
        let mut h_fwd = vec![[0.0f32; EMBED_DIM]; n];
        let mut h_bwd = vec![[0.0f32; EMBED_DIM]; n];
        let mut acc_fwd = [0.0f32; EMBED_DIM];
        let mut acc_bwd = [0.0f32; EMBED_DIM];

        // 1. Forward nilpotent sweep along (A, B, C): 0..N
        for i in 0..n {
            let mut pre = self.node_bias(circuit.tags[i], vocab, &callee_summaries);

            if !circuit.a_in[i].is_empty() {
                let mut sum_a = [0.0f32; EMBED_DIM];
                for &j in &circuit.a_in[i] {
                    for d in 0..EMBED_DIM {
                        sum_a[d] += h_fwd[j][d];
                    }
                }
                matvec_add(&mut pre, &self.w_a, &sum_a);
            }

            if !circuit.b_in[i].is_empty() || !circuit.c_in[i].is_empty() {
                let mut bh = [0.0f32; EMBED_DIM];
                for &j in &circuit.b_in[i] {
                    for d in 0..EMBED_DIM {
                        bh[d] += h_fwd[j][d];
                    }
                }
                let mut ch = [0.0f32; EMBED_DIM];
                for &j in &circuit.c_in[i] {
                    for d in 0..EMBED_DIM {
                        ch[d] += h_fwd[j][d];
                    }
                }
                let mut bc_sum = [0.0f32; EMBED_DIM];
                let mut bc_prod = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    bc_sum[d] = bh[d] + ch[d];
                    bc_prod[d] = bh[d] * ch[d];
                }
                matvec_add(&mut pre, &self.w_bc, &bc_sum);
                matvec_add(&mut pre, &self.w_prod, &bc_prod);
            }

            let mut hi = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                let t = pre[d].tanh();
                hi[d] = t;
                acc_fwd[d] += t;
            }
            h_fwd[i] = hi;
        }

        // 2. Backward transpose nilpotent sweep along (Aᵀ, Bᵀ, Cᵀ): N-1..0
        for i in (0..n).rev() {
            let mut pre = self.node_bias(circuit.tags[i], vocab, &callee_summaries);

            if !circuit.a_out[i].is_empty() {
                let mut sum_at = [0.0f32; EMBED_DIM];
                for &p in &circuit.a_out[i] {
                    for d in 0..EMBED_DIM {
                        sum_at[d] += h_bwd[p][d];
                    }
                }
                matvec_add(&mut pre, &self.w_at, &sum_at);
            }

            if !circuit.b_out[i].is_empty() || !circuit.c_out[i].is_empty() {
                let mut sum_bct = [0.0f32; EMBED_DIM];
                for &p in circuit.b_out[i].iter().chain(circuit.c_out[i].iter()) {
                    for d in 0..EMBED_DIM {
                        sum_bct[d] += h_bwd[p][d];
                    }
                }
                matvec_add(&mut pre, &self.w_bct, &sum_bct);
            }

            let mut hi = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                let t = pre[d].tanh();
                hi[d] = t;
                acc_bwd[d] += t;
            }
            h_bwd[i] = hi;
        }

        // 3. Strictly-positive per-node readout:
        //    `pred = ln(Σ_i softplus(w_lin_fwd · h_fwd[i] + w_lin_bwd · h_bwd[i] + b_r2) + eps)`
        //    Also builds `readout_in = [h_fwd[root], mean_fwd, mean_bwd]` for
        //    opaque callee kernel summarization (`w_call`).
        let inv_n = if n > 0 { 1.0 / n as f32 } else { 0.0 };
        let mut readout_in = [0.0f32; 3 * EMBED_DIM];
        if n > 0 {
            readout_in[..EMBED_DIM].copy_from_slice(&h_fwd[circuit.root]);
        }
        for d in 0..EMBED_DIM {
            readout_in[EMBED_DIM + d] = acc_fwd[d] * inv_n;
            readout_in[2 * EMBED_DIM + d] = acc_bwd[d] * inv_n;
        }

        let mut node_z = Vec::with_capacity(n);
        let mut total_cost = 0.0f32;
        for i in 0..n {
            let z = self.eval_node_logit(&h_fwd[i], &h_bwd[i]);
            node_z.push(z);
            total_cost += softplus(z);
        }
        let pred = (total_cost + LOG_TIME_EPS).ln();

        CircuitForwardCache {
            h_fwd,
            h_bwd,
            node_z,
            total_cost,
            readout_in,
            pred,
            callee_caches,
            callee_summaries,
        }
    }

    /// Inference-only scalar prediction.
    #[must_use]
    pub fn predict(&self, circuit: &CircuitMatrices, vocab: &OpVocab) -> f32 {
        self.forward(circuit, vocab).pred
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_node_fwd(
        &self,
        circuit: &CircuitMatrices,
        i: usize,
        tag_override: Option<NodeTag>,
        h_fwd: &[[f32; EMBED_DIM]],
        vocab: &OpVocab,
        cache: &KernelSummaryCache,
    ) -> [f32; EMBED_DIM] {
        let tag = tag_override.unwrap_or(circuit.tags[i]);
        let mut pre = self.node_bias(tag, vocab, cache);
        if !circuit.a_in[i].is_empty() {
            let mut sum_a = [0.0f32; EMBED_DIM];
            for &j in &circuit.a_in[i] {
                for d in 0..EMBED_DIM {
                    sum_a[d] += h_fwd[j][d];
                }
            }
            matvec_add(&mut pre, &self.w_a, &sum_a);
        }
        if !circuit.b_in[i].is_empty() || !circuit.c_in[i].is_empty() {
            let mut bh = [0.0f32; EMBED_DIM];
            for &j in &circuit.b_in[i] {
                for d in 0..EMBED_DIM {
                    bh[d] += h_fwd[j][d];
                }
            }
            let mut ch = [0.0f32; EMBED_DIM];
            for &j in &circuit.c_in[i] {
                for d in 0..EMBED_DIM {
                    ch[d] += h_fwd[j][d];
                }
            }
            let mut bc_sum = [0.0f32; EMBED_DIM];
            let mut bc_prod = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                bc_sum[d] = bh[d] + ch[d];
                bc_prod[d] = bh[d] * ch[d];
            }
            matvec_add(&mut pre, &self.w_bc, &bc_sum);
            matvec_add(&mut pre, &self.w_prod, &bc_prod);
        }
        let mut hi = [0.0f32; EMBED_DIM];
        for d in 0..EMBED_DIM {
            hi[d] = pre[d].tanh();
        }
        hi
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_node_bwd(
        &self,
        circuit: &CircuitMatrices,
        i: usize,
        tag_override: Option<NodeTag>,
        h_bwd: &[[f32; EMBED_DIM]],
        vocab: &OpVocab,
        cache: &KernelSummaryCache,
    ) -> [f32; EMBED_DIM] {
        let tag = tag_override.unwrap_or(circuit.tags[i]);
        let mut pre = self.node_bias(tag, vocab, cache);
        if !circuit.a_out[i].is_empty() {
            let mut sum_at = [0.0f32; EMBED_DIM];
            for &p in &circuit.a_out[i] {
                for d in 0..EMBED_DIM {
                    sum_at[d] += h_bwd[p][d];
                }
            }
            matvec_add(&mut pre, &self.w_at, &sum_at);
        }
        if !circuit.b_out[i].is_empty() || !circuit.c_out[i].is_empty() {
            let mut sum_bct = [0.0f32; EMBED_DIM];
            for &p in circuit.b_out[i].iter().chain(circuit.c_out[i].iter()) {
                for d in 0..EMBED_DIM {
                    sum_bct[d] += h_bwd[p][d];
                }
            }
            matvec_add(&mut pre, &self.w_bct, &sum_bct);
        }
        let mut hi = [0.0f32; EMBED_DIM];
        for d in 0..EMBED_DIM {
            hi[d] = pre[d].tanh();
        }
        hi
    }

    #[inline]
    fn eval_node_logit(&self, hf: &[f32; EMBED_DIM], hb: &[f32; EMBED_DIM]) -> f32 {
        let mut z = self.b_r2;
        for d in 0..EMBED_DIM {
            z += self.w_lin_fwd[d] * hf[d] + self.w_lin_bwd[d] * hb[d];
        }
        z
    }

    #[inline]
    fn eval_node_cost(&self, hf: &[f32; EMBED_DIM], hb: &[f32; EMBED_DIM]) -> f32 {
        softplus(self.eval_node_logit(hf, hb))
    }

    /// Encode `circuit` once into a reusable [`IncrementalCircuitState`] for
    /// NNUE-style sparse delta updates.
    #[must_use]
    pub fn init_incremental_state(
        &self,
        circuit: &CircuitMatrices,
        vocab: &OpVocab,
        cache: &mut KernelSummaryCache,
    ) -> IncrementalCircuitState {
        for (&key, sub) in &circuit.callees {
            cache
                .entry(key)
                .or_insert_with(|| self.summarize_kernel(sub, vocab));
        }
        let n = circuit.num_nodes;
        let mut h_fwd = vec![[0.0f32; EMBED_DIM]; n];
        let mut h_bwd = vec![[0.0f32; EMBED_DIM]; n];

        for i in 0..n {
            h_fwd[i] = self.eval_node_fwd(circuit, i, None, &h_fwd, vocab, cache);
        }
        for i in (0..n).rev() {
            h_bwd[i] = self.eval_node_bwd(circuit, i, None, &h_bwd, vocab, cache);
        }

        let mut node_cost = Vec::with_capacity(n);
        let mut total_cost = 0.0f32;
        for i in 0..n {
            let c = self.eval_node_cost(&h_fwd[i], &h_bwd[i]);
            node_cost.push(c);
            total_cost += c;
        }
        let pred = (total_cost + LOG_TIME_EPS).ln();
        IncrementalCircuitState {
            h_fwd,
            h_bwd,
            node_cost,
            total_cost,
            pred,
        }
    }

    /// Speculatively evaluate replacing node `edited_node`'s tag with `new_tag`
    /// using sparse cone propagation — without mutating `state` or `circuit`.
    ///
    /// Exact: matches a full re-evaluation of the modified circuit to floating-
    /// point precision (`< 1e-5`), while touching only the forward descendant
    /// cone and backward ancestor cone of the edit.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn score_node_swap_delta(
        &self,
        circuit: &CircuitMatrices,
        state: &IncrementalCircuitState,
        edited_node: usize,
        new_tag: NodeTag,
        vocab: &OpVocab,
        cache: &KernelSummaryCache,
    ) -> DeltaEvalReport {
        let n = circuit.num_nodes;
        debug_assert!(edited_node < n);

        // 1. Mark forward descendant cone starting at `edited_node`.
        let mut fwd_dirty = vec![false; n];
        fwd_dirty[edited_node] = true;
        let mut fwd_cone = Vec::new();
        for i in edited_node..n {
            if !fwd_dirty[i] {
                continue;
            }
            fwd_cone.push(i);
            for &p in circuit.a_out[i]
                .iter()
                .chain(circuit.b_out[i].iter())
                .chain(circuit.c_out[i].iter())
            {
                fwd_dirty[p] = true;
            }
        }

        // 2. Mark backward ancestor cone starting ONLY at `edited_node`.
        let mut bwd_dirty = vec![false; n];
        bwd_dirty[edited_node] = true;
        let mut bwd_cone = Vec::new();
        for i in (0..=edited_node).rev() {
            if !bwd_dirty[i] {
                continue;
            }
            bwd_cone.push(i);
            for &j in circuit.a_in[i]
                .iter()
                .chain(circuit.b_in[i].iter())
                .chain(circuit.c_in[i].iter())
            {
                bwd_dirty[j] = true;
            }
        }

        // 3. Recompute only `fwd_cone` (dense slot table avoids HashMap hashing).
        let mut fwd_slot = vec![usize::MAX; n];
        let mut fwd_vals: Vec<[f32; EMBED_DIM]> = Vec::with_capacity(fwd_cone.len());
        for &i in &fwd_cone {
            let tag = if i == edited_node {
                new_tag
            } else {
                circuit.tags[i]
            };
            let mut pre = self.node_bias(tag, vocab, cache);
            if !circuit.a_in[i].is_empty() {
                let mut sum_a = [0.0f32; EMBED_DIM];
                for &j in &circuit.a_in[i] {
                    let s = fwd_slot[j];
                    let hj = if s != usize::MAX {
                        &fwd_vals[s]
                    } else {
                        &state.h_fwd[j]
                    };
                    for d in 0..EMBED_DIM {
                        sum_a[d] += hj[d];
                    }
                }
                matvec_add(&mut pre, &self.w_a, &sum_a);
            }
            if !circuit.b_in[i].is_empty() || !circuit.c_in[i].is_empty() {
                let mut bh = [0.0f32; EMBED_DIM];
                for &j in &circuit.b_in[i] {
                    let s = fwd_slot[j];
                    let hj = if s != usize::MAX {
                        &fwd_vals[s]
                    } else {
                        &state.h_fwd[j]
                    };
                    for d in 0..EMBED_DIM {
                        bh[d] += hj[d];
                    }
                }
                let mut ch = [0.0f32; EMBED_DIM];
                for &j in &circuit.c_in[i] {
                    let s = fwd_slot[j];
                    let hj = if s != usize::MAX {
                        &fwd_vals[s]
                    } else {
                        &state.h_fwd[j]
                    };
                    for d in 0..EMBED_DIM {
                        ch[d] += hj[d];
                    }
                }
                let mut bc_sum = [0.0f32; EMBED_DIM];
                let mut bc_prod = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    bc_sum[d] = bh[d] + ch[d];
                    bc_prod[d] = bh[d] * ch[d];
                }
                matvec_add(&mut pre, &self.w_bc, &bc_sum);
                matvec_add(&mut pre, &self.w_prod, &bc_prod);
            }
            let mut new_h = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                new_h[d] = pre[d].tanh();
            }
            fwd_slot[i] = fwd_vals.len();
            fwd_vals.push(new_h);
        }

        // 4. Recompute only `bwd_cone` (already in reverse topological order).
        let mut bwd_slot = vec![usize::MAX; n];
        let mut bwd_vals: Vec<[f32; EMBED_DIM]> = Vec::with_capacity(bwd_cone.len());
        for &i in &bwd_cone {
            let tag = if i == edited_node {
                new_tag
            } else {
                circuit.tags[i]
            };
            let mut pre = self.node_bias(tag, vocab, cache);
            if !circuit.a_out[i].is_empty() {
                let mut sum_at = [0.0f32; EMBED_DIM];
                for &p in &circuit.a_out[i] {
                    let s = bwd_slot[p];
                    let hp = if s != usize::MAX {
                        &bwd_vals[s]
                    } else {
                        &state.h_bwd[p]
                    };
                    for d in 0..EMBED_DIM {
                        sum_at[d] += hp[d];
                    }
                }
                matvec_add(&mut pre, &self.w_at, &sum_at);
            }
            if !circuit.b_out[i].is_empty() || !circuit.c_out[i].is_empty() {
                let mut sum_bct = [0.0f32; EMBED_DIM];
                for &p in circuit.b_out[i].iter().chain(circuit.c_out[i].iter()) {
                    let s = bwd_slot[p];
                    let hp = if s != usize::MAX {
                        &bwd_vals[s]
                    } else {
                        &state.h_bwd[p]
                    };
                    for d in 0..EMBED_DIM {
                        sum_bct[d] += hp[d];
                    }
                }
                matvec_add(&mut pre, &self.w_bct, &sum_bct);
            }
            let mut new_h = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                new_h[d] = pre[d].tanh();
            }
            bwd_slot[i] = bwd_vals.len();
            bwd_vals.push(new_h);
        }

        // 5. Incrementally update scalar `total_cost` over `fwd_cone ∪ bwd_cone`
        //    (note: `edited_node` is in both cones, so only update it once).
        let mut total_cost = state.total_cost;
        for &i in &fwd_cone {
            let hf = &fwd_vals[fwd_slot[i]];
            let bs = bwd_slot[i];
            let hb = if bs != usize::MAX {
                &bwd_vals[bs]
            } else {
                &state.h_bwd[i]
            };
            total_cost += self.eval_node_cost(hf, hb) - state.node_cost[i];
        }
        for &i in &bwd_cone {
            if fwd_slot[i] != usize::MAX {
                continue;
            }
            let hf = &state.h_fwd[i];
            let hb = &bwd_vals[bwd_slot[i]];
            total_cost += self.eval_node_cost(hf, hb) - state.node_cost[i];
        }
        let new_pred = (total_cost + LOG_TIME_EPS).ln();
        DeltaEvalReport {
            new_pred,
            cost_delta: new_pred - state.pred,
            fwd_recomputed: fwd_cone.len(),
            bwd_recomputed: bwd_cone.len(),
            total_nodes: n,
        }
    }

    /// Compute the node bias embedding `e_node(tag)` for any `NodeTag` (used
    /// when scoring candidate node swaps via [`CircuitInputGrads::estimate_node_swap`]).
    #[inline]
    #[must_use]
    pub fn tag_embedding(
        &self,
        tag: NodeTag,
        vocab: &OpVocab,
        cache: &KernelSummaryCache,
    ) -> [f32; EMBED_DIM] {
        self.node_bias(tag, vocab, cache)
    }

    /// Differentiate predicted cost `T̂` with respect to the circuit's own
    /// structure `(A, B, C, e_node)` in a single `O(|E|)` backward pass with
    /// model weights `θ` frozen.
    #[must_use]
    pub fn circuit_input_gradients(
        &self,
        circuit: &CircuitMatrices,
        vocab: &OpVocab,
        cache: &mut KernelSummaryCache,
    ) -> CircuitInputGrads {
        let n = circuit.num_nodes;
        let state = self.init_incremental_state(circuit, vocab, cache);

        // Strictly-positive per-node readout backward:
        //   pred = ln(Σ_i softplus(z_i) + LOG_TIME_EPS)
        //   d_pred / d_z_i = sigmoid(z_i) / (total_cost + LOG_TIME_EPS)
        let inv_total = 1.0 / (state.total_cost + LOG_TIME_EPS);
        let mut d_h_fwd = vec![[0.0f32; EMBED_DIM]; n];
        let mut d_h_bwd = vec![[0.0f32; EMBED_DIM]; n];
        for i in 0..n {
            let z = self.eval_node_logit(&state.h_fwd[i], &state.h_bwd[i]);
            let dz = sigmoid(z) * inv_total;
            for d in 0..EMBED_DIM {
                d_h_fwd[i][d] = dz * self.w_lin_fwd[d];
                d_h_bwd[i][d] = dz * self.w_lin_bwd[d];
            }
        }

        let mut d_node_bias = vec![[0.0f32; EMBED_DIM]; n];
        let mut d_sum_a = vec![[0.0f32; EMBED_DIM]; n];
        let mut d_sum_at = vec![[0.0f32; EMBED_DIM]; n];
        let mut d_bh = vec![[0.0f32; EMBED_DIM]; n];
        let mut d_ch = vec![[0.0f32; EMBED_DIM]; n];
        let mut d_sum_bct = vec![[0.0f32; EMBED_DIM]; n];

        let matvec_t =
            |w: &[[f32; EMBED_DIM]; EMBED_DIM], v: &[f32; EMBED_DIM]| -> [f32; EMBED_DIM] {
                let mut out = [0.0f32; EMBED_DIM];
                for r in 0..EMBED_DIM {
                    let vr = v[r];
                    let row = &w[r];
                    for c in 0..EMBED_DIM {
                        out[c] += vr * row[c];
                    }
                }
                out
            };

        // 1. Reverse of backward transpose sweep (0..N).
        for i in 0..n {
            let hb = &state.h_bwd[i];
            let mut d_pre = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                d_pre[d] = d_h_bwd[i][d] * (1.0 - hb[d] * hb[d]);
                d_node_bias[i][d] += d_pre[d];
            }
            let dat = matvec_t(&self.w_at, &d_pre);
            let dbct = matvec_t(&self.w_bct, &d_pre);
            d_sum_at[i] = dat;
            d_sum_bct[i] = dbct;

            for &p in &circuit.a_out[i] {
                for d in 0..EMBED_DIM {
                    d_h_bwd[p][d] += dat[d];
                }
            }
            for &p in circuit.b_out[i].iter().chain(circuit.c_out[i].iter()) {
                for d in 0..EMBED_DIM {
                    d_h_bwd[p][d] += dbct[d];
                }
            }
        }

        // 2. Reverse of forward nilpotent sweep (N-1..0).
        for i in (0..n).rev() {
            let hf = &state.h_fwd[i];
            let mut d_pre = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                d_pre[d] = d_h_fwd[i][d] * (1.0 - hf[d] * hf[d]);
                d_node_bias[i][d] += d_pre[d];
            }
            let da = matvec_t(&self.w_a, &d_pre);
            let dbc = matvec_t(&self.w_bc, &d_pre);
            let dprod = matvec_t(&self.w_prod, &d_pre);
            d_sum_a[i] = da;

            for &j in &circuit.a_in[i] {
                for d in 0..EMBED_DIM {
                    d_h_fwd[j][d] += da[d];
                }
            }

            let mut bh = [0.0f32; EMBED_DIM];
            for &j in &circuit.b_in[i] {
                for d in 0..EMBED_DIM {
                    bh[d] += state.h_fwd[j][d];
                }
            }
            let mut ch = [0.0f32; EMBED_DIM];
            for &j in &circuit.c_in[i] {
                for d in 0..EMBED_DIM {
                    ch[d] += state.h_fwd[j][d];
                }
            }
            for d in 0..EMBED_DIM {
                d_bh[i][d] = dbc[d] + dprod[d] * ch[d];
                d_ch[i][d] = dbc[d] + dprod[d] * bh[d];
            }
            for &j in &circuit.b_in[i] {
                for d in 0..EMBED_DIM {
                    d_h_fwd[j][d] += d_bh[i][d];
                }
            }
            for &j in &circuit.c_in[i] {
                for d in 0..EMBED_DIM {
                    d_h_fwd[j][d] += d_ch[i][d];
                }
            }
        }

        CircuitInputGrads {
            d_node_bias,
            d_sum_a,
            d_sum_at,
            d_bh,
            d_ch,
            d_sum_bct,
            h_fwd: state.h_fwd,
            h_bwd: state.h_bwd,
            base_pred: state.pred,
        }
    }

    /// Exact reverse-mode backpropagation through the strictly-positive
    /// per-node readout, backward transpose sweep, forward nilpotent sweep,
    /// and any opaque callee kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        circuit: &CircuitMatrices,
        cache: &CircuitForwardCache,
        d_pred: f32,
        vocab: &OpVocab,
        grads: &mut CircuitGrads,
    ) {
        let n = circuit.num_nodes;
        if n == 0 {
            return;
        }
        let inv_total = d_pred / (cache.total_cost + LOG_TIME_EPS);
        let mut d_h_fwd = vec![[0.0f32; EMBED_DIM]; n];
        let mut d_h_bwd = vec![[0.0f32; EMBED_DIM]; n];
        for i in 0..n {
            let dz = sigmoid(cache.node_z[i]) * inv_total;
            grads.b_r2 += dz;
            for d in 0..EMBED_DIM {
                grads.w_lin_fwd[d] += dz * cache.h_fwd[i][d];
                grads.w_lin_bwd[d] += dz * cache.h_bwd[i][d];
                d_h_fwd[i][d] = dz * self.w_lin_fwd[d];
                d_h_bwd[i][d] = dz * self.w_lin_bwd[d];
            }
        }
        self.backward_from_node_grads(circuit, cache, d_h_fwd, d_h_bwd, vocab, grads);
    }

    /// Backpropagate per-node `d_h_fwd` / `d_h_bwd` through a circuit's
    /// bidirectional sweeps and recursively into any opaque callee kernels.
    #[allow(clippy::too_many_arguments)]
    fn backward_from_node_grads(
        &self,
        circuit: &CircuitMatrices,
        cache: &CircuitForwardCache,
        mut d_h_fwd: Vec<[f32; EMBED_DIM]>,
        mut d_h_bwd: Vec<[f32; EMBED_DIM]>,
        vocab: &OpVocab,
        grads: &mut CircuitGrads,
    ) {
        let n = circuit.num_nodes;
        if n == 0 {
            return;
        }

        let mut d_callee_summaries: HashMap<KernelKey, [f32; EMBED_DIM]> = HashMap::new();

        let accum_node_bias =
            |tag: NodeTag,
             d_pre: &[f32; EMBED_DIM],
             grads: &mut CircuitGrads,
             d_callees: &mut HashMap<KernelKey, [f32; EMBED_DIM]>| {
                match tag {
                    NodeTag::Var(v) => {
                        let slot = (v as usize) % VAR_SLOTS;
                        for d in 0..EMBED_DIM {
                            grads.e_var[slot][d] += d_pre[d];
                        }
                    }
                    NodeTag::Param(_) => {
                        let oi = vocab.index(OpKind::Param);
                        for d in 0..EMBED_DIM {
                            grads.e_op[oi][d] += d_pre[d];
                        }
                    }
                    NodeTag::Uniform(_) => {
                        let oi = vocab.index(OpKind::Uniform);
                        for d in 0..EMBED_DIM {
                            grads.e_op[oi][d] += d_pre[d];
                        }
                    }
                    NodeTag::Const(c) => {
                        let cf = raw_const_feats(c);
                        let mut d_cf = [0.0f32; CONST_FEATS];
                        for d in 0..EMBED_DIM {
                            grads.b_const[d] += d_pre[d];
                        }
                        matvec_backward(d_pre, &self.w_const, &cf, &mut grads.w_const, &mut d_cf);
                    }
                    NodeTag::Int(i) => {
                        let cf = raw_const_feats(i as f32);
                        let mut d_cf = [0.0f32; CONST_FEATS];
                        for d in 0..EMBED_DIM {
                            grads.b_const[d] += d_pre[d];
                        }
                        matvec_backward(d_pre, &self.w_const, &cf, &mut grads.w_const, &mut d_cf);
                    }
                    NodeTag::Mask(b) => {
                        let cf = raw_const_feats(if b { 1.0 } else { 0.0 });
                        let mut d_cf = [0.0f32; CONST_FEATS];
                        for d in 0..EMBED_DIM {
                            grads.b_const[d] += d_pre[d];
                        }
                        matvec_backward(d_pre, &self.w_const, &cf, &mut grads.w_const, &mut d_cf);
                    }
                    NodeTag::Op(op) => {
                        let op_idx = vocab.index(op);
                        for d in 0..EMBED_DIM {
                            grads.e_op[op_idx][d] += d_pre[d];
                        }
                    }
                    NodeTag::Kernel(key) => {
                        let entry = d_callees.entry(key).or_insert([0.0; EMBED_DIM]);
                        for d in 0..EMBED_DIM {
                            entry[d] += d_pre[d];
                        }
                    }
                }
            };

        // Reverse of backward transpose sweep (runs 0..N).
        for i in 0..n {
            let hb = &cache.h_bwd[i];
            let mut d_pre = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                d_pre[d] = d_h_bwd[i][d] * (1.0 - hb[d] * hb[d]);
            }
            accum_node_bias(circuit.tags[i], &d_pre, grads, &mut d_callee_summaries);

            if !circuit.a_out[i].is_empty() {
                let mut sum_at = [0.0f32; EMBED_DIM];
                for &p in &circuit.a_out[i] {
                    for d in 0..EMBED_DIM {
                        sum_at[d] += cache.h_bwd[p][d];
                    }
                }
                let mut d_sum_at = [0.0f32; EMBED_DIM];
                matvec_backward(&d_pre, &self.w_at, &sum_at, &mut grads.w_at, &mut d_sum_at);
                for &p in &circuit.a_out[i] {
                    for d in 0..EMBED_DIM {
                        d_h_bwd[p][d] += d_sum_at[d];
                    }
                }
            }

            if !circuit.b_out[i].is_empty() || !circuit.c_out[i].is_empty() {
                let mut sum_bct = [0.0f32; EMBED_DIM];
                for &p in circuit.b_out[i].iter().chain(circuit.c_out[i].iter()) {
                    for d in 0..EMBED_DIM {
                        sum_bct[d] += cache.h_bwd[p][d];
                    }
                }
                let mut d_sum_bct = [0.0f32; EMBED_DIM];
                matvec_backward(
                    &d_pre,
                    &self.w_bct,
                    &sum_bct,
                    &mut grads.w_bct,
                    &mut d_sum_bct,
                );
                for &p in circuit.b_out[i].iter().chain(circuit.c_out[i].iter()) {
                    for d in 0..EMBED_DIM {
                        d_h_bwd[p][d] += d_sum_bct[d];
                    }
                }
            }
        }

        // Reverse of forward nilpotent sweep (runs N-1..0).
        for i in (0..n).rev() {
            let hf = &cache.h_fwd[i];
            let mut d_pre = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                d_pre[d] = d_h_fwd[i][d] * (1.0 - hf[d] * hf[d]);
            }
            accum_node_bias(circuit.tags[i], &d_pre, grads, &mut d_callee_summaries);

            if !circuit.a_in[i].is_empty() {
                let mut sum_a = [0.0f32; EMBED_DIM];
                for &j in &circuit.a_in[i] {
                    for d in 0..EMBED_DIM {
                        sum_a[d] += cache.h_fwd[j][d];
                    }
                }
                let mut d_sum_a = [0.0f32; EMBED_DIM];
                matvec_backward(&d_pre, &self.w_a, &sum_a, &mut grads.w_a, &mut d_sum_a);
                for &j in &circuit.a_in[i] {
                    for d in 0..EMBED_DIM {
                        d_h_fwd[j][d] += d_sum_a[d];
                    }
                }
            }

            if !circuit.b_in[i].is_empty() || !circuit.c_in[i].is_empty() {
                let mut bh = [0.0f32; EMBED_DIM];
                for &j in &circuit.b_in[i] {
                    for d in 0..EMBED_DIM {
                        bh[d] += cache.h_fwd[j][d];
                    }
                }
                let mut ch = [0.0f32; EMBED_DIM];
                for &j in &circuit.c_in[i] {
                    for d in 0..EMBED_DIM {
                        ch[d] += cache.h_fwd[j][d];
                    }
                }
                let mut bc_sum = [0.0f32; EMBED_DIM];
                let mut bc_prod = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    bc_sum[d] = bh[d] + ch[d];
                    bc_prod[d] = bh[d] * ch[d];
                }
                let mut d_bc_sum = [0.0f32; EMBED_DIM];
                let mut d_bc_prod = [0.0f32; EMBED_DIM];
                matvec_backward(&d_pre, &self.w_bc, &bc_sum, &mut grads.w_bc, &mut d_bc_sum);
                matvec_backward(
                    &d_pre,
                    &self.w_prod,
                    &bc_prod,
                    &mut grads.w_prod,
                    &mut d_bc_prod,
                );
                for &j in &circuit.b_in[i] {
                    for d in 0..EMBED_DIM {
                        d_h_fwd[j][d] += d_bc_sum[d] + d_bc_prod[d] * ch[d];
                    }
                }
                for &j in &circuit.c_in[i] {
                    for d in 0..EMBED_DIM {
                        d_h_fwd[j][d] += d_bc_sum[d] + d_bc_prod[d] * bh[d];
                    }
                }
            }
        }

        // Propagate gradients through `w_call` into each opaque callee kernel's circuit!
        for (key, d_summary) in d_callee_summaries {
            if let (Some(sub_circuit), Some(sub_cache)) =
                (circuit.callees.get(&key), cache.callee_caches.get(&key))
            {
                for d in 0..EMBED_DIM {
                    grads.b_call[d] += d_summary[d];
                }
                let mut d_sub_readout = [0.0f32; 3 * EMBED_DIM];
                matvec_backward(
                    &d_summary,
                    &self.w_call,
                    &sub_cache.readout_in,
                    &mut grads.w_call,
                    &mut d_sub_readout,
                );
                let sn = sub_circuit.num_nodes;
                if sn > 0 {
                    let inv_sn = 1.0 / sn as f32;
                    let mut sub_df = vec![[0.0f32; EMBED_DIM]; sn];
                    let mut sub_db = vec![[0.0f32; EMBED_DIM]; sn];
                    for d in 0..EMBED_DIM {
                        sub_df[sub_circuit.root][d] += d_sub_readout[d];
                        let df = d_sub_readout[EMBED_DIM + d] * inv_sn;
                        let db = d_sub_readout[2 * EMBED_DIM + d] * inv_sn;
                        for i in 0..sn {
                            sub_df[i][d] += df;
                            sub_db[i][d] += db;
                        }
                    }
                    self.backward_from_node_grads(
                        sub_circuit,
                        sub_cache,
                        sub_df,
                        sub_db,
                        vocab,
                        grads,
                    );
                }
            }
        }
    }

    /// Train on paired `(left, right, ln(t_right / t_left))` circuits using
    /// mini-batch Adam with weight decay.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_pairs(
        &mut self,
        pairs: &[(&CircuitMatrices, &CircuitMatrices, f32)],
        vocab: &OpVocab,
        epochs: usize,
        lr: f32,
        weight_decay: f32,
        seed: u64,
    ) {
        if pairs.is_empty() {
            return;
        }
        let pcount = self.param_count();
        let mut m = vec![0.0f32; pcount];
        let mut v = vec![0.0f32; pcount];
        let mut grads = CircuitGrads::zeros(vocab.len());
        let mut rng = Rng::new(seed);
        let mut order: Vec<usize> = (0..pairs.len()).collect();
        let batch_size = 16usize.min(pairs.len());
        let mut step = 0u32;

        for _ in 0..epochs {
            rng.shuffle(&mut order);
            for chunk in order.chunks(batch_size) {
                grads.zero();
                for &idx in chunk {
                    let (left, right, target) = pairs[idx];
                    let c_l = self.forward(left, vocab);
                    let c_r = self.forward(right, vocab);
                    let pred_diff = c_r.pred - c_l.pred;
                    let (_, g) = huber_loss_and_grad(pred_diff, target, 0.25);
                    self.backward(right, &c_r, g, vocab, &mut grads);
                    self.backward(left, &c_l, -g, vocab, &mut grads);
                }
                grads.scale(1.0 / chunk.len() as f32);

                step += 1;
                let b1 = 0.9f32;
                let b2 = 0.999f32;
                let bc1 = 1.0 - b1.powi(step as i32);
                let bc2 = 1.0 - b2.powi(step as i32);

                for ((param, grad), (mi, vi)) in self
                    .as_flat_mut()
                    .zip(grads.as_flat())
                    .zip(m.iter_mut().zip(v.iter_mut()))
                {
                    let g = grad + weight_decay * *param;
                    *mi = b1 * *mi + (1.0 - b1) * g;
                    *vi = b2 * *vi + (1.0 - b2) * g * g;
                    let mh = *mi / bc1;
                    let vh = *vi / bc2;
                    *param -= lr * mh / (vh.sqrt() + 1e-8);
                }
            }
        }
    }
}

// ============================================================================
// Experiment 2: Canonical GF(2) Truth Table & Algebraic Normal Form (ANF)
// ============================================================================

/// Evaluate a 4-variable Boolean / GF(2) arithmetic circuit (`Var(0..4)`) over
/// all 16 inputs in `F_2^4`, returning its packed 16-bit truth table.
///
/// Over `F_2`: `Add`/`Sub` = XOR, `Mul` = AND, `MulAdd(a,b,c)` = `(a & b) ^ c`,
/// `BitAnd` = AND, `BitOr` = OR, `BitNot` = NOT, `Const(c)` = `c != 0.0`.
#[must_use]
pub fn truth_table_4(dag: &FactorDag) -> u16 {
    let n = dag.nodes.len();
    if n == 0 {
        return 0;
    }
    let mut vals = vec![0u16; n];
    // Canonical 16-bit truth tables for x0, x1, x2, x3:
    const VAR_TT: [u16; 4] = [0xAAAA, 0xCCCC, 0xF0F0, 0xFF00];
    for (i, node) in dag.nodes.iter().enumerate() {
        vals[i] = match node.tag {
            NodeTag::Var(v) | NodeTag::Param(v) => VAR_TT[(v as usize) & 3],
            NodeTag::Uniform(_) => VAR_TT[2],
            NodeTag::Const(c) => {
                if c != 0.0 {
                    0xFFFF
                } else {
                    0x0000
                }
            }
            NodeTag::Int(i) => {
                if i != 0 {
                    0xFFFF
                } else {
                    0x0000
                }
            }
            NodeTag::Mask(b) => {
                if b {
                    0xFFFF
                } else {
                    0x0000
                }
            }
            NodeTag::Op(op) => match (op, node.children.as_slice()) {
                (OpKind::Add | OpKind::Sub, &[a, b]) => vals[a] ^ vals[b],
                (OpKind::Mul | OpKind::BitAnd, &[a, b]) => vals[a] & vals[b],
                (OpKind::BitOr, &[a, b]) => vals[a] | vals[b],
                (OpKind::MulAdd, &[a, b, c]) => (vals[a] & vals[b]) ^ vals[c],
                (OpKind::Neg, &[a]) => vals[a],
                _ => 0,
            },
            NodeTag::Kernel(_) => 0,
        };
    }
    vals[n - 1]
}

/// Exact Möbius transform over `F_2^4`: converts a 16-bit packed truth table
/// into its canonical 16-bit Algebraic Normal Form (ANF) polynomial vector
/// (and is its own inverse).
#[inline]
#[must_use]
pub const fn anf_from_truth_table_4(mut tt: u16) -> u16 {
    tt ^= (tt & 0x5555) << 1;
    tt ^= (tt & 0x3333) << 2;
    tt ^= (tt & 0x0F0F) << 4;
    tt ^= (tt & 0x00FF) << 8;
    tt
}

/// Unpack a 16-bit bitvector (truth table or canonical ANF) into a 16-float
/// feature vector for the Experiment 2 semantic negative-control models.
#[must_use]
pub fn unpack_u16_features(bits: u16) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    #[allow(clippy::needless_range_loop)]
    for i in 0..16 {
        out[i] = if (bits >> i) & 1 == 1 { 1.0 } else { 0.0 };
    }
    out
}

/// Linear predictor over 16-bit semantic features (used as the Experiment 2
/// negative control for canonical ANF and truth-table representations).
#[derive(Clone, Debug)]
pub struct SemanticLinearModel {
    weights: [f32; 16],
}

impl Default for SemanticLinearModel {
    fn default() -> Self {
        Self { weights: [0.0; 16] }
    }
}

impl SemanticLinearModel {
    #[must_use]
    pub fn predict(&self, bits: u16) -> f32 {
        let f = unpack_u16_features(bits);
        f.iter().zip(self.weights.iter()).map(|(x, w)| x * w).sum()
    }

    pub fn fit(&mut self, pairs: &[(u16, u16, f32)], epochs: usize, lr: f32) {
        if pairs.is_empty() {
            return;
        }
        let inv_n = 1.0 / pairs.len() as f32;
        for _ in 0..epochs {
            let mut grad = [0.0f32; 16];
            for &(l_bits, r_bits, target) in pairs {
                let fl = unpack_u16_features(l_bits);
                let fr = unpack_u16_features(r_bits);
                let mut diff = [0.0f32; 16];
                let mut pred = 0.0f32;
                for i in 0..16 {
                    diff[i] = fr[i] - fl[i];
                    pred += self.weights[i] * diff[i];
                }
                let (_, g) = huber_loss_and_grad(pred, target, 0.25);
                for i in 0..16 {
                    grad[i] += g * diff[i] * inv_n;
                }
            }
            for i in 0..16 {
                self.weights[i] -= lr * grad[i];
            }
        }
    }
}

// ============================================================================
// Experiment 1: Semantically equivalent factorization pair families
// ============================================================================

/// A semantically equivalent pair of expression factorizations belonging to
/// a named family (used for strict family-level holdout splits).
#[derive(Clone)]
pub struct FactorPair {
    /// Family name — held out as a whole unit during cross-validation.
    pub family: &'static str,
    /// Specific instance label.
    pub name: String,
    /// First factorization (`F1`).
    pub left: (ExprArena, ExprId),
    /// Second factorization (`F2`), semantically equal to `F1`.
    pub right: (ExprArena, ExprId),
}

/// Clamp `v` to `[0.25, 1.0]` inside `arena` so high powers never underflow
/// into denormal microcode assists or overflow to infinity.
fn clamped_var(arena: &mut ExprArena, var: u8) -> ExprId {
    let v = arena.push_var(var);
    let lo = arena.push_const(0.25);
    let hi = arena.push_const(1.0);
    let clamped_lo = arena.push_binary(OpKind::Max, v, lo);
    arena.push_binary(OpKind::Min, clamped_lo, hi)
}

fn fold_chain(arena: &mut ExprArena, op: OpKind, items: &[ExprId]) -> ExprId {
    let mut acc = items[0];
    for &item in &items[1..] {
        acc = arena.push_binary(op, acc, item);
    }
    acc
}

fn fold_tree(arena: &mut ExprArena, op: OpKind, items: &[ExprId]) -> ExprId {
    let mut level = items.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            match pair {
                [a, b] => next.push(arena.push_binary(op, *a, *b)),
                [a] => next.push(*a),
                _ => unreachable!(),
            }
        }
        level = next;
    }
    level[0]
}

fn build_linear_terms(
    arena: &mut ExprArena,
    x: ExprId,
    y: ExprId,
    coeffs: &[(f32, f32)],
) -> Vec<ExprId> {
    coeffs
        .iter()
        .map(|&(a, b)| {
            let ca = arena.push_const(a);
            let cb = arena.push_const(b);
            let ax = arena.push_binary(OpKind::Mul, ca, x);
            let by = arena.push_binary(OpKind::Mul, cb, y);
            arena.push_binary(OpKind::Add, ax, by)
        })
        .collect()
}

/// Generate the 6 distinct factorization families for Experiment 1.
#[must_use]
pub fn generate_experiment1_corpus() -> Vec<FactorPair> {
    let mut rng = Rng::new(0x5EED_FAC7_0001);
    let mut pairs = Vec::new();

    // Family 1: Horner vs Estrin polynomials (degrees 4..16, 2 coeff sets each).
    for deg in [4usize, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16] {
        for variant in 0..2 {
            let coeffs: Vec<f32> = (0..=deg)
                .map(|k| {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    let mag = (0.3 + 0.5 * rng.next_f32(1.0).abs()) / (k as f32 + 1.0);
                    sign * mag
                })
                .collect();

            let mut a_l = ExprArena::new();
            let xl = clamped_var(&mut a_l, 0);
            let r_l = build_poly(&mut a_l, PolyForm::Horner, &coeffs, xl);

            let mut a_r = ExprArena::new();
            let xr = clamped_var(&mut a_r, 0);
            let r_r = build_poly(&mut a_r, PolyForm::Estrin, &coeffs, xr);

            pairs.push(FactorPair {
                family: "horner_vs_estrin",
                name: format!("poly_deg{deg}_v{variant}"),
                left: (a_l, r_l),
                right: (a_r, r_r),
            });
        }
    }

    // Family 2: Left-associative sum chain vs balanced sum tree (identical op counts!).
    for n in [4usize, 5, 6, 7, 8, 10, 12, 14, 16] {
        for variant in 0..2 {
            let coeffs: Vec<(f32, f32)> = (0..n)
                .map(|_| (0.2 + rng.next_f32(0.4), 0.2 + rng.next_f32(0.4)))
                .collect();

            let mut a_l = ExprArena::new();
            let xl = clamped_var(&mut a_l, 0);
            let yl = clamped_var(&mut a_l, 1);
            let tl = build_linear_terms(&mut a_l, xl, yl, &coeffs);
            let r_l = fold_chain(&mut a_l, OpKind::Add, &tl);

            let mut a_r = ExprArena::new();
            let xr = clamped_var(&mut a_r, 0);
            let yr = clamped_var(&mut a_r, 1);
            let tr = build_linear_terms(&mut a_r, xr, yr, &coeffs);
            let r_r = fold_tree(&mut a_r, OpKind::Add, &tr);

            pairs.push(FactorPair {
                family: "assoc_sum_chain_vs_tree",
                name: format!("sum_n{n}_v{variant}"),
                left: (a_l, r_l),
                right: (a_r, r_r),
            });
        }
    }

    // Family 3: Left-associative product chain vs balanced product tree (identical op counts!).
    for n in [4usize, 5, 6, 7, 8, 10, 12, 14] {
        for variant in 0..2 {
            let coeffs: Vec<(f32, f32)> = (0..n)
                .map(|_| (0.75 + rng.next_f32(0.15), 0.1 + rng.next_f32(0.08)))
                .collect();

            let mut a_l = ExprArena::new();
            let xl = clamped_var(&mut a_l, 0);
            let yl = clamped_var(&mut a_l, 1);
            let tl: Vec<ExprId> = coeffs
                .iter()
                .map(|&(base, s)| {
                    let cb = a_l.push_const(base);
                    let cs = a_l.push_const(s);
                    let xy = a_l.push_binary(OpKind::Mul, xl, yl);
                    a_l.push_ternary(OpKind::MulAdd, cs, xy, cb)
                })
                .collect();
            let r_l = fold_chain(&mut a_l, OpKind::Mul, &tl);

            let mut a_r = ExprArena::new();
            let xr = clamped_var(&mut a_r, 0);
            let yr = clamped_var(&mut a_r, 1);
            let tr: Vec<ExprId> = coeffs
                .iter()
                .map(|&(base, s)| {
                    let cb = a_r.push_const(base);
                    let cs = a_r.push_const(s);
                    let xy = a_r.push_binary(OpKind::Mul, xr, yr);
                    a_r.push_ternary(OpKind::MulAdd, cs, xy, cb)
                })
                .collect();
            let r_r = fold_tree(&mut a_r, OpKind::Mul, &tr);

            pairs.push(FactorPair {
                family: "assoc_mul_chain_vs_tree",
                name: format!("mul_n{n}_v{variant}"),
                left: (a_l, r_l),
                right: (a_r, r_r),
            });
        }
    }

    // Family 4: Distributive expanded Σ (a * b_i) vs factored a * Σ b_i.
    for k in [2usize, 3, 4, 5, 6, 7, 8, 10] {
        for use_fma in [false, true] {
            let coeffs: Vec<(f32, f32)> = (0..k)
                .map(|_| (0.3 + rng.next_f32(0.5), 0.2 + rng.next_f32(0.4)))
                .collect();

            // Left: expanded Σ (a * b_i)
            let mut a_l = ExprArena::new();
            let xl = clamped_var(&mut a_l, 0);
            let yl = clamped_var(&mut a_l, 1);
            let common_l = {
                let c = a_l.push_const(0.65);
                a_l.push_binary(OpKind::Add, xl, c)
            };
            let bl = build_linear_terms(&mut a_l, xl, yl, &coeffs);
            let r_l = if use_fma {
                let mut acc = a_l.push_binary(OpKind::Mul, common_l, bl[0]);
                for &bi in &bl[1..] {
                    acc = a_l.push_ternary(OpKind::MulAdd, common_l, bi, acc);
                }
                acc
            } else {
                let prods: Vec<ExprId> = bl
                    .iter()
                    .map(|&bi| a_l.push_binary(OpKind::Mul, common_l, bi))
                    .collect();
                fold_chain(&mut a_l, OpKind::Add, &prods)
            };

            // Right: factored a * (Σ b_i)
            let mut a_r = ExprArena::new();
            let xr = clamped_var(&mut a_r, 0);
            let yr = clamped_var(&mut a_r, 1);
            let common_r = {
                let c = a_r.push_const(0.65);
                a_r.push_binary(OpKind::Add, xr, c)
            };
            let br = build_linear_terms(&mut a_r, xr, yr, &coeffs);
            let sum_r = fold_tree(&mut a_r, OpKind::Add, &br);
            let r_r = a_r.push_binary(OpKind::Mul, common_r, sum_r);

            pairs.push(FactorPair {
                family: "distributive_factor_vs_expand",
                name: format!("dist_k{k}_{}", if use_fma { "fma" } else { "muladd" }),
                left: (a_l, r_l),
                right: (a_r, r_r),
            });
        }
    }

    // Family 5: Fused MulAdd vs unfused Mul + Add chains.
    for len in [2usize, 3, 4, 5, 6, 8, 10, 12] {
        for variant in 0..2 {
            let coeffs: Vec<(f32, f32)> = (0..len)
                .map(|_| (0.4 + rng.next_f32(0.3), 0.1 + rng.next_f32(0.3)))
                .collect();

            // Left: unfused Mul + Add
            let mut a_l = ExprArena::new();
            let xl = clamped_var(&mut a_l, 0);
            let yl = clamped_var(&mut a_l, 1);
            let mut acc_l = yl;
            for &(s, bias) in &coeffs {
                let cs = a_l.push_const(s);
                let cb = a_l.push_const(bias);
                let prod = a_l.push_binary(OpKind::Mul, acc_l, xl);
                let scaled = a_l.push_binary(OpKind::Mul, prod, cs);
                acc_l = a_l.push_binary(OpKind::Add, scaled, cb);
            }

            // Right: fused MulAdd
            let mut a_r = ExprArena::new();
            let xr = clamped_var(&mut a_r, 0);
            let yr = clamped_var(&mut a_r, 1);
            let mut acc_r = yr;
            for &(s, bias) in &coeffs {
                let cs = a_r.push_const(s);
                let cb = a_r.push_const(bias);
                let sx = a_r.push_binary(OpKind::Mul, xr, cs);
                acc_r = a_r.push_ternary(OpKind::MulAdd, acc_r, sx, cb);
            }

            pairs.push(FactorPair {
                family: "fma_fused_vs_unfused",
                name: format!("fma_len{len}_v{variant}"),
                left: (a_l, acc_l),
                right: (a_r, acc_r),
            });
        }
    }

    // Family 6: Serial power chain vs repeated-squaring DAG (CSE + depth).
    for exp in [4usize, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
        // Left: serial `((((x*x)*x)*x)...)`
        let mut a_l = ExprArena::new();
        let xl = clamped_var(&mut a_l, 0);
        let mut acc_l = xl;
        for _ in 1..exp {
            acc_l = a_l.push_binary(OpKind::Mul, acc_l, xl);
        }

        // Right: binary exponentiation / repeated squaring DAG
        let mut a_r = ExprArena::new();
        let xr = clamped_var(&mut a_r, 0);
        let mut base = xr;
        let mut e = exp;
        let mut acc_r: Option<ExprId> = None;
        while e > 0 {
            if e & 1 == 1 {
                acc_r = Some(match acc_r {
                    Some(cur) => a_r.push_binary(OpKind::Mul, cur, base),
                    None => base,
                });
            }
            e >>= 1;
            if e > 0 {
                base = a_r.push_binary(OpKind::Mul, base, base);
            }
        }
        let r_r = acc_r.expect("exp >= 4");

        pairs.push(FactorPair {
            family: "power_chain_vs_squaring",
            name: format!("pow_{exp}"),
            left: (a_l, acc_l),
            right: (a_r, r_r),
        });
    }

    pairs
}

// ============================================================================
// Evaluation metrics
// ============================================================================

/// Summary metrics for one model evaluated on a set of benchmarked pairs.
#[derive(Clone, Copy, Debug, Default)]
pub struct EvalMetrics {
    /// Total pairs evaluated.
    pub total_pairs: usize,
    /// Pairs with measured relative gap `>= min_rel_gap` (above noise floor).
    pub decisive_pairs: usize,
    /// Fraction of decisive pairs where the model picked the faster form.
    pub accuracy: f64,
    /// Speedup regret: `Σ(chosen_ns - best_ns) / Σ(best_ns)`.
    pub regret: f64,
    /// Pearson correlation between predicted diff and `ln(t_right / t_left)`.
    pub pearson_r: f64,
}

/// Compute ranking accuracy, regret, and correlation from `(pred_diff, t_left, t_right)`
/// tuples where `pred_diff = score(right) - score(left)` (lower score = faster).
#[must_use]
pub fn compute_metrics(samples: &[(f32, f64, f64)], min_rel_gap: f64) -> EvalMetrics {
    let total_pairs = samples.len();
    let mut decisive = 0usize;
    let mut correct = 0usize;
    let mut sum_chosen = 0.0f64;
    let mut sum_best = 0.0f64;

    let mut xs = Vec::with_capacity(total_pairs);
    let mut ys = Vec::with_capacity(total_pairs);

    for &(pred_diff, t_left, t_right) in samples {
        let best = t_left.min(t_right);
        let chosen = if pred_diff > 0.0 {
            t_left
        } else if pred_diff < 0.0 {
            t_right
        } else {
            // Exact tie: expected value of a 50/50 coin flip.
            0.5 * (t_left + t_right)
        };
        sum_chosen += chosen;
        sum_best += best;

        let rel_gap = (t_right - t_left).abs() / best.max(1e-12);
        if rel_gap >= min_rel_gap {
            decisive += 1;
            let actual_left_faster = t_left < t_right;
            if pred_diff == 0.0 {
                // Ties count as 0.5? Keep integer count conservative: tie is wrong
                // unless we track half-credit; let's count ties as 0.5 via f64 below.
            } else if (pred_diff > 0.0) == actual_left_faster {
                correct += 1;
            }
        }

        xs.push(pred_diff as f64);
        ys.push((t_right / t_left).ln());
    }

    // Recompute exact tie-aware accuracy (a tie gets 0.5 credit, matching a coin flip).
    let mut acc_credit = 0.0f64;
    for &(pred_diff, t_left, t_right) in samples {
        let best = t_left.min(t_right);
        let rel_gap = (t_right - t_left).abs() / best.max(1e-12);
        if rel_gap >= min_rel_gap {
            let actual_left_faster = t_left < t_right;
            if pred_diff == 0.0 {
                acc_credit += 0.5;
            } else if (pred_diff > 0.0) == actual_left_faster {
                acc_credit += 1.0;
            }
        }
    }
    let _ = correct;

    let accuracy = if decisive > 0 {
        acc_credit / decisive as f64
    } else {
        0.0
    };
    let regret = if sum_best > 0.0 {
        (sum_chosen - sum_best) / sum_best
    } else {
        0.0
    };

    let pearson_r = pearson(&xs, &ys);

    EvalMetrics {
        total_pairs,
        decisive_pairs: decisive,
        accuracy,
        regret,
        pearson_r,
    }
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom > 1e-12 { num / denom } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a non-trivial shared DAG exercising Var, Const, Unary,
    /// commutative Binary, non-commutative Binary, MulAdd, and Select.
    fn rich_test_dag() -> FactorDag {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c1 = a.push_const(0.75);
        let c2 = a.push_const(-2.5);
        // Shared subexpression (fanout > 1)
        let s = a.push_binary(OpKind::Add, x, y);
        let sq = a.push_unary(OpKind::Abs, s);
        let diff = a.push_binary(OpKind::Sub, sq, c1);
        let fma = a.push_ternary(OpKind::MulAdd, s, diff, c2);
        let cond = a.push_binary(OpKind::Lt, x, y);
        let root = a.push_ternary(OpKind::If, cond, fma, s);
        FactorDag::from_arena(&a, root)
    }

    #[test]
    fn gradcheck_recursive_dag_encoder() {
        let vocab = OpVocab::build();
        let dag = rich_test_dag();
        let mut enc = RecursiveDagEncoder::new(&vocab, 42);
        let cache = enc.forward(&dag, &vocab);
        let mut grads = EncoderGrads::zeros(vocab.len());
        enc.backward(&dag, &cache, 1.0, &vocab, &mut grads);

        let analytical: Vec<f32> = grads.as_flat().collect();
        let eps = 1e-3f32;
        let mut max_err = 0.0f32;
        let mut checked_nonzero = 0usize;

        #[allow(clippy::needless_range_loop)]
        for idx in 0..analytical.len() {
            let orig = enc.as_flat().nth(idx).unwrap();
            *enc.as_flat_mut().nth(idx).unwrap() = orig + eps;
            let f_plus = enc.predict(&dag, &vocab);
            *enc.as_flat_mut().nth(idx).unwrap() = orig - eps;
            let f_minus = enc.predict(&dag, &vocab);
            *enc.as_flat_mut().nth(idx).unwrap() = orig;

            let num = (f_plus - f_minus) / (2.0 * eps);
            let ana = analytical[idx];
            let err = (num - ana).abs();
            if ana.abs() > 1e-4 {
                checked_nonzero += 1;
            }
            if err > max_err {
                max_err = err;
            }
            assert!(
                err < 2e-3,
                "gradcheck mismatch at param {idx}: analytical={ana}, numerical={num}, err={err}"
            );
        }
        assert!(
            checked_nonzero > 50,
            "expected many active gradients, got {checked_nonzero}"
        );
        assert!(max_err < 2e-3, "max gradcheck error too large: {max_err}");
    }

    #[test]
    fn commutative_ops_are_operand_order_invariant() {
        let vocab = OpVocab::build();
        let enc = RecursiveDagEncoder::new(&vocab, 7);

        let mut a1 = ExprArena::new();
        let x1 = a1.push_var(0);
        let y1 = a1.push_var(1);
        let r1 = a1.push_binary(OpKind::Add, x1, y1);

        let mut a2 = ExprArena::new();
        let x2 = a2.push_var(0);
        let y2 = a2.push_var(1);
        let r2 = a2.push_binary(OpKind::Add, y2, x2);

        let p1 = enc.predict(&FactorDag::from_arena(&a1, r1), &vocab);
        let p2 = enc.predict(&FactorDag::from_arena(&a2, r2), &vocab);
        assert!(
            (p1 - p2).abs() < 1e-6,
            "commutative Add should be invariant: {p1} vs {p2}"
        );
    }

    #[test]
    fn non_associativity_is_preserved_despite_equal_op_counts() {
        let vocab = OpVocab::build();
        let enc = RecursiveDagEncoder::new(&vocab, 99);

        let mut a1 = ExprArena::new();
        let terms1 = [
            a1.push_var(0),
            a1.push_var(1),
            a1.push_const(0.3),
            a1.push_const(0.7),
        ];
        let chain = fold_chain(&mut a1, OpKind::Add, &terms1);

        let mut a2 = ExprArena::new();
        let terms2 = [
            a2.push_var(0),
            a2.push_var(1),
            a2.push_const(0.3),
            a2.push_const(0.7),
        ];
        let tree = fold_tree(&mut a2, OpKind::Add, &terms2);

        let d1 = FactorDag::from_arena(&a1, chain);
        let d2 = FactorDag::from_arena(&a2, tree);
        assert_eq!(d1.op_count(), d2.op_count());
        assert_eq!(d1.latency_prior_cost(), d2.latency_prior_cost());

        let p1 = enc.predict(&d1, &vocab);
        let p2 = enc.predict(&d2, &vocab);
        assert!(
            (p1 - p2).abs() > 1e-4,
            "encoder must distinguish chain from tree: {p1} vs {p2}"
        );
    }

    #[test]
    fn gradcheck_circuit_matrix_evaluator() {
        let vocab = OpVocab::build();
        let dag = rich_test_dag();
        let circuit = CircuitMatrices::from_dag(&dag);
        let mut eval = CircuitMatrixEvaluator::new(&vocab, 123);
        let cache = eval.forward(&circuit, &vocab);
        let mut grads = CircuitGrads::zeros(vocab.len());
        eval.backward(&circuit, &cache, 1.0, &vocab, &mut grads);

        let analytical: Vec<f32> = grads.as_flat().collect();
        let eps = 1e-3f32;
        let mut checked_nonzero = 0usize;

        #[allow(clippy::needless_range_loop)]
        for idx in 0..analytical.len() {
            let orig = eval.as_flat().nth(idx).unwrap();
            *eval.as_flat_mut().nth(idx).unwrap() = orig + eps;
            let f_plus = eval.predict(&circuit, &vocab);
            *eval.as_flat_mut().nth(idx).unwrap() = orig - eps;
            let f_minus = eval.predict(&circuit, &vocab);
            *eval.as_flat_mut().nth(idx).unwrap() = orig;

            let num = (f_plus - f_minus) / (2.0 * eps);
            let ana = analytical[idx];
            let err = (num - ana).abs();
            if ana.abs() > 1e-4 {
                checked_nonzero += 1;
            }
            assert!(
                err < 2e-3,
                "circuit gradcheck mismatch at param {idx}: analytical={ana}, numerical={num}, err={err}"
            );
        }
        assert!(
            checked_nonzero > 50,
            "expected many active gradients, got {checked_nonzero}"
        );
    }

    #[test]
    fn circuit_matrix_evaluator_is_permutation_invariant() {
        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 55);

        // Build `(a + b) * c + (a + b) * d` with shared `s = a + b` and two
        // independent parallel products `p1 = s * c`, `p2 = s * d`.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c = a.push_const(0.3);
        let d = a.push_const(0.7);
        let s = a.push_binary(OpKind::Add, x, y);
        let p1 = a.push_binary(OpKind::Mul, s, c);
        let p2 = a.push_binary(OpKind::Mul, s, d);
        let root = a.push_binary(OpKind::Add, p1, p2);

        let dag = FactorDag::from_arena(&a, root);
        let c1 = CircuitMatrices::from_dag(&dag);

        // Swap the indices of the two independent products `p1` and `p2`
        // (preserving topological order so `A, B, C` stay strictly lower-triangular).
        let n = c1.num_nodes;
        let mut perm: Vec<usize> = (0..n).collect();
        // The last node is `root`; the two immediately preceding nodes are `p1` and `p2`
        // (or one of `c`/`d` and `p1`/`p2` — swap two nodes that have no edge between them).
        let mut swapped = false;
        'outer: for i in 0..n - 1 {
            for j in (i + 1)..n - 1 {
                let can_swap = !c1.a_in[j].contains(&i)
                    && !c1.b_in[j].contains(&i)
                    && !c1.c_in[j].contains(&i)
                    && c1.a_in[j].iter().all(|&k| k < i)
                    && c1.b_in[j].iter().all(|&k| k < i)
                    && c1.c_in[j].iter().all(|&k| k < i)
                    && c1.a_out[i].iter().all(|&k| k > j)
                    && c1.b_out[i].iter().all(|&k| k > j)
                    && c1.c_out[i].iter().all(|&k| k > j);
                if can_swap {
                    perm.swap(i, j);
                    swapped = true;
                    break 'outer;
                }
            }
        }
        assert!(swapped, "expected at least one valid topological swap");

        let c2 = c1.permute(&perm);
        let p_orig = eval.predict(&c1, &vocab);
        let p_perm = eval.predict(&c2, &vocab);
        assert!(
            (p_orig - p_perm).abs() < 1e-5,
            "circuit evaluator must be invariant to node renumbering: {p_orig} vs {p_perm}"
        );
    }

    #[test]
    fn gradcheck_compositional_kernel_call() {
        use pixelflow_ir::KernelStore;

        let vocab = OpVocab::build();

        // Build and intern a real callee kernel: `f(X, Y) = MulAdd(X, X, Y)`.
        let mut callee_arena = ExprArena::new();
        let cx = callee_arena.push_var(0);
        let cy = callee_arena.push_var(1);
        let c_root = callee_arena.push_ternary(OpKind::MulAdd, cx, cx, cy);
        let callee_kernel = Kernel::from_parts(callee_arena, c_root);
        let callee_ref = KernelStore::intern(&callee_kernel);

        // Build a caller invoking `Apply(callee_ref, X, Y) + 0.5 * X`.
        let mut caller = ExprArena::new();
        let x = caller.push_var(0);
        let y = caller.push_var(1);
        let half = caller.push_const(0.5);
        let call = caller.push_apply(callee_ref, x, y);
        let scaled = caller.push_binary(OpKind::Mul, half, x);
        let root = caller.push_binary(OpKind::Add, call, scaled);

        let dag = FactorDag::from_arena(&caller, root);
        let circuit = CircuitMatrices::from_dag(&dag);
        assert_eq!(circuit.callees.len(), 1);

        let mut eval = CircuitMatrixEvaluator::new(&vocab, 321);
        let cache = eval.forward(&circuit, &vocab);
        let mut grads = CircuitGrads::zeros(vocab.len());
        eval.backward(&circuit, &cache, 1.0, &vocab, &mut grads);

        let analytical: Vec<f32> = grads.as_flat().collect();
        let eps = 1e-3f32;
        let mut checked_nonzero = 0usize;

        #[allow(clippy::needless_range_loop)]
        for idx in 0..analytical.len() {
            let orig = eval.as_flat().nth(idx).unwrap();
            *eval.as_flat_mut().nth(idx).unwrap() = orig + eps;
            let f_plus = eval.predict(&circuit, &vocab);
            *eval.as_flat_mut().nth(idx).unwrap() = orig - eps;
            let f_minus = eval.predict(&circuit, &vocab);
            *eval.as_flat_mut().nth(idx).unwrap() = orig;

            let num = (f_plus - f_minus) / (2.0 * eps);
            let ana = analytical[idx];
            let err = (num - ana).abs();
            if ana.abs() > 1e-4 {
                checked_nonzero += 1;
            }
            assert!(
                err < 2e-3,
                "compositional gradcheck mismatch at param {idx}: analytical={ana}, numerical={num}, err={err}"
            );
        }
        assert!(
            checked_nonzero > 80,
            "expected gradients flowing into both caller and callee, got {checked_nonzero}"
        );
    }

    #[test]
    fn factor_cost_model_trait_unifies_ops_and_kernels() {
        use pixelflow_ir::KernelStore;

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 77);

        let mut callee_arena = ExprArena::new();
        let cx = callee_arena.push_var(0);
        let c1 = callee_arena.push_const(0.25);
        let c_root = callee_arena.push_ternary(OpKind::MulAdd, cx, cx, c1);
        let callee_kernel = Kernel::from_parts(callee_arena, c_root);
        let callee_ref = KernelStore::intern(&callee_kernel);

        let mut caller = ExprArena::new();
        let x = caller.push_var(0);
        let y = caller.push_var(1);
        let call = caller.push_apply(callee_ref, x, y);
        let root = caller.push_binary(OpKind::Add, call, y);

        // Both `CostModel` (pixelflow-search) and `CircuitCostModel` (pixelflow-pipeline)
        // implement the exact same `FactorCostModel` trait.
        fn score_via_trait<M: FactorCostModel>(
            model: &M,
            kernel: &Kernel,
            arena: &ExprArena,
            root: ExprId,
        ) -> (M::Summary, M::Summary, f64) {
            let op_sum = model.summarize_op(OpKind::Add);
            let k_sum = model.summarize_kernel(kernel);
            let score = model.score_arena(arena, root);
            (op_sum, k_sum, score)
        }

        let baseline = CostModel::latency_prior();
        let (b_op, b_k, b_score) = score_via_trait(&baseline, &callee_kernel, &caller, root);
        assert_eq!(b_score as usize, b_op + b_k);

        let live = eval.predict(
            &CircuitMatrices::from_dag(&FactorDag::from_arena(&caller, root)),
            &vocab,
        );
        let learned = CircuitCostModel::new(eval, vocab);
        let (_l_op, _l_k, l_score) = score_via_trait(&learned, &callee_kernel, &caller, root);
        assert_eq!(learned.cached_kernels(), 1);
        assert!(
            (l_score as f32 - live).abs() < 1e-5,
            "cached FactorCostModel score must match live eval: {l_score} vs {live}"
        );
    }

    #[test]
    fn gradcheck_circuit_input_gradients() {
        let vocab = OpVocab::build();
        let dag = rich_test_dag();
        let circuit = CircuitMatrices::from_dag(&dag);
        let eval = CircuitMatrixEvaluator::new(&vocab, 909);
        let mut cache = KernelSummaryCache::new();
        let ig = eval.circuit_input_gradients(&circuit, &vocab, &mut cache);

        // Verify `d_node_bias[i]` against finite differences on every node's bias
        // by perturbing `e_op` / `e_var` for a unique-op node (`If`, `Abs`, `Sub`, `MulAdd`).
        let eps = 1e-3f32;
        let mut checked_nodes = 0usize;
        for (i, &tag) in circuit.tags.iter().enumerate() {
            if let NodeTag::Op(op) = tag {
                // Only test ops that appear once in `rich_test_dag` so perturbing
                // `e_op[op]` perturbs node `i`'s bias alone.
                let count = circuit.tags.iter().filter(|&&t| t == tag).count();
                if count != 1 {
                    continue;
                }
                let op_idx = vocab.index(op);
                let mut e_copy = eval.clone();
                for d in 0..EMBED_DIM {
                    let orig = e_copy.e_op[op_idx][d];
                    e_copy.e_op[op_idx][d] = orig + eps;
                    let fp = e_copy.predict(&circuit, &vocab);
                    e_copy.e_op[op_idx][d] = orig - eps;
                    let fm = e_copy.predict(&circuit, &vocab);
                    e_copy.e_op[op_idx][d] = orig;

                    let num = (fp - fm) / (2.0 * eps);
                    let ana = ig.d_node_bias[i][d];
                    assert!(
                        (num - ana).abs() < 2e-3,
                        "d_node_bias mismatch at node {i} dim {d}: ana={ana} vs num={num}"
                    );
                }
                checked_nodes += 1;
            }
        }
        assert!(
            checked_nodes >= 4,
            "expected >=4 unique op nodes, got {checked_nodes}"
        );

        // Exact finite-difference gradcheck for `grad_a`, `grad_b`, `grad_c`
        // via continuous edge weight `1.0 ± eps` on every existing edge.
        let eval_weighted = |mat: u8, ei: usize, ej: usize, weight: f32| -> f32 {
            let n = circuit.num_nodes;
            let mut h_fwd = vec![[0.0f32; EMBED_DIM]; n];
            let mut h_bwd = vec![[0.0f32; EMBED_DIM]; n];
            let mut acc_fwd = [0.0f32; EMBED_DIM];
            let mut acc_bwd = [0.0f32; EMBED_DIM];
            for i in 0..n {
                let mut pre = eval.node_bias(circuit.tags[i], &vocab, &cache);
                if !circuit.a_in[i].is_empty() {
                    let mut sum_a = [0.0f32; EMBED_DIM];
                    for &j in &circuit.a_in[i] {
                        let w = if mat == 0 && i == ei && j == ej {
                            weight
                        } else {
                            1.0
                        };
                        for d in 0..EMBED_DIM {
                            sum_a[d] += w * h_fwd[j][d];
                        }
                    }
                    matvec_add(&mut pre, &eval.w_a, &sum_a);
                }
                if !circuit.b_in[i].is_empty() || !circuit.c_in[i].is_empty() {
                    let mut bh = [0.0f32; EMBED_DIM];
                    for &j in &circuit.b_in[i] {
                        let w = if mat == 1 && i == ei && j == ej {
                            weight
                        } else {
                            1.0
                        };
                        for d in 0..EMBED_DIM {
                            bh[d] += w * h_fwd[j][d];
                        }
                    }
                    let mut ch = [0.0f32; EMBED_DIM];
                    for &j in &circuit.c_in[i] {
                        let w = if mat == 2 && i == ei && j == ej {
                            weight
                        } else {
                            1.0
                        };
                        for d in 0..EMBED_DIM {
                            ch[d] += w * h_fwd[j][d];
                        }
                    }
                    let mut bc_sum = [0.0f32; EMBED_DIM];
                    let mut bc_prod = [0.0f32; EMBED_DIM];
                    for d in 0..EMBED_DIM {
                        bc_sum[d] = bh[d] + ch[d];
                        bc_prod[d] = bh[d] * ch[d];
                    }
                    matvec_add(&mut pre, &eval.w_bc, &bc_sum);
                    matvec_add(&mut pre, &eval.w_prod, &bc_prod);
                }
                for d in 0..EMBED_DIM {
                    let t = pre[d].tanh();
                    h_fwd[i][d] = t;
                    acc_fwd[d] += t;
                }
            }
            for i in (0..n).rev() {
                let mut pre = eval.node_bias(circuit.tags[i], &vocab, &cache);
                if !circuit.a_out[i].is_empty() {
                    let mut sum_at = [0.0f32; EMBED_DIM];
                    for &p in &circuit.a_out[i] {
                        let w = if mat == 0 && p == ei && i == ej {
                            weight
                        } else {
                            1.0
                        };
                        for d in 0..EMBED_DIM {
                            sum_at[d] += w * h_bwd[p][d];
                        }
                    }
                    matvec_add(&mut pre, &eval.w_at, &sum_at);
                }
                if !circuit.b_out[i].is_empty() || !circuit.c_out[i].is_empty() {
                    let mut sum_bct = [0.0f32; EMBED_DIM];
                    for &p in &circuit.b_out[i] {
                        let w = if mat == 1 && p == ei && i == ej {
                            weight
                        } else {
                            1.0
                        };
                        for d in 0..EMBED_DIM {
                            sum_bct[d] += w * h_bwd[p][d];
                        }
                    }
                    for &p in &circuit.c_out[i] {
                        let w = if mat == 2 && p == ei && i == ej {
                            weight
                        } else {
                            1.0
                        };
                        for d in 0..EMBED_DIM {
                            sum_bct[d] += w * h_bwd[p][d];
                        }
                    }
                    matvec_add(&mut pre, &eval.w_bct, &sum_bct);
                }
                for d in 0..EMBED_DIM {
                    let t = pre[d].tanh();
                    h_bwd[i][d] = t;
                    acc_bwd[d] += t;
                }
            }
            let mut total_cost = 0.0f32;
            for i in 0..n {
                total_cost += eval.eval_node_cost(&h_fwd[i], &h_bwd[i]);
            }
            (total_cost + LOG_TIME_EPS).ln()
        };

        let mut checked_edges = 0usize;
        for i in 0..circuit.num_nodes {
            for &j in &circuit.a_in[i] {
                let num = (eval_weighted(0, i, j, 1.0 + eps) - eval_weighted(0, i, j, 1.0 - eps))
                    / (2.0 * eps);
                let ana = ig.grad_a(i, j);
                assert!(
                    (num - ana).abs() < 2e-3,
                    "grad_a({i},{j}) mismatch: ana={ana} vs num={num}"
                );
                checked_edges += 1;
            }
            for &j in &circuit.b_in[i] {
                let num = (eval_weighted(1, i, j, 1.0 + eps) - eval_weighted(1, i, j, 1.0 - eps))
                    / (2.0 * eps);
                let ana = ig.grad_b(i, j);
                assert!(
                    (num - ana).abs() < 2e-3,
                    "grad_b({i},{j}) mismatch: ana={ana} vs num={num}"
                );
                checked_edges += 1;
            }
            for &j in &circuit.c_in[i] {
                let num = (eval_weighted(2, i, j, 1.0 + eps) - eval_weighted(2, i, j, 1.0 - eps))
                    / (2.0 * eps);
                let ana = ig.grad_c(i, j);
                assert!(
                    (num - ana).abs() < 2e-3,
                    "grad_c({i},{j}) mismatch: ana={ana} vs num={num}"
                );
                checked_edges += 1;
            }
        }
        assert!(
            checked_edges >= 10,
            "expected >=10 checked edges, got {checked_edges}"
        );
    }

    #[test]
    fn incremental_delta_matches_full_evaluation_exactly() {
        use pixelflow_ir::KernelStore;

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 2026);

        // Two distinct interned kernels (Horner vs Estrin degree-6).
        let coeffs = [0.5, -0.3, 0.2, -0.1, 0.05, -0.02, 0.01];
        let mut ah = ExprArena::new();
        let xh = clamped_var(&mut ah, 0);
        let rh = build_poly(&mut ah, PolyForm::Horner, &coeffs, xh);
        let k_horner = KernelStore::intern(&Kernel::from_parts(ah, rh));

        let mut ae = ExprArena::new();
        let xe = clamped_var(&mut ae, 0);
        let re = build_poly(&mut ae, PolyForm::Estrin, &coeffs, xe);
        let k_estrin = KernelStore::intern(&Kernel::from_parts(ae, re));

        // Build a wide multi-branch circuit so a single edit only touches a
        // fraction of the graph.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let b1 = a.push_apply(k_horner.clone(), x, y);
        let b2 = a.push_apply(k_horner.clone(), y, x);
        let c1 = a.push_const(0.3);
        let c2 = a.push_const(0.7);
        let b3 = a.push_ternary(OpKind::MulAdd, x, c1, y);
        let b4 = a.push_binary(OpKind::Mul, y, c2);
        let s1 = a.push_binary(OpKind::Add, b1, b2);
        let s2 = a.push_binary(OpKind::Add, b3, b4);
        let root = a.push_binary(OpKind::Add, s1, s2);

        let dag = FactorDag::from_arena(&a, root);
        let circuit = CircuitMatrices::from_dag(&dag);

        let mut cache = KernelSummaryCache::new();
        // Pre-populate both callee summaries in the cache.
        let mut sub_e = ExprArena::new();
        let sub_e_root = sub_e.splice_term(k_estrin.kernel().term());
        let estrin_circuit = CircuitMatrices::from_dag(&FactorDag::from_arena(&sub_e, sub_e_root));
        cache.insert(
            k_estrin.key(),
            eval.summarize_kernel(&estrin_circuit, &vocab),
        );

        let state = eval.init_incremental_state(&circuit, &vocab, &mut cache);
        let full_orig = eval.predict_with_cache(&circuit, &vocab, &mut cache);
        assert!((state.pred - full_orig).abs() < 1e-5);

        // Find the first `Kernel(horner)` node and swap it to `Kernel(estrin)`.
        let edit_idx = circuit
            .tags
            .iter()
            .position(|&t| t == NodeTag::Kernel(k_horner.key()))
            .expect("expected horner call node");

        let report = eval.score_node_swap_delta(
            &circuit,
            &state,
            edit_idx,
            NodeTag::Kernel(k_estrin.key()),
            &vocab,
            &cache,
        );

        let mut modified = circuit.clone();
        modified.tags[edit_idx] = NodeTag::Kernel(k_estrin.key());
        let full_mod = eval.predict_with_cache(&modified, &vocab, &mut cache);

        assert!(
            (report.new_pred - full_mod).abs() < 1e-5,
            "incremental delta must match full eval: delta={} vs full={}",
            report.new_pred,
            full_mod
        );
        assert!(
            report.fwd_recomputed < report.total_nodes,
            "expected sparse forward cone ({} of {})",
            report.fwd_recomputed,
            report.total_nodes
        );
    }

    #[test]
    fn anf_mobius_transform_is_involution_and_canonical() {
        // Test involution on all 256 sample truth tables.
        for x in 0..=255u16 {
            let tt = x.wrapping_mul(257);
            assert_eq!(anf_from_truth_table_4(anf_from_truth_table_4(tt)), tt);
        }

        // JP's exact circuit example over GF(2):
        // F1 = (a + b) * c + (a + b) * d  (expanded)
        // F2 = (a + b) * (c + d)          (factored)
        let mut a1 = ExprArena::new();
        let (x0, x1, x2, x3) = (
            a1.push_var(0),
            a1.push_var(1),
            a1.push_var(2),
            a1.push_var(3),
        );
        let ab1 = a1.push_binary(OpKind::Add, x0, x1);
        let p1 = a1.push_binary(OpKind::Mul, ab1, x2);
        let p2 = a1.push_binary(OpKind::Mul, ab1, x3);
        let r1 = a1.push_binary(OpKind::Add, p1, p2);

        let mut a2 = ExprArena::new();
        let (y0, y1, y2, y3) = (
            a2.push_var(0),
            a2.push_var(1),
            a2.push_var(2),
            a2.push_var(3),
        );
        let ab2 = a2.push_binary(OpKind::Add, y0, y1);
        let cd2 = a2.push_binary(OpKind::Add, y2, y3);
        let r2 = a2.push_binary(OpKind::Mul, ab2, cd2);

        let d1 = FactorDag::from_arena(&a1, r1);
        let d2 = FactorDag::from_arena(&a2, r2);
        let tt1 = truth_table_4(&d1);
        let tt2 = truth_table_4(&d2);
        assert_eq!(tt1, tt2, "equivalent GF(2) circuits must share truth table");
        assert_eq!(
            anf_from_truth_table_4(tt1),
            anf_from_truth_table_4(tt2),
            "equivalent GF(2) circuits must share canonical ANF"
        );
        assert_ne!(d1.op_count(), d2.op_count());
    }

    #[test]
    fn experiment1_corpus_is_nonempty_and_covers_all_six_families() {
        let corpus = generate_experiment1_corpus();
        assert!(corpus.len() >= 80, "got {} pairs", corpus.len());
        let mut families: Vec<&str> = corpus.iter().map(|p| p.family).collect();
        families.sort_unstable();
        families.dedup();
        assert_eq!(families.len(), 6);
    }
}
