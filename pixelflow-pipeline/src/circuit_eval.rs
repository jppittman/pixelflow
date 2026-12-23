//! Pure, E-Graph-Free Circuit & Structural Edit Algebra (`Circuit`, `CircuitEdit`,
//! `CircuitEvaluator`).
//!
//! **Zero `EClassId`. Zero `ENode`. Zero `RewriteAction`. Zero `Saturation`. Zero `Extraction`.**
//!
//! An e-graph represents a space of equivalent circuits. Extraction selects an
//! existing alternative; saturation discovers a new one. **Both** produce a
//! [`CircuitEdit`] — a pure structural delta `ΔP` on the concrete factorization
//! [`Circuit`] — and **both** share the exact same [`CircuitEvaluator`]
//! (`init`, `gradient`, `screen_edit`, `delta`, `apply`).

use pixelflow_ir::arena::UniformDecl;
use pixelflow_ir::{ExprArena, ExprId, KernelKey, Lit, OpKind};

use crate::factor_pgo::{
    CircuitMatrixEvaluator, EMBED_DIM, FactorDag, KernelSummaryCache, NodeTag, OpVocab,
};

// ============================================================================
// 1. Concrete Factorization Circuit & Structural Edit Algebra
// ============================================================================

/// Stable node identity inside a concrete [`Circuit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CircuitNodeId(pub usize);

/// A single concrete operation/leaf node inside a [`Circuit`].
#[derive(Clone, Debug)]
pub struct CircuitNode {
    pub tag: NodeTag,
    pub children: Vec<CircuitNodeId>,
}

/// A concrete acyclic factorization DAG `P = (A, B, C, D, b)`.
///
/// Nodes are append-only (`CircuitNodeId(0..nodes.len())`); only nodes
/// reachable from `root` are active in the current program.
#[derive(Clone, Debug)]
pub struct Circuit {
    pub nodes: Vec<CircuitNode>,
    pub root: CircuitNodeId,
    /// Preserved runtime uniform declarations for lossless `to_arena()` round-trips.
    pub uniforms: Vec<UniformDecl>,
}

/// Errors from lossless conversion between a [`Circuit`] and a PixelFlow
/// [`ExprArena`]. Never silently substitutes `0.0` or `OpKind::Var` for an
/// unsupported node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CircuitError {
    /// Materializing an opaque `NodeTag::Kernel` leaf back into an arena without
    /// a kernel body table is unsupported.
    UnsupportedKernelMaterialization(KernelKey),
    /// An operation node carried an operand count that `ExprArena` cannot encode
    /// directly.
    UnsupportedArity { op: OpKind, arity: usize },
    /// A cycle was detected while traversing the circuit from its root.
    CycleDetected(CircuitNodeId),
}

impl std::fmt::Display for CircuitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedKernelMaterialization(k) => {
                write!(
                    f,
                    "cannot materialize opaque kernel leaf {k:?} into ExprArena"
                )
            }
            Self::UnsupportedArity { op, arity } => {
                write!(
                    f,
                    "unsupported arity {arity} for op {op:?} during arena materialization"
                )
            }
            Self::CycleDetected(id) => {
                write!(
                    f,
                    "cycle detected at circuit node {id:?} during arena materialization"
                )
            }
        }
    }
}

impl std::error::Error for CircuitError {}

impl Circuit {
    /// Build a concrete [`Circuit`] directly from a PixelFlow `(ExprArena, ExprId)`
    /// (the programmer's original factorization — zero cost-model bias!).
    #[must_use]
    pub fn from_arena(arena: &ExprArena, root: ExprId) -> Self {
        let dag = FactorDag::from_arena(arena, root);
        let nodes: Vec<CircuitNode> = dag
            .nodes
            .into_iter()
            .map(|n| CircuitNode {
                tag: n.tag,
                children: n.children.into_iter().map(CircuitNodeId).collect(),
            })
            .collect();
        let root_id = CircuitNodeId(nodes.len().saturating_sub(1));
        Self {
            nodes,
            root: root_id,
            uniforms: arena.uniforms().to_vec(),
        }
    }

    /// Fallible, lossless materialization of the active subgraph of this
    /// [`Circuit`] back into a PixelFlow `(ExprArena, ExprId)`.
    ///
    /// Preserves `Lit::Real`, `Lit::Int`, `Lit::Mask`, `UniformDecl`, `Param`,
    /// `Var`, and DAG sharing. Returns [`CircuitError`] rather than silently
    /// substituting `0.0` for unsupported tags or arities.
    pub fn try_to_arena(&self) -> Result<(ExprArena, ExprId), CircuitError> {
        let mut arena = ExprArena::new();
        for u in &self.uniforms {
            arena.declare_uniform(*u);
        }
        let mut memo: Vec<Option<ExprId>> = vec![None; self.nodes.len()];
        let mut in_stack: Vec<bool> = vec![false; self.nodes.len()];
        fn build(
            circuit: &Circuit,
            id: CircuitNodeId,
            arena: &mut ExprArena,
            memo: &mut [Option<ExprId>],
            in_stack: &mut [bool],
        ) -> Result<ExprId, CircuitError> {
            if let Some(eid) = memo[id.0] {
                return Ok(eid);
            }
            if in_stack[id.0] {
                return Err(CircuitError::CycleDetected(id));
            }
            in_stack[id.0] = true;
            let node = &circuit.nodes[id.0];
            let mut kids = Vec::with_capacity(node.children.len());
            for &ch in &node.children {
                kids.push(build(circuit, ch, arena, memo, in_stack)?);
            }
            let eid = match node.tag {
                NodeTag::Var(v) => arena.push_var(v),
                NodeTag::Param(p) => arena.push_param(p),
                NodeTag::Uniform(decl) => {
                    let slot = arena.declare_uniform(decl);
                    arena.push_uniform(slot)
                }
                NodeTag::Const(c) => arena.push_lit(Lit::Real(c)),
                NodeTag::Int(i) => arena.push_lit(Lit::Int(i)),
                NodeTag::Mask(b) => arena.push_lit(Lit::Mask(b)),
                NodeTag::Op(op) => match *kids.as_slice() {
                    [a] => arena.push_unary(op, a),
                    [a, b] => arena.push_binary(op, a, b),
                    [a, b, c] => arena.push_ternary(op, a, b, c),
                    _ => {
                        return Err(CircuitError::UnsupportedArity {
                            op,
                            arity: kids.len(),
                        });
                    }
                },
                NodeTag::Kernel(k) => {
                    return Err(CircuitError::UnsupportedKernelMaterialization(k));
                }
            };
            in_stack[id.0] = false;
            memo[id.0] = Some(eid);
            Ok(eid)
        }
        let root = build(self, self.root, &mut arena, &mut memo, &mut in_stack)?;
        Ok((arena, root))
    }

    /// Materialize the active subgraph of this [`Circuit`] back into a PixelFlow
    /// `(ExprArena, ExprId)` for JIT compilation and hardware benchmarking.
    ///
    /// # Panics
    /// Panics if [`Circuit::try_to_arena`] rejects an unsupported node or arity.
    #[must_use]
    pub fn to_arena(&self) -> (ExprArena, ExprId) {
        self.try_to_arena()
            .expect("Circuit::to_arena encountered an unsupported node or arity")
    }

    /// Collect all active nodes reachable from `self.root` in topological
    /// post-order (children strictly before parents).
    #[must_use]
    pub fn active_postorder(&self) -> Vec<CircuitNodeId> {
        let mut visited = vec![false; self.nodes.len()];
        let mut out = Vec::new();
        fn dfs(c: &Circuit, id: CircuitNodeId, visited: &mut [bool], out: &mut Vec<CircuitNodeId>) {
            if visited[id.0] {
                return;
            }
            visited[id.0] = true;
            for &ch in &c.nodes[id.0].children {
                dfs(c, ch, visited, out);
            }
            out.push(id);
        }
        dfs(self, self.root, &mut visited, &mut out);
        out
    }
}

/// Reference to either an existing node in [`Circuit`] or an ephemeral node
/// introduced by a [`CircuitEdit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EditNodeRef {
    Existing(CircuitNodeId),
    New(usize),
}

/// A newly introduced concrete node inside a [`CircuitEdit`].
#[derive(Clone, Debug)]
pub struct EditNode {
    pub tag: NodeTag,
    pub children: Vec<EditNodeRef>,
}

/// A pure structural delta `ΔP` replacing `target`'s output in a [`Circuit`]
/// with `replacement` (which may reference existing circuit nodes and/or
/// `new_nodes` introduced by this edit).
///
/// - **Extraction move** (selecting an alternative e-node): `new_nodes` holds
///   that concrete implementation (and any inactive dependencies), `replacement = New(k)`.
/// - **Prospective rewrite** (from `EGraph::predict_rewrite`): `new_nodes` holds
///   the exact hash-consed minted nodes, `replacement` is the predicted root.
/// - **Pure union/reuse**: `new_nodes = []`, `replacement = Existing(other)`.
#[derive(Clone, Debug)]
pub struct CircuitEdit {
    pub target: CircuitNodeId,
    pub new_nodes: Vec<EditNode>,
    pub replacement: EditNodeRef,
}

/// A compound structural diff replacing `old_circuit` with `new_circuit` using
/// stable node identities (`0..len`, where matching IDs denote the same logical
/// node / equivalence class and changed implementations are listed in `changed`).
///
/// Purely e-graph-free: captures entrants, departures, changed nodes/edges, and
/// retained nodes whose consumer context changed.
#[derive(Clone, Debug)]
pub struct CompoundCircuitDiff {
    pub new_circuit: Circuit,
    /// Stable node IDs whose own `tag` or `children` list changed directly.
    pub directly_changed: Vec<CircuitNodeId>,
}

/// Metrics returned by [`CircuitMatrixCircuitEval::eval_compound_diff`] for
/// measuring NNUE dirty-cone reuse vs full refresh.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompoundRefreshMetrics {
    pub active_count: usize,
    pub entrants: usize,
    pub departures: usize,
    pub fwd_dirty_count: usize,
    pub bwd_dirty_count: usize,
    pub total_dirty_union: usize,
}

/// One sparse node replacement for zero-rebuild incremental verification
/// ([`CircuitMatrixCircuitEval::eval_compound_overlay`]).
#[derive(Clone, Copy, Debug)]
pub struct SparseNodeOverride<'a> {
    pub id: CircuitNodeId,
    pub tag: NodeTag,
    pub children: &'a [CircuitNodeId],
}

/// Reusable scratch buffers for zero-full-circuit-rebuild incremental trial
/// verification ([`CircuitMatrixCircuitEval::eval_compound_overlay`]).
///
/// Allocated once per run and reused across singleton and compound trials.
/// Evaluating a trial mutates only this scratch buffer and leaves the
/// incumbent [`CircuitEvalState`] completely untouched.
#[derive(Clone, Debug, Default)]
pub struct OverlayScratch {
    override_slot: Vec<usize>,
    visited: Vec<bool>,
    pub active: Vec<CircuitNodeId>,
    active_slot: Vec<usize>,
    parents: Vec<Vec<CircuitNodeId>>,
    fwd_dirty: Vec<bool>,
    bwd_dirty: Vec<bool>,
    h_fwd: Vec<[f32; EMBED_DIM]>,
    h_bwd: Vec<[f32; EMBED_DIM]>,
    node_z: Vec<f32>,
    child_buf: Vec<[f32; EMBED_DIM]>,
    total_cost: f32,
    pred: f32,
}

impl OverlayScratch {
    /// Allocate scratch sized for `n_nodes` stable circuit IDs.
    #[must_use]
    pub fn with_capacity(n_nodes: usize) -> Self {
        let mut s = Self::default();
        s.ensure_len(n_nodes);
        s
    }

    /// Ensure all dense per-node arrays cover `n_nodes`.
    pub fn ensure_len(&mut self, n_nodes: usize) {
        if self.override_slot.len() < n_nodes {
            self.override_slot.resize(n_nodes, usize::MAX);
            self.visited.resize(n_nodes, false);
            self.active_slot.resize(n_nodes, usize::MAX);
            self.parents.resize_with(n_nodes, Vec::new);
            self.fwd_dirty.resize(n_nodes, false);
            self.bwd_dirty.resize(n_nodes, false);
            self.h_fwd.resize(n_nodes, [0.0; EMBED_DIM]);
            self.h_bwd.resize(n_nodes, [0.0; EMBED_DIM]);
            self.node_z.resize(n_nodes, 0.0);
        }
    }

    fn reset_from_previous_active(&mut self) {
        for &id in &self.active {
            let idx = id.0;
            self.visited[idx] = false;
            self.active_slot[idx] = usize::MAX;
            self.parents[idx].clear();
            self.fwd_dirty[idx] = false;
            self.bwd_dirty[idx] = false;
        }
        self.active.clear();
    }
}

/// Strategy for refreshing state on a [`CompoundCircuitDiff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefreshMode {
    /// Sparse NNUE dirty-cone update (only recomputes `fwd_dirty` and `bwd_dirty`).
    Incremental,
    /// Full fresh evaluation (`init(&diff.new_circuit)`).
    Full,
}

// ============================================================================
// 2. Unified CircuitEvaluator Trait (E-Graph-Free!)
// ============================================================================

/// Incremental, differentiable evaluator operating purely on [`Circuit`] and
/// [`CircuitEdit`]. Shared identically by extraction and guided saturation.
pub trait CircuitEvaluator {
    type State;
    type Gradient;

    /// Initialize evaluator state on `circuit`.
    fn init(&self, circuit: &Circuit) -> Self::State;

    /// Scalar predicted cost of `state` (lower is better).
    fn cost(&self, state: &Self::State) -> f64;

    /// One backward pass returning cost sensitivity `∇_{h_i} T̂` per active node.
    fn gradient(&self, state: &Self::State) -> Self::Gradient;

    /// Fast `O(D)` first-order screening estimate `∇_{h_target} T̂ · (h_repl - h_target)`.
    fn screen_edit(&self, state: &Self::State, grad: &Self::Gradient, edit: &CircuitEdit) -> f32;

    /// Exact incremental cost delta `new_cost - old_cost` for `edit` (including
    /// entering/leaving nodes, sharing changes, and backward consumer context!).
    /// Returns `None` if `edit` introduces a cycle.
    fn delta(&self, state: &Self::State, edit: &CircuitEdit) -> Option<f64>;

    /// Commit `edit` into `state` incrementally, returning the concrete
    /// [`CircuitNodeId`] of the replacement root (or `None` if cyclic).
    fn apply(&self, state: &mut Self::State, edit: &CircuitEdit) -> Option<CircuitNodeId>;
}

// ============================================================================
// 3. CircuitMatrixCircuitEval (Pure Circuit Implementation)
// ============================================================================

const LOG_TIME_EPS: f32 = 1e-3;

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

/// Cached incremental state of [`CircuitMatrixCircuitEval`] on a concrete [`Circuit`].
#[derive(Clone, Debug)]
pub struct CircuitEvalState {
    pub circuit: Circuit,
    /// Active nodes in topological post-order (children before parents).
    pub active: Vec<CircuitNodeId>,
    /// `node_id -> slot in active` (`usize::MAX` if inactive).
    pub active_slot: Vec<usize>,
    /// Active parents of each node (`parents[node_id]`).
    pub parents: Vec<Vec<CircuitNodeId>>,
    /// Cached forward embedding `h_fwd[node_id]` for every node in `circuit.nodes`.
    pub h_fwd: Vec<[f32; EMBED_DIM]>,
    /// Cached backward consumer context `h_bwd[node_id]` for every active node.
    pub h_bwd: Vec<[f32; EMBED_DIM]>,
    /// Per-active-node readout logit `z[node_id]`.
    pub node_z: Vec<f32>,
    /// Sum of strictly-positive per-active-node costs `Σ softplus(z_i)`.
    pub total_cost: f32,
    /// Predicted log-time `ln(total_cost + eps)`.
    pub pred: f32,
}

/// Cost sensitivities `∂T̂ / ∂h_fwd[node_id]` computed in ONE backward pass.
#[derive(Clone, Debug)]
pub struct CircuitGrad {
    pub d_h_fwd: Vec<[f32; EMBED_DIM]>,
}

/// Pure circuit-level wrapper around [`CircuitMatrixEvaluator`].
pub struct CircuitMatrixCircuitEval<'a> {
    pub eval: &'a CircuitMatrixEvaluator,
    pub vocab: &'a OpVocab,
    pub cache: &'a KernelSummaryCache,
}

impl<'a> CircuitMatrixCircuitEval<'a> {
    /// Raw summed neural cost `S = ε + Σ_{i ∈ active} softplus(z_i)`.
    #[inline]
    #[must_use]
    pub fn raw_sum_cost(state: &CircuitEvalState) -> f64 {
        f64::from(state.total_cost + LOG_TIME_EPS)
    }

    /// One backward pass returning exact gradients of **raw summed cost `S`**
    /// (`∂S / ∂h_fwd[id] = S · ∂(ln S) / ∂h_fwd[id]`), keeping screening scores
    /// in the exact same units as raw summed cost `S`!
    #[must_use]
    pub fn gradient_raw_sum(&self, state: &CircuitEvalState) -> CircuitGrad {
        let n_all = state.circuit.nodes.len();
        let mut d_h_fwd = vec![[0.0f32; EMBED_DIM]; n_all];

        for &id in &state.active {
            let dz = sigmoid(state.node_z[id.0]);
            for d in 0..EMBED_DIM {
                d_h_fwd[id.0][d] = dz * self.eval.w_lin_fwd[d];
            }
        }

        for &id in state.active.iter().rev() {
            let hf = &state.h_fwd[id.0];
            let mut d_pre = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                d_pre[d] = d_h_fwd[id.0][d] * (1.0 - hf[d] * hf[d]);
            }
            let node = &state.circuit.nodes[id.0];
            match (node.tag, node.children.as_slice()) {
                (NodeTag::Op(OpKind::Mul), &[x, y]) => {
                    let hx = &state.h_fwd[x.0];
                    let hy = &state.h_fwd[y.0];
                    let dbc = matvec_t(&self.eval.w_bc, &d_pre);
                    let dprod = matvec_t(&self.eval.w_prod, &d_pre);
                    for d in 0..EMBED_DIM {
                        d_h_fwd[x.0][d] += dbc[d] + dprod[d] * hy[d];
                        d_h_fwd[y.0][d] += dbc[d] + dprod[d] * hx[d];
                    }
                }
                (NodeTag::Op(OpKind::MulAdd), &[x, y, z]) => {
                    let hx = &state.h_fwd[x.0];
                    let hy = &state.h_fwd[y.0];
                    let da = matvec_t(&self.eval.w_a, &d_pre);
                    let dbc = matvec_t(&self.eval.w_bc, &d_pre);
                    let dprod = matvec_t(&self.eval.w_prod, &d_pre);
                    for d in 0..EMBED_DIM {
                        d_h_fwd[x.0][d] += dbc[d] + dprod[d] * hy[d];
                        d_h_fwd[y.0][d] += dbc[d] + dprod[d] * hx[d];
                        d_h_fwd[z.0][d] += da[d];
                    }
                }
                (_, kids) if !kids.is_empty() => {
                    let da = matvec_t(&self.eval.w_a, &d_pre);
                    for &ch in kids {
                        for d in 0..EMBED_DIM {
                            d_h_fwd[ch.0][d] += da[d];
                        }
                    }
                }
                _ => {}
            }
        }

        CircuitGrad { d_h_fwd }
    }

    /// Evaluate a [`CompoundCircuitDiff`] (simultaneous bulk changes across many
    /// stable node IDs) in either [`RefreshMode::Incremental`] (NNUE dirty cones)
    /// or [`RefreshMode::Full`] (fresh sweep), returning `(next_state, metrics)`.
    ///
    /// Handles entrants, departures, shared producers keeping/losing consumers,
    /// changed parent multiplicities, and changed parent tags with exact parity
    /// against `self.init(&diff.new_circuit)`.
    #[must_use]
    pub fn eval_compound_diff(
        &self,
        old: &CircuitEvalState,
        diff: &CompoundCircuitDiff,
        mode: RefreshMode,
    ) -> (CircuitEvalState, CompoundRefreshMetrics) {
        if mode == RefreshMode::Full {
            let next = self.init(&diff.new_circuit);
            let active_count = next.active.len();
            let mut entrants = 0usize;
            for &id in &next.active {
                if id.0 >= old.active_slot.len() || old.active_slot[id.0] == usize::MAX {
                    entrants += 1;
                }
            }
            let mut departures = 0usize;
            for &id in &old.active {
                if id.0 >= next.active_slot.len() || next.active_slot[id.0] == usize::MAX {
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
            return (next, metrics);
        }

        let new_circuit = diff.new_circuit.clone();
        let n_all = new_circuit.nodes.len();
        let n_old = old.circuit.nodes.len();

        let active = new_circuit.active_postorder();
        let mut active_slot = vec![usize::MAX; n_all];
        for (slot, &id) in active.iter().enumerate() {
            active_slot[id.0] = slot;
        }

        let mut is_direct = vec![false; n_all];
        for &id in &diff.directly_changed {
            if id.0 < n_all {
                is_direct[id.0] = true;
            }
        }

        // Build active parent lists (deduplicated per child; edge multiplicity is
        // summed inside `eval_bwd_node`).
        let mut parents = vec![Vec::new(); n_all];
        for &id in &active {
            for &ch in &new_circuit.nodes[id.0].children {
                if !parents[ch.0].contains(&id) {
                    parents[ch.0].push(id);
                }
            }
        }
        for plist in &mut parents {
            plist.sort_unstable_by_key(|p| p.0);
        }

        let mut entrants = 0usize;
        let mut departures = 0usize;
        for &id in &old.active {
            if id.0 >= n_all || active_slot[id.0] == usize::MAX {
                departures += 1;
            }
        }

        // 1. Forward dirty cone: newly added/activated nodes, directly changed
        //    nodes, and any active ancestor of a forward-dirty node.
        let mut h_fwd = vec![[0.0f32; EMBED_DIM]; n_all];
        let copy_len = n_old.min(n_all);
        h_fwd[..copy_len].copy_from_slice(&old.h_fwd[..copy_len]);
        let mut fwd_dirty = vec![false; n_all];
        let mut fwd_dirty_count = 0usize;
        let mut child_buf = Vec::with_capacity(4);

        for &id in &active {
            let is_new = id.0 >= n_old;
            let was_inactive = is_new || old.active_slot[id.0] == usize::MAX;
            if was_inactive {
                entrants += 1;
            }
            let child_dirty = new_circuit.nodes[id.0]
                .children
                .iter()
                .any(|&ch| fwd_dirty[ch.0]);
            if is_new || was_inactive || is_direct[id.0] || child_dirty {
                fwd_dirty[id.0] = true;
                fwd_dirty_count += 1;
                child_buf.clear();
                for &ch in &new_circuit.nodes[id.0].children {
                    child_buf.push(h_fwd[ch.0]);
                }
                h_fwd[id.0] = self.eval_fwd_tag(new_circuit.nodes[id.0].tag, &child_buf);
            }
        }

        // 2. Backward dirty cone: newly added/activated nodes, directly changed
        //    nodes, nodes whose active parent set changed (or had any parent
        //    directly changed / bwd-dirty), and their active descendants!
        let mut h_bwd = vec![[0.0f32; EMBED_DIM]; n_all];
        let mut bwd_dirty = vec![false; n_all];
        let mut bwd_dirty_count = 0usize;

        for &id in active.iter().rev() {
            let is_new = id.0 >= n_old;
            let was_inactive = is_new || old.active_slot[id.0] == usize::MAX;
            let parent_dirty = parents[id.0]
                .iter()
                .any(|&p| bwd_dirty[p.0] || is_direct[p.0]);
            let parents_changed = if was_inactive {
                true
            } else {
                let op = &old.parents[id.0];
                let np = &parents[id.0];
                op.len() != np.len() || np.iter().any(|p| !op.contains(p))
            };
            if is_new || was_inactive || is_direct[id.0] || parent_dirty || parents_changed {
                bwd_dirty[id.0] = true;
                bwd_dirty_count += 1;
                h_bwd[id.0] = self.eval_bwd_node(&new_circuit, &parents, id, &h_bwd);
            } else {
                h_bwd[id.0] = old.h_bwd[id.0];
            }
        }

        // 3. Strictly-positive per-node readout (reusing cached `z` for clean nodes!).
        let mut node_z = vec![0.0f32; n_all];
        let mut total_cost = 0.0f32;
        let mut total_dirty_union = 0usize;
        for &id in &active {
            let z = if fwd_dirty[id.0] || bwd_dirty[id.0] {
                total_dirty_union += 1;
                self.eval_node_z(&h_fwd[id.0], &h_bwd[id.0])
            } else {
                old.node_z[id.0]
            };
            node_z[id.0] = z;
            total_cost += softplus(z);
        }
        let pred = (total_cost + LOG_TIME_EPS).ln();

        let next = CircuitEvalState {
            circuit: new_circuit,
            active,
            active_slot,
            parents,
            h_fwd,
            h_bwd,
            node_z,
            total_cost,
            pred,
        };
        let metrics = CompoundRefreshMetrics {
            active_count: next.active.len(),
            entrants,
            departures,
            fwd_dirty_count,
            bwd_dirty_count,
            total_dirty_union,
        };
        (next, metrics)
    }

    /// Zero-rebuild sparse incremental verification of a singleton or compound
    /// set of node overrides against the unchanged incumbent `old`.
    ///
    /// - Constructs **zero** full [`Circuit`]s and clones **zero** untouched
    ///   [`CircuitNode`]s.
    /// - Leaves `old` completely untouched so discarding a trial is O(1).
    /// - Produces exact bit-for-bit parity with `self.init(&rebuilt_circuit)`
    ///   (same canonical parent ordering, same forward/backward dirty cones,
    ///   same per-node `softplus` readout).
    pub fn eval_compound_overlay(
        &self,
        old: &CircuitEvalState,
        overrides: &[SparseNodeOverride<'_>],
        scratch: &mut OverlayScratch,
    ) -> (f64, CompoundRefreshMetrics) {
        let n_all = old.circuit.nodes.len();
        scratch.ensure_len(n_all);
        scratch.reset_from_previous_active();

        for (slot, ov) in overrides.iter().enumerate() {
            scratch.override_slot[ov.id.0] = slot;
        }

        // 1. Reachable active post-order through the sparse overlay.
        #[allow(clippy::too_many_arguments)]
        fn dfs_overlay(
            old_nodes: &[CircuitNode],
            overrides: &[SparseNodeOverride<'_>],
            override_slot: &[usize],
            id: CircuitNodeId,
            visited: &mut [bool],
            active: &mut Vec<CircuitNodeId>,
        ) {
            if visited[id.0] {
                return;
            }
            visited[id.0] = true;
            let kids = match override_slot[id.0] {
                usize::MAX => old_nodes[id.0].children.as_slice(),
                s => overrides[s].children,
            };
            for &ch in kids {
                dfs_overlay(old_nodes, overrides, override_slot, ch, visited, active);
            }
            active.push(id);
        }

        dfs_overlay(
            &old.circuit.nodes,
            overrides,
            &scratch.override_slot,
            old.circuit.root,
            &mut scratch.visited,
            &mut scratch.active,
        );

        for (slot, &id) in scratch.active.iter().enumerate() {
            scratch.active_slot[id.0] = slot;
        }

        // 2. Canonical deduplicated active parent lists (sorted by `CircuitNodeId`).
        for i in 0..scratch.active.len() {
            let id = scratch.active[i];
            let kids = match scratch.override_slot[id.0] {
                usize::MAX => old.circuit.nodes[id.0].children.as_slice(),
                s => overrides[s].children,
            };
            for &ch in kids {
                let plist = &mut scratch.parents[ch.0];
                if !plist.contains(&id) {
                    plist.push(id);
                }
            }
        }
        for &id in &scratch.active {
            scratch.parents[id.0].sort_unstable_by_key(|p| p.0);
        }

        let mut departures = 0usize;
        for &id in &old.active {
            if scratch.active_slot[id.0] == usize::MAX {
                departures += 1;
            }
        }

        // 3. Forward dirty cone (reading clean children directly from `old.h_fwd`).
        let mut entrants = 0usize;
        let mut fwd_dirty_count = 0usize;
        for i in 0..scratch.active.len() {
            let id = scratch.active[i];
            let was_inactive = old.active_slot[id.0] == usize::MAX;
            if was_inactive {
                entrants += 1;
            }
            let ov_slot = scratch.override_slot[id.0];
            let is_direct = ov_slot != usize::MAX;
            let (tag, kids) = if is_direct {
                (overrides[ov_slot].tag, overrides[ov_slot].children)
            } else {
                (
                    old.circuit.nodes[id.0].tag,
                    old.circuit.nodes[id.0].children.as_slice(),
                )
            };
            let child_dirty = kids.iter().any(|&ch| scratch.fwd_dirty[ch.0]);
            if was_inactive || is_direct || child_dirty {
                scratch.fwd_dirty[id.0] = true;
                fwd_dirty_count += 1;
                scratch.child_buf.clear();
                for &ch in kids {
                    let hf = if scratch.fwd_dirty[ch.0] {
                        scratch.h_fwd[ch.0]
                    } else {
                        old.h_fwd[ch.0]
                    };
                    scratch.child_buf.push(hf);
                }
                scratch.h_fwd[id.0] = self.eval_fwd_tag(tag, &scratch.child_buf);
            }
        }

        // 4. Backward dirty cone (reading clean parents directly from `old.h_bwd`).
        let mut bwd_dirty_count = 0usize;
        for i in (0..scratch.active.len()).rev() {
            let id = scratch.active[i];
            let was_inactive = old.active_slot[id.0] == usize::MAX;
            let is_direct = scratch.override_slot[id.0] != usize::MAX;
            let parent_dirty = scratch.parents[id.0]
                .iter()
                .any(|&p| scratch.bwd_dirty[p.0] || scratch.override_slot[p.0] != usize::MAX);
            let parents_changed = was_inactive || old.parents[id.0] != scratch.parents[id.0];
            if was_inactive || is_direct || parent_dirty || parents_changed {
                scratch.bwd_dirty[id.0] = true;
                bwd_dirty_count += 1;
                let tag = match scratch.override_slot[id.0] {
                    usize::MAX => old.circuit.nodes[id.0].tag,
                    s => overrides[s].tag,
                };
                let mut pre = self.eval.tag_embedding(tag, self.vocab, self.cache);
                let mut sum_at = [0.0f32; EMBED_DIM];
                let mut sum_bct = [0.0f32; EMBED_DIM];
                let mut has_at = false;
                let mut has_bct = false;

                for &pid in &scratch.parents[id.0] {
                    let (ptag, pkids) = match scratch.override_slot[pid.0] {
                        usize::MAX => (
                            old.circuit.nodes[pid.0].tag,
                            old.circuit.nodes[pid.0].children.as_slice(),
                        ),
                        s => (overrides[s].tag, overrides[s].children),
                    };
                    let p_hbwd = if scratch.bwd_dirty[pid.0] {
                        &scratch.h_bwd[pid.0]
                    } else {
                        &old.h_bwd[pid.0]
                    };
                    for (pos_idx, &ch) in pkids.iter().enumerate() {
                        if ch != id {
                            continue;
                        }
                        let is_mul_edge = match (ptag, pkids.len()) {
                            (NodeTag::Op(OpKind::Mul), 2) => pos_idx == 0 || pos_idx == 1,
                            (NodeTag::Op(OpKind::MulAdd), 3) => pos_idx == 0 || pos_idx == 1,
                            _ => false,
                        };
                        if is_mul_edge {
                            has_bct = true;
                            for d in 0..EMBED_DIM {
                                sum_bct[d] += p_hbwd[d];
                            }
                        } else {
                            has_at = true;
                            for d in 0..EMBED_DIM {
                                sum_at[d] += p_hbwd[d];
                            }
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
                scratch.h_bwd[id.0] = out;
            }
        }

        // 5. Readout over active nodes (reusing cached `old.node_z` on clean nodes).
        let mut total_cost = 0.0f32;
        let mut total_dirty_union = 0usize;
        for &id in &scratch.active {
            let z = if scratch.fwd_dirty[id.0] || scratch.bwd_dirty[id.0] {
                total_dirty_union += 1;
                let hf = if scratch.fwd_dirty[id.0] {
                    &scratch.h_fwd[id.0]
                } else {
                    &old.h_fwd[id.0]
                };
                let hb = if scratch.bwd_dirty[id.0] {
                    &scratch.h_bwd[id.0]
                } else {
                    &old.h_bwd[id.0]
                };
                let z = self.eval_node_z(hf, hb);
                scratch.node_z[id.0] = z;
                z
            } else {
                old.node_z[id.0]
            };
            total_cost += softplus(z);
        }
        scratch.total_cost = total_cost;
        scratch.pred = (total_cost + LOG_TIME_EPS).ln();

        for ov in overrides {
            scratch.override_slot[ov.id.0] = usize::MAX;
        }

        let metrics = CompoundRefreshMetrics {
            active_count: scratch.active.len(),
            entrants,
            departures,
            fwd_dirty_count,
            bwd_dirty_count,
            total_dirty_union,
        };
        (f64::from(total_cost + LOG_TIME_EPS), metrics)
    }

    /// Commit the most recently evaluated [`eval_compound_overlay`] result from
    /// `scratch` directly into `state` in place — mutating ONLY overridden
    /// circuit nodes and dirty active slots with zero full circuit rebuilds.
    pub fn commit_overlay_from_scratch(
        state: &mut CircuitEvalState,
        overrides: &[SparseNodeOverride<'_>],
        scratch: &OverlayScratch,
    ) {
        // 1. Apply sparse node replacements directly to `state.circuit.nodes`.
        for ov in overrides {
            let slot = &mut state.circuit.nodes[ov.id.0];
            slot.tag = ov.tag;
            slot.children.clear();
            slot.children.extend_from_slice(ov.children);
        }

        // 2. Clear previous active membership & parent lists sparsely.
        for &id in &state.active {
            state.active_slot[id.0] = usize::MAX;
            state.parents[id.0].clear();
        }

        // 3. Install new active list, canonical parents, and ONLY dirty embeddings.
        state.active.clear();
        state.active.extend_from_slice(&scratch.active);
        for (slot, &id) in state.active.iter().enumerate() {
            state.active_slot[id.0] = slot;
            state.parents[id.0].extend_from_slice(&scratch.parents[id.0]);
            if scratch.fwd_dirty[id.0] {
                state.h_fwd[id.0] = scratch.h_fwd[id.0];
            }
            if scratch.bwd_dirty[id.0] {
                state.h_bwd[id.0] = scratch.h_bwd[id.0];
            }
            if scratch.fwd_dirty[id.0] || scratch.bwd_dirty[id.0] {
                state.node_z[id.0] = scratch.node_z[id.0];
            }
        }
        state.total_cost = scratch.total_cost;
        state.pred = scratch.pred;
    }

    /// Evaluate forward embedding for an arbitrary `(tag, child_embs)` (public
    /// helper for bulk candidate scoring over frozen snapshots).
    #[inline]
    #[must_use]
    pub fn eval_node_fwd_embedding(
        &self,
        tag: NodeTag,
        child_embs: &[[f32; EMBED_DIM]],
    ) -> [f32; EMBED_DIM] {
        self.eval_fwd_tag(tag, child_embs)
    }

    /// Strictly positive per-node readout cost `softplus(w_f·h_f + w_b·h_b + b)`
    /// for any `(h_f, h_b)` pair (pass `[0.0; EMBED_DIM]` for `h_b` on inactive
    /// classes to obtain the neutral forward-only predicted cost).
    #[inline]
    #[must_use]
    pub fn eval_node_local_cost(&self, hf: &[f32; EMBED_DIM], hb: &[f32; EMBED_DIM]) -> f32 {
        softplus(self.eval_node_z(hf, hb))
    }

    /// Exact downstream consumer gradient `∂(S - s_c) / ∂h_fwd[c]` for every
    /// active node `c` (subtracting node `c`'s own readout term
    /// `sigmoid(z_c) * w_lin_fwd` from `gradient_raw_sum`, so pairing it with
    /// exact local readout `eval_node_local_cost(h_alt, h_bwd)` never
    /// double-counts node `c`'s own cost).
    #[must_use]
    pub fn gradient_raw_sum_consumer_only(&self, state: &CircuitEvalState) -> CircuitGrad {
        let mut grad = self.gradient_raw_sum(state);
        for &id in &state.active {
            let dz = sigmoid(state.node_z[id.0]);
            for d in 0..EMBED_DIM {
                grad.d_h_fwd[id.0][d] -= dz * self.eval.w_lin_fwd[d];
            }
        }
        grad
    }

    #[inline]
    fn eval_fwd_tag(&self, tag: NodeTag, child_embs: &[[f32; EMBED_DIM]]) -> [f32; EMBED_DIM] {
        let mut pre = self.eval.tag_embedding(tag, self.vocab, self.cache);
        match (tag, child_embs) {
            (NodeTag::Op(OpKind::Mul), [hx, hy]) => {
                let mut s = [0.0f32; EMBED_DIM];
                let mut p = [0.0f32; EMBED_DIM];
                for d in 0..EMBED_DIM {
                    s[d] = hx[d] + hy[d];
                    p[d] = hx[d] * hy[d];
                }
                matvec_add(&mut pre, &self.eval.w_bc, &s);
                matvec_add(&mut pre, &self.eval.w_prod, &p);
            }
            (NodeTag::Op(OpKind::MulAdd), [hx, hy, hz]) => {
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
                for h in kids {
                    for d in 0..EMBED_DIM {
                        sum_a[d] += h[d];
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

    #[inline]
    fn eval_node_z(&self, hf: &[f32; EMBED_DIM], hb: &[f32; EMBED_DIM]) -> f32 {
        let mut z = self.eval.b_r2;
        for d in 0..EMBED_DIM {
            z += self.eval.w_lin_fwd[d] * hf[d] + self.eval.w_lin_bwd[d] * hb[d];
        }
        z
    }

    /// Evaluate forward embeddings for `edit.new_nodes` on top of `state.h_fwd`.
    fn eval_edit_new_fwd(
        &self,
        state: &CircuitEvalState,
        edit: &CircuitEdit,
    ) -> Vec<[f32; EMBED_DIM]> {
        let mut new_h = vec![[0.0f32; EMBED_DIM]; edit.new_nodes.len()];
        let mut child_buf = Vec::with_capacity(4);
        for (i, en) in edit.new_nodes.iter().enumerate() {
            child_buf.clear();
            for &ch in &en.children {
                let h = match ch {
                    EditNodeRef::Existing(id) => state.h_fwd[id.0],
                    EditNodeRef::New(j) => new_h[j],
                };
                child_buf.push(h);
            }
            new_h[i] = self.eval_fwd_tag(en.tag, &child_buf);
        }
        new_h
    }

    /// Check whether `edit.replacement` transitively reaches `edit.target`
    /// (which would introduce a cycle when parents of `target` are redirected
    /// to `replacement`).
    fn edit_creates_cycle(state: &CircuitEvalState, edit: &CircuitEdit) -> bool {
        let n_old = state.circuit.nodes.len();
        let n_new = edit.new_nodes.len();
        let mut visited_old = vec![false; n_old];
        let mut visited_new = vec![false; n_new];
        let mut stack = vec![edit.replacement];

        while let Some(r) = stack.pop() {
            match r {
                EditNodeRef::Existing(id) => {
                    if id == edit.target {
                        return true;
                    }
                    if visited_old[id.0] {
                        continue;
                    }
                    visited_old[id.0] = true;
                    for &ch in &state.circuit.nodes[id.0].children {
                        stack.push(EditNodeRef::Existing(ch));
                    }
                }
                EditNodeRef::New(idx) => {
                    if visited_new[idx] {
                        continue;
                    }
                    visited_new[idx] = true;
                    for &ch in &edit.new_nodes[idx].children {
                        stack.push(ch);
                    }
                }
            }
        }
        false
    }

    /// Build the concrete post-edit [`Circuit`] (pure helper for `apply` and
    /// exact sparse `delta`).
    fn splice_circuit(circuit: &Circuit, edit: &CircuitEdit) -> (Circuit, CircuitNodeId) {
        let base = circuit.nodes.len();
        let mut nodes = circuit.nodes.clone();
        let resolve = |r: EditNodeRef| -> CircuitNodeId {
            match r {
                EditNodeRef::Existing(id) => id,
                EditNodeRef::New(i) => CircuitNodeId(base + i),
            }
        };
        for en in &edit.new_nodes {
            nodes.push(CircuitNode {
                tag: en.tag,
                children: en.children.iter().map(|&c| resolve(c)).collect(),
            });
        }
        let repl_id = resolve(edit.replacement);
        // Redirect all existing references to `edit.target` -> `repl_id`.
        for (idx, n) in nodes.iter_mut().enumerate() {
            if idx == edit.target.0 {
                continue;
            }
            for ch in &mut n.children {
                if *ch == edit.target {
                    *ch = repl_id;
                }
            }
        }
        let root = if circuit.root == edit.target {
            repl_id
        } else {
            circuit.root
        };
        (
            Circuit {
                nodes,
                root,
                uniforms: circuit.uniforms.clone(),
            },
            repl_id,
        )
    }

    /// Compute `h_bwd` for node `id` given `parents` and already-computed parent `h_bwd`.
    fn eval_bwd_node(
        &self,
        circuit: &Circuit,
        parents: &[Vec<CircuitNodeId>],
        id: CircuitNodeId,
        h_bwd: &[[f32; EMBED_DIM]],
    ) -> [f32; EMBED_DIM] {
        let mut pre = self
            .eval
            .tag_embedding(circuit.nodes[id.0].tag, self.vocab, self.cache);
        let mut sum_at = [0.0f32; EMBED_DIM];
        let mut sum_bct = [0.0f32; EMBED_DIM];
        let mut has_at = false;
        let mut has_bct = false;

        for &pid in &parents[id.0] {
            let pnode = &circuit.nodes[pid.0];
            let ptag = pnode.tag;
            let pkids = &pnode.children;
            for (pos_idx, &ch) in pkids.iter().enumerate() {
                if ch != id {
                    continue;
                }
                let is_mul_edge = match (ptag, pkids.len()) {
                    (NodeTag::Op(OpKind::Mul), 2) => pos_idx == 0 || pos_idx == 1,
                    (NodeTag::Op(OpKind::MulAdd), 3) => pos_idx == 0 || pos_idx == 1,
                    _ => false,
                };
                if is_mul_edge {
                    has_bct = true;
                    for d in 0..EMBED_DIM {
                        sum_bct[d] += h_bwd[pid.0][d];
                    }
                } else {
                    has_at = true;
                    for d in 0..EMBED_DIM {
                        sum_at[d] += h_bwd[pid.0][d];
                    }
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

    /// Exact sparse dirty-cone update on `(old_state, new_circuit, edit)` —
    /// recomputes `h_fwd` ONLY on the forward dirty cone and `h_bwd` ONLY on
    /// the backward dirty cone!
    fn sparse_update(
        &self,
        old: &CircuitEvalState,
        new_circuit: Circuit,
        repl_id: CircuitNodeId,
        edit: &CircuitEdit,
    ) -> CircuitEvalState {
        let n_all = new_circuit.nodes.len();
        let n_old = old.circuit.nodes.len();
        let active = new_circuit.active_postorder();
        let mut active_slot = vec![usize::MAX; n_all];
        for (slot, &id) in active.iter().enumerate() {
            active_slot[id.0] = slot;
        }
        let mut parents = vec![Vec::new(); n_all];
        for &id in &active {
            for &ch in &new_circuit.nodes[id.0].children {
                // Deduplicate parent list per child (edge multiplicity handled in eval_bwd_node).
                if !parents[ch.0].contains(&id) {
                    parents[ch.0].push(id);
                }
            }
        }

        // 1. Forward dirty cone: newly added nodes, newly activated nodes, `repl_id`,
        //    and all active ancestors of dirty nodes.
        let mut h_fwd = vec![[0.0f32; EMBED_DIM]; n_all];
        h_fwd[..n_old].copy_from_slice(&old.h_fwd);
        let mut fwd_dirty = vec![false; n_all];
        let mut child_buf = Vec::with_capacity(4);

        for &id in &active {
            let is_new = id.0 >= n_old;
            let was_inactive = is_new || old.active_slot[id.0] == usize::MAX;
            let child_dirty = new_circuit.nodes[id.0]
                .children
                .iter()
                .any(|&ch| fwd_dirty[ch.0]);
            let had_target_child =
                !is_new && old.circuit.nodes[id.0].children.contains(&edit.target);
            if is_new || was_inactive || id == repl_id || child_dirty || had_target_child {
                fwd_dirty[id.0] = true;
                child_buf.clear();
                for &ch in &new_circuit.nodes[id.0].children {
                    child_buf.push(h_fwd[ch.0]);
                }
                h_fwd[id.0] = self.eval_fwd_tag(new_circuit.nodes[id.0].tag, &child_buf);
            }
        }

        // 2. Backward dirty cone: `repl_id`, newly added/activated nodes, nodes whose
        //    parent set changed (or had a parent dirty), and their descendants.
        let mut h_bwd = vec![[0.0f32; EMBED_DIM]; n_all];
        let mut bwd_dirty = vec![false; n_all];
        for &id in active.iter().rev() {
            let is_new = id.0 >= n_old;
            let was_inactive = is_new || old.active_slot[id.0] == usize::MAX;
            let parent_dirty = parents[id.0].iter().any(|&p| bwd_dirty[p.0]);
            let parents_changed = if was_inactive {
                true
            } else {
                let op = &old.parents[id.0];
                let np = &parents[id.0];
                op.len() != np.len() || np.iter().any(|p| !op.contains(p))
            };
            if is_new || was_inactive || id == repl_id || parent_dirty || parents_changed {
                bwd_dirty[id.0] = true;
                h_bwd[id.0] = self.eval_bwd_node(&new_circuit, &parents, id, &h_bwd);
            } else {
                h_bwd[id.0] = old.h_bwd[id.0];
            }
        }

        // 3. Readout `total_cost` (reusing cached `z` for clean active nodes).
        let mut node_z = vec![0.0f32; n_all];
        let mut total_cost = 0.0f32;
        for &id in &active {
            let z = if fwd_dirty[id.0] || bwd_dirty[id.0] {
                self.eval_node_z(&h_fwd[id.0], &h_bwd[id.0])
            } else {
                old.node_z[id.0]
            };
            node_z[id.0] = z;
            total_cost += softplus(z);
        }
        let pred = (total_cost + LOG_TIME_EPS).ln();

        CircuitEvalState {
            circuit: new_circuit,
            active,
            active_slot,
            parents,
            h_fwd,
            h_bwd,
            node_z,
            total_cost,
            pred,
        }
    }
}

impl CircuitEvaluator for CircuitMatrixCircuitEval<'_> {
    type State = CircuitEvalState;
    type Gradient = CircuitGrad;

    fn init(&self, circuit: &Circuit) -> Self::State {
        let n_all = circuit.nodes.len();
        let active = circuit.active_postorder();
        let mut active_slot = vec![usize::MAX; n_all];
        for (slot, &id) in active.iter().enumerate() {
            active_slot[id.0] = slot;
        }
        let mut parents = vec![Vec::new(); n_all];
        for &id in &active {
            for &ch in &circuit.nodes[id.0].children {
                if !parents[ch.0].contains(&id) {
                    parents[ch.0].push(id);
                }
            }
        }
        for plist in &mut parents {
            plist.sort_unstable_by_key(|p| p.0);
        }

        // Forward pass (all nodes in topological order; also seed any inactive nodes).
        let mut h_fwd = vec![[0.0f32; EMBED_DIM]; n_all];
        let mut child_buf = Vec::with_capacity(4);
        for &id in &active {
            child_buf.clear();
            for &ch in &circuit.nodes[id.0].children {
                child_buf.push(h_fwd[ch.0]);
            }
            h_fwd[id.0] = self.eval_fwd_tag(circuit.nodes[id.0].tag, &child_buf);
        }

        // Reverse-topological backward consumer sweep.
        let mut h_bwd = vec![[0.0f32; EMBED_DIM]; n_all];
        for &id in active.iter().rev() {
            h_bwd[id.0] = self.eval_bwd_node(circuit, &parents, id, &h_bwd);
        }

        // Strictly-positive per-node readout.
        let mut node_z = vec![0.0f32; n_all];
        let mut total_cost = 0.0f32;
        for &id in &active {
            let z = self.eval_node_z(&h_fwd[id.0], &h_bwd[id.0]);
            node_z[id.0] = z;
            total_cost += softplus(z);
        }
        let pred = (total_cost + LOG_TIME_EPS).ln();

        CircuitEvalState {
            circuit: circuit.clone(),
            active,
            active_slot,
            parents,
            h_fwd,
            h_bwd,
            node_z,
            total_cost,
            pred,
        }
    }

    fn cost(&self, state: &Self::State) -> f64 {
        f64::from(state.pred)
    }

    fn gradient(&self, state: &Self::State) -> Self::Gradient {
        let n_all = state.circuit.nodes.len();
        let inv_total = 1.0 / (state.total_cost + LOG_TIME_EPS);
        let mut d_h_fwd = vec![[0.0f32; EMBED_DIM]; n_all];

        for &id in &state.active {
            let dz = sigmoid(state.node_z[id.0]) * inv_total;
            for d in 0..EMBED_DIM {
                d_h_fwd[id.0][d] = dz * self.eval.w_lin_fwd[d];
            }
        }

        for &id in state.active.iter().rev() {
            let hf = &state.h_fwd[id.0];
            let mut d_pre = [0.0f32; EMBED_DIM];
            for d in 0..EMBED_DIM {
                d_pre[d] = d_h_fwd[id.0][d] * (1.0 - hf[d] * hf[d]);
            }
            let node = &state.circuit.nodes[id.0];
            match (node.tag, node.children.as_slice()) {
                (NodeTag::Op(OpKind::Mul), &[x, y]) => {
                    let hx = &state.h_fwd[x.0];
                    let hy = &state.h_fwd[y.0];
                    let dbc = matvec_t(&self.eval.w_bc, &d_pre);
                    let dprod = matvec_t(&self.eval.w_prod, &d_pre);
                    for d in 0..EMBED_DIM {
                        d_h_fwd[x.0][d] += dbc[d] + dprod[d] * hy[d];
                        d_h_fwd[y.0][d] += dbc[d] + dprod[d] * hx[d];
                    }
                }
                (NodeTag::Op(OpKind::MulAdd), &[x, y, z]) => {
                    let hx = &state.h_fwd[x.0];
                    let hy = &state.h_fwd[y.0];
                    let da = matvec_t(&self.eval.w_a, &d_pre);
                    let dbc = matvec_t(&self.eval.w_bc, &d_pre);
                    let dprod = matvec_t(&self.eval.w_prod, &d_pre);
                    for d in 0..EMBED_DIM {
                        d_h_fwd[x.0][d] += dbc[d] + dprod[d] * hy[d];
                        d_h_fwd[y.0][d] += dbc[d] + dprod[d] * hx[d];
                        d_h_fwd[z.0][d] += da[d];
                    }
                }
                (_, kids) if !kids.is_empty() => {
                    let da = matvec_t(&self.eval.w_a, &d_pre);
                    for &ch in kids {
                        for d in 0..EMBED_DIM {
                            d_h_fwd[ch.0][d] += da[d];
                        }
                    }
                }
                _ => {}
            }
        }

        CircuitGrad { d_h_fwd }
    }

    fn screen_edit(&self, state: &Self::State, grad: &Self::Gradient, edit: &CircuitEdit) -> f32 {
        if state.active_slot[edit.target.0] == usize::MAX {
            return 0.0;
        }
        let new_h = self.eval_edit_new_fwd(state, edit);
        let h_repl = match edit.replacement {
            EditNodeRef::Existing(id) => state.h_fwd[id.0],
            EditNodeRef::New(idx) => new_h[idx],
        };
        let h_cur = &state.h_fwd[edit.target.0];
        let g = &grad.d_h_fwd[edit.target.0];
        let mut dot = 0.0f32;
        for d in 0..EMBED_DIM {
            dot += g[d] * (h_repl[d] - h_cur[d]);
        }
        dot
    }

    fn delta(&self, state: &Self::State, edit: &CircuitEdit) -> Option<f64> {
        if state.active_slot[edit.target.0] == usize::MAX {
            return Some(0.0);
        }
        if Self::edit_creates_cycle(state, edit) {
            return None;
        }
        let (new_circuit, repl_id) = Self::splice_circuit(&state.circuit, edit);
        let next = self.sparse_update(state, new_circuit, repl_id, edit);
        Some(f64::from(next.pred - state.pred))
    }

    fn apply(&self, state: &mut Self::State, edit: &CircuitEdit) -> Option<CircuitNodeId> {
        if Self::edit_creates_cycle(state, edit) {
            return None;
        }
        let (new_circuit, repl_id) = Self::splice_circuit(&state.circuit, edit);
        *state = self.sparse_update(state, new_circuit, repl_id, edit);
        Some(repl_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_circuit_edit_delta_and_apply_match_full_init_exactly() {
        // Build `a*b + a*c` as a concrete Circuit (no e-graph anywhere!).
        let mut arena = ExprArena::new();
        let a = arena.push_var(0);
        let b = arena.push_var(1);
        let c = arena.push_const(0.75);
        let ab = arena.push_binary(OpKind::Mul, a, b);
        let ac = arena.push_binary(OpKind::Mul, a, c);
        let root = arena.push_binary(OpKind::Add, ab, ac);
        let circuit = Circuit::from_arena(&arena, root);

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 77);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };
        let mut state = ce.init(&circuit);
        let grad = ce.gradient(&state);

        // Locate leaf ids `a`, `b`, `c` in `circuit.nodes`.
        let id_a = CircuitNodeId(
            circuit
                .nodes
                .iter()
                .position(|n| n.tag == NodeTag::Var(0))
                .unwrap(),
        );
        let id_b = CircuitNodeId(
            circuit
                .nodes
                .iter()
                .position(|n| n.tag == NodeTag::Var(1))
                .unwrap(),
        );
        let id_c = CircuitNodeId(
            circuit
                .nodes
                .iter()
                .position(|n| matches!(n.tag, NodeTag::Const(_)))
                .unwrap(),
        );

        // Edit 1: Factor `a*b + a*c -> a * (b + c)` at the root (retires ab, ac; adds b+c, a*(b+c))!
        let factor_edit = CircuitEdit {
            target: circuit.root,
            new_nodes: vec![
                EditNode {
                    tag: NodeTag::Op(OpKind::Add),
                    children: vec![EditNodeRef::Existing(id_b), EditNodeRef::Existing(id_c)],
                },
                EditNode {
                    tag: NodeTag::Op(OpKind::Mul),
                    children: vec![EditNodeRef::Existing(id_a), EditNodeRef::New(0)],
                },
            ],
            replacement: EditNodeRef::New(1),
        };

        let screen = ce.screen_edit(&state, &grad, &factor_edit);
        assert!(screen.is_finite());

        let inc_delta = ce.delta(&state, &factor_edit).expect("acyclic factor edit");
        let old_pred = state.pred;
        let repl_id = ce.apply(&mut state, &factor_edit).expect("apply succeeds");
        assert_eq!(state.circuit.root, repl_id);

        // Compare against completely fresh `init` on the resulting circuit!
        let fresh = ce.init(&state.circuit);
        assert!(
            ((state.pred - old_pred) as f64 - inc_delta).abs() < 1e-5,
            "delta vs apply mismatch"
        );
        assert!(
            (state.pred - fresh.pred).abs() < 1e-5,
            "incremental apply vs fresh init mismatch: inc={} vs fresh={}",
            state.pred,
            fresh.pred
        );

        // Edit 2: Cycle check — replacing `id_a` with `circuit.root` (which depends on `id_a`) must return `None`!
        let cyclic_edit = CircuitEdit {
            target: id_a,
            new_nodes: vec![],
            replacement: EditNodeRef::Existing(state.circuit.root),
        };
        assert!(
            ce.delta(&state, &cyclic_edit).is_none(),
            "cyclic edit must be rejected"
        );
        assert!(
            ce.apply(&mut state, &cyclic_edit).is_none(),
            "cyclic apply must be rejected"
        );

        // Edit 3: Pure reuse/collapse — replacing root with `id_a` retires all interior nodes cleanly!
        let collapse_edit = CircuitEdit {
            target: state.circuit.root,
            new_nodes: vec![],
            replacement: EditNodeRef::Existing(id_a),
        };
        let d_col = ce.delta(&state, &collapse_edit).unwrap();
        let old_p2 = state.pred;
        ce.apply(&mut state, &collapse_edit).unwrap();
        let fresh2 = ce.init(&state.circuit);
        assert!(((state.pred - old_p2) as f64 - d_col).abs() < 1e-5);
        assert!((state.pred - fresh2.pred).abs() < 1e-5);
        assert_eq!(state.active.len(), 1);
    }
}
