//! Cost model for e-graph extraction.
//!
//! The cost model controls which equivalent expression the e-graph extracts.
//! It uses `OpKind` from `pixelflow-ir` as the canonical operation enumeration.
//!
//! # Architecture
//!
//! The module provides two levels of abstraction:
//!
//! 1. **`CostFunction` trait**: Pluggable interface for any cost estimator
//! 2. **`CostModel` struct**: Hardcoded O(1) lookup table based on OpKind
//!
//! This allows the e-graph extraction to use either:
//! - Fast hardcoded costs (`CostModel`)
//! - Custom domain-specific cost models

use super::node::ENode;
use pixelflow_ir::kind::OpMap;
use pixelflow_ir::{Fold, FoldHeader, OpKind};

/// The price of a node only legalization can remove: a `Dwrt` the chain rule
/// did not reach. The term is correct, the calculus left it symbolic, and
/// `pixelflow_ir::passes::lower_dwrt` will lower it after extraction.
///
/// **A legalization price, never an accuracy knob.** It decides one thing:
/// that extraction takes any derivative the chain rule derived over the
/// symbolic node, which it must be dear enough to do.
///
/// Finite rather than a sentinel, for the reason [`CostModel::node_op_cost`]
/// gives at its `Dwrt` arm: extraction must be able to *keep* the node and
/// hand it on, and a saturating price makes the DP's claim disagree with the
/// recomputed price of the term it names.
pub(crate) const LEGALIZATION_PRICE: usize = 1000;

// ============================================================================
// Latency Prior — single source of truth
// ============================================================================

/// Handcrafted per-op cycle-latency estimates, indexed by `OpKind::index()`.
///
/// This is the ONE place these numbers are allowed to live. Both the static
/// [`CostModel`] (via [`CostModel::latency_prior`]) and the Guide's op
/// embedding initialization
/// (`nnue::factored::OpEmbeddings::init_with_latency_prior`) derive their
/// costs from this table so the two representations cannot drift apart. If
/// you're tempted to hand-tune a number in one place, change it here instead.
///
/// Handcrafted cycle estimates, one per op.
///
/// Written as an exhaustive `match` rather than a positional per-op array.
/// The array form aligned to the discriminants only
/// by convention, nothing checked the convention, and it drifted: while the
/// discriminants had gaps the table was written densely, so 13 of 50 ops read
/// their neighbour's cycle count. `Dwrt` came back 10 instead of 1000 — cheap
/// enough for extraction to pick an unlowered derivative, which is exactly what
/// the 1000 exists to prevent — and `Shr`, which `expand_log2` emits, came back
/// 1000 instead of 1.
///
/// A `match` cannot drift: adding an op is a compile error until it is priced.
///
/// # Measured basis (2026-08-10, Apple M2 Max, aarch64 NEON JIT)
///
/// The non-trivial entries below are **measured, not guessed**: serial chains
/// of K=8 vs K=32 applications of each op, JIT-compiled through
/// `compile` (so transcendentals are timed in their
/// `expand_transcendentals` lowered form — the form this table is actually
/// pricing) and timed under `BenchMode::Latency`; the per-stage slope cancels
/// call overhead exactly.
///
/// **The transcendental entries are stale as of the Horner fusion.**
/// `passes::horner_step` now emits one `MulAdd` where it emitted `Mul` + `Add`,
/// so every polynomial expansion lost ~5 ops (`sin`: 5 mul + 5 add → 5
/// `MulAdd`) and each affected entry below now prices a lowering that no longer
/// exists. Extraction is *unaffected* — the e-graph runs before that lowering
/// and reads `Sin` as one node with the cost named here, so nothing it chooses
/// has changed (`optimizer_equivalence` digests identically) — but the numbers
/// are now upper bounds, which biases extraction mildly *against*
/// transcendentals. Re-deriving them is a measurement, not a guess: rerun
/// `pixelflow-pipeline/examples/measure_latency_prior.rs` per its protocol. Units are normalized so `Add = 4` (the table's
/// historical unit; measured FADD slope 0.87ns/stage ≈ 3 real cycles at
/// ~3.4GHz). Two independent runs agreed within 3% on every corrected entry.
/// Protocol: `pixelflow-pipeline/examples/measure_latency_prior.rs`.
///
/// The headline correction: `Pow` was priced 12 — cheaper than a hardware
/// `Sqrt` at 15 — but `expand_transcendentals` lowers `Pow(a,b)` to
/// `exp2(b·log2 a)`, two bit-manipulation polynomial kernels. Measured: 196
/// (and the measurement is internally consistent: Log2 121 + Mul 5 + Exp2 69
/// ≈ 196, likewise Ln ≈ Log2+Mul, Asin ≈ Atan2+Sqrt+Mul+Sub). With the old
/// table, extraction preferred `Pow(x, 0.5)` over `Sqrt(x)` — a measured
/// 2.8x kernel slowdown shipped by the DEFAULT cost model.
///
/// Also corrected by the same measurement: `Recip` (10 → 16) and `Rsqrt`
/// (5 → 21) are *slower* serially than the hardware `Div` (11) and `Sqrt`
/// (15) they approximate on this backend — the NEON lowering is
/// estimate + Newton steps, a serial chain, not a cheap single instruction.
///
/// Caveat: measured on one machine (aarch64 NEON). The lowered subgraphs are
/// the same shape on x86, so the ordering is expected to transfer, but the
/// exact ratios are host-specific — see `cargo xtask isa-matrix`.
#[must_use]
pub fn latency_prior_cycles() -> OpMap<usize> {
    OpMap::from_fn(|op| match op {
        OpKind::Var => 0,     // free
        OpKind::Const => 0,   // free
        OpKind::Param => 0,   // free: a leaf
        OpKind::Add => 4,     // measured 4.0 (anchor)
        OpKind::Sub => 4,     // measured 4.0
        OpKind::Mul => 5,     // measured 5.3
        OpKind::Div => 11,    // measured 11.3 (was 15)
        OpKind::Neg => 3,     // measured 3.1 (was 1)
        OpKind::Sqrt => 15,   // measured 14.5
        OpKind::Rsqrt => 21,  // measured 21.5 — estimate + NR chain (was 5)
        OpKind::Abs => 3,     // measured 3.1 (was 1)
        OpKind::Min => 3,     // measured 2.7 (was 4)
        OpKind::Max => 3,     // measured 2.7 (was 4)
        OpKind::MulAdd => 5,  // fused; measured 5.5, kept at Mul parity
        OpKind::Recip => 16,  // measured 16.0 — estimate + NR chain (was 10)
        OpKind::Floor => 4,   // measured ~4
        OpKind::Ceil => 4,    // measured 4.3
        OpKind::Round => 4,   // measured 4.3
        OpKind::Sin => 70,    // measured 70.6 (was 10)
        OpKind::Cos => 75,    // measured 74.8 (was 10)
        OpKind::Tan => 87,    // measured 86.8 (was 10)
        OpKind::Asin => 103,  // measured 102.8 (was 10)
        OpKind::Acos => 103,  // measured 102.9 (was 10)
        OpKind::Atan => 79,   // measured 79.3 (was 10)
        OpKind::Exp => 75,    // measured 74.7 (was 10)
        OpKind::Exp2 => 69,   // measured 69.1 (was 10)
        OpKind::Ln => 128,    // measured 127.6 (was 10)
        OpKind::Log2 => 122,  // measured 122.0 (was 10)
        OpKind::Log10 => 134, // measured 133.6 (was 10)
        OpKind::Atan2 => 79,  // measured 78.8 (was 10)
        OpKind::Pow => 196,   // measured 196.2 ≈ Log2 + Mul + Exp2 (was 12)
        OpKind::Lt => 3,
        OpKind::Le => 3,
        OpKind::Gt => 3,
        OpKind::Ge => 3,
        OpKind::Eq => 3,
        OpKind::Ne => 3,
        OpKind::If => 4, // the select; the arms are averaged where the DP adds them (`extract.rs`'s `below`)
        OpKind::Tuple => 0, // free (structural)
        OpKind::TruncToInt => 1, // cvttps2dq
        OpKind::IntToFloat => 1, // cvtdq2ps
        OpKind::IAdd => 1, // paddd
        OpKind::Shl => 1,
        OpKind::Shr => 1,
        OpKind::BitAnd => 1,
        OpKind::BitOr => 1,
        // Estimates, not measurements: each is one instruction, and the
        // 32-bit multiply is the one with a multiplier's latency (two passes of
        // it on most x86 cores). `measure_latency_prior` has not been run for them.
        OpKind::BitXor => 1,
        OpKind::ISub => 1,
        OpKind::IMin => 1,
        OpKind::IMax => 1,
        OpKind::Sar => 1,
        OpKind::IMul => 10,
        // Estimates too: a hoisted table row and one byte shuffle, and the
        // bit count, which is a dozen word ops where a target has no
        // instruction for it (`passes::legalize_back`).
        OpKind::Popcount => 12,
        OpKind::Lookup => 12,
        OpKind::RawLookup => 12,
        // Estimates: one instruction each on NEON, and the saturating add is
        // three word ops where a target lacks it.
        OpKind::UMin => 1,
        OpKind::UAddSat => 3,
        // An estimate, of the expansion: which targets have a shorter form is
        // theirs to know, and one prior serves them all. It is eight
        // independent rounds of four word ops once the columns are taken from
        // the matrix. The rounds overlap, so it is less than their sum.
        OpKind::BitMatXor => 40,
        OpKind::BitMatOr => 40,
        // A reinterpretation is the same register: `program/lower.rs` maps
        // the node to its operand and no backend emits anything for it. Zero
        // is its price, not the absence of one — a positive cost would steer
        // extraction away from a form that spells out a reinterpretation the
        // hardware performs for free either way.
        OpKind::Bits => 0,
        OpKind::Float => 0,
        OpKind::Dwrt => LEGALIZATION_PRICE,
        OpKind::Buffer => 0,     // leaf, free
        OpKind::Gather => 10,    // memory read
        OpKind::RawGather => 10, // primitive memory read
        // A fold's cost depends on its trip count, its monoid and its body,
        // and an `OpKind` carries none of them; `CostModel::fold_cost` is
        // where it is priced. Zero here is not a price, only the absence of
        // one: codegen's guard analysis once read it as the price of a whole
        // loop, and refused a branch over a 64-trip fold as too cheap to be
        // worth one; no arm is priced now. (It said "lowered (unrolled)
        // before costing" while folds were unrolled before saturation. They
        // no longer are: codegen emits a surviving fold as a loop.)
        OpKind::Reduce => 0,
        // A leaf like Buffer: its one broadcast load lands in the per-call
        // prologue, which the per-sample cost model does not see.
        OpKind::Uniform => 0,
    })
}

// ============================================================================
// Cost Function Trait
// ============================================================================

/// Trait for pluggable cost functions in e-graph extraction.
///
/// Implementors provide a cost estimate for ENodes, enabling different
/// cost models (hardcoded, learned neural, domain-specific) to be used
/// interchangeably during extraction.
///
/// # Contract
///
/// - `node_cost` returns a cost in arbitrary units (lower is better)
/// - Leaves (Var, Const) should typically return 0
/// - Costs should be consistent: same input → same output
///
/// # Example
///
/// ```ignore
/// // Using the hardcoded cost model
/// let costs = CostModel::default();
/// let (tree, cost) = extract(&egraph, root, &costs);
/// ```
pub trait CostFunction {
    /// Expression policy, shared by candidate pricing and settled replay.
    fn extraction(&self) -> &super::decision::Extraction {
        &super::decision::Extraction::DEFAULT
    }

    /// Estimate the cost of a single ENode given its parent context.
    ///
    /// This is the atomic operation cost, NOT including children.
    /// The extraction algorithm sums child costs separately.
    ///
    /// `parent` is the OpKind of the operation using this result.
    /// This allows for 'sliding window' optimizations (e.g. FMA detection).
    fn node_cost(&self, node: &ENode, parent: Option<OpKind>) -> usize;

    /// How many times a fold's body is priced as running: its known range's
    /// length, else the trips this model picks for a count nothing here knows
    /// ([`DEFAULT_UNKNOWN_TRIPS`] unless the model chooses another).
    ///
    /// The one place an unknown count becomes a number, and it is a *choice of
    /// the model*, not a property of the fold: nothing in the IR names it, so
    /// choosing it later — at materialization, from the extent the call
    /// supplies — changes this method's answer and no other code.
    fn trips(&self, header: FoldHeader) -> u64 {
        self.extraction().trips(header, DEFAULT_UNKNOWN_TRIPS)
    }

    /// Get the cost of an operation by OpKind (optional, for interop).
    fn cost_by_kind(&self, _op: OpKind, _parent: Option<OpKind>) -> usize {
        panic!("CostFunction::cost_by_kind not implemented");
    }
}

/// The trips a fold is priced at when its range is not known: 32.
///
/// LLVM's `BranchProbabilityInfo` weights a loop's back edge 124 against its
/// exit's 4 (`LBH_TAKEN_WEIGHT`, `LBH_NONTAKEN_WEIGHT`), a back-edge
/// probability of 31/32, so a loop it knows nothing about runs
/// `1 / (1 − 31/32) = 32` times. Policy, not a measurement of these kernels: the
/// static model prices a fold before its bound has a value
/// (docs/language/2026-10-20-a-bound-is-a-value.md §1.5), and a ranking at 32
/// may differ from one at the real count (§4). A uniform's declared default is
/// not a better pick: the kernel key excludes it (L9, one program serves every
/// count), so a price read off it would make one key extract two programs.
/// Nested folds whose ranges are not known multiply, as their trips do.
pub const DEFAULT_UNKNOWN_TRIPS: u64 = 32;

/// Cost model indexed by OpKind.
///
/// Uses [`OpMap`] internally for O(1) lookup.
/// Includes depth penalty for compile-time optimization.
#[derive(Clone, Debug)]
pub struct CostModel {
    /// Decision rows applied after op lookup.
    pub extraction: super::decision::Extraction,
    /// Cost per operation.
    costs: OpMap<usize>,
    /// Depth at which to start applying penalties.
    pub depth_threshold: usize,
    /// Penalty per depth level beyond threshold.
    pub depth_penalty: usize,
    /// Trips a fold with a value bound is priced at; see [`CostFunction::trips`].
    unknown_trips: u64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl CostModel {
    /// Create a cost model seeded with the handcrafted latency-prior cycle
    /// table (`latency_prior_cycles`).
    ///
    /// This is the default: an all-zero cost model makes every expression
    /// "free" and extraction degenerates to an arbitrary tie-break, so
    /// zero-cost is never a useful baseline for real extraction. Use
    /// [`CostModel::zero`] explicitly if you actually want all-zero costs
    /// (e.g. to test structural properties independent of cost).
    #[must_use]
    pub fn new() -> Self {
        Self::latency_prior()
    }

    /// Create a cost model from the handcrafted latency-prior cycle table.
    ///
    /// Source of truth: `latency_prior_cycles`, shared with
    /// `nnue::factored::OpEmbeddings::init_with_latency_prior` so the static
    /// table and the Guide's op-embedding prior cannot drift apart.
    #[must_use]
    pub fn latency_prior() -> Self {
        Self {
            costs: latency_prior_cycles(),
            depth_threshold: 1024, // Effectively disabled
            depth_penalty: 0,
            unknown_trips: DEFAULT_UNKNOWN_TRIPS,
            extraction: super::decision::Extraction::DEFAULT,
        }
    }

    /// Set the fallback trip observation for a value-bounded fold.
    /// The default estimation row returns this observation unchanged.
    #[must_use]
    pub fn with_unknown_trips(self, trips: u64) -> Self {
        Self {
            unknown_trips: trips,
            ..self
        }
    }

    /// Create an all-zero cost model.
    ///
    /// Every expression costs nothing, so extraction can't distinguish
    /// equivalent forms on cost alone. Only useful for tests that check
    /// structural extraction behavior (DAG sharing, cycle handling, etc.)
    /// independent of any particular cost table.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            costs: OpMap::splat(0),
            depth_threshold: 1024, // Effectively disabled
            depth_penalty: 0,
            unknown_trips: DEFAULT_UNKNOWN_TRIPS,
            extraction: super::decision::Extraction::DEFAULT,
        }
    }

    /// Create with aggressive depth penalty for complex kernels.
    #[must_use]
    pub fn shallow() -> Self {
        Self {
            depth_threshold: 16,
            depth_penalty: 500,
            ..Self::new()
        }
    }

    // =========================================================================
    // Accessors
    // =========================================================================

    /// Get cost for an OpKind.
    #[inline]
    #[must_use]
    pub fn cost(&self, op: OpKind) -> usize {
        self.costs[op]
    }

    /// Set cost for an OpKind.
    #[inline]
    pub fn set_cost(&mut self, op: OpKind, cost: usize) {
        self.costs[op] = cost;
    }

    /// Get the raw costs array.
    #[must_use]
    pub fn costs(&self) -> &OpMap<usize> {
        &self.costs
    }

    /// Get mutable reference to costs array.
    pub fn costs_mut(&mut self) -> &mut OpMap<usize> {
        &mut self.costs
    }

    /// Calculate the hinge penalty for a given depth.
    #[inline]
    #[must_use]
    pub fn depth_cost(&self, depth: usize) -> usize {
        // `>` is an equivalent mutant to `>=` under cargo-mutants: at
        // `depth == self.depth_threshold` the multiplier `(depth -
        // self.depth_threshold)` is 0 either way, so both branches return the
        // same 0. No test can distinguish them — left as `>` to match the
        // "strictly past the threshold" reading of a hinge penalty.
        if depth > self.depth_threshold {
            (depth - self.depth_threshold) * self.depth_penalty
        } else {
            0
        }
    }

    /// Get cost for an ENode.
    #[must_use]
    pub fn node_op_cost(&self, node: &ENode) -> usize {
        match node {
            ENode::Partition { .. }
            | ENode::Collect { .. }
            | ENode::At { .. }
            | ENode::Pair(_)
            | ENode::Lift { .. }
            | ENode::Extent(_) => {
                unreachable!("a collection cannot occur inside a scalar expression")
            }
            // Buffer is a leaf like Var/Const: the cost of the read lives on
            // the Gather that consumes it. A uniform's load is per call, not
            // per sample.
            //
            // A unit is priced 0 too, and that is a choice with a stated
            // cost. Its body is optimized and priced in its own saturation,
            // and the link splices a key once however often a form mentions
            // it, so a price per mention would only penalize forms that emit
            // the unit once anyway. What 0 does not see is a rewrite that
            // changes how *often* a unit is evaluated — hoisting it out of a
            // fold body it does not read, say — which this table then decides
            // by the ops around the unit rather than by the unit's own cost.
            // Law U (`crate::runtime`) holds regardless; the outer term's
            // choice among such forms is not cost-optimal, and the outer term
            // of a program of units (an `if id < k` tree) offers none.
            ENode::Var(_)
            | ENode::Const(_)
            | ENode::Buffer(_)
            | ENode::Uniform(_)
            | ENode::Param(_)
            | ENode::Ref { .. } => 0,
            // `Dwrt` is the internal autodiff marker, and the latency table
            // already carries a considered number for it (1000 — dear enough
            // that the extractor takes the chain rule wherever saturation
            // produced one).
            //
            // It used to be overridden to `usize::MAX / 4` here, on the
            // reasoning that "extraction must never choose it". That was safe
            // only while `LowerDwrt` ran *before* saturation, so a `Dwrt`
            // could not reach the e-graph in the first place. It runs last
            // now (`pixelflow_search::runtime`) — legalization is the
            // fallback for what the rules declined — so extraction must be
            // able to *keep* a `Dwrt` the chain rule did not reach, and hand
            // it to the legalizer. A sentinel makes that unrepresentable:
            // the DP settles on a finite term while the recomputed price
            // saturates, and the two come apart in the claim/price audit.
            //
            // Expensive, not infinite, is the distinction. The same one the
            // fold arm below makes, for the same reason.
            ENode::Op { op, .. } => self.cost(*op),
            // A shift costs its table entry whatever its count: the count is
            // an immediate, not an operand to evaluate.
            ENode::Shift { direction, .. } => self.cost(direction.op()),
            // **A fold's own work is its combiner chain**: `len - 1`
            // applications of the monoid's operation. The body's `len`
            // evaluations are not here — a node's cost cannot see its
            // children's — they are applied where the DP adds the body in,
            // which is the one place that number exists. See
            // `extract.rs`'s `below`.
            //
            // This was `usize::MAX / 4`, the prohibitive sentinel `Dwrt` also
            // carried then (it costs its table entry now, above), on the
            // reasoning that a surviving fold was unrolled afterwards past
            // everything that could fold across the copies, so any
            // decomposition in the e-class was strictly better. That held
            // only while the legalizer ran *before* saturation. With it last
            // (`pixelflow_search::runtime`), an unpriced fold is what forces
            // the graph to unroll internally to escape the sentinel — four
            // nodes reaching the 500-class cap through `PeelFold` — and,
            // because the sentinel saturates, a DP claim that no longer
            // equals the price of the term it names, which `extract.rs`'s
            // claim/price audit catches outright. Nothing unrolls a surviving
            // fold afterwards now: codegen emits it as a loop.
            //
            // So the node's own share is `fold_cost` with the body free. Its
            // trips are the model's ([`CostFunction::trips`]): the range's
            // length, or the model's pick when a bound is a value; the extractor
            // prices a fold whose bounds it chose as literals through the fold
            // over them (`ENode::literal_twin`).
            ENode::Reduce { header, .. } => self.fold_cost(header.fold(), self.trips(*header), 0),
        }
    }

    /// **What one evaluation of `fold` costs**, when it runs `trips` times and
    /// one evaluation of its body costs `body`: the body once per trip, and
    /// the combiner between consecutive trips —
    /// `trips · body + (trips − 1) · combine`.
    ///
    /// The one formula for a fold's price. The extractor reaches it in two
    /// halves, because a node's own cost cannot see its children's:
    /// [`node_op_cost`](Self::node_op_cost) is `fold_cost(fold, trips, 0)`,
    /// the combiner chain, and the DP multiplies the body's price by the trip
    /// count where it has that price in hand (`extract.rs`'s `below`).
    ///
    /// `trips` is [`CostFunction::trips`] of the node that holds the fold:
    /// its range's length when the range is known, else the model's pick; the
    /// extractor reads it off a fold's literal twin when it chose the fold's
    /// bounds as literals.
    ///
    /// Saturating: a nest of long folds over an expensive body is a price
    /// past any budget, not an overflow.
    #[must_use]
    pub fn fold_cost(&self, fold: Fold, trips: u64, body: usize) -> usize {
        let trips = usize::try_from(trips).unwrap_or(usize::MAX);
        let combines = trips.saturating_sub(1);
        trips
            .saturating_mul(body)
            .saturating_add(combines.saturating_mul(self.cost(fold.combine_op())))
    }

    /// Exact max-plus critical-path latency through `arena` rooted at `root`.
    ///
    /// Every node's critical path is its own op latency plus the maximum
    /// critical path of its operands — computed once per distinct DAG node,
    /// so shared subexpressions are memoized rather than re-walked and the
    /// longest weighted dependency chain from any leaf to `root` is returned.
    ///
    /// - Leaves (`Var`, `Placeholder`, `Const`, `Param`, `Buffer`, `Uniform`): `0`.
    /// - `Op(op)`: `self.cost(op) + max_{c in children} cp(c)`.
    /// - `Reduce(header)`: single-iteration critical path (`combine + cp(body) + max_{b in bounds} cp(b)`),
    ///   where `combine` is `self.cost(fold.combine_op())` when `trips > 1` and `0` otherwise.
    ///   Not scaled by `trips`, so splitting one loop into two via `HalveFold` does not appear
    ///   to halve latency on a tie.
    /// - `Ref(kref)`: critical path of the referenced kernel's term.
    /// - `Apply(kref)`: critical path of the referenced kernel's term plus the
    ///   maximum critical path of its coordinate-warp arguments.
    #[must_use]
    pub fn critical_path_cost(
        &self,
        arena: &pixelflow_ir::ExprArena,
        root: pixelflow_ir::ExprId,
    ) -> usize {
        let mut memo = arena.dag().side_table(None::<usize>);
        let mut stack = alloc::vec![(arena.at(root), false)];

        while let Some((node, children_done)) = stack.pop() {
            if memo[node].is_some() {
                continue;
            }
            if !children_done {
                stack.push((node, true));
                for child in node.children() {
                    if memo[child].is_none() {
                        stack.push((child, false));
                    }
                }
                continue;
            }
            let cp = match node.get() {
                pixelflow_ir::ExprData::Var(_)
                | pixelflow_ir::ExprData::Placeholder(_)
                | pixelflow_ir::ExprData::Const(_)
                | pixelflow_ir::ExprData::Param(_)
                | pixelflow_ir::ExprData::Buffer(_)
                | pixelflow_ir::ExprData::Uniform(_) => 0,
                pixelflow_ir::ExprData::Op(op) => {
                    let max_child = node
                        .children()
                        .map(|c| memo[c].expect("child computed before parent"))
                        .max()
                        .unwrap_or(0);
                    self.cost(*op).saturating_add(max_child)
                }
                pixelflow_ir::ExprData::Reduce(header) => {
                    let mut children = node.children();
                    let body = children.next().expect("a fold has a body");
                    let body_cp = memo[body].expect("fold body computed before fold");
                    let bounds_cp = children
                        .map(|c| memo[c].expect("fold bound computed before fold"))
                        .max()
                        .unwrap_or(0);
                    let combine = if self.trips(*header) > 1 {
                        self.cost(header.fold().combine_op())
                    } else {
                        0
                    };
                    combine.saturating_add(body_cp).saturating_add(bounds_cp)
                }
                pixelflow_ir::ExprData::Ref(kref) => {
                    let mut sub = pixelflow_ir::ExprArena::new();
                    let sub_root = sub.splice_term(kref.kernel().term());
                    self.critical_path_cost(&sub, sub_root)
                }
                pixelflow_ir::ExprData::Apply(kref) => {
                    let max_arg = node
                        .children()
                        .map(|c| memo[c].expect("warp arg computed before apply"))
                        .max()
                        .unwrap_or(0);
                    let mut sub = pixelflow_ir::ExprArena::new();
                    let sub_root = sub.splice_term(kref.kernel().term());
                    self.critical_path_cost(&sub, sub_root)
                        .saturating_add(max_arg)
                }
            };
            memo[node] = Some(cp);
        }

        memo[arena.at(root)].expect("root critical path computed")
    }

    /// Get cost by operation name (for backward compatibility).
    ///
    /// # Panics
    ///
    /// Panics if `name` does not match a known `OpKind`. Silently mapping
    /// an unrecognized name to `Add`'s cost would let typos and stale
    /// callers pass through with a wrong-but-plausible number — fail loud
    /// instead.
    #[must_use]
    pub fn cost_by_name(&self, name: &str) -> usize {
        let op = OpKind::from_name(name)
            .unwrap_or_else(|| panic!("CostModel::cost_by_name: unknown op name {name:?}"));
        self.cost(op)
    }
}

// ============================================================================
// CostFunction Implementation for CostModel
// ============================================================================

impl CostFunction for CostModel {
    fn extraction(&self) -> &super::decision::Extraction {
        &self.extraction
    }

    fn trips(&self, header: FoldHeader) -> u64 {
        self.extraction().trips(header, self.unknown_trips)
    }

    fn node_cost(&self, node: &ENode, _parent: Option<OpKind>) -> usize {
        self.node_op_cost(node)
    }

    fn cost_by_kind(&self, op: OpKind, _parent: Option<OpKind>) -> usize {
        self.cost(op)
    }
}

#[cfg(test)]
mod every_op_is_priceable {
    use super::{CostModel, latency_prior_cycles};
    use pixelflow_ir::kind::OpKind;

    /// `cost`/`set_cost` subscript a positional per-op array with
    /// `OpKind::index()`. That is only total while the discriminants are dense.
    ///
    /// They were not, until 2026-08-02: `Gather`/`RawGather`/`Reduce` sat past
    /// three gaps and indexed 50..=52 into a 50-slot array. Nothing caught it
    /// because `arena_to_egraph` refuses `Buffer` leaves before extraction
    /// runs, and every `Gather` has one — so the panic was reachable only by
    /// pricing an op the front end happened never to hand over. Pricing the
    /// whole enum here does not depend on that accident holding.
    /// The prices that are load-bearing rather than advisory.
    ///
    /// `Dwrt` is priced prohibitively so extraction never selects an unlowered
    /// derivative — `arena_to_schedule` (`program/lower.rs`) panics on one that reaches codegen, and
    /// that panic is supposed to be unreachable. When the table was positional
    /// and `index()` was sparse, `Dwrt` came back 10, which is cheaper than
    /// `Div`. `Shr` got Dwrt's 1000 in the same shift, which taught the
    /// optimizer to avoid the shifts `expand_log2` is built from.
    #[test]
    fn the_prohibitive_prices_are_actually_prohibitive() {
        let cycles = latency_prior_cycles();

        assert_eq!(cycles[OpKind::Dwrt], 1000, "Dwrt must stay unselectable");
        assert!(
            cycles[OpKind::Dwrt] > 100 * cycles[OpKind::Mul],
            "Dwrt at {} is not prohibitive next to Mul at {}",
            cycles[OpKind::Dwrt],
            cycles[OpKind::Mul]
        );

        // The bit-manipulation atoms exp/log lower into are single
        // instructions and must be priced like it.
        for op in [
            OpKind::Shl,
            OpKind::Shr,
            OpKind::BitAnd,
            OpKind::BitOr,
            OpKind::IAdd,
            OpKind::TruncToInt,
            OpKind::IntToFloat,
            OpKind::BitXor,
            OpKind::ISub,
            OpKind::IMin,
            OpKind::IMax,
            OpKind::Sar,
            OpKind::UMin,
        ] {
            assert_eq!(cycles[op], 1, "{op:?} is a single instruction");
        }

        // The word ops that are more than one single-cycle instruction. The
        // table ops' prices are estimates, so what is pinned is the claim the
        // table makes of them: dearer than any one instruction above.
        assert_eq!(cycles[OpKind::IMul], 10, "a multiplier's latency");
        for op in [OpKind::Popcount, OpKind::Lookup, OpKind::RawLookup] {
            assert!(
                cycles[op] > cycles[OpKind::IMul],
                "{op:?} at {} is priced as one instruction",
                cycles[op]
            );
        }

        // The reinterpretations are no instruction at all.
        for op in [OpKind::Bits, OpKind::Float] {
            assert_eq!(cycles[op], 0, "{op:?} is the same register");
        }
    }

    /// Pricing is total: every op has a cost, and asking for one cannot fail.
    ///
    /// `Gather`/`RawGather`/`Reduce` are named outright rather than left to
    /// the walk over `all()`. They sit at the end of the table, which is where
    /// an op goes missing from a table-filling loop without anyone noticing,
    /// so naming them tests the walk as much as the pricing.
    #[test]
    fn every_op_can_be_priced() {
        let mut model = CostModel::latency_prior();

        for op in [OpKind::Gather, OpKind::RawGather, OpKind::Reduce] {
            let _priced = model.cost(op);
            model.set_cost(op, 1);
        }

        for op in OpKind::all() {
            let _priced = model.cost(op);
            model.set_cost(op, 1);
        }
    }

    /// `CostModel::zero()` exists specifically so extraction tests can check
    /// structural behavior (DAG sharing, cycle handling) independent of any
    /// cost table — see its doc comment. That property only holds if every
    /// op is actually priced at 0; if `zero()` ever returned the
    /// `latency_prior` table instead (an easy mix-up, since both build a
    /// `CostModel { costs, .. }` with the same shape), every extraction test
    /// built on "cost is irrelevant here" would start silently depending on
    /// real cycle counts instead.
    #[test]
    fn zero_prices_every_op_at_zero_cost() {
        let model = CostModel::zero();
        for op in OpKind::all() {
            assert_eq!(
                model.cost(op),
                0,
                "{op:?} is not zero-priced under CostModel::zero()"
            );
        }
    }

    /// `cost_by_name` used to hand-roll its own `&str -> OpKind` table,
    /// separate from `OpKind::from_name`, and that table's whitelist simply
    /// stopped at `tuple` — every op past it (memory/lattice/bit-manip ops
    /// included) was unreachable by name even though `cost`/`set_cost`
    /// already handled it fine by value. Delegating to `OpKind::from_name`
    /// means `cost_by_name` covers exactly what `cost` covers, nothing more
    /// or less — check that against a sample spanning the enum, not just the
    /// ops the old table happened to list.
    #[test]
    fn cost_by_name_matches_cost_for_every_sampled_op() {
        let model = CostModel::latency_prior();
        for name in [
            "sin",
            "log10",
            "pow",
            "lt",
            "select",
            "tuple",
            "dwrt",
            "buffer",
            "gather",
            "raw_gather",
            "reduce",
            "iadd",
            "shl",
            "trunc_to_int",
        ] {
            let op = OpKind::from_name(name).unwrap_or_else(|| panic!("unknown op name {name:?}"));
            assert_eq!(
                model.cost_by_name(name),
                model.cost(op),
                "cost_by_name({name:?}) should match cost(OpKind::{op:?})"
            );
        }
    }
}

#[cfg(test)]
mod cost_model_accessors {
    use super::{CostFunction, CostModel, DEFAULT_UNKNOWN_TRIPS};
    use crate::egraph::{EGraph, ENode};
    use pixelflow_ir::OpKind;
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};

    /// `set_cost` followed by `cost` for the same op should observe the
    /// value just written, and must not disturb any other op's price —
    /// otherwise `set_cost`/`cost` could be indexing different slots
    /// without any test noticing.
    #[test]
    fn set_cost_then_cost_returns_the_value_just_set_without_disturbing_other_ops() {
        let mut model = CostModel::latency_prior();
        let mul_before = model.cost(OpKind::Mul);

        model.set_cost(OpKind::Add, 777);

        assert_eq!(model.cost(OpKind::Add), 777);
        assert_eq!(
            model.cost(OpKind::Mul),
            mul_before,
            "set_cost(Add, _) must not leak into Mul's price"
        );
    }

    /// `costs()` is a read-only view onto the same table `cost()` reads
    /// from, seeded by the latency prior — not a stub or a freshly
    /// allocated all-zero map.
    #[test]
    fn costs_accessor_reflects_the_latency_prior_table() {
        let model = CostModel::latency_prior();
        assert_eq!(model.costs()[OpKind::Sin], model.cost(OpKind::Sin));
        assert_eq!(model.costs()[OpKind::Add], model.cost(OpKind::Add));
    }

    /// `costs_mut()` must hand back a view into the model's own table:
    /// writing through it should be visible via `cost()` afterward.
    #[test]
    fn costs_mut_edits_are_visible_through_cost() {
        let mut model = CostModel::latency_prior();
        model.costs_mut()[OpKind::Div] = 321;
        assert_eq!(model.cost(OpKind::Div), 321);
    }

    /// `shallow()` keeps the latency-prior op costs (it only overrides the
    /// depth penalty fields), and its depth parameters must differ from
    /// `new()`'s effectively-disabled defaults or the two constructors
    /// would be indistinguishable.
    #[test]
    fn shallow_keeps_latency_prior_op_costs_but_tightens_the_depth_penalty() {
        let shallow = CostModel::shallow();
        let latency_prior = CostModel::latency_prior();

        assert_eq!(shallow.cost(OpKind::Sin), latency_prior.cost(OpKind::Sin));
        assert_eq!(shallow.depth_threshold, 16);
        assert_eq!(shallow.depth_penalty, 500);
        assert_ne!(shallow.depth_threshold, CostModel::new().depth_threshold);
    }

    /// At or below the threshold, depth carries no penalty at all.
    #[test]
    fn depth_cost_is_zero_at_and_below_the_threshold() {
        let model = CostModel::shallow(); // depth_threshold=16, depth_penalty=500
        assert_eq!(model.depth_cost(16), 0);
        assert_eq!(model.depth_cost(10), 0);
    }

    /// Past the threshold, the penalty scales linearly with how far past —
    /// picked so `+`/`-`/`*`/`/` substitutions on either operator each
    /// produce a different, wrong number instead of coincidentally
    /// agreeing with `(depth - threshold) * penalty`.
    #[test]
    fn depth_cost_charges_penalty_per_level_past_the_threshold() {
        let model = CostModel::shallow(); // depth_threshold=16, depth_penalty=500
        assert_eq!(model.depth_cost(18), 1000); // (18 - 16) * 500
    }

    /// `Var`/`Const`/`Buffer` are leaves; the cost of reading a `Buffer` is
    /// charged to the `Gather` that consumes it, so all three price at
    /// zero regardless of what the op-cost table says.
    ///
    /// `Buffer` is asserted alongside the other two rather than left to the
    /// shared match arm: runtime arenas do contain buffer leaves, so if that
    /// arm ever started taking the table price, the buffer *and* its
    /// consuming gather would both be charged and extraction could change
    /// its choices.
    #[test]
    fn node_op_cost_should_price_var_const_and_buffer_leaves_at_zero() {
        let model = CostModel::latency_prior();
        assert_eq!(model.node_op_cost(&ENode::Var(0)), 0);
        assert_eq!(model.node_op_cost(&ENode::constant(2.0)), 0);

        let decl = BufferDecl {
            id: BufferIdentity::mint(),
            width: 8,
            height: 4,
        };
        assert_eq!(model.node_op_cost(&ENode::Buffer(decl)), 0);
    }

    /// `Dwrt` is the unlowered-autodiff marker: dear, so extraction takes the
    /// chain rule wherever saturation produced one, but **finite**, because
    /// `LowerDwrt` runs after saturation now and extraction has to be able to
    /// keep one and hand it to the legalizer.
    ///
    /// This asserted `usize::MAX / 4` while lowering ran first and a `Dwrt`
    /// could not reach the e-graph at all. A sentinel is not a large number,
    /// it is an unrepresentable one: it makes the DP settle on a finite term
    /// whose recomputed price saturates, and `extract.rs`'s claim/price audit
    /// fires on the difference.
    #[test]
    fn node_op_cost_prices_a_dwrt_node_dearly_but_finitely() {
        let mut egraph = EGraph::new();
        let inner = egraph.add(ENode::Var(0));
        let axis = egraph.add(ENode::constant(0.0));
        let model = CostModel::latency_prior();
        let node = ENode::apply(OpKind::Dwrt, &[inner, axis]);
        let cost = model.node_op_cost(&node);
        assert_eq!(cost, model.cost(OpKind::Dwrt), "priced from the table");
        assert!(cost < usize::MAX / 4, "finite, not a sentinel: {cost}");
        assert!(
            cost > model.cost(OpKind::Sqrt),
            "still dearer than any real op, so the chain rule wins where it exists"
        );
    }

    /// An ordinary op node (not Dwrt, not a leaf) prices straight from the
    /// op-cost table, not from the Dwrt override path.
    #[test]
    fn node_op_cost_prices_an_ordinary_op_node_from_the_cost_table() {
        let mut egraph = EGraph::new();
        let lhs = egraph.add(ENode::constant(1.0));
        let rhs = egraph.add(ENode::constant(2.0));
        let model = CostModel::latency_prior();
        let node = ENode::apply(OpKind::Add, &[lhs, rhs]);
        assert_eq!(model.node_op_cost(&node), model.cost(OpKind::Add));
    }

    /// A fold's price is [`CostModel::fold_cost`]. The extractor's DP reaches
    /// it in two halves — `node_op_cost` is the combiner chain, and the DP adds
    /// the body once per trip. Pinned: with no rewrite rule to choose another
    /// form, `Σ_{j<40} |X − j|` is priced exactly `fold_cost(fold, 40, − + |·|)`.
    #[test]
    fn the_extractor_prices_a_fold_at_fold_cost() {
        use crate::egraph::extract::extract_dag;
        use crate::egraph::{Vocabulary, insert};
        use pixelflow_ir::ExprArena;
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let binder = Binder::from_slot(0).expect("a live binder");
        let fold = Fold::new(Monoid::SUM, binder);
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let j = a.push_var(binder.var());
        let diff = a.push_binary(OpKind::Sub, x, j);
        let body = a.push_unary(OpKind::Abs, diff);
        let root = a.push_reduce(fold, Bound::Lit(0), Bound::Lit(40), body);

        let mut egraph = EGraph::new();
        let class = insert(a.term(root), &mut egraph, Vocabulary::Runtime).expect("a fold inserts");
        let model = CostModel::latency_prior();
        let dag = extract_dag(&egraph, class, &model);
        let cost = dag.total_cost;

        let body_cost = model.cost(OpKind::Sub) + model.cost(OpKind::Abs);
        assert_eq!(cost, model.fold_cost(fold, 40, body_cost));
        assert_eq!(
            model.node_op_cost(&ENode::reduce(fold, Bound::Lit(0), Bound::Lit(40), class)),
            model.fold_cost(fold, 40, 0),
            "the node's own share is the fold with its body free"
        );
    }

    /// A fold whose range is not known is priced at the estimate. The node's
    /// own share is the combiner chain over `DEFAULT_UNKNOWN_TRIPS`, and the
    /// extractor totals `Σ_{j<u} |X − j|` at `fold_cost(fold, 32, − + |·|)`:
    /// the uniform bound costs nothing, and no rule here gives the fold
    /// another form.
    #[test]
    fn a_fold_whose_range_is_not_known_is_priced_at_the_estimate() {
        use crate::egraph::extract::extract_dag;
        use crate::egraph::{Vocabulary, insert};
        use pixelflow_ir::ExprArena;
        use pixelflow_ir::arena::{UniformDecl, UniformIdentity};
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let binder = Binder::from_slot(0).expect("a live binder");
        let fold = Fold::new(Monoid::SUM, binder);
        let decl = UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(40.0),
        };
        let mut a = ExprArena::new();
        let u = a.declare_uniform(decl);
        let bound = a.push_uniform(u);
        let x = a.push_var(0);
        let j = a.push_var(binder.var());
        let diff = a.push_binary(OpKind::Sub, x, j);
        let body = a.push_unary(OpKind::Abs, diff);
        let root = a.push_reduce(fold, Bound::Lit(0), Bound::Value(bound), body);

        let mut egraph = EGraph::new();
        let class = insert(a.term(root), &mut egraph, Vocabulary::Runtime).expect("a fold inserts");
        let model = CostModel::latency_prior();
        let body_cost = model.cost(OpKind::Sub) + model.cost(OpKind::Abs);

        let uniform = egraph.add(ENode::Uniform(decl));
        assert_eq!(
            model.node_op_cost(&ENode::reduce(
                fold,
                Bound::Lit(0),
                Bound::Value(uniform),
                class
            )),
            model.fold_cost(fold, DEFAULT_UNKNOWN_TRIPS, 0),
            "the node's own share is the combiner chain over the estimate"
        );
        let dag = extract_dag(&egraph, class, &model);
        assert_eq!(
            dag.total_cost,
            model.fold_cost(fold, DEFAULT_UNKNOWN_TRIPS, body_cost)
        );
    }

    /// The unknown count is the model's pick, not the fold's: a model that
    /// picks another price moves a value-bounded fold and leaves a known one.
    #[test]
    fn a_model_picks_the_trips_of_a_count_it_does_not_know() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, FoldHeader, Monoid};

        let fold = Fold::new(Monoid::SUM, Binder::from_slot(0).expect("a live binder"));
        let unknown = FoldHeader::new(fold, Bound::Lit(0), Bound::Value(()));
        let known = FoldHeader::new(fold, Bound::Lit(0), Bound::Lit(40));

        let model = CostModel::latency_prior();
        assert_eq!(model.trips(unknown), DEFAULT_UNKNOWN_TRIPS);
        let picked = model.with_unknown_trips(7);
        assert_eq!(picked.trips(unknown), 7);
        assert_eq!(picked.trips(known), 40);
    }

    /// The `CostFunction` trait impl for `CostModel` is a thin delegation
    /// layer; `node_cost` must route to `node_op_cost` rather than return a
    /// constant. The node is an `Add` (cost 4) rather than a leaf (cost 0)
    /// so that a delegation which quietly returned zero is distinguishable
    /// from one that works.
    #[test]
    fn node_cost_trait_method_delegates_to_node_op_cost() {
        let mut egraph = EGraph::new();
        let lhs = egraph.add(ENode::constant(1.0));
        let rhs = egraph.add(ENode::constant(2.0));
        let node = ENode::apply(OpKind::Add, &[lhs, rhs]);

        let model = CostModel::latency_prior();
        assert_eq!(
            CostFunction::node_cost(&model, &node, None),
            model.node_op_cost(&node)
        );
        assert_ne!(CostFunction::node_cost(&model, &node, None), 0);
    }

    /// `CostFunction::cost_by_kind` has a default body (`panic!`) for
    /// implementors that don't provide their own — documented as "not
    /// implemented" rather than silently returning a made-up number.
    /// `CostModel` overrides it (tested above); this exercises the trait's
    /// own default via a minimal second implementor.
    #[test]
    #[should_panic(expected = "not implemented")]
    fn cost_by_kind_default_trait_method_panics_when_not_overridden() {
        struct NoOverride;
        impl CostFunction for NoOverride {
            fn node_cost(&self, _node: &ENode, _parent: Option<OpKind>) -> usize {
                0
            }
        }

        let _ = CostFunction::cost_by_kind(&NoOverride, OpKind::Add, None);
    }

    /// Likewise `cost_by_kind` must route to `cost`, not return a constant.
    #[test]
    fn cost_by_kind_trait_method_delegates_to_cost() {
        let model = CostModel::latency_prior();
        assert_eq!(
            CostFunction::cost_by_kind(&model, OpKind::Log2, None),
            model.cost(OpKind::Log2)
        );
    }

    /// `critical_path_cost` computes the exact max-plus DP over a shared DAG:
    /// shared subexpressions are memoized (not summed across uses), leaves
    /// cost 0, and a balanced tree has strictly lower critical path than an
    /// equal-total-cost serial chain.
    #[test]
    fn critical_path_cost_matches_exact_max_plus_dp_on_shared_dag() {
        use pixelflow_ir::{ExprArena, Lit};

        let costs = CostModel::latency_prior();
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let z = arena.push_var(2);
        let w = arena.push_var(3);
        let c = arena.push_lit(Lit::Real(2.0));

        assert_eq!(costs.critical_path_cost(&arena, x), 0);
        assert_eq!(costs.critical_path_cost(&arena, c), 0);

        // Shared DAG:
        //   s     = sin(x)            -> cp = 70
        //   left  = s + y             -> cp = 4 + max(70, 0) = 74
        //   right = (s * x) + (y * z) -> cp = 4 + max(5 + 70, 5 + 0) = 79
        //   root  = left * right      -> cp = 5 + max(74, 79) = 84
        let s = arena.push_unary(OpKind::Sin, x);
        let left = arena.push_binary(OpKind::Add, s, y);
        let s_mul_x = arena.push_binary(OpKind::Mul, s, x);
        let y_mul_z = arena.push_binary(OpKind::Mul, y, z);
        let right = arena.push_binary(OpKind::Add, s_mul_x, y_mul_z);
        let root = arena.push_binary(OpKind::Mul, left, right);

        let expected = costs.cost(OpKind::Mul)
            + (costs.cost(OpKind::Add) + costs.cost(OpKind::Sin))
                .max(costs.cost(OpKind::Add) + costs.cost(OpKind::Mul) + costs.cost(OpKind::Sin));
        assert_eq!(costs.critical_path_cost(&arena, root), expected);
        assert_eq!(expected, 84);

        // Equal-total-cost associative chains:
        //   serial:   (((x + y) + z) + w) -> total = 12, cp = 12
        //   balanced: ((x + y) + (z + w)) -> total = 12, cp = 8
        let xy = arena.push_binary(OpKind::Add, x, y);
        let zw = arena.push_binary(OpKind::Add, z, w);
        let xyz = arena.push_binary(OpKind::Add, xy, z);
        let serial = arena.push_binary(OpKind::Add, xyz, w);
        let balanced = arena.push_binary(OpKind::Add, xy, zw);

        assert_eq!(costs.critical_path_cost(&arena, serial), 12);
        assert_eq!(costs.critical_path_cost(&arena, balanced), 8);
    }
}
