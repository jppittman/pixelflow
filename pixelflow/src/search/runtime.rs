//! E-graph optimization for runtime-built kernels.
//!
//! Pointwise applications compete against their expansions in the caller
//! graph (see [tiles]). The renderer supplies a single lattice. Alternative
//! tile traversals are an explicit experiment. The unit walk below still
//! handles names too large to open, reductions and symbolic differentiation.
//!
//! `kernel!` already runs full saturation at macro-expansion
//! time: `pixelflow-compiler::optimize` builds an e-graph from the parsed
//! AST, saturates, and extracts before ever touching an
//! [`ExprArena`]. Anything stamped by those macros
//! reaches `crate::codegen::jit_cache` already optimized.
//!
//! `Kernel` values composed directly at runtime — `Kernel::over`, `.at()`,
//! `.select()`, arithmetic — never go through that macro, so their arenas hit
//! `crate::codegen::jit_cache::compile` raw:
//! no CSE, no FMA fusion, no algebraic simplification. [`optimize_runtime`]
//! is the same pipeline applied to an arena directly, for exactly that gap —
//! today's highest-volume instance is the font glyph bake
//! (`pixelflow-graphics`'s `Font::glyph_kernel_scaled`, cached per
//! `(codepoint, size, density)` bucket).
//!
//! `pixelflow-ir` itself must stay free of a `pixelflow-search` dependency
//! (the suckless constraint from
//! docs/language/2026-07-20-kernel-unification.md), so this cannot live inside
//! `jit_cache`. Callers that want optimized runtime kernels — today,
//! `pixelflow-core`'s `Lattice::bake` — call this function before handing the
//! arena to `jit_cache`.
//!
//! # Units: a name is an optimization boundary
//!
//! A kernel named by content (`Kernel::by_ref`, an `ExprData::Ref`) is a
//! **unit**: it is saturated and extracted by itself, held in the term that
//! reads it as an opaque leaf, and linked back in after extraction. That is
//! how a program too big for one e-graph — a font, about 160k classes
//! inserted before any rule fires, over [`HARD_MINTED_LIMIT`] — is optimized
//! a glyph at a time (docs/language/2026-09-25-the-language-is-kernel.md §1.8,
//! §4 O1).
//!
//! [`HARD_MINTED_LIMIT`]: crate::search::egraph::HARD_MINTED_LIMIT
//!
//! ```text
//! P(k, s, t) = emit_t ∘ legalize_t ∘ lower_dwrt ∘ L_s (k)
//! L_s(t)     = link( Ô_s(t),  r ↦ L_s(body r) )        once per key
//! Ô_s(t)     = extract_s ∘ saturate ∘ insert°(t)        insert° holds each unit as a leaf
//! ```
//!
//! **Law U.** `⟦L_s(k)⟧ = ⟦expand_refs(k)⟧`. By induction over the units,
//! which form a DAG (a key names content that existed when it was minted):
//!
//! 1. `Ô_s` is sound for a leaf no rule can open. A unit leaf has no
//!    children and no constant fact, so the one thing a rule reads off it is
//!    its variance — `FactorFold`'s side condition, and the binder
//!    substitution `PeelFold`/`HalveFold` skip a binder-free class by — and
//!    the leaf carries its referent's (`ENode::Ref`). Every conditioned
//!    rewrite is the one it would be with the body inlined.
//! 2. The context cannot change what a unit reads. A unit is **closed**: its
//!    variance names the coordinates and nothing else, which the unit walk
//!    asserts, so no binder of the context reaches into it. Nothing before
//!    the link substitutes a coordinate — a reference under a warp is an
//!    `Apply`, never a unit itself: its composite is named and held as a
//!    leaf when the warp is closed over the coordinates
//!    (`passes::lift_applies`), and linked to the `Apply` over its referent's
//!    one optimized body; any other `Apply` is expanded before the units are
//!    walked. Either way the substitution happens at the link, after the
//!    boundary; saturation substitutes binders only, and the lattice's
//!    folds are built by legalization, after the link. A fold around a unit
//!    picks its binder slot without seeing inside, so after the link an outer
//!    fold and one inside the unit may share a slot; the inner one rebinds
//!    it, and every pass respects that shadowing — it is the shape
//!    `expand_refs` has always produced (pinned for the fold rules by
//!    `a_peel_stops_at_a_fold_that_rebinds_its_slot`; codegen resolves a
//!    binder to its innermost loop). So `⟦C[Ref r]⟧` is `⟦C⟧` applied to
//!    `⟦r⟧` at the same point, and optimizing `r` out of its context is
//!    optimizing `⟦r⟧`.
//! 3. [`link`](crate::ir::passes::link) substitutes equals for equals —
//!    the inductive hypothesis.
//!
//! The equality is of denotations, under the precision contract: bytes differ
//! from inlining wherever the extractions do. **With no reference the
//! sequence of calls is exactly what it was before units existed**, so the
//! bytes are too.
//!
//! What a boundary loses is rewriting across it: constants, algebra and CSE
//! of equal-but-not-identical terms between a unit and its context. A unit
//! is priced 0 in its context, like a uniform (`CostModel::node_op_cost`
//! says what that does not see). Identical subterms still share: the link
//! splices into a hash-consed arena.
//!
//! A reference a `Dwrt` reaches is not a unit: it is linked as written before
//! insertion, so the chain rule runs in the graph as it always has. You
//! cannot differentiate a name, and differentiating a unit's *optimized* body
//! after the link would put a derivative where nothing saturates it.
//!
//! **One saturation per structure.** A unit is saturated through the same
//! structure-keyed cache as any term, so a glyph that recurs — across fonts
//! over fresh uniforms, across zoom levels, across programs — saturates once.
//! Threads that reach a new structure together each saturate it, and one graph
//! is kept.
//! **Units run in parallel**, on scoped workers pulling from one index, and
//! the result does not depend on how many there are: each unit's output is a
//! function of its structure, the optimizer's fingerprint and the shape (the
//! cache already relies on that, and the budget counts applications, never
//! time — docs/archive/plans/2026-09-01-production-budget-determinism.md), results
//! land by index, and the link walks in the term's own order.
//!
//! # Saturation telemetry
//!
//! Build with `--features saturation-telemetry` to have every *saturation*
//! here emit one JSONL record (budget, stop reason, cost, wall clock — see
//! `crate::search::telemetry`). A call that extracts from a structure already
//! saturated records nothing. A unit's saturation is a record of its own, so
//! a program's units can be read off one record each. A term the e-graph
//! declines records why, once per term that declines. Point it at a file
//! with
//! `PIXELFLOW_SATURATION_TELEMETRY=/path/to/log.jsonl cargo run --features saturation-telemetry`,
//! or set it to `-` for stderr. An unset variable disables output.

use crate::ir::Traversal as _;
mod alternatives;
pub mod interactions;
mod precision;
pub use precision::{resolve_frame_precision, resolve_precision};
pub mod temporal;
pub mod tiles;
use crate::ir::bounds;
use crate::ir::OpKind;
use crate::ir::arena::{BufferDecl, ExprArena, ExprId, UniformDecl};
use crate::ir::key::Canonical;
use crate::ir::{ExprData, Kernel, KernelKey, KernelRef, Node, Term, Variance};
use crate::search::egraph::and_or::Frozen;
use crate::search::egraph::decision::SearchModel;
#[cfg(test)]
use crate::search::egraph::insert;
use crate::search::egraph::{
    Declined, FrozenGraph, Optimizer, OptimizerStats, RuleSet, SaturationKey,
};
use std::collections::{BTreeMap, HashMap};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Why the mandatory optimization phase could not produce a program.
///
/// `unit` is the identity of the separately optimized unit that was refused;
/// `None` means the term around the units was refused. Keeping that identity
/// makes a failure in a large linked program actionable without exposing the
/// optimizer's internal job ordering.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OptimizationError {
    /// The e-graph could not admit the term.
    Admission {
        /// The refused unit, or `None` for the outer term.
        unit: Option<KernelKey>,
        /// The construct admission refused.
        reason: Declined,
    },
    /// Symbolic differentiation could not lower the optimized program.
    Derivative(&'static str),
    /// An operation (such as symbolic differentiation) attempted to open an
    /// opaque reference that carries no IR body.
    OpaqueRef(KernelKey),
}

/// Optimize a runtime-built arena via bounded e-graph saturation, through
/// the same [`Optimizer`] entry point — rule set, budget, cost model,
/// extractor — as the `kernel!` macro.
///
/// `Buffer`/`Gather` (bound-memory reads) are representable: they enter the
/// e-graph as opaque structure — no rewrite rule can name them, so their
/// gain is hash-consing CSE (splice-duplicated sampler subtrees collapse to
/// one node) plus ordinary rewriting of the coordinate arithmetic that feeds
/// them. Extraction redeclares each distinct `BufferIdentity` once in the
/// output arena.
///
/// A **reference** is a unit (see the module docs): its body is optimized by
/// itself and linked in after extraction, so the arena handed back holds no
/// `Ref`. A unit, or the term around it, that the e-graph declines makes the whole
/// optimization fail, naming that unit when there is one.
///
/// Returns an [`OptimizationError::Admission`] when the
/// subgraph reachable from `root` contains a construct the e-graph doesn't
/// model:
///
/// - `RawGather` — produced by lowering, after the e-graph's place in the
///   pipeline; reaching one here means the arena is already lowered.
/// - `Tuple` — no vocabulary admits an op of no fixed arity
///   (`Declined::Op`).
/// - An admitted op applied to other than its arity's worth of operands,
///   which `push_nary` permits — a node holds exactly that many inline
///   (`Declined::Arity`).
/// - `Param` — an unbound scalar slot, a leaf with no value
///   (`Declined::Param`).
/// - A `Shl`/`Shr`/`Sar` whose count is not a `Const` holding a
///   [`ShiftCount`](crate::ir::ShiftCount) (`Declined::ShiftCount`). The
///   count is a parameter of the shift's node, so the graph cannot hold
///   anything else; the emitter refuses the term as written.
/// - A `Dwrt` whose axis is not a `Const` naming a coordinate
///   (`Declined::DerivativeAxis`). The axis is a parameter of the
///   derivative's node, for the same reason.
/// - A term whose inserted e-class count already exceeds the saturation
///   run's class cap (`Declined::OverCap`), so no rewrite could fire.
///
/// `Reduce` itself *is* modelled (`ENode::Reduce`) — the graph reasons about
/// the monoidal form directly (`egraph::fold_rules`: peeling, halving), and
/// whether the surviving extraction keeps the fold or the extractor's DP
/// unrolled it is a cost/tie-break question for extraction, not something
/// this function decides (stage 2c,
/// docs/codegen/2026-09-10-a-surviving-reduce-is-a-loop.md).
///
/// `Uniform` leaves are representable like `Buffer`: opaque to every rule,
/// hash-consed by identity, redeclared by extraction. Nothing folds one.
///
/// The decline is reported instead of compiling the source term, and is memoized by
/// structure like a successful result.
///
/// # One saturation per structure, one extraction per lattice
///
/// Saturation does not depend on `shape`: the rules, the budget (a function
/// of the input's size) and the graph they produce are the same at every
/// extent. Extraction does — [`Optimizer::for_lattice`] prices a node by how
/// many times the loop nest evaluates it, so the term that is cheapest at
/// one extent need not be at another. So the cache here holds the
/// **saturated e-graph**, keyed on the structure of the reachable subgraph,
/// and extracts from it for every `shape` asked. A second band height, a
/// resized frame, a glyph at another tile: an extraction (milliseconds),
/// not a saturation (seconds).
///
/// Keyed on structure, never on identity. Two compositions of one shape —
/// every glyph of a bucket, every frame of a resized terminal — differ only
/// in which buffers and uniforms their leaves name, and nothing in the
/// e-graph reads a name: `Buffer` and `Uniform` are opaque to every rule, so
/// the saturated graphs are isomorphic and the extraction is the same term
/// with other names in its leaves. The names come from the caller: the
/// extracted arena is relinked into canonical slot order by the names the
/// graph carries, this caller's declarations take those slots
/// ([`ExprArena::with_tables`]), and the result is relinked into the order
/// this caller declared — slot order is ABI. That identity was the reason
/// buffer- and uniform-bearing arenas used to bypass the cache entirely (a
/// key on identity never hits twice and never evicts), which for every
/// kernel that binds a table — a glyph, the cell grid — was no optimizer
/// cache at all.
///
/// A unit leaf is the one leaf the key holds by value
/// (`crate::ir::key`'s `Ref` encoding digests its referent's whole
/// identity), so a term *around* units shares a saturation only with a term
/// around the same units. The units themselves are keyed like any term.
///
/// # Saturation telemetry
///
/// With `--features saturation-telemetry`, one record per *saturation* —
/// a cache hit extracts and records nothing, since nothing was saturated.
///
/// # Reading the term
///
/// The term is read where it is: a kernel's `term()` or an open arena's
/// `term(id)` (docs/compiler/2026-12-14-one-term-two-phases.md §2). A term
/// that names no kernel is read in place and copied nowhere; one that does
/// has its linked outer arena built as the unit walk always built it.
pub fn optimize_runtime(
    term: Term<'_>,
    shape: bounds::Axes,
) -> Result<Arc<(ExprArena, ExprId)>, OptimizationError> {
    optimize_runtime_with_search(term, shape, SearchModel::production())
}

/// Run the ordinary optimizer with explicit prices for call boundaries.
/// Every nested extraction in this job uses the same matrix. The resulting
/// set of alternatives participates in the saturation cache key.
///
/// # Errors
/// Same admission and differentiation refusals as [`optimize_runtime`].
pub fn optimize_runtime_with_model(
    term: Term<'_>,
    shape: bounds::Axes,
    model: tiles::cache_cost::DecisionMatrix,
) -> Result<Arc<(ExprArena, ExprId)>, OptimizationError> {
    optimize_runtime_with_search(
        term,
        shape,
        &SearchModel {
            calls: model,
            ..SearchModel::default()
        },
    )
}

/// Optimize the outer term and all separately priced children with the
/// supplied exploration, extraction and call policies.
///
/// # Errors
/// Propagates admission and differentiation errors.
pub fn optimize_runtime_with_search(
    term: Term<'_>,
    shape: bounds::Axes,
    model: &SearchModel,
) -> Result<Arc<(ExprArena, ExprId)>, OptimizationError> {
    RowPricing {
        lanes: NonZeroU32::MIN,
        model,
    }
    .optimize(term, shape)
}

/// Target prices and width used to value a row of ordinary words.
#[derive(Clone, Copy)]
pub struct RowPricing<'a> {
    /// Number of 32-bit SIMD lanes.
    pub lanes: NonZeroU32,
    /// Search, extraction, and storage policy for the target.
    pub model: &'a SearchModel,
}

impl RowPricing<'_> {
    /// Extract one complete consumer at this target's vector width.
    ///
    /// # Errors
    /// Propagates admission and differentiation failures for each candidate.
    pub fn optimize(
        self,
        term: Term<'_>,
        shape: bounds::Axes,
    ) -> Result<Arc<(ExprArena, ExprId)>, OptimizationError> {
        RowSearch::new(term, shape)
            .with_search(self.model)
            .extract_for_target(RowTarget {
                lanes: self.lanes,
                product: false,
            })
            .map(|p| p.term)
    }
}

/// Legal row mechanisms on this target for the requested shape.
#[derive(Clone, Copy)]
pub struct RowTarget {
    /// Number of 32-bit SIMD lanes, including on targets without product folds.
    pub lanes: NonZeroU32,
    /// Whether the backend can issue product folds at this width and shape.
    pub product: bool,
}

// Only this module can attach a cached canonical form to a term. Every
// client, including the tile and product searches, passes the two together.
mod bound {
    use super::{Canonical, Kernel, Term};
    use std::borrow::Cow;

    #[derive(Clone, Copy)]
    pub(super) struct BoundTerm<'a> {
        term: Term<'a>,
        cached: Option<&'a Canonical>,
    }

    impl<'a> BoundTerm<'a> {
        pub(super) fn new(term: Term<'a>) -> Self {
            Self { term, cached: None }
        }

        pub(super) fn from_kernel(kernel: &'a Kernel) -> Self {
            let term = kernel.term();
            let cached = (!term.node().names_a_kernel()).then(|| &kernel.link_signature().expanded);
            Self { term, cached }
        }

        pub(super) fn term(self) -> Term<'a> {
            self.term
        }

        pub(super) fn prepare(self) -> Prepared<'a> {
            let key = match self.cached {
                Some(key) => Cow::Borrowed(key),
                None => Cow::Owned(self.term.canonical()),
            };
            Prepared {
                term: self.term,
                key,
            }
        }
    }

    /// A job retains this association across every shape it prices.
    pub(super) struct Prepared<'a> {
        term: Term<'a>,
        key: Cow<'a, Canonical>,
    }

    impl<'a> Prepared<'a> {
        pub(super) fn new(term: Term<'a>) -> Self {
            BoundTerm::new(term).prepare()
        }

        pub(super) fn term(&self) -> Term<'a> {
            self.term
        }

        pub(super) fn canonical(&self) -> &Canonical {
            &self.key
        }
    }
}
use bound::{BoundTerm, Prepared};

struct Callees<'a> {
    model: &'a SearchModel,
    oracle: Option<&'a dyn tiles::invocation::LinkOracle>,
}

impl Default for Callees<'_> {
    fn default() -> Self {
        Self::new(SearchModel::production())
    }
}

impl<'a> Callees<'a> {
    fn new(model: &'a SearchModel) -> Self {
        Self {
            model,

            oracle: None,
        }
    }

    fn with_oracle(mut self, oracle: Option<&'a dyn tiles::invocation::LinkOracle>) -> Self {
        self.oracle = oracle;
        self
    }

    fn optimize(
        &mut self,
        term: Term<'_>,
        shape: bounds::Axes,
    ) -> Result<(ExprArena, ExprId), OptimizationError> {
        self.optimize_bound(BoundTerm::new(term), shape)
    }

    fn optimize_bound(
        &mut self,
        input: BoundTerm<'_>,
        shape: bounds::Axes,
    ) -> Result<(ExprArena, ExprId), OptimizationError> {
        let term = input.term();
        check_no_differentiated_opaque(term, self.oracle)?;
        // A bare identity alias is the complete program. There is no caller
        // operation to move across its boundary. Optimize its definition once —
        // unless the oracle marks it opaque (no IR body), in which case keep
        // the `Ref` intact rather than opening it.
        if let ExprData::Ref(k) = term.node().get() {
            if k.body().is_none()
                || self
                    .oracle
                    .and_then(|o| o.contract(k.key()))
                    .is_some_and(|c| !c.inlineable)
            {
                let mut arena = ExprArena::new();
                let root = arena.push_ref(k.clone());
                return Ok((arena, root));
            }
            if let Some(body) = self.oracle.and_then(|o| o.selected(k.key())) {
                let mut arena = ExprArena::new();
                let root = arena.splice_term(body.term());
                return Ok((arena, root));
            }
            // Recursing into another term drops any cached canonical form from
            // the outer input.
            return self
                .optimize(k.kernel().term(), shape)
                .map_err(|error| match error {
                    OptimizationError::Admission { unit: None, reason } => {
                        OptimizationError::Admission {
                            unit: Some(k.key()),
                            reason,
                        }
                    }
                    other => other,
                });
        }
        if let Some(result) = tiles::frame(term, shape, self) {
            return result;
        }
        Program::of_bound_with_oracle(input, self.oracle)?.optimize(
            Run::new(shape, saturated_for)
                .with_search(self.model)
                .with_oracle(self.oracle),
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DwrtScope {
    Outside,
    Under,
}

fn residual(term: Term<'_>) -> Result<Kernel, OptimizationError> {
    let mut arena = ExprArena::new();
    let root = arena.splice_term(term);
    let value = crate::ir::passes::lower_dwrt(&mut arena, root)
        .map_err(OptimizationError::Derivative)?;
    Ok(Kernel::from_parts(arena, value))
}

/// Reject any `Dwrt` whose operand reaches an opaque reference (`!inlineable`)
/// according to `oracle`, returning [`OptimizationError::OpaqueRef`] instead
/// of panicking or attempting to differentiate an absent IR body.
pub(crate) fn check_no_differentiated_opaque(
    term: Term<'_>,
    oracle: Option<&dyn tiles::invocation::LinkOracle>,
) -> Result<(), OptimizationError> {
    let Some(oracle) = oracle else {
        return Ok(());
    };
    if !term.node().names_a_kernel() {
        return Ok(());
    }
    OpaqueDwrtCheck {
        oracle,
        checked: std::collections::BTreeSet::new(),
    }
    .visit(term, DwrtScope::Outside)
}

struct OpaqueDwrtCheck<'a> {
    oracle: &'a dyn tiles::invocation::LinkOracle,
    checked: std::collections::BTreeSet<(KernelKey, DwrtScope)>,
}

impl OpaqueDwrtCheck<'_> {
    fn visit(&mut self, term: Term<'_>, initial_scope: DwrtScope) -> Result<(), OptimizationError> {
        let root = term.node();
        let mut outside = root.dag().side_table(false);
        let mut inside = root.dag().side_table(false);
        let mut stack = vec![(root, initial_scope)];
        while let Some((n, scope)) = stack.pop() {
            let seen = match scope {
                DwrtScope::Under => &mut inside,
                DwrtScope::Outside => &mut outside,
            };
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            match n.get() {
                ExprData::Ref(r) | ExprData::Apply(r) => {
                    let is_opaque = r.body().is_none()
                        || self.oracle.contract(r.key()).is_some_and(|c| !c.inlineable);
                    if scope == DwrtScope::Under && is_opaque {
                        return Err(OptimizationError::OpaqueRef(r.key()));
                    }
                    if !is_opaque && self.checked.insert((r.key(), scope)) {
                        self.visit(r.kernel().term(), scope)?;
                    }
                    // Check warp argument expressions under the same scope.
                    stack.extend(n.children().map(|c| (c, scope)));
                }
                ExprData::Op(OpKind::Dwrt) if n.child_count() == 2 => {
                    let mut children = n.children();
                    let operand = children.next().expect("a Dwrt has an operand");
                    let axis = children.next().expect("a Dwrt has an axis");
                    stack.push((operand, DwrtScope::Under));
                    stack.push((axis, scope));
                }
                _ => stack.extend(n.children().map(|c| (c, scope))),
            }
        }
        Ok(())
    }
}

pub use crate::search::egraph::traversal::ProductFold;

/// A scalar expression and the optional product derived for its traversal.
pub struct ColumnProgram {
    /// Expression in the caller's argument order.
    pub term: Arc<(ExprArena, ExprId)>,
    /// Static reduction carried across a group of adjacent vectors.
    pub product: Option<ProductFold>,
}

/// The selected row program together with the work its direct schedule
/// will issue. Keep the price with its shape until placement is decided.
pub struct RowSelection<L> {
    program: ColumnProgram,
    layout: Option<L>,
    shape: bounds::Axes,
    lanes: NonZeroU32,
    settled: Option<u128>,
}

/// The first sample and extent of a bound lattice.
#[derive(Clone, Copy, Debug)]
pub struct SamplingGrid {
    /// Number of samples along each axis.
    pub shape: bounds::Axes,
    /// Cartesian coordinates of the first sample.
    pub origin: [f32; 2],
}

impl RowPricing<'_> {
    /// Reprice the closed expression selected by the frame placement pass.
    /// No row layout has been scheduled at this point.
    #[must_use]
    pub fn placed_key(
        self,
        field: &crate::ir::Kernel,
        SamplingGrid { shape, origin }: SamplingGrid,
    ) -> Option<crate::search::representation::JointKey> {
        if !field.buffers().is_empty() || !field.uniforms().is_empty() {
            return None;
        }
        let key = crate::search::representation::JointKey::prove(field.term(), shape, origin)?;
        tiles::JointWork {
            kernel: field,
            lanes: self.lanes,
            settled: None,
        }
        .choose(key, self.model)
    }
}

impl tiles::JointWork<'_> {
    fn choose(
        self,
        key: crate::search::representation::JointKey,
        model: &SearchModel,
    ) -> Option<crate::search::representation::JointKey> {
        let (direct, materialized) = tiles::joint_price(self, &key, model);
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "PIXEL_STRIP {:?} {} {} {direct} {materialized} {}",
                key.shape().extent(),
                key.step(),
                key.keys(),
                materialized < direct
            );
        }
        (materialized < direct).then_some(key)
    }
}

impl<L> RowSelection<L> {
    /// Offer a closed grid traversal if one shared key suffices for the
    /// whole selected expression. The shape and the bound origin scope
    /// this proof. A tie preserves the original layout.
    #[must_use]
    pub fn joint_key(
        &self,
        origin: [f32; 2],
        model: &SearchModel,
    ) -> Option<crate::search::representation::JointKey> {
        if self.program.product.is_some() {
            return None;
        }
        let (arena, root) = self.program.term.as_ref();
        let term = arena.term(*root);
        if !term.env().buffers.is_empty() || !term.env().uniforms.is_empty() {
            return None;
        }
        let key = crate::search::representation::JointKey::prove(term, self.shape, origin)?;
        let field = crate::ir::Kernel::from_parts(arena.clone(), *root);
        let work = tiles::JointWork {
            kernel: &field,
            lanes: self.lanes,
            settled: self.settled,
        };
        work.choose(key, model)
    }

    /// Consume the selection for emission on its original grid.
    #[must_use]
    pub fn into_parts(self) -> (ColumnProgram, Option<L>) {
        (self.program, self.layout)
    }
}

/// One legal mixed-width schedule of a settled consumer. Both matrices
/// count the same complete groups. Partial vectors retain their original price.
pub struct LaneLayout<L> {
    /// Number of narrow elements per register.
    pub lanes: NonZeroU32,
    /// Number of complete groups along each axis.
    pub groups: bounds::Axes,
    /// Original work displaced by the mixed-width schedule.
    pub removed: crate::ir::operations::OperationMatrix,
    /// Work including all conversions and widening instructions.
    pub issued: crate::ir::operations::OperationMatrix,
    /// Counts of physical layout conversions at their scheduled frequencies.
    pub routing: crate::search::egraph::decision::routing::Inputs,
    /// Exact lowering to use if selected.
    pub layout: L,
}

/// Extract one expression and price column products on the same frozen graph.
/// A backend requests this only when it supports product accumulators.
///
/// # Errors
/// Reports the same admission and derivative errors as [`optimize_runtime`].
pub fn optimize_columns(
    term: Term<'_>,
    shape: bounds::Axes,
    lanes: NonZeroU32,
) -> Result<ColumnProgram, OptimizationError> {
    RowSearch::new(term, shape).extract(Some(lanes))
}

/// Optimize one row expression at one shape across the machine tiers in
/// a single build. Ordinary extraction depends only on the traversal.
/// Product reductions also depend on the requested vector width.
pub struct RowSearch<'a> {
    input: BoundTerm<'a>,
    model: &'a SearchModel,
    oracle: Option<&'a dyn tiles::invocation::LinkOracle>,
    shape: bounds::Axes,
    ordinary: Option<Arc<(ExprArena, ExprId)>>,
}

impl<'a> RowSearch<'a> {
    /// Keep the result local to this exact expression and its captures.
    #[must_use]
    pub fn new(term: Term<'a>, shape: bounds::Axes) -> Self {
        Self {
            input: BoundTerm::new(term),
            shape,
            model: SearchModel::production(),
            oracle: None,
            ordinary: None,
        }
    }

    /// Search a finished [`Kernel`], deriving both the term and its cached
    /// canonical form from the same IR value when the kernel is flat.
    #[must_use]
    pub fn for_kernel(kernel: &'a Kernel, shape: bounds::Axes) -> Self {
        Self {
            input: BoundTerm::from_kernel(kernel),
            shape,
            model: SearchModel::production(),
            oracle: None,
            ordinary: None,
        }
    }

    /// Supply a [`LinkOracle`](tiles::invocation::LinkOracle) providing ABI
    /// contracts and call protocols for linked kernel references.
    #[must_use]
    pub fn with_oracle(mut self, oracle: &'a dyn tiles::invocation::LinkOracle) -> Self {
        self.oracle = Some(oracle);
        self.ordinary = None;
        self
    }

    /// Replace the active [`LinkOracle`](tiles::invocation::LinkOracle),
    /// invalidating any cached local extraction.
    pub fn bind_oracle(&mut self, oracle: Option<&'a dyn tiles::invocation::LinkOracle>) {
        let same = match (self.oracle, oracle) {
            (None, None) => true,
            (Some(a), Some(b)) => core::ptr::addr_eq(a, b),
            _ => false,
        };
        if !same {
            self.oracle = oracle;
            self.ordinary = None;
        }
    }

    /// Keep a fixed-policy extraction only while the model is unchanged.
    /// A scheduler can change its priorities even with the same model.
    pub fn bind_model(&mut self, model: &'a SearchModel) {
        if !core::ptr::eq(self.model, model) {
            self.model = model;
            self.ordinary = None;
        }
    }

    /// Reprice this row, invalidating an earlier local extraction.
    #[must_use]
    pub fn with_search(mut self, model: &'a SearchModel) -> Self {
        self.model = model;
        self.ordinary = None;
        self
    }

    /// Whether the original caller contains a named application or reference.
    #[must_use]
    pub fn row_kind(&self) -> interactions::RowKind {
        if self.input.term().node().names_a_kernel() {
            interactions::RowKind::Named
        } else {
            interactions::RowKind::Anonymous
        }
    }

    /// Once the lattice map is fixed, discover dependencies on the actual
    /// partials. Precision alternatives own their individual residuals.
    pub fn executable_residual(
        &self,
        oracle: &dyn tiles::invocation::LinkOracle,
    ) -> Result<Option<Kernel>, OptimizationError> {
        let term = self.term();
        if !term.node().names_a_kernel() || term.has_precision() || !term.has_dwrt() {
            return Ok(None);
        }
        check_no_differentiated_opaque(term, Some(oracle))?;
        residual(term).map(Some)
    }

    /// Entry whose direct dependencies the linker must price.
    pub fn term(&self) -> Term<'a> {
        self.input.term()
    }

    /// Borrow this row with the definitions selected for this schedule.
    pub fn scoped<'s>(&'s self, oracle: &'s dyn tiles::invocation::LinkOracle) -> RowSearch<'s> {
        RowSearch {
            input: self.input,
            shape: self.shape,
            model: self.model,
            oracle: Some(oracle),
            ordinary: None,
        }
    }

    /// The shape used for extraction and emission.
    #[must_use]
    pub fn shape(&self) -> bounds::Axes {
        self.shape
    }

    /// Policy used by both extraction and target legalization.
    #[must_use]
    pub fn model(&self) -> &'a SearchModel {
        self.model
    }

    /// A target can issue vectors even if it does not support product reductions.
    /// AOT tiers may share ordinary work, but never an unpriced precision choice.
    ///
    /// # Errors
    /// Propagates errors from ordinary and precision extraction.
    pub fn extract_for_target(
        &mut self,
        target: RowTarget,
    ) -> Result<ColumnProgram, OptimizationError> {
        self.extract_layouts(target, |_, _| {
            Ok::<_, OptimizationError>(Vec::<LaneLayout<()>>::new())
        })
        .map(|v| v.0)
    }

    /// Price each target-supplied layout on the very same settled expression.
    /// Ordinary word layout comes first so exact ties preserve it.
    ///
    /// # Errors
    /// Propagates both extraction errors and layout legalization failures.
    pub fn extract_layouts<L, E: From<OptimizationError>>(
        &mut self,
        target: RowTarget,
        layouts: impl FnMut(&ColumnProgram, &SearchModel) -> Result<Vec<LaneLayout<L>>, E>,
    ) -> Result<(ColumnProgram, Option<L>), E> {
        self.select_rows(target, layouts)
            .map(RowSelection::into_parts)
    }

    /// Select the same row layouts and retain the direct schedule price
    /// for a subsequent comparison on a bound grid.
    ///
    /// # Errors
    /// Propagates extraction and target legalization failures.
    pub fn select_rows<L, E: From<OptimizationError>>(
        &mut self,
        target: RowTarget,
        layouts: impl FnMut(&ColumnProgram, &SearchModel) -> Result<Vec<LaneLayout<L>>, E>,
    ) -> Result<RowSelection<L>, E> {
        if self.input.term().has_precision() {
            return self.extract_precision(target, layouts);
        }
        Ok(RowSelection {
            program: self.extract_ordinary(target)?,
            layout: None,
            shape: self.shape,
            lanes: target.lanes,
            settled: None,
        })
    }

    /// Request product reductions only on tiers that support them.
    ///
    /// # Errors
    /// Propagates admission and differentiation errors.
    pub fn extract(
        &mut self,
        lanes: Option<NonZeroU32>,
    ) -> Result<ColumnProgram, OptimizationError> {
        self.extract_for_target(RowTarget {
            lanes: lanes.unwrap_or(NonZeroU32::MIN),
            product: lanes.is_some(),
        })
    }

    fn extract_ordinary(&mut self, target: RowTarget) -> Result<ColumnProgram, OptimizationError> {
        let model = self.model;
        let lanes = target.lanes;
        if target.product
            && let Some(trips) = product_trips(self.input.term())
        {
            let [width, height] = self.shape.extent();
            if model.search_columns(crate::search::egraph::decision::columns::Inputs {
                fixed: 1,
                width: width.into(),
                height: height.into(),
                lanes: lanes.get().into(),
                trips: trips.into(),
                ready: self.ordinary.is_some().into(),
            }) {
                return products(self.input, self.shape, lanes, model);
            }
        }
        let term = match &self.ordinary {
            Some(term) => Arc::clone(term),
            None => {
                let term = Arc::new(
                    Callees::new(model)
                        .with_oracle(self.oracle)
                        .optimize_bound(self.input, self.shape)?,
                );
                // Model changes clear this slot. A callback has no stable
                // identity, so it must never populate the slot or mark it ready.
                if self.model.reusable() {
                    self.ordinary = Some(Arc::clone(&term));
                }
                term
            }
        };
        Ok(ColumnProgram {
            term,
            product: None,
        })
    }
}

fn product_trips(term: Term<'_>) -> Option<u64> {
    let mut folds = term.node().descendants().filter_map(|n| match *n.get() {
        ExprData::Fold(header) => Some(header),
        _ => None,
    });
    // Keep the usual linker and tile search for named units, derivatives,
    // pointwise programs and folds needing a dynamic or nested domain.
    let trips = folds.next()?.known_range()?.len();
    (folds.next().is_none()
        && !term.node().names_a_kernel()
        && !term
            .node()
            .descendants()
            .any(|n| matches!(*n.get(), ExprData::Op(OpKind::Dwrt))))
    .then_some(trips)
}

fn products(
    input: BoundTerm<'_>,
    shape: bounds::Axes,
    lanes: NonZeroU32,
    model: &SearchModel,
) -> Result<ColumnProgram, OptimizationError> {
    let job = Job {
        input: input.prepare(),
        leaves: &BTreeMap::new(),
        alternatives: &[],
    };
    let mut optimizer = runtime_optimizer(shape)
        .model(model)
        .rules(RuleSet::products());
    let obtained = saturated_for(&job, &mut optimizer)
        .map_err(|reason| OptimizationError::Admission { unit: None, reason })?;
    let saturated = &obtained.saturated;
    let problem = saturated.frozen.problem();
    let mut selected = optimizer.extract_over(problem, saturated.stats.clone());
    let product = saturated
        .walk
        .as_ref()
        .and_then(|walk| walk.choose(problem, &mut selected, &optimizer, lanes.get()));
    let (arena, root) = job.materialize(&obtained, selected);
    let linked =
        crate::ir::passes::lower_dwrt_owned(&arena, root).map_err(OptimizationError::Derivative)?;
    Ok(ColumnProgram {
        term: Arc::new(linked),
        product,
    })
}

/// [`optimize_runtime`] with the cache bypassed: a fresh saturation
/// whatever this process has seen, for a measurement that must not report a
/// cached answer as its own.
#[cfg(test)]
fn optimize_runtime_uncached(
    arena: &ExprArena,
    root: ExprId,
    shape: bounds::Axes,
) -> Result<(ExprArena, ExprId), OptimizationError> {
    Program::of(arena.term(root)).optimize(Run::new(shape, saturate_fresh))
}

// ──────────────────────────────── the unit walk ──────────────────────────────

/// A term and every unit it reads: the input to `L_s` (module docs).
///
/// Built by one walk over the store, which is the only place a unit's body
/// and so its variance can be found; everything after it — saturation,
/// extraction, the link — reads this and never the store.
struct Program<'a> {
    /// The term around the units, with every reference a `Dwrt` reaches
    /// already linked as written. Borrowed when there was nothing to link.
    outer: Held<'a>,
    /// Every unit reachable from the term, through units too, by key.
    units: BTreeMap<KernelKey, Unit>,
    /// The units that are an `Apply` held as a leaf: each stands, after
    /// extraction, for the `Apply` over its referent's one optimized body
    /// (`passes::lift_applies`), by the leaf's key. They are in `units` for
    /// their variance and name, and are not optimized themselves.
    applied: BTreeMap<KernelKey, (ExprArena, ExprId)>,
    /// External symbols and definitions already selected by the linker
    /// stay leaves in this job. Neither needs a second unit walk.
    opaque: std::collections::BTreeSet<KernelKey>,
}

/// A term the unit walk reads, and whose it is: the caller's, a kernel's own,
/// or an open arena a pass built because it had to change the term.
enum Held<'a> {
    /// The caller's term, read in place, with any cached canonical form derived
    /// from the same IR value.
    Borrowed(BoundTerm<'a>),
    /// A referent the store resolved, read through its own layout.
    Kernel(Kernel),
    /// What `with_differentiated_refs_linked` made of a term it changed.
    Owned(ExprArena, ExprId),
    /// Opaque unit with no IR body to optimize or inline.
    Opaque,
}

impl Held<'_> {
    fn term(&self) -> Term<'_> {
        match self {
            Held::Borrowed(bound) => bound.term(),
            Held::Kernel(kernel) => kernel.term(),
            Held::Owned(arena, root) => arena.term(*root),
            Held::Opaque => panic!("cannot inspect IR body of an opaque unit"),
        }
    }

    fn input(&self) -> BoundTerm<'_> {
        match self {
            Held::Borrowed(bound) => *bound,
            _ => BoundTerm::new(self.term()),
        }
    }
}

/// One unit: its owning reference, its body (itself with the references a
/// `Dwrt` reaches linked), and the variance its leaf carries.
struct Unit {
    referent: KernelRef,
    body: Held<'static>,
    variance: Variance,
}

impl<'a> Program<'a> {
    #[cfg(test)]
    fn of(term: Term<'a>) -> Self {
        Self::of_bound_with_oracle(BoundTerm::new(term), None)
            .expect("unit walk without oracle cannot hit OpaqueRef")
    }

    fn of_bound_with_oracle(
        input: BoundTerm<'a>,
        oracle: Option<&dyn tiles::invocation::LinkOracle>,
    ) -> Result<Self, OptimizationError> {
        let term = input.term();
        check_no_differentiated_opaque(term, oracle)?;
        let mut units = BTreeMap::new();
        let mut applied = BTreeMap::new();
        let mut opaque = std::collections::BTreeSet::new();
        if !term.node().names_a_kernel() {
            return Ok(Self {
                outer: Held::Borrowed(input),
                units,
                applied,
                opaque,
            });
        }
        let outer = match with_differentiated_refs_linked(term, &mut applied, oracle) {
            Some((arena, root)) => Held::Owned(arena, root),
            None => Held::Borrowed(BoundTerm::new(term)),
        };
        let mut pending = refs_reachable(outer.term());
        while let Some(referent) = pending.pop() {
            let key = referent.key();
            if units.contains_key(&key) {
                continue;
            }
            let contract = oracle.and_then(|o| o.contract(key));
            if referent.body().is_none()
                || contract.as_ref().is_some_and(|c| !c.inlineable)
                || oracle.and_then(|o| o.selected(key)).is_some()
            {
                let variance = contract.map_or_else(|| referent.variance(), |c| c.variance);
                assert!(
                    variance.without(Variance::COORDS).is_const(),
                    "optimize_runtime: opaque unit {key:?} varies as {variance:?}"
                );
                opaque.insert(key);
                units.insert(
                    key,
                    Unit {
                        referent,
                        body: Held::Opaque,
                        variance,
                    },
                );
                continue;
            }
            let kernel = referent.kernel().clone();
            let linked = with_differentiated_refs_linked(kernel.term(), &mut applied, oracle);
            let body = match linked {
                Some((arena, root)) => Held::Owned(arena, root),
                None => Held::Kernel(kernel),
            };
            let body_node = body.term().node();
            let variance = body_node.variance();
            assert!(
                variance.without(Variance::COORDS).is_const(),
                "optimize_runtime: the unit {key:?} varies as {variance:?}. A unit \
                 is optimized out of its context, which is sound only for a term closed \
                 over the coordinates: no rewrite outside it can substitute a binder \
                 inside it"
            );
            if let Some(index) = body_node.free_index() {
                panic!(
                    "optimize_runtime: the unit {key:?} reads Var({index}), an index \
                     no fold inside it binds — a fold index that escaped its builder. A unit \
                     is optimized out of its context, which is sound only for a closed \
                     term: no rewrite outside it can substitute an index inside it"
                );
            }
            pending.extend(refs_reachable(body.term()));
            if let Some((apply, apply_root)) = applied.get(&key) {
                // The composite is only this leaf's name and variance; what
                // it links to is the referent, optimized once, so the
                // referent is a unit too.
                pending.extend(refs_reachable(apply.term(*apply_root)));
            }
            units.insert(
                key,
                Unit {
                    referent,
                    body,
                    variance,
                },
            );
        }
        Ok(Self {
            outer,
            units,
            applied,
            opaque,
        })
    }

    /// `L_s`: every unit and the term around them optimized by itself, then
    /// linked into one program, then `lower_dwrt` once over all of it.
    ///
    /// With no unit this is the sequence of calls the runtime tier has always
    /// made, so a term without a reference is optimized exactly as before:
    /// an error when the e-graph declines it.
    fn optimize(&self, run: Run<'_>) -> Result<(ExprArena, ExprId), OptimizationError> {
        let leaves: BTreeMap<KernelKey, (KernelRef, Variance)> = self
            .units
            .iter()
            .map(|(k, u)| (*k, (u.referent.clone(), u.variance)))
            .collect();
        let outer = Job {
            input: self.outer.input().prepare(),
            alternatives: &[],
            leaves: &leaves,
        };
        if self.units.is_empty() {
            let (optimized, optimized_root) = outer.optimize(run, None)?;
            return crate::ir::passes::lower_dwrt_owned(&optimized, optimized_root)
                .map_err(OptimizationError::Derivative);
        }

        // The term around the units first, then each inlineable unit, in key order:
        // the order results land in, whatever order the workers finish in.
        let optimized_units: Vec<(&KernelKey, &Unit)> = self
            .units
            .iter()
            .filter(|(key, _)| !self.applied.contains_key(key) && !self.opaque.contains(key))
            .collect();
        let jobs: Vec<Job<'_>> = core::iter::once(outer)
            .chain(optimized_units.iter().map(|(_, u)| Job {
                input: u.body.input().prepare(),
                alternatives: &[],
                leaves: &leaves,
            }))
            .collect();
        let mut optimized = run
            .each(&jobs)
            .into_iter()
            .zip(&jobs)
            .map(|(done, _job)| done)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter();
        let (mut program, program_root) = optimized
            .next()
            .expect("the term around the units is the first job");
        let mut bodies: BTreeMap<KernelKey, (ExprArena, ExprId)> = optimized_units
            .iter()
            .map(|(key, _)| **key)
            .zip(optimized)
            .collect();
        // A held `Apply` links to the `Apply` itself, which `link` resolves
        // over the referent's one optimized body.
        bodies.extend(
            self.applied
                .iter()
                .map(|(leaf, (apply, root))| (*leaf, (apply.clone(), *root))),
        );

        let linked_root = crate::ir::passes::link(&mut program, program_root, &bodies);
        // `lower_dwrt` last, over the linked program, and that is the whole
        // point: legalization is the *fallback*, taking whatever illegal
        // shape survived saturation — a `Dwrt` the chain rule did not reach
        // — and making it emittable. It owns nothing the graph does not also
        // know, so running it first only takes choices away.
        crate::ir::passes::lower_dwrt_owned(&program, linked_root)
            .map_err(OptimizationError::Derivative)
    }
}

/// The owning references `term` reaches, each as often as it is found.
fn refs_reachable(term: Term<'_>) -> Vec<KernelRef> {
    term.node()
        .descendants()
        .filter_map(|n| match n.get() {
            ExprData::Ref(referent) | ExprData::Apply(referent) => Some(referent.clone()),
            _ => None,
        })
        .collect()
}

/// `term` with every reference a `Dwrt` reaches linked as written: a reference
/// under a derivative is not a unit (module docs). The open arena that holds
/// the result, or `None` when there was nothing to hold, link or expand and
/// the term stands as it is.
fn with_differentiated_refs_linked(
    term: Term<'_>,
    applied: &mut BTreeMap<KernelKey, (ExprArena, ExprId)>,
    oracle: Option<&dyn tiles::invocation::LinkOracle>,
) -> Option<(ExprArena, ExprId)> {
    let held = with_applies_held(term, applied, oracle);
    let current = match &held {
        Some((arena, root)) => arena.term(*root),
        None => term,
    };
    let differentiated = differentiated_refs(current);
    if differentiated.is_empty() {
        return held;
    }
    let bodies: BTreeMap<KernelKey, (ExprArena, ExprId)> = differentiated
        .into_iter()
        .map(|(key, referent)| {
            let mut body = ExprArena::new();
            let body_root = body.splice_term(referent.kernel().linked().term());
            (key, (body, body_root))
        })
        .collect();
    let (mut linked, root) = held.unwrap_or_else(|| {
        let mut arena = ExprArena::new();
        let root = arena.splice_term(term);
        (arena, root)
    });
    let linked_root = crate::ir::passes::link(&mut linked, root, &bodies);
    Some((linked, linked_root))
}

/// `term` with every `Apply` held as a unit where it can be, expanded where
/// it cannot. A name read at a warp is not itself a unit — a unit is closed
/// and read at its own coordinates, and the substitution an `Apply` stands
/// for cannot cross the boundary a unit is optimized behind (Law U, step 2) —
/// but the composite is closed when its warp is, so it is named and held as a
/// leaf (`passes::lift_applies`), and links after extraction to the `Apply`
/// over its referent's one optimized body. What cannot be lifted is inlined,
/// which is what `Kernel::at` did at construction before the choice was
/// deferred to here (docs/language/2026-09-09-composition-is-linking.md §8,
/// §9.2). `None` when there is nothing to hold or expand.
fn with_applies_held(
    term: Term<'_>,
    applied: &mut BTreeMap<KernelKey, (ExprArena, ExprId)>,
    oracle: Option<&dyn tiles::invocation::LinkOracle>,
) -> Option<(ExprArena, ExprId)> {
    let applies = term
        .node()
        .descendants()
        .any(|n| matches!(n.get(), ExprData::Apply(_)));
    if !applies {
        return None;
    }
    let mut held = ExprArena::new();
    let root = held.splice_term(term);
    // An application that reads a local fold index cannot be extracted
    // outside its binder. Substitute the selected implementation at that
    // site, never its original, unoptimized dependency tree.
    let root = if let Some(oracle) = oracle {
        crate::ir::passes::rebuild_arena(&mut held, root, |arena, data, args| {
            let (ExprData::Apply(k), &[x, y]) = (data, args) else { return None };
            let selected = oracle.selected(k.key())?;
            let name = crate::ir::KernelStore::intern(selected);
            Some(arena.push_apply(name, x, y))
        })
    } else {
        root
    };
    let (held_root, lifted) = crate::ir::passes::lift_applies(&mut held, root);
    applied.extend(lifted.into_iter().map(|l| (l.leaf.key(), l.apply)));
    let expanded_root = crate::ir::passes::expand_applies(&mut held, held_root);
    Some((held, expanded_root))
}

/// The references reachable from the operand of a `Dwrt` reachable from
/// `term`. A node is visited at most twice — once outside every derivative
/// and once inside one.
fn differentiated_refs(term: Term<'_>) -> BTreeMap<KernelKey, KernelRef> {
    let root = term.node();
    let mut outside = root.dag().side_table(false);
    let mut inside = root.dag().side_table(false);
    let mut stack = vec![(root, false)];
    let mut refs = BTreeMap::new();
    while let Some((n, under)) = stack.pop() {
        let seen = if under { &mut inside } else { &mut outside };
        if core::mem::replace(&mut seen[n], true) {
            continue;
        }
        match n.get() {
            ExprData::Ref(referent) if under => {
                refs.entry(referent.key())
                    .or_insert_with(|| referent.clone());
            }
            ExprData::Op(crate::ir::OpKind::Dwrt) if n.child_count() == 2 => {
                let mut children = n.children();
                let operand = children.next().expect("a Dwrt has an operand");
                let axis = children.next().expect("a Dwrt has an axis");
                stack.push((operand, true));
                stack.push((axis, under));
            }
            _ => stack.extend(n.children().map(|c| (c, under))),
        }
    }
    refs
}

// ─────────────────────────────── one term, one run ───────────────────────────

/// One term the runtime tier saturates and extracts by itself: the term
/// around the units, or one unit's body. `leaves` is every unit of the
/// program with its owning reference and variance; the graph admits their
/// keys and variances (so the saturation cache holds no owning references),
/// and extraction restores the caller's owning [`KernelRef`]s.
struct Job<'a> {
    input: Prepared<'a>,
    leaves: &'a BTreeMap<KernelKey, (KernelRef, Variance)>,
    /// Pairs of equal nodes of `term`'s graph, unioned before it is inserted.
    alternatives: &'a [(Node<'a, ExprData>, Node<'a, ExprData>)],
}

impl Job<'_> {
    /// `Ô_s`: saturate (or find saturated) and extract, in this term's own
    /// names and slot order. Returns an error when the e-graph declines the term;
    /// telemetry records the same decline.
    fn optimize(
        &self,
        run: Run<'_>,
        unit: Option<KernelKey>,
    ) -> Result<(ExprArena, ExprId), OptimizationError> {
        // One optimizer per job: it keys the cache, saturates, and extracts.
        let mut optimizer = runtime_optimizer(run.shape).model(run.model);
        let obtained = match (run.saturate)(self, &mut optimizer) {
            Ok(obtained) => obtained,
            Err(declined) => {
                #[cfg(feature = "saturation-telemetry")]
                crate::search::telemetry::record_decline(
                    crate::search::tier::Tier::Runtime,
                    declined,
                );
                #[cfg(not(feature = "saturation-telemetry"))]
                let _ = declined;
                return Err(OptimizationError::Admission {
                    unit,
                    reason: declined,
                });
            }
        };
        // Extract the graph `obtained` under `optimizer`'s lattice and hand the
        // term back in this job's own names and slot order — unlowered: a unit
        // is linked before `lower_dwrt` runs, once, over the whole program.
        let saturated = &obtained.saturated;
        let optimized = optimizer.extract_over_with_oracle(
            saturated.frozen.problem(),
            saturated.stats.clone(),
            run.oracle,
        );
        Ok(self.materialize(&obtained, optimized))
    }

    fn materialize(
        &self,
        obtained: &Obtained,
        optimized: crate::search::egraph::optimizer::Optimized,
    ) -> (ExprArena, ExprId) {
        let saturated = &obtained.saturated;
        let problem = saturated.frozen.problem();
        let (extracted, extracted_root) =
            optimized.to_arena_over_with_refs(problem.egraph(), problem.root(), |key| {
                self.leaves[&key].0.clone()
            });
        #[cfg(feature = "saturation-telemetry")]
        obtained.record(optimized.extraction, &extracted, extracted_root);

        self.restore_names(saturated, extracted, extracted_root)
    }

    fn restore_names(
        &self,
        saturated: &Saturated,
        extracted: ExprArena,
        extracted_root: ExprId,
    ) -> (ExprArena, ExprId) {
        self.restore_names_from(
            (&saturated.buffers, &saturated.uniforms),
            (extracted, extracted_root),
        )
    }

    fn restore_names_from(
        &self,
        source_tables: (&[BufferDecl], &[UniformDecl]),
        extracted: (ExprArena, ExprId),
    ) -> (ExprArena, ExprId) {
        let (source_buffers, source_uniforms) = source_tables;
        let (extracted, extracted_root) = extracted;
        let canon = self.input.canonical();
        let caller_buffers = &self.input.term().env().buffers;
        let caller_uniforms = &self.input.term().env().uniforms;
        if extracted.buffers().is_empty()
            && extracted.uniforms().is_empty()
            && caller_buffers.is_empty()
            && caller_uniforms.is_empty()
        {
            return (extracted, extracted_root);
        }
        // Names. The graph's are the saturating composition's, in extraction
        // order; this caller's go in their slots, in this caller's own order.
        let (in_canonical_order, extracted_root) =
            if extracted.buffers() == source_buffers && extracted.uniforms() == source_uniforms {
                (extracted, extracted_root)
            } else {
                extracted.relink(extracted_root, source_buffers, source_uniforms)
            };
        if canon.buffers.as_slice() == &**caller_buffers
            && canon.uniforms.as_slice() == &**caller_uniforms
        {
            if in_canonical_order.buffers() == canon.buffers.as_slice()
                && in_canonical_order.uniforms() == canon.uniforms.as_slice()
            {
                return (in_canonical_order, extracted_root);
            }
            return (
                in_canonical_order.with_tables(canon.buffers.clone(), canon.uniforms.clone()),
                extracted_root,
            );
        }
        in_canonical_order
            .with_tables(canon.buffers.clone(), canon.uniforms.clone())
            .relink(extracted_root, caller_buffers, caller_uniforms)
    }
}

/// How one optimization runs: the lattice it extracts for, where saturations
/// come from (the cache, or fresh — a function value, not a flag), and how
/// many workers share the units.
#[derive(Clone, Copy)]
struct Run<'a> {
    shape: bounds::Axes,
    model: &'a SearchModel,
    oracle: Option<&'a dyn tiles::invocation::LinkOracle>,
    saturate: Saturate,
    workers: NonZeroUsize,
}

/// Where a run gets a term's saturated graph.
type Saturate = fn(&Job<'_>, &mut Optimizer) -> Result<Obtained, Declined>;

fn available_workers() -> NonZeroUsize {
    static WORKERS: OnceLock<NonZeroUsize> = OnceLock::new();
    *WORKERS.get_or_init(|| std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN))
}

impl<'a> Run<'a> {
    fn with_search(mut self, model: &'a SearchModel) -> Self {
        self.model = model;
        self
    }

    fn with_oracle(mut self, oracle: Option<&'a dyn tiles::invocation::LinkOracle>) -> Self {
        self.oracle = oracle;
        self
    }

    /// A run with as many workers as the host has threads — one where the
    /// host cannot say, which costs time and nothing else, since the worker
    /// count cannot reach the result ([`Run::each`]).
    fn new(shape: bounds::Axes, saturate: Saturate) -> Self {
        Self {
            shape,
            model: SearchModel::production(),
            oracle: None,
            saturate,
            workers: available_workers(),
        }
    }

    /// Every job optimized, the result for `jobs[i]` at `i`: workers pull
    /// the next index until there is none, so which worker ran which job, and
    /// in what order, cannot reach the result.
    fn each(self, jobs: &[Job<'_>]) -> Vec<Result<(ExprArena, ExprId), OptimizationError>> {
        if jobs.len() <= 1 {
            return jobs.iter().map(|job| job.optimize(self, None)).collect();
        }
        let results: Vec<OnceLock<Result<(ExprArena, ExprId), OptimizationError>>> =
            jobs.iter().map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let work = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(job) = jobs.get(i) else {
                    return;
                };
                let unit = i
                    .checked_sub(1)
                    .and_then(|i| jobs[0].leaves.keys().nth(i).copied());
                let done = results[i].set(job.optimize(self, unit)).is_ok();
                assert!(done, "Run::each: job {i} was claimed twice");
            }
        };
        let workers = self.workers.get().min(jobs.len());
        std::thread::scope(|scope| {
            for _ in 1..workers {
                scope.spawn(work);
            }
            work();
        });
        results
            .into_iter()
            .map(|r| {
                r.into_inner()
                    .expect("Run::each: every job is claimed once")
            })
            .collect()
    }
}

/// A term saturated once, for every lattice it is later extracted at.
struct Saturated {
    /// Additional roots for repeated, independently bound implementations.
    definitions: Vec<crate::search::egraph::EClassId>,
    walk: Option<crate::search::egraph::traversal::Walk>,
    /// The saturated graph beside what extraction needs of it that no lattice
    /// changes — the classes the root reaches, their candidates and who
    /// depends on whom — read off once here, so each shape's extraction adds
    /// only its weights and its settlement. The graph is frozen: its memo and
    /// saturation-only columns are gone, and it cannot be added to.
    frozen: Frozen<FrozenGraph>,
    /// Approximate heap bytes owned by this frozen saturation entry.
    heap_bytes: usize,
    stats: OptimizerStats,
    /// The saturating composition's declarations in canonical slot order:
    /// what an extraction's leaves — which carry that composition's names —
    /// relink to, before another composition's take the slots.
    buffers: Vec<BufferDecl>,
    uniforms: Vec<UniformDecl>,
    #[cfg(feature = "saturation-telemetry")]
    facts: SaturationFacts,
}

/// A saturated graph as one caller got it.
struct Obtained {
    saturated: Arc<Saturated>,
    /// Present only for the caller whose saturation the cache kept, so the
    /// record is written once per graph, by a caller that paid for it.
    #[cfg(feature = "saturation-telemetry")]
    ran_here: Option<SaturationFacts>,
}

impl Obtained {
    #[cfg(feature = "saturation-telemetry")]
    fn record(
        &self,
        extraction: crate::search::egraph::ExtractionReport,
        extracted: &ExprArena,
        extracted_root: ExprId,
    ) {
        if let Some(facts) = &self.ran_here {
            let caller = self.saturated.frozen.problem().root();
            let definitions = self
                .saturated
                .definitions
                .iter()
                .copied()
                .filter(|root| *root != caller)
                .collect::<std::collections::BTreeSet<_>>();
            let invocation = crate::search::telemetry::SaturationInvocation {
                tier: crate::search::tier::Tier::Runtime,
                inserted_classes: facts.inserted_classes,
                extraction,
                stats: &self.saturated.stats,
                union_count: self.saturated.stats.unions,
                extracted_arena: extracted,
                extracted_root,
                wall_clock: facts.started.elapsed(),
                kernel_label: None,
            };
            crate::search::telemetry::record_with_definitions(invocation, definitions.len());
        }
    }

    /// The graph some other call saturated.
    fn cached(saturated: Arc<Saturated>) -> Self {
        Self {
            saturated,
            #[cfg(feature = "saturation-telemetry")]
            ran_here: None,
        }
    }

    /// The graph this call saturated.
    fn fresh(saturated: Arc<Saturated>) -> Self {
        Self {
            #[cfg(feature = "saturation-telemetry")]
            ran_here: Some(saturated.facts),
            saturated,
        }
    }
}

/// The telemetry record's saturation-side fields.
#[cfg(feature = "saturation-telemetry")]
#[derive(Clone, Copy)]
struct SaturationFacts {
    inserted_classes: usize,
    started: std::time::Instant,
}

/// The runtime tier's optimizer: production policy over the runtime
/// vocabulary's rules, priced against `shape`.
#[must_use]
pub fn runtime_optimizer(shape: bounds::Axes) -> Optimizer {
    Optimizer::production_with_rules(RuleSet::runtime()).for_lattice(shape)
}

/// Observed artifacts from one production runtime optimization run:
/// intermediate saturated [`crate::search::egraph::EGraph`], insertion
/// [`crate::search::egraph::InsertedWitness`], [`crate::search::egraph::Optimized`] selection,
/// materialized caller-slot arena (before `lower_dwrt`), and phase timings.
#[cfg(feature = "native-api")]
pub struct RuntimeObservation {
    pub graph: crate::search::egraph::EGraph,
    pub witness: crate::search::egraph::InsertedWitness,
    pub selected: crate::search::egraph::Optimized,
    /// Selected expression in caller's original slot order, before derivative lowering.
    pub arena: ExprArena,
    pub root: ExprId,
    pub saturation: std::time::Duration,
    pub extraction: std::time::Duration,
}

/// Observe one production scalar runtime optimization run on `term` at
/// `(shape, model)`, executing the exact same [`Job`] saturation, extraction,
/// and slot-restoration pipeline as [`optimize_runtime_with_search`] while
/// retaining the intermediate graph, witness, selection, and phase timings.
///
/// # Errors
/// Returns the admission error for terms outside the flat runtime vocabulary.
#[cfg(feature = "native-api")]
pub fn observe_runtime_with_search(
    term: Term<'_>,
    shape: bounds::Axes,
    model: &SearchModel,
) -> Result<RuntimeObservation, Declined> {
    let leaves = BTreeMap::new();
    let job = Job {
        input: BoundTerm::new(term).prepare(),
        leaves: &leaves,
        alternatives: &[],
    };
    job.observe(shape, model)
}

/// Start one scalar runtime search and retain the source correspondence.
/// Seed the same conditional alternatives that a runtime job sees before
/// saturation. Synthetic alternatives are absent from the source witness.
///
/// # Errors
///
/// As with runtime insertion, unadmitted references and applications require
/// the program's unit walk and are declined here.
#[cfg(feature = "native-api")]
pub fn seed_with_witness(
    term: Term<'_>,
    optimizer: &Optimizer,
) -> Result<
    (
        crate::search::egraph::Saturation,
        crate::search::egraph::InsertedWitness,
    ),
    Declined,
> {
    let leaves = BTreeMap::new();
    let job = Job {
        input: BoundTerm::new(term).prepare(),
        leaves: &leaves,
        alternatives: &[],
    };
    let mut graph = optimizer.egraph();
    let witness = alternatives::seed_witness(&job, &mut graph, optimizer.exploration_policy())?;
    Ok((graph, witness))
}

/// One structure's saturation, or its decline, shared by every caller that
/// asks for it.
type Slot = Arc<OnceLock<Result<Arc<Saturated>, Declined>>>;

/// The result `slot` keeps, which is `saturate`'s when nobody stored one
/// before it. No lock is held while it runs, so callers never wait for each
/// other's.
fn obtain(
    slot: &Slot,
    saturate: impl FnOnce() -> Result<Saturated, Declined>,
) -> Result<Obtained, Declined> {
    let kept = |slot: &Slot| slot.get().map(|r| r.clone().map(Obtained::cached));
    if let Some(ready) = kept(slot) {
        return ready;
    }
    let ran = saturate().map(Arc::new);
    match slot.set(ran.clone()) {
        Ok(()) => ran.map(Obtained::fresh),
        Err(_) => kept(slot).expect("a slot refuses a second result"),
    }
}

/// What the saturation cache keys on: a term's canonical structure and the
/// configuration that saturated it.
type CacheKey = (
    Vec<u8>,
    Option<(KernelKey, Vec<KernelKey>, Vec<KernelKey>, Vec<KernelKey>)>,
    SaturationKey,
);

fn cache_key_bytes(key: &CacheKey) -> usize {
    key.0.capacity()
        + key.2.heap_bytes()
        + key
            .1
            .as_ref()
            .map_or(0, |(_, leaves, opened, definitions)| {
                (leaves.capacity() + opened.capacity() + definitions.capacity())
                    * core::mem::size_of::<KernelKey>()
            })
}

/// Residency and cumulative activity snapshot of the runtime saturation cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaturationCacheStats {
    /// Maximum number of resident keys.
    pub capacity: usize,
    /// Soft byte budget across resident keys and frozen graphs.
    pub byte_budget: usize,
    /// Keys currently indexed by the cache.
    pub resident: usize,
    /// Lookups that reused a resident key.
    pub hits: u64,
    /// Admissions, including re-admissions after eviction.
    pub misses: usize,
    /// Entries removed to stay within capacity or byte budget.
    pub evictions: usize,
    /// Heap bytes in resident canonical cache keys.
    pub key_bytes: usize,
    /// Heap bytes in resident frozen e-graphs.
    pub graph_bytes: usize,
}

struct CacheResident {
    last_use: u64,
    slot: Slot,
    key_bytes: usize,
    graph_bytes: usize,
}

struct SaturationCache {
    entries: HashMap<CacheKey, CacheResident>,
    capacity: NonZeroUsize,
    byte_budget: usize,
    clock: u64,
    misses: usize,
    evictions: usize,
    key_bytes: usize,
    graph_bytes: usize,
}

impl SaturationCache {
    fn new(capacity: NonZeroUsize, byte_budget: usize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity,
            byte_budget,
            clock: 0,
            misses: 0,
            evictions: 0,
            key_bytes: 0,
            graph_bytes: 0,
        }
    }

    fn total_bytes(&self) -> usize {
        self.key_bytes + self.graph_bytes
    }

    fn evict_oldest(&mut self, protect: Option<&CacheKey>) -> Option<CacheResident> {
        let oldest = self
            .entries
            .iter()
            .filter(|(k, _)| protect != Some(*k))
            .map(|(_, r)| r.last_use)
            .min()?;
        let removed = self
            .entries
            .extract_if(|k, r| protect != Some(k) && r.last_use == oldest)
            .next()
            .map(|(_, r)| r)?;
        self.key_bytes = self.key_bytes.saturating_sub(removed.key_bytes);
        self.graph_bytes = self.graph_bytes.saturating_sub(removed.graph_bytes);
        self.evictions += 1;
        Some(removed)
    }

    fn lookup(&mut self, key: CacheKey) -> (Slot, Vec<CacheResident>) {
        self.clock = self
            .clock
            .checked_add(1)
            .expect("saturation cache clock exhausted");
        if let Some(hit) = self.entries.get_mut(&key) {
            hit.last_use = self.clock;
            return (Arc::clone(&hit.slot), Vec::new());
        }
        self.misses = self
            .misses
            .checked_add(1)
            .expect("saturation cache admission counter exhausted");
        let mut evicted = Vec::new();
        while self.entries.len() >= self.capacity.get() {
            let Some(removed) = self.evict_oldest(None) else {
                break;
            };
            evicted.push(removed);
        }
        let key_bytes = cache_key_bytes(&key);
        let slot: Slot = Arc::new(OnceLock::new());
        self.key_bytes += key_bytes;
        let prev = self.entries.insert(
            key,
            CacheResident {
                last_use: self.clock,
                slot: Arc::clone(&slot),
                key_bytes,
                graph_bytes: 0,
            },
        );
        assert!(prev.is_none(), "duplicate saturation cache admission");
        (slot, evicted)
    }

    fn record_bytes(
        &mut self,
        key: &CacheKey,
        slot: &Slot,
        graph_bytes: usize,
    ) -> Vec<CacheResident> {
        if let Some(entry) = self.entries.get_mut(key)
            && Arc::ptr_eq(&entry.slot, slot)
        {
            self.graph_bytes = self.graph_bytes.saturating_sub(entry.graph_bytes) + graph_bytes;
            entry.graph_bytes = graph_bytes;
        }
        let mut evicted = Vec::new();
        while self.entries.len() > 1 && self.total_bytes() > self.byte_budget {
            let Some(removed) = self.evict_oldest(Some(key)) else {
                break;
            };
            evicted.push(removed);
        }
        evicted
    }

    fn stats(&self) -> SaturationCacheStats {
        SaturationCacheStats {
            capacity: self.capacity.get(),
            byte_budget: self.byte_budget,
            resident: self.entries.len(),
            hits: self.clock.saturating_sub(self.misses as u64),
            misses: self.misses,
            evictions: self.evictions,
            key_bytes: self.key_bytes,
            graph_bytes: self.graph_bytes,
        }
    }
}

const DEFAULT_SATURATION_CAPACITY: &str = "256";
const DEFAULT_SATURATION_BYTES: &str = "25165824"; // 24 MiB

static SATURATION_CACHE: OnceLock<Mutex<SaturationCache>> = OnceLock::new();

fn saturation_cache() -> std::sync::MutexGuard<'static, SaturationCache> {
    SATURATION_CACHE
        .get_or_init(|| {
            let capacity = option_env!("PF_SATURATION_CAPACITY")
                .unwrap_or(DEFAULT_SATURATION_CAPACITY)
                .parse()
                .expect("PF_SATURATION_CAPACITY must be a positive integer");
            let byte_budget = option_env!("PF_SATURATION_BYTES")
                .unwrap_or(DEFAULT_SATURATION_BYTES)
                .parse()
                .expect("PF_SATURATION_BYTES must be a non-negative integer");
            Mutex::new(SaturationCache::new(capacity, byte_budget))
        })
        .lock()
        .expect("saturated_for: lock poisoned")
}

/// Snapshot of runtime saturation cache residency and cumulative activity.
#[must_use]
pub fn saturation_cache_stats() -> SaturationCacheStats {
    saturation_cache().stats()
}

/// The saturated graph for `job`'s structure, saturating `job`'s term if
/// this process has not seen the structure before. The decline is memoized
/// like a result.
///
/// **Nobody waits for another caller's saturation.** Each key holds one slot.
/// Callers that find it empty at the same time each saturate, and all of them
/// go on with the first graph stored, so they extract from the same one.
/// Every later caller reuses it. Resident frozen graphs are bounded by both
/// entry count and a byte budget (default 256 keys / 24 MiB, tunable via
/// `PF_SATURATION_CAPACITY` and `PF_SATURATION_BYTES`); eviction releases only
/// the cache reference while live callers keep their `Arc<Saturated>`.
fn saturated_for(job: &Job<'_>, optimizer: &mut Optimizer) -> Result<Obtained, Declined> {
    job.saturated_with_definitions(optimizer, &[])
}

impl Job<'_> {
    fn saturated_with_definitions(
        &self,
        optimizer: &mut Optimizer,
        definitions: &[(KernelKey, Term<'_>)],
    ) -> Result<Obtained, Declined> {
        let canon = self.input.canonical();
        // Saturation is a deterministic function of the structure and the
        // *optimizer configuration* — and the second term was once missing, so
        // the claim that the first suffices became false the moment two
        // configurations coexisted in a process (a warm-up at one budget and
        // steady state at another). Exploration settings and alternative
        // membership affect this graph. Prices applied only after saturation
        // leave its key unchanged. Runtime sets neither a guide nor a mask.
        let Some(saturation_key) = optimizer.saturation_key() else {
            // A learned traversal may change between invocations.
            return self
                .execute_with_definitions(optimizer, definitions)
                .map(|saturated| Obtained::fresh(Arc::new(saturated)));
        };
        let key = (
            canon.key.clone(),
            // Named alternatives can alias slots in the surrounding caller.
            // Reuse their concrete graph only with the same binding identities.
            // A nested application exposed under an expanded Ref can differ
            // even when the outer expression has the same canonical form.
            (!self.alternatives.is_empty() || !definitions.is_empty()).then(|| {
                (
                    KernelKey::of_canonical(canon),
                    self.leaves.keys().copied().collect(),
                    // The same names can now have different sets of inline alternatives.
                    self.alternatives
                        .iter()
                        .map(|(leaf, _)| {
                            let ExprData::Ref(r) = leaf.get() else {
                                panic!("expected a named application alternative");
                            };
                            r.key()
                        })
                        .collect(),
                    definitions.iter().map(|(key, _)| *key).collect(),
                )
            }),
            saturation_key,
        );

        let (slot, evicted) = {
            let mut cache = saturation_cache();
            cache.lookup(key.clone())
        };
        // Drop evicted frozen graphs outside the global lock.
        drop(evicted);

        obtain(&slot, || {
            let ran = self.execute_with_definitions(optimizer, definitions);
            let bytes = ran.as_ref().map_or(0, |sat| sat.heap_bytes);
            let evicted = {
                let mut cache = saturation_cache();
                cache.record_bytes(&key, &slot, bytes)
            };
            drop(evicted);
            ran
        })
    }
}

/// [`Job::execute_with_definitions`], uncached: the [`Saturate`] a measurement runs.
#[cfg(test)]
fn saturate_fresh(job: &Job<'_>, optimizer: &mut Optimizer) -> Result<Obtained, Declined> {
    job.execute_with_definitions(optimizer, &[])
        .map(|saturated| Obtained::fresh(Arc::new(saturated)))
}

struct SaturationRequest<'a> {
    definitions: &'a [(KernelKey, Term<'a>)],
    #[cfg(feature = "native-api")]
    capture_witness: bool,
}

struct SaturatedGraph {
    graph: crate::search::egraph::EGraph,
    root: crate::search::egraph::EClassId,
    definitions: Vec<crate::search::egraph::EClassId>,
    walk: Option<crate::search::egraph::traversal::Walk>,
    stats: OptimizerStats,
    #[cfg(feature = "native-api")]
    witness: Option<crate::search::egraph::InsertedWitness>,
    #[cfg(feature = "saturation-telemetry")]
    facts: SaturationFacts,
}

/// Insert `job`'s term and saturate it under `optimizer`'s configuration,
/// its units admitted as leaves.
impl Job<'_> {
    fn run_saturation(
        &self,
        optimizer: &mut Optimizer,
        request: SaturationRequest<'_>,
    ) -> Result<SaturatedGraph, Declined> {
        let mut egraph = optimizer.egraph();
        // Insert a template once for all its bindings. This is another root,
        // never an equality between the template and an arbitrary instance.
        let mut roots = Vec::with_capacity(request.definitions.len());
        for &(_, body) in request.definitions {
            roots.push(crate::search::egraph::insert::insert(
                body,
                &mut egraph,
                crate::search::egraph::Vocabulary::Runtime,
            )?);
        }
        #[cfg(feature = "native-api")]
        let (root_class, witness) = if request.capture_witness {
            let w = alternatives::seed_witness(self, &mut egraph, optimizer.exploration_policy())?;
            (w.root, Some(w))
        } else {
            let root = alternatives::seed(self, &mut egraph, optimizer.exploration_policy())?;
            (root, None)
        };
        #[cfg(not(feature = "native-api"))]
        let root_class = alternatives::seed(self, &mut egraph, optimizer.exploration_policy())?;
        #[cfg(feature = "saturation-telemetry")]
        let inserted_classes = egraph.num_classes();
        #[cfg(feature = "saturation-telemetry")]
        let started = std::time::Instant::now();
        let stats = optimizer.saturate_root(&mut egraph, root_class)?;

        let walk = optimizer.rule_set().product_rule().and_then(|rule| {
            crate::search::egraph::traversal::derive(&mut egraph, root_class, rule)
        });
        for root in &mut roots {
            *root = egraph.find(*root);
        }
        Ok(SaturatedGraph {
            graph: egraph.into_graph(),
            root: root_class,
            definitions: roots,
            walk,
            stats,
            #[cfg(feature = "native-api")]
            witness,
            #[cfg(feature = "saturation-telemetry")]
            facts: SaturationFacts {
                inserted_classes,
                started,
            },
        })
    }

    fn execute_with_definitions(
        &self,
        optimizer: &mut Optimizer,
        definitions: &[(KernelKey, Term<'_>)],
    ) -> Result<Saturated, Declined> {
        let sat = self.run_saturation(
            optimizer,
            SaturationRequest {
                definitions,
                #[cfg(feature = "native-api")]
                capture_witness: false,
            },
        )?;
        let frozen = Frozen::new(sat.graph.freeze(), sat.root);
        let canon = self.input.canonical();
        let heap_bytes = frozen.heap_bytes()
            + sat.definitions.capacity() * core::mem::size_of::<crate::search::egraph::EClassId>()
            + sat
                .walk
                .as_ref()
                .map_or(0, crate::search::egraph::traversal::Walk::heap_bytes)
            + canon.buffers.len() * core::mem::size_of::<BufferDecl>()
            + canon.uniforms.len() * core::mem::size_of::<UniformDecl>();
        Ok(Saturated {
            definitions: sat.definitions,
            walk: sat.walk,
            frozen,
            heap_bytes,
            stats: sat.stats,
            buffers: canon.buffers.clone(),
            uniforms: canon.uniforms.clone(),
            #[cfg(feature = "saturation-telemetry")]
            facts: sat.facts,
        })
    }

    #[cfg(feature = "native-api")]
    fn observe(
        &self,
        shape: bounds::Axes,
        model: &SearchModel,
    ) -> Result<RuntimeObservation, Declined> {
        let sat_start = std::time::Instant::now();
        let mut optimizer = runtime_optimizer(shape).model(model);
        let sat = self.run_saturation(
            &mut optimizer,
            SaturationRequest {
                definitions: &[],
                capture_witness: true,
            },
        )?;
        let saturation = sat_start.elapsed();

        let ext_start = std::time::Instant::now();
        let frozen = Frozen::new(sat.graph.as_frozen(), sat.root);
        let selected = optimizer.extract_over_with_oracle(frozen.problem(), sat.stats, None);
        let (extracted, extracted_root) = selected.to_arena_over_with_refs(
            frozen.problem().egraph(),
            frozen.problem().root(),
            |key| self.leaves[&key].0.clone(),
        );
        let canon = self.input.canonical();
        let (arena, root) = self.restore_names_from(
            (&canon.buffers, &canon.uniforms),
            (extracted, extracted_root),
        );
        let extraction = ext_start.elapsed();
        let witness = sat.witness.expect("witness requested");

        Ok(RuntimeObservation {
            graph: sat.graph,
            witness,
            selected,
            arena,
            root,
            saturation,
            extraction,
        })
    }
}

/// Whether the runtime tier can represent `kind` in its e-graph — i.e.,
/// whether an arena containing it still optimizes rather than bailing.
/// Test hook for the representability guards; the semantics live in
/// [`Vocabulary::Runtime`](crate::search::egraph::Vocabulary).
#[must_use]
pub fn is_egraph_representable(kind: OpKind) -> bool {
    crate::search::egraph::Vocabulary::Runtime.admits(kind)
}

/// Ids of every node reachable from `root`, discovery order: the arena's own
/// size, which is not [`crate::search::egraph::inserted_class_count`] (that is the
/// classes the graph would hold, and leaves out a shift's count literal).
#[cfg(test)]
fn reachable_ids(arena: &ExprArena, root: ExprId) -> Vec<Node<'_, ExprData>> {
    let mut seen = arena.dag().side_table(false);
    let mut stack = vec![arena.at(root)];
    let mut out = Vec::new();
    while let Some(n) = stack.pop() {
        if core::mem::replace(&mut seen[n], true) {
            continue;
        }
        out.push(n);
        stack.extend(n.children());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::OpKind;
    use crate::ir::arena::BufferDecl;

    #[test]
    fn ordinary_row_extraction_is_shared_across_tiers_only_within_one_job() {
        let field = Kernel::x().sin().add(&Kernel::y().cos());
        let shape = bounds::fixed([64, 8]);
        let mut job = RowSearch::new(field.term(), shape);
        let first = job.extract(None).expect("ordinary rows");
        for width in [4, 8, 16] {
            let next = job
                .extract(NonZeroU32::new(width))
                .expect("pointwise has no product");
            assert!(next.product.is_none());
            assert!(Arc::ptr_eq(&first.term, &next.term));
        }
        let mut narrower = RowSearch::new(field.term(), bounds::fixed([32, 8]));
        let other = narrower.extract(None).expect("different extent");
        assert!(!Arc::ptr_eq(&first.term, &other.term));
    }

    #[test]
    fn ordinary_rows_replay_the_scheduler_on_each_extraction() {
        use crate::search::egraph::decision::Site;
        use std::sync::atomic::{AtomicBool, Ordering};

        let scheduled = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&scheduled);
        let model = SearchModel::default().with_scheduler(move |batch| {
            if matches!(batch[0].site, Site::Ready(_)) {
                seen.store(true, Ordering::Relaxed);
            }
            batch.iter().map(|row| row.score).collect()
        });
        let field = Kernel::x().sin().add(&Kernel::y().cos());
        let mut job = RowSearch::new(field.term(), bounds::fixed([64, 8])).with_search(&model);
        for _ in 0..2 {
            job.extract(None).expect("ordinary rows");
            assert!(
                scheduled.swap(false, Ordering::Relaxed),
                "missing ready batch"
            );
            assert!(job.ordinary.is_none(), "a scheduler has no cache identity");
        }
    }

    #[test]
    fn configured_rule_priorities_count_against_resident_key_budget() {
        let mut model = crate::search::egraph::decision::SearchModel::default();
        let key = |model: &crate::search::egraph::decision::SearchModel| {
            let policy = Optimizer::production()
                .model(model)
                .saturation_key()
                .expect("deterministic sweep");
            (vec![1_u8; 16], None, policy)
        };
        let stock = key(&model);
        let mut cache = SaturationCache::new(NonZeroUsize::new(2).unwrap(), 32);
        let (first, _) = cache.lookup(stock.clone());
        assert!(cache.record_bytes(&stock, &first, 0).is_empty());
        assert_eq!(cache.stats().key_bytes, 16);

        model
            .exploration
            .priorities
            .insert(RuleSet::runtime().ids()[0], 4);
        let tuned = key(&model);
        let (second, _) = cache.lookup(tuned.clone());
        let removed = cache.record_bytes(&tuned, &second, 0);
        assert_eq!(removed.len(), 1);
        assert!(Arc::ptr_eq(&removed[0].slot, &first));
        assert_eq!(
            cache.stats().key_bytes,
            16 + core::mem::size_of::<crate::search::egraph::RuleId>()
                + core::mem::size_of::<u32>()
        );
    }

    #[test]
    fn saturation_cache_enforces_lru_count_and_byte_budget_while_keeping_latest() {
        let shape = bounds::fixed([64, 64]);
        let opt = runtime_optimizer(shape);
        let sat_key = opt.saturation_key().expect("runtime optimizer cacheable");
        let make_key = |id: u8| (vec![id; 16], None, sat_key.clone());

        let mut cache = SaturationCache::new(NonZeroUsize::new(3).unwrap(), 200);
        let k1 = make_key(1);
        let k2 = make_key(2);
        let k3 = make_key(3);
        let k4 = make_key(4);

        let (s1, ev) = cache.lookup(k1.clone());
        assert!(ev.is_empty());
        assert!(cache.record_bytes(&k1, &s1, 60).is_empty());

        let (s2, ev) = cache.lookup(k2.clone());
        assert!(ev.is_empty());
        assert!(cache.record_bytes(&k2, &s2, 60).is_empty());

        // Touch k1 so k2 becomes the least recently used entry.
        let (s1_hit, ev) = cache.lookup(k1.clone());
        assert!(ev.is_empty());
        assert!(Arc::ptr_eq(&s1, &s1_hit));

        let (s3, ev) = cache.lookup(k3.clone());
        assert!(ev.is_empty());
        // Adding 100 bytes puts total (16*3 + 60 + 60 + 100 = 268) over 200: k2 must be evicted first.
        let evicted = cache.record_bytes(&k3, &s3, 100);
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0].slot, &s2));
        assert!(cache.entries.contains_key(&k1));
        assert!(cache.entries.contains_key(&k3));

        // An oversized latest entry evicts all older entries but stays resident itself
        // so multi-shape extraction within one compile still hits.
        let (s4, _) = cache.lookup(k4.clone());
        let evicted = cache.record_bytes(&k4, &s4, 500);
        assert_eq!(evicted.len(), 2);
        assert_eq!(cache.entries.len(), 1);
        assert!(cache.entries.contains_key(&k4));
        let stats = cache.stats();
        assert_eq!(stats.resident, 1);
        assert_eq!(stats.evictions, 3);
        assert_eq!(stats.graph_bytes, 500);
    }

    #[test]
    fn saturation_cache_count_limit_evicts_oldest_and_preserves_live_handles() {
        let shape = bounds::fixed([32, 32]);
        let opt = runtime_optimizer(shape);
        let sat_key = opt.saturation_key().expect("runtime optimizer cacheable");
        let make_key = |id: u8| (vec![id; 8], None, sat_key.clone());

        let mut cache = SaturationCache::new(NonZeroUsize::new(2).unwrap(), usize::MAX);
        let (k1, k2, k3) = (make_key(1), make_key(2), make_key(3));
        let (s1, ev) = cache.lookup(k1.clone());
        assert!(ev.is_empty());
        let (s2, ev) = cache.lookup(k2.clone());
        assert!(ev.is_empty());
        // Touch k1 so k2 is evicted when k3 arrives.
        let (s1_again, _) = cache.lookup(k1.clone());
        assert!(Arc::ptr_eq(&s1, &s1_again));

        let (_s3, evicted) = cache.lookup(k3.clone());
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0].slot, &s2));
        // Caller's live Arc<OnceLock<...>> handle stays intact after eviction.
        assert_eq!(Arc::strong_count(&s2), 2);
        drop(evicted);
        assert_eq!(Arc::strong_count(&s2), 1);
    }

    /// Both callers are inside `saturate` at once, so neither waited for the
    /// other's. A slot that made the second wait would never open the barrier.
    #[test]
    fn callers_that_race_saturate_side_by_side_and_share_one_graph() {
        let slot: Slot = Arc::new(OnceLock::new());
        let both_saturating = std::sync::Barrier::new(2);
        let field = Kernel::x().sin().add(&Kernel::y());
        let request = || {
            obtain(&slot, || {
                both_saturating.wait();
                let leaves = BTreeMap::new();
                let job = Job {
                    input: BoundTerm::new(field.term()).prepare(),
                    leaves: &leaves,
                    alternatives: &[],
                };
                let mut optimizer = runtime_optimizer(bounds::fixed([16, 16]));
                job.execute_with_definitions(&mut optimizer, &[])
            })
            .expect("an admitted term")
            .saturated
        };
        let (a, b) = std::thread::scope(|scope| {
            let other = scope.spawn(request);
            (request(), other.join().expect("the other caller"))
        });
        assert!(Arc::ptr_eq(&a, &b));
        let later = obtain(&slot, || panic!("already saturated")).expect("the kept graph");
        assert!(Arc::ptr_eq(&a, &later.saturated));
    }

    #[test]
    fn repeated_bake_of_the_same_kernel_hits_the_cache() {
        // The exact regression this cache exists to close: Lattice::bake
        // calls optimize_runtime on EVERY bake of a Kernel, but real
        // callers (GlyphCache, and criterion benches that measure "the JIT
        // compile is cached, so iterations measure tabulation") bake the
        // *same* kernel repeatedly. Without caching, every one of those
        // calls re-runs full saturation from scratch — slower than not
        // optimizing at all, since the downstream JIT compile was already
        // cached and free.
        //
        // Build something big enough to land in the "classical" budget
        // (>50 nodes) with real rewriting work to do (redundant
        // sub-multiplications an FMA pass and commutativity/associativity
        // actually have to chew on), so a cold run takes measurably longer
        // than a hash lookup.
        fn build_arena() -> (ExprArena, ExprId) {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let mut acc = a.push_const(0.0);
            for k in 0..15 {
                let c = a.push_const(1.0 + k as f32 * 0.37);
                let xc = a.push_binary(OpKind::Mul, x, c);
                let yc = a.push_binary(OpKind::Mul, y, c);
                let term = a.push_binary(OpKind::Add, xc, yc);
                acc = a.push_binary(OpKind::Add, acc, term);
            }
            (a, acc)
        }

        let (a1, r1) = build_arena();
        let cold_start = std::time::Instant::now();
        let arc1 =
            optimize_runtime(a1.term(r1), crate::ir::bounds::POINT).expect("must optimize");
        let opt1 = &arc1.0;
        let cold = cold_start.elapsed();

        // A freshly built, structurally identical (but not reused) arena:
        // proves the cache keys on shape, not on the first call's identity.
        let (a2, r2) = build_arena();
        let warm_start = std::time::Instant::now();
        let arc2 =
            optimize_runtime(a2.term(r2), crate::ir::bounds::POINT).expect("must optimize");
        let opt2 = &arc2.0;
        let warm = warm_start.elapsed();

        assert_eq!(
            opt1.len(),
            opt2.len(),
            "cached and fresh optimization must agree on the result shape"
        );
        assert!(
            warm < cold / 2 || warm < std::time::Duration::from_micros(200),
            "expected the second call to hit the cache (warm {warm:?} vs cold {cold:?}) — \
             a regression here means optimize_runtime is re-saturating every bake"
        );
    }

    /// Identities of buffers referenced by reachable `Buffer` leaves.
    fn reachable_buffer_identities(
        arena: &ExprArena,
        root: ExprId,
    ) -> std::collections::BTreeSet<crate::ir::arena::BufferIdentity> {
        reachable_ids(arena, root)
            .into_iter()
            .filter_map(|n| match *n {
                ExprData::Buffer(b) => Some(arena.buffer_decl(b).id),
                _ => None,
            })
            .collect()
    }

    /// Slot order is the binding ABI: the JIT loads slot i's base pointer
    /// from the context array at i*8, and callers bind in the order the arena
    /// THEY built declared. Extraction traverses in its own order — here the
    /// root's first child reads the SECOND-declared buffer — so a rebuild
    /// that declared buffers in traversal order would silently swap the
    /// caller's two pointers and read the wrong memory.
    #[test]
    fn optimization_preserves_buffer_slot_order() {
        let mut a = ExprArena::new();
        let buf_a = a.declare_buffer(BufferDecl {
            id: crate::ir::arena::BufferIdentity::mint(),
            width: 4,
            height: 1,
        });
        let buf_b = a.declare_buffer(BufferDecl {
            id: crate::ir::arena::BufferIdentity::mint(),
            width: 8,
            height: 1,
        });
        let x = a.push_var(0);
        let y = a.push_var(1);
        let gb = a.push_gather(buf_b, x, y);
        let ga = a.push_gather(buf_a, x, y);
        let root = a.push_binary(OpKind::Add, gb, ga);

        let out = optimize_runtime(a.term(root), crate::ir::bounds::POINT)
            .expect("buffer kernel must optimize");
        let input: Vec<_> = a.buffers().iter().map(|d| d.id).collect();
        let output: Vec<_> = out.0.buffers().iter().map(|d| d.id).collect();
        assert_eq!(input, output, "slot order must survive optimization");
    }

    /// **A shift by anything but a literal `ShiftCount` is declined here,
    /// not optimized.** The graph holds a count as the shift's parameter, so
    /// it cannot hold the rest; the caller compiles the arena as written and
    /// the emitter refuses it there. A valid count beside them is the control:
    /// the same shape optimizes. Asked twice, because a decline is memoized.
    #[test]
    fn a_shift_by_no_literal_count_is_declined_and_a_valid_one_optimizes() {
        let shape = crate::ir::bounds::POINT;
        for op in [OpKind::Shl, OpKind::Shr, OpKind::Sar] {
            let shifted_by = |count: &dyn Fn(&mut ExprArena) -> ExprId| {
                let mut a = ExprArena::new();
                let x = a.push_var(0);
                let count = count(&mut a);
                let root = a.push_binary(op, x, count);
                (a, root)
            };
            let declined: [(&str, (ExprArena, ExprId)); 4] = [
                ("32", shifted_by(&|a| a.push_const(32.0))),
                ("0.5", shifted_by(&|a| a.push_const(0.5))),
                ("1 + 2", {
                    shifted_by(&|a| {
                        let (one, two) = (a.push_const(1.0), a.push_const(2.0));
                        a.push_binary(OpKind::Add, one, two)
                    })
                }),
                ("Y", shifted_by(&|a| a.push_var(1))),
            ];
            for (count, (arena, root)) in &declined {
                for ask in ["first", "memoized"] {
                    assert!(
                        optimize_runtime(arena.term(*root), shape).is_err(),
                        "{op:?} by {count}, {ask} ask: the decline must be reported"
                    );
                }
            }

            let (arena, root) = shifted_by(&|a| a.push_const(3.0));
            assert!(
                optimize_runtime(arena.term(root), shape).is_ok(),
                "{op:?} by 3 is a shift the graph holds"
            );
        }
    }

    /// One structure, two compositions: fresh buffer identities, and a
    /// uniform with a different default in each. The second gets the term
    /// back in its *own* names — its identities, its slot order, its default —
    /// never the first composition's, whose names are what the shared graph
    /// carries.
    #[test]
    fn a_second_composition_of_one_structure_keeps_its_own_names() {
        use crate::ir::arena::{BufferIdentity, UniformIdentity};

        fn composition(default: f32) -> (ExprArena, ExprId) {
            let mut a = ExprArena::new();
            let buf_a = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 4,
                height: 1,
            });
            let buf_b = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 8,
                height: 2,
            });
            let u = a.declare_uniform(UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(default),
            });
            let x = a.push_var(0);
            let y = a.push_var(1);
            let gb = a.push_gather(buf_b, x, y);
            let ga = a.push_gather(buf_a, x, y);
            let uu = a.push_uniform(u);
            let sum = a.push_binary(OpKind::Add, gb, ga);
            let root = a.push_binary(OpKind::Mul, sum, uu);
            (a, root)
        }

        let shape = crate::ir::bounds::fixed([8, 2]);
        let (first, first_root) = composition(1.5);
        let (second, second_root) = composition(-2.0);
        let out1 = optimize_runtime(first.term(first_root), shape).expect("optimizes");
        let out2 = optimize_runtime(second.term(second_root), shape).expect("optimizes");

        for (input, out) in [(&first, &out1.0), (&second, &out2.0)] {
            let want: Vec<_> = input
                .buffers()
                .iter()
                .map(|d| (d.id, d.width, d.height))
                .collect();
            let got: Vec<_> = out
                .buffers()
                .iter()
                .map(|d| (d.id, d.width, d.height))
                .collect();
            assert_eq!(
                got, want,
                "the buffer table is the caller's, in the caller's order"
            );
            let want_u: Vec<_> = input
                .uniforms()
                .iter()
                .map(|d| (d.id, d.default.map(f32::to_bits)))
                .collect();
            let got_u: Vec<_> = out
                .uniforms()
                .iter()
                .map(|d| (d.id, d.default.map(f32::to_bits)))
                .collect();
            assert_eq!(
                got_u, want_u,
                "the uniform table is the caller's, default included"
            );
        }
        assert_eq!(
            reachable_ids(&out1.0, out1.1).len(),
            reachable_ids(&out2.0, out2.1).len(),
            "one structure, one term"
        );
        assert_eq!(
            reachable_buffer_identities(&out2.0, out2.1),
            second.buffers().iter().map(|d| d.id).collect(),
            "every reachable leaf names the second composition's own memory"
        );
    }

    /// Whether any `Nary` (the `Reduce` binder) is reachable from `root`.
    // ───────────────────────────────── units ─────────────────────────────────
    use crate::ir::{Kernel, Uniform};

    /// `Σ (x·cₖ + y·cₖ)` over a few constants, with a uniform in it: a body
    /// with real rewriting to do (factoring, fusion), so an extraction has
    /// choices to make.
    fn busy_body(scale: f32) -> Kernel {
        let tint = Uniform::new(scale).kernel();
        (0..6)
            .fold(Kernel::constant(0.0), |acc, k| {
                let c = Kernel::constant(1.0 + k as f32 * 0.37);
                acc.add(&Kernel::x().mul(&c).add(&Kernel::y().mul(&c)))
            })
            .mul(&tint)
    }

    /// The optimized term's canonical form: its structure and the names in
    /// its slots.
    fn canonical_of(optimized: &(ExprArena, ExprId)) -> Canonical {
        optimized.0.term(optimized.1).canonical()
    }

    #[test]
    fn fold_jobs_do_not_reextract_selected_definitions() {
        use tiles::invocation::{LinkOracle, Protocol, RefContract};
        static JOBS: AtomicUsize = AtomicUsize::new(0);
        fn counted(job: &Job<'_>, optimizer: &mut Optimizer) -> Result<Obtained, Declined> {
            JOBS.fetch_add(1, Ordering::Relaxed);
            saturate_fresh(job, optimizer)
        }
        struct Selected(Kernel);
        impl LinkOracle for Selected {
            fn selected(&self, key: KernelKey) -> Option<&Kernel> {
                (key == self.0.term().key()).then_some(&self.0)
            }
            fn contract(&self, _: KernelKey) -> Option<RefContract> { None }
            fn protocol(&self, _: KernelKey) -> Option<Protocol> { None }
        }
        let oracle = Selected(busy_body(0.5).by_ref().add(&Kernel::x()));
        let named = oracle.0.by_ref();
        let field = Kernel::sum_over(9, |i| named.at([i.clone(), Kernel::y()])).add(&named);
        assert!(field.root().descendants().any(|n| {
            matches!(n.get(), ExprData::Apply(_)) && n.free_index().is_some()
        }));
        let program = Program::of_bound_with_oracle(BoundTerm::new(field.term()), Some(&oracle)).unwrap();
        let run = Run::new(bounds::fixed([16, 2]), counted).with_oracle(Some(&oracle));
        let (arena, root) = program.optimize(run).unwrap();
        assert!(arena.at(root).names_a_kernel());
        assert_eq!(JOBS.load(Ordering::Relaxed), 1, "only the caller needs a job");
    }

    /// **Law U at a lone unit, to the bit.** A kernel named and nothing
    /// around it: the term around the unit is the leaf, so the link puts back
    /// exactly the body's own optimization, and the two are one term — where
    /// extraction cannot differ, units change nothing.
    #[test]
    fn a_lone_named_body_optimizes_to_the_body_s_own_term() {
        let body = busy_body(0.5);
        let shape = bounds::fixed([16, 16]);
        let direct = optimize_runtime(body.term(), shape).expect("the body optimizes");
        let named = body.by_ref();
        let linked = optimize_runtime(named.term(), shape).expect("the named body optimizes");
        assert!(
            refs_reachable(linked.0.term(linked.1)).is_empty(),
            "the link leaves no reference reachable"
        );
        assert_eq!(canonical_of(&direct), canonical_of(&linked));
    }

    /// A program of several units of distinct structures, under a choice
    /// over one uniform: each unit's body differs, so each saturates.
    fn several_units() -> Kernel {
        let id = Uniform::new(1.0).kernel();
        let units: Vec<Kernel> = (0..5)
            .map(|i| {
                busy_body(0.25 + i as f32)
                    .add(&Kernel::constant(i as f32 * 3.5))
                    .by_ref()
            })
            .collect();
        units[1..]
            .iter()
            .enumerate()
            .fold(units[0].clone(), |acc, (i, u)| {
                id.lt(&Kernel::constant(1.0 + i as f32)).select(&acc, u)
            })
    }

    /// **The worker count cannot reach the program.** The same units on one
    /// worker and on four, each run saturating afresh: results land by index
    /// and the link walks the term in its own order, so the two programs are
    /// one arena, node for node and slot for slot — not merely one canonical
    /// form, which is blind to the order a link pushed nodes in.
    #[test]
    fn the_worker_count_does_not_reach_the_program() {
        let program = several_units();
        let shape = bounds::fixed([16, 16]);
        let run = |workers: usize| {
            Program::of(program.term())
                .optimize(Run {
                    shape,
                    model: SearchModel::production(),
                    oracle: None,
                    saturate: saturate_fresh,
                    workers: NonZeroUsize::new(workers).expect("a worker"),
                })
                .expect("the program optimizes")
        };
        // Each node with the positions of its edges: the data alone would
        // not tell two wirings of the same nodes apart.
        let shape = |arena: &ExprArena| {
            arena
                .dag()
                .iter()
                .map(|n| {
                    (
                        n.get().clone(),
                        n.children().map(|c| arena.id_of(c)).collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let (one, one_root) = run(1);
        let (four, four_root) = run(4);
        assert_eq!(one_root, four_root);
        assert_eq!(shape(&one), shape(&four));
        assert_eq!(one.uniforms(), four.uniforms());
        assert_eq!(one.buffers(), four.buffers());
    }

    /// A reference a derivative reaches is no unit: it is linked as written
    /// before insertion, so the chain rule runs in the graph over its body. A
    /// second reference beside it, which no `Dwrt` reaches, stays a unit.
    #[test]
    fn a_differentiated_reference_is_linked_before_insertion() {
        let differentiated = Kernel::x().mul(&Kernel::x()).add(&Kernel::constant(0.125));
        let beside = Kernel::y().mul(&Kernel::constant(2.75));
        let beside_key = beside.term().key();
        let program = differentiated.by_ref().dx().add(&beside.by_ref());
        let walked = Program::of(program.term());
        assert_eq!(
            walked.units.keys().copied().collect::<Vec<_>>(),
            vec![beside_key],
            "only the reference no Dwrt reaches is a unit"
        );
        assert_eq!(
            refs_reachable(walked.outer.term())
                .into_iter()
                .map(|r| r.key())
                .collect::<Vec<_>>(),
            vec![beside_key],
            "the differentiated one is linked into the term itself"
        );
    }

    /// **A fold index that escaped its builder is no unit.** The closure given
    /// to `Kernel::sum_over` keeps a clone of the index; interned, it is a
    /// kernel that reads an index no fold binds. Its variance is empty (a
    /// placeholder is a binder-to-be, never a coordinate), so the variance
    /// assertion alone would admit it and the unit walk would hand the e-graph
    /// an open term, as a unit. Since the index is a `Placeholder` node of its
    /// own, the refusal comes first at `KernelStore::intern`: a key names only
    /// a closed program. Law U's own check, `free_index`, stays behind it.
    #[test]
    #[should_panic(expected = "an index no fold inside it binds")]
    fn a_unit_that_reads_an_escaped_fold_index_is_refused() {
        let mut escaped = None;
        let _closed = Kernel::sum_over(2, |i| {
            escaped = Some(i.clone());
            i.clone()
        });
        let open = escaped.expect("the closure ran");
        assert!(
            open.root().variance().is_const(),
            "the premise: variance alone calls the escaped index constant"
        );

        let mut around = ExprArena::new();
        let unit = around.push_ref(crate::ir::KernelStore::intern(&open));
        let x = around.push_var(0);
        let root = around.push_binary(OpKind::Add, unit, x);
        let _refused = optimize_runtime(around.term(root), bounds::POINT);
    }

    /// Whether some fold reachable from `root` has a body that reaches
    /// `Var(var)`.
    fn a_fold_reads(arena: &ExprArena, root: ExprId, var: u8) -> bool {
        let reaches = |from: Node<'_, ExprData>| {
            let mut seen = arena.dag().side_table(false);
            let mut stack = vec![from];
            while let Some(n) = stack.pop() {
                if core::mem::replace(&mut seen[n], true) {
                    continue;
                }
                if *n == ExprData::Var(var) {
                    return true;
                }
                stack.extend(n.children());
            }
            false
        };
        reachable_ids(arena, root)
            .into_iter()
            .any(|n| match (n.get(), &*n.kids()) {
                (ExprData::Fold(_), &[init, step, ..]) => reaches(init) || reaches(step),
                _ => false,
            })
    }

    /// **A unit is hoisted out of a fold it does not read**, because the
    /// graph knows its referent's variance: `Σ_{i<8} u·i`, with `u` a named
    /// kernel of `X`, factors to `u·Σ i` and the fold no longer reads `X`.
    /// The leaf is priced 0 (`CostModel::node_op_cost`), so the hoist is
    /// chosen for the multiplications it saves, not for the unit's own
    /// cost — the trade that price states.
    #[test]
    fn a_unit_is_hoisted_out_of_a_fold_it_does_not_read() {
        let unit = Kernel::x()
            .mul(&Kernel::x())
            .add(&Kernel::constant(1.5))
            .sqrt();
        let program = Kernel::sum_over(8, |i| unit.by_ref().mul(i));
        let (out, out_root) = &*optimize_runtime(program.term(), bounds::fixed([16, 16]))
            .expect("the program optimizes");
        assert!(
            !a_fold_reads(out, *out_root, 0),
            "the unit stayed inside the fold: {}",
            out.display(*out_root)
        );
    }

    /// A unit the e-graph cannot hold is reported with its identity.
    #[test]
    fn a_declining_unit_is_identified() {
        let mut sequenced = ExprArena::new();
        let x = sequenced.push_var(0);
        let y = sequenced.push_var(1);
        let tuple = sequenced.push_nary(OpKind::Tuple, &[x, y]);
        let declines = Kernel::from_parts(sequenced, tuple);
        let declined_key = declines.term().key();
        // X·0 + Y: folds to Y, which only an optimized unit can say.
        let folds = Kernel::x().mul(&Kernel::constant(0.0)).add(&Kernel::y());
        let program = declines.by_ref().add(&folds.by_ref());
        assert_eq!(
            optimize_runtime(program.term(), bounds::POINT).err(),
            Some(OptimizationError::Admission {
                unit: Some(declined_key),
                reason: Declined::Op(OpKind::Tuple),
            })
        );
    }
}

/// Read-only probe for issue #1106: how much congruence does the production
/// e-graph MISS because `union` only enqueues the merged class itself, never
/// its parents (no e-node parent list exists — `EGraph::parent` is the
/// union-find parent, not a parents-of-a-class list)? See
/// docs/results/2026-09-02-missing-congruence.md for the measurement this
/// module produces and its verdict.
///
/// Everything here is offline: it clones the post-saturation e-graph and
/// runs a from-scratch upward-closure sweep to fixpoint on the clone. It
/// changes nothing about production `optimize_runtime` or `all_rules()`
/// ordering — this is measurement only, not the fix.
#[cfg(test)]
mod congruence_gap_probe {
    use super::*;
    use crate::search::arena_corpus::{category_of, load_arena_dump, median, percentile};
    use crate::search::egraph::rule_order::{RuleOrder, build_rule_set};
    use crate::search::egraph::{CostModel, EClassId, EGraph, ENode, RuleSet, SaturationStop};
    use crate::search::nnue::{BwdGenConfig, BwdGenerator};
    use std::path::{Path, PathBuf};

    /// Number of canonical (live) e-classes: `find(i) == i`. Distinct from
    /// `EGraph::num_classes()`, the count of ids ever minted, which never
    /// shrinks on `union`. The production minted cap is checked against that
    /// raw count, not the live one (`Limits::minted`).
    fn live_class_count(egraph: &EGraph) -> usize {
        (0..egraph.num_classes())
            .filter(|&i| egraph.find(EClassId::from_index(i)) == EClassId::from_index(i))
            .count()
    }

    /// Full upward congruence closure, offline, to fixpoint, on whatever
    /// graph is passed in (call on a `.clone()` to keep the original
    /// untouched). Each pass re-canonicalizes every live class's e-nodes
    /// through `find` and unions any two live classes whose canonicalized
    /// node forms coincide — the "walk every e-node that references a
    /// changed class" step production's `union`/`rebuild_budgeted` never
    /// performs, because no parent-of-a-class index exists. Repeats until a
    /// full pass finds zero new unions.
    ///
    /// Returns the number of NEW unions this pass performed (== the live
    /// class-count reduction, since every `union` call here merges two
    /// distinct live classes into one).
    fn full_upward_closure(egraph: &mut EGraph) -> usize {
        const MAX_PASSES: usize = 20_000;
        let mut total_unions = 0usize;
        for _pass in 0..MAX_PASSES {
            let n = egraph.num_classes();
            let mut local_memo: HashMap<ENode, EClassId> = HashMap::new();
            let mut pending: Vec<(EClassId, EClassId)> = Vec::new();
            for idx in 0..n {
                let id = EClassId::from_index(idx);
                let canon = egraph.find(id);
                if canon != id {
                    // Merged-away class: `union` moved its members to the
                    // survivor, which this loop visits under its own id.
                    continue;
                }
                for node in egraph.nodes(id).copied() {
                    // Not `EGraph::canonical_node`: this probe has always left
                    // a fold's body as stored, and the gap it counted in
                    // docs/results was measured that way.
                    let mut cnode = node;
                    match &mut cnode {
                        ENode::Op { children, .. } => {
                            for class in children.iter_mut() {
                                *class = egraph.find(*class);
                            }
                        }
                        ENode::Shift { operand, .. } | ENode::Derivative { operand, .. } => {
                            *operand = egraph.find(*operand);
                        }
                        _ => {}
                    }
                    match local_memo.get(&cnode) {
                        Some(&existing) => {
                            let existing_canon = egraph.find(existing);
                            if existing_canon != canon {
                                pending.push((canon, existing_canon));
                            }
                        }
                        None => {
                            local_memo.insert(cnode, canon);
                        }
                    }
                }
            }
            if pending.is_empty() {
                return total_unions;
            }
            for (a, b) in pending {
                let ra = egraph.find(a);
                let rb = egraph.find(b);
                if ra != rb {
                    egraph.union(ra, rb);
                    total_unions += 1;
                }
            }
        }
        panic!(
            "full_upward_closure: did not reach fixpoint in {MAX_PASSES} passes \
             (total_unions so far: {total_unions}) — either a real non-termination \
             bug or MAX_PASSES needs raising for this corpus"
        );
    }

    /// Sum of per-op latency-prior cost over the nodes reachable from `root`
    /// — the "materialized extracted arena's real cost" the rule-order
    /// harness this probe borrows its corpus from also uses (`arena_cost` in
    /// `docs/results/2026-09-01-rule-order-real-kernels.md`), not
    /// `ExtractedDAG::total_cost`, which is a TREE cost and prices a shared
    /// subterm once per use. Since #1111 `ExtractedDAG::dag_cost` is the same
    /// quantity this computes; the arena walk is kept as the independent
    /// check that they agree.
    fn arena_static_cost(model: &CostModel, arena: &ExprArena, root: ExprId) -> usize {
        let mut seen = arena.dag().side_table(false);
        let mut stack = vec![arena.at(root)];
        let mut total = 0usize;
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            let kind = match (n.get(), &*n.kids()) {
                (ExprData::Op(k), &[_] | &[_, _] | &[_, _, _]) => Some(*k),
                _ => None,
            };
            if let Some(k) = kind {
                total += model.cost(k);
            }
            stack.extend(n.children());
        }
        total
    }

    #[derive(Clone, Debug)]
    struct CongruenceRow {
        name: String,
        category: &'static str,
        rule_order: String,
        node_count: usize,
        max_minted: usize,
        stop: String,
        hit_class_cap: bool,
        live_before: usize,
        closure_unions: usize,
        live_after: usize,
        reduction_frac: f64,
        cost_before: usize,
        cost_after: usize,
        cost_change_frac: f64,
        would_avoid_cap: bool,
    }

    /// The `.arena` dumps of the real-kernel corpus, sorted, from
    /// `PIXELFLOW_CONGRUENCE_ARENA_DIR`. Every probe in this module reads
    /// the same corpus the same way; three transcriptions of this would be
    /// three chances for two probes to silently measure different kernels.
    fn arena_corpus_paths() -> Vec<PathBuf> {
        let dir = PathBuf::from(
            std::env::var("PIXELFLOW_CONGRUENCE_ARENA_DIR")
                .expect("PIXELFLOW_CONGRUENCE_ARENA_DIR must be set"),
        );
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
            .map(|e| e.expect("dir entry").path())
            .filter(|p| p.extension().map(|e| e == "arena").unwrap_or(false))
            .collect();
        paths.sort();
        assert!(
            !paths.is_empty(),
            "no .arena files found in {}",
            dir.display()
        );
        paths
    }

    /// One kernel's post-saturation e-graph, plus the numbers every probe
    /// over this corpus needs from it. Owning the graph is what lets a
    /// caller clone it and experiment.
    struct ProductionRun {
        egraph: EGraph,
        root_class: EClassId,
        node_count: usize,
        max_minted: usize,
        stop: SaturationStop,
        /// `arena_static_cost` of the extraction production would actually
        /// emit for this kernel.
        cost: usize,
        /// Nodes reachable from the extracted arena's root — the emitted
        /// kernel's size, as a second observable alongside its price. Two
        /// runs agreeing on `cost` but not on this would mean the cost
        /// model happened to tie, not that the same kernel came out.
        extracted_nodes: usize,
    }

    /// Run `Optimizer::production()` under rule order `order`, and extract.
    /// That is the production budget with `RuleSet::production()`, priced at
    /// `bounds::POINT`. It is not what `optimize_runtime` runs: the
    /// runtime tier ([`runtime_optimizer`]) adds the compiled fusions and the
    /// fold rules to that rule set and prices at the lattice's shape, so its
    /// stop reasons and costs can differ from the ones measured here. Every
    /// probe in this module goes through here, so they all measure one
    /// configuration.
    fn run_production(
        name: &str,
        order: RuleOrder,
        arena: &ExprArena,
        root: ExprId,
    ) -> ProductionRun {
        // What `optimize_runtime_uncached` hands the e-graph for a
        // term with no reference: the arena as written (`expand_refs` is the
        // identity on it; a corpus arena holds none, and one that did is
        // measured here whole rather than unit by unit, as production would
        // optimize it). `LowerDwrt` runs after saturation —
        // a `Dwrt` is a thing the rule set knows, and legalization is the
        // fallback for what it declined — so lowering here would measure a
        // pipeline that no longer exists. `Reduce` needs no such fallback any
        // more (stage 2c): the graph reasons about it directly and a
        // surviving one is legal all the way to codegen.
        let (arena, root) = crate::ir::passes::expand_refs_owned(arena, root);
        let node_count = crate::search::egraph::inserted_class_count(arena.term(root));

        // `Optimizer::production()` bundles `RuleSet::production()`,
        // `Budget::Production` (the tier `config_for_input` picks from the
        // inserted class count), `CostModel::latency_prior` at point pricing,
        // and the extractor. `order` swaps only the rule set. The term is
        // inserted with the runtime vocabulary, but the runtime tier's extra
        // rules (the compiled fusions and the fold rules) are not in either
        // set.
        let mut optimizer = match order {
            RuleOrder::Production => Optimizer::production(),
            other => Optimizer::production().rules(RuleSet::new(build_rule_set(other))),
        };
        let mut egraph = optimizer.egraph();
        let root_class = insert(
            arena.term(root),
            &mut egraph,
            crate::search::egraph::Vocabulary::Runtime,
        )
        .unwrap_or_else(|e| panic!("{name}: insert declined ({e:?})"));

        let optimized = optimizer.run(&mut egraph, root_class);
        let max_minted = optimized.stats.limits.minted;

        let model = CostModel::latency_prior();
        let (extracted, extracted_root) = optimized.to_arena(&egraph, root_class);
        let cost = arena_static_cost(&model, &extracted, extracted_root);
        let extracted_nodes = reachable_ids(&extracted, extracted_root).len();

        ProductionRun {
            egraph: egraph.into_graph(),
            root_class,
            node_count,
            max_minted,
            stop: optimized.stats.stop,
            cost,
            extracted_nodes,
        }
    }

    /// Run the production regime under rule order `order`, then measure the
    /// offline upward-closure gap on a clone.
    fn measure_one(
        name: &str,
        category: &'static str,
        order: RuleOrder,
        arena: &ExprArena,
        root: ExprId,
    ) -> CongruenceRow {
        let ProductionRun {
            egraph,
            root_class,
            node_count,
            max_minted,
            stop,
            cost: cost_before,
            ..
        } = run_production(name, order, arena, root);
        let hit_class_cap = stop == SaturationStop::MintedCap;
        let live_before = live_class_count(&egraph);
        let model = CostModel::latency_prior();

        // The offline upward-closure pass runs on a CLONE — production's own
        // e-graph (and `optimized.stats` above) is untouched.
        let mut closure_graph = egraph.clone();
        let closure_unions = full_upward_closure(&mut closure_graph);
        let live_after = live_class_count(&closure_graph);

        let root_class_closed = closure_graph.find(root_class);
        let dag_after = crate::search::egraph::extract::extract_dag_scoped(
            &closure_graph,
            root_class_closed,
            &model,
            bounds::POINT,
        );
        let (extracted_after, extracted_after_root) = dag_after.to_arena(closure_graph.as_frozen());
        let cost_after = arena_static_cost(&model, &extracted_after, extracted_after_root);

        let reduction_frac = if live_before > 0 {
            closure_unions as f64 / live_before as f64
        } else {
            0.0
        };
        let cost_change_frac = if cost_before > 0 {
            (cost_after as f64 - cost_before as f64) / cost_before as f64
        } else {
            0.0
        };
        let would_avoid_cap = hit_class_cap && live_after < max_minted;

        CongruenceRow {
            name: name.to_string(),
            category,
            rule_order: order.to_string(),
            node_count,
            max_minted,
            stop: format!("{stop:?}"),
            hit_class_cap,
            live_before,
            closure_unions,
            live_after,
            reduction_frac,
            cost_before,
            cost_after,
            cost_change_frac,
            would_avoid_cap,
        }
    }

    /// THE measurement (issue #1106): for the 204-real-kernel corpus (the
    /// #1101 shader/psychedelic/cell-grid/glyph dumps, reused verbatim —
    /// `PIXELFLOW_CONGRUENCE_ARENA_DIR` points at a directory produced by
    /// running the three `dump_*` `#[ignore]`d tests those dumpers live in)
    /// plus a size-stratified synthetic corpus from `BwdGenerator`, measure
    /// how much congruence the production e-graph misses under
    /// `all_rules()`'s production order, and how much of that is the H-b
    /// rule-order confound on a handful of the real kernels.
    ///
    /// Read-only: never changes `union`, `rebuild_budgeted`, or `all_rules()`
    /// order. Writes docs/results/2026-09-02-missing-congruence.{md,csv,json}.
    #[test]
    #[ignore = "offline measurement: PIXELFLOW_CONGRUENCE_ARENA_DIR=<dir of .arena dumps> cargo test -p pixelflow-search --release --lib -- --ignored missing_congruence_measurement"]
    fn missing_congruence_measurement() {
        let paths = arena_corpus_paths();
        eprintln!("congruence probe: {} real-kernel arena dumps", paths.len());

        let mut rows: Vec<CongruenceRow> = Vec::new();
        for path in &paths {
            let (name, arena, root) = load_arena_dump(path);
            let category = category_of(&path.file_name().unwrap().to_string_lossy());
            rows.push(measure_one(
                &name,
                category,
                RuleOrder::Production,
                &arena,
                root,
            ));
        }
        let real_kernel_count = rows.len();

        // H-b, cheap: does the MISSING-congruence count differ between
        // production order and numeric-first order, on a handful of real
        // kernels (one from each category present)?
        let mut hb_rows: Vec<CongruenceRow> = Vec::new();
        for prefix in [
            "cellgrid_80x24_d1",
            "shader_",
            "psychedelic",
            "glyph16_U0041",
        ] {
            if let Some(path) = paths
                .iter()
                .find(|p| p.file_name().unwrap().to_string_lossy().starts_with(prefix))
            {
                let (name, arena, root) = load_arena_dump(path);
                let category = category_of(&path.file_name().unwrap().to_string_lossy());
                hb_rows.push(measure_one(
                    &format!("{name} [production]"),
                    category,
                    RuleOrder::Production,
                    &arena,
                    root,
                ));
                hb_rows.push(measure_one(
                    &format!("{name} [numeric-first]"),
                    category,
                    RuleOrder::NumericFirst,
                    &arena,
                    root,
                ));
            }
        }

        // Synthetic classical corpus: size-stratified via BwdGenerator's
        // max_depth, ~200 samples (5 depth bands x 40 seeds), using the
        // UNOPTIMIZED (junkified) form — the realistic pre-optimization
        // shape the same generator mints for extraction-head training data.
        let templates = crate::search::egraph::collect_rule_templates();
        for &max_depth in &[3usize, 5, 7, 9, 11] {
            for seed in 0u64..40 {
                let config = BwdGenConfig {
                    max_depth,
                    ..Default::default()
                };
                let mut generator = BwdGenerator::new(
                    seed.wrapping_add(max_depth as u64 * 10_000),
                    config,
                    templates.clone(),
                );
                let pair = generator.generate_arena();
                let name = format!("synth_d{max_depth}_s{seed}");
                rows.push(measure_one(
                    &name,
                    "synthetic",
                    RuleOrder::Production,
                    &pair.arena,
                    pair.unoptimized,
                ));
            }
        }
        let synthetic_count = rows.len() - real_kernel_count;
        eprintln!("congruence probe: {synthetic_count} synthetic classical expressions");

        // ---- Aggregate stats ----
        let all_reduction_frac: Vec<f64> = rows.iter().map(|r| r.reduction_frac).collect();
        let all_cost_change_frac: Vec<f64> = rows.iter().map(|r| r.cost_change_frac).collect();
        let total_closure_unions: usize = rows.iter().map(|r| r.closure_unions).sum();
        let total_live_before: usize = rows.iter().map(|r| r.live_before).sum();
        let class_reduction_frac_overall = if total_live_before > 0 {
            total_closure_unions as f64 / total_live_before as f64
        } else {
            0.0
        };
        let cap_hit_rows: Vec<&CongruenceRow> = rows.iter().filter(|r| r.hit_class_cap).collect();
        let cap_hit_count = cap_hit_rows.len();
        let would_avoid_cap_count = rows.iter().filter(|r| r.would_avoid_cap).count();

        let mut capped_reduction: Vec<f64> =
            cap_hit_rows.iter().map(|r| r.reduction_frac).collect();
        let mut uncapped_reduction: Vec<f64> = rows
            .iter()
            .filter(|r| !r.hit_class_cap)
            .map(|r| r.reduction_frac)
            .collect();
        let mut capped_cost_change: Vec<f64> =
            cap_hit_rows.iter().map(|r| r.cost_change_frac).collect();
        let mut uncapped_cost_change: Vec<f64> = rows
            .iter()
            .filter(|r| !r.hit_class_cap)
            .map(|r| r.cost_change_frac)
            .collect();

        let report = CongruenceReport {
            real_kernel_count,
            synthetic_count,
            additional_unions: total_closure_unions,
            frac_of_classes: class_reduction_frac_overall,
            median_class_reduction_frac: median(&mut all_reduction_frac.clone()),
            median_cost_change_frac: median(&mut all_cost_change_frac.clone()),
            would_avoid_cap: would_avoid_cap_count,
            cap_hits: cap_hit_count,
            rows,
            hb_rows,
        };
        let CongruenceReport { rows, hb_rows, .. } = &report;

        eprintln!("=== headline numbers ===");
        eprintln!(
            "(1) additional unions found by closure: {} \
             ({:.2}% of live classes, pooled)",
            report.additional_unions,
            report.frac_of_classes * 100.0
        );
        eprintln!(
            "(2) median per-kernel live-class-count reduction: {:.2}%",
            report.median_class_reduction_frac * 100.0
        );
        eprintln!(
            "(3) median extracted-cost change after closure: {:.3}%",
            report.median_cost_change_frac * 100.0
        );
        eprintln!(
            "(4) kernels that hit the class cap that would NOT have with closure: \
             {} / {} cap-hits ({} total kernels)",
            report.would_avoid_cap,
            report.cap_hits,
            rows.len()
        );
        eprintln!(
            "(5a) MintedCap-stopped: median class reduction {:.2}%, median cost change {:.3}% (n={})",
            median(&mut capped_reduction) * 100.0,
            median(&mut capped_cost_change) * 100.0,
            cap_hit_count
        );
        eprintln!(
            "(5b) not MintedCap-stopped: median class reduction {:.2}%, median cost change {:.3}% (n={})",
            median(&mut uncapped_reduction) * 100.0,
            median(&mut uncapped_cost_change) * 100.0,
            rows.len() - cap_hit_count
        );
        for (label, rows) in [("production", rows), ("H-b sample", hb_rows)] {
            for r in rows
                .iter()
                .filter(|r| hb_rows.iter().any(|h| h.name.starts_with(&r.name)))
            {
                eprintln!(
                    "  H-b [{label}] {}: order={} closure_unions={} live_before={}",
                    r.name, r.rule_order, r.closure_unions, r.live_before
                );
            }
        }

        // ---- Write docs/results/2026-09-02-missing-congruence.{csv,json,md} ----
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("pixelflow-search has a parent directory");
        let results_dir = repo_root.join("docs/results");
        std::fs::create_dir_all(&results_dir).expect("create docs/results");

        write_csv(
            &results_dir.join("2026-09-02-missing-congruence.csv"),
            rows,
            hb_rows,
        );
        write_json(
            &results_dir.join("2026-09-02-missing-congruence.json"),
            rows,
            hb_rows,
            real_kernel_count,
            synthetic_count,
        );
        report.write_md(&results_dir.join("2026-09-02-missing-congruence.md"));

        eprintln!(
            "wrote docs/results/2026-09-02-missing-congruence.{{md,csv,json}} ({} real + {} synthetic rows)",
            real_kernel_count, synthetic_count
        );
    }

    /// One kernel's production-regime numbers under one build of
    /// `rebuild_budgeted` — the unit the write-back A/B diffs.
    #[derive(Clone, Debug)]
    struct RepairRow {
        name: String,
        category: &'static str,
        node_count: usize,
        stop: String,
        /// Raw `classes.len()` — allocations, which `union` never reclaims.
        classes_raw: usize,
        /// Canonical classes only (`find(i) == i`).
        live_classes: usize,
        /// E-nodes reachable through `find`, i.e. summed over canonical
        /// classes only. THIS is what orphaning subtracts from: a node
        /// written back to a merged-away slot still occupies memory but is
        /// invisible to `nodes()`, to matching, and to extraction.
        reachable_nodes: usize,
        /// E-nodes stranded in non-canonical slots. Zero is the invariant
        /// the write-back fix restores; every one of these is an extraction
        /// alternative the graph proved and then lost.
        orphaned_nodes: usize,
        /// `arena_static_cost` under `CostModel::latency_prior()` of the
        /// extraction production would emit.
        cost: usize,
        /// Node count of that same extraction — the emitted kernel's size.
        extracted_nodes: usize,
    }

    /// E-nodes counted by `node_count` (minted and not retired) that no
    /// canonical class lists. 0 is the membership law, which the member store
    /// keeps by writing back only to the class an item is in now
    /// (`Columns::write_back`).
    fn orphaned_node_count(egraph: &EGraph) -> usize {
        egraph.node_count() - reachable_node_count(egraph)
    }

    /// Sum of e-nodes over canonical classes — everything still reachable
    /// through the public `nodes()`/`tags()` API.
    fn reachable_node_count(egraph: &EGraph) -> usize {
        (0..egraph.num_classes())
            .filter(|&i| egraph.find(EClassId::from_index(i)) == EClassId::from_index(i))
            .map(|i| egraph.nodes(EClassId::from_index(i)).count())
            .sum()
    }

    /// Blast radius of the `rebuild_budgeted` write-back fix: for every
    /// kernel in the real-kernel corpus, the production regime's extracted
    /// cost under `CostModel::latency_prior()` plus the graph-shape numbers
    /// that explain any change.
    ///
    /// **The measurement is a diff of two runs of this same test** — one on
    /// a tree whose write-back targets `self.find(id)` (fixed) and one on a
    /// tree whose write-back targets `id` (the orphaning bug). The two
    /// behaviours deliberately cannot coexist in one binary: a runtime
    /// switch would mean keeping the bug alive in production code to
    /// measure it. Procedure and result:
    /// `docs/results/2026-09-02-rebuild-writeback-orphan.md`.
    ///
    /// `orphaned_nodes` is the direct observable and needs no diff at all —
    /// it is 0 for every kernel iff the write-back is correct.
    #[test]
    #[ignore = "offline measurement: PIXELFLOW_CONGRUENCE_ARENA_DIR=<dir of .arena dumps> PIXELFLOW_REPAIR_WRITEBACK_OUT=<csv> cargo test -p pixelflow-search --release --lib -- --ignored repair_writeback_blast_radius --nocapture"]
    fn repair_writeback_blast_radius() {
        let out = PathBuf::from(
            std::env::var("PIXELFLOW_REPAIR_WRITEBACK_OUT")
                .expect("PIXELFLOW_REPAIR_WRITEBACK_OUT must be set"),
        );
        let paths = arena_corpus_paths();

        let mut rows: Vec<RepairRow> = Vec::new();
        for path in &paths {
            let (name, arena, root) = load_arena_dump(path);
            let category = category_of(&path.file_name().unwrap().to_string_lossy());
            let run = run_production(&name, RuleOrder::Production, &arena, root);
            rows.push(RepairRow {
                name,
                category,
                node_count: run.node_count,
                stop: format!("{:?}", run.stop),
                classes_raw: run.egraph.num_classes(),
                live_classes: live_class_count(&run.egraph),
                reachable_nodes: reachable_node_count(&run.egraph),
                orphaned_nodes: orphaned_node_count(&run.egraph),
                cost: run.cost,
                extracted_nodes: run.extracted_nodes,
            });
        }

        let total_orphaned: usize = rows.iter().map(|r| r.orphaned_nodes).sum();
        let kernels_with_orphans = rows.iter().filter(|r| r.orphaned_nodes > 0).count();
        let total_reachable: usize = rows.iter().map(|r| r.reachable_nodes).sum();
        let total_cost: usize = rows.iter().map(|r| r.cost).sum();
        eprintln!(
            "repair write-back probe: {} kernels, {total_orphaned} orphaned e-nodes \
             across {kernels_with_orphans} kernels ({:.4}% of {total_reachable} reachable), \
             pooled extracted cost {total_cost}",
            rows.len(),
            if total_reachable > 0 {
                total_orphaned as f64 / total_reachable as f64 * 100.0
            } else {
                0.0
            },
        );

        use std::fmt::Write as _;
        let mut csv = String::new();
        writeln!(
            csv,
            "name,category,node_count,stop,classes_raw,live_classes,\
             reachable_nodes,orphaned_nodes,cost,extracted_nodes"
        )
        .unwrap();
        for r in &rows {
            writeln!(
                csv,
                "{},{},{},{},{},{},{},{},{},{}",
                csv_escape(&r.name),
                r.category,
                r.node_count,
                r.stop,
                r.classes_raw,
                r.live_classes,
                r.reachable_nodes,
                r.orphaned_nodes,
                r.cost,
                r.extracted_nodes,
            )
            .unwrap();
        }
        std::fs::write(&out, csv).unwrap_or_else(|e| panic!("write {}: {e}", out.display()));
        eprintln!("wrote {}", out.display());
    }

    /// The invariant the write-back fix restores, asserted on the real
    /// corpus rather than on a hand-built graph: after production
    /// saturation, no e-node may sit in a class `find` no longer routes to.
    /// Every node is a member of `find` of its id or retired, so this holds by
    /// construction; the test checks it at corpus scale.
    ///
    /// This is the corpus-scale complement to
    /// `rebuild_budgeted_does_not_orphan_nodes_when_current_class_is_merged_away`:
    /// that test proves the mechanism, this one proves it does not happen
    /// anywhere in the kernels production actually compiles.
    #[test]
    #[ignore = "corpus invariant, needs the arena dumps: PIXELFLOW_CONGRUENCE_ARENA_DIR=<dir of .arena dumps> cargo test -p pixelflow-search --release --lib -- --ignored saturation_strands_no_enodes"]
    fn saturation_strands_no_enodes() {
        for path in &arena_corpus_paths() {
            let (name, arena, root) = load_arena_dump(path);
            let run = run_production(&name, RuleOrder::Production, &arena, root);
            assert_eq!(
                orphaned_node_count(&run.egraph),
                0,
                "{name}: production saturation stranded e-nodes in merged-away \
                 classes — rebuild_budgeted wrote back to `id` instead of `find(id)`"
            );
        }
    }

    fn write_csv(path: &Path, rows: &[CongruenceRow], hb_rows: &[CongruenceRow]) {
        use std::fmt::Write as _;
        let mut out = String::new();
        writeln!(
            out,
            "name,category,rule_order,node_count,max_classes,stop,hit_class_cap,\
             live_before,closure_unions,live_after,reduction_frac,cost_before,\
             cost_after,cost_change_frac,would_avoid_cap"
        )
        .unwrap();
        for r in rows.iter().chain(hb_rows.iter()) {
            writeln!(
                out,
                "{},{},{},{},{},{},{},{},{},{},{:.6},{},{},{:.6},{}",
                csv_escape(&r.name),
                r.category,
                r.rule_order,
                r.node_count,
                r.max_minted,
                r.stop,
                r.hit_class_cap,
                r.live_before,
                r.closure_unions,
                r.live_after,
                r.reduction_frac,
                r.cost_before,
                r.cost_after,
                r.cost_change_frac,
                r.would_avoid_cap,
            )
            .unwrap();
        }
        std::fs::write(path, out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    }

    fn csv_escape(s: &str) -> String {
        if s.contains(',') || s.contains('"') {
            format!("\"{}\"", s.replace('"', "\"\""))
        } else {
            s.to_string()
        }
    }

    fn json_escape(s: &str) -> String {
        s.replace('\\', "\\\\").replace('"', "\\\"")
    }

    fn row_json(r: &CongruenceRow) -> String {
        format!(
            "{{\"name\":\"{}\",\"category\":\"{}\",\"rule_order\":\"{}\",\"node_count\":{},\
             \"max_classes\":{},\"stop\":\"{}\",\"hit_class_cap\":{},\"live_before\":{},\
             \"closure_unions\":{},\"live_after\":{},\"reduction_frac\":{:.6},\
             \"cost_before\":{},\"cost_after\":{},\"cost_change_frac\":{:.6},\
             \"would_avoid_cap\":{}}}",
            json_escape(&r.name),
            r.category,
            r.rule_order,
            r.node_count,
            r.max_minted,
            r.stop,
            r.hit_class_cap,
            r.live_before,
            r.closure_unions,
            r.live_after,
            r.reduction_frac,
            r.cost_before,
            r.cost_after,
            r.cost_change_frac,
            r.would_avoid_cap,
        )
    }

    fn write_json(
        path: &Path,
        rows: &[CongruenceRow],
        hb_rows: &[CongruenceRow],
        real_kernel_count: usize,
        synthetic_count: usize,
    ) {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"real_kernel_count\": {real_kernel_count},\n  \"synthetic_count\": {synthetic_count},\n"
        ));
        out.push_str("  \"rows\": [\n");
        for (i, r) in rows.iter().enumerate() {
            out.push_str("    ");
            out.push_str(&row_json(r));
            if i + 1 < rows.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("  ],\n  \"rule_order_hb_rows\": [\n");
        for (i, r) in hb_rows.iter().enumerate() {
            out.push_str("    ");
            out.push_str(&row_json(r));
            if i + 1 < hb_rows.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("  ]\n}\n");
        std::fs::write(path, out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    }

    /// The measurement's rows and its headline numbers.
    struct CongruenceReport {
        rows: Vec<CongruenceRow>,
        hb_rows: Vec<CongruenceRow>,
        real_kernel_count: usize,
        synthetic_count: usize,
        /// Unions closure finds, pooled over every kernel.
        additional_unions: usize,
        /// The share of the pooled live classes those unions remove.
        frac_of_classes: f64,
        median_class_reduction_frac: f64,
        median_cost_change_frac: f64,
        /// Kernels that hit the class cap and would not have with closure.
        would_avoid_cap: usize,
        cap_hits: usize,
    }

    impl CongruenceReport {
        fn write_md(&self, path: &Path) {
            let Self {
                rows,
                hb_rows,
                real_kernel_count,
                synthetic_count,
                additional_unions,
                frac_of_classes,
                median_class_reduction_frac,
                median_cost_change_frac,
                would_avoid_cap,
                cap_hits,
            } = self;
            use std::fmt::Write as _;
            let mut out = String::new();
            writeln!(out, "# Missing congruence measurement (issue #1106)\n").unwrap();
            writeln!(
                out,
                "Read-only offline probe: after saturation under \
             `Optimizer::production()` (the production budget with \
             `RuleSet::production()`, priced at a point), clone the e-graph and \
             run a full upward-congruence-closure sweep to fixpoint. Reports how \
             much congruence that run's `union`/`rebuild_budgeted` missed \
             because no e-node parent list exists. The runtime tier \
             (`optimize_runtime`) also has the compiled fusions and the fold \
             rules and prices at the lattice's shape, so its numbers can \
             differ.\n"
            )
            .unwrap();
            writeln!(
                out,
                "Corpus: {real_kernel_count} real kernels (12 shader_bench ports, 1 \
             psychedelic shader, 3 packed cell-grid geometries at the sizes \
             core-term actually compiles, 190 glyph arenas across both display \
             densities) + {synthetic_count} size-stratified synthetic classical \
             expressions (`BwdGenerator`, max_depth in {{3,5,7,9,11}}, 40 seeds \
             each, unoptimized/junkified form).\n"
            )
            .unwrap();

            writeln!(out, "## The five numbers\n").unwrap();
            writeln!(
                out,
                "1. **Additional unions closure finds**: {additional_unions} total \
             (pooled across all {} kernels), {:.2}% of the pooled live-class count.",
                rows.len(),
                frac_of_classes * 100.0
            )
            .unwrap();
            writeln!(
                out,
                "2. **Median per-kernel live-class-count reduction**: {:.2}%",
                median_class_reduction_frac * 100.0
            )
            .unwrap();
            writeln!(
                out,
                "3. **Median extracted-cost change after closure** (latency_prior, \
             positive = closure found a CHEAPER extraction): {:.3}%",
                -median_cost_change_frac * 100.0
            )
            .unwrap();
            let cap_pct = if *cap_hits > 0 {
                100.0 * *would_avoid_cap as f64 / *cap_hits as f64
            } else {
                0.0
            };
            writeln!(
                out,
                "4. **Kernels that hit the 5,000-class cap that would NOT have with \
             closure**: {would_avoid_cap} / {cap_hits} cap-hit \
             kernels ({cap_pct:.1}%) — this is the number H-a asked for. Caveat: \
             this compares the CLOSURE's live-class count (a lower-bound proxy \
             for what an eagerly-congruent search would have allocated) against \
             the cap, on the frozen post-cap node set; it is not a re-simulation \
             of search under an eager-congruence fix."
            )
            .unwrap();

            writeln!(out, "\n## Split by MintedCap-stopped\n").unwrap();
            writeln!(out, "| | n | median class reduction | median cost change |").unwrap();
            writeln!(out, "|---|---|---|---|").unwrap();
            let cap_rows: Vec<&CongruenceRow> = rows.iter().filter(|r| r.hit_class_cap).collect();
            let noncap_rows: Vec<&CongruenceRow> =
                rows.iter().filter(|r| !r.hit_class_cap).collect();
            let mut cap_red: Vec<f64> = cap_rows.iter().map(|r| r.reduction_frac).collect();
            let mut cap_cost: Vec<f64> = cap_rows.iter().map(|r| r.cost_change_frac).collect();
            let mut noncap_red: Vec<f64> = noncap_rows.iter().map(|r| r.reduction_frac).collect();
            let mut noncap_cost: Vec<f64> =
                noncap_rows.iter().map(|r| r.cost_change_frac).collect();
            writeln!(
                out,
                "| MintedCap-stopped | {} | {:.2}% | {:.3}% |",
                cap_rows.len(),
                median(&mut cap_red) * 100.0,
                median(&mut cap_cost) * 100.0
            )
            .unwrap();
            writeln!(
                out,
                "| not MintedCap-stopped | {} | {:.2}% | {:.3}% |",
                noncap_rows.len(),
                median(&mut noncap_red) * 100.0,
                median(&mut noncap_cost) * 100.0
            )
            .unwrap();

            writeln!(out, "\n## By category\n").unwrap();
            writeln!(
            out,
            "| category | n | median class reduction | p90 class reduction | median cost change |"
        )
        .unwrap();
            writeln!(out, "|---|---|---|---|---|").unwrap();
            for cat in ["cellgrid", "shader", "psychedelic", "glyph", "synthetic"] {
                let cat_rows: Vec<&CongruenceRow> =
                    rows.iter().filter(|r| r.category == cat).collect();
                if cat_rows.is_empty() {
                    continue;
                }
                let mut red: Vec<f64> = cat_rows.iter().map(|r| r.reduction_frac).collect();
                let mut red2 = red.clone();
                let mut cost: Vec<f64> = cat_rows.iter().map(|r| r.cost_change_frac).collect();
                writeln!(
                    out,
                    "| {cat} | {} | {:.2}% | {:.2}% | {:.3}% |",
                    cat_rows.len(),
                    median(&mut red) * 100.0,
                    percentile(&mut red2, 90.0) * 100.0,
                    median(&mut cost) * 100.0
                )
                .unwrap();
            }

            writeln!(
                out,
                "\n## H-b: does rule order change the missing-congruence count?\n"
            )
            .unwrap();
            writeln!(
                out,
                "Cheap check on one kernel per category present: production `all_rules()` \
             order vs. the pinned numeric-first static reorder \
             (`docs/results/2026-09-01-rule-order-real-kernels.md`'s `NUMERIC_FIRST_ORDER`), \
             same production budget, same offline closure.\n"
            )
            .unwrap();
            writeln!(
            out,
            "| kernel | order | live_before | closure_unions | reduction_frac | cost_change_frac |"
        )
        .unwrap();
            writeln!(out, "|---|---|---|---|---|---|").unwrap();
            for r in hb_rows {
                writeln!(
                    out,
                    "| {} | {} | {} | {} | {:.2}% | {:.3}% |",
                    r.name,
                    r.rule_order,
                    r.live_before,
                    r.closure_unions,
                    r.reduction_frac * 100.0,
                    r.cost_change_frac * 100.0
                )
                .unwrap();
            }
            writeln!(
                out,
                "\nIf `closure_unions` (or `reduction_frac`) differs materially between the \
             two orders for the SAME kernel, the order that looks better in \
             #1101/#1088 may simply be the one that stumbles into more congruence \
             by construction — reframing those results as partially measuring this \
             gap rather than a pure rule-order effect."
            )
            .unwrap();

            writeln!(out, "\n## Raw data\n").unwrap();
            writeln!(
                out,
                "See `2026-09-02-missing-congruence.csv` / `.json` for every kernel's row."
            )
            .unwrap();

            std::fs::write(path, out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
        }
    }
}

#[cfg(test)]
pub(crate) mod production_telemetry {
    use super::*;
    pub(crate) use crate::search::arena_corpus::load_arena_dump as load_arena;
    use crate::search::egraph::{Budget, CostModel, Optimizer, SaturationConfig, SaturationStop};
    use std::fmt::Write as _;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    const DIR_VAR: &str = "PIXELFLOW_TELEMETRY_DIR";
    const OUT_VAR: &str = "PIXELFLOW_TELEMETRY_OUT";
    const REF_MULT_VAR: &str = "PIXELFLOW_TELEMETRY_REF_MULT";
    const KERNEL_CEILING_VAR: &str = "PIXELFLOW_TELEMETRY_KERNEL_CEILING_S";
    /// Generous-run multiplier over the production tier's iteration cap
    /// (and, for the cap-lifted run, its class cap), mirroring the Guide
    /// registration's "unguided-at-4B" comparison.
    const DEFAULT_REF_MULT: usize = 4;
    /// Per-KERNEL wall-clock safety ceiling shared by the two generous runs.
    /// Exceeding `Optimizer::hard_ceiling` panics rather than returning a
    /// stop reason.
    const DEFAULT_KERNEL_CEILING_S: u64 = 1200;

    fn env_required(var: &str) -> String {
        std::env::var(var).unwrap_or_else(|e| panic!("{var} must be set ({e})"))
    }

    /// Latency-prior cost of the arena the JIT would actually execute: the
    /// per-op table summed over every reachable operation once (DAG cost;
    /// leaves are free, as in `CostModel::node_op_cost`). This is the
    /// quality metric — NOT `ExtractedDAG::total_cost`, which is a TREE cost
    /// and pays a shared subterm once per use. `ExtractedDAG::dag_cost`
    /// (#1111) is this same number read off the choices instead of the
    /// materialized arena; this walk stays as the independent check.
    fn arena_cost(arena: &ExprArena, root: ExprId, costs: &CostModel) -> usize {
        let mut seen = arena.dag().side_table(false);
        let mut stack = vec![arena.at(root)];
        let mut total = 0usize;
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            let kind = match (n.get(), &*n.kids()) {
                (
                    ExprData::Var(_)
                    | ExprData::Const(_)
                    | ExprData::Buffer(_)
                    | ExprData::Uniform(_),
                    _,
                ) => None,
                (ExprData::Op(k), &[_] | &[_, _] | &[_, _, _]) => Some(*k),
                // A fold survives extraction now; the legalizer unrolls it
                // afterwards, and this walk prices the node it is.
                (ExprData::Fold(_), _) => Some(OpKind::Reduce),
                (other, _) => {
                    panic!("extracted arena contains {other:?}")
                }
            };
            if let Some(k) = kind {
                assert_ne!(k, OpKind::Dwrt, "Dwrt survived extraction");
                total += costs.cost(k);
            }
            stack.extend(n.children());
        }
        total
    }

    struct Run {
        stop: SaturationStop,
        iterations: usize,
        total_unions: usize,
        classes_after: usize,
        applications: usize,
        journal_unions: usize,
        elapsed: Duration,
        cost: usize,
        dp_cost: u64,
        extracted_nodes: usize,
    }

    impl Run {
        /// The budget-independent trajectory signature: two runs of the same
        /// arena that were never cut differently agree on all of these.
        fn signature(&self) -> (usize, usize, usize, usize, usize) {
            (
                self.iterations,
                self.total_unions,
                self.classes_after,
                self.applications,
                self.cost,
            )
        }
    }

    /// Insert, saturate under `Optimizer::production()` and extract, with the
    /// caps as parameters so the same function runs the production tier's
    /// caps and both generous runs. The caller lowers `Dwrt` and reads the
    /// tier's caps from `config_for_node_count` once, since neither depends on
    /// the budget. The rule set is `RuleSet::production()` and pricing is at
    /// a point: the runtime tier's compiled fusions, fold rules and lattice
    /// pricing are not part of this run.
    fn run(
        arena: &ExprArena,
        root: ExprId,
        max_iterations: usize,
        max_minted: usize,
        timeout: Duration,
    ) -> Run {
        // Driven through `Optimizer` — the one entry point production itself
        // uses since #1108 — with `Budget::Explicit` so the caps stay
        // parameters, which this measurement varies between its production
        // and generous regimes.
        //
        // The pre-#1108 version asserted `ExtractionPolicy::Static` here, to
        // stop a stray `PIXELFLOW_NNUE_WEIGHTS` from silently changing what
        // was being measured. `env_extraction_policy` no longer exists and
        // production has no env-driven policy path, so there is nothing left
        // to guard: `Optimizer::production()` IS the static latency prior.
        let mut optimizer = Optimizer::production()
            .budget(Budget::Explicit {
                iterations: max_iterations,
                minted: max_minted,
                applications: None,
            })
            // The journal is chosen when the graph is built, and this harness
            // reports its union count: it asks for one.
            .observe(Some(Box::new(crate::search::egraph::KeepJournal)))
            .hard_ceiling(timeout);

        let mut egraph = optimizer.egraph();
        let root_class = insert(
            arena.term(root),
            &mut egraph,
            crate::search::egraph::Vocabulary::Runtime,
        )
        .expect("production arena must be e-graph representable (no Param/Nary)");

        let started = Instant::now();
        let optimized = optimizer.run(&mut egraph, root_class);
        let elapsed = started.elapsed();

        let (extracted, extracted_root) = optimized.to_arena(&egraph, root_class);

        let costs = CostModel::latency_prior();
        // The DP's own objective value for the term it returned: a TREE cost,
        // so sharing is not priced and the number is not comparable with
        // `arena_cost` below (which is the DAG cost the kernel pays). Since
        // #1111 the optimizer reports it directly from the settled term,
        // so this column no longer needs a second extraction to recover it —
        // and no longer carries the pre-repair inflation that made it
        // describe a term other than the one extracted.
        let dp_cost = optimized.cost.tree;

        Run {
            stop: optimized.stats.stop,
            iterations: optimized.stats.iterations,
            total_unions: optimized.stats.unions,
            classes_after: optimized.stats.classes,
            applications: optimized.stats.applications as usize,
            journal_unions: egraph.journal().union_count(),
            elapsed,
            cost: arena_cost(&extracted, extracted_root, &costs),
            dp_cost,
            extracted_nodes: reachable_ids(&extracted, extracted_root).len(),
        }
    }

    fn tier_name(config: &SaturationConfig) -> &'static str {
        match config.max_iterations {
            20 => "blitz",
            50 => "rapid",
            100 => "classical",
            other => panic!("unknown tier with max_iterations={other}"),
        }
    }

    /// Production's cost over a generous run's, as a percentage. `None` when
    /// both costs are zero (the 1-node space glyph: 0/0 is undefined, not 0%).
    fn loss_pct(prod: &Run, generous: &Run) -> Option<f64> {
        if generous.cost == 0 {
            assert_eq!(
                prod.cost, 0,
                "generous run extracted cost 0 but production did not"
            );
            return None;
        }
        Some((prod.cost as f64 - generous.cost as f64) / generous.cost as f64 * 100.0)
    }

    fn fmt_opt(v: Option<f64>) -> String {
        v.map_or_else(|| "NA".to_string(), |v| format!("{v:.2}"))
    }

    fn median(v: &[f64]) -> f64 {
        assert!(!v.is_empty(), "median of nothing");
        let mut v = v.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    }

    fn percentile(v: &[f64], p: f64) -> f64 {
        assert!(!v.is_empty(), "percentile of nothing");
        let mut v = v.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let idx = ((v.len() - 1) as f64 * p).round() as usize;
        v[idx]
    }

    /// `uptime`'s load averages, recorded so a run can be labelled quiet or
    /// loaded. The 200ms production wall clock is the one budget whose
    /// verdict depends on the host, so this is part of the measurement.
    fn load_averages() -> String {
        let out = std::process::Command::new("uptime")
            .output()
            .expect("uptime must be runnable to record host load");
        assert!(out.status.success(), "uptime failed: {out:?}");
        let text = String::from_utf8(out.stdout).expect("uptime output is utf-8");
        let idx = text
            .find("load average")
            .unwrap_or_else(|| panic!("uptime output has no load average: {text:?}"));
        text[idx..].trim().to_string()
    }

    #[test]
    #[ignore = "measurement: PIXELFLOW_TELEMETRY_DIR=<dumps> PIXELFLOW_TELEMETRY_OUT=<tsv> cargo test -p pixelflow-search --release -- --ignored production_saturation_telemetry --nocapture --test-threads=1"]
    fn production_saturation_telemetry() {
        let dir = PathBuf::from(env_required(DIR_VAR));
        let out_path = PathBuf::from(env_required(OUT_VAR));
        let mult: usize = std::env::var(REF_MULT_VAR)
            .map(|s| s.parse().expect("REF_MULT must be an integer"))
            .unwrap_or(DEFAULT_REF_MULT);
        let ceiling = Duration::from_secs(
            std::env::var(KERNEL_CEILING_VAR)
                .map(|s| s.parse().expect("KERNEL_CEILING_S must be an integer"))
                .unwrap_or(DEFAULT_KERNEL_CEILING_S),
        );
        assert!(
            std::env::var("PIXELFLOW_NNUE_WEIGHTS").is_err(),
            "PIXELFLOW_NNUE_WEIGHTS is set; this measures the default production policy — unset it"
        );

        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
            .map(|e| e.expect("dir entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "arena"))
            .collect();
        files.sort();
        assert!(!files.is_empty(), "no *.arena files in {}", dir.display());

        let load_start = load_averages();
        println!("host load at start: {load_start}");

        let header = "name\tgroup\tnodes\ttier\tstop\tmachine_dependent\titers\tmax_iters\tclasses\tmax_classes\tapps\tunions\tjournal_unions\telapsed_ms\tcost\tdp_cost\text_nodes\
                      \tref_stop\tref_iters\tref_classes\tref_apps\tref_elapsed_ms\tref_cost\tloss_vs_ref_pct\
                      \tlifted_stop\tlifted_iters\tlifted_classes\tlifted_apps\tlifted_elapsed_ms\tlifted_cost\tloss_vs_lifted_pct\tcap_lift_changed\tanomaly";
        let mut tsv = String::new();
        writeln!(tsv, "{header}").expect("write");
        println!("{header}");

        struct Row {
            name: String,
            group: String,
            stop: SaturationStop,
            ref_stop: SaturationStop,
            lifted_stop: SaturationStop,
            loss_vs_ref: Option<f64>,
            loss_vs_lifted: Option<f64>,
            apps: usize,
            anomaly: Option<String>,
            fatal: bool,
        }
        let mut rows: Vec<Row> = Vec::new();

        for path in &files {
            let (name, raw_arena, raw_root) = load_arena(path);
            let group = name.split(':').next().expect("group prefix").to_string();

            // `Dwrt` is lowered before insertion here, so the graph never
            // sees one.
            let (arena, root) = crate::ir::passes::lower_dwrt_owned(&raw_arena, raw_root)
                .unwrap_or_else(|e| panic!("{name}: lower_dwrt failed: {e:?}"));
            // The production tier's caps for an input of this size.
            let node_count = crate::search::egraph::inserted_class_count(arena.term(root));
            let config = crate::search::egraph::saturate::config_for_node_count(node_count);

            let prod = run(
                &arena,
                root,
                config.max_iterations,
                config.max_minted,
                config.safety_ceiling,
            );

            // Two generous runs share one per-kernel ceiling: `refr` keeps
            // production's class cap and lifts only the iterations and the
            // clock (so its loss is the clock's bite alone); `lifted` lifts
            // the class cap too (the whole budget's bite).
            let ref_iters = config.max_iterations * mult;
            let lifted_classes = config.max_minted * mult;
            let refr = run(&arena, root, ref_iters, config.max_minted, ceiling);
            let remaining = ceiling.saturating_sub(refr.elapsed);
            let lifted = run(&arena, root, ref_iters, lifted_classes, remaining);

            let loss_vs_ref = loss_pct(&prod, &refr);
            let loss_vs_lifted = loss_pct(&prod, &lifted);
            let cap_lift_changed = refr.signature() != lifted.signature();

            let mut anomaly: Vec<String> = Vec::new();
            let mut fatal = false;
            let clock_did_not_decide = matches!(
                prod.stop,
                SaturationStop::Quiesced | SaturationStop::MintedCap
            );
            if clock_did_not_decide && prod.signature() != refr.signature() {
                // Production stopped on its own (no clock involved), so the
                // same-cap run with more iterations and no clock must retrace
                // it exactly. If it does not, the optimizer is
                // nondeterministic and the row is not trustworthy.
                fatal = true;
                anomaly.push(format!(
                    "production stopped {:?} but the same-cap generous run diverged: prod(iters={},unions={},classes={},apps={},cost={}) ref(iters={},unions={},classes={},apps={},cost={})",
                    prod.stop,
                    prod.iterations,
                    prod.total_unions,
                    prod.classes_after,
                    prod.applications,
                    prod.cost,
                    refr.iterations,
                    refr.total_unions,
                    refr.classes_after,
                    refr.applications,
                    refr.cost
                ));
            }
            if loss_vs_ref.is_some_and(|l| l < 0.0)
                || loss_vs_lifted.is_some_and(|l| l < 0.0)
                || refr.cost < lifted.cost
            {
                anomaly.push(format!(
                    "more saturation extracted WORSE: cost prod={} ref={} lifted={}",
                    prod.cost, refr.cost, lifted.cost
                ));
            }
            let anomaly = (!anomaly.is_empty()).then(|| anomaly.join("; "));

            let line = format!(
                "{name}\t{group}\t{node_count}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}\t{}\t{}\
                 \t{:?}\t{}\t{}\t{}\t{:.1}\t{}\t{}\
                 \t{:?}\t{}\t{}\t{}\t{:.1}\t{}\t{}\t{}\t{}",
                tier_name(&config),
                prod.stop,
                false,
                prod.iterations,
                config.max_iterations,
                prod.classes_after,
                config.max_minted,
                prod.applications,
                prod.total_unions,
                prod.journal_unions,
                prod.elapsed.as_secs_f64() * 1e3,
                prod.cost,
                prod.dp_cost,
                prod.extracted_nodes,
                refr.stop,
                refr.iterations,
                refr.classes_after,
                refr.applications,
                refr.elapsed.as_secs_f64() * 1e3,
                refr.cost,
                fmt_opt(loss_vs_ref),
                lifted.stop,
                lifted.iterations,
                lifted.classes_after,
                lifted.applications,
                lifted.elapsed.as_secs_f64() * 1e3,
                lifted.cost,
                fmt_opt(loss_vs_lifted),
                cap_lift_changed,
                anomaly.as_deref().unwrap_or("-"),
            );
            println!("{line}");
            writeln!(tsv, "{line}").expect("write");
            rows.push(Row {
                name: name.clone(),
                group,
                stop: prod.stop,
                ref_stop: refr.stop,
                lifted_stop: lifted.stop,
                loss_vs_ref,
                loss_vs_lifted,
                apps: prod.applications,
                anomaly,
                fatal,
            });
        }

        assert_eq!(
            rows.len(),
            files.len(),
            "every dumped kernel must produce a row"
        );
        std::fs::write(&out_path, &tsv)
            .unwrap_or_else(|e| panic!("write {}: {e}", out_path.display()));
        let load_end = load_averages();
        let meta_path = out_path.with_extension("meta");
        std::fs::write(
            &meta_path,
            format!(
                "kernels\t{}\nref_mult\t{mult}\nkernel_ceiling_s\t{}\nload_start\t{load_start}\nload_end\t{load_end}\n",
                rows.len(),
                ceiling.as_secs()
            ),
        )
        .unwrap_or_else(|e| panic!("write {}: {e}", meta_path.display()));
        println!("host load at end: {load_end}");

        let mut groups: Vec<String> = rows.iter().map(|r| r.group.clone()).collect();
        groups.sort();
        groups.dedup();
        groups.push("ALL".to_string());
        println!(
            "\n== summary (stop = SaturationStop; ref = {mult}x iterations/same cap; lifted = {mult}x iterations/{mult}x cap; both without production's clock, under a {ceiling:?} per-kernel ceiling) =="
        );
        println!(
            "group\tn\tquiesced\titer_ceiling\tclass_cap\tref_class_cap\tlifted_class_cap\tn_loss_ref\tmed_loss_ref%\tp90_loss_ref%\tmax_loss_ref%\tn_loss_lifted\tmed_loss_lifted%\tp90_loss_lifted%\tmax_loss_lifted%\tmed_apps\tmax_apps"
        );
        for g in &groups {
            let sel: Vec<&Row> = rows
                .iter()
                .filter(|r| g == "ALL" || &r.group == g)
                .collect();
            let count = |s: SaturationStop| sel.iter().filter(|r| r.stop == s).count();
            let lr: Vec<f64> = sel.iter().filter_map(|r| r.loss_vs_ref).collect();
            let ll: Vec<f64> = sel.iter().filter_map(|r| r.loss_vs_lifted).collect();
            let apps: Vec<f64> = sel.iter().map(|r| r.apps as f64).collect();
            let q = |v: &[f64]| {
                if v.is_empty() {
                    "NA\tNA\tNA".to_string()
                } else {
                    format!(
                        "{:.2}\t{:.2}\t{:.2}",
                        median(v),
                        percentile(v, 0.9),
                        percentile(v, 1.0)
                    )
                }
            };
            println!(
                "{g}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.0}\t{:.0}",
                sel.len(),
                count(SaturationStop::Quiesced),
                count(SaturationStop::IterationCeiling),
                count(SaturationStop::MintedCap),
                sel.iter()
                    .filter(|r| r.ref_stop == SaturationStop::MintedCap)
                    .count(),
                sel.iter()
                    .filter(|r| r.lifted_stop == SaturationStop::MintedCap)
                    .count(),
                lr.len(),
                q(&lr),
                ll.len(),
                q(&ll),
                median(&apps),
                percentile(&apps, 1.0),
            );
        }
        let worse: Vec<&Row> = rows
            .iter()
            .filter(|r| r.anomaly.as_deref().is_some_and(|a| a.contains("WORSE")))
            .collect();
        println!(
            "\nnon-fatal anomalies (more saturation extracted worse): {}",
            worse.len()
        );

        let fatal: Vec<String> = rows
            .iter()
            .filter(|r| r.fatal)
            .map(|r| format!("{}: {}", r.name, r.anomaly.as_deref().unwrap_or("?")))
            .collect();
        assert!(
            fatal.is_empty(),
            "table complete ({} rows, written to {}) but {} row(s) are not trustworthy:\n{}",
            rows.len(),
            out_path.display(),
            fatal.len(),
            fatal.join("\n")
        );
    }
}

/// The neutrality check every Phase 3 optimizer-lever PR owes: replay the
/// arenas production actually compiles through the production entry point,
/// and digest what comes out.
///
/// The research levers ([`Optimizer::guide`](crate::search::egraph::Optimizer::guide),
/// [`Optimizer::mask`](crate::search::egraph::Optimizer::mask)) are all
/// `Option`s that [`Optimizer::production`](crate::search::egraph::Optimizer::production)
/// leaves `None`, so adding one may not move a single production byte. L4
/// (`docs/archive/plans/2026-09-02-optimizer-api.md`) says a lever cannot change
/// *meaning*; this says the stronger thing a port needs — that it did not
/// change the *term*, either.
///
/// Run it on both sides of a change and diff the two TSVs:
///
/// ```text
/// PIXELFLOW_EQUIV_DIR=/private/tmp/classcap_corpus \
/// PIXELFLOW_EQUIV_OUT=/tmp/before.tsv \
///   cargo test -p pixelflow-search --release --test-threads=1 \
///     -- --ignored production_extraction_digest --nocapture
/// ```
#[cfg(test)]
mod production_equivalence {
    use super::production_telemetry::load_arena;
    use super::*;
    use std::fmt::Write as _;

    const DIR_VAR: &str = "PIXELFLOW_EQUIV_DIR";
    const OUT_VAR: &str = "PIXELFLOW_EQUIV_OUT";

    /// FNV-1a over the optimized arena's canonical serialization — the same
    /// stable digest [`RuleId`](crate::search::egraph::RuleId) uses, for the same
    /// reason: it has to be reproducible by a different build.
    fn digest(arena: &ExprArena, root: ExprId) -> String {
        let mut text = String::new();
        let mut reachable = arena.dag().side_table(false);
        let mut stack = vec![arena.at(root)];
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut reachable[n], true) {
                continue;
            }
            stack.extend(n.children());
        }
        let mut nodes = 0usize;
        // Where the retired n-ary slab put each node's children: it grew by a
        // node's child count when that node was interned, so its offset is
        // the running total over the earlier ones in arena order.
        let mut slab = 0usize;
        for (idx, n) in arena.dag().iter().enumerate() {
            let nary_start = slab;
            if matches!(*n, ExprData::Op(_)) && !(1..=3).contains(&n.child_count()) {
                slab += n.child_count();
            }
            if !reachable[n] {
                continue;
            }
            nodes += 1;
            writeln!(text, "{idx} {}", node_text(arena, n, nary_start)).expect("fmt");
        }
        writeln!(
            text,
            "root {}",
            arena
                .dag()
                .iter()
                .position(|n| arena.id_of(n) == root)
                .expect("the root is a node of its arena")
        )
        .expect("fmt");
        format!("{:016x}\t{nodes}", crate::ir::key::fnv1a64(text.as_bytes()))
    }

    /// One node as the digest has always spelled it — the Debug text of the
    /// node view it was first written against (`Unary`/`Binary`/`Ternary`/
    /// `Nary` by edge count, children as `ExprId(i)`, a `Nary`'s as its
    /// offset and length in the retired slab), so digests stay comparable
    /// across the view's deletion.
    fn node_text(arena: &ExprArena, n: Node<'_, ExprData>, nary_start: usize) -> String {
        let ids: Vec<ExprId> = n.children().map(|c| arena.id_of(c)).collect();
        match (n.get(), ids.as_slice()) {
            (ExprData::Apply(k), [cx, cy]) => format!("Apply({k:?}, {cx:?}, {cy:?})"),
            (ExprData::Op(op), [a]) => format!("Unary({op:?}, {a:?})"),
            (ExprData::Op(op), [a, b]) => format!("Binary({op:?}, {a:?}, {b:?})"),
            (ExprData::Op(op), [a, b, c]) => format!("Ternary({op:?}, {a:?}, {b:?}, {c:?})"),
            (ExprData::Op(op), kids) => format!(
                "Nary({op:?}, NaryChildren {{ start: {nary_start}, len: {} }})",
                kids.len()
            ),
            (ExprData::Fold(header), [init, step, values @ ..]) => {
                let (lo, hi) = header.attach(values.iter().copied());
                format!(
                    "Fold {{ fold: {:?}, lo: {lo:?}, hi: {hi:?}, init: {init:?}, step: {step:?} }}",
                    header.fold()
                )
            }
            (leaf, []) => format!("{leaf:?}"),
            (data, kids) => panic!(
                "digest: {data:?} with {} children has no spelling",
                kids.len()
            ),
        }
    }

    #[test]
    #[ignore = "equivalence check: PIXELFLOW_EQUIV_DIR=<dumps> PIXELFLOW_EQUIV_OUT=<tsv> cargo test -p pixelflow-search --release -- --ignored production_extraction_digest --nocapture"]
    fn production_extraction_digest() {
        let dir = std::path::PathBuf::from(
            std::env::var(DIR_VAR).unwrap_or_else(|e| panic!("{DIR_VAR} must be set ({e})")),
        );
        let out = std::path::PathBuf::from(
            std::env::var(OUT_VAR).unwrap_or_else(|e| panic!("{OUT_VAR} must be set ({e})")),
        );
        let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
            .map(|e| e.expect("dir entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "arena"))
            .collect();
        paths.sort();
        assert!(!paths.is_empty(), "{}: no .arena dumps", dir.display());

        let mut text = String::new();
        for path in &paths {
            let (name, arena, root) = load_arena(path);
            // The production entry point itself, uncached — a static cache
            // would make the second kernel with an equal arena report the
            // first one's answer rather than recomputing it.
            let line = match optimize_runtime_uncached(&arena, root, bounds::POINT) {
                Ok((opt, opt_root)) => digest(&opt, opt_root),
                // A decline is a real production outcome and must stay the same
                // outcome across the change, so it is a row, not a skip.
                Err(_) => String::from("BAILED\t0"),
            };
            writeln!(text, "{name}\t{line}").expect("fmt");
        }
        std::fs::write(&out, &text).unwrap_or_else(|e| panic!("write {}: {e}", out.display()));
        println!(
            "digested {} production arenas -> {}",
            paths.len(),
            out.display()
        );
    }

    #[test]
    fn restore_names_skips_relink_on_empty_tables() {
        let mut input = ExprArena::new();
        let x = input.push_var(0);
        let y = input.push_var(1);
        let root = input.push_binary(OpKind::Add, x, y);
        let leaves = BTreeMap::new();
        let job = Job {
            input: Prepared::new(input.term(root)),
            leaves: &leaves,
            alternatives: &[],
        };
        let mut opt = runtime_optimizer(bounds::POINT);
        let obtained = saturate_fresh(&job, &mut opt).expect("admitted");

        // Include an unreachable node in `extracted`: `ExprArena::relink` would
        // compact it away, so keeping it proves `restore_names` bypassed relink.
        let mut extracted = ExprArena::new();
        let ex = extracted.push_var(0);
        let ey = extracted.push_var(1);
        let _dead = extracted.push_const(42.0);
        let eroot = extracted.push_binary(OpKind::Add, ex, ey);
        let len_before = extracted.len();

        let (restored, restored_root) = job.restore_names(&obtained.saturated, extracted, eroot);
        assert_eq!(restored.len(), len_before);
        assert_eq!(restored_root, eroot);
    }

    #[test]
    fn prepared_terms_borrow_only_their_own_flat_kernel_key() {
        let field = Kernel::x().add(&Kernel::constant(2.0));
        let input = BoundTerm::from_kernel(&field).prepare();
        assert!(core::ptr::eq(
            input.canonical(),
            &field.link_signature().expanded
        ));
        let named = field.by_ref();
        let alias = BoundTerm::from_kernel(&named).prepare();
        assert_eq!(alias.canonical(), &named.term().canonical());
        assert_ne!(alias.canonical(), input.canonical());
    }

    #[test]
    fn for_kernel_binds_canonical_cache_key_in_both_orders() {
        let shape = bounds::fixed([16, 16]);
        let canonical_of =
            |optimized: &(ExprArena, ExprId)| optimized.0.term(optimized.1).canonical();

        // Warm-hit order: warm the cache with `a`, then search `b` at the same
        // shape and model via `RowSearch::for_kernel`.
        let a = Kernel::x().add(&Kernel::constant(113.25));
        let b = Kernel::x().add(&Kernel::constant(227.5));
        let opt_a = RowSearch::for_kernel(&a, shape)
            .extract(None)
            .expect("optimize a");
        let opt_b = RowSearch::for_kernel(&b, shape)
            .extract(None)
            .expect("optimize b");
        let opt_a_again = RowSearch::for_kernel(&a, shape)
            .extract(None)
            .expect("optimize a on warm hit");
        assert_eq!(canonical_of(&opt_a.term), a.term().canonical());
        assert_eq!(canonical_of(&opt_b.term), b.term().canonical());
        assert_eq!(canonical_of(&opt_a_again.term), a.term().canonical());

        // Cold-miss order (reverse): search `d` first on a cold cache, then `c`.
        let c = Kernel::x().add(&Kernel::constant(331.25));
        let d = Kernel::x().add(&Kernel::constant(443.5));
        let opt_d = RowSearch::for_kernel(&d, shape)
            .extract(None)
            .expect("optimize d on cold miss");
        let opt_c = RowSearch::for_kernel(&c, shape)
            .extract(None)
            .expect("optimize c");
        assert_eq!(canonical_of(&opt_d.term), d.term().canonical());
        assert_eq!(canonical_of(&opt_c.term), c.term().canonical());

        // Recursive `Ref` alias drops any outer cached canonical in both cache
        // orders: warm-hit order first.
        let inner_e = Kernel::x().add(&Kernel::constant(557.25));
        let inner_f = Kernel::x().add(&Kernel::constant(661.5));
        let alias_f = inner_f.by_ref();
        let _ = RowSearch::for_kernel(&inner_e, shape)
            .extract(None)
            .expect("warm inner_e");
        let via_alias_f = Callees::default()
            .optimize_bound(BoundTerm::from_kernel(&alias_f), shape)
            .expect("optimize alias_f");
        assert_eq!(canonical_of(&via_alias_f), inner_f.term().canonical());

        // Cold-miss order for recursive `Ref`: inserting `alias_h`
        // must not poison `inner_g`'s cache key.
        let inner_g = Kernel::x().add(&Kernel::constant(773.25));
        let inner_h = Kernel::x().add(&Kernel::constant(887.5));
        let alias_h = inner_h.by_ref();
        let via_alias_h = Callees::default()
            .optimize_bound(BoundTerm::from_kernel(&alias_h), shape)
            .expect("optimize alias_h on cold miss");
        let opt_g = RowSearch::for_kernel(&inner_g, shape)
            .extract(None)
            .expect("optimize inner_g after alias_h");
        assert_eq!(canonical_of(&via_alias_h), inner_h.term().canonical());
        assert_eq!(canonical_of(&opt_g.term), inner_g.term().canonical());
    }

    #[cfg(feature = "native-api")]
    #[test]
    fn observing_runtime_compilation_cannot_change_selected_program() {
        use crate::ir::arena::{Admits, UniformIdentity};

        // 1. Bilinear expression with X-invariant factors: X*(Y+1) + X*(Y+2).
        let mut bilinear = ExprArena::new();
        let x = bilinear.push_var(0);
        let y = bilinear.push_var(1);
        let one = bilinear.push_const(1.0);
        let two = bilinear.push_const(2.0);
        let y1 = bilinear.push_binary(OpKind::Add, y, one);
        let y2 = bilinear.push_binary(OpKind::Add, y, two);
        let p1 = bilinear.push_binary(OpKind::Mul, x, y1);
        let p2 = bilinear.push_binary(OpKind::Mul, x, y2);
        let bilinear_root = bilinear.push_binary(OpKind::Add, p1, p2);

        // 2. Bounded uniform comparison + select pruning with unused & reordered slots.
        let mut guarded = ExprArena::new();
        let _unused_slot = guarded.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(Admits::Finite),
            default: None,
        });
        let byte_slot = guarded.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(Admits::Count([0, 255])),
            default: None,
        });
        let gx = guarded.push_var(0);
        let gb = guarded.push_uniform(byte_slot);
        let gtwo = guarded.push_const(2.0);
        let g = guarded.push_binary(OpKind::Mul, gb, gtwo);
        let c530 = guarded.push_const(530.0);
        let zero = guarded.push_const(0.0);
        let cond = guarded.push_binary(OpKind::Lt, g, c530);
        let sum = guarded.push_binary(OpKind::Add, gx, g);
        let guarded_root = guarded.push_ternary(OpKind::If, cond, sum, zero);

        // 3. Fold reduction.
        let fold = Kernel::over(crate::ir::Monoid::SUM, 0..4, |i| Kernel::x().add(i));

        let cases: [(&str, Term<'_>); 3] = [
            ("bilinear", bilinear.term(bilinear_root)),
            ("guarded_byte", guarded.term(guarded_root)),
            ("fold_sum", fold.term()),
        ];
        let models = [SearchModel::production(), &SearchModel::default()];
        let shapes = [
            bounds::POINT,
            bounds::fixed([16, 16]),
            bounds::fixed([64, 64]),
        ];

        for (label, term) in cases {
            for shape in shapes {
                for model in models {
                    // Cold miss or warm hit in production:
                    let prod = optimize_runtime_with_search(term, shape, model)
                        .expect("production runtime optimization succeeds");
                    let observed = observe_runtime_with_search(term, shape, model)
                        .expect("observed runtime optimization succeeds");
                    let (obs_lowered, obs_root) =
                        crate::ir::passes::lower_dwrt_owned(&observed.arena, observed.root)
                            .expect("lower observed selection");

                    assert_eq!(
                        obs_lowered.buffers(),
                        prod.0.buffers(),
                        "buffer slot mismatch on {label} @ {shape:?}"
                    );
                    assert_eq!(
                        obs_lowered.uniforms(),
                        prod.0.uniforms(),
                        "uniform slot mismatch on {label} @ {shape:?}"
                    );
                    assert_eq!(
                        obs_lowered.term(obs_root).canonical(),
                        prod.0.term(prod.1).canonical(),
                        "observing compilation changed selected program on {label} @ {shape:?}"
                    );
                    // Witness and retained intermediate graph must remain coherent.
                    assert!(!observed.witness.entries.is_empty());
                    assert!(observed.graph.num_classes() > 0);

                    // Second production call (warm cache hit) must also match observed identically.
                    let prod_warm = optimize_runtime_with_search(term, shape, model)
                        .expect("warm production runtime optimization succeeds");
                    assert_eq!(
                        obs_lowered.term(obs_root).canonical(),
                        prod_warm.0.term(prod_warm.1).canonical(),
                        "warm cached production selection differs from observed on {label} @ {shape:?}"
                    );
                }
            }
        }
    }
}
