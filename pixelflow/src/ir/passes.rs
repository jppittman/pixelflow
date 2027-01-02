//! IR-to-IR transforms: legalization.
//!
//! Legalization is two halves, [`legalize_front`] and [`legalize_back`], each
//! `(arena, root) -> (arena, root)`, each turning nodes no backend can emit
//! into nodes every backend can. A backend's traversal of the lattice goes
//! between them (the CPU's is `pixelflow-codegen`'s `Collapse` and `Pack`),
//! because the lattice's traversal is the backend's schedule and not the
//! language's (docs/language/2026-10-15-kernels-evaluate-kernels.md §3).
//!
//! | pass | half | consumes | produces |
//! |---|---|---|---|
//! | [`expand_refs`] | front | `Ref` | the referent, spliced in |
//! | [`lower_dwrt`] | front | `Dwrt` | arithmetic, and *re-introduces* transcendentals |
//! | `words` (crate-private, `passes/words.rs`) | back | `Lookup`, `Popcount`, `UAddSat`, `BitMatXor`, `BitMatOr` | the target's kept form (`RawLookup`), or word arithmetic + `Gather` |
//! | [`expand_gather`] | back | `Gather` | index arithmetic + `RawGather` (or kept 2D under `MemoryReads::Keep2D`) |
//! | [`expand_transcendentals`] | back | `Sin`..`Pow` | arithmetic + bit-manip atoms (or domain-guarded native ops under `Transcendentals::NativeGuarded`) |
//! | `guard` (crate-private, `passes/guard.rs`) | back | a `Reduce` with a value bound | `If(dom, If(Lt(lo, hi), Reduce, identity), NaN)`: NaN unless every value bound is a count, an integer in `0..=2²⁴`, and the identity over an empty range (L5, L2) |
//!
//! The order in that table is the order they must run: differentiating a `sin`
//! produces a `cos`, so `lower_dwrt` has to go before the pass that expands
//! them. Named derivatives can remain private calls during selection.
//! A derivative is taken with respect to `X` before the
//! traversal substitutes `X` away, and a read's address arithmetic is built
//! over the traversal's binders after it
//! (docs/archive/plans/2026-09-16-collapse-is-a-fold.md §2.3). The guard goes
//! last, so no pass after it rebuilds the `If` lowering relies on. Every pass
//! but the guard is idempotent: the guard wraps every value-bounded fold it
//! meets, its own output's included. Every pass has an identity fast-path, so
//! running one that has nothing to do is free (the guard leaves a kernel whose
//! bounds are all literals untouched).
//!
//! **`Reduce` is legal in the arena and [`legalize_back`] leaves every one
//! standing**, nested or not: codegen emits a surviving fold as a loop, and a
//! fold inside a fold's body as a loop inside a loop. There is no pass that
//! unrolls one: a fold a caller wants gone is halved away by the e-graph's
//! `HalveFold` (`pixelflow-search`), not by a lowering.
//!
//! **Nothing here knows what it is lowering *for*.** There is no `cfg` in this
//! module beyond `#[cfg(test)]`, and no import outside `crate::ir::{arena, fold,
//! kind, variance}`. Where the legal set differs between targets — a byte
//! shuffle or a bit count one target has and another lacks, native GPU SFU
//! transcendentals, 2D table gathers, or exact-division ratios — the target
//! says so through `LoweringTarget` and `keep`, pure data these passes
//! consult, and never through a `cfg` here.
//!
//! On transcendentals specifically: CPU and Wasm targets have no single
//! instruction for `sin`, `cos`, `atan`, `exp2`, `log2`, so `Transcendentals::Expand`
//! lowers them here into one shared polynomial representation. GPU shader
//! targets have hardware SFU builtins and select `Transcendentals::NativeGuarded`,
//! keeping the transcendental op intact while emitting the same documented
//! domain guards (`|x| < TRIG_DOMAIN`, `|x| <= 1`, `x > 0`, `[-EXP2_CLAMP, EXP2_CLAMP]`).
//! They may use `If`. [`legalize_front`] runs `lower_dwrt` *before*
//! [`legalize_back`] runs `expand_transcendentals` — the chain rule manufactures `Sin`/`Cos` nodes
//! that the transcendental pass must still lower — so an expansion is only ever
//! evaluated, never differentiated, and derivatives are taken against the
//! symbolic rules in `diff_node` instead. (`lower_dwrt` carries an `If` rule
//! regardless: it blends the branch derivatives on the primal mask.)
//!
//! Nothing re-fuses `mul`+`add` into `MulAdd` afterwards — see `horner_step`.
//!
//! [`legalize_front`]: crate::ir::passes::legalize_front
//! [`legalize_back`]: crate::ir::passes::legalize_back
//! [`expand_refs`]: crate::ir::passes::expand_refs
//! [`lower_dwrt`]: crate::ir::passes::lower_dwrt
//! [`expand_gather`]: crate::ir::passes::expand_gather
//! [`expand_transcendentals`]: crate::ir::passes::expand_transcendentals

use crate::ir::arena::{Axis, ExprArena, ExprId};
use crate::ir::dag::SideTable;
use crate::ir::expr::ExprData;
use crate::ir::fold::KnownRange;
use crate::ir::kind::OpKind;
use crate::ir::lit::Lit;
use crate::ir::variance::Variance;
use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

mod guard;
mod lift;
mod words;
pub use lift::{Lifted, lift_applies};
pub use words::saturating_add_in_words;

/// The legalization that comes before a backend's traversal: names and
/// derivatives. `expand_refs`, then `lower_dwrt`.
///
/// A backend wraps the kernel in its lattice's traversal between this and
/// [`legalize_back`]: a derivative is taken with respect to `X` before the
/// traversal substitutes `X` away, and a read's address arithmetic is built
/// over the traversal's binders after it. The traversal is the backend's
/// schedule, so it is not in this crate (docs/language/2026-10-15-kernels-evaluate-kernels.md
/// §3); the CPU's is `pixelflow-codegen`'s `Collapse` and `Pack`.
///
/// # Errors
///
/// Propagates [`lower_dwrt_owned`]'s error for expressions with no derivative
/// rule — bound-memory reads, integer/bit ops, non-additive reductions.
pub fn legalize_front(
    arena: &ExprArena,
    root: ExprId,
) -> Result<(ExprArena, ExprId), &'static str> {
    // This entry requests a flat expression for traversal.
    let (arena, root) = expand_refs_owned(arena, root);
    // `lower_dwrt` next: differentiating a `sin` manufactures a `cos`, so it
    // has to precede the pass that expands them.
    lower_dwrt_owned(&arena, root)
}

/// How transcendental operations (`Sin`..`Pow`) are lowered in
/// [`LoweringTarget::legalize_back`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Transcendentals {
    /// Expand every transcendental into primitive arithmetic and bit-manipulation
    /// polynomials (CPU SIMD and WebAssembly SIMD).
    Expand,
    /// Preserve native transcendental operations for hardware SFU emission while
    /// enforcing every documented domain contract (`TRIG_DOMAIN`, `|x| <= 1`,
    /// `x > 0`, `[-EXP2_CLAMP, EXP2_CLAMP]` saturation, and NaN propagation).
    NativeGuarded,
}

/// How 2D discrete table reads (`Gather`) are lowered in
/// [`LoweringTarget::legalize_back`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryReads {
    /// Flatten `Gather(buf, x, y)` into 1D clamped index arithmetic plus
    /// `RawGather`.
    Flatten1D,
    /// Keep `Gather(buf, x, y)` in 2D form so targets can emit native 2D clamped
    /// indexing directly without a float `y * width + x` round-trip.
    Keep2D,
}

/// How reciprocal ratios inside expanded polynomials (notably `expand_atan2`)
/// are lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecipLowering {
    /// Emit `Mul(num, Recip(den))` (fast on ISAs with hardware reciprocal
    /// estimates).
    Estimate,
    /// Emit `Div(num, den)` directly (avoids a redundant `div(1.0, den) * num`
    /// pair on ISAs whose `Recip` lowers to exact division).
    ExactDiv,
}

/// How an unsigned by signed byte dot product (`UIDot`) the target has no
/// instruction for is written in [`LoweringTarget::legalize_back`].
///
/// Public because the choice is the target's and the identity is the IR's: a
/// backend says which products it has, and the rewrite is stated here, once,
/// where its pieces are ordinary nodes that share and hoist like any other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MixedDot {
    /// In word arithmetic: four byte products, summed.
    Words,
    /// Through the signed product (`IDot`), for a target that has that one
    /// and not the mixed one. With `a' = a ^ 0x80808080`, each unsigned byte
    /// is its signed reading of `a'` plus 128, so
    /// `UIDot(acc, a, b) = IDot(acc, a', b) + (IDot(0, 0x01010101, b) << 7)`,
    /// exactly, in arithmetic that wraps. The second term reads `b` alone.
    ThroughSigned,
}

/// Target-capability description consulted by [`LoweringTarget::legalize_back`].
///
/// Pure data: carries no `cfg` gates and names no backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoweringTarget {
    /// Transcendental lowering policy.
    pub transcendentals: Transcendentals,
    /// Table read lowering policy.
    pub reads: MemoryReads,
    /// Ratio lowering policy inside expanded polynomials.
    pub recip: RecipLowering,
    /// How a `UIDot` the target does not keep is written.
    pub mixed_dot: MixedDot,
}

impl LoweringTarget {
    /// Native CPU ISAs (AVX2, AVX-512, NEON).
    pub const CPU: Self = Self {
        transcendentals: Transcendentals::Expand,
        reads: MemoryReads::Flatten1D,
        recip: RecipLowering::Estimate,
        mixed_dot: MixedDot::Words,
    };

    /// WebAssembly SIMD128 (`Recip` lowers to `1.0 / x`, so exact division is
    /// strictly cheaper and more accurate).
    pub const WASM: Self = Self {
        transcendentals: Transcendentals::Expand,
        reads: MemoryReads::Flatten1D,
        recip: RecipLowering::ExactDiv,
        mixed_dot: MixedDot::Words,
    };

    /// GPU shader dialects (Metal MSL, WebGPU WGSL): domain-guarded native SFU
    /// transcendentals and 2D gathers.
    pub const GPU: Self = Self {
        transcendentals: Transcendentals::NativeGuarded,
        reads: MemoryReads::Keep2D,
        recip: RecipLowering::ExactDiv,
        mixed_dot: MixedDot::Words,
    };

    /// The legalization that comes after a backend's traversal, parameterized
    /// by `self`'s target capabilities: optional word ops, gathers (flattened
    /// or kept 2D), transcendentals (expanded or domain-guarded native), and
    /// the value-bound guard that ends the chain.
    #[must_use]
    pub fn legalize_back(
        self,
        arena: &ExprArena,
        root: ExprId,
        keep: &dyn Fn(crate::ir::dag::Node<'_, ExprData>) -> bool,
    ) -> (ExprArena, ExprId) {
        // First, while every node is the input's: `keep` reads the input arena.
        // The expansions read tables through `Gather`, which the next pass may lower.
        let (arena, root) = self.expand_words_owned(arena, root, keep);
        let (arena, root) = match self.reads {
            MemoryReads::Flatten1D => expand_gather_owned(&arena, root),
            MemoryReads::Keep2D => (arena, root),
        };
        let (arena, root) = lower_transcendentals_owned(&arena, root, self);
        // The guard is last: nothing after it rebuilds the `If` that holds a
        // value-bounded fold's loop, and lowering asserts that shape.
        guard::guard_value_bounds_owned(arena, root)
    }
}

/// The legalization that comes after a backend's traversal using
/// [`LoweringTarget::CPU`]: the table ops, `expand_gather`,
/// `expand_transcendentals`, and the guard that ends the chain.
///
/// `keep` is the target's say over the ops it may have an instruction for,
/// `Lookup`, `Popcount`, `UAddSat`, `BitMatXor` and `BitMatOr`, asked once for
/// each such node of `arena`: a node it keeps is left for the target (a `Lookup` as `RawLookup` over its row's
/// first word), and every other is written in word arithmetic, its one
/// expansion. Both compute the same word. A target with no such instruction
/// passes `&|_| false`.
///
/// A fold whose bound is a value comes back inside its guard: NaN where a
/// bound is not a count (an integer in `0..=2²⁴`), and the monoid's identity
/// where the range is empty.
///
/// A fold that survives stays standing — no pass unrolls one — for codegen
/// to emit as a loop, and `extract_folds` (`program/scopes.rs`) carves a fold
/// inside a fold's body as a loop inside a loop, which is the shape
/// `Kernel::by_ref` produces when `expand_refs` splices one fold into
/// another. Declining to unroll is the whole of the trade stage 2c was for.
/// Over a 95-glyph tile-16 atlas, same host, before and after 2c's one level:
/// emit 4,640 ms -> 1,431 ms, the emitted atlas 21.1 MB -> 15.8 MB, and `'@'`
/// alone 655,866 B -> 478,404 B. Saturation is unmoved (2,534 ms -> 2,569 ms),
/// which is the point of legalizing last.
#[must_use]
pub fn legalize_back(
    arena: &ExprArena,
    root: ExprId,
    keep: &dyn Fn(crate::ir::dag::Node<'_, ExprData>) -> bool,
) -> (ExprArena, ExprId) {
    LoweringTarget::CPU.legalize_back(arena, root, keep)
}

/// Whether `op` is a unary transcendental this pass expands.
fn is_transcendental_unary(op: OpKind) -> bool {
    matches!(
        op,
        OpKind::Sin
            | OpKind::Cos
            | OpKind::Tan
            | OpKind::Exp
            | OpKind::Exp2
            | OpKind::Ln
            | OpKind::Log2
            | OpKind::Log10
            | OpKind::Atan
            | OpKind::Asin
            | OpKind::Acos
    )
}

/// Whether `op` is a binary transcendental this pass expands.
fn is_transcendental_binary(op: OpKind) -> bool {
    matches!(op, OpKind::Atan2 | OpKind::Pow)
}

/// Post-order rebuild of the arena reachable from `root`, one lowering pass.
///
/// For each node (children first), `lower(arena, data, kids)` may return
/// `Some(new)` to replace it — `kids` being the node's children *already
/// lowered*, in order — or `None` to keep it as a plain structural copy.
/// Shared subexpressions are rebuilt once (the side table dedups), so a DAG
/// stays a DAG. This is the single skeleton behind [`expand_transcendentals`],
/// [`expand_gather`], and [`expand_refs`]; each supplies only its `lower`
/// hook. Mirrors [`ExprArena::substitute_vars_with`].
///
/// # Panics
/// Panics if a replacement does not belong to the arena or rebuilding
/// an operation would violate its argument or binder invariants.
#[must_use]
pub fn rebuild_arena<F>(arena: &mut ExprArena, mut root: ExprId, lower: F) -> ExprId
where
    F: FnMut(&mut ExprArena, &ExprData, &[ExprId]) -> Option<ExprId>,
{
    rebuild_many(arena, core::slice::from_mut(&mut root), lower);
    root
}

/// Rebuild several roots with a single substitution memo. All site
/// identities move with their caller, including sites shared by two roots.
///
/// # Panics
/// As for [`rebuild_arena`], replacement terms must belong to this arena
/// and preserve operation and binder invariants.
pub fn rebuild_many<F>(arena: &mut ExprArena, roots: &mut [ExprId], mut lower: F)
where
    F: FnMut(&mut ExprArena, &ExprData, &[ExprId]) -> Option<ExprId>,
{
    let Ok(()) = try_rebuild_roots::<!, _>(arena, roots, &[], |a, _, data, kids| {
        Ok(lower(a, data, kids))
    });
}

/// [`rebuild_arena`], with the hook also told which node of the input it is
/// rebuilding: for a pass whose decision was taken on the input arena, before
/// anything was rebuilt.
///
/// # Panics
/// Same substitution and arity requirements as [`rebuild_arena`].
pub fn rebuild_arena_from<F>(arena: &mut ExprArena, mut root: ExprId, mut lower: F) -> ExprId
where
    F: FnMut(&mut ExprArena, ExprId, &ExprData, &[ExprId]) -> Option<ExprId>,
{
    let Ok(()) = try_rebuild_roots::<!, _>(
        arena,
        core::slice::from_mut(&mut root),
        &[],
        |arena, id, data, kids| Ok(lower(arena, id, data, kids)),
    );
    root
}

/// Fallible core of [`rebuild_arena`]: the hook may reject a node (e.g. an
/// operator [`lower_dwrt`] cannot differentiate), aborting the whole pass.
fn try_rebuild_arena<E, F>(
    arena: &mut ExprArena,
    mut root: ExprId,
    mut lower: F,
) -> Result<ExprId, E>
where
    F: FnMut(&mut ExprArena, &ExprData, &[ExprId]) -> Result<Option<ExprId>, E>,
{
    try_rebuild_roots(
        arena,
        core::slice::from_mut(&mut root),
        &[],
        |arena, _, data, kids| lower(arena, data, kids),
    )?;
    Ok(root)
}

// A single postorder with one memo for every root. Visit the roots in
// input order so a declaration gets the same slot as in separate walks.
fn try_rebuild_roots<E, F>(
    arena: &mut ExprArena,
    roots: &mut [ExprId],
    replacements: &[(ExprId, ExprId)],
    lower: F,
) -> Result<(), E>
where
    F: FnMut(&mut ExprArena, ExprId, &ExprData, &[ExprId]) -> Result<Option<ExprId>, E>,
{
    let mut scratch = Rebuild::new(arena);
    for &(old, new) in replacements {
        scratch.id_map[arena.at(old)] = Some(new);
    }
    scratch.walk(arena, roots, lower, |_| {})?;
    Ok(())
}

enum Task {
    Descend(ExprId),
    Emit(ExprId),
}

/// Walk storage stays local to one pass, even when it opens many calls.
struct Rebuild {
    id_map: SideTable<Option<ExprId>>,
    work: Vec<Task>,
    kids: Vec<ExprId>,
}

impl Rebuild {
    fn new(arena: &ExprArena) -> Self {
        Self {
            id_map: arena.dag().side_table(None),
            work: Vec::new(),
            kids: Vec::new(),
        }
    }

    fn walk<E, F>(
        &mut self,
        arena: &mut ExprArena,
        roots: &mut [ExprId],
        mut lower: F,
        mut wrote: impl FnMut(ExprId),
    ) -> Result<(), E>
    where
        F: FnMut(&mut ExprArena, ExprId, &ExprData, &[ExprId]) -> Result<Option<ExprId>, E>,
    {
        let Self { id_map, work, kids } = self;
        assert!(work.is_empty(), "an unfinished walk cannot be reused");
        work.extend(roots.iter().rev().copied().map(Task::Descend));
        while let Some(task) = work.pop() {
            match task {
                Task::Descend(id) => {
                    if id_map[arena.at(id)].is_some() {
                        continue;
                    }
                    work.push(Task::Emit(id));
                    work.extend(
                        arena
                            .at(id)
                            .children()
                            .rev()
                            .map(|child| Task::Descend(arena.id_of(child))),
                    );
                }
                Task::Emit(id) => {
                    let node = arena.at(id);
                    if id_map[node].is_some() {
                        continue;
                    }
                    kids.clear();
                    let mut unchanged = true;
                    for child in node.children() {
                        let mapped = id_map[child].expect("child lowered before parent");
                        unchanged &= mapped == arena.id_of(child);
                        kids.push(mapped);
                    }
                    let data = node.get().clone();
                    let new_id = match lower(arena, id, &data, kids)? {
                        Some(new) => new,
                        None if unchanged => id,
                        None => copy_node(arena, data, kids),
                    };
                    id_map[arena.at(id)] = Some(new_id);
                    wrote(id);
                }
            }
        }

        for root in roots {
            *root = id_map[arena.at(*root)].expect("root lowered");
        }
        Ok(())
    }
}

/// Successive substitutions in one append-only caller. Each application
/// has its own substitution, even when two applications share a body. The
/// next walk clears only the keys written by its predecessor.
#[derive(Default)]
pub(crate) struct Substitutions {
    scratch: Option<Rebuild>,
    touched: Vec<ExprId>,
}
impl Substitutions {
    pub(crate) fn warp(
        &mut self,
        arena: &mut ExprArena,
        root: ExprId,
        [x, y]: [ExprId; 2],
    ) -> ExprId {
        if *arena.at(x) == ExprData::Var(Axis::X.var())
            && *arena.at(y) == ExprData::Var(Axis::Y.var())
        {
            return root;
        }
        self.apply(arena, root, &[(Axis::X.var(), x), (Axis::Y.var(), y)])
    }

    pub(crate) fn apply(
        &mut self,
        arena: &mut ExprArena,
        mut root: ExprId,
        subs: &[(u8, ExprId)],
    ) -> ExprId {
        let scratch = self.scratch.get_or_insert_with(|| Rebuild::new(arena));
        scratch.id_map.extend_to(arena.dag(), None);
        for id in self.touched.drain(..) {
            scratch.id_map[arena.at(id)] = None;
        }
        let lookup = |i: u8| subs.iter().find(|(v, _)| *v == i).map(|(_, id)| *id);
        let coordinates = [Axis::X, Axis::Y].map(|axis| lookup(axis.var()));
        let Ok(()) = scratch.walk::<!, _>(
            arena,
            core::slice::from_mut(&mut root),
            |arena, _, data, _| {
                Ok(match data {
                    ExprData::Var(i) => lookup(*i),
                    // A name reads the coordinates implicitly. Binder-only
                    // substitutions cannot reach through a name.
                    ExprData::Ref(k) if coordinates != [None, None] => {
                        let [x, y] = [Axis::X, Axis::Y].map(|axis| {
                            lookup(axis.var()).unwrap_or_else(|| arena.push_var(axis.var()))
                        });
                        Some(arena.push_apply(k.clone(), x, y))
                    }
                    _ => None,
                })
            },
            |id| self.touched.push(id),
        );
        root
    }
}

#[cfg(test)]
#[test]
fn a_walk_reuses_storage_and_forgets_old_coordinates_even_as_the_caller_grows() {
    let mut arena = ExprArena::new();
    let x = arena.push_var(Axis::X.var());
    let y = arena.push_var(Axis::Y.var());
    let body = arena.push_binary(OpKind::Sub, x, y);
    let mut transforms = Substitutions::default();
    assert_eq!(transforms.warp(&mut arena, body, [x, y]), body);
    assert!(transforms.scratch.is_none());
    for i in 1..128 {
        let offset = arena.push_const(i as f32);
        let shifted = arena.push_binary(OpKind::Add, x, offset);
        let v = transforms.warp(&mut arena, body, [shifted, y]);
        // The previous substitution is simultaneous. Never descend into
        // a replacement, even when it mentions a variable being replaced.
        assert_eq!(v, arena.push_binary(OpKind::Sub, shifted, y));
        assert_eq!(transforms.touched.len(), 3);
        let mirror = transforms.warp(&mut arena, v, [y, x]);
        let y_shift = arena.push_binary(OpKind::Add, y, offset);
        assert_eq!(mirror, arena.push_binary(OpKind::Sub, y_shift, x));
        assert_eq!(transforms.touched.len(), 5);
    }
}

#[cfg(test)]
#[test]
#[should_panic(expected = "side table extended from a different DAG")]
fn a_warp_scratch_cannot_cross_arena_identities() {
    let mut a = ExprArena::new();
    let x = a.push_var(Axis::X.var());
    let y = a.push_var(Axis::Y.var());
    let mut warps = Substitutions::default();
    assert_eq!(warps.warp(&mut a, x, [y, x]), y);
    let mut b = a.clone();
    assert_eq!(warps.warp(&mut b, x, [y, x]), y);
}

/// Structural copy of a node into `arena`: its payload, over `kids` — its
/// children already remapped. The default action for any node a lowering
/// hook does not replace.
fn copy_node(arena: &mut ExprArena, data: ExprData, kids: &[ExprId]) -> ExprId {
    match (data, kids) {
        (ExprData::Var(i), _) => arena.push_var(i),
        (ExprData::Placeholder(identity), _) => arena.push_placeholder(identity),
        (ExprData::Const(v), _) => arena.push_lit(v),
        (ExprData::Param(i), _) => arena.push_param(i),
        // Same arena, so the buffer and uniform tables (and ids) stay valid.
        (ExprData::Buffer(b), _) => arena.push_buffer(b),
        (ExprData::Uniform(u), _) => arena.push_uniform(u),
        (ExprData::Ref(k), _) => arena.push_ref(k),
        (ExprData::Apply(k), &[cx, cy]) => arena.push_apply(k, cx, cy),
        (ExprData::Precision(c), kids) => arena.push_precision(c, kids),
        (ExprData::Op(op), &[a]) => arena.push_unary(op, a),
        (ExprData::Op(op), &[a, b]) => arena.push_binary(op, a, b),
        (ExprData::Op(op), &[a, b, c]) => arena.push_ternary(op, a, b, c),
        (ExprData::Op(op), kids @ ([] | [_, _, _, _, ..])) => arena.push_nary(op, kids),
        (ExprData::Fold(header), &[init, step, ref values @ ..]) => {
            let (lo, hi) = header.attach(values.iter().copied());
            arena.push_fold(header.fold(), [lo, hi], [init, step])
        }
        (data, kids) => panic!(
            "copy_node: {data:?} has {} children, which no node of its kind has",
            kids.len()
        ),
    }
}

// ──────────────────────────────── Ref expansion ──────────────────────────────

/// Replace every [`ExprData::Ref`] reachable from `root` with its referent,
/// spliced in, returning the (possibly new) root in the same arena.
///
/// This is [`link`] with every body the [`KernelStore`](crate::ir::store::KernelStore)'s,
/// as written: a reference is resolved there and its body copied in at the
/// reference's position, reading the same coordinates the reference did. The
/// splice merges the referent's buffer and uniform declarations into this
/// arena by identity, exactly as composition does, so a referent over bound
/// memory keeps naming the same memory. The runtime tier links each body as
/// *optimized* instead, through [`link`] itself: the store is where a unit's
/// body is found, not the only thing a name may be linked to
/// (docs/language/2026-09-25-the-language-is-kernel.md §4, O1).
///
/// Recursive: a referent may itself hold references, and each is expanded
/// before its body is spliced. That terminates because references form a DAG
/// by construction — a key names content that already existed when the key
/// was minted, so nothing can reference itself.
///
/// **Two uses of one name are one node.** That is what a name is for: the
/// referent is spliced once per key, and every later `Ref` to that key
/// points at the same subgraph. A kernel referenced `m` times therefore
/// costs one copy of its body rather than `m` — and a reduction inside it
/// is one fold, not `m`. Splicing per use would give back exactly what
/// composition by value costs (measured, when legalization still unrolled
/// every fold, on a glyph whose winding sum is read once per boundary piece:
/// 16k, 37k, 58k legalized nodes *per piece* at 40, 73, 132 pieces —
/// quadratic).
///
/// Infallible: every `Ref` and `Apply` carries an owning [`KernelRef`](crate::ir::KernelRef),
/// so the referent is kept alive for as long as the node exists and cannot
/// dangle.
pub fn expand_refs(arena: &mut ExprArena, mut root: ExprId) -> ExprId {
    expand_refs_many(arena, core::slice::from_mut(&mut root));
    root
}

/// Resolve several roots in one walk, replacing each with its image in the
/// arena. Shared coordinates and named bodies are linked once across roots.
pub fn expand_refs_many(arena: &mut ExprArena, roots: &mut [ExprId]) {
    link_roots(arena, roots, Names::All, |referent| {
        let (body, body_root) = expanded_referent(referent.body()?);
        Some((Cow::Owned(body), body_root))
    })
}

#[cfg(test)]
#[test]
fn shared_link_walk_matches_separate_roots() {
    use crate::ir::{Kernel, Uniform};
    let input = Uniform::new(1.);
    let leaf = Kernel::x().add(&input.kernel()).by_ref();
    let application = leaf.at([Kernel::y(), Kernel::x()]);
    let field = application.mul(&leaf).add(&Kernel::y());
    let mut a = ExprArena::new();
    let root = a.splice_term(field.term());
    let child = a.splice_term(application.term());
    let reference = a.splice_term(leaf.term());
    let args = [root, child, reference, root, child];
    let mut b = a.clone();
    let expected = args.map(|id| expand_refs(&mut b, id));
    let mut actual = args;
    expand_refs_many(&mut a, &mut actual);
    assert_eq!(actual, expected);
    for id in actual {
        assert_eq!(a.term(id).key(), b.term(id).key());
        assert!(!a.at(id).names_a_kernel());
    }
    assert_eq!(a.uniforms(), b.uniforms());
    expand_refs_many(&mut a, &mut []);
}

/// Expose the operands of the derivatives in one separately compiled
/// definition. A derivative inside another unit belongs to that unit.
/// Other uses of the same application retain their own call boundaries.
/// Expand calls inside the differentiated operand before lowering it.
#[must_use]
pub fn link_derivative_operands(arena: &mut ExprArena, mut root: ExprId) -> ExprId {
    // One expansion memo for every derivative. Replace the derivative
    // roots, never a referenced operand shared with an independent reader.
    let sites: Vec<_> = arena
        .at(root)
        .descendants()
        .filter(|n| matches!(n.get(), ExprData::Op(OpKind::Dwrt)))
        .map(|n| arena.id_of(n))
        .collect();
    let mut linked = sites.clone();
    expand_refs_many(arena, &mut linked);
    if linked != sites {
        let edits: Vec<_> = sites.into_iter().zip(linked).collect();
        let Ok(_) = try_rebuild_roots::<!, _>(
            arena,
            core::slice::from_mut(&mut root),
            &edits,
            |_, _, _, _| Ok(None),
        );
    }
    root
}

/// Expose one layer of named calls in caller coordinates. A later layer
/// reveals calls nested inside the referent. Report the local body, the
/// actual arguments and the expanded site to consumers pricing pullbacks.
pub fn open_calls(
    arena: &mut ExprArena,
    root: ExprId,
    mut site: impl FnMut(&crate::ir::KernelRef, [ExprId; 2], ExprId),
) -> ExprId {
    let mut substitutions = Substitutions::default();
    let mut bodies = BTreeMap::new();
    rebuild_arena(arena, root, |a, data, kids| {
        let referent = match data {
            ExprData::Apply(r) | ExprData::Ref(r) => r,
            _ => return None,
        };
        let definition = referent.body()?;
        let body = *bodies
            .entry(referent.key())
            .or_insert_with(|| a.splice_term(definition.term()));
        let (ExprData::Apply(_), &[x, y]) = (data, kids) else {
            return Some(body);
        };
        let args = [x, y];
        let expanded = substitutions.warp(a, body, args);
        site(referent, args, expanded);
        Some(expanded)
    })
}

/// Replace every [`ExprData::Ref`] reachable from `root` whose key `bodies`
/// holds with that body, spliced in, returning the (possibly new) root in
/// the same arena. A key `bodies` does not hold stays a reference.
///
/// The one linker walk, with the bodies given rather than looked up.
/// [`expand_refs`] is it over the store's bodies as written; the runtime
/// tier is it over each unit's body as *optimized* — a unit is saturated
/// and extracted by itself, its own references held as opaque leaves, and
/// linked here after extraction and before legalization, so the emitter
/// sees one program (docs/language/2026-09-25-the-language-is-kernel.md §4,
/// O1). A body may hold references of its own, and each is linked through
/// `bodies` before the body is spliced. A name is spliced once per key, as
/// in [`expand_refs`].
///
/// Sound for any `bodies` whose entries denote what their keys name: the
/// splice reads the reference's own coordinates, so `⟦Ref k⟧ = ⟦body k⟧`
/// and the term's denotation is unchanged.
pub fn link(
    arena: &mut ExprArena,
    root: ExprId,
    bodies: &BTreeMap<crate::ir::key::KernelKey, (ExprArena, ExprId)>,
) -> ExprId {
    link_with(arena, root, Names::All, |referent| {
        let (body, body_root) = bodies.get(&referent.key())?;
        if !body.names_a_kernel() {
            return Some((Cow::Borrowed(body), *body_root));
        }
        let mut linked = body.clone();
        let linked_root = link(&mut linked, *body_root, bodies);
        Some((Cow::Owned(linked), linked_root))
    })
}

/// Which names a linker walk resolves.
#[derive(Clone, Copy)]
enum Names {
    /// Every [`ExprData::Ref`] and [`ExprData::Apply`].
    All,
    /// Only an [`ExprData::Apply`]: a bare `Ref` stays a name — and, in the
    /// runtime tier, a unit.
    Applied,
}

/// The walk [`expand_refs`], [`expand_applies`] and [`link`] share: each
/// reachable name whose key `referent` answers is replaced by that body,
/// spliced once per key.
///
/// An `Apply(k, cx, cy)` is its referent's body with the coordinates
/// replaced by the warp: `⟦k⟧[X := ⟦cx⟧, Y := ⟦cy⟧]`. The body is spliced
/// once per key, as for a `Ref`; the substitution is per `Apply`, because
/// the warp is. A name left inside the body is carried through the warp as
/// an `Apply` of its own (`ExprArena::substitute_vars_with`), never sampled
/// at the outer coordinates.
fn link_with<'b>(
    arena: &mut ExprArena,
    mut root: ExprId,
    names: Names,
    referent: impl FnMut(&crate::ir::KernelRef) -> Option<(Cow<'b, ExprArena>, ExprId)>,
) -> ExprId {
    link_roots(arena, core::slice::from_mut(&mut root), names, referent);
    root
}

fn link_roots<'b>(
    arena: &mut ExprArena,
    roots: &mut [ExprId],
    names: Names,
    mut referent: impl FnMut(&crate::ir::KernelRef) -> Option<(Cow<'b, ExprArena>, ExprId)>,
) {
    let mut spliced: BTreeMap<crate::ir::key::KernelKey, Option<ExprId>> = BTreeMap::new();
    let mut substitutions = Substitutions::default();
    let Ok(()) = try_rebuild_roots::<!, _>(arena, roots, &[], |arena, _, data, kids| {
        let mut body_of = |arena: &mut ExprArena, r: &crate::ir::KernelRef| {
            *spliced.entry(r.key()).or_insert_with(|| {
                referent(r).map(|(body, body_root)| arena.splice(&body, body_root))
            })
        };
        Ok(match ((data, kids), names) {
            ((ExprData::Ref(r), _), Names::All) => body_of(arena, r),
            ((ExprData::Apply(r), &[cx, cy]), _) => {
                body_of(arena, r).map(|body| substitutions.warp(arena, body, [cx, cy]))
            }
            _ => None,
        })
    });
}

/// Replace every [`ExprData::Apply`] reachable from `root` with its referent
/// at the warp — [`expand_refs`] for the names that are read at warped
/// coordinates, leaving a bare [`ExprData::Ref`] a name.
///
/// The "expand" lowering of `Apply`
/// (docs/language/2026-09-09-composition-is-linking.md §8), and the only one
/// today. The runtime tier runs it before saturation: a unit is a closed
/// term read at its own coordinates, and an `Apply` is not one, so it is
/// inlined — every name under it with it, which is what `Kernel::at` did at
/// construction before the choice was deferred.
pub fn expand_applies(arena: &mut ExprArena, root: ExprId) -> ExprId {
    link_with(arena, root, Names::Applied, |referent| {
        let (body, body_root) = expanded_referent(referent.body()?);
        Some((Cow::Owned(body), body_root))
    })
}

/// Expand reachable local definitions, preserving external symbols.
fn expanded_referent(referent: &crate::ir::Kernel) -> (ExprArena, ExprId) {
    let mut open = ExprArena::new();
    let root = open.splice_term(referent.term());
    if !open.names_a_kernel() {
        return (open, root);
    }
    let root = expand_refs(&mut open, root);
    (open, root)
}

/// Owned wrapper mirroring `lower_transcendentals_owned`: identity
/// fast-path when the arena holds no `Ref`, otherwise clone-and-expand.
#[must_use]
pub fn expand_refs_owned(arena: &ExprArena, root: ExprId) -> (ExprArena, ExprId) {
    if !arena.names_a_kernel() {
        return (arena.clone(), root);
    }
    let mut owned = arena.clone();
    let new_root = expand_refs(&mut owned, root);
    (owned, new_root)
}

// ───────────────────────── Transcendental expansion ──────────────────────────

/// Expand every transcendental node reachable from `root` into a primitive
/// arithmetic subgraph (using [`LoweringTarget::CPU`]), returning the
/// (possibly new) root in the same arena. Non-transcendental nodes are copied
/// unchanged (see [`rebuild_arena`]).
pub fn expand_transcendentals(arena: &mut ExprArena, root: ExprId) -> ExprId {
    lower_transcendentals(arena, root, LoweringTarget::CPU)
}

/// Lower every transcendental node reachable from `root` according to `target`.
fn lower_transcendentals(arena: &mut ExprArena, root: ExprId, target: LoweringTarget) -> ExprId {
    rebuild_arena(arena, root, |arena, data, kids| match (data, kids) {
        (ExprData::Op(op), &[a]) if is_transcendental_unary(*op) => {
            Some(target.lower_unary(arena, *op, a))
        }
        (ExprData::Op(op), &[a, b]) if is_transcendental_binary(*op) => {
            Some(target.lower_binary(arena, *op, [a, b]))
        }
        _ => None,
    })
}

/// Convenience wrapper for the public compile entry, which holds a
/// shared `&ExprArena`: clone it, lower transcendentals in the clone, and
/// return the owned arena + new root. Cheap when there are no transcendentals
/// (identity fast-path avoids perturbing node order).
#[must_use]
pub(crate) fn lower_transcendentals_owned(
    arena: &ExprArena,
    root: ExprId,
    target: LoweringTarget,
) -> (ExprArena, ExprId) {
    // Identity fast-path: if there is nothing to lower, return the arena
    // unchanged. The rebuild below is not bit-identical to the input (it can
    // re-order / re-dedup nodes), which would perturb register allocation for
    // transcendental-free kernels; skipping it keeps lowering a true no-op for
    // them.
    if !arena
        .dag()
        .iter()
        .any(|n| match (n.get(), n.child_count()) {
            (ExprData::Op(op), 1) => is_transcendental_unary(*op),
            (ExprData::Op(op), 2) => is_transcendental_binary(*op),
            _ => false,
        })
    {
        return (arena.clone(), root);
    }
    let mut owned = arena.clone();
    let new_root = lower_transcendentals(&mut owned, root, target);
    (owned, new_root)
}

// ─────────────────────────────── Gather lowering ──────────────────────────────

/// Lower every high-level `Gather(buffer, x, y)` reachable from `root` into
/// index arithmetic plus a primitive [`OpKind::RawGather`], returning the
/// (possibly new) root in the same arena.
///
/// The index expression is byte-for-byte the one `DiscreteManifold::eval`
/// computes — `clamp(floor(idx), 0, extent-1)` per axis, then
/// `yi * width + xi` — so the emitter only ever sees ops it already supports
/// (`Floor`, `Clamp`, `Mul`, `Add`) plus the single `RawGather` primitive.
/// This is the analogue of [`expand_transcendentals`] for memory reads.
pub fn expand_gather(arena: &mut ExprArena, root: ExprId) -> ExprId {
    rebuild_arena(arena, root, |arena, data, kids| match (data, kids) {
        (ExprData::Op(OpKind::Gather), &[buf, x, y]) => Some(lower_gather(arena, buf, x, y)),
        _ => None,
    })
}

/// Owned wrapper mirroring [`lower_transcendentals_owned`]: identity fast-path
/// when the arena has no `Gather`, otherwise clone-and-lower.
#[must_use]
pub(crate) fn expand_gather_owned(arena: &ExprArena, root: ExprId) -> (ExprArena, ExprId) {
    if !arena.dag().iter().any(|n| {
        matches!(
            (n.get(), n.child_count()),
            (ExprData::Op(OpKind::Gather), 3)
        )
    }) {
        return (arena.clone(), root);
    }
    let mut owned = arena.clone();
    let new_root = expand_gather(&mut owned, root);
    (owned, new_root)
}

/// Build the index arithmetic for one gather and wrap it in a `RawGather`.
///
/// `buf`/`x`/`y` are already lowered nodes in `arena`; `buf` is a `Buffer` leaf.
/// Produces `RawGather(buf, clamp(floor(y),0,h-1) * width + clamp(floor(x),0,w-1))`,
/// matching `DiscreteManifold::eval`, while omitting redundant `Floor` on
/// already-integer-valued coordinates and folding constant coordinates so
/// sibling gathers share index subterms through `ExprArena` hash-consing.
fn lower_gather(arena: &mut ExprArena, buf: ExprId, x: ExprId, y: ExprId) -> ExprId {
    let decl = buffer_of(arena, buf);
    let row = row_start(arena, decl, y);
    let column = clamped_index(arena, x, decl.width);
    // idx = yi * width + xi  (float; exact for indices < 2^24, as in DiscreteManifold)
    let idx = if matches!(*arena.at(row), ExprData::Const(Lit::Real(r)) if r == 0.0) {
        column
    } else if matches!(*arena.at(column), ExprData::Const(Lit::Real(c)) if c == 0.0) {
        row
    } else {
        arena.push_binary(OpKind::Add, row, column)
    };
    arena.push_binary(OpKind::RawGather, buf, idx)
}

/// The declaration of `buf`, a `Buffer` leaf of `arena`.
fn buffer_of(arena: &ExprArena, buf: ExprId) -> crate::ir::arena::BufferDecl {
    match arena.at(buf).get() {
        ExprData::Buffer(id) => *arena.buffer_decl(*id),
        other => panic!("a table read's first child must be a Buffer leaf, got {other:?}"),
    }
}

/// Whether a primitive op maps integer-valued inputs to integer-valued outputs.
const fn preserves_integer(op: OpKind) -> bool {
    matches!(
        op,
        OpKind::Neg | OpKind::Add | OpKind::Sub | OpKind::Mul | OpKind::Min | OpKind::Max
    )
}

/// Whether `id` in `arena` is provably integer-valued (or non-finite, where
/// `floor(x) == x`). Iterative and visited-set guarded so deep DAGs stay linear.
fn is_integer_valued(arena: &ExprArena, id: ExprId) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = alloc::vec![id];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let node = arena.at(cur);
        match *node {
            ExprData::Const(Lit::Real(v)) if !v.is_finite() || libm::truncf(v) == v => {}
            ExprData::Op(OpKind::Floor | OpKind::Ceil | OpKind::Round) => {}
            ExprData::Op(op)
                if preserves_integer(op)
                    || op.meaning().is_some_and(|m| m.all_ops(preserves_integer)) =>
            {
                stack.extend(node.children().map(|c| arena.id_of(c)));
            }
            _ => return false,
        }
    }
    true
}

/// `clamp(floor(i), 0, extent − 1)`, written as the min/max composition clamp
/// denotes — there is no `Clamp` primitive to lower to.
///
/// Skips `Floor` when `i` is already provably integer-valued and folds finite
/// constant coordinates directly.
fn clamped_index(arena: &mut ExprArena, i: ExprId, extent: u32) -> ExprId {
    let floored = if is_integer_valued(arena, i) {
        i
    } else if let ExprData::Const(Lit::Real(v)) = *arena.at(i)
        && v.is_finite()
    {
        arena.push_const(libm::floorf(v))
    } else {
        arena.push_unary(OpKind::Floor, i)
    };
    let max_idx = extent.saturating_sub(1) as f32;
    if let ExprData::Const(Lit::Real(v)) = *arena.at(floored)
        && v.is_finite()
    {
        return arena.push_const(v.clamp(0.0, max_idx));
    }
    let zero = arena.push_const(0.0);
    let last = arena.push_const(max_idx);
    let at_least_zero = arena.push_binary(OpKind::Max, floored, zero);
    arena.push_binary(OpKind::Min, at_least_zero, last)
}

/// The linear index of the first element of row `y` of `decl`: `y` clamped as
/// `Gather` clamps it, times the width.
fn row_start(arena: &mut ExprArena, decl: crate::ir::arena::BufferDecl, y: ExprId) -> ExprId {
    let row = clamped_index(arena, y, decl.height);
    if decl.width == 1 {
        return row;
    }
    if let ExprData::Const(Lit::Real(r)) = *arena.at(row)
        && r.is_finite()
    {
        let prod = r * decl.width as f32;
        if prod.is_finite() {
            return arena.push_const(prod);
        }
    }
    let width = arena.push_const(decl.width as f32);
    arena.push_binary(OpKind::Mul, row, width)
}

// ─────────────────────────────── Dwrt lowering ───────────────────────────────

/// Rewrite every `Dwrt(expr, var)` reachable from `root` into the analytic
/// derivative subgraph of `expr` with respect to coordinate `var`, returning
/// the (possibly new) root in the same arena.
///
/// This is the runtime peer of the e-graph `ChainRule` (pixelflow-search):
/// same algebra, applied directly to the arena with no e-graph dependency.
/// Derivatives of piecewise ops (`Min`/`Max`/`If`/`Clamp`/`Abs`) mirror
/// the `Jet2` forward-mode semantics in pixelflow-core — a mask on the primal
/// values selecting between branch derivatives — so a kernel differentiated
/// here matches the combinator-over-`Jet2` path within numeric tolerance.
///
/// Runs *before* [`expand_transcendentals`] (its rules produce `Sin`/`Cos`/
/// `Exp` etc., which that pass then lowers) and processes innermost `Dwrt`
/// first, so nested derivatives (`DXX` = `Dwrt(Dwrt(e, 0), 0)`) differentiate
/// an already-`Dwrt`-free subgraph.
///
/// Errors loudly on any op with no derivative rule (integer/bit ops,
/// non-additive reductions, and a bound-memory read whose *index* moves with
/// the variable) rather than silently miscompiling.
pub fn lower_dwrt(arena: &mut ExprArena, root: ExprId) -> Result<ExprId, &'static str> {
    Derivatives::default().lower(arena, root)
}

// A partial belongs to a definition, independent of how many callers read
// it. A Dwrt *inside* that definition, however, observes the final lattice.
// Pull its reader back before differentiating, keeping nested calls named.
#[derive(Default)]
struct Derivatives {
    partials: BTreeMap<(crate::ir::KernelKey, u8), crate::ir::KernelRef>,
    identities: BTreeMap<crate::ir::KernelKey, crate::ir::KernelRef>,
}

impl Derivatives {
    fn lower(&mut self, arena: &mut ExprArena, root: ExprId) -> Result<ExprId, &'static str> {
        try_rebuild_arena(arena, root, |arena, data, kids| match (data, kids) {
            (ExprData::Ref(k) | ExprData::Apply(k), args) if k.has_dwrt() => {
                if args.is_empty()
                    && let Some(name) = self.identities.get(&k.key())
                {
                    return Ok(Some(arena.push_ref(name.clone())));
                }
                let mut body = ExprArena::new();
                let mut value = body.splice_term(k.kernel().term());
                if let &[x, y] = args {
                    let actual = [x, y].map(|id| body.splice(arena, id));
                    value = body.warp(value, actual);
                }
                let value = self.lower(&mut body, value)?;
                let name =
                    crate::ir::KernelStore::intern(&crate::ir::Kernel::from_parts(body, value));
                if args.is_empty() {
                    self.identities.insert(k.key(), name.clone());
                }
                Ok(Some(arena.push_ref(name)))
            }
            (ExprData::Op(OpKind::Dwrt), &[expr, var]) => {
                let var_idx = match *arena.at(var) {
                    ExprData::Const(Lit::Real(v)) => v as u8,
                    _ => return Err("lower_dwrt: Dwrt's variable operand must be a real Const"),
                };
                differentiate(arena, expr, var_idx, self).map(Some)
            }
            // `push_nary` is the one builder that does not check arity, so it is
            // the one way left to build a `Dwrt` whose child count is not two —
            // viewed, by that count, as a `Unary`, a `Ternary` or a `Nary`.
            (ExprData::Op(OpKind::Dwrt), &[_])
            | (ExprData::Op(OpKind::Dwrt), &[_, _, _])
            | (ExprData::Op(OpKind::Dwrt), [] | [_, _, _, _, ..]) => {
                Err("lower_dwrt: malformed Dwrt node (must be Binary(expr, var))")
            }
            _ => Ok(None),
        })
    }

    fn partial(
        &mut self,
        k: &crate::ir::KernelRef,
        axis: u8,
    ) -> Result<crate::ir::KernelRef, &'static str> {
        let key = (k.key(), axis);
        if let Some(name) = self.partials.get(&key) {
            return Ok(name.clone());
        }
        let mut body = ExprArena::new();
        let root = body.splice_term(
            k.body()
                .ok_or("cannot differentiate an opaque definition")?
                .term(),
        );
        let value = differentiate(&mut body, root, axis, self)?;
        let name = crate::ir::KernelStore::intern(&crate::ir::Kernel::from_parts(body, value));
        self.partials.insert(key, name.clone());
        Ok(name)
    }
}

/// Owned wrapper mirroring `lower_transcendentals_owned`: identity fast-path
/// when the arena has no `Dwrt`, otherwise clone-and-lower.
pub fn lower_dwrt_owned(
    arena: &ExprArena,
    root: ExprId,
) -> Result<(ExprArena, ExprId), &'static str> {
    if !arena.term(root).has_dwrt() {
        return Ok((arena.clone(), root));
    }
    let mut owned = arena.clone();
    let new_root = lower_dwrt(&mut owned, root)?;
    Ok((owned, new_root))
}

/// Build `∂(expr)/∂(Var(var))` as new nodes in `arena`, sharing the primal
/// subgraph by id. Memoized per node, so a DAG differentiates once per shared
/// subexpression (forward-mode on the DAG, like `Jet2` carries one derivative
/// lane alongside the value).
///
/// Fully iterative — no recursion over expression depth, so arbitrarily deep
/// kernels cannot overflow the stack. Two passes: (1) mark the nodes whose
/// derivative a rule actually consumes (lazy per op: `If` masks and
/// comparison operands are never differentiated), walking an explicit stack;
/// (2) compute marked derivatives in ascending id order — the arena is
/// append-only, so children always precede parents.
///
/// Both passes touch only what `expr` reaches, and the tables are keyed
/// rather than arena-sized: a kernel holds one `Dwrt` per antialiased edge,
/// and an arena-sized table per `Dwrt` — scanned in pass 2, and zeroed on
/// allocation — made lowering quadratic in the arena while its output stayed
/// linear (measured on a 613-piece text run: 86 s, of a 1.5 M-node arena).
fn differentiate(
    arena: &mut ExprArena,
    expr: ExprId,
    var: u8,
    defs: &mut Derivatives,
) -> Result<ExprId, &'static str> {
    // Pass 1: mark derivative-needed nodes.
    let mut marked: BTreeSet<ExprId> = BTreeSet::new();
    let mut stack: Vec<ExprId> = alloc::vec![expr];
    while let Some(id) = stack.pop() {
        if !marked.insert(id) {
            continue;
        }
        push_deriv_children(arena, id, var, &mut stack);
    }

    // A tabulation is the one rule that asks about *dependence* rather than
    // shape, and the variance table is the answer. Computed only where a
    // tabulation is actually reached — it is a scan of the whole arena, and a
    // kernel carries one `Dwrt` per antialiased edge, so paying for it
    // unconditionally is how this pass was quadratic before.
    //
    // Computed *before* pass 2 appends: every node `diff_node` asks about is
    // primal and so predates this point.
    let reads_memory = marked.iter().any(|id| {
        let n = arena.at(*id);
        matches!(
            (n.get(), n.child_count()),
            (ExprData::Op(OpKind::Gather), 3) | (ExprData::Op(OpKind::RawGather), 2)
        )
    });
    let table = reads_memory.then(|| crate::ir::variance::table(arena.dag()));
    let variance = table.as_ref();

    // Pass 2: bottom-up compute in topological (id) order — the set iterates
    // ascending, and the arena is append-only, so children precede parents.
    let mut memo: BTreeMap<ExprId, ExprId> = BTreeMap::new();
    for id in marked {
        // Rebuilt per node because `memo` is borrowed here and written below.
        let rules = Rules {
            var,
            memo: &memo,
            variance,
        };
        let d = diff_node(arena, id, &rules, defs)?;
        memo.insert(id, d);
    }
    Ok(*memo
        .get(&expr)
        .expect("derivative of the root was computed"))
}

/// What a derivative rule needs besides the node itself: the variable being
/// differentiated against, the children's already-computed derivatives, and —
/// for a tabulation — whether its index moves with that variable.
struct Rules<'a> {
    var: u8,
    memo: &'a BTreeMap<ExprId, ExprId>,
    /// Variance for every primal node, or `None` when no tabulation is
    /// reachable and the question is never asked.
    variance: Option<&'a SideTable<Variance>>,
}

impl Rules<'_> {
    /// **A tabulation is a constant wherever its index is.** Reading memory
    /// does not vary with a coordinate — only the *address* does — so the
    /// derivative of `Gather(b, i…)` is `0` exactly when no `i` mentions the
    /// variable, which is the question [`Variance`] already answers.
    ///
    /// An index that does move is still refused: differentiating through it
    /// needs the code the tabulation replaced, and a bound buffer does not
    /// carry it (docs/archive/plans/2026-09-09-the-graph-differentiates.md §3).
    fn tabulation(&self, arena: &mut ExprArena, index: &[ExprId]) -> Result<ExprId, &'static str> {
        let variance = self
            .variance
            .expect("lower_dwrt: a tabulation is reached only where its variance was computed");
        let moves = index
            .iter()
            .any(|&id| !variance[arena.at(id)].is_invariant_in(self.var));
        match moves {
            true => Err("lower_dwrt: cannot differentiate a bound-memory read"),
            false => Ok(arena.push_const(0.0)),
        }
    }
}

/// Prove a word is formed from quantized values by discrete arithmetic.
/// Like floor, quantization is locally constant away from its jumps. A
/// numeric conversion back to Real preserves that property. A bit cast
/// of a real, or an opaque input with no such proof, is a different case.
///
/// Only follow the word subgraph. In particular this is independent of
/// the coordinate variance of the values that were quantized.
fn discrete_word(arena: &ExprArena, root: ExprId) -> bool {
    let mut stack = alloc::vec![root];
    let mut seen = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let n = arena.at(id);
        match *n {
            ExprData::Const(Lit::Int(_)) | ExprData::Op(OpKind::TruncToInt) => {}
            // Summing a fixed number of discrete terms is discrete. The
            // accumulator is a word until the enclosing numeric conversion.
            ExprData::Fold(header) if header.known_range().is_some() => {
                let kids = n.kids();
                let init = arena.id_of(kids[0]);
                let step = arena.id_of(kids[1]);
                let Some(term) = linear_fold_term(arena, (OpKind::IAdd, header.fold().acc()), step)
                else {
                    return false;
                };
                stack.push(init);
                stack.push(term);
            }
            ExprData::Op(
                OpKind::IAdd
                | OpKind::ISub
                | OpKind::IMul
                | OpKind::IMin
                | OpKind::IMax
                | OpKind::BitAnd
                | OpKind::BitOr
                | OpKind::BitXor
                | OpKind::Popcount
                | OpKind::UAddSat
                | OpKind::UMin,
            ) => stack.extend(n.children().map(|c| arena.id_of(c))),
            ExprData::Op(OpKind::Shl | OpKind::Shr | OpKind::Sar) => {
                let ExprData::Const(Lit::Real(count)) = *n.kids()[1] else {
                    return false;
                };
                if crate::ir::ShiftCount::from_literal(count).is_none() {
                    return false;
                }
                stack.push(arena.id_of(n.kids()[0]));
            }
            ExprData::Op(OpKind::If) => {
                // As in the real selection rule, ignore the mask derivative.
                stack.extend(n.children().skip(1).map(|c| arena.id_of(c)));
            }
            _ => return false,
        }
    }
    true
}

/// Which children's derivatives the rule for `node` consumes. Must stay in
/// lockstep with [`diff_node`]: a child pushed here is differentiated eagerly;
/// a child omitted here must not be read from the memo there. Ops with no
/// rule push nothing — [`diff_node`] raises the error for the node itself.
fn push_deriv_children(arena: &ExprArena, id: ExprId, var: u8, stack: &mut Vec<ExprId>) {
    let n = arena.at(id);
    match (n.get(), &*n.kids()) {
        (
            ExprData::Var(_)
            | ExprData::Placeholder(_)
            | ExprData::Const(_)
            | ExprData::Param(_)
            | ExprData::Buffer(_)
            | ExprData::Uniform(_)
            | ExprData::Ref(_)
            | ExprData::Precision(_),
            _,
        ) => {}
        (ExprData::Apply(k), args) => {
            for (axis, &arg) in args.iter().enumerate() {
                if k.variance().depends_on(axis as u8) {
                    stack.push(arena.id_of(arg));
                }
            }
        }
        (ExprData::Op(op), &[a]) => match op {
            // d = 0 without touching the operand.
            OpKind::Floor | OpKind::Ceil | OpKind::Round => {}
            // A real observation of a discrete word checks its proof directly.
            OpKind::IntToFloat | OpKind::Float => {}
            // No rule: the error surfaces at the node, not its children.
            OpKind::TruncToInt | OpKind::Bits | OpKind::Popcount => {}
            _ => stack.push(arena.id_of(a)),
        },
        (ExprData::Op(op), &[a, b]) => match op {
            OpKind::Add
            | OpKind::Sub
            | OpKind::Mul
            | OpKind::Div
            | OpKind::Min
            | OpKind::Max
            | OpKind::Atan2
            | OpKind::Pow
            | OpKind::AbsDiff => {
                stack.push(arena.id_of(a));
                stack.push(arena.id_of(b));
            }
            // Masks: d = 0 without touching the operands.
            OpKind::Lt
            | OpKind::Le
            | OpKind::Gt
            | OpKind::Ge
            | OpKind::Eq
            | OpKind::Ne
            | OpKind::AbsLt
            | OpKind::AbsLe
            | OpKind::AbsGt
            | OpKind::AbsGe => {}
            _ => {}
        },
        (ExprData::Op(op), &[a, b, c]) => match op {
            OpKind::MulAdd | OpKind::NegMulAdd => {
                stack.push(arena.id_of(a));
                stack.push(arena.id_of(b));
                stack.push(arena.id_of(c));
            }
            // The mask is never differentiated.
            OpKind::If => {
                stack.push(arena.id_of(b));
                stack.push(arena.id_of(c));
            }
            _ => {}
        },
        (ExprData::Op(_), [] | [_, _, _, _, ..]) => {}
        // Sum-fold linearity (`DENOTATION.md` §3): `d(Fold(init, |i, a| a + f)) = Fold(d(init), |i, a| a + d(f))`,
        // including FMA-fused `MulAdd(a, b, acc)` and `NegMulAdd(a, b, acc)`.
        (ExprData::Fold(header), &[init, step, ref values @ ..]) => {
            let fold = header.fold();
            if fold.binder().var() != var
                && fold.acc().var() != var
                && values.iter().all(|v| v.variance().is_invariant_in(var))
            {
                if header.known_range().is_some_and(KnownRange::is_empty) {
                    stack.push(arena.id_of(init));
                } else if let Some(kind) = additive_fold_step(arena, fold.acc(), arena.id_of(step))
                {
                    stack.push(arena.id_of(init));
                    match kind {
                        AdditiveStep::Add(term) => stack.push(term),
                        AdditiveStep::MulAdd(a, b) | AdditiveStep::NegMulAdd(a, b) => {
                            stack.push(a);
                            stack.push(b);
                        }
                    }
                }
            }
        }
        (ExprData::Fold(_), _) => {}
    }
}

fn diff_node(
    arena: &mut ExprArena,
    id: ExprId,
    rules: &Rules,
    defs: &mut Derivatives,
) -> Result<ExprId, &'static str> {
    let Rules { var, memo, .. } = *rules;
    // Read whole before any rule pushes: a `Node` borrows the arena.
    let (data, kids): (ExprData, Vec<ExprId>) = {
        let n = arena.at(id);
        (
            n.get().clone(),
            n.children().map(|c| arena.id_of(c)).collect(),
        )
    };
    match (data, &kids[..]) {
        (ExprData::Var(i), _) => Ok(arena.push_const(if i == var { 1.0 } else { 0.0 })),
        (ExprData::Precision(_), _) => Err("a value error contract does not bound its derivative"),
        (ExprData::Placeholder(_), _) => Err("lower_dwrt: an open fold index has no derivative"),
        // Constants, scalar params (baked before evaluation) and uniforms
        // (invariant across the lattice) are coordinate-independent.
        (ExprData::Const(_) | ExprData::Param(_) | ExprData::Uniform(_), _) => {
            Ok(arena.push_const(0.0))
        }
        (ExprData::Buffer(_), _) => Err("lower_dwrt: cannot differentiate a bound-memory read"),
        (ExprData::Ref(k), _) => {
            if k.body().is_none() {
                return Err("cannot differentiate an opaque definition");
            }
            if k.variance().is_invariant_in(var) {
                return Ok(arena.push_const(0.0));
            }
            Ok(arena.push_ref(defs.partial(&k, var)?))
        }
        (ExprData::Apply(k), &[x, y]) => {
            if k.body().is_none() {
                return Err("cannot differentiate an opaque definition");
            }
            // Pull back only live factors. Each partial is shared across
            // all argument maps and competes for inlining like any call.
            let mut sum = arena.push_const(0.0);
            for (axis, arg) in [(0, x), (1, y)] {
                if k.variance().is_invariant_in(axis) {
                    continue;
                }
                let tangent = dchild(memo, arg);
                if !is_const_zero(arena, tangent) {
                    let partial = arena.push_apply(defs.partial(&k, axis)?, x, y);
                    let term = d_mul(arena, partial, tangent);
                    sum = d_add(arena, sum, term);
                }
            }
            Ok(sum)
        }
        (ExprData::Apply(_), _) => Err("malformed application in derivative"),
        (ExprData::Op(op), &[a]) => {
            // Step functions and int-domain ops never mark their operand in
            // pass 1, so the memo read must stay behind the match.
            match op {
                // Step functions: zero derivative almost everywhere.
                OpKind::Floor | OpKind::Ceil | OpKind::Round => {
                    return Ok(arena.push_const(0.0));
                }
                OpKind::IntToFloat if discrete_word(arena, a) => {
                    return Ok(arena.push_const(0.0));
                }
                // A word can encode a real constant along this axis, e.g.
                // the exponent of 2^i in d/dx (x * 2^i). Keep the primal
                // value and differentiate only the varying factor. Never
                // infer constancy from a bit reinterpretation alone.
                OpKind::Float
                    if discrete_word(arena, a) && arena.at(a).variance().is_invariant_in(var) =>
                {
                    return Ok(arena.push_const(0.0));
                }
                // Unproved raw words and bit casts have no real derivative.
                OpKind::TruncToInt
                | OpKind::IntToFloat
                | OpKind::Bits
                | OpKind::Float
                | OpKind::Popcount => {
                    return Err("lower_dwrt: cannot differentiate integer/bit-manipulation ops");
                }
                _ => {}
            }
            let du = dchild(memo, a);
            match op {
                OpKind::Neg => Ok(d_neg(arena, du)),
                // d(√u) = 0.5·rsqrt(u)·u'  (Jet2 computes the same rsqrt form).
                OpKind::Sqrt => {
                    let half = arena.push_const(0.5);
                    let rs = arena.push_unary(OpKind::Rsqrt, a);
                    let factor = arena.push_binary(OpKind::Mul, half, rs);
                    Ok(d_mul(arena, factor, du))
                }
                // d(u^-1/2) = -0.5·u^-3/2·u' = -0.5·rsqrt(u)·recip(u)·u'.
                OpKind::Rsqrt => {
                    let neg_half = arena.push_const(-0.5);
                    let rs = arena.push_unary(OpKind::Rsqrt, a);
                    let rc = arena.push_unary(OpKind::Recip, a);
                    let t = arena.push_binary(OpKind::Mul, rs, rc);
                    let factor = arena.push_binary(OpKind::Mul, neg_half, t);
                    Ok(d_mul(arena, factor, du))
                }
                // d(1/u) = -u' / u².
                OpKind::Recip => {
                    let ndu = d_neg(arena, du);
                    let u2 = arena.push_binary(OpKind::Mul, a, a);
                    Ok(arena.push_binary(OpKind::Div, ndu, u2))
                }
                // d(|u|) = (u/|u|)·u'  (Jet2's sign form; NaN at 0, as there).
                OpKind::Abs => {
                    let au = arena.push_unary(OpKind::Abs, a);
                    let sign = arena.push_binary(OpKind::Div, a, au);
                    Ok(d_mul(arena, sign, du))
                }
                OpKind::Sin => {
                    let c = arena.push_unary(OpKind::Cos, a);
                    Ok(d_mul(arena, c, du))
                }
                OpKind::Cos => {
                    let s = arena.push_unary(OpKind::Sin, a);
                    let ns = arena.push_unary(OpKind::Neg, s);
                    Ok(d_mul(arena, ns, du))
                }
                // d(tan u) = u' / cos²(u).
                OpKind::Tan => {
                    let c = arena.push_unary(OpKind::Cos, a);
                    let c2 = arena.push_binary(OpKind::Mul, c, c);
                    Ok(arena.push_binary(OpKind::Div, du, c2))
                }
                // d(asin u) = u' / √(1 − u²).
                OpKind::Asin => {
                    let s = sqrt_one_minus_sq(arena, a);
                    Ok(arena.push_binary(OpKind::Div, du, s))
                }
                // d(acos u) = −u' / √(1 − u²).
                OpKind::Acos => {
                    let s = sqrt_one_minus_sq(arena, a);
                    let q = arena.push_binary(OpKind::Div, du, s);
                    Ok(arena.push_unary(OpKind::Neg, q))
                }
                // d(atan u) = u' / (1 + u²).
                OpKind::Atan => {
                    let one = arena.push_const(1.0);
                    let u2 = arena.push_binary(OpKind::Mul, a, a);
                    let den = arena.push_binary(OpKind::Add, one, u2);
                    Ok(arena.push_binary(OpKind::Div, du, den))
                }
                OpKind::Exp => {
                    let e = arena.push_unary(OpKind::Exp, a);
                    Ok(d_mul(arena, e, du))
                }
                // d(2^u) = 2^u·ln2·u'.
                OpKind::Exp2 => {
                    let e = arena.push_unary(OpKind::Exp2, a);
                    let ln2 = arena.push_const(core::f32::consts::LN_2);
                    let factor = arena.push_binary(OpKind::Mul, e, ln2);
                    Ok(d_mul(arena, factor, du))
                }
                // d(ln u) = u' / u.
                OpKind::Ln => Ok(arena.push_binary(OpKind::Div, du, a)),
                // d(log2 u) = u' / (u·ln2).
                OpKind::Log2 => {
                    let ln2 = arena.push_const(core::f32::consts::LN_2);
                    let den = arena.push_binary(OpKind::Mul, a, ln2);
                    Ok(arena.push_binary(OpKind::Div, du, den))
                }
                // d(log10 u) = u' / (u·ln10).
                OpKind::Log10 => {
                    let ln10 = arena.push_const(core::f32::consts::LN_10);
                    let den = arena.push_binary(OpKind::Mul, a, ln10);
                    Ok(arena.push_binary(OpKind::Div, du, den))
                }
                _ => Err("lower_dwrt: no derivative rule for this unary op"),
            }
        }

        (ExprData::Op(op), &[a, b]) => match op {
            OpKind::Add => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                Ok(d_add(arena, da, db))
            }
            OpKind::Sub => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                Ok(d_sub(arena, da, db))
            }
            // Product rule.
            OpKind::Mul => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                let t1 = d_mul(arena, da, b);
                let t2 = d_mul(arena, a, db);
                Ok(d_add(arena, t1, t2))
            }
            // Quotient rule: (a'b − ab') / b².
            OpKind::Div => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                let t1 = d_mul(arena, da, b);
                let t2 = d_mul(arena, a, db);
                let num = d_sub(arena, t1, t2);
                if is_const_zero(arena, num) {
                    return Ok(num);
                }
                let den = arena.push_binary(OpKind::Mul, b, b);
                Ok(arena.push_binary(OpKind::Div, num, den))
            }
            // Piecewise: derivative of the branch the primal takes (Jet2's
            // lt/gt masks, ties included).
            OpKind::Min => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                let mask = arena.push_binary(OpKind::Lt, a, b);
                Ok(arena.push_ternary(OpKind::If, mask, da, db))
            }
            OpKind::Max => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                let mask = arena.push_binary(OpKind::Gt, a, b);
                Ok(arena.push_ternary(OpKind::If, mask, da, db))
            }
            // Masks are step functions: zero derivative almost everywhere.
            OpKind::Lt
            | OpKind::Le
            | OpKind::Gt
            | OpKind::Ge
            | OpKind::Eq
            | OpKind::Ne
            | OpKind::AbsLt
            | OpKind::AbsLe
            | OpKind::AbsGt
            | OpKind::AbsGe => Ok(arena.push_const(0.0)),
            // d(|a − b|) = ((a − b)/|a − b|)·(a' − b'): `Abs`'s sign form on
            // the difference (NaN where a = b, as there).
            OpKind::AbsDiff => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                let du = d_sub(arena, da, db);
                let diff = arena.push_binary(OpKind::Sub, a, b);
                let magnitude = arena.push_binary(OpKind::AbsDiff, a, b);
                let sign = arena.push_binary(OpKind::Div, diff, magnitude);
                Ok(d_mul(arena, sign, du))
            }
            // d(atan2(y, x)) = (x·y' − y·x') / (x² + y²).
            OpKind::Atan2 => {
                let dy = dchild(memo, a);
                let dx = dchild(memo, b);
                let t1 = d_mul(arena, b, dy);
                let t2 = d_mul(arena, a, dx);
                let num = d_sub(arena, t1, t2);
                if is_const_zero(arena, num) {
                    return Ok(num);
                }
                let y2 = arena.push_binary(OpKind::Mul, a, a);
                let x2 = arena.push_binary(OpKind::Mul, b, b);
                let den = arena.push_binary(OpKind::Add, x2, y2);
                Ok(arena.push_binary(OpKind::Div, num, den))
            }
            // d(f^g) = f^g · (g'·ln f + g·f'/f)  (Jet2's rule).
            OpKind::Pow => {
                let df = dchild(memo, a);
                let dg = dchild(memo, b);
                let lnf = arena.push_unary(OpKind::Ln, a);
                let t1 = d_mul(arena, dg, lnf);
                let g_over_f = arena.push_binary(OpKind::Div, b, a);
                let t2 = d_mul(arena, g_over_f, df);
                let inner = d_add(arena, t1, t2);
                if is_const_zero(arena, inner) {
                    return Ok(inner);
                }
                let p = arena.push_binary(OpKind::Pow, a, b);
                Ok(arena.push_binary(OpKind::Mul, p, inner))
            }
            OpKind::Dwrt => Err("lower_dwrt: nested Dwrt survived lowering (internal invariant)"),
            OpKind::RawGather => rules.tabulation(arena, &[b]),
            OpKind::IAdd
            | OpKind::Shl
            | OpKind::Shr
            | OpKind::BitAnd
            | OpKind::BitOr
            | OpKind::BitXor
            | OpKind::ISub
            | OpKind::IMul
            | OpKind::IMin
            | OpKind::IMax
            | OpKind::Sar
            | OpKind::UAddSat
            | OpKind::UMin => Err("lower_dwrt: cannot differentiate integer/bit-manipulation ops"),
            _ => Err("lower_dwrt: no derivative rule for this binary op"),
        },

        (ExprData::Op(op), &[a, b, c]) => match op {
            // d(a·b + c) = a'·b + a·b' + c'.
            OpKind::MulAdd => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                let dc = dchild(memo, c);
                let t1 = d_mul(arena, da, b);
                let t2 = d_mul(arena, a, db);
                let prod = d_add(arena, t1, t2);
                Ok(d_add(arena, prod, dc))
            }
            // d(c − a·b) = c' − (a'·b + a·b').
            OpKind::NegMulAdd => {
                let da = dchild(memo, a);
                let db = dchild(memo, b);
                let dc = dchild(memo, c);
                let t1 = d_mul(arena, da, b);
                let t2 = d_mul(arena, a, db);
                let prod = d_add(arena, t1, t2);
                Ok(d_sub(arena, dc, prod))
            }
            // Blend the branch derivatives on the primal mask (Jet2 `If`).
            OpKind::If => {
                let db = dchild(memo, b);
                let dc = dchild(memo, c);
                Ok(arena.push_ternary(OpKind::If, a, db, dc))
            }
            OpKind::Gather => rules.tabulation(arena, &[b, c]),
            OpKind::BitMatXor | OpKind::BitMatOr | OpKind::IDot | OpKind::UDot | OpKind::UIDot => {
                Err("lower_dwrt: cannot differentiate integer/bit-manipulation ops")
            }
            _ => Err("lower_dwrt: no derivative rule for this ternary op"),
        },

        (ExprData::Op(_), [] | [_, _, _, _, ..]) => {
            Err("lower_dwrt: cannot differentiate an Nary op (Tuple)")
        }
        // Linearity (`DENOTATION.md` §3): `d(Fold(init, |i, a| a + f)) = Fold(d(init), |i, a| a + d(f))`.
        (ExprData::Fold(header), &[init, step, ref values @ ..]) => {
            let fold = header.fold();
            if values
                .iter()
                .any(|&v| !arena.at(v).variance().is_invariant_in(var))
            {
                return Err(
                    "lower_dwrt: cannot differentiate a fold whose bound varies with the variable",
                );
            }
            if fold.binder().var() == var || fold.acc().var() == var {
                return Ok(arena.push_const(0.0));
            }
            if header.known_range().is_some_and(KnownRange::is_empty) {
                return Ok(dchild(memo, init));
            }
            let Some(kind) = additive_fold_step(arena, fold.acc(), step) else {
                return Err("lower_dwrt: no derivative rule for a bounded fold");
            };
            let d_init = dchild(memo, init);
            let (d_term, negate) = match kind {
                AdditiveStep::Add(term) => (dchild(memo, term), false),
                AdditiveStep::MulAdd(a, b) => {
                    let t1 = d_mul(arena, dchild(memo, a), b);
                    let t2 = d_mul(arena, a, dchild(memo, b));
                    (d_add(arena, t1, t2), false)
                }
                AdditiveStep::NegMulAdd(a, b) => {
                    let t1 = d_mul(arena, dchild(memo, a), b);
                    let t2 = d_mul(arena, a, dchild(memo, b));
                    (d_add(arena, t1, t2), true)
                }
            };
            if is_const_zero(arena, d_term) {
                return Ok(d_init);
            }
            let acc_var = arena.push_var(fold.acc().var());
            let op = if negate { OpKind::Sub } else { OpKind::Add };
            let d_step = arena.push_binary(op, acc_var, d_term);
            let (lo, hi) = header.attach(values.iter().copied());
            Ok(arena.push_fold(fold, [lo, hi], [d_init, d_step]))
        }
        (ExprData::Fold(_), _) => Err("lower_dwrt: no derivative rule for a bounded fold"),
    }
}

enum AdditiveStep {
    Add(ExprId),
    MulAdd(ExprId, ExprId),
    NegMulAdd(ExprId, ExprId),
}

fn additive_fold_step(
    arena: &ExprArena,
    acc: crate::ir::fold::Binder,
    step: ExprId,
) -> Option<AdditiveStep> {
    if let Some(term) = linear_fold_term(arena, (OpKind::Add, acc), step) {
        return Some(AdditiveStep::Add(term));
    }
    let n = arena.at(step);
    let acc_var = acc.var();
    match (n.get(), &*n.kids()) {
        (ExprData::Op(OpKind::MulAdd), &[a, b, c])
            if *c == ExprData::Var(acc_var)
                && a.variance().is_invariant_in(acc_var)
                && b.variance().is_invariant_in(acc_var) =>
        {
            Some(AdditiveStep::MulAdd(arena.id_of(a), arena.id_of(b)))
        }
        (ExprData::Op(OpKind::NegMulAdd), &[a, b, c])
            if *c == ExprData::Var(acc_var)
                && a.variance().is_invariant_in(acc_var)
                && b.variance().is_invariant_in(acc_var) =>
        {
            Some(AdditiveStep::NegMulAdd(arena.id_of(a), arena.id_of(b)))
        }
        _ => None,
    }
}

/// If `step` is `op(Var(acc), term)` or `op(term, Var(acc))` with `term`
/// invariant in `acc`, return `term`.
fn linear_fold_term(
    arena: &ExprArena,
    spec: (OpKind, crate::ir::fold::Binder),
    step: ExprId,
) -> Option<ExprId> {
    let (op, acc) = spec;
    let n = arena.at(step);
    let ExprData::Op(kind) = *n else {
        return None;
    };
    if kind != op {
        return None;
    }
    let kids = n.kids();
    let [a, b] = [kids[0], kids[1]];
    let is_acc = |node: crate::ir::dag::Node<'_, ExprData>| *node == ExprData::Var(acc.var());
    let term = if is_acc(a) {
        b
    } else if is_acc(b) {
        a
    } else {
        return None;
    };
    term.variance()
        .is_invariant_in(acc.var())
        .then(|| arena.id_of(term))
}

/// Read a child's already-computed derivative. Pass 1 marks exactly the
/// children each rule consumes and pass 2 runs bottom-up, so the entry is
/// always populated when the parent's rule fires.
fn dchild(memo: &BTreeMap<ExprId, ExprId>, child: ExprId) -> ExprId {
    *memo
        .get(&child)
        .expect("child derivative marked and computed before parent")
}

/// `√(1 − u²)` — shared by the asin/acos rules.
fn sqrt_one_minus_sq(arena: &mut ExprArena, u: ExprId) -> ExprId {
    let one = arena.push_const(1.0);
    let t = arena.push_ternary(OpKind::NegMulAdd, u, u, one);
    arena.push_unary(OpKind::Sqrt, t)
}

fn is_const_zero(arena: &ExprArena, id: ExprId) -> bool {
    matches!(*arena.at(id), ExprData::Const(Lit::Real(v)) if v == 0.0)
}

fn is_const_one(arena: &ExprArena, id: ExprId) -> bool {
    matches!(*arena.at(id), ExprData::Const(Lit::Real(v)) if v == 1.0)
}

// Peephole constructors for derivative arithmetic. Most leaf derivatives are
// Const(0)/Const(1); folding them here keeps the lowered graph near the size
// the e-graph `ChainRule` + algebraic cleanup would produce, without pulling
// an optimizer into pixelflow-ir.

/// `a + b`, folding the additive identity.
fn d_add(arena: &mut ExprArena, a: ExprId, b: ExprId) -> ExprId {
    if is_const_zero(arena, a) {
        return b;
    }
    if is_const_zero(arena, b) {
        return a;
    }
    arena.push_binary(OpKind::Add, a, b)
}

/// `a − b`, folding zeros.
fn d_sub(arena: &mut ExprArena, a: ExprId, b: ExprId) -> ExprId {
    if is_const_zero(arena, b) {
        return a;
    }
    if is_const_zero(arena, a) {
        return arena.push_unary(OpKind::Neg, b);
    }
    arena.push_binary(OpKind::Sub, a, b)
}

/// `a · b`, folding the annihilator and identity.
fn d_mul(arena: &mut ExprArena, a: ExprId, b: ExprId) -> ExprId {
    if is_const_zero(arena, a) || is_const_zero(arena, b) {
        return arena.push_const(0.0);
    }
    if is_const_one(arena, a) {
        return b;
    }
    if is_const_one(arena, b) {
        return a;
    }
    arena.push_binary(OpKind::Mul, a, b)
}

/// `−a`, folding zero.
fn d_neg(arena: &mut ExprArena, a: ExprId) -> ExprId {
    if is_const_zero(arena, a) {
        return a;
    }
    arena.push_unary(OpKind::Neg, a)
}

/// Natural-base clamp matching `±EXP2_CLAMP` in base 2: `87.33654 < 126 * ln(2)`,
/// so `exp(±EXP_CLAMP)` stays finite and strictly normal (`>= f32::MIN_POSITIVE`,
/// `<= 2^126`).
const EXP_CLAMP: f32 = 87.336_54;

impl LoweringTarget {
    /// Lower a single unary transcendental according to `self.transcendentals`.
    fn lower_unary(self, arena: &mut ExprArena, op: OpKind, arg: ExprId) -> ExprId {
        match self.transcendentals {
            Transcendentals::Expand => self.recip.expand_unary(arena, op, arg),
            Transcendentals::NativeGuarded => guard_native_unary(arena, op, arg),
        }
    }

    /// Lower a single binary transcendental according to `self.transcendentals`.
    fn lower_binary(self, arena: &mut ExprArena, op: OpKind, [a, b]: [ExprId; 2]) -> ExprId {
        match self.transcendentals {
            Transcendentals::Expand => self.recip.expand_binary(arena, op, [a, b]),
            Transcendentals::NativeGuarded => guard_native_binary(arena, op, [a, b]),
        }
    }
}

/// Guard a native unary transcendental with its documented domain contract so
/// GPU SFU emission stays well-defined (no WGSL indeterminate outputs, no
/// overflow past `±EXP2_CLAMP`, and NaN outside every restricted domain).
fn guard_native_unary(arena: &mut ExprArena, op: OpKind, arg: ExprId) -> ExprId {
    match op {
        OpKind::Sin | OpKind::Cos | OpKind::Tan => {
            let limit = arena.push_const(TRIG_DOMAIN);
            let abs_x = arena.push_unary(OpKind::Abs, arg);
            let in_domain = arena.push_binary(OpKind::Lt, abs_x, limit);
            let val = arena.push_unary(op, arg);
            let nan = arena.push_const(f32::NAN);
            arena.push_ternary(OpKind::If, in_domain, val, nan)
        }
        OpKind::Asin | OpKind::Acos => {
            let one = arena.push_const(1.0);
            let abs_x = arena.push_unary(OpKind::Abs, arg);
            let in_domain = arena.push_binary(OpKind::Le, abs_x, one);
            let val = arena.push_unary(op, arg);
            let nan = arena.push_const(f32::NAN);
            arena.push_ternary(OpKind::If, in_domain, val, nan)
        }
        OpKind::Atan => {
            let is_not_nan = arena.push_binary(OpKind::Eq, arg, arg);
            let val = arena.push_unary(OpKind::Atan, arg);
            let nan = arena.push_const(f32::NAN);
            arena.push_ternary(OpKind::If, is_not_nan, val, nan)
        }
        OpKind::Exp2 => guard_native_exp(arena, OpKind::Exp2, arg),
        OpKind::Exp => guard_native_exp(arena, OpKind::Exp, arg),
        OpKind::Ln | OpKind::Log2 | OpKind::Log10 => {
            let zero = arena.push_const(0.0);
            let in_domain = arena.push_binary(OpKind::Lt, zero, arg);
            let val = arena.push_unary(op, arg);
            let nan = arena.push_const(f32::NAN);
            arena.push_ternary(OpKind::If, in_domain, val, nan)
        }
        _ => unreachable!("guard_native_unary called on non-transcendental {op:?}"),
    }
}

/// Clamp and NaN-guard native `Exp2` (`±EXP2_CLAMP`) or `Exp` (`±EXP_CLAMP`).
fn guard_native_exp(arena: &mut ExprArena, op: OpKind, arg: ExprId) -> ExprId {
    let bound = match op {
        OpKind::Exp2 => EXP2_CLAMP,
        OpKind::Exp => EXP_CLAMP,
        _ => unreachable!("guard_native_exp called on {op:?}"),
    };
    let lo = arena.push_const(-bound);
    let hi = arena.push_const(bound);
    let clamped = arena.push_binary(OpKind::Max, arg, lo);
    let clamped = arena.push_binary(OpKind::Min, clamped, hi);
    let val = arena.push_unary(op, clamped);
    let is_not_nan = arena.push_binary(OpKind::Eq, arg, arg);
    let nan = arena.push_const(f32::NAN);
    arena.push_ternary(OpKind::If, is_not_nan, val, nan)
}

/// Guard a native binary transcendental (`Atan2`, `Pow`).
fn guard_native_binary(arena: &mut ExprArena, op: OpKind, [a, b]: [ExprId; 2]) -> ExprId {
    match op {
        OpKind::Atan2 => {
            // Ordered `0 < |x| + |y|` rejects (0, 0) (indeterminate in WGSL,
            // NaN on CPU) and propagates NaN in either operand.
            let zero = arena.push_const(0.0);
            let abs_y = arena.push_unary(OpKind::Abs, a);
            let abs_x = arena.push_unary(OpKind::Abs, b);
            let norm = arena.push_binary(OpKind::Add, abs_x, abs_y);
            let in_domain = arena.push_binary(OpKind::Lt, zero, norm);
            let val = arena.push_binary(OpKind::Atan2, a, b);
            let nan = arena.push_const(f32::NAN);
            arena.push_ternary(OpKind::If, in_domain, val, nan)
        }
        OpKind::Pow => {
            // Documented domain: `a > 0`, evaluated via native SFU `exp2(b * log2(a))`
            // so overflow saturates monotonically at `±EXP2_CLAMP` and `a <= 0`
            // (indeterminate in WGSL) returns NaN without executing `log2`/`exp2`.
            let zero = arena.push_const(0.0);
            let in_domain = arena.push_binary(OpKind::Lt, zero, a);
            let log_a = arena.push_unary(OpKind::Log2, a);
            let scaled = arena.push_binary(OpKind::Mul, b, log_a);
            let val = guard_native_exp(arena, OpKind::Exp2, scaled);
            let nan = arena.push_const(f32::NAN);
            arena.push_ternary(OpKind::If, in_domain, val, nan)
        }
        _ => unreachable!("guard_native_binary called on non-transcendental {op:?}"),
    }
}

impl RecipLowering {
    /// Expand a single transcendental unary op applied to (already-lowered) `arg`.
    fn expand_unary(self, arena: &mut ExprArena, op: OpKind, arg: ExprId) -> ExprId {
        match op {
            OpKind::Sin => expand_sin(arena, arg),
            // cos(x) = sin(x + π/2), with the π/2 applied to the *reduced*
            // argument (see `expand_sin_phase`).
            OpKind::Cos => expand_sin_phase(arena, arg, core::f32::consts::FRAC_PI_2),
            // tan(x) = sin(x) / cos(x). Expand both so neither reaches a backend.
            OpKind::Tan => {
                let s = expand_sin(arena, arg);
                let c = expand_sin_phase(arena, arg, core::f32::consts::FRAC_PI_2);
                arena.push_binary(OpKind::Div, s, c)
            }
            OpKind::Exp2 => expand_exp2(arena, arg),
            // exp(x) = 2^(x·log2 e)
            OpKind::Exp => {
                let log2e = arena.push_const(core::f32::consts::LOG2_E);
                let scaled = arena.push_binary(OpKind::Mul, arg, log2e);
                expand_exp2(arena, scaled)
            }
            OpKind::Log2 => expand_log2(arena, arg),
            // ln(x) = log2(x)·ln 2
            OpKind::Ln => {
                let l = expand_log2(arena, arg);
                let ln2 = arena.push_const(core::f32::consts::LN_2);
                arena.push_binary(OpKind::Mul, l, ln2)
            }
            // log10(x) = log2(x)·log10 2
            OpKind::Log10 => {
                let l = expand_log2(arena, arg);
                let log10_2 = arena.push_const(core::f32::consts::LOG10_2);
                arena.push_binary(OpKind::Mul, l, log10_2)
            }
            // atan(x) = atan2(x, 1)
            OpKind::Atan => {
                let one = arena.push_const(1.0);
                self.expand_atan2(arena, arg, one)
            }
            // asin(x) = atan2(x, sqrt(1 - x²))
            OpKind::Asin => {
                let s = sqrt_one_minus_sq(arena, arg);
                self.expand_atan2(arena, arg, s)
            }
            // acos(x) = atan2(sqrt(1 - x²), x)
            OpKind::Acos => {
                let s = sqrt_one_minus_sq(arena, arg);
                self.expand_atan2(arena, s, arg)
            }
            _ => unreachable!("expand_unary called on non-transcendental {op:?}"),
        }
    }

    /// Expand a binary transcendental applied to (already-lowered) `a`, `b`.
    fn expand_binary(self, arena: &mut ExprArena, op: OpKind, [a, b]: [ExprId; 2]) -> ExprId {
        match op {
            OpKind::Atan2 => self.expand_atan2(arena, a, b),
            // pow(a, b) = 2^(b·log2 a) — the same identity the backends' `pow`
            // builtins each implemented by calling their own log2/exp2 bodies.
            // Expanding here is what lets those bodies leave the assemblers.
            OpKind::Pow => {
                let l = expand_log2(arena, a);
                let scaled = arena.push_binary(OpKind::Mul, b, l);
                expand_exp2(arena, scaled)
            }
            _ => unreachable!("expand_binary called on non-transcendental {op:?}"),
        }
    }

    /// `atan2(y, x)` (four-quadrant) as a primitive subgraph.
    ///
    /// Reduces to a ratio in [-1,1] (swapping y/x when |y|>|x|), a degree-7 odd
    /// polynomial for atan on that interval, then quadrant fix-ups via `If` on
    /// comparison masks. Uses `Mul(num, Recip(den))` under [`Self::Estimate`]
    /// and direct `Div(num, den)` under [`Self::ExactDiv`].
    fn expand_atan2(self, arena: &mut ExprArena, y: ExprId, x: ExprId) -> ExprId {
        let pi = arena.push_const(core::f32::consts::PI);
        let half_pi = arena.push_const(core::f32::consts::FRAC_PI_2);
        let zero = arena.push_const(0.0);

        // swap = |y| > |x|; ratio = swap ? x/y : y/x  (keeps |ratio| <= 1).
        // Nothing else reads either magnitude, so the comparison is the fused
        // op: one instruction where the target has it, and the same two
        // magnitudes and a compare everywhere else. An expansion runs after
        // the e-graph, so it names the op itself, as it does `NegMulAdd`.
        let swap = arena.push_binary(OpKind::AbsGt, y, x);
        let (x_over_y, y_over_x) = match self {
            Self::Estimate => {
                let recip_y = arena.push_unary(OpKind::Recip, y);
                let recip_x = arena.push_unary(OpKind::Recip, x);
                (
                    arena.push_binary(OpKind::Mul, x, recip_y),
                    arena.push_binary(OpKind::Mul, y, recip_x),
                )
            }
            Self::ExactDiv => (
                arena.push_binary(OpKind::Div, x, y),
                arena.push_binary(OpKind::Div, y, x),
            ),
        };
        let ratio = arena.push_ternary(OpKind::If, swap, x_over_y, y_over_x);

        // atan(ratio) on [-1,1]: ratio · Horner(c7,c5,c3,c1)(ratio²).
        let r2 = arena.push_binary(OpKind::Mul, ratio, ratio);
        let mut p = arena.push_const(ATAN_MINIMAX[ATAN_MINIMAX.len() - 1]);
        for &c in ATAN_MINIMAX.iter().rev().skip(1) {
            let c = arena.push_const(c);
            p = horner_step(arena, p, r2, c);
        }
        let atan_small = arena.push_binary(OpKind::Mul, ratio, p);

        // In the steep octants, measure from the vertical axis. The sign of
        // x/y loses the quadrant when x is zero. Use y directly, which is
        // nonzero in this arm, and apply no further quadrant adjustment.
        let y_neg = arena.push_binary(OpKind::Lt, y, zero);
        let neg_half_pi = arena.push_unary(OpKind::Neg, half_pi);
        let signed_half = arena.push_ternary(OpKind::If, y_neg, neg_half_pi, half_pi);
        let steep = arena.push_binary(OpKind::Sub, signed_half, atan_small);

        // In the shallow octants, measure from the horizontal axis.
        let x_neg = arena.push_binary(OpKind::Lt, x, zero);
        let neg_pi = arena.push_unary(OpKind::Neg, pi);
        let adjust = arena.push_ternary(OpKind::If, y_neg, neg_pi, pi);
        let adjusted = arena.push_binary(OpKind::Add, atan_small, adjust);
        let shallow = arena.push_ternary(OpKind::If, x_neg, adjusted, atan_small);
        arena.push_ternary(OpKind::If, swap, steep, shallow)
    }
}

/// Degree-7 odd **minimax** coefficients for `atan(t)` on `t ∈ [-1, 1]`.
///
/// Max error 8.7e-5. The Taylor coefficients for the same degree
/// (`1, -1/3, 1/5, -1/7`) are 6.2e-2 at `|t| = 1` — 704× worse for exactly the
/// same four multiplies and three adds, because Taylor spends its accuracy
/// budget at the origin while this interval's error is dominated by the
/// endpoint. Both fits use the same polynomial evaluation.
///
/// The fit is over `[0, 1]`, but both `atan` and an odd polynomial are odd, so
/// the error is antisymmetric and the bound carries to `[-1, 1]` unchanged.
pub const ATAN_MINIMAX: [f32; 4] = [0.999_268_04, -0.321_431_33, 0.146_614_41, -0.039_132_48];

/// `2^x` as a primitive subgraph.
///
/// Split `x = xi + xf` (xi integer, xf ∈ [0,1)); approximate `2^xf` by the
/// degree-5 Taylor polynomial [`EXP2_POLY`]; reconstruct `2^xi` by writing the IEEE-754
/// exponent field directly: `2^xi = Float((int(xi) + 127) << 23)`. Built from
/// the integer-domain primitives (`TruncToInt`/`IAdd`/`Shl`), with the
/// reinterpretation back to a real spelled as the `Float` node it is — the
/// same register, no instruction — rather than left to a comment.
fn expand_exp2(arena: &mut ExprArena, arg_x: ExprId) -> ExprId {
    // Clamp to a safe exponent range to avoid int overflow / inf.
    let lo = arena.push_const(-EXP2_CLAMP);
    let hi = arena.push_const(EXP2_CLAMP);
    let x = arena.push_binary(OpKind::Max, arg_x, lo);
    let x = arena.push_binary(OpKind::Min, x, hi);

    // xi = floor(x), xf = x - xi
    let xi = arena.push_unary(OpKind::Floor, x);
    let xf = arena.push_binary(OpKind::Sub, x, xi);

    // 2^xf ≈ Horner([`EXP2_POLY`]) at xf, highest degree down.
    let mut p = arena.push_const(EXP2_POLY[EXP2_POLY.len() - 1]);
    for &c in EXP2_POLY.iter().rev().skip(1) {
        let c = arena.push_const(c);
        p = horner_step(arena, p, xf, c);
    }

    // 2^xi = Float((int(xi) + 127) << 23): the biased exponent, shifted into
    // its field, read back as the real whose bits those are.
    let xi_int = arena.push_unary(OpKind::TruncToInt, xi);
    let bias = arena.push_lit(Lit::Int(127));
    let biased = arena.push_binary(OpKind::IAdd, xi_int, bias);
    // A literal `ShiftCount::from_literal` accepts, so the emitter takes it as written.
    let shift = arena.push_const(23.0);
    let pow2i_bits = arena.push_binary(OpKind::Shl, biased, shift);
    let pow2i = arena.push_unary(OpKind::Float, pow2i_bits);

    // 2^x = 2^xf · 2^xi
    let val = arena.push_binary(OpKind::Mul, p, pow2i);

    // Outside domain (NaN input), return NaN. Check original arg_x, not clamped x.
    let is_not_nan = arena.push_binary(OpKind::Eq, arg_x, arg_x);
    let nan = arena.push_const(f32::NAN);
    arena.push_ternary(OpKind::If, is_not_nan, val, nan)
}

/// `log2(x)` as a primitive subgraph (documented domain x > 0).
///
/// Cephes `log2f` algorithm. `log2(x) = e + log2(m)` where `e` is the unbiased
/// exponent and `m ∈ [1,2)` is the mantissa. Extract `e` by shifting the
/// exponent field down; rebuild `m` by masking the mantissa bits and OR-ing in
/// exponent bias 127 (= 1.0). When `m ≥ √2`, halve `m` and bump `e` so the
/// polynomial argument `t = m − 1` stays in `[√2/2 − 1, √2 − 1]` — a degree-4
/// polynomial on the full `[1,2)` peaks at ~0.1 absolute error near `m → 2`.
/// Then `ln(1+t) = t − t²/2 + t³·P(t)` (degree-8 minimax `P`), scaled to base 2
/// via the split constant `log2 e = 1 + LOG2EA` to avoid the rounding from one
/// full-width multiply. Accurate to ~1 ulp over the reduced range.
///
/// Uses `If` on a `Ge` mask for the range reduction, so (like the other
/// bit-manipulating expansions) this is value-path only.
fn expand_log2(arena: &mut ExprArena, x: ExprId) -> ExprId {
    // x's bits, as the integer they are: the one node both fields below read.
    let bits = arena.push_unary(OpKind::Bits, x);

    // Exponent: e = (bits >> 23) - 127. Shift amount read by value -> plain 23.0.
    let shift23 = arena.push_const(23.0);
    let exp_field = arena.push_binary(OpKind::Shr, bits, shift23);
    let exp_f = arena.push_unary(OpKind::IntToFloat, exp_field);
    let bias = arena.push_const(127.0);
    let e = arena.push_binary(OpKind::Sub, exp_f, bias);

    // Mantissa m = Float((bits & 0x007FFFFF) | 0x3F800000) ∈ [1, 2).
    let mant_mask = arena.push_lit(Lit::Int(0x007F_FFFF));
    let one_bits = arena.push_lit(Lit::Int(0x3F80_0000));
    let mant = arena.push_binary(OpKind::BitAnd, bits, mant_mask);
    let m_bits = arena.push_binary(OpKind::BitOr, mant, one_bits);
    let m = arena.push_unary(OpKind::Float, m_bits);

    // Range-reduce: if m ≥ √2 { m /= 2; e += 1 } so t = m − 1 ∈ [−0.293, 0.414].
    let sqrt2 = arena.push_const(core::f32::consts::SQRT_2);
    let reduce = arena.push_binary(OpKind::Ge, m, sqrt2);
    let half = arena.push_const(0.5);
    let m_halved = arena.push_binary(OpKind::Mul, m, half);
    let m = arena.push_ternary(OpKind::If, reduce, m_halved, m);
    let one = arena.push_const(1.0);
    let e_bumped = arena.push_binary(OpKind::Add, e, one);
    let e = arena.push_ternary(OpKind::If, reduce, e_bumped, e);

    let t = arena.push_binary(OpKind::Sub, m, one);

    // P(t): Cephes lnf/log2f degree-8 minimax numerator for
    // (ln(1+t) − t + t²/2) / t³ on the reduced range.
    let mut p = arena.push_const(LOG2_POLY[LOG2_POLY.len() - 1]);
    for &c in LOG2_POLY.iter().rev().skip(1) {
        let c = arena.push_const(c);
        p = horner_step(arena, p, t, c);
    }

    // y = t³·P(t) − t²/2, so ln(1+t) = t + y.
    let t2 = arena.push_binary(OpKind::Mul, t, t);
    let t3 = arena.push_binary(OpKind::Mul, t2, t);
    let t3p = arena.push_binary(OpKind::Mul, t3, p);
    let half_t2 = arena.push_binary(OpKind::Mul, t2, half);
    let y = arena.push_binary(OpKind::Sub, t3p, half_t2);

    // log2(m) = (t + y)·log2(e), with log2(e) split as 1 + LOG2EA and the
    // pieces summed smallest-first (Cephes ordering) to keep full precision:
    // e + t + y + y·LOG2EA + t·LOG2EA.
    let log2ea = arena.push_const(LOG2_E_MINUS_1);
    let y_ea = arena.push_binary(OpKind::Mul, y, log2ea);
    let t_ea = arena.push_binary(OpKind::Mul, t, log2ea);
    let z = arena.push_binary(OpKind::Add, y_ea, t_ea);
    let z = arena.push_binary(OpKind::Add, z, y);
    let z = arena.push_binary(OpKind::Add, z, t);
    let val = arena.push_binary(OpKind::Add, z, e);

    // Documented domain: x > 0.0. Outside domain (x <= 0 or x is NaN), return NaN.
    // Lt(zero, x) is 0 < x (ordered comparison, false for NaN and false for x <= 0).
    let zero = arena.push_const(0.0);
    let in_domain = arena.push_binary(OpKind::Lt, zero, x);
    let nan = arena.push_const(f32::NAN);
    arena.push_ternary(OpKind::If, in_domain, val, nan)
}

/// Largest `|x|` for which `sin`/`cos`/`tan` return a value. Beyond it they
/// return NaN — see [`expand_sin_phase`] for why the boundary is here.
///
/// `pixelflow-core`'s combinator tier re-exports this and the constants below
/// rather than restating them: it and this expansion have to be the same
/// function, and a silently drifted coefficient between them is a parity bug.
pub const TRIG_DOMAIN: f32 = 1_048_576.0; // 2^20

/// `2π` split so that `k·term` is *exact* for every `k` the domain admits.
///
/// `TAU_HI` is 25·2⁻², `TAU_MID` is 17·2⁻⁹ — 5-bit significands, so the
/// products stay exact until `|k|` reaches 2²⁴/25 ≈ 671089 and 2²⁴/17 ≈ 986895
/// respectively. [`TRIG_DOMAIN`] needs only `|k| ≤ 166887`, a 4× margin.
/// `TAU_LO` carries the remainder at full precision; the three together
/// represent `2π` to within 6.6e-13, so the reduction drifts by at most
/// `166887 · 6.6e-13 ≈ 1.1e-7` radians at the domain edge.
pub const TAU_HI: f32 = 6.25;
pub const TAU_MID: f32 = 0.033_203_125;
pub const TAU_LO: f32 = -1.781_782e-5;

/// Degree-11 odd Chebyshev coefficients for `sin(π·t)` on `t ∈ [-1, 1]`.
///
/// Degree 7 in Taylor coefficients is accurate to 7.5e-2 at the interval ends
/// — two digits — which would make the reduction work below pointless, since
/// the polynomial would then own the entire error budget.
/// Degree 9 is accurate to 6e-6 but peaks at 1.0000029: it *returns values
/// outside sin's range*, which is the defect being fixed here, so it is not an
/// option. Degree 11 is the first that both stays inside `[-1, 1]` and is
/// accurate to 6e-7, near the f32 ulp of a result near 1.
pub const SIN_CHEB: [f32; 6] = [
    3.141_591_3,
    -5.167_677_4,
    2.549_879_3,
    -0.598_278_8,
    0.080_476_06,
    -0.005_990_654,
];

/// `2^f` on `f ∈ [0, 1)`: the degree-5 Taylor polynomial about 0, whose
/// coefficients are `ln(2)^k / k!`, ascending degree. Its truncation error on
/// `[0, 1)` is below `ln(2)^6 / 6!` ≈ 1.6e-4 relative.
///
/// THE definition of the exp2 polynomial; nothing else restates it.
pub const EXP2_POLY: [f32; 6] = [
    1.0,
    core::f32::consts::LN_2,
    0.240_226_5,
    0.055_504_11,
    0.009_618_129,
    0.001_333_355_8,
];

/// Exponent range `exp2` saturates to, rather than overflowing to `inf`.
///
/// `2^n` is built as `Float((int(n) + 127) << 23)`, so an unclamped `n` past
/// this walks out of the exponent field and produces a value that is not a
/// power of two at all. AGENTS.md lists the saturation as behavior every target
/// agrees on; clamping here is what makes that true.
pub const EXP2_CLAMP: f32 = 126.0;

/// Cephes `log2f` degree-8 minimax for `(ln(1+t) − t + t²/2) / t³` on the
/// √2-centered reduced range, ascending degree.
///
/// THE definition of the log2 polynomial, shared with `pixelflow-core`'s
/// backends for the reason [`EXP2_POLY`] gives.
pub const LOG2_POLY: [f32; 9] = [
    3.333_333e-1,
    -2.499_999_4e-1,
    2.000_071_5e-1,
    -1.666_805_8e-1,
    1.424_932_3e-1,
    -1.242_014_1e-1,
    1.167_699_9e-1,
    -1.151_461e-1,
    7.037_683_6e-2,
];

/// `log2(e) − 1`. Cephes splits `log2(e)` this way and sums the pieces
/// smallest-first to keep full precision; see [`LOG2_POLY`]'s use.
pub const LOG2_E_MINUS_1: f32 = 0.442_695_04;

/// `sin(x)` as a primitive subgraph (Chebyshev, matching the runtime path).
fn expand_sin(arena: &mut ExprArena, x: ExprId) -> ExprId {
    expand_sin_phase(arena, x, 0.0)
}

/// `sin(x + phase)` for a constant `phase`, as a primitive subgraph.
///
/// Range-reduce to `[-π, π]`, normalize to `[-1, 1]`, then [`SIN_CHEB`].
///
/// # Why the argument reduction is three terms and not one
///
/// The obvious reduction — `xx = x − k·2π` with `2π` a single f32 — is wrong
/// for large `x`, and wrong in the worst way: `k·2π` rounds to a multiple of
/// `ulp(x)`, so `xx` inherits an error that grows with `|x|` until the reduced
/// argument leaves `[-π, π]` entirely. Past that point `t` leaves `[-1, 1]`,
/// the polynomial is evaluated outside the interval it was fit on, and the
/// result diverges: `|sin|` first exceeds 1 near `x ≈ 1.4e7` and reaches `inf`
/// by `x ≈ 2.6e13`. Splitting `2π` into [`TAU_HI`]/[`TAU_MID`]/[`TAU_LO`]
/// (Cody-Waite) keeps each `k·term` exact, so the cancellation happens against
/// the true product rather than a rounded one.
///
/// # Why there is a domain limit rather than more terms
///
/// Cody-Waite buys accuracy only while `k` is exactly representable and the
/// products stay exact; extending it to the whole f32 range means Payne-Hanek
/// — a multi-word integer multiply by the bits of `1/2π` — which costs far
/// more than the polynomial it protects and is not worth it in a per-pixel
/// kernel. Past `|x| = 2²⁴` the question stops being meaningful anyway:
/// `ulp(x)` there exceeds 1 radian, so an f32 argument no longer resolves the
/// phase it is asking about.
///
/// So the reduction is honest over [`TRIG_DOMAIN`] (worst case 1.5e-6) and
/// returns NaN outside it. NaN and not a clamp into `[-1, 1]`: a clamped value
/// is a wrong answer that looks like a right one, which is exactly how this
/// defect survived — the JIT and the `eval_scalar` oracle run this same
/// expansion, so they agreed bit-for-bit on the garbage and every same-form
/// equivalence test passed.
///
/// `phase` is folded in *after* reduction rather than added to `x` up front:
/// `cos` is `sin(x + π/2)`, and at the top of the domain `ulp(x)` is 0.0625,
/// so adding π/2 to `x` there would lose most of the shift before reduction
/// ever ran.
///
/// # `sin(-0.0)` is `+0.0`, deliberately
///
/// [`TAU_LO`] is negative, so at `k = 0` the term `k·TAU_LO` is `-0.0` and the
/// last reduction step is `Sub(-0.0, -0.0)`, which is `+0.0`. Reordering the
/// three subtractions does not help — the sign dies wherever the negative
/// constant sits. Making all three positive requires `TAU_MID = 2⁻⁵`, which
/// leaves a coarser remainder and multiplies the reduction's drift by 15
/// (1.7e-6 vs 1.1e-7 at the domain edge) — that would roughly double the
/// function's total error, everywhere, to buy the sign of zero at one point.
/// Not worth it, and squarely the trade AGENTS.md's "Floating point at the
/// edges" describes: edge-case IEEE conformance is not on offer.
fn expand_sin_phase(arena: &mut ExprArena, x: ExprId, phase: f32) -> ExprId {
    use core::f32::consts::{PI, TAU};

    let shift = |arena: &mut ExprArena, v: ExprId| {
        if phase == 0.0 {
            return v;
        }
        let p = arena.push_const(phase);
        arena.push_binary(OpKind::Add, v, p)
    };

    // k = floor((x + phase)/2π + 0.5) — the multiple of 2π nearest the
    // argument. An off-by-one in k can only happen when the argument sits on a
    // period boundary, where the two candidate reductions are ±π: the same
    // point, and sin agrees at both.
    let arg = shift(arena, x);
    let two_pi_inv = arena.push_const(1.0 / TAU);
    let half = arena.push_const(0.5);
    let u = arena.push_binary(OpKind::Mul, arg, two_pi_inv);
    let u = arena.push_binary(OpKind::Add, u, half);
    let k = arena.push_unary(OpKind::Floor, u);

    // xx = x − k·2π, in three exact pieces, then the phase back in.
    let hi = arena.push_const(TAU_HI);
    let mid = arena.push_const(TAU_MID);
    let lo = arena.push_const(TAU_LO);
    let xx = arena.push_ternary(OpKind::NegMulAdd, k, hi, x);
    let xx = arena.push_ternary(OpKind::NegMulAdd, k, mid, xx);
    let xx = arena.push_ternary(OpKind::NegMulAdd, k, lo, xx);
    let xx = shift(arena, xx);

    // t = xx / π ∈ [-1, 1]. Reduction error can push |t| to ~1.03 at the
    // domain edge; SIN_CHEB still holds |p| ≤ 1 out to |t| = 1.3.
    let pi_inv = arena.push_const(1.0 / PI);
    let t = arena.push_binary(OpKind::Mul, xx, pi_inv);
    let t2 = arena.push_binary(OpKind::Mul, t, t);

    // Horner in t², expanded as mul+add.
    let mut p = arena.push_const(SIN_CHEB[SIN_CHEB.len() - 1]);
    for &c in SIN_CHEB.iter().rev().skip(1) {
        let c = arena.push_const(c);
        p = horner_step(arena, p, t2, c);
    }
    let s = arena.push_binary(OpKind::Mul, t, p);

    // Outside the domain, NaN. Guarded on the *unshifted* x so sin, cos and
    // the two halves of tan all agree about where the answer stops existing.
    // NaN itself is unguarded: |NaN| < limit is false, so it propagates.
    let limit = arena.push_const(TRIG_DOMAIN);
    let abs_x = arena.push_unary(OpKind::Abs, x);
    let in_domain = arena.push_binary(OpKind::Lt, abs_x, limit);
    let nan = arena.push_const(f32::NAN);
    arena.push_ternary(OpKind::If, in_domain, s, nan)
}

/// `acc·x + add` as one `MulAdd` node.
///
/// Nothing downstream would fuse this for us: [`legalize_back`] is the last thing to
/// touch the arena, and the only thing that becomes an FMA instruction is an
/// `OpKind::MulAdd` node already in it. So a Horner chain emitted as
/// `Add(Mul(..))` reaches the emitter unfused — 5 mul + 5 add for `sin`, where
/// 5 `MulAdd`s do — and the e-graph cannot recover it either, since it runs
/// *before* this lowering and has no multiplies to fuse yet.
///
/// Fusing here rather than anywhere later is what keeps the trig identities
/// intact. Saturating after expansion would fuse these multiplies, but by then
/// there is no `Sin` node left for `AngleAddition` or `Parity` to match, and
/// the general rewriter turned loose on an expanded polynomial can reassociate
/// Horner form — which is chosen for accuracy, not just for op count.
///
/// # The cost, taken deliberately
///
/// This is the tier divergence the previous form existed to avoid, so it is
/// stated rather than discovered. Unfused mul+add rounds twice everywhere, so
/// the `eval_scalar` oracle and every backend agreed bit-for-bit. `MulAdd`
/// rounds **once**, on every selectable tier (`vfmadd231ps`, `FMLA`) and
/// whatever the register pressure — AGENTS.md, "Floating point at the
/// edges". So a fused step differs from an unfused one by up to a rounding
/// per Horner step.
///
/// That is a *precision* difference, which the codebase's own rule puts on the
/// table; it is not a range difference, which is not. One rounding is never
/// less accurate than two, so the FMA tiers move toward the true value, not
/// away from it, and the polynomial's range guarantees (`|sin| ≤ 1`, the
/// `TRIG_DOMAIN` NaN edge) are unaffected — they come from the reduction and
/// the `If`, neither of which is a Horner step.
fn horner_step(arena: &mut ExprArena, acc: ExprId, x: ExprId, add: ExprId) -> ExprId {
    arena.push_ternary(OpKind::MulAdd, acc, x, add)
}

#[cfg(test)]
mod dwrt_tests {
    use super::*;
    use crate::ir::fold::{Binder, Bound, Fold, KNOWN_RANGE, Monoid};

    /// The first reduction binder — `Var(4)`, which these folds bind.
    fn binder() -> Binder {
        Binder::from_var(4).expect("Var(4) is the first binder")
    }

    #[test]
    fn no_dwrt_is_identity() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let e = a.push_binary(OpKind::Add, x, y);
        let (out, root) = lower_dwrt_owned(&a, e).expect("lower_dwrt");
        assert_eq!(out.len(), a.len());
        assert_eq!(root, e);
    }

    /// A pathologically deep expression must lower without stack overflow —
    /// both the rebuild and the differentiation are iterative.
    #[test]
    fn deep_chain_does_not_overflow_the_stack() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let one = a.push_const(1.0);
        let mut e = x;
        for i in 0..100_000u32 {
            e = match i % 3 {
                0 => a.push_binary(OpKind::Add, e, one),
                1 => a.push_binary(OpKind::Mul, e, x),
                _ => a.push_unary(OpKind::Sqrt, e),
            };
        }
        let v0 = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, e, v0);
        let (out, out_root) = lower_dwrt_owned(&a, root).expect("lower_dwrt");
        assert!(out.len() > a.len());
        assert_eq!(
            out.id_of(out.at(out_root)),
            out_root,
            "the root is a node of the output"
        );
    }

    #[test]
    fn unsupported_op_errors_loudly() {
        // Non-additive folds have no derivative rule here: the pass must refuse.
        const NO_FOLD_RULE: &str = "lower_dwrt: no derivative rule for a bounded fold";
        for monoid in [
            Monoid::PRODUCT,
            Monoid::MIN,
            Monoid::MAX,
            Monoid::ANY,
            Monoid::ALL,
        ] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let i = a.push_var(4);
            let body = a.push_binary(OpKind::Add, x, i);
            let red = a.push_monoid_fold((monoid, binder()), [Bound::Lit(0), Bound::Lit(4)], body);
            let v0 = a.push_const(0.0);
            let root = a.push_binary(OpKind::Dwrt, red, v0);
            match lower_dwrt_owned(&a, root) {
                Err(msg) => assert_eq!(msg, NO_FOLD_RULE, "for {monoid:?}"),
                Ok(_) => panic!("expected {NO_FOLD_RULE:?} for {monoid:?}"),
            }
        }
    }

    #[test]
    fn named_partials_follow_both_moving_ports_and_nested_warps() {
        use crate::ir::Kernel;
        let x = Kernel::x();
        let y = Kernel::y();
        let product = x.mul(&y).by_ref();
        let u = x.mul(&x).by_ref();
        let v = x.add(&y);
        // d/dx (x² (x+y)) = 3x² + 2xy. The derivative may be on
        // either side of the call, including inside another named reader.
        for k in [
            product.at([&u, &v]).dx(),
            product.dx().by_ref().at([&u, &v]),
            product.dx().by_ref().at([&u, &y]).by_ref().at([&x, &v]),
        ] {
            let mut a = ExprArena::new();
            let root = a.splice_term(k.term());
            let result = lower_dwrt(&mut a, root).unwrap();
            assert!(a.at(result).names_a_kernel());
            assert!(!a.term(result).has_dwrt());
            let flat = expand_refs(&mut a, result);
            for (px, py) in [(3., 2.), (-2., 1.), (0.5, -0.25)] {
                let mut vars = BTreeMap::from([(0, px), (1, py)]);
                let actual = eval_arena(&a, flat, &mut vars, &[]);
                let expected = 3. * px * px + 2. * px * py;
                assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
            }
        }
    }

    /// Minimal scalar evaluator for `dwrt_tests`: evaluates arithmetic, trig,
    /// uniforms, and `SUM` folds in an arena after `lower_dwrt` has eliminated
    /// `Dwrt`.
    fn eval_arena(
        arena: &ExprArena,
        id: ExprId,
        vars: &mut BTreeMap<u8, f32>,
        uniforms: &[f32],
    ) -> f32 {
        let n = arena.at(id);
        let kids: Vec<ExprId> = n.children().map(|c| arena.id_of(c)).collect();
        match (n.get(), &kids[..]) {
            (ExprData::Var(v), _) => *vars.get(v).unwrap_or(&0.0),
            (ExprData::Const(Lit::Real(v)), _) => *v,
            (ExprData::Uniform(u), _) => uniforms[u.0 as usize],
            (ExprData::Op(op), &[a]) => {
                let va = eval_arena(arena, a, vars, uniforms);
                match op {
                    OpKind::Sin => libm::sinf(va),
                    OpKind::Cos => libm::cosf(va),
                    OpKind::Neg => -va,
                    _ => op
                        .eval_unary(Lit::Real(va))
                        .and_then(Lit::real)
                        .unwrap_or_else(|| panic!("unsupported unary op {op:?}")),
                }
            }
            (ExprData::Op(op), &[a, b]) => {
                let va = eval_arena(arena, a, vars, uniforms);
                let vb = eval_arena(arena, b, vars, uniforms);
                op.eval_binary(Lit::Real(va), Lit::Real(vb))
                    .and_then(Lit::real)
                    .unwrap_or_else(|| panic!("unsupported binary op {op:?}"))
            }
            (ExprData::Op(op), &[a, b, c]) => {
                let va = eval_arena(arena, a, vars, uniforms);
                let vb = eval_arena(arena, b, vars, uniforms);
                let vc = eval_arena(arena, c, vars, uniforms);
                op.eval_ternary(Lit::Real(va), Lit::Real(vb), Lit::Real(vc))
                    .and_then(Lit::real)
                    .unwrap_or_else(|| panic!("unsupported ternary op {op:?}"))
            }
            (ExprData::Fold(header), &[init, step, ref values @ ..]) => {
                let fold = header.fold();
                let (lo_b, hi_b) = header.attach(values.iter().copied());
                let eval_bound = |b: Bound<ExprId>, vars: &mut BTreeMap<u8, f32>| match b {
                    Bound::Lit(n) => n as i64,
                    Bound::Value(v) => eval_arena(arena, v, vars, uniforms) as i64,
                };
                let lo = eval_bound(lo_b, vars);
                let hi = eval_bound(hi_b, vars);
                let bvar = fold.binder().var();
                let avar = fold.acc().var();
                let prev_b = vars.get(&bvar).copied();
                let prev_a = vars.get(&avar).copied();
                let mut acc = eval_arena(arena, init, vars, uniforms);
                let mut k = lo;
                while k < hi {
                    vars.insert(bvar, k as f32);
                    vars.insert(avar, acc);
                    acc = eval_arena(arena, step, vars, uniforms);
                    k += 1;
                }
                match prev_b {
                    Some(v) => {
                        vars.insert(bvar, v);
                    }
                    None => {
                        vars.remove(&bvar);
                    }
                }
                match prev_a {
                    Some(v) => {
                        vars.insert(avar, v);
                    }
                    None => {
                        vars.remove(&avar);
                    }
                }
                acc
            }
            (other, kids) => panic!(
                "eval_arena: unsupported node {other:?} with {} kids",
                kids.len()
            ),
        }
    }

    #[test]
    fn lower_dwrt_differentiates_abs_diff_as_the_magnitude_of_a_difference() {
        // d/dX |X² - 3X| = sign(X² - 3X)·(2X - 3), the same function whether
        // the magnitude is spelled as one op or as `Abs(Sub(..))`.
        let derivative = |fused: bool| {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let three = a.push_const(3.0);
            let square = a.push_binary(OpKind::Mul, x, x);
            let linear = a.push_binary(OpKind::Mul, three, x);
            let expr = if fused {
                a.push_binary(OpKind::AbsDiff, square, linear)
            } else {
                let difference = a.push_binary(OpKind::Sub, square, linear);
                a.push_unary(OpKind::Abs, difference)
            };
            let wrt = a.push_const(0.0);
            let root = a.push_binary(OpKind::Dwrt, expr, wrt);
            lower_dwrt_owned(&a, root).expect("lower_dwrt AbsDiff")
        };
        let (fused, fused_root) = derivative(true);
        let (spelled, spelled_root) = derivative(false);
        for xv in [-2.0_f32, 0.5, 1.25, 2.0, 4.0] {
            let eval = |arena, root| eval_arena(arena, root, &mut BTreeMap::from([(0u8, xv)]), &[]);
            let u = xv * xv - 3.0 * xv;
            let want = u.signum() * (2.0 * xv - 3.0);
            let got = eval(&fused, fused_root);
            assert!((got - want).abs() < 1e-5, "x={xv}: got {got}, want {want}");
            assert_eq!(got, eval(&spelled, spelled_root), "x={xv}");
        }
    }

    #[test]
    fn lower_dwrt_gives_a_magnitude_comparison_a_zero_derivative() {
        for op in [OpKind::AbsLt, OpKind::AbsLe, OpKind::AbsGt, OpKind::AbsGe] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let mask = a.push_binary(op, x, y);
            let square = a.push_binary(OpKind::Mul, x, x);
            let expr = a.push_ternary(OpKind::If, mask, square, y);
            let wrt = a.push_const(0.0);
            let root = a.push_binary(OpKind::Dwrt, expr, wrt);
            // The mask is a step function: it is kept as the selector and
            // contributes no derivative of its own.
            let (lowered, lroot) = lower_dwrt_owned(&a, root).expect("lower_dwrt mask");
            assert_eq!(lowered.at(lroot).kind(), OpKind::If);
            assert_eq!(lowered.at(lroot).kids()[0].kind(), op);
        }
    }

    #[test]
    fn lower_dwrt_differentiates_neg_mul_add() {
        // d/dX (10 - (X * (X + 2))) = -(2X + 2)
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let two = a.push_const(2.0);
        let ten = a.push_const(10.0);
        let xp2 = a.push_binary(OpKind::Add, x, two);
        let expr = a.push_ternary(OpKind::NegMulAdd, x, xp2, ten);
        let wrt = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, expr, wrt);

        let (lowered, lroot) = lower_dwrt_owned(&a, root).expect("lower_dwrt NegMulAdd");
        for xv in [-3.5_f32, 0.0, 1.25, 4.0] {
            let mut vars = BTreeMap::from([(0u8, xv)]);
            let got = eval_arena(&lowered, lroot, &mut vars, &[]);
            let want = -(2.0 * xv + 2.0);
            assert!((got - want).abs() < 1e-5, "x={xv}: got {got}, want {want}");
        }
    }

    #[test]
    fn sum_fold_linearity_literal_bounds() {
        // DX(Σ_{i ∈ [0, 5)} sin(X * (i + 1))) = Σ_{i ∈ [0, 5)} (i + 1) * cos(X * (i + 1))
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let i = a.push_var(binder().var());
        let one = a.push_const(1.0);
        let ip1 = a.push_binary(OpKind::Add, i, one);
        let arg = a.push_binary(OpKind::Mul, x, ip1);
        let body = a.push_unary(OpKind::Sin, arg);
        let sum = a.push_monoid_fold(
            (Monoid::SUM, binder()),
            [Bound::Lit(0), Bound::Lit(5)],
            body,
        );
        let v0 = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, sum, v0);

        let (out, out_root) = lower_dwrt_owned(&a, root).expect("sum fold differentiates");
        assert!(
            matches!(*out.at(out_root), ExprData::Fold(_)),
            "derivative of a sum fold stays a fold"
        );
        for &xv in &[-1.25f32, 0.0, 0.37, 2.5] {
            let mut vars = BTreeMap::from([(0, xv)]);
            let got = eval_arena(&out, out_root, &mut vars, &[]);
            let expected: f32 = (0..5)
                .map(|k| {
                    let kp1 = (k + 1) as f32;
                    kp1 * libm::cosf(xv * kp1)
                })
                .sum();
            assert!(
                (got - expected).abs() < 1e-5,
                "at x={xv}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn sum_fold_linearity_uniform_upper_bound() {
        // DX(Σ_{i ∈ [0, n)} sin(X * (i + 1))) with n a Uniform
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let i = a.push_var(binder().var());
        let one = a.push_const(1.0);
        let ip1 = a.push_binary(OpKind::Add, i, one);
        let arg = a.push_binary(OpKind::Mul, x, ip1);
        let body = a.push_unary(OpKind::Sin, arg);
        let n_decl = a.declare_uniform(crate::ir::Uniform::new(4.0).decl());
        let n = a.push_uniform(n_decl);
        let sum = a.push_monoid_fold(
            (Monoid::SUM, binder()),
            [Bound::Lit(0), Bound::Value(n)],
            body,
        );
        let v0 = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, sum, v0);

        let (out, out_root) =
            lower_dwrt_owned(&a, root).expect("uniform-bounded sum differentiates");
        // Verify the upper bound child is preserved as the same Uniform.
        let red_node = out.at(out_root);
        let (ExprData::Fold(_), &[_, _, hi_child]) = (red_node.get(), &*red_node.kids()) else {
            panic!("expected value-bounded Fold, got {:?}", *red_node);
        };
        assert_eq!(*hi_child, ExprData::Uniform(n_decl));

        for &(n_val, xv) in &[(0.0f32, 0.7), (3.0, 0.7), (6.0, -0.4)] {
            let mut vars = BTreeMap::from([(0, xv)]);
            let got = eval_arena(&out, out_root, &mut vars, &[n_val]);
            let expected: f32 = (0..(n_val as usize))
                .map(|k| {
                    let kp1 = (k + 1) as f32;
                    kp1 * libm::cosf(xv * kp1)
                })
                .sum();
            assert!(
                (got - expected).abs() < 1e-5,
                "at n={n_val}, x={xv}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn sum_fold_nested_and_second_derivatives() {
        // f(X, Y) = Σ_{i ∈ [0, 3)} Σ_{j ∈ [0, 4)} (i + 1) * (j + 1) * X² * Y
        // DXX(f) = Σ_i Σ_j 2 * (i + 1) * (j + 1) * Y
        // DXY(f) = Σ_i Σ_j 2 * (i + 1) * (j + 1) * X
        // DYY(f) = 0.0 (constant-zero peephole collapses both folds!)
        let b_inner = Binder::from_slot(0).expect("slot 0");
        let b_outer = Binder::from_slot(1).expect("slot 1");

        let build = || {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let i = a.push_var(b_outer.var());
            let j = a.push_var(b_inner.var());
            let one = a.push_const(1.0);
            let ip1 = a.push_binary(OpKind::Add, i, one);
            let jp1 = a.push_binary(OpKind::Add, j, one);
            let coeff = a.push_binary(OpKind::Mul, ip1, jp1);
            let x2 = a.push_binary(OpKind::Mul, x, x);
            let x2y = a.push_binary(OpKind::Mul, x2, y);
            let term = a.push_binary(OpKind::Mul, coeff, x2y);
            let inner =
                a.push_monoid_fold((Monoid::SUM, b_inner), [Bound::Lit(0), Bound::Lit(4)], term);
            let outer = a.push_monoid_fold(
                (Monoid::SUM, b_outer),
                [Bound::Lit(0), Bound::Lit(3)],
                inner,
            );
            (a, outer)
        };

        // Σ_{i=0..3} (i+1) * Σ_{j=0..4} (j+1) = (1+2+3) * (1+2+3+4) = 6 * 10 = 60.
        let xv = 2.5f32;
        let yv = -1.5f32;

        // DXX
        let (mut a, outer) = build();
        let vx = a.push_const(0.0);
        let dx = a.push_binary(OpKind::Dwrt, outer, vx);
        let dxx = a.push_binary(OpKind::Dwrt, dx, vx);
        let (out, out_root) = lower_dwrt_owned(&a, dxx).expect("DXX of nested sum");
        let mut vars = BTreeMap::from([(0, xv), (1, yv)]);
        let got = eval_arena(&out, out_root, &mut vars, &[]);
        assert!((got - 2.0 * 60.0 * yv).abs() < 1e-4, "DXX got {got}");

        // DXY
        let (mut a, outer) = build();
        let vx = a.push_const(0.0);
        let vy = a.push_const(1.0);
        let dx = a.push_binary(OpKind::Dwrt, outer, vx);
        let dxy = a.push_binary(OpKind::Dwrt, dx, vy);
        let (out, out_root) = lower_dwrt_owned(&a, dxy).expect("DXY of nested sum");
        let mut vars = BTreeMap::from([(0, xv), (1, yv)]);
        let got = eval_arena(&out, out_root, &mut vars, &[]);
        assert!((got - 2.0 * 60.0 * xv).abs() < 1e-4, "DXY got {got}");

        // DYY collapses to Const(0.0)
        let (mut a, outer) = build();
        let vy = a.push_const(1.0);
        let dy = a.push_binary(OpKind::Dwrt, outer, vy);
        let dyy = a.push_binary(OpKind::Dwrt, dy, vy);
        let (out, out_root) = lower_dwrt_owned(&a, dyy).expect("DYY of nested sum");
        assert!(
            is_const_zero(&out, out_root),
            "DYY of linear-in-Y nested sum must collapse to 0.0, got {:?}",
            *out.at(out_root)
        );
    }

    #[test]
    fn sum_fold_dwrt_inside_and_around_fold() {
        // DX(Σ_{i ∈ [0, 4)} DX(X³ * (i + 1))) = Σ_{i ∈ [0, 4)} 6 * X * (i + 1)
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let i = a.push_var(binder().var());
        let one = a.push_const(1.0);
        let ip1 = a.push_binary(OpKind::Add, i, one);
        let x2 = a.push_binary(OpKind::Mul, x, x);
        let x3 = a.push_binary(OpKind::Mul, x2, x);
        let term = a.push_binary(OpKind::Mul, x3, ip1);
        let vx = a.push_const(0.0);
        let inner_dx = a.push_binary(OpKind::Dwrt, term, vx);
        let sum = a.push_monoid_fold(
            (Monoid::SUM, binder()),
            [Bound::Lit(0), Bound::Lit(4)],
            inner_dx,
        );
        let outer_dx = a.push_binary(OpKind::Dwrt, sum, vx);

        let (out, out_root) = lower_dwrt_owned(&a, outer_dx).expect("DX(Σ DX(f))");
        let xv = 1.75f32;
        let mut vars = BTreeMap::from([(0, xv)]);
        let got = eval_arena(&out, out_root, &mut vars, &[]);
        // 6 * xv * (1 + 2 + 3 + 4) = 60 * xv
        let expected = 60.0 * xv;
        assert!(
            (got - expected).abs() < 1e-4,
            "got {got}, expected {expected}"
        );
    }

    #[test]
    fn sum_fold_shadowed_binder_is_zero() {
        // ∂/∂(Var(4)) Σ_{Var(4) ∈ [0, 5)} Var(4) = 0.0 (inner binder shadows outer var).
        // Even if the body contains an undifferentiable op on the shadowed binder,
        // pass 1 must not mark it because the derivative is identically 0.
        let mut a = ExprArena::new();
        let bvar = binder().var();
        let i = a.push_var(bvar);
        let body = a.push_unary(OpKind::Bits, i);
        let sum = a.push_monoid_fold(
            (Monoid::SUM, binder()),
            [Bound::Lit(0), Bound::Lit(5)],
            body,
        );
        let v_binder = a.push_const(f32::from(bvar));
        let root = a.push_binary(OpKind::Dwrt, sum, v_binder);

        let (out, out_root) = lower_dwrt_owned(&a, root).expect("shadowed binder is 0");
        assert!(
            is_const_zero(&out, out_root),
            "expected Const(0.0), got {:?}",
            *out.at(out_root)
        );
    }

    #[test]
    fn sum_fold_constant_body_and_empty_range_simplify_to_zero() {
        // Constant (X-independent) body inside a SUM fold collapses to 0.0 without a loop.
        let mut a = ExprArena::new();
        let y = a.push_var(1);
        let i = a.push_var(binder().var());
        let body = a.push_binary(OpKind::Add, y, i);
        let sum = a.push_monoid_fold(
            (Monoid::SUM, binder()),
            [Bound::Lit(0), Bound::Lit(8)],
            body,
        );
        let vx = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, sum, vx);

        let (out, out_root) = lower_dwrt_owned(&a, root).expect("constant-in-X sum");
        assert!(
            is_const_zero(&out, out_root),
            "expected Const(0.0), got {:?}",
            *out.at(out_root)
        );

        // Empty range [3, 3) collapses to 0.0 directly.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let sum = a.push_monoid_fold((Monoid::SUM, binder()), [Bound::Lit(3), Bound::Lit(3)], x);
        let vx = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, sum, vx);

        let (out, out_root) = lower_dwrt_owned(&a, root).expect("empty sum");
        assert!(
            is_const_zero(&out, out_root),
            "expected Const(0.0), got {:?}",
            *out.at(out_root)
        );
    }

    #[test]
    fn sum_fold_with_binder_indexed_gather_differentiates() {
        // Σ_{i ∈ [0, 4)} (X * Gather(buf, 0, i)) -> Σ_{i ∈ [0, 4)} Gather(buf, 0, i)
        use crate::ir::arena::{BufferDecl, BufferIdentity};
        let mut a = ExprArena::new();
        let b = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 1,
            height: 4,
        });
        let x = a.push_var(0);
        let zero = a.push_const(0.0);
        let i = a.push_var(binder().var());
        let g = a.push_gather(b, zero, i);
        let body = a.push_binary(OpKind::Mul, x, g);
        let sum = a.push_monoid_fold(
            (Monoid::SUM, binder()),
            [Bound::Lit(0), Bound::Lit(4)],
            body,
        );
        let root = a.push_binary(OpKind::Dwrt, sum, zero);

        let (out, out_root) = lower_dwrt_owned(&a, root).expect("binder-indexed gather in sum");
        let red = out.at(out_root);
        let (ExprData::Fold(_), &[_, d_step]) = (red.get(), &*red.kids()) else {
            panic!("expected literal Fold, got {:?}", *red);
        };
        assert!(
            d_step
                .kids()
                .iter()
                .any(|k| matches!(**k, ExprData::Op(OpKind::Gather))),
            "d(X * Gather(b, 0, i))/dX should simplify to Add(acc, Gather(b, 0, i)), got {:?}",
            *d_step
        );
    }

    /// A uniform is a value, never an extent — and that used to need a test,
    /// because the extent was a `Const` child and an arena could be
    /// hand-built (or *rewritten*) into holding a `Uniform` there, at which
    /// point the unroll would have read a slot index as a trip count. A known
    /// extent is a `Bound::Lit` in the `Reduce` node's `lo` and `hi`, header
    /// data and never an `ExprId`, so there is no child to put a uniform in.
    /// A `Bound::Value` is a child after the body, which the next test pins;
    /// the property below — the other side of the same rule — is the half that
    /// was always about semantics.
    #[test]
    fn an_extent_is_not_an_expression() {
        let mut a = ExprArena::new();
        let body = a.push_var(4);
        let red = a.push_monoid_fold(
            (Monoid::SUM, binder()),
            [Bound::Lit(0), Bound::Lit(4)],
            body,
        );
        let ExprData::Fold(_) = *a.at(red) else {
            panic!("expected a range fold");
        };
        assert_eq!(a.at(red).known_range().expect(KNOWN_RANGE).len(), 4);
        // The trip count is not reachable from the node's children (only init and step),
        // so no rewrite can substitute anything for it.
        assert_eq!(a.at(red).children().count(), 2);
    }

    /// A bound that is a value *is* a child, after init and step: the term a rewrite
    /// can reach, so a uniform count is substitutable where a literal one is
    /// not. The fold's range is then not known.
    #[test]
    fn a_value_bound_is_a_child_after_the_body() {
        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(4);
        let decl = a.declare_uniform(crate::ir::Uniform::new(4.0).decl());
        let count = a.push_uniform(decl);
        let acc = Binder::from_slot(1).expect("slot 1");
        let red = a.push_fold(
            Fold::new(binder(), acc),
            [Bound::Lit(0), Bound::Value(count)],
            [init, body],
        );
        assert_eq!(&*a.at(red).kids(), &[a.at(init), a.at(body), a.at(count)]);
        assert_eq!(a.at(red).known_range(), None);
    }

    #[test]
    fn a_word_encoding_a_fold_coefficient_is_constant_along_spatial_axes() {
        let mut a = ExprArena::new();
        let i = a.push_var(binder().var());
        let idx = a.push_unary(OpKind::TruncToInt, i);
        let bias = a.push_lit(Lit::Int(127));
        let exp = a.push_binary(OpKind::IAdd, bias, idx);
        let shift = a.push_const(23.);
        let bits = a.push_binary(OpKind::Shl, exp, shift);
        let power = a.push_unary(OpKind::Float, bits);
        let zero = a.push_const(0.);
        let sum = a.push_monoid_fold(
            (Monoid::ISUM, binder()),
            [Bound::Lit(0), Bound::Lit(5)],
            idx,
        );
        let total = a.push_unary(OpKind::IntToFloat, sum);
        for coefficient in [power, total] {
            let dx = a.push_binary(OpKind::Dwrt, coefficient, zero);
            let (out, root) = lower_dwrt_owned(&a, dx).expect("invariant coefficient");
            assert!(matches!(*out.at(root), ExprData::Const(Lit::Real(0.0))));
        }
        let x = a.push_var(0);
        let word = a.push_unary(OpKind::TruncToInt, x);
        let moving = a.push_unary(OpKind::Float, word);
        let dx = a.push_binary(OpKind::Dwrt, moving, zero);
        assert!(lower_dwrt_owned(&a, dx).is_err());
    }

    #[test]
    fn real_observation_of_a_quantized_word_is_a_step() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let zero = a.push_const(0.);
        let literal = a.push_lit(Lit::Int(255));
        let word = a.push_unary(OpKind::TruncToInt, x);
        let address = a.push_binary(OpKind::BitAnd, word, literal);
        let observed = a.push_unary(OpKind::IntToFloat, address);
        let value = a.push_binary(OpKind::Add, observed, x);
        let dx = a.push_binary(OpKind::Dwrt, value, zero);
        let (out, root) = lower_dwrt_owned(&a, dx).expect("real staircase plus X");
        assert!(matches!(*out.at(root), ExprData::Const(Lit::Real(1.0))));

        let bad_shift = a.push_binary(OpKind::Shl, word, x);
        let observed = a.push_unary(OpKind::IntToFloat, bad_shift);
        let dx = a.push_binary(OpKind::Dwrt, observed, zero);
        assert!(lower_dwrt_owned(&a, dx).is_err());

        let raw = a.push_unary(OpKind::Bits, x);
        let mixed = a.push_binary(OpKind::BitAnd, raw, literal);
        let observed = a.push_unary(OpKind::IntToFloat, mixed);
        let dx = a.push_binary(OpKind::Dwrt, observed, zero);
        assert!(lower_dwrt_owned(&a, dx).is_err());
    }

    /// `is_err()` alone can't tell a specific "no rule for this op" message
    /// apart from the generic per-arity fallback (`"no derivative rule for
    /// this {unary,binary,ternary} op"`), since both are `Err`. Assert the
    /// exact message everywhere below so a deleted specific-op arm — which
    /// falls through to the generic one — is observable.
    #[test]
    fn lower_dwrt_refuses_integer_domain_and_raw_memory_ops() {
        const BOUND_MEMORY: &str = "lower_dwrt: cannot differentiate a bound-memory read";
        const INT_BIT: &str = "lower_dwrt: cannot differentiate integer/bit-manipulation ops";

        // The unary integer-domain arm: the two conversions and the two
        // reinterpretations. Each is its own alternative in the grouped arm,
        // so each is tried. Wrapping a Gather (itself undifferentiable)
        // distinguishes the arm's own message from a leaked child error — if
        // `push_deriv_children`'s arm wrongly marked the operand as needing a
        // derivative, the child's `BOUND_MEMORY` error would surface here
        // instead of `INT_BIT`.
        use crate::ir::arena::{BufferDecl, BufferIdentity};
        for op in [
            OpKind::TruncToInt,
            OpKind::IntToFloat,
            OpKind::Bits,
            OpKind::Float,
        ] {
            let mut a = ExprArena::new();
            let b = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 2,
                height: 1,
            });
            let gx = a.push_var(0);
            let zero = a.push_const(0.0);
            let g = a.push_gather(b, gx, zero);
            let e = a.push_unary(op, g);
            let v0 = a.push_const(0.0);
            let root = a.push_binary(OpKind::Dwrt, e, v0);
            match lower_dwrt_owned(&a, root) {
                Err(msg) => assert_eq!(msg, INT_BIT, "for {op:?}"),
                Ok(_) => panic!("expected {INT_BIT:?} for {op:?}"),
            }
        }

        // IAdd/Shl/Shr/BitAnd/BitOr and the word arithmetic, at
        // the binary-op level. Each is its own alternative in the grouped arm,
        // so testing only `IAdd` would let any of the others fall through
        // to the generic per-arity fallback — a different message, or worse, a
        // derivative — while this test still passed.
        for op in [
            OpKind::IAdd,
            OpKind::Shl,
            OpKind::Shr,
            OpKind::BitAnd,
            OpKind::BitOr,
            OpKind::BitXor,
            OpKind::ISub,
            OpKind::IMul,
            OpKind::IMin,
            OpKind::IMax,
            OpKind::Sar,
            OpKind::UAddSat,
            OpKind::UMin,
        ] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let e = a.push_binary(op, x, y);
            let v0 = a.push_const(0.0);
            let root = a.push_binary(OpKind::Dwrt, e, v0);
            match lower_dwrt_owned(&a, root) {
                Err(msg) => assert_eq!(msg, INT_BIT, "for {op:?}"),
                Ok(_) => panic!("expected {INT_BIT:?} for {op:?}"),
            }
        }

        for op in [OpKind::BitMatXor, OpKind::BitMatOr] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let e = a.push_ternary(op, x, x, x);
            let v0 = a.push_const(0.0);
            let root = a.push_binary(OpKind::Dwrt, e, v0);
            match lower_dwrt_owned(&a, root) {
                Err(msg) => assert_eq!(msg, INT_BIT, "for {op:?}"),
                Ok(_) => panic!("expected {INT_BIT:?} for {op:?}"),
            }
        }

        // A Gather whose index moves with the variable cannot be
        // differentiated, and neither can its lowered RawGather form. (An
        // index that does *not* move is a constant — see
        // `a_tabulation_is_a_constant_wherever_its_index_is`.)
        let mut a = ExprArena::new();
        let b = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 2,
            height: 1,
        });
        let gx = a.push_var(0);
        let zero = a.push_const(0.0);
        let g = a.push_gather(b, gx, zero);
        let v0 = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, g, v0);
        match lower_dwrt_owned(&a, root) {
            Err(msg) => assert_eq!(msg, BOUND_MEMORY),
            Ok(_) => panic!("expected {BOUND_MEMORY:?}"),
        }

        let mut a2 = ExprArena::new();
        let b2 = a2.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 2,
            height: 1,
        });
        let gx2 = a2.push_var(0);
        let zero2 = a2.push_const(0.0);
        let g2 = a2.push_gather(b2, gx2, zero2);
        let raw_root = expand_gather(&mut a2, g2);
        let v0b = a2.push_const(0.0);
        let root2 = a2.push_binary(OpKind::Dwrt, raw_root, v0b);
        match lower_dwrt_owned(&a2, root2) {
            Err(msg) => assert_eq!(msg, BOUND_MEMORY),
            Ok(_) => panic!("expected {BOUND_MEMORY:?}"),
        }
    }

    /// **A tabulation is a constant wherever its index is.** A piece table
    /// read at a reduce binder — the shape `fonts::loop_blinn` builds — has a
    /// coordinate-free address, so it is a number as far as X is concerned
    /// and its derivative is 0; a table read at X itself still has no
    /// derivative here, because differentiating through the address needs the
    /// code the tabulation replaced.
    ///
    /// Both halves, and both spellings (`Gather` and the `RawGather` it
    /// lowers to), because a rule that answered 0 for the second half would
    /// be a silent miscompile rather than an error.
    #[test]
    fn a_tabulation_is_a_constant_wherever_its_index_is() {
        use crate::ir::arena::{BufferDecl, BufferIdentity, REDUCE_BINDER_BASE};

        // `index_from(&mut arena)` builds the gather's row index.
        let table = |index_from: &dyn Fn(&mut ExprArena) -> ExprId| {
            let mut a = ExprArena::new();
            let b = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 4,
                height: 4,
            });
            let col = a.push_const(0.0);
            let row = index_from(&mut a);
            let g = a.push_gather(b, col, row);
            (a, b, col, row, g)
        };

        // Indexed by the reduce binder: constant in X, so `d/dX` is 0.
        let (mut a, _, _, _, g) = table(&|a| a.push_var(REDUCE_BINDER_BASE));
        let x_axis = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, g, x_axis);
        let (lowered, lroot) =
            lower_dwrt_owned(&a, root).expect("a binder-indexed read is a constant");
        assert!(
            matches!(*lowered.at(lroot), ExprData::Const(Lit::Real(v)) if v == 0.0),
            "expected Const(0.0), got {:?}",
            *lowered.at(lroot)
        );

        // The same read, one pass later: `RawGather` over the lowered address,
        // still constant in X.
        let (mut a, _, _, _, g) = table(&|a| a.push_var(REDUCE_BINDER_BASE));
        let raw = expand_gather(&mut a, g);
        let x_axis = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, raw, x_axis);
        let (lowered, lroot) =
            lower_dwrt_owned(&a, root).expect("a binder-indexed read is a constant");
        assert!(
            matches!(*lowered.at(lroot), ExprData::Const(Lit::Real(v)) if v == 0.0),
            "expected Const(0.0), got {:?}",
            *lowered.at(lroot)
        );

        // Indexed by X: the address moves, and there is no rule for that.
        let (mut a, _, _, _, g) = table(&|a| a.push_var(0));
        let x_axis = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, g, x_axis);
        match lower_dwrt_owned(&a, root) {
            Err(msg) => assert_eq!(msg, "lower_dwrt: cannot differentiate a bound-memory read"),
            Ok(_) => panic!("an X-indexed table read has no derivative here"),
        }

        // And the derivative is per-variable, not per-node: the same
        // X-indexed read is a constant in Y.
        let (mut a, _, _, _, g) = table(&|a| a.push_var(0));
        let y_axis = a.push_const(1.0);
        let root = a.push_binary(OpKind::Dwrt, g, y_axis);
        let (lowered, lroot) =
            lower_dwrt_owned(&a, root).expect("an X-indexed read is constant in Y");
        assert!(
            matches!(*lowered.at(lroot), ExprData::Const(Lit::Real(v)) if v == 0.0),
            "expected Const(0.0), got {:?}",
            *lowered.at(lroot)
        );
    }

    #[test]
    fn rebuilding_a_caller_and_its_sites_visits_each_expression_once() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let site = arena.push_binary(OpKind::Sub, x, y);
        let caller = arena.push_binary(OpKind::Mul, site, site);
        let mut roots = [caller, site, caller, x];
        let mut visits = 0;
        rebuild_many(&mut arena, &mut roots, |a, data, _| {
            visits += 1;
            matches!(data, ExprData::Var(0)).then(|| a.push_const(7.))
        });
        assert_eq!(visits, 4);
        let [caller, site, again, replaced] = roots;
        assert_eq!(again, caller);
        assert_ne!(x, replaced);
        assert_eq!(&*arena.at(caller).kids(), &[arena.at(site), arena.at(site)]);
        assert_eq!(&*arena.at(site).kids(), &[arena.at(replaced), arena.at(y)]);
    }

    #[test]
    fn rebuild_copies_variadic_children_in_order() {
        // `copy_node`'s variadic arm copies its remapped children, in order,
        // with a second four-child node before it in the arena so that its
        // edges do not start at the arena's first.
        let mut a = ExprArena::new();
        let p = a.push_var(0);
        let _throwaway = a.push_nary(OpKind::Tuple, &[p, p, p, p]);

        let x = a.push_var(0);
        let y = a.push_var(1);
        let i = a.push_var(4);
        let j = a.push_var(5);
        let root = a.push_nary(OpKind::Tuple, &[x, y, i, j]);

        // Any rebuild pass runs every reachable node through `copy_node` for
        // its non-matching arms; `expand_transcendentals` is the simplest
        // public one and this arena has nothing for it to actually lower.
        let new_root = expand_transcendentals(&mut a, root);
        let tuple = a.at(new_root);
        assert!(
            matches!(*tuple, ExprData::Op(OpKind::Tuple)),
            "expected a rebuilt Tuple, got {:?}",
            *tuple
        );
        let children = tuple.kids();
        assert_eq!(children.len(), 4, "wrong slice length");
        for (child, expected_var) in children.iter().zip([0u8, 1, 4, 5]) {
            assert!(
                matches!(**child, ExprData::Var(v) if v == expected_var),
                "child {child:?} should be Var({expected_var})"
            );
        }
    }

    /// `Dwrt` is `Binary(expr, var)` and nothing else; the arena refuses any
    /// other arity where the node is built, which is earlier than `lower_dwrt`
    /// can.
    #[test]
    #[should_panic(expected = "Dwrt is not a unary op")]
    fn the_arena_refuses_dwrt_as_a_unary_node() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        a.push_unary(OpKind::Dwrt, x);
    }

    #[test]
    #[should_panic(expected = "Dwrt is not a ternary op")]
    fn the_arena_refuses_dwrt_as_a_ternary_node() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let z = a.push_const(0.0);
        a.push_ternary(OpKind::Dwrt, x, y, z);
    }

    /// `push_nary` does not check arity, so a `Dwrt` of any child count can
    /// still be built through it; the pass must refuse every count but two
    /// outright, not silently reinterpret it. Two children through
    /// `push_nary` is simply a `Binary` `Dwrt`: a node's view is its count.
    #[test]
    fn lower_dwrt_refuses_a_malformed_dwrt_shape() {
        const MALFORMED: &str = "lower_dwrt: malformed Dwrt node (must be Binary(expr, var))";

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c = a.push_const(0.0);
        for children in [&[x][..], &[x, y, c], &[x, y, c, x]] {
            let root = a.push_nary(OpKind::Dwrt, children);
            match lower_dwrt_owned(&a, root) {
                Err(msg) => assert_eq!(msg, MALFORMED, "{} children", children.len()),
                Ok(_) => panic!("expected {MALFORMED:?} for {} children", children.len()),
            }
        }
    }
}

// ─────────────────────────── Passes as optimizers ────────────────────────────
//
// The two passes the runtime tier runs before saturation, as
// [`Optimize`](crate::ir::optimize::Optimize) values so the tier can spell its
// pipeline as a composition instead of three hand-sequenced calls whose order
// only a comment enforces.
//
// Each reports `Unchanged` where its `_owned` wrapper would have cloned the
// arena to say "nothing to do" — the clone was pure waste, and the type now
// has a way to decline it.

use crate::ir::optimize::{Optimize, Rewritten};

/// Replace every `Ref` with its referent.
///
/// Used when the consumer requires a flat expression.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpandRefs;

impl Optimize for ExpandRefs {
    fn optimize(&mut self, arena: &ExprArena, root: ExprId) -> Rewritten {
        if !arena.names_a_kernel() {
            return Rewritten::Unchanged;
        }
        let mut owned = arena.clone();
        let new_root = expand_refs(&mut owned, root);
        Rewritten::Changed(owned, new_root)
    }
}

/// Resolve `Dwrt` (symbolic differentiation) into ordinary arithmetic.
///
/// Runs BEFORE saturation, and the order matters: differentiation manufactures
/// constants — the winding kernels' `d = X − f(Y)` gives `DX(d) = 1` and, for
/// a straight edge, a constant `DY(d)`, making the whole gradient magnitude
/// `√(DX²+DY²)` a compile-time number — and constant folding can only cascade
/// over constants that exist by the time it runs. Lowering after the e-graph
/// leaves those folds permanently on the table, because nothing folds
/// post-extraction.
///
/// Declines on a genuinely non-differentiable op, which stops the pipeline:
/// the term compiles unoptimized and the compile entry's own `lower_dwrt`
/// reports the same error loudly, at the layer that can name it.
#[derive(Clone, Copy, Debug, Default)]
pub struct LowerDwrt;

impl Optimize for LowerDwrt {
    fn optimize(&mut self, arena: &ExprArena, root: ExprId) -> Rewritten {
        if !arena.term(root).has_dwrt() {
            return Rewritten::Unchanged;
        }
        let mut owned = arena.clone();
        match lower_dwrt(&mut owned, root) {
            Ok(new_root) => Rewritten::Changed(owned, new_root),
            Err(_) => Rewritten::Declined,
        }
    }
}

#[cfg(test)]
mod ref_expansion_tests {
    use super::*;
    use crate::ir::expr::ExprData;
    use crate::ir::kernel::Kernel;
    use crate::ir::optimize::Rewritten;

    /// `√((X − 1.5)² + Y²) − 0.75` — arithmetic with shared subterms, so a
    /// splice that broke DAG sharing would show up in the node count.
    fn circle() -> Kernel {
        let dx = Kernel::x().sub(&Kernel::constant(1.5));
        let dy = Kernel::y();
        dx.mul(&dx)
            .add(&dy.mul(&dy))
            .sqrt()
            .sub(&Kernel::constant(0.75))
    }

    /// Every pass has an identity fast-path, and this one carries the
    /// determinism of the runtime pipeline: a tier that gained a step must
    /// emit the same kernel it did before for every kernel with no reference
    /// in it, which is every kernel production builds today.
    #[test]
    fn expansion_is_an_identity_when_nothing_is_named() {
        let k = circle();
        let mut arena = ExprArena::new();
        let root = arena.splice_term(k.term());
        let (out, out_root) = expand_refs_owned(&arena, root);
        assert_eq!(out_root, root, "the root cannot move");
        assert_eq!(out.len(), arena.len(), "no node may be added or dropped");
        assert_eq!(
            out.term(out_root).canonical().key,
            arena.term(root).canonical().key
        );
        assert!(matches!(
            ExpandRefs.optimize(&arena, root),
            Rewritten::Unchanged
        ));
    }

    /// `link` splices the bodies it is given — here not the store's — once
    /// per key, links a body's own references through the same map first,
    /// and leaves a key it was not given a reference.
    #[test]
    fn link_splices_the_bodies_it_is_given_and_leaves_the_rest() {
        let key_of = |k: &Kernel| match k.root().get() {
            ExprData::Ref(r) => r.key(),
            other => panic!("expected a reference, got {other:?}"),
        };
        let inner = Kernel::y().by_ref();
        let outer_body = Kernel::x().add(&inner);
        let outer = outer_body.by_ref();
        let unlinked = Kernel::constant(2.0).by_ref();
        let program = outer.mul(&outer).add(&unlinked);

        // `inner` is linked to 7, which is not what the store holds for it.
        let mut seven = ExprArena::new();
        let seven_root = seven.push_const(7.0);
        let mut outer_arena = ExprArena::new();
        let outer_root = outer_arena.splice_term(outer_body.term());
        let bodies = BTreeMap::from([
            (key_of(&inner), (seven, seven_root)),
            (key_of(&outer), (outer_arena, outer_root)),
        ]);
        let mut linked = ExprArena::new();
        let root = linked.splice_term(program.term());
        let root = link(&mut linked, root, &bodies);

        let sum = linked.at(root);
        let (ExprData::Op(OpKind::Add), &[product, rest]) = (sum.get(), &*sum.kids()) else {
            panic!("expected a sum, got {}", linked.display(root));
        };
        assert!(matches!(rest.get(), ExprData::Ref(r) if r.key() == key_of(&unlinked)));
        let (ExprData::Op(OpKind::Mul), &[a, b]) = (product.get(), &*product.kids()) else {
            panic!(
                "expected a product, got {}",
                linked.display(linked.id_of(product))
            );
        };
        assert_eq!(a, b, "one name is one node, however often it is read");
        let (ExprData::Op(OpKind::Add), &[x, c]) = (a.get(), &*a.kids()) else {
            panic!("expected X + 7, got {}", linked.display(linked.id_of(a)));
        };
        assert_eq!(*x, ExprData::Var(0));
        assert_eq!(*c, ExprData::Const(Lit::Real(7.0)));
    }

    #[test]
    fn differentiating_a_reference_keeps_a_named_partial() {
        let named = Kernel::x().mul(&Kernel::x()).by_ref().dx();
        let mut arena = ExprArena::new();
        let root = arena.splice_term(named.term());
        let (a, value) = lower_dwrt_owned(&arena, root).unwrap();
        assert!(matches!(a.at(value).get(), ExprData::Ref(_)));
        assert!(!a.term(value).has_dwrt());
    }

    /// An *open* term — a `Kernel::over` body still holding its binder's
    /// placeholder — has no identity to name it by: the binder's rename
    /// cannot reach through a name, so expansion would put back an index
    /// nothing binds.
    #[test]
    #[should_panic(expected = "an open term has no identity")]
    fn naming_an_open_term_is_refused() {
        let _refused = Kernel::sum_over(3, |i| i.by_ref());
    }
}

#[cfg(test)]
mod expand_gather_index_tests {
    use super::*;
    use crate::ir::arena::{BufferDecl, BufferIdentity};

    #[test]
    fn skips_redundant_floors_and_shares_row_start_across_sibling_gathers() {
        let mut arena = ExprArena::new();
        let buf = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 64,
            height: 32,
        });
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let x0 = arena.push_unary(OpKind::Floor, x);
        let y0 = arena.push_unary(OpKind::Floor, y);
        let one = arena.push_const(1.0);
        let x1 = arena.push_binary(OpKind::Add, x0, one);

        let g0 = arena.push_gather(buf, x0, y0);
        let g1 = arena.push_gather(buf, x1, y0);
        let root = arena.push_binary(OpKind::Add, g0, g1);

        let expanded = expand_gather(&mut arena, root);

        // No redundant Floor(Floor(_)) or Floor(Add(Floor(_), 1.0)) should be
        // created by expand_gather.
        let mut floors = 0usize;
        let mut raw_gather_indices = Vec::new();
        let mut seen = arena.dag().side_table(false);
        let mut stack = alloc::vec![arena.at(expanded)];
        while let Some(node) = stack.pop() {
            if seen[node] {
                continue;
            }
            seen[node] = true;
            match node.get() {
                ExprData::Op(OpKind::Floor) => floors += 1,
                ExprData::Op(OpKind::RawGather) => {
                    let kids = node.kids();
                    raw_gather_indices.push(arena.id_of(kids[1]));
                }
                _ => {}
            }
            stack.extend(node.children());
        }
        assert_eq!(
            floors, 2,
            "only the original Floor(x) and Floor(y) should remain after expand_gather"
        );
        assert_eq!(raw_gather_indices.len(), 2);
        let row0 = arena.id_of(arena.at(raw_gather_indices[0]).kids()[0]);
        let row1 = arena.id_of(arena.at(raw_gather_indices[1]).kids()[0]);
        assert_eq!(
            row0, row1,
            "sibling gathers on the same row must share one row_start ExprId"
        );
    }

    #[test]
    fn leaves_non_gather_subtrees_untouched() {
        let mut arena = ExprArena::new();
        let buf = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 8,
        });
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let three = arena.push_const(3.0);
        let one = arena.push_const(1.0);
        let two = arena.push_const(2.0);

        // Deliberately non-canonical / fusable / double-floored arithmetic
        // outside Gather: expand_gather must NOT rewrite any of it.
        let mul = arena.push_binary(OpKind::Mul, x, three);
        let unfused = arena.push_binary(OpKind::Add, mul, y);
        let const_sum = arena.push_binary(OpKind::Add, one, two);
        let inner_floor = arena.push_unary(OpKind::Floor, y);
        let double_floor = arena.push_unary(OpKind::Floor, inner_floor);
        let rhs_sum = arena.push_binary(OpKind::Add, const_sum, double_floor);
        let non_gather = arena.push_binary(OpKind::Add, unfused, rhs_sum);

        let g = arena.push_gather(buf, x, y);
        let root = arena.push_binary(OpKind::Add, g, non_gather);

        let expanded = expand_gather(&mut arena, root);
        let expanded_kids = arena.at(expanded).kids();
        assert_eq!(
            arena.id_of(expanded_kids[1]),
            non_gather,
            "expand_gather must not rewrite or re-optimize nodes outside Gather"
        );
    }

    #[test]
    fn folds_constant_coordinates_and_elides_zero_row() {
        let mut arena = ExprArena::new();
        let buf = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 1,
        });
        let x = arena.push_var(0);
        let x0 = arena.push_unary(OpKind::Floor, x);
        let zero = arena.push_const(0.0);
        let g = arena.push_gather(buf, x0, zero);

        let expanded = expand_gather(&mut arena, g);
        assert!(matches!(
            *arena.at(expanded),
            ExprData::Op(OpKind::RawGather)
        ));
        let idx = arena.at(expanded).kids()[1];
        assert!(
            matches!(*idx, ExprData::Op(OpKind::Min)),
            "1D gather at y=0 should elide row_start multiply and + 0.0, got {:?}",
            *idx
        );
    }

    #[test]
    fn is_integer_valued_recognizes_compound_meaning_ops() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let ix = arena.push_unary(OpKind::Floor, x);
        let iy = arena.push_unary(OpKind::Floor, y);
        let two = arena.push_const(2.0);
        let half = arena.push_const(0.5);

        let fma = arena.push_ternary(OpKind::MulAdd, ix, two, iy);
        let fnma = arena.push_ternary(OpKind::NegMulAdd, ix, two, iy);
        let non_int = arena.push_ternary(OpKind::NegMulAdd, ix, half, iy);

        assert!(is_integer_valued(&arena, fma));
        assert!(is_integer_valued(&arena, fnma));
        assert!(!is_integer_valued(&arena, non_int));
    }

    #[test]
    fn is_integer_valued_handles_deep_shared_dag_in_linear_time() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let iy = arena.push_unary(OpKind::Floor, y);
        let mut cx = arena.push_unary(OpKind::Floor, x);
        // 32 rounds of shared-node doubling (2^32 tree paths, ~66 DAG nodes).
        for _ in 0..32 {
            let prod = arena.push_binary(OpKind::Mul, cx, iy);
            cx = arena.push_binary(OpKind::Max, cx, prod);
        }
        assert!(is_integer_valued(&arena, cx));
    }
}

#[cfg(test)]
mod lowering_target_tests {
    use super::*;
    use crate::ir::arena::{BufferDecl, BufferIdentity};

    fn has_op(arena: &ExprArena, root: ExprId, target: OpKind) -> bool {
        arena
            .at(root)
            .descendants()
            .any(|n| matches!(*n, ExprData::Op(op) if op == target))
    }

    #[test]
    fn cpu_and_wasm_expand_transcendentals_and_differ_on_atan2_division() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let root = a.push_binary(OpKind::Atan2, y, x);

        let (cpu_a, cpu_root) = LoweringTarget::CPU.legalize_back(&a, root, &|_| false);
        let (compat_a, compat_root) = legalize_back(&a, root, &|_| false);
        assert_eq!(cpu_a.len(), compat_a.len());
        assert_eq!(cpu_root, compat_root);
        assert!(!has_op(&cpu_a, cpu_root, OpKind::Atan2));
        assert!(has_op(&cpu_a, cpu_root, OpKind::Recip));
        assert!(!has_op(&cpu_a, cpu_root, OpKind::Div));

        let (wasm_a, wasm_root) = LoweringTarget::WASM.legalize_back(&a, root, &|_| false);
        assert!(!has_op(&wasm_a, wasm_root, OpKind::Atan2));
        assert!(!has_op(&wasm_a, wasm_root, OpKind::Recip));
        assert!(has_op(&wasm_a, wasm_root, OpKind::Div));
    }

    #[test]
    fn gpu_preserves_domain_guarded_transcendentals_and_2d_gathers() {
        for op in [
            OpKind::Sin,
            OpKind::Cos,
            OpKind::Tan,
            OpKind::Asin,
            OpKind::Acos,
            OpKind::Atan,
            OpKind::Exp,
            OpKind::Exp2,
            OpKind::Ln,
            OpKind::Log2,
            OpKind::Log10,
        ] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let root = a.push_unary(op, x);
            let (gpu_a, gpu_root) = LoweringTarget::GPU.legalize_back(&a, root, &|_| false);
            assert!(has_op(&gpu_a, gpu_root, op), "{op:?} must survive on GPU");
            assert!(
                matches!(*gpu_a.at(gpu_root), ExprData::Op(OpKind::If)),
                "{op:?} must be domain-guarded on GPU"
            );
            assert!(
                !has_op(&gpu_a, gpu_root, OpKind::Shl) && !has_op(&gpu_a, gpu_root, OpKind::Shr),
                "{op:?} must not expand into bit-hack polynomials on GPU"
            );
        }

        // Atan2 stays native and domain-guarded.
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let root = a.push_binary(OpKind::Atan2, y, x);
        let (gpu_a, gpu_root) = LoweringTarget::GPU.legalize_back(&a, root, &|_| false);
        assert!(has_op(&gpu_a, gpu_root, OpKind::Atan2));
        assert!(matches!(*gpu_a.at(gpu_root), ExprData::Op(OpKind::If)));

        // Pow lowers to guarded native Log2 + Exp2 (no polynomial shifts).
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let root = a.push_binary(OpKind::Pow, x, y);
        let (gpu_a, gpu_root) = LoweringTarget::GPU.legalize_back(&a, root, &|_| false);
        assert!(has_op(&gpu_a, gpu_root, OpKind::Log2));
        assert!(has_op(&gpu_a, gpu_root, OpKind::Exp2));
        assert!(!has_op(&gpu_a, gpu_root, OpKind::Shl));
        assert!(!has_op(&gpu_a, gpu_root, OpKind::Shr));

        // 2D Gather survives on GPU and flattens to RawGather on CPU/WASM.
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 5,
            height: 3,
        });
        let (x, y) = (a.push_var(0), a.push_var(1));
        let root = a.push_gather(buf, x, y);

        let (gpu_a, gpu_root) = LoweringTarget::GPU.legalize_back(&a, root, &|_| false);
        assert!(has_op(&gpu_a, gpu_root, OpKind::Gather));
        assert!(!has_op(&gpu_a, gpu_root, OpKind::RawGather));

        for target in [LoweringTarget::CPU, LoweringTarget::WASM] {
            let (out_a, out_root) = target.legalize_back(&a, root, &|_| false);
            assert!(!has_op(&out_a, out_root, OpKind::Gather));
            assert!(has_op(&out_a, out_root, OpKind::RawGather));
        }
    }
}
