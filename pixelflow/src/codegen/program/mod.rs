//! The program the emitter is handed: the vocabulary every stage between the
//! arena and the machine code shares.
//!
//! A scheduled value ([`Def`]) and the operation that defines it ([`ScheduledOp`]),
//! the scopes a schedule is split into ([`ScopedSchedule`]) and the blocks each
//! scope's arms are ([`Flow`]). None of it names a register or a byte: it is what lowering
//! produces and what allocation and emission consume, which is why it lives
//! under neither. The stages that build it are [`Nest`], [`Own`] and [`Layout`].
//! [`JoinGuards`] compares legal placements within a scope before selection.

mod counters;
mod demand;
mod focus;
pub(crate) mod half;
mod join;
mod lattice;
mod layout;
mod lower;
mod ownership;
mod scopes;
pub(crate) use counters::PriceCounters;
/// Halfword operations handed to a target after layout selection.
pub(crate) use half::Op as HalfOp;
pub(crate) use join::JoinGuards;
pub(crate) use lattice::{Batches, Collapse, Domain, Factored, contramap_linear_to_2d};
pub use lattice::{DensePlan, Linearize, TailPadding, dense_plan};
pub(crate) use layout::Layout;
pub(crate) use lower::arena_to_schedule;
pub(crate) use ownership::Own;
pub(crate) use scopes::Nest;

use alloc::vec::Vec;

use crate::ir::Lit;
use crate::ir::fold::{Binder, Bound, Fold, IndexDomain, KnownRange};
use crate::ir::kind::OpKind;
use crate::ir::variance::Variance;

/// What [`Nest`] factors: the kernel's flat schedule, the id of its value, and
/// the traversal whose loops go around that value.
pub(crate) struct Lowered {
    pub(crate) schedule: Vec<Def>,
    pub(crate) value: ValueId,
    pub(crate) traversal: lattice::Traversal,
}

/// A value in the program (SSA-style).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ValueId(pub(super) u64);

/// One step of a schedule: a value, and the operation that defines it.
///
/// Every step defines exactly one value — the DAG is in SSA form — so a
/// schedule is a sequence of these, and a value's program point is its index
/// in that sequence.
#[derive(Clone, Debug)]
pub(crate) struct Def {
    /// The value this step defines.
    pub(super) value: ValueId,
    /// The operation that computes it.
    pub(super) op: ScheduledOp,
    /// What the value varies with: the variance of the arena node it was
    /// lowered from (`variance::table`), which scoping places it by.
    pub(super) variance: Variance,
}

/// Info about an operation in the schedule.
/// Byte signedness for a 4-byte dot product (`IDot`, `UDot`, `UIDot`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DotKind {
    /// `i8 × i8 → i32` (ARM `SDOT`).
    Signed,
    /// `u8 × u8 → u32` (ARM `UDOT`).
    Unsigned,
    /// `u8 × i8 → i32`. No backend has an instruction for it, so
    /// `legalize_back` leaves none standing.
    UnsignedSigned,
}

impl DotKind {
    pub(crate) const fn op_kind(self) -> crate::ir::OpKind {
        match self {
            Self::Signed => crate::ir::OpKind::IDot,
            Self::Unsigned => crate::ir::OpKind::UDot,
            Self::UnsignedSigned => crate::ir::OpKind::UIDot,
        }
    }
}

/// The first word of a proven in-bounds, unit-stride read.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LoadStart {
    /// Truncate lane zero of this sample to an integer.
    Sample(ValueId),
    /// The enclosing traversal already binds the exact integer address.
    Sweep(Binder),
}

#[derive(Debug, Clone)]
pub(crate) enum ScheduledOp {
    /// A selected closed implementation at the enclosing sample coordinates.
    Call(crate::ir::KernelKey, ValueId, ValueId),
    /// One of the two vector parameters of a batch subroutine.
    Argument(u8),
    /// A fold's binder, read as a value: the counter of the innermost
    /// enclosing loop that binds it.
    Var(Binder),
    /// A constant, with its sort: the lane is its [`Lit::bits`] on every
    /// backend, and a shader also reads which of its types the bits are.
    Const(Lit),
    /// Unary op with input value
    Unary(UnaryOp, ValueId),
    /// Native unary transcendental preserved under
    /// `crate::ir::passes::Transcendentals::NativeGuarded`.
    UnaryTranscendental(UnaryTranscendental, ValueId),
    /// Binary op with input values
    Binary(BinaryOp, ValueId, ValueId),
    /// Native binary transcendental preserved under
    /// `crate::ir::passes::Transcendentals::NativeGuarded`.
    BinaryTranscendental(BinaryTranscendental, ValueId, ValueId),
    /// A comparison: a mask, not a number.
    Compare(CompareOp, ValueId, ValueId),
    /// `a·b + c`, one rounding.
    MulAdd(ValueId, ValueId, ValueId),
    /// `c − a·b`, one rounding.
    NegMulAdd(ValueId, ValueId, ValueId),
    /// `if mask then a else b`, the two arms second and third.
    If(ValueId, ValueId, ValueId),
    /// Bit-shift by a compile-time immediate: the value is `ValueId`, and the
    /// shift count is folded out of the `Const` RHS by `lower::arena_to_schedule`
    /// (so it never becomes a scheduled value / register).
    ShiftImm(ShiftOp, ValueId, u8),
    /// Table gather: read the buffer whose base is the second operand
    /// at the lane index computed by the first. Lowered from
    /// `RawGather(Buffer(slot), index)`; the `Buffer` leaf *is* the base — a
    /// [`ScheduledOp::Table`] def, a pointer value
    /// the allocator places like any other — so the index is the one vector
    /// operand and the base the one pointer operand.
    Gather(ValueId, ValueId),
    /// 2D table gather preserved under `crate::ir::passes::MemoryReads::Keep2D`:
    /// read the buffer whose base is the third operand at 2D float coordinates
    /// `(x, y)` (first and second operands), clamped independently per axis.
    Gather2D(ValueId, ValueId, ValueId),
    /// A `Gather` whose index is the same in every lane: one scalar load,
    /// broadcast. The same `RawGather(Buffer(slot), index)`, split from
    /// [`ScheduledOp::Gather`] by `lower::arena_to_schedule` on the index's
    /// variance — it lacks the lane binder's bit, so lane 0 *is* the index
    /// and the other lanes are copies of it. A glyph's per-piece table
    /// reads are addressed by its fold's own binder and nothing else, which
    /// makes them this and not a gather; the split is what turns a per-lane
    /// address sequence (`vpextrd`/`vinsertps` ×4, `vgatherdps`, four
    /// `umov`/`ldr`/`ins`) into `cvttss2si` + `vbroadcastss [base + idx*4]`.
    /// Index first, base second, as `Gather`.
    Broadcast(ValueId, ValueId),
    /// A `Gather` whose index is provably unit-stride contiguous (`i0 + lane`)
    /// and strictly in bounds for all `L` lanes on every trip (including any
    /// remainder batch), without clamping or crossing a row boundary. Lowered
    /// from `RawGather(Buffer(slot), index)` in the same single walk as
    /// [`ScheduledOp::Broadcast`]; emits one SIMD vector load (`LDR Q` /
    /// `vmovups` / `v128.load`) starting at the first address.
    /// Address first, base second, as `Gather`.
    LoadContiguous(LoadStart, ValueId),
    /// The sixteen bytes of a lookup table's row, the four words from the
    /// word index the first operand holds in lane 0, in every 128-bit lane of
    /// the vector: what [`ScheduledOp::Shuffle`] reads its entries from. The
    /// base is the second operand, as for `Broadcast`. Lowered from
    /// `RawLookup`, whose row index the lane binder does not reach, as its own
    /// def, so it is placed by the row's variance: out of every loop the row
    /// does not vary in.
    TableRow(ValueId, ValueId),
    /// Each byte of the second operand, whose every byte is below sixteen,
    /// replaced by that entry of the [`ScheduledOp::TableRow`] the first
    /// operand is: `RawLookup`'s shuffle.
    Shuffle(ValueId, ValueId),
    /// The bits set in each lane of the operand, where the target counts them
    /// itself; elsewhere `legalize_back` left word arithmetic and no such def
    /// exists.
    Popcount(ValueId),
    /// The unsigned sum of two words, or the greatest word where that is
    /// smaller, on a target that has the instruction; elsewhere `legalize_back`
    /// left word arithmetic, as for `Popcount`.
    SaturatingAdd(ValueId, ValueId),
    /// A 4-byte dot product accumulated into the first operand:
    /// `IDot` (`i8×i8`), `UDot` (`u8×u8`), or `UIDot` (`u8×i8`).
    /// On targets without a native dot-product instruction, `legalize_back`
    /// expands these to word arithmetic before lowering.
    Dot(DotKind, ValueId, ValueId, ValueId),
    /// The matrix `(m0, m1)` of a `BitMatXor` in the layout the target's
    /// product reads, for two lanes of each four. Its own def so that it is
    /// placed by the matrix's variance and not the operand's.
    MatrixRows(LanePair, ValueId, ValueId),
    /// `BitMatXor` where the matrix is the same in every lane: the second
    /// operand by the matrix the first, a [`ScheduledOp::MatrixRows`], holds.
    /// Either pair's rows do, both being the one matrix.
    MatrixProduct(ValueId, ValueId),
    /// `BitMatXor` where each lane has a matrix of its own: the third operand
    /// by the matrices of the low and the high pair's
    /// [`ScheduledOp::MatrixRows`].
    LanewiseMatrixProduct(ValueId, ValueId, ValueId),
    /// Four columns of a shared matrix, one of its two words, in the
    /// layout the target's product reads. The word is the same in every lane.
    /// Its own def for the reason `MatrixRows` is.
    NibbleColumns(NibbleJoin, ValueId),
    /// The third operand by the matrix whose low and high columns
    /// are the [`ScheduledOp::NibbleColumns`] the first two are.
    NibbleProduct(NibbleJoin, ValueId, ValueId, ValueId),
    /// Per-call scalar, broadcast from a block: the value at `4 * offset`
    /// from the block whose base is the pointer operand — the link's
    /// uniform block, or the origin's. Not a leaf to the placement, since
    /// the load is an instruction worth doing once per call rather than
    /// once per batch. The offset is a `UniformId`'s slot, at its width.
    Uniform(ValueId, u64),
    /// A base pointer in the immutable directory of discrete inputs.
    Table(u16),
    /// The uniform or origin block in the per-call context. The definition of every
    /// pointer value; no operands, variance `CONST`,
    /// so it is placed in the per-call scope and carried into the loops
    /// inside by `plan_carries` on the strength of its reads there — one
    /// load per call (docs/archive/plans/2026-09-22-a-pointer-is-a-value.md).
    Context(u16),
    /// The lane fold's binder: the constant `[0, 1, …, L−1]`. The fold
    /// whose binder this is executes by lanes (its body is inlined into its
    /// parent's schedule — see `lower::arena_to_schedule`), so the binder is a
    /// leaf here rather than a loop counter. Its def's variance is the lane
    /// binder's bit alone (the arena `Var`'s), so every value built on it
    /// carries that bit; lowering reads lane-uniformity off the arena's table,
    /// and scoping keeps lane-varying values in the storing scope by it.
    Lanes,
    /// The store the lattice's folds wrap a kernel in: `value`'s first
    /// `lanes` lanes at `out + 4·(row·pitch + col)`, `row` and `col` being
    /// the enclosing folds' binders. This def *is* the lane fold, executed
    /// by lanes: `lane` is that fold's binder, which it closes over the way
    /// any `Reduce` closes over its own, and `lanes` its trip count — the
    /// full batch, or a row's remainder — so two lane folds sharing one
    /// arena `Write` are two defs of different widths reading one value.
    Write {
        row: Binder,
        col: Binder,
        lane: Binder,
        lanes: u32,
        value: ValueId,
    },
    /// Two effects, the first then the second: the unit monoid's own
    /// combine, which is what a `SEQ` fold over a row's main batches and its
    /// remainder is. Reads no register — the schedule's order *is* the
    /// sequencing — and defines no value.
    Seq(ValueId, ValueId),
    /// A surviving bounded fold: `⊕` over the indices from `lo` to `hi`, under
    /// `fold`'s algebra and binder, whose body is the value named by `body` —
    /// in *this schedule's* numbering (`lower::arena_to_schedule` maps it like
    /// any other child). `scopes::extract_folds` carves the body's closure out
    /// into its own [`ScopeFold`]; `body` is then the root of that scope's
    /// schedule, the value each trip accumulates, which selection reads when
    /// it opens the loop for the [`Scope::Fold`] this def opens. It is never
    /// an operand of the scope this def sits in.
    ///
    /// `lo` and `hi` are the arena node's bounds, copied where the node is in
    /// hand (`lower::arena_to_schedule`). A literal is selection's constant; a
    /// value is an operand ([`operands`]): `lo` is the loop's seed, read where
    /// the loop is entered, and `hi` is read at its latch, both in the scope
    /// this def sits in. Selection reads a known range with `KnownRange::of`.
    Reduce {
        looping: Looping,
        lo: Bound<ValueId>,
        hi: Bound<ValueId>,
        body: ValueId,
    },
}

/// Two lanes of every four: which ones a [`ScheduledOp::MatrixRows`] holds the
/// matrices of. A matrix is two words, so one vector of them serves half the
/// lanes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LanePair {
    Low,
    High,
}

/// How a [`ScheduledOp::Reduce`] counts and what it carries.
///
/// Either a fold the kernel wrote, which combines each trip's body into an
/// accumulator, or a sweep the backend wrote: the lattice's row and column
/// loops, which carry nothing and exist for the stores in their bodies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Looping {
    /// A fold of the kernel's: its index binder, accumulator binder, stride,
    /// and `init` operand.
    Fold(Fold, ValueId),
    /// A traversal loop of the backend's: its binder and stride.
    Sweep { binder: Binder, stride: u64 },
}

impl Looping {
    /// The binder the loop counts with.
    pub(crate) fn binder(self) -> Binder {
        match self {
            Self::Fold(fold, _) => fold.binder(),
            Self::Sweep { binder, .. } => binder,
        }
    }

    /// All binders bound inside this loop's body (`index` plus `acc` for a
    /// `Fold`; `index` alone for a `Sweep`).
    pub(crate) fn binders(self) -> crate::ir::Variance {
        use crate::ir::Variance;
        match self {
            Self::Fold(fold, _) => {
                Variance::from_var(fold.binder().var()).union(Variance::from_var(fold.acc().var()))
            }
            Self::Sweep { binder, .. } => Variance::from_var(binder.var()),
        }
    }

    /// The fold whose state the loop carries, if it carries one.
    #[cfg(test)]
    pub(crate) fn accumulation(self) -> Option<Fold> {
        match self {
            Self::Fold(fold, _) => Some(fold),
            Self::Sweep { .. } => None,
        }
    }

    /// The trips of the loop over `[lo, hi)`, or `None` when a bound is a
    /// value.
    pub(crate) fn range(self, lo: Bound<ValueId>, hi: Bound<ValueId>) -> Option<Counted> {
        let indices = match self {
            Self::Fold(fold, _) => IndexDomain::from(KnownRange::of(fold, lo, hi)?),
            Self::Sweep { stride, .. } => IndexDomain::new(lo.lit()?..hi.lit()?, stride),
        };
        Some(Counted {
            trips: indices.trips(),
            stride: indices.stride(),
            empty: indices.trips() == 0,
            indices,
        })
    }
}

/// A loop whose bounds are literals, as selection reads it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Counted {
    /// Includes wide address sweeps. Conversion to a real needs a separate proof.
    pub(crate) indices: IndexDomain,
    /// How many times the body runs.
    pub(crate) trips: u64,
    /// The step between indices.
    pub(crate) stride: u64,
    /// Whether the loop runs no trip.
    pub(crate) empty: bool,
}

/// The ops a backend selects, as types: [`ScheduledOp`] carries these and not
/// an [`OpKind`], so a backend's `match` over one is exhaustive and the
/// compiler is what says a target owes an encoding. `legalize` leaves only
/// ops that have a place here, and `lower::arena_to_schedule` is the one
/// conversion; an op with none is a bypassed pipeline.
pub(crate) trait Legal: Sized {
    /// The legal op `kind` is, if it is one.
    fn of(kind: OpKind) -> Option<Self>;
}

macro_rules! legal_ops {
    ($($(#[$meta:meta])* $name:ident { $($op:ident),+ $(,)? })+) => {$(
        $(#[$meta])*
        #[derive(Copy, Clone, Debug, PartialEq, Eq)]
        pub(crate) enum $name { $($op),+ }

        #[cfg(test)]
        impl $name {
            /// Every op of this type, for a test that must cover each.
            pub(crate) const ALL: &'static [Self] = &[$(Self::$op),+];
        }

        impl From<$name> for OpKind {
            fn from(op: $name) -> Self {
                match op { $($name::$op => Self::$op,)+ }
            }
        }

        impl Legal for $name {
            fn of(kind: OpKind) -> Option<Self> {
                match kind {
                    $(OpKind::$op => Some(Self::$op),)+
                    _ => None,
                }
            }
        }
    )+};
}

legal_ops! {
    /// One operand in, one lane out.
    UnaryOp { Neg, Abs, Sqrt, Rsqrt, Recip, Floor, Ceil, Round, TruncToInt, IntToFloat }
    /// One operand in, one lane out: native hardware transcendental preserved
    /// only for targets with `Transcendentals::NativeGuarded`.
    UnaryTranscendental { Sin, Cos, Tan, Asin, Acos, Atan, Exp, Exp2, Ln, Log2, Log10 }
    /// Two lanes in, a number or a word out (from `IAdd` on, both operands are
    /// read as words).
    BinaryOp {
        Add, Sub, Mul, Div, Min, Max, AbsDiff,
        IAdd, ISub, IMul, IMin, IMax, UMin, BitAnd, BitOr, BitXor,
    }
    /// Two lanes in, one lane out: native hardware transcendental preserved
    /// only for targets with `Transcendentals::NativeGuarded`.
    BinaryTranscendental { Atan2 }
    /// Two lanes in, a mask out. The `Abs` four compare magnitudes.
    CompareOp { Lt, Le, Gt, Ge, Eq, Ne, AbsLt, AbsLe, AbsGt, AbsGe }
    /// A lane shifted by an immediate.
    ShiftOp { Shl, Shr, Sar }
}

/// One of the six relations between two values.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Relation {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// One of the four ordered relations: the ones a comparison of magnitudes
/// tests.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Inequality {
    Lt,
    Le,
    Gt,
    Ge,
}

impl From<Inequality> for Relation {
    fn from(inequality: Inequality) -> Self {
        match inequality {
            Inequality::Lt => Self::Lt,
            Inequality::Le => Self::Le,
            Inequality::Gt => Self::Gt,
            Inequality::Ge => Self::Ge,
        }
    }
}

/// What a [`CompareOp`] tests, and on what: a relation between its two
/// operands, or an inequality between their magnitudes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Comparison {
    Values(Relation),
    Magnitudes(Inequality),
}

impl CompareOp {
    /// The comparison this op is. A target with an instruction for a
    /// comparison of magnitudes emits it; any other takes each operand's
    /// absolute value and compares those, which is what the op means
    /// (`OpKind::meaning`).
    pub(crate) fn comparison(self) -> Comparison {
        use Comparison::{Magnitudes, Values};
        match self {
            Self::Lt => Values(Relation::Lt),
            Self::Le => Values(Relation::Le),
            Self::Gt => Values(Relation::Gt),
            Self::Ge => Values(Relation::Ge),
            Self::Eq => Values(Relation::Eq),
            Self::Ne => Values(Relation::Ne),
            Self::AbsLt => Magnitudes(Inequality::Lt),
            Self::AbsLe => Magnitudes(Inequality::Le),
            Self::AbsGt => Magnitudes(Inequality::Gt),
            Self::AbsGe => Magnitudes(Inequality::Ge),
        }
    }
}

/// A bitwise op on two masks that leaves a mask: the part of [`BinaryOp`] a
/// target with a register file for masks spells in it ([`BinaryOp::on_masks`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum MaskOp {
    And,
    Or,
    Xor,
}

impl BinaryOp {
    /// The mask op this op is on `a` and `b`, each its operand as a mask when
    /// it is one, with the two masks: a bitwise op on two masks leaves a mask,
    /// and every other pairing yields a number, or a bit pattern read as one.
    /// A comparison is a mask whatever it compares, so it takes no operands to
    /// say so.
    ///
    /// The one place that says which binary ops keep a mask a mask. A
    /// selector that holds masks apart from numbers (AVX-512's opmasks) hands
    /// it each operand it holds as one and takes the file of the result from
    /// the answer; [`ScheduledOp::is_mask`] hands it what the schedule says of
    /// each operand, to ask that choice before a selector is reached.
    pub(crate) fn on_masks<M>(self, a: Option<M>, b: Option<M>) -> Option<(MaskOp, M, M)> {
        let op = match self {
            Self::BitAnd => MaskOp::And,
            Self::BitOr => MaskOp::Or,
            Self::BitXor => MaskOp::Xor,
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Min
            | Self::Max
            | Self::AbsDiff
            | Self::IAdd
            | Self::ISub
            | Self::IMul
            | Self::IMin
            | Self::IMax
            | Self::UMin => return None,
        };
        Some((op, a?, b?))
    }
}

/// The legal op `op` is. `passes::legalize_back` leaves only these, so none is a
/// bad kernel: it is a bypassed pipeline, and nothing a caller could act on.
pub(crate) fn legal<T: Legal>(op: OpKind) -> T {
    T::of(op).unwrap_or_else(|| not_legal(op))
}

#[cold]
#[inline(never)]
fn not_legal(op: OpKind) -> ! {
    panic!(
        "{op:?} is not a backend-legal op -- `passes::legalize_back` \
         leaves only backend-legal ops, so the pipeline was bypassed, not the kernel \
         refused"
    )
}

/// Which scope of a loop nest: the body the call runs once, or one of the
/// folds nested in it.
///
/// A **name**, not a coordinate: nesting is not a total order of scopes, since
/// a scope opens in the *middle* of another, which is what a surviving
/// `Reduce` is — the parent's own defs sit on both sides of the fold's. Order
/// is meaningful only within one scope; this is the key that says which one.
///
/// The nest is a **tree**: every fold hangs off whichever scope holds its
/// def. The lattice's own rows and columns are folds too
/// (docs/archive/plans/2026-09-16-collapse-is-a-fold.md), so there is the body, run
/// once per call, and folds all the way down. The derived `Ord` is therefore **not** nesting order — it
/// is a total order over names, for deterministic keying.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Scope {
    /// The whole function: what runs once per call, and holds the outermost
    /// fold's def.
    Body,
    /// A surviving `Reduce`'s loop body. It opens in the *middle* of its parent's
    /// schedule, which is what makes the nest a tree.
    Fold(usize),
}

/// A schedule split by scope: the body the call runs once, and the folds
/// nested in it.
///
/// This is the loop nest as data. `body` is what happens once per call — the
/// per-call values, and the outermost fold's def — and each fold's schedule
/// is what happens once per trip of its loop. A value is computed by the
/// outermost scope binding every binder it depends on, so a value depending
/// on nothing is computed once per call and one depending only on the row
/// binder once per row (docs/archive/plans/2026-09-16-collapse-is-a-fold.md §2.2);
/// a fold that reads it names it in [`ScopeFold::outer`]. A scope's roots —
/// what it computes for the scopes inside it — are its defs some fold inside
/// names there: derived, not stored.
///
/// The body is a field rather than `folds[0]` because it is genuinely a
/// different thing: it wraps everything and opens nowhere.
///
/// `A` is what each stage after [`Nest`] works out about every scope: nothing
/// as [`Nest`] leaves it, then its [`ownership::Ownership`] ([`Own`]), then its
/// [`Flow`] ([`Layout`]). A stage cannot be handed a nest its predecessor has
/// not run on.
pub(crate) struct ScopedSchedule<A> {
    pub(super) product: Option<crate::search::runtime::ProductFold>,
    /// What runs once per call.
    pub(super) body: ScopeRegion<A>,
    /// The surviving folds, in [`Scope::Fold`] order — every one of them,
    /// the lattice's own included.
    pub(super) folds: Vec<ScopeFold<A>>,
}

/// One scope of a [`ScopedSchedule`] that opens nowhere: the body.
pub(crate) struct ScopeRegion<A> {
    /// What it computes, in topological order.
    pub(super) schedule: Vec<Def>,
    /// What the stages since scoping have worked out about it.
    pub(super) analysis: A,
}

/// One additional sibling reduction fused into a [`ScopeFold`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FoldOutput {
    /// The `Reduce` def in `parent` whose result this output binds.
    pub(crate) reduce: ValueId,
    /// The initial accumulator value in `parent`.
    pub(crate) init: ValueId,
    /// The root value in the fold's body computing the next accumulator.
    pub(crate) body: ValueId,
    /// The fold's index and accumulator binders.
    pub(crate) fold: Fold,
}

/// One surviving fold of a [`ScopedSchedule`]: a scope that opens in the
/// middle of another scope.
///
/// Co-ranging independent sibling reductions may fuse into one loop; `reduce`
/// is the anchor `Reduce` def of `parent` that opens the loop during
/// selection, and `extra` carries the additional fused outputs in schedule
/// order.
pub(crate) struct ScopeFold<A> {
    /// The scope whose schedule holds this loop's def(s).
    pub(super) parent: Scope,
    /// The primary `Reduce` def of `parent` that opens this loop.
    pub(super) reduce: ValueId,
    /// Additional co-ranging sibling reductions fused into this loop, in
    /// schedule order. Empty for sweeps and unfused reductions.
    pub(super) extra: Vec<FoldOutput>,
    /// The fold's free variables: the values an enclosing scope computes that
    /// this fold reads, which `schedule` — only what the fold defines — does
    /// not hold.
    pub(super) outer: Vec<ValueId>,
    /// The loop body, in topological order.
    pub(super) schedule: Vec<Def>,
    /// What the stages since scoping have worked out about it.
    pub(super) analysis: A,
}

impl<A> ScopeFold<A> {
    /// Every `Reduce` def in `parent` bound by this loop, anchor first.
    pub(crate) fn reduces(&self) -> impl Iterator<Item = ValueId> + '_ {
        core::iter::once(self.reduce).chain(self.extra.iter().map(|output| output.reduce))
    }

    /// Whether `reduce` is the anchor or an additional fused `Reduce` def of
    /// this loop.
    pub(crate) fn contains(&self, reduce: ValueId) -> bool {
        self.reduce == reduce || self.extra.iter().any(|output| output.reduce == reduce)
    }

    /// The ids the fold names: the ones it defines and the ones it reads
    /// from outside. Those its parent's schedule also holds are what the
    /// fold reads from there.
    pub(super) fn reads(&self) -> impl Iterator<Item = ValueId> + '_ {
        let defined = self.schedule.iter().map(|def| def.value);
        defined.chain(self.outer.iter().copied())
    }
}

impl<A> ScopedSchedule<A> {
    /// What `scope` holds: its defs, the ids it reads from outside (none for
    /// the body) and its analysis.
    fn at(&self, scope: Scope) -> (&[Def], &[ValueId], &A) {
        match scope {
            Scope::Body => (&self.body.schedule, &[], &self.body.analysis),
            Scope::Fold(j) => {
                let fold = &self.folds[j];
                (&fold.schedule, &fold.outer, &fold.analysis)
            }
        }
    }

    /// This nest with each scope's analysis replaced by what `f` works out
    /// about that scope, reading the whole nest as it was.
    fn analyze<B>(self, f: impl Fn(&Self, Scope) -> B) -> ScopedSchedule<B> {
        let body = f(&self, Scope::Body);
        let analyses: Vec<B> = (0..self.folds.len())
            .map(|j| f(&self, Scope::Fold(j)))
            .collect();
        let body = ScopeRegion {
            schedule: self.body.schedule,
            analysis: body,
        };
        let folds = self
            .folds
            .into_iter()
            .zip(analyses)
            .map(|(fold, analysis)| ScopeFold {
                parent: fold.parent,
                reduce: fold.reduce,
                extra: fold.extra,
                outer: fold.outer,
                schedule: fold.schedule,
                analysis,
            })
            .collect();
        ScopedSchedule {
            body,
            folds,
            product: self.product,
        }
    }
}

/// Which arm of an `If` node a branch skips.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum IfArm {
    /// The `if_true` arm: skipped when all lanes of the mask are false.
    True,
    /// The `if_false` arm: skipped when all lanes of the mask are true.
    False,
}

/// How a scheduled definition is consumed within its scope.
///
/// No backend reads this now. It was what let NEON selection fuse a
/// single-use `Sub` or `Abs` into its consumer, and that choice has moved to
/// the e-graph, which prices the fused ops (`AbsDiff`, the magnitude
/// comparisons) and hands selection the op to emit.
///
/// A target selector may defer emitting a definition into its sole consumer
/// only when [`UseKind::SingleLocal`] holds: the value has exactly one operand
/// read in the entire nest, that consumer is an ordinary lane operation in the
/// same flat block segment (no intervening guard, branch, or loop), and
/// nothing else (fold, guard condition, store, call, or outer scope) reads it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum UseKind {
    SingleLocal,
    Shared,
}

/// How a scope runs. Each `If` flushes pending work under its guard path
/// before the blend. Later selects can reuse values from that path.
#[derive(Debug, Default)]
pub(crate) struct Flow {
    /// The priced instruction schedule for this column group, when selected.
    pub(super) narrow: Option<Box<half::Plan>>,
    /// For a reduction only, carry its exact index instead of a sample.
    /// Sweeps have their own fixed counter and ignore this flag.
    pub(super) index_counter: bool,
    /// What the scope runs, outermost.
    pub(super) items: Vec<Item>,
    /// Nonempty blocks in flush order. One guard may open several blocks.
    pub(super) arms: Vec<ArmBlock>,
    /// Per-definition consumer classification indexed by schedule position.
    /// Empty in synthetic `Flow::default()` fixtures, where [`Flow::use_kind`]
    /// conservatively reports [`UseKind::Shared`].
    pub(super) use_kind: Vec<UseKind>,
}

impl Flow {
    /// How `schedule[pos]` is consumed in this scope.
    pub(crate) fn use_kind(&self, pos: usize) -> UseKind {
        self.use_kind.get(pos).copied().unwrap_or(UseKind::Shared)
    }
}

/// One step of a block.
#[derive(Copy, Clone, Debug)]
pub(crate) enum Item {
    /// The def at this position of the scope's schedule.
    Def(usize),
    /// The block of this entry of [`Flow::arms`], run where it stands.
    Arm(usize),
}

/// A single select edge or the demand shared by sibling edges.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Guard {
    Edge(ValueId, IfArm),
    Any(demand::Paths),
}

/// A block that can be skipped when no lane needs its definitions.
#[derive(Debug)]
pub(crate) struct ArmBlock {
    pub(super) guard: Guard,
    /// What the arm runs.
    pub(super) items: Vec<Item>,
}

impl ScheduledOp {
    /// Whether the value this op defines is a mask: a comparison, or a
    /// bitwise op on two operands that are masks ([`BinaryOp::on_masks`]),
    /// `operand_is_mask` saying which. A reinterpretation defines no value
    /// (lowering maps it to its operand), so it keeps its operand's answer.
    ///
    /// A mask is a bit pattern, not a number, and a target may hold it in a
    /// file of its own (AVX-512's opmasks), so
    /// what a position that needs a number may take is asked here, before any
    /// target is chosen. The bitwise rule is the selector's own (`on_masks`);
    /// that a comparison is a mask, and that nothing else is, is the selector's
    /// choice of file restated, and the AVX-512 test
    /// `a_value_is_an_opmask_exactly_when_is_mask_says_it_is_a_mask` holds the
    /// two equal.
    pub(crate) fn is_mask(&self, operand_is_mask: impl Fn(ValueId) -> bool) -> bool {
        match self {
            Self::Compare(..) => true,
            Self::Binary(op, a, b) => op
                .on_masks(
                    operand_is_mask(*a).then_some(()),
                    operand_is_mask(*b).then_some(()),
                )
                .is_some(),
            _ => false,
        }
    }
}

/// The values an operation reads *as registers*, in operand order.
///
/// A `Reduce`'s operands are its value bounds, the seed and the end its loop
/// reads; its body is not an operand: by the time one reaches a schedule this
/// function walks, `scopes::extract_folds` has already carved its body out
/// into its own `ScopeFold`; the `ValueId` `ScheduledOp::Reduce` still
/// carries names that scope's root, never an operand this scope's allocation
/// resolves. What the loop it opens reads from this scope is a dependency
/// all the same, and the ownership has it as one (`ownership::FoldReads`). A
/// `Seq` sequences two effects and reads no register; a `Write` reads the one
/// value it stores — its row and column are binders, found where their folds
/// keep them, not operands.
pub(crate) fn operands(sop: &ScheduledOp) -> impl Iterator<Item = ValueId> + use<'_> {
    let (a, b, c) = match sop {
        ScheduledOp::Var(_)
        | ScheduledOp::Lanes
        | ScheduledOp::Argument(_)
        | ScheduledOp::Const(_)
        | ScheduledOp::Table(_)
        | ScheduledOp::Context(_)
        | ScheduledOp::Uniform(..)
        | ScheduledOp::LoadContiguous(LoadStart::Sweep(_), _)
        | ScheduledOp::Seq(..) => (None, None, None),
        ScheduledOp::Reduce {
            looping: Looping::Fold(_, init),
            lo,
            hi,
            ..
        } => (Some(*init), lo.value(), hi.value()),
        ScheduledOp::Reduce { lo, hi, .. } => (lo.value(), hi.value(), None),
        // A gather's base is a pointer, read through `pointer_operand`; the
        // index is its one vector operand.
        ScheduledOp::Unary(_, a)
        | ScheduledOp::UnaryTranscendental(_, a)
        | ScheduledOp::Popcount(a)
        | ScheduledOp::NibbleColumns(_, a)
        | ScheduledOp::ShiftImm(_, a, _)
        | ScheduledOp::Gather(a, _)
        | ScheduledOp::Broadcast(a, _)
        | ScheduledOp::LoadContiguous(LoadStart::Sample(a), _)
        | ScheduledOp::TableRow(a, _) => (Some(*a), None, None),
        ScheduledOp::Write { value, .. } => (Some(*value), None, None),
        ScheduledOp::Call(_, a, b)
        | ScheduledOp::Binary(_, a, b)
        | ScheduledOp::BinaryTranscendental(_, a, b)
        | ScheduledOp::Compare(_, a, b)
        | ScheduledOp::Gather2D(a, b, _)
        | ScheduledOp::Shuffle(a, b)
        | ScheduledOp::SaturatingAdd(a, b)
        | ScheduledOp::MatrixRows(_, a, b)
        | ScheduledOp::MatrixProduct(a, b) => (Some(*a), Some(*b), None),
        ScheduledOp::MulAdd(a, b, c)
        | ScheduledOp::NegMulAdd(a, b, c)
        | ScheduledOp::If(a, b, c)
        | ScheduledOp::Dot(_, a, b, c)
        | ScheduledOp::LanewiseMatrixProduct(a, b, c)
        | ScheduledOp::NibbleProduct(_, a, b, c) => (Some(*a), Some(*b), Some(*c)),
    };
    [a, b, c].into_iter().flatten()
}

/// The address an operation reads, if it reads one: a gather's, a
/// broadcast's, a table row's or a uniform load's base, always a pointer
/// value.
/// One at most.
pub(crate) fn pointer_operand(sop: &ScheduledOp) -> Option<ValueId> {
    match sop {
        ScheduledOp::Gather(_, base)
        | ScheduledOp::Gather2D(_, _, base)
        | ScheduledOp::Broadcast(_, base)
        | ScheduledOp::LoadContiguous(_, base)
        | ScheduledOp::TableRow(_, base) => Some(*base),
        ScheduledOp::Uniform(base, _) => Some(*base),
        _ => None,
    }
}

/// Every value an operation reads, of either class: [`operands`] then
/// [`pointer_operand`]. What a liveness question that does not care which
/// file a value lives in asks — how many times a root is read, whether a
/// schedule is topological.
pub(crate) fn all_operands(sop: &ScheduledOp) -> impl Iterator<Item = ValueId> + use<'_> {
    operands(sop).chain(pointer_operand(sop))
}

/// Every value an operation is *built from*: its operands of both classes,
/// plus the body a `Reduce` folds (its value bounds are operands already) and
/// the two effects a `Seq` orders — the children a walk of the DAG's
/// structure follows, as opposed to the registers an instruction reads
/// ([`operands`]).
fn structural_children(sop: &ScheduledOp) -> impl Iterator<Item = ValueId> + use<'_> {
    let extra = match sop {
        ScheduledOp::Reduce { body, .. } => [Some(*body), None],
        ScheduledOp::Seq(a, b) => [Some(*a), Some(*b)],
        _ => [None, None],
    };
    all_operands(sop).chain(extra.into_iter().flatten())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum XorLayout {
    Rows,
    Nibbles,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NibbleJoin {
    Or,
    Xor,
}
