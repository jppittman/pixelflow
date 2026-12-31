//! Lowering: a legalized arena to the flat schedule the later stages read.
//!
//! The arena arrives in topological order by construction. Lowering keeps what
//! the root reaches, numbers the survivors ([`ValueId`]), and translates each
//! node to the [`ScheduledOp`] that defines it. It reads the arena and nothing
//! else: it names no register, no byte and no target, and takes the two origin
//! slots as a parameter rather than minting them.

use alloc::vec::Vec;

use pixelflow_ir::arena::{BufferDecl, UniformId};
use pixelflow_ir::fold::{Binder, Bound, BoundEnd, BoundRefusal, IndexDomain, KnownRange};
use pixelflow_ir::kind::OpKind;
use pixelflow_ir::variance::Variance;
use pixelflow_ir::{ExprData, Lit, Node, ShiftCount, SideTable};

use super::lattice::{Coordinates, Traversal};
use super::{
    BinaryTranscendental, CompareOp, Def, LanePair, Legal, LoadStart, Looping, ScheduledOp,
    UnaryTranscendental, ValueId, legal, not_legal,
};

/// Largest non-negative integer up to which every consecutive integer is
/// exactly representable in IEEE-754 `f32` (`2^24`).
const EXACT_INT_MAX: u64 = 1 << 24;

/// Largest integer `n` for which `n + 0.5` is exact in IEEE-754 `f32` (`2^23 - 1`),
/// so `(n + 0.5) + k == (n + k) + 0.5` with zero rounding error.
const EXACT_HALF_MAX: u64 = (1 << 23) - 1;

/// Closed non-negative exact-integer interval `[lo, hi]` (`0 <= lo <= hi <= EXACT_INT_MAX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntRange {
    lo: u64,
    hi: u64,
}

impl IntRange {
    const fn point(v: u64) -> Self {
        Self { lo: v, hi: v }
    }

    fn add(self, other: Self, limit: u64) -> Option<Self> {
        let lo = self.lo.checked_add(other.lo)?;
        let hi = self.hi.checked_add(other.hi)?;
        (hi <= limit).then_some(Self { lo, hi })
    }

    fn sub(self, other: Self) -> Option<Self> {
        let lo = self.lo.checked_sub(other.hi)?;
        let hi = self.hi.checked_sub(other.lo)?;
        Some(Self { lo, hi })
    }

    fn mul(self, other: Self) -> Option<Self> {
        let lo = self.lo.checked_mul(other.lo)?;
        let hi = self.hi.checked_mul(other.hi)?;
        (hi <= EXACT_INT_MAX).then_some(Self { lo, hi })
    }

    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
}

/// Static range recorded for one user-fold binder slot across reachable `Reduce` nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FoldBinderRange {
    Unseen,
    Known(IntRange),
    Unknown,
}

/// Exact affine index proof propagated in a single pass alongside schedule lowering.
///
/// Tracks only provably non-negative, finite, exact `f32` integer (or exact
/// half-integer) expressions of lane index `l ∈ [0, L)` so that
/// [`ScheduledOp::LoadContiguous`] fires only if every lane `k ∈ [0, L)` truncates
/// to `trunc(idx[0]) + k` and stays strictly within `[0, buf_len)` without
/// clamping or crossing a row boundary. Both contiguous forms also record
/// how to obtain `trunc(idx[0])` at the load, independently of other uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndexFact {
    Unknown,
    /// Lane-uniform exact integer in `range`.
    Uniform(IntRange),
    /// Lane-uniform exact half-integer `n + 0.5` with `n` in `range` (`hi <= EXACT_HALF_MAX`).
    UniformHalf(IntRange),
    /// Unit-stride contiguous exact integer `base + l` (`base ∈ range`, `hi + (L - 1) <= EXACT_INT_MAX`).
    Contiguous(IntRange, LoadStart),
    /// Unit-stride contiguous exact half-integer `base + 0.5 + l` (`base ∈ range`, `hi + (L - 1) <= EXACT_HALF_MAX`).
    HalfContiguous(IntRange, LoadStart),
}

impl IndexFact {
    /// The integer address in lane zero is always zero.
    fn starts_at_zero(self) -> bool {
        match self {
            Self::Contiguous(r, _) | Self::HalfContiguous(r, _) => r == IntRange::point(0),
            _ => false,
        }
    }
}

struct IndexContext<'a> {
    traversal: Option<&'a Traversal>,
    origin_slots: [UniformId; 2],
    fold_ranges: [FoldBinderRange; Binder::COUNT],
}

impl IndexContext<'_> {
    fn active_traversal(&self) -> Option<&Traversal> {
        self.traversal.filter(|t| {
            t.coordinates != Coordinates::Callee
                && t.lanes > 0
                && t.extent[0] > 0
                && t.extent[1] > 0
        })
    }
}

/// The last lane that will be read, even on a partial store, and the address
/// of a newly computed series. A step preserving the address keeps its input's.
struct IndexStep {
    last_lane: u64,
    start: LoadStart,
}

impl IndexStep {
    fn exact_contiguous(&self, range: IntRange) -> IndexFact {
        match range.hi.checked_add(self.last_lane) {
            Some(end) if end <= EXACT_INT_MAX => IndexFact::Contiguous(range, self.start),
            _ => IndexFact::Unknown,
        }
    }

    fn exact_half_contiguous(&self, range: IntRange) -> IndexFact {
        match range.hi.checked_add(self.last_lane) {
            Some(end) if end <= EXACT_HALF_MAX => IndexFact::HalfContiguous(range, self.start),
            _ => IndexFact::Unknown,
        }
    }

    fn binary(&self, op: OpKind, lhs: IndexFact, rhs: IndexFact) -> IndexFact {
        match (op, lhs, rhs) {
            (OpKind::Add, IndexFact::Uniform(ra), IndexFact::Uniform(rb)) => ra
                .add(rb, EXACT_INT_MAX)
                .map_or(IndexFact::Unknown, IndexFact::Uniform),
            (OpKind::Add, IndexFact::Uniform(ra), IndexFact::UniformHalf(rb))
            | (OpKind::Add, IndexFact::UniformHalf(rb), IndexFact::Uniform(ra)) => ra
                .add(rb, EXACT_HALF_MAX)
                .map_or(IndexFact::Unknown, IndexFact::UniformHalf),
            (OpKind::Add, IndexFact::Uniform(ra), IndexFact::Contiguous(rb, _))
            | (OpKind::Add, IndexFact::Contiguous(rb, _), IndexFact::Uniform(ra)) => ra
                .add(rb, EXACT_INT_MAX)
                .map_or(IndexFact::Unknown, |r| self.exact_contiguous(r)),
            (OpKind::Add, IndexFact::UniformHalf(ra), IndexFact::Contiguous(rb, _))
            | (OpKind::Add, IndexFact::Contiguous(rb, _), IndexFact::UniformHalf(ra))
            | (OpKind::Add, IndexFact::Uniform(ra), IndexFact::HalfContiguous(rb, _))
            | (OpKind::Add, IndexFact::HalfContiguous(rb, _), IndexFact::Uniform(ra)) => ra
                .add(rb, EXACT_HALF_MAX)
                .map_or(IndexFact::Unknown, |r| self.exact_half_contiguous(r)),
            (OpKind::Sub, IndexFact::Uniform(ra), IndexFact::Uniform(rb)) => {
                ra.sub(rb).map_or(IndexFact::Unknown, IndexFact::Uniform)
            }
            (OpKind::Sub, IndexFact::UniformHalf(ra), IndexFact::Uniform(rb)) => ra
                .sub(rb)
                .map_or(IndexFact::Unknown, IndexFact::UniformHalf),
            (OpKind::Sub, IndexFact::Contiguous(ra, _), IndexFact::Uniform(rb)) => ra
                .sub(rb)
                .map_or(IndexFact::Unknown, |r| self.exact_contiguous(r)),
            (OpKind::Sub, IndexFact::HalfContiguous(ra, _), IndexFact::Uniform(rb)) => ra
                .sub(rb)
                .map_or(IndexFact::Unknown, |r| self.exact_half_contiguous(r)),
            (OpKind::Mul, IndexFact::Uniform(ra), IndexFact::Uniform(rb)) => {
                ra.mul(rb).map_or(IndexFact::Unknown, IndexFact::Uniform)
            }
            (
                OpKind::Mul,
                IndexFact::Contiguous(r, start),
                IndexFact::Uniform(IntRange { lo: 1, hi: 1 }),
            )
            | (
                OpKind::Mul,
                IndexFact::Uniform(IntRange { lo: 1, hi: 1 }),
                IndexFact::Contiguous(r, start),
            ) => IndexFact::Contiguous(r, start),
            (OpKind::Max, IndexFact::Uniform(ra), IndexFact::Uniform(rb)) => {
                IndexFact::Uniform(IntRange {
                    lo: ra.lo.max(rb.lo),
                    hi: ra.hi.max(rb.hi),
                })
            }
            // Lower clamp is a provable no-op when every lane already sits at or above `rb.hi`.
            (OpKind::Max, IndexFact::Contiguous(ra, start), IndexFact::Uniform(rb))
            | (OpKind::Max, IndexFact::Uniform(rb), IndexFact::Contiguous(ra, start))
                if ra.lo >= rb.hi =>
            {
                IndexFact::Contiguous(ra, start)
            }
            (OpKind::Min, IndexFact::Uniform(ra), IndexFact::Uniform(rb)) => {
                IndexFact::Uniform(IntRange {
                    lo: ra.lo.min(rb.lo),
                    hi: ra.hi.min(rb.hi),
                })
            }
            // Upper clamp is a provable no-op when even lane `L - 1` stays at or below `rb.lo`.
            (OpKind::Min, IndexFact::Contiguous(ra, start), IndexFact::Uniform(rb))
            | (OpKind::Min, IndexFact::Uniform(rb), IndexFact::Contiguous(ra, start))
                if ra
                    .hi
                    .checked_add(self.last_lane)
                    .is_some_and(|end| end <= rb.lo) =>
            {
                IndexFact::Contiguous(ra, start)
            }
            _ => IndexFact::Unknown,
        }
    }
}

fn literal_index_fact(v: f32) -> IndexFact {
    if !v.is_finite() || v < 0.0 {
        return IndexFact::Unknown;
    }
    if v.fract() == 0.0 && v <= EXACT_INT_MAX as f32 {
        return IndexFact::Uniform(IntRange::point(v as u64));
    }
    if v.fract() == 0.5 && v.floor() <= EXACT_HALF_MAX as f32 {
        return IndexFact::UniformHalf(IntRange::point(v.floor() as u64));
    }
    IndexFact::Unknown
}

impl IndexContext<'_> {
    fn fact_of(
        &self,
        node: Node<'_, ExprData>,
        value: ValueId,
        facts: &SideTable<IndexFact>,
    ) -> IndexFact {
        let Some(t) = self.active_traversal() else {
            return IndexFact::Unknown;
        };
        let mut step = IndexStep {
            last_lane: u64::from(t.lanes - 1),
            start: LoadStart::Sample(value),
        };
        let kids = node.kids();
        match (node.get(), &*kids) {
            (ExprData::Const(Lit::Real(v)), _) => literal_index_fact(*v),
            (ExprData::Uniform(u), _) => match t.fixed_origin {
                Some([x0, _]) if *u == self.origin_slots[0] => literal_index_fact(x0),
                Some([_, y0]) if *u == self.origin_slots[1] => literal_index_fact(y0),
                _ => IndexFact::Unknown,
            },
            (ExprData::Var(i), _) => match Binder::from_var(*i) {
                Some(b) if b == t.lane => step.exact_contiguous(IntRange::point(0)),
                Some(b) if b == t.col => {
                    let w = u64::from(t.extent[0]);
                    let l = u64::from(t.lanes);
                    let rem = w % l;
                    let Some(col_max) = w.checked_sub(if rem == 0 { l } else { rem }) else {
                        return IndexFact::Unknown;
                    };
                    if col_max <= EXACT_INT_MAX {
                        IndexFact::Uniform(IntRange { lo: 0, hi: col_max })
                    } else {
                        IndexFact::Unknown
                    }
                }
                Some(b) if b == t.row => {
                    let Some(row_max) = u64::from(t.extent[1]).checked_sub(1) else {
                        return IndexFact::Unknown;
                    };
                    if row_max <= EXACT_INT_MAX {
                        IndexFact::Uniform(IntRange { lo: 0, hi: row_max })
                    } else {
                        IndexFact::Unknown
                    }
                }
                Some(b) => match self.fold_ranges[b.slot() as usize] {
                    FoldBinderRange::Known(r) => IndexFact::Uniform(r),
                    _ => IndexFact::Unknown,
                },
                None => IndexFact::Unknown,
            },
            (ExprData::Op(OpKind::Floor), &[a]) => match facts[a] {
                IndexFact::Uniform(r) | IndexFact::UniformHalf(r) => IndexFact::Uniform(r),
                // The load already truncates these nonnegative samples.
                IndexFact::Contiguous(r, start) | IndexFact::HalfContiguous(r, start) => {
                    IndexFact::Contiguous(r, start)
                }
                IndexFact::Unknown => IndexFact::Unknown,
            },
            (ExprData::Op(OpKind::Ceil | OpKind::Round), &[a]) => match facts[a] {
                IndexFact::Uniform(r) => IndexFact::Uniform(r),
                fact @ IndexFact::Contiguous(..) => fact,
                _ => IndexFact::Unknown,
            },
            (
                ExprData::Op(
                    op @ (OpKind::Add | OpKind::Sub | OpKind::Mul | OpKind::Max | OpKind::Min),
                ),
                &[a, b],
            ) => {
                // Only the bound column itself can stand for the address.
                // A row or fold counter may have exactly the same range.
                if *op == OpKind::Add
                    && [(a, b), (b, a)].into_iter().any(|(counter, offset)| {
                        matches!(*counter, ExprData::Var(i) if i == t.col.var())
                            && facts[offset].starts_at_zero()
                    })
                {
                    step.start = LoadStart::Sweep(t.col);
                }
                step.binary(*op, facts[a], facts[b])
            }
            (ExprData::Op(op), args) if op.meaning().is_some() => op
                .meaning()
                .and_then(|m| {
                    m.eval(
                        |i| args.get(i).map(|&kid| facts[kid]),
                        // No index fact survives a unary step: the fact of an
                        // `Abs` is `Unknown`, as the arm below says of the op.
                        |_, _| Some(IndexFact::Unknown),
                        |prim, l, r| Some(step.binary(prim, l, r)),
                    )
                })
                .unwrap_or(IndexFact::Unknown),
            _ => IndexFact::Unknown,
        }
    }

    fn load_start(&self, fact: IndexFact, decl: BufferDecl) -> Option<LoadStart> {
        let t = self.active_traversal()?;
        let (range, start) = match fact {
            IndexFact::Contiguous(r, s) | IndexFact::HalfContiguous(r, s) => (r, s),
            _ => return None,
        };
        let len = u64::from(decl.width).checked_mul(u64::from(decl.height))?;
        let end = range.hi.checked_add(u64::from(t.lanes))?;
        (end <= len).then_some(start)
    }
}

/// Schedule `op` under an id of its own: a def that is part of a node's code
/// and is placed by its own variance, not the node's.
fn define(
    schedule: &mut Vec<Def>,
    next_id: &mut u64,
    op: ScheduledOp,
    variance: Variance,
) -> ValueId {
    let value = ValueId(*next_id);
    *next_id += 1;
    schedule.push(Def {
        value,
        op,
        variance,
    });
    value
}

/// Mark nodes reachable from `root` via DFS.
///
/// The arena may contain garbage nodes from junkify passes; only nodes
/// transitively referenced by `root` should appear in the schedule, except
/// through an empty fold, whose body is never evaluated.
fn mark_reachable<'a>(root: Node<'a, ExprData>, reachable: &mut SideTable<bool>) {
    let mut stack = alloc::vec![root];
    while let Some(n) = stack.pop() {
        if reachable[n] {
            continue;
        }
        reachable[n] = true;
        // An empty fold is its identity whatever its body says (see `arena_to_schedule`).
        if is_empty_fold(n) {
            continue;
        }
        for child in n.children() {
            if !reachable[child] {
                stack.push(child);
            }
        }
    }
}

/// Whether `n` is a fold over nothing: its monoid's identity, whatever its
/// body says. A range that is not known is not known to be empty, so it is
/// not one.
fn is_empty_fold(n: Node<'_, ExprData>) -> bool {
    matches!(*n, ExprData::Reduce(_)) && n.known_range().is_some_and(KnownRange::is_empty)
}

/// What reads a fold whose bound is a value, as far as a schedule has met it.
#[derive(Clone, Copy)]
enum ValueFold<'a> {
    /// Not such a fold.
    Not,
    /// Such a fold that nothing reachable has read yet.
    Unread,
    /// Such a fold, and the node that read it first.
    ReadBy(Node<'a, ExprData>),
}

/// The folds whose bound is a value that the schedule reaches, and who reads
/// each: the single-reader property placement rests on.
///
/// A fold whose bound is a value arrives inside the guard `passes::legalize_back`
/// ends with, `If(dom, If(Lt(lo, hi), fold, identity), NaN)`, and the fold's
/// one reader is the inner `If`, as its true arm. That makes the fold the
/// arm's alone to own, so its loop sits in an arm block and runs only for a
/// bound that names a count. A second reader, of any shape, would own the
/// fold at the two readers' lowest common ancestor, outside the arm, and the
/// loop would run unguarded: a bound of `+∞` or `2²⁴ + 2` stalls its counter
/// at `2²⁴`, which never reaches the end.
struct ValueFolds<'a> {
    /// By node; `None` when no reachable fold has a value bound.
    readers: Option<SideTable<ValueFold<'a>>>,
    /// The folds with a value bound, in arena order.
    folds: Vec<Node<'a, ExprData>>,
}

impl<'a> ValueFolds<'a> {
    /// The folds `folds`, none read yet.
    fn unread(folds: Vec<Node<'a, ExprData>>) -> Self {
        let Some(&first) = folds.first() else {
            return Self {
                readers: None,
                folds,
            };
        };
        let mut readers = first.dag().side_table(ValueFold::Not);
        for &fold in &folds {
            readers[fold] = ValueFold::Unread;
        }
        Self {
            readers: Some(readers),
            folds,
        }
    }

    /// Record `reader`'s reads of these folds, and check each.
    ///
    /// # Panics
    ///
    /// If `reader` is a second reader of a fold, or reads one other than as
    /// the true arm of an `If` (not the mask, and not the false arm too):
    /// the arena was not legalized, which is a pipeline bug and not a
    /// kernel's.
    fn read_by(&mut self, reader: Node<'a, ExprData>) {
        // An empty fold's children are not reached (`mark_reachable`).
        let Some(readers) = self.readers.as_mut() else {
            return;
        };
        if is_empty_fold(reader) {
            return;
        }
        for fold in reader.children() {
            match readers[fold] {
                ValueFold::Not => continue,
                ValueFold::ReadBy(first) => panic!(
                    "arena_to_schedule: {fold:?}, a fold whose bound is a value, is read by \
                     {first:?} and by {reader:?}: exactly one reader, an If's true arm, is the \
                     guard that owns it (passes::legalize_back ends with the guard, L5)"
                ),
                ValueFold::Unread => readers[fold] = ValueFold::ReadBy(reader),
            }
            let as_an_arm = matches!(
                (reader.get(), &*reader.kids()),
                (ExprData::Op(OpKind::If), &[mask, if_true, if_false])
                    if if_true == fold && mask != fold && if_false != fold
            );
            assert!(
                as_an_arm,
                "arena_to_schedule: {fold:?}, a fold whose bound is a value, is read by \
                 {reader:?} other than as an If's true arm: an arena that was not legalized \
                 (passes::legalize_back ends with the guard that owns such a fold, L5)"
            );
        }
    }

    /// Check, after the walk, that every value-bounded fold found a reader.
    ///
    /// # Panics
    ///
    /// If a fold was read by nothing: it is the root, or its readers were not
    /// reached, and either way no guard owns it.
    fn assert_every_fold_was_read(&self) {
        let Some(readers) = &self.readers else {
            return;
        };
        let unread = self
            .folds
            .iter()
            .find(|&&fold| matches!(readers[fold], ValueFold::Unread));
        if let Some(fold) = unread {
            panic!(
                "arena_to_schedule: {fold:?}, a fold whose bound is a value, is read by \
                 nothing: an arena that was not legalized (passes::legalize_back ends with the \
                 guard that owns such a fold, L5)"
            );
        }
    }
}

/// L3 after collapse: a fold's bound varies with no binder of the lattice.
///
/// A bound reads no lattice binder, so it is fixed before the lattice is
/// traversed: one value for the call or, where it is an enclosing fold's index,
/// one value per trip of that fold, and either way one value in every lane of a
/// batch. `collapse` picks the lattice's binder slots from those no reachable
/// `Var` or fold uses, so this cannot fail on a legalized arena. It is also
/// what keeps every lane of a guard's mask and of a latch's compare at one
/// value: the lane binder would vary them within a batch, and a guard's arm
/// would run on some of its lanes; the row and column binders would vary them
/// between batches, which the law forbids all the same.
fn assert_off_the_lattice(end: BoundEnd, reads: Variance, lattice: Variance) {
    let shared = reads.intersection(lattice);
    assert!(
        shared.is_const(),
        "arena_to_schedule: a fold's {end} bound varies with {shared:?}, a lattice binder's: \
         L3 after collapse (docs/language/2026-10-20-a-bound-is-a-value.md); a pipeline bug, \
         not a kernel's"
    );
}

/// Which values of a schedule are masks ([`ScheduledOp::is_mask`]), worked out
/// as far as a fold's bound asks, in schedule order.
struct MaskValues(Vec<bool>);

impl MaskValues {
    /// Whether `value`, a def of `schedule`, is a mask.
    fn is_mask(&mut self, schedule: &[Def], value: ValueId) -> bool {
        for def in &schedule[self.0.len()..] {
            assert_eq!(
                def.value.0 as usize,
                self.0.len(),
                "a schedule numbers its defs in order"
            );
            let mask = def.op.is_mask(|operand| self.0[operand.0 as usize]);
            self.0.push(mask);
        }
        self.0[value.0 as usize]
    }
}

/// Narrow a `Const` shift count to the `u8` immediate the hardware encoders
/// take, refusing anything a 32-bit lane cannot be shifted by.
///
/// The check belongs HERE, on the `f32`, because the narrowing is lossy in a
/// way that manufactures a legal-looking value: `256.0 as u32 as u8` is `0`,
/// so a count no target can honour would arrive at the encoder disguised as
/// the identity shift. Any later validation is checking the alias, not the
/// operand the kernel actually asked for.
fn shift_immediate(op: OpKind, count: f32) -> u8 {
    let Some(count) = ShiftCount::from_literal(count) else {
        panic!(
            "{op:?} shift count {count:?} is not a ShiftCount (an integer literal in \
             0..{}) — a 32-bit lane has no bits there, and the targets disagree \
             about what to do (x86 zeroes the whole destination, aarch64 \
             re-encodes the element size)",
            ShiftCount::WORD_BITS
        );
    };
    // Below `WORD_BITS`, so it fits.
    count.bits() as u8
}

/// Build a schedule directly from an [`ExprArena`](pixelflow_ir::arena::ExprArena).
///
/// The arena stores nodes in topological order (children before parents by
/// construction). We filter to reachable nodes, remap `ExprId` to `ValueId`,
/// and translate each node to a `ScheduledOp`.
///
/// The arena is a legalized one with no coordinate `Var` left; `traversal`
/// is how the CPU walks the lattice it is spelled through, which lowering
/// reads for the binders the kernel is spelled in. The schedule holds only the
/// kernel, with the [`ValueId`] of its value beside it: [`Nest`](super::Nest)
/// factors the lattice around that value.
///
/// - **The lane binder is a constant.** Its `Var` becomes
///   [`ScheduledOp::Lanes`], the iota every lane-varying value is built on.
///
/// `None` is an arena with no lattice (the lowering tests' raw arenas):
/// every read stays a gather.
///
/// A fold whose bound is a value arrives inside its guard (`passes::legalize_back`'s
/// last pass): its bounds are operands ([`operands`](super::operands)), and it
/// is read only as an `If`'s true arm.
///
/// Every def carries the variance of the node it was lowered from, which
/// scoping places it by. A block's base pointer has no node: it is the call's,
/// `CONST`.
///
/// `origin` is the uniform slots of the two origin scalars, which read
/// from the context entry after the link's block rather than from it.
///
/// # Panics
///
/// Panics if a `Param` or `Nary` node is encountered (these are not expected
/// in JIT compilation), or a `Var` that is no fold's binder survived
/// lowering: a coordinate or a retired axis, which means the lowering
/// pipeline was skipped, or an index past the binder slots, which means the
/// kernel is open. Such an index is a fold index that escaped its builder (a
/// placeholder, which the variance this reads types as constant) or an index
/// past the index space; either way this is the refusal that stops one from
/// being placed.
///
/// It also panics, for a fold whose bound is a value, when a bound reads a
/// binder of the lattice (L3 after collapse) or the fold is read other than
/// once, as an `If`'s true arm: an arena that was not legalized, a pipeline
/// bug and not a kernel's. A bound the emitter holds as a mask
/// (`ScheduledOp::is_mask`: a comparison, or a bitwise and/or/xor of two such) is
/// refused by name (`BoundSort`), at either end and on every tier alike: a mask
/// names no count.
pub(crate) fn arena_to_schedule(
    arena: &pixelflow_ir::arena::ExprArena,
    root: pixelflow_ir::arena::ExprId,
    origin: [UniformId; 2],
    traversal: Option<&Traversal>,
    xor: super::XorLayout,
) -> (Vec<Def>, ValueId) {
    let root_node = arena.at(root);
    let mut reachable = arena.dag().side_table(false);
    mark_reachable(root_node, &mut reachable);

    // The lane binder and the binders the lattice's loops bind, from the
    // traversal; and the folds that have a bound that is a value, from a scan.
    let lane = traversal.map(|t| t.lane);
    let lattice = traversal.map_or(Variance::CONST, Traversal::variance);
    let mut value_folds = Vec::new();
    let has_buffers = !arena.buffers().is_empty();
    let mut fold_ranges = [FoldBinderRange::Unseen; Binder::COUNT];
    for n in arena.dag().iter().filter(|&n| reachable[n]) {
        if let ExprData::Reduce(header) = *n {
            let (lo, hi) = header.attach(n.children().skip(1));
            if lo.value().is_some() || hi.value().is_some() {
                value_folds.push(n);
                if has_buffers {
                    fold_ranges[header.fold().binder().slot() as usize] = FoldBinderRange::Unknown;
                }
            } else if has_buffers {
                let slot = header.fold().binder().slot() as usize;
                if let Some(range) = n.known_range()
                    && let Some([first, last]) = IndexDomain::from(range).bounds()
                    && last <= EXACT_INT_MAX
                {
                    let bounds = IntRange {
                        lo: first,
                        hi: last,
                    };
                    fold_ranges[slot] = match fold_ranges[slot] {
                        FoldBinderRange::Unseen => FoldBinderRange::Known(bounds),
                        FoldBinderRange::Known(prev) => FoldBinderRange::Known(prev.join(bounds)),
                        FoldBinderRange::Unknown => FoldBinderRange::Unknown,
                    };
                } else {
                    fold_ranges[slot] = FoldBinderRange::Unknown;
                }
            }
        }
    }
    let mut folds = ValueFolds::unread(value_folds);
    let mut masks = MaskValues(Vec::new());
    let index_ctx = IndexContext {
        traversal,
        origin_slots: origin,
        fold_ranges,
    };
    let mut index_facts = (has_buffers && index_ctx.active_traversal().is_some())
        .then(|| arena.dag().side_table(IndexFact::Unknown));

    // What every value varies with, read once: each def carries its
    // node's, and a `RawGather` whose index lacks the lane binder's bit is
    // one load broadcast, not a gather. No lane fold (an arena `collapse`
    // never wrapped, the emit tests' raw arenas) means nothing is known to
    // be lane-uniform, and every read stays a gather.
    let variance = pixelflow_ir::variance::table(arena.dag());
    let lane_uniform =
        |n: Node<'_, ExprData>| lane.is_some_and(|lane| variance[n].is_invariant_in(lane.var()));

    // Node to ValueId mapping. u64::MAX = unmapped (unreachable).
    let mut id_map = arena.dag().side_table(ValueId(u64::MAX));
    let mut schedule = Vec::new();
    let mut next_id = 0;

    // The uniform blocks' base pointers, one `Context` def each, made on
    // first use: a block has no arena node to map, unlike a buffer, whose
    // `Buffer` leaf is its `Context` def.
    let mut blocks: alloc::collections::BTreeMap<u16, ValueId> =
        alloc::collections::BTreeMap::new();

    for n in arena.dag().iter() {
        if !reachable[n] {
            continue;
        }
        let kids = n.kids();
        folds.read_by(n);

        let map_child = |child: Node<'_, ExprData>| -> ValueId {
            let mapped = id_map[child];
            assert!(
                mapped.0 != u64::MAX,
                "arena_to_schedule: child {child:?} not yet mapped -- \
                 arena is not in topological order or child is unreachable"
            );
            mapped
        };

        let sched_op = match (n.get(), &*kids) {
            (ExprData::Precision(_), _) => panic!("unresolved precision reached native emission"),
            (ExprData::Placeholder(identity), _) => {
                panic!("arena_to_schedule: fold index scope {identity} escaped without its binder")
            }
            (ExprData::Var(i), _) => match Binder::from_var(*i) {
                None if *i < Variance::VARIABLES => panic!(
                    "arena_to_schedule: Var({i}) is a coordinate or a retired axis, which \
                     the lowering pipeline substitutes away or refuses -- this schedule was \
                     built without it"
                ),
                None => panic!(
                    "arena_to_schedule: Var({i}) is past the binder slots: a fold index that \
                     escaped its builder, or an index past the index space. No fold binds it, \
                     so the kernel is open"
                ),
                Some(b) if lane == Some(b) => ScheduledOp::Lanes,
                Some(b) => ScheduledOp::Var(b),
            },
            (ExprData::Const(lit), _) => ScheduledOp::Const(*lit),
            (ExprData::Param(i), _) => {
                panic!("ExprData::Param({i}) reached the JIT emitter: a `Param` has no value")
            }
            (ExprData::Buffer(id), _) => ScheduledOp::Table(id.0),
            // Per-call arguments occupy fixed offsets regardless of table count.
            (ExprData::Uniform(u), _) => {
                let (ctx_slot, offset) = match origin.iter().position(|&o| o == *u) {
                    Some(axis) => (1, axis as u64),
                    None => (0, u.0),
                };
                let block = *blocks.entry(ctx_slot).or_insert_with(|| {
                    // No node: the call's pointer, the same at every sample.
                    let base = ScheduledOp::Context(ctx_slot);
                    define(&mut schedule, &mut next_id, base, Variance::CONST)
                });
                ScheduledOp::Uniform(block, offset)
            }
            // A reinterpretation is its operand: the same lanes, read as the
            // other sort. It defines nothing and takes no `ValueId`; whatever
            // reads it reads the operand, so no backend sees it and no `mov`
            // is spent on it.
            (ExprData::Op(OpKind::Bits | OpKind::Float), &[child]) => {
                let operand = map_child(child);
                id_map[n] = operand;
                continue;
            }
            // A bit count the target keeps: every other is word arithmetic by now.
            (ExprData::Op(OpKind::Popcount), &[child]) => ScheduledOp::Popcount(map_child(child)),
            // As for the bit count.
            (ExprData::Op(OpKind::UAddSat), &[a, b]) => {
                ScheduledOp::SaturatingAdd(map_child(a), map_child(b))
            }
            (ExprData::Op(OpKind::IDot), &[acc, a, b]) => ScheduledOp::Dot(
                super::DotKind::Signed,
                map_child(acc),
                map_child(a),
                map_child(b),
            ),
            (ExprData::Op(OpKind::UDot), &[acc, a, b]) => ScheduledOp::Dot(
                super::DotKind::Unsigned,
                map_child(acc),
                map_child(a),
                map_child(b),
            ),
            (ExprData::Op(OpKind::UIDot), &[acc, a, b]) => ScheduledOp::Dot(
                super::DotKind::UnsignedSigned,
                map_child(acc),
                map_child(a),
                map_child(b),
            ),
            // A bit matrix product the target keeps is what reads the matrix
            // alone, in defs of their own, and then the product: the first are
            // placed out of every loop the matrix is the same in.
            (ExprData::Op(OpKind::BitMatXor), &[m0, m1, x]) if xor == super::XorLayout::Rows => {
                let matrix = variance[m0].union(variance[m1]);
                let mut rows = |pair| {
                    let op = ScheduledOp::MatrixRows(pair, map_child(m0), map_child(m1));
                    define(&mut schedule, &mut next_id, op, matrix)
                };
                let low = rows(LanePair::Low);
                if lane_uniform(m0) && lane_uniform(m1) {
                    ScheduledOp::MatrixProduct(low, map_child(x))
                } else {
                    ScheduledOp::LanewiseMatrixProduct(low, rows(LanePair::High), map_child(x))
                }
            }
            // As for the exclusive or, with a def for each half of the matrix,
            // since each word is ready as soon as it is known.
            (ExprData::Op(op @ (OpKind::BitMatOr | OpKind::BitMatXor)), &[m0, m1, x]) => {
                let join = if *op == OpKind::BitMatOr {
                    super::NibbleJoin::Or
                } else {
                    super::NibbleJoin::Xor
                };
                assert!(
                    lane_uniform(m0) && lane_uniform(m1),
                    "arena_to_schedule: a nibble product's matrix varies across the lanes; \
                     legalize_back keeps only a lane-invariant one"
                );
                let [low, high] = [m0, m1].map(|columns| {
                    let op = ScheduledOp::NibbleColumns(join, map_child(columns));
                    define(&mut schedule, &mut next_id, op, variance[columns])
                });
                ScheduledOp::NibbleProduct(join, low, high, map_child(x))
            }
            (ExprData::Op(op), &[child]) => match UnaryTranscendental::of(*op) {
                Some(trans) => ScheduledOp::UnaryTranscendental(trans, map_child(child)),
                None => ScheduledOp::Unary(legal(*op), map_child(child)),
            },
            // Shl/Shr/Sar fold their Const shift-count operand into an immediate, so
            // the count never becomes a scheduled value (matching the imm-only
            // hardware shift encoders). The count const may still appear as its
            // own schedule entry (harmless/unused) if shared.
            (ExprData::Op(op @ (OpKind::Shl | OpKind::Shr | OpKind::Sar)), &[a, b]) => {
                let amount = match *b {
                    ExprData::Const(Lit::Real(v)) => shift_immediate(*op, v),
                    _ => panic!(
                        "{:?} shift count must be a real Const (lowering guarantees this)",
                        op
                    ),
                };
                ScheduledOp::ShiftImm(legal(*op), map_child(a), amount)
            }
            // RawGather's buffer leaf is its base pointer's def, mapped like
            // any other child. An index the lane binder does not reach is one
            // address for the whole batch (`Broadcast`); one provably affine
            // `base + lane` and in bounds for all `L` lanes without clamping
            // or row wrapping is one vector load (`LoadContiguous`); every
            // other index stays a per-lane `Gather`.
            (ExprData::Op(OpKind::RawGather), &[buf, idx]) => {
                let ExprData::Buffer(buf_id) = *buf else {
                    panic!(
                        "RawGather's first child must be a Buffer leaf, got {:?}",
                        *buf
                    );
                };
                if lane_uniform(idx) {
                    ScheduledOp::Broadcast(map_child(idx), map_child(buf))
                } else if let Some(facts) = index_facts.as_ref()
                    && let Some(start) =
                        index_ctx.load_start(facts[idx], *arena.buffer_decl(buf_id))
                {
                    ScheduledOp::LoadContiguous(start, map_child(buf))
                } else {
                    ScheduledOp::Gather(map_child(idx), map_child(buf))
                }
            }
            // A lookup the target keeps (`IsaBackend::NATIVE`) is two defs:
            // the table's row, which varies only as the row does and so is
            // placed out of every loop the row is invariant in, and the
            // shuffle of `x`'s bytes against it. `legalize_back` keeps a
            // lookup only where its row is lane-invariant, since the row is
            // read from lane 0.
            (ExprData::Op(OpKind::RawLookup), &[buf, row, x]) => {
                assert!(
                    matches!(*buf, ExprData::Buffer(_)),
                    "RawLookup's first child must be a Buffer leaf, got {:?}",
                    *buf
                );
                assert!(
                    lane_uniform(row),
                    "arena_to_schedule: a RawLookup's row varies across the lanes; \
                     legalize_back keeps only a lane-invariant one"
                );
                let table = define(
                    &mut schedule,
                    &mut next_id,
                    ScheduledOp::TableRow(map_child(row), map_child(buf)),
                    variance[row].union(variance[buf]),
                );
                ScheduledOp::Shuffle(table, map_child(x))
            }
            // Unreachable precondition: every compile entry point runs
            // `passes::lower_dwrt` before scheduling, which either rewrites
            // all `Dwrt` (autodiff) nodes into chain-rule arithmetic or errors
            // loudly on an op it cannot differentiate. A `Dwrt` here means a
            // caller bypassed that pipeline. Fail loudly rather than as a
            // cryptic instruction-emit panic.
            (ExprData::Op(OpKind::Dwrt), &[_, _]) => panic!(
                "arena_to_schedule: a Dwrt (autodiff) node reached the JIT \
                 emitter. lower_dwrt runs in every compile entry point and \
                 either eliminates Dwrt or refuses to compile, so a survivor \
                 means this schedule was built without the lowering pipeline."
            ),
            (ExprData::Op(op), &[a, b]) => match CompareOp::of(*op) {
                Some(compare) => ScheduledOp::Compare(compare, map_child(a), map_child(b)),
                None => match BinaryTranscendental::of(*op) {
                    Some(trans) => {
                        ScheduledOp::BinaryTranscendental(trans, map_child(a), map_child(b))
                    }
                    None => ScheduledOp::Binary(legal(*op), map_child(a), map_child(b)),
                },
            },
            (ExprData::Op(OpKind::Gather), &[buf, x, y]) => {
                assert!(
                    matches!(*buf, ExprData::Buffer(_)),
                    "Gather's first child must be a Buffer leaf, got {:?}",
                    *buf
                );
                ScheduledOp::Gather2D(map_child(x), map_child(y), map_child(buf))
            }
            (ExprData::Op(OpKind::MulAdd), &[a, b, c]) => {
                ScheduledOp::MulAdd(map_child(a), map_child(b), map_child(c))
            }
            (ExprData::Op(OpKind::NegMulAdd), &[a, b, c]) => {
                ScheduledOp::NegMulAdd(map_child(a), map_child(b), map_child(c))
            }
            (ExprData::Op(OpKind::If), &[a, b, c]) => {
                ScheduledOp::If(map_child(a), map_child(b), map_child(c))
            }
            (ExprData::Op(op), &[_, _, _]) => not_legal(*op),
            (ExprData::Apply(k), &[x, y]) => ScheduledOp::Call(k.key(), map_child(x), map_child(y)),
            (ExprData::Ref(k) | ExprData::Apply(k), _) => {
                panic!("unbound or malformed kernel call {:?}", k.key())
            }
            (ExprData::Op(op), [] | [_, _, _, _, ..]) => panic!(
                "arena_to_schedule: {op:?} has four or more operands, and no op the JIT \
                 emits takes that many"
            ),
            // Its body was not reached (`mark_reachable`), and the arena's
            // variance for it is `CONST` already: the identity's.
            (ExprData::Reduce(header), _) if is_empty_fold(n) => {
                ScheduledOp::Const(header.fold().monoid().identity())
            }
            // A surviving fold: `body` was already walked above (it is an
            // ordinary child, scheduled before its parent by the arena's own
            // topological order), so `map_child(body)` is that per-iteration
            // value's `ValueId` in *this* numbering. `scopes::extract_folds` reads
            // it back out into the fold's own `ScopeFold`; nothing after
            // that resolves it as an operand (see `ScheduledOp::Reduce`). A
            // value bound is an operand of its fold (`operands`): `lo` seeds
            // the loop and `hi` is read at its latch.
            (ExprData::Reduce(header), &[body, ref values @ ..]) => {
                let fold = header.fold();
                let (lo, hi) = header.attach(values.iter().copied());
                for (end, bound) in [(BoundEnd::Lo, lo), (BoundEnd::Hi, hi)] {
                    let Bound::Value(term) = bound else { continue };
                    let reads = variance[term];
                    if let Err(refusal) = fold.admits_bound(end, reads) {
                        panic!("arena_to_schedule: {refusal}");
                    }
                    assert_off_the_lattice(end, reads, lattice);
                    // A mask names no count, at either end, in whichever
                    // file a target keeps it: `is_mask` asks, before
                    // selection, what the emitter will hold as one.
                    assert!(
                        !masks.is_mask(&schedule, map_child(term)),
                        "arena_to_schedule: {}: the bound is a mask (a comparison, or a \
                         bitwise op on masks), which names no count; until a bound is typed \
                         (T6 of docs/language/2026-10-17-the-arena-is-typed.md) it is refused \
                         here, on every tier",
                        BoundRefusal::BoundSort { end }
                    );
                }
                ScheduledOp::Reduce {
                    looping: Looping::Fold(fold),
                    lo: lo.map(map_child),
                    hi: hi.map(map_child),
                    body: map_child(body),
                }
            }
            (ExprData::Reduce(_), &[]) => {
                panic!("arena_to_schedule: a Reduce node has its body as its first child")
            }
        };
        // Numbered after the op is built: a `Uniform` may have pushed its
        // block's `Context` def just above, and ids follow schedule order.
        let vid = ValueId(next_id);
        next_id += 1;
        id_map[n] = vid;
        if let Some(facts) = index_facts.as_mut() {
            facts[n] = index_ctx.fact_of(n, vid, facts);
        }
        schedule.push(Def {
            value: vid,
            op: sched_op,
            variance: variance[n],
        });
    }
    folds.assert_every_fold_was_read();
    (schedule, id_map[root_node])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::operands;
    use pixelflow_ir::arena::{ExprArena, ExprId};
    use pixelflow_ir::fold::{Fold, Monoid};

    /// The uniform slots a schedule built by hand names for the origin.
    ///
    /// A raw arena declares no uniform at all, so `origin_slots` has
    /// nothing to find; the tests below that feed the scheduler an
    /// unlegalized arena on purpose name the slots themselves.
    const RAW_ORIGIN: [UniformId; 2] = [UniformId(0), UniformId(1)];

    /// A `Dwrt` that reaches the scheduler (a caller bypassed the lowering
    /// pipeline) must fail loudly at the schedule boundary, not as a cryptic
    /// emit panic. The compile entry points run `lower_dwrt` first, so this
    /// exercises calling `arena_to_schedule` directly.
    ///
    /// Its operand is a fold binder rather than `X`: a coordinate `Var` is a
    /// survivor of its own, refused a line earlier (see
    /// `a_surviving_coordinate_fails_loudly`), and would answer for the
    /// `Dwrt` before the `Dwrt` was ever reached.
    #[test]
    #[should_panic(expected = "Dwrt (autodiff) node reached the JIT")]
    fn surviving_dwrt_fails_loudly() {
        let mut a = ExprArena::new();
        let i = a.push_var(Binder::from_slot(0).expect("slot 0 exists").var());
        let v = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, i, v);
        let _ = arena_to_schedule(&a, root, RAW_ORIGIN, None, crate::program::XorLayout::Rows);
    }

    /// A coordinate `Var` is the survivor the collapse ABI added: the
    /// lattice's folds substitute `X` and `Y` away, so one reaching the
    /// scheduler is an arena that never went through `program::lattice`.
    #[test]
    #[should_panic(expected = "is a coordinate")]
    fn a_surviving_coordinate_fails_loudly() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let two = a.push_const(2.0);
        let root = a.push_binary(OpKind::Mul, x, two);
        let _ = arena_to_schedule(&a, root, RAW_ORIGIN, None, crate::program::XorLayout::Rows);
    }

    /// A raw reference has no bound coordinates. Only a two-argument
    /// application may enter the schedule as a native call.
    #[test]
    #[should_panic(expected = "unbound or malformed kernel call")]
    fn an_unbound_reference_fails_loudly() {
        let named = pixelflow_ir::Kernel::x()
            .mul(&pixelflow_ir::Kernel::constant(3.0))
            .by_ref();
        let mut arena = ExprArena::new();
        let root = arena.splice_term(named.term());
        let _ = arena_to_schedule(
            &arena,
            root,
            RAW_ORIGIN,
            None,
            crate::program::XorLayout::Rows,
        );
    }

    /// The uniform slots after the one a test below declares for a count, so
    /// that the count is not read as an origin axis.
    const AFTER_ONE_UNIFORM: [UniformId; 2] = [UniformId(1), UniformId(2)];

    /// The bound that is the count itself.
    fn the_count(_: &mut ExprArena, count: ExprId) -> ExprId {
        count
    }

    /// The literal at the end of a range a test bounds by a value at the other.
    const OTHER_END: u64 = 8;

    /// A count, a fold bounded at `at` by `end(count)`, and a guard around it:
    /// `If(Lt(0, count), Σ_i i, 0)`, as `(arena, count, fold, root)`. The fold's
    /// other bound is a literal: `0` below, [`OTHER_END`] above. The `If`'s test
    /// is a stand-in, not the `Lt(lo, hi)` that `passes::legalize_back` builds:
    /// lowering asks only that the fold has one reader, an `If`'s true arm.
    ///
    /// The body is the binder's own `Var`, not `X`: a coordinate is a
    /// survivor refused first, and would answer for the bound.
    fn a_guarded_fold(
        at: BoundEnd,
        end: impl FnOnce(&mut ExprArena, ExprId) -> ExprId,
    ) -> (ExprArena, ExprId, ExprId, ExprId) {
        let mut a = ExprArena::new();
        let slot = a.declare_uniform(pixelflow_ir::Uniform::new(3.0).decl());
        let count = a.push_uniform(slot);
        let end = Bound::Value(end(&mut a, count));
        let (lo, hi) = match at {
            BoundEnd::Lo => (end, Bound::Lit(OTHER_END)),
            BoundEnd::Hi => (Bound::Lit(0), end),
        };
        let binder = Binder::from_slot(0).expect("slot 0 exists");
        let i = a.push_var(binder.var());
        let fold = a.push_reduce(Fold::new(Monoid::SUM, binder), lo, hi, i);
        let zero = a.push_const(0.0);
        let runs = a.push_binary(OpKind::Lt, zero, count);
        let root = a.push_ternary(OpKind::If, runs, fold, zero);
        (a, count, fold, root)
    }

    /// A bound that is a value is an operand of its fold, so the carve,
    /// ownership and the closure check see it as a read of the `Reduce`.
    #[test]
    fn a_value_bound_is_an_operand_of_its_fold() {
        let (a, _, _, root) = a_guarded_fold(BoundEnd::Hi, the_count);
        let (schedule, _) = arena_to_schedule(
            &a,
            root,
            AFTER_ONE_UNIFORM,
            None,
            crate::program::XorLayout::Rows,
        );

        let reduce = schedule
            .iter()
            .find(|def| matches!(def.op, ScheduledOp::Reduce { .. }))
            .expect("the fold survives");
        let ScheduledOp::Reduce { lo, hi, .. } = reduce.op else {
            unreachable!("matched a Reduce above")
        };
        let Bound::Value(count) = hi else {
            panic!("the end is the count: {hi:?}")
        };
        assert_eq!(lo, Bound::Lit(0));
        let loads = schedule
            .iter()
            .find(|def| def.value == count)
            .map(|d| &d.op);
        assert!(
            matches!(loads, Some(ScheduledOp::Uniform(..))),
            "the end names the uniform's load, not a copy: {loads:?}"
        );
        assert_eq!(operands(&reduce.op).collect::<Vec<_>>(), [count]);
    }

    /// A value-bounded fold read by an `Add` is one nothing guarded, and the
    /// loop would run for any count: the arena was not legalized.
    #[test]
    #[should_panic(expected = "other than as an If's true arm")]
    fn an_unguarded_value_bounded_fold_fails_loudly() {
        let (mut a, _, fold, _) = a_guarded_fold(BoundEnd::Hi, the_count);
        let one = a.push_const(1.0);
        let root = a.push_binary(OpKind::Add, fold, one);
        let _ = arena_to_schedule(
            &a,
            root,
            AFTER_ONE_UNIFORM,
            None,
            crate::program::XorLayout::Rows,
        );
    }

    /// An `If`'s false arm is not its true arm: the guard skips the loop for
    /// the wrong mask.
    #[test]
    #[should_panic(expected = "other than as an If's true arm")]
    fn a_value_bounded_fold_in_the_false_arm_fails_loudly() {
        let (mut a, count, fold, _) = a_guarded_fold(BoundEnd::Hi, the_count);
        let zero = a.push_const(0.0);
        let runs = a.push_binary(OpKind::Lt, zero, count);
        let root = a.push_ternary(OpKind::If, runs, zero, fold);
        let _ = arena_to_schedule(
            &a,
            root,
            AFTER_ONE_UNIFORM,
            None,
            crate::program::XorLayout::Rows,
        );
    }

    /// Two `If`s that both read the fold as their true arm each pass the
    /// shape check, and own the fold between them at their common ancestor,
    /// outside both arms: the loop would run unguarded, and a count of `+∞`
    /// would stall its counter at `2²⁴` for ever. The reader count is what
    /// catches it, whatever the readers' shape.
    #[test]
    #[should_panic(expected = "and by")]
    fn a_value_bounded_fold_with_two_guards_fails_loudly() {
        let (mut a, count, fold, guarded) = a_guarded_fold(BoundEnd::Hi, the_count);
        let one = a.push_const(1.0);
        let runs = a.push_binary(OpKind::Lt, one, count);
        let other = a.push_ternary(OpKind::If, runs, fold, one);
        let root = a.push_binary(OpKind::Add, guarded, other);
        let _ = arena_to_schedule(
            &a,
            root,
            AFTER_ONE_UNIFORM,
            None,
            crate::program::XorLayout::Rows,
        );
    }

    /// A value-bounded fold that is the root has no reader at all.
    #[test]
    #[should_panic(expected = "is read by nothing")]
    fn a_value_bounded_fold_nothing_reads_fails_loudly() {
        let (a, _, fold, _) = a_guarded_fold(BoundEnd::Hi, the_count);
        let _ = arena_to_schedule(
            &a,
            fold,
            AFTER_ONE_UNIFORM,
            None,
            crate::program::XorLayout::Rows,
        );
    }

    /// The fold's own guard is in the arena but unreachable from the root:
    /// what a rebuilt arena leaves behind (`rebuild_arena` appends and keeps
    /// the nodes it replaced). Only reachable readers count.
    #[test]
    fn a_reader_that_is_not_reachable_is_not_a_reader() {
        let (mut a, _, fold, guarded) = a_guarded_fold(BoundEnd::Hi, the_count);
        let one = a.push_const(1.0);
        let _stale = a.push_binary(OpKind::Add, fold, one);
        let _ = arena_to_schedule(
            &a,
            guarded,
            AFTER_ONE_UNIFORM,
            None,
            crate::program::XorLayout::Rows,
        );
    }

    /// L3 after collapse: a bound reads no coordinate, and collapse spells the
    /// coordinates through the lattice's binders, so a bound reads none of
    /// them. Only the lane binder would vary
    /// a guard's mask within a batch; `row` and `col` would vary it between
    /// batches, which is refused all the same. `collapse` picks its binders
    /// from slots nothing else uses, so no pipeline builds this; it is built by
    /// hand, with the traversal named beside it.
    ///
    /// `Σ_{i<row} i`, `row` being the lattice's.
    #[test]
    #[should_panic(expected = "a lattice binder's")]
    fn a_bound_on_a_lattice_binder_fails_loudly() {
        let slot = |n| Binder::from_slot(n).expect("the slot exists");
        let (i, row, col, lane) = (slot(0), slot(1), slot(2), slot(3));
        let mut a = ExprArena::new();
        let index = a.push_var(i.var());
        let rows = a.push_var(row.var());
        let fold = a.push_reduce(
            Fold::new(Monoid::SUM, i),
            Bound::Lit(0),
            Bound::Value(rows),
            index,
        );
        let zero = a.push_const(0.0);
        let runs = a.push_binary(OpKind::Lt, zero, rows);
        let root = a.push_ternary(OpKind::If, runs, fold, zero);
        let traversal = Traversal {
            order: super::super::lattice::SweepOrder::Rows,
            coordinates: Coordinates::Flat,
            fixed_origin: None,
            row,
            col,
            lane,
            extent: [4, 1],
            lanes: 4,
        };
        let _ = arena_to_schedule(
            &a,
            root,
            RAW_ORIGIN,
            Some(&traversal),
            crate::program::XorLayout::Rows,
        );
    }

    /// What lowering a fold bounded at `at` by `end(count)` panics with, or
    /// `None` if it lowers.
    fn refusal_of_the_end(
        at: BoundEnd,
        end: impl FnOnce(&mut ExprArena, ExprId) -> ExprId,
    ) -> Option<String> {
        let (a, _, _, root) = a_guarded_fold(at, end);
        let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = arena_to_schedule(
                &a,
                root,
                AFTER_ONE_UNIFORM,
                None,
                crate::program::XorLayout::Rows,
            );
        }))
        .err()?;
        let message = match payload.downcast::<String>() {
            Ok(message) => *message,
            Err(payload) => payload
                .downcast_ref::<&str>()
                .map_or_else(String::new, |message| (*message).to_owned()),
        };
        Some(message)
    }

    /// Whether lowering refuses a fold bounded at `at` by `end(count)` by
    /// name, as a mask, and not for some other reason.
    fn is_refused_as_a_mask(
        at: BoundEnd,
        end: impl FnOnce(&mut ExprArena, ExprId) -> ExprId,
    ) -> bool {
        refusal_of_the_end(at, end).is_some_and(|message| message.contains("BoundSort"))
    }

    /// A mask names no count, so a bound the emitter holds as one is refused
    /// at either end and on every tier alike, by `ScheduledOp::is_mask`, which
    /// AVX-512's selector is held to: a comparison, a bitwise op on two masks, a
    /// reinterpretation of either. A bitwise op on a mask and a number is a
    /// number, and a count.
    #[test]
    fn a_bound_is_refused_exactly_when_the_emitter_holds_it_as_a_mask() {
        let lt = |a: &mut ExprArena, c| {
            let zero = a.push_const(0.0);
            a.push_binary(OpKind::Lt, zero, c)
        };
        let gt = |a: &mut ExprArena, c| {
            let one = a.push_const(1.0);
            a.push_binary(OpKind::Gt, c, one)
        };
        for at in [BoundEnd::Lo, BoundEnd::Hi] {
            assert!(is_refused_as_a_mask(at, lt), "{at}: a comparison is a mask");
            assert!(
                is_refused_as_a_mask(at, |a, c| {
                    let (x, y) = (lt(a, c), gt(a, c));
                    a.push_binary(OpKind::BitAnd, x, y)
                }),
                "{at}: a bitwise and of two masks is a mask"
            );
            assert!(
                is_refused_as_a_mask(at, |a, c| {
                    let (x, y) = (lt(a, c), gt(a, c));
                    a.push_binary(OpKind::BitXor, x, y)
                }),
                "{at}: a bitwise xor of two masks is a mask"
            );
            assert!(
                is_refused_as_a_mask(at, |a, c| {
                    let (x, y) = (lt(a, c), gt(a, c));
                    let both = a.push_binary(OpKind::BitOr, x, y);
                    let wider = a.push_binary(OpKind::BitAnd, both, y);
                    a.push_binary(OpKind::BitOr, wider, x)
                }),
                "{at}: a bitwise op on masks is a mask, however deep"
            );
            assert!(
                is_refused_as_a_mask(at, |a, c| {
                    let mask = lt(a, c);
                    a.push_unary(OpKind::Bits, mask)
                }),
                "{at}: a reinterpretation defines no value: it is its operand, a mask"
            );
            assert_eq!(
                refusal_of_the_end(at, |a, c| {
                    let mask = lt(a, c);
                    let three = a.push_const(3.0);
                    a.push_binary(OpKind::BitAnd, mask, three)
                }),
                None,
                "{at}: a mask and a number is a number: 3 where it holds, 0 where it does not"
            );
            assert_eq!(
                refusal_of_the_end(at, |a, c| {
                    let one = a.push_const(1.0);
                    a.push_binary(OpKind::Add, c, one)
                }),
                None,
                "{at}: arithmetic is a number"
            );
            assert_eq!(
                refusal_of_the_end(at, the_count),
                None,
                "{at}: a uniform is a number"
            );
        }
    }

    /// The refusal names the law: a mask names no count.
    #[test]
    #[should_panic(expected = "BoundSort")]
    fn a_bound_that_is_a_mask_fails_by_name() {
        let (a, _, _, root) = a_guarded_fold(BoundEnd::Hi, |a, count| {
            let zero = a.push_const(0.0);
            a.push_binary(OpKind::Lt, zero, count)
        });
        let _ = arena_to_schedule(
            &a,
            root,
            AFTER_ONE_UNIFORM,
            None,
            crate::program::XorLayout::Rows,
        );
    }

    fn flat_traversal(extent: [u32; 2], lanes: u32) -> Traversal {
        let slot = |n| Binder::from_slot(n).expect("slot exists");
        Traversal {
            order: super::super::lattice::SweepOrder::Rows,
            coordinates: Coordinates::Flat,
            fixed_origin: None,
            row: slot(0),
            col: slot(1),
            lane: slot(2),
            extent,
            lanes,
        }
    }

    fn lowered_read_op(a: &ExprArena, root: ExprId, traversal: Option<&Traversal>) -> ScheduledOp {
        let (schedule, vid) = arena_to_schedule(
            a,
            root,
            AFTER_ONE_UNIFORM,
            traversal,
            crate::program::XorLayout::Rows,
        );
        schedule
            .into_iter()
            .find(|d| d.value == vid)
            .expect("root def")
            .op
    }

    #[test]
    fn contiguous_start_needs_projection_equality_and_room_for_the_whole_vector() {
        use pixelflow_ir::arena::BufferIdentity;
        // Row and column have equal inclusive bounds 0..=4 and different values.
        let t = flat_traversal([8, 5], 4);
        let load = |counter: Binder, origin: f32, limit: f32| {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let lane = a.push_var(t.lane.var());
            let i = a.push_var(counter.var());
            let start = a.push_const(origin);
            let offsets = a.push_binary(OpKind::Add, start, lane);
            let value = a.push_binary(OpKind::Add, offsets, i);
            let index = a.push_unary(OpKind::Floor, value);
            let zero = a.push_const(0.);
            let last = a.push_const(limit);
            let lo = a.push_binary(OpKind::Max, index, zero);
            let clamped = a.push_binary(OpKind::Min, lo, last);
            let root = a.push_binary(OpKind::RawGather, b, clamped);
            let (defs, id) = arena_to_schedule(
                &a,
                root,
                AFTER_ONE_UNIFORM,
                Some(&t),
                crate::program::XorLayout::Rows,
            );
            let op = |value| {
                &defs
                    .iter()
                    .find(|d| d.value == value)
                    .expect("read operand")
                    .op
            };
            let read = op(id);
            if let ScheduledOp::LoadContiguous(LoadStart::Sample(v), _) = read {
                assert!(
                    matches!(
                        op(*v),
                        ScheduledOp::Binary(crate::program::BinaryOp::Add, ..)
                    ),
                    "the sampled address must bypass the floor and both clamps"
                );
            }
            read.clone()
        };

        for origin in [0., 0.5] {
            assert!(matches!(
                load(t.col, origin, 7.),
                ScheduledOp::LoadContiguous(LoadStart::Sweep(b), _) if b == t.col
            ));
            assert!(matches!(
                load(t.row, origin, 7.),
                ScheduledOp::LoadContiguous(LoadStart::Sample(_), _)
            ));
            assert!(matches!(load(t.col, origin, 6.), ScheduledOp::Gather(..)));
        }
        assert!(matches!(
            load(t.col, 1.5, 15.),
            ScheduledOp::LoadContiguous(LoadStart::Sample(_), _)
        ));
        for origin in [-0.5, 0.25] {
            assert!(matches!(load(t.col, origin, 15.), ScheduledOp::Gather(..)));
        }
    }

    #[test]
    fn load_contiguous_fires_for_provably_contiguous_in_bounds_indices() {
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        let t = flat_traversal([8, 4], 4);

        // 1. Bare `lane` within buffer.
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 4,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let l = a.push_var(t.lane.var());
            let root = a.push_binary(OpKind::RawGather, b, l);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::LoadContiguous(LoadStart::Sample(_), _)
            ));
        }

        // 2. `col + lane` on exact-multiple extent matching buffer width.
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 8,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let c = a.push_var(t.col.var());
            let l = a.push_var(t.lane.var());
            let idx = a.push_binary(OpKind::Add, c, l);
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::LoadContiguous(LoadStart::Sweep(b), _) if b == t.col
            ));
        }

        // 3. Remainder extent (`w = 10, L = 4`) where padded buffer (`width = 12`)
        //    covers the full 4-lane vector even on the remainder trip (`col = 8`).
        {
            let rem_t = flat_traversal([10, 1], 4);
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 12,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let c = a.push_var(rem_t.col.var());
            let l = a.push_var(rem_t.lane.var());
            let idx = a.push_binary(OpKind::Add, c, l);
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&rem_t)),
                ScheduledOp::LoadContiguous(LoadStart::Sweep(b), _) if b == rem_t.col
            ));
        }

        // 4. Lowered 2D clamped `Gather` with pixel-center `+ 0.5` offset:
        //    `clamp(floor(row), 0, 3) * 8 + clamp(floor(col + 0.5 + lane), 0, 7)`.
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 8,
                height: 4,
            });
            let b = a.push_buffer(buf);
            let r = a.push_var(t.row.var());
            let c = a.push_var(t.col.var());
            let l = a.push_var(t.lane.var());
            let half = a.push_const(0.5);
            let ch = a.push_binary(OpKind::Add, c, half);
            let x = a.push_binary(OpKind::Add, ch, l);
            let g = a.push_ternary(OpKind::Gather, b, x, r);
            let root = pixelflow_ir::passes::expand_gather(&mut a, g);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::LoadContiguous(..)
            ));
        }

        // 5. Fused 2D index `MulAdd(row, 8.0, col + lane)`.
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 8,
                height: 4,
            });
            let b = a.push_buffer(buf);
            let r = a.push_var(t.row.var());
            let c = a.push_var(t.col.var());
            let l = a.push_var(t.lane.var());
            let w = a.push_const(8.0);
            let cl = a.push_binary(OpKind::Add, c, l);
            let idx = a.push_ternary(OpKind::MulAdd, r, w, cl);
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::LoadContiguous(..)
            ));
        }

        // 6. Statically bounded fold binder `fold_i * 4 + lane` within buffer.
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let fold_b = Binder::from_slot(3).expect("slot 3");
            let fi = a.push_var(fold_b.var());
            let four = a.push_const(4.0);
            let base = a.push_binary(OpKind::Mul, fi, four);
            let l = a.push_var(t.lane.var());
            let idx = a.push_binary(OpKind::Add, base, l);
            let read = a.push_binary(OpKind::RawGather, b, idx);
            let root = a.push_reduce(
                Fold::new(Monoid::SUM, fold_b),
                Bound::Lit(0),
                Bound::Lit(4),
                read,
            );
            let (schedule, _) = arena_to_schedule(
                &a,
                root,
                AFTER_ONE_UNIFORM,
                Some(&t),
                crate::program::XorLayout::Rows,
            );
            assert!(
                schedule
                    .iter()
                    .any(|d| matches!(d.op, ScheduledOp::LoadContiguous(..))),
                "expected LoadContiguous inside statically bounded fold"
            );
        }
    }

    #[test]
    fn load_contiguous_falls_back_to_gather_whenever_unsound() {
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        let t = flat_traversal([8, 4], 4);

        // 1. No traversal (raw arena).
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let l = a.push_var(t.lane.var());
            let root = a.push_binary(OpKind::RawGather, b, l);
            assert!(matches!(
                lowered_read_op(&a, root, None),
                ScheduledOp::Gather(..)
            ));
        }

        // 2. Callee traversal (`Lanes` becomes arbitrary `Argument(0)`).
        {
            let callee_t = Traversal {
                coordinates: Coordinates::Callee,
                ..flat_traversal([4, 1], 4)
            };
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let l = a.push_var(callee_t.lane.var());
            let root = a.push_binary(OpKind::RawGather, b, l);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&callee_t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 3. Remainder-batch overflow (`extent[0] = 10, L = 4, buf.width = 10`):
        //    on the remainder trip `col = 8`, loading 4 lanes would read 10 and 11 OOB.
        {
            let rem_t = flat_traversal([10, 1], 4);
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 10,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let c = a.push_var(rem_t.col.var());
            let l = a.push_var(rem_t.lane.var());
            let idx = a.push_binary(OpKind::Add, c, l);
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&rem_t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 4. Narrower-than-batch overflow (`extent[0] = 3, L = 4, buf.width = 3`).
        {
            let narrow_t = flat_traversal([3, 1], 4);
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 3,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let l = a.push_var(narrow_t.lane.var());
            let root = a.push_binary(OpKind::RawGather, b, l);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&narrow_t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 5. Runtime uniform offset (`(u + col) + lane`): unbounded/fractional/NaN at runtime.
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 64,
                height: 1,
            });
            let u = a.declare_uniform(pixelflow_ir::Uniform::new(0.0).decl());
            let b = a.push_buffer(buf);
            let u_node = a.push_uniform(u);
            let c = a.push_var(t.col.var());
            let l = a.push_var(t.lane.var());
            let base = a.push_binary(OpKind::Add, u_node, c);
            let idx = a.push_binary(OpKind::Add, base, l);
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 6. Clamped 2D `Gather` that clamps/wraps at row end (`col + lane + 2` on width 8).
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 8,
                height: 4,
            });
            let b = a.push_buffer(buf);
            let r = a.push_var(t.row.var());
            let c = a.push_var(t.col.var());
            let l = a.push_var(t.lane.var());
            let two = a.push_const(2.0);
            let shifted = a.push_binary(OpKind::Add, c, two);
            let x = a.push_binary(OpKind::Add, shifted, l);
            let g = a.push_ternary(OpKind::Gather, b, x, r);
            let root = pixelflow_ir::passes::expand_gather(&mut a, g);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 7. Non-unit stride (`2 * lane` and `base - lane`).
        for negative in [false, true] {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 32,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let l = a.push_var(t.lane.var());
            let idx = if negative {
                let ten = a.push_const(10.0);
                a.push_binary(OpKind::Sub, ten, l)
            } else {
                let two = a.push_const(2.0);
                a.push_binary(OpKind::Mul, two, l)
            };
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 8. Non-dyadic fractional offset (`0.99999994 + lane` rounds up at lane 1!).
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let near_one = a.push_const(1.0_f32.next_down());
            let l = a.push_var(t.lane.var());
            let idx = a.push_binary(OpKind::Add, near_one, l);
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 9. Exact `f32` integer precision limit (`2^24 + lane` loses +1 at lane 1).
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 20_000_000,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let big = a.push_const((1u32 << 24) as f32);
            let l = a.push_var(t.lane.var());
            let idx = a.push_binary(OpKind::Add, big, l);
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 10. Lane-uniform index still becomes `Broadcast`, never `LoadContiguous`.
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let r = a.push_var(t.row.var());
            let root = a.push_binary(OpKind::RawGather, b, r);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&t)),
                ScheduledOp::Broadcast(..)
            ));
        }

        // 11. Zero-extent traversals must not underflow and must stay `Gather`.
        for extent in [[0, 4], [8, 0]] {
            let zero_t = Traversal { extent, ..t };
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 4,
            });
            let b = a.push_buffer(buf);
            let r = a.push_var(zero_t.row.var());
            let c = a.push_var(zero_t.col.var());
            let l = a.push_var(zero_t.lane.var());
            let rc = a.push_binary(OpKind::Add, r, c);
            let idx = a.push_binary(OpKind::Add, rc, l);
            let root = a.push_binary(OpKind::RawGather, b, idx);
            assert!(matches!(
                lowered_read_op(&a, root, Some(&zero_t)),
                ScheduledOp::Gather(..)
            ));
        }

        // 12. Subtraction / NegMulAdd whose result could be negative must never
        //     underflow `IntRange::sub` and must fall back to `Gather`.
        {
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            let b = a.push_buffer(buf);
            let zero = a.push_const(0.0);
            let five = a.push_const(5.0);
            let two = a.push_const(2.0);
            let three = a.push_const(3.0);
            let one = a.push_const(1.0);
            let neg_sub = a.push_binary(OpKind::Sub, zero, five);
            let neg_fma = a.push_ternary(OpKind::NegMulAdd, two, three, one);
            let l = a.push_var(t.lane.var());
            for neg in [neg_sub, neg_fma] {
                let idx = a.push_binary(OpKind::Add, neg, l);
                let root = a.push_binary(OpKind::RawGather, b, idx);
                assert!(matches!(
                    lowered_read_op(&a, root, Some(&t)),
                    ScheduledOp::Gather(..)
                ));
            }
        }
    }

    /// Going through the full `schedule_for_batches` (`Front -> Collapse(bind)
    /// -> Back(expand_gather) -> Lower -> Nest -> Own -> Layout`) pipeline on a
    /// real `OpKind::Gather(buf, X, Y)` emits `ScheduledOp::LoadContiguous`
    /// when a grid-bound origin proves `[x0, y0]` exact and in-bounds (`[0, 0]`
    /// and pixel-center `[0.5, 0.5]`), and stays `ScheduledOp::Gather` for
    /// unrestricted origins (`None`), clamping right-edge origins, negative or
    /// fractional origins, and ragged remainder buffers.
    #[test]
    fn grid_origin_reaches_load_contiguous_through_full_schedule_pipeline() {
        use crate::pass::Pass;
        use crate::program::half::Grid;
        use crate::schedule::schedule_for_batches;
        use pixelflow_ir::LatticeShape;
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        use pixelflow_ir::kind::OpSet;

        let has_load_contiguous =
            |shape: [u32; 2], buf_dims: [u32; 2], origin: Option<[f32; 2]>| {
                let mut a = ExprArena::new();
                let buf = a.declare_buffer(BufferDecl {
                    id: BufferIdentity::mint(),
                    width: buf_dims[0],
                    height: buf_dims[1],
                });
                let x = a.push_var(0);
                let y = a.push_var(1);
                let root = a.push_gather(buf, x, y);
                let scoped = schedule_for_batches(
                    Grid {
                        shape: LatticeShape::new(shape),
                        origin,
                    },
                    4,
                    OpSet::EMPTY,
                    crate::platform_search_model(),
                )
                .run(a.term(root))
                .expect("schedule gather");
                let in_body = scoped
                    .body
                    .schedule
                    .iter()
                    .any(|d| matches!(d.op, ScheduledOp::LoadContiguous(..)));
                let in_folds = scoped.folds.iter().any(|f| {
                    f.schedule
                        .iter()
                        .any(|d| matches!(d.op, ScheduledOp::LoadContiguous(..)))
                });
                in_body || in_folds
            };

        // Positive: integer and pixel-center grid origins covering in-bounds rows.
        assert!(has_load_contiguous([16, 4], [16, 4], Some([0.0, 0.0])));
        assert!(has_load_contiguous([16, 4], [16, 4], Some([0.5, 0.5])));
        assert!(has_load_contiguous([16, 4], [24, 6], Some([4.5, 1.5])));

        // Negative: unrestricted origin, right-edge clamping, negative/fractional
        // origin, and ragged remainder buffer without padding.
        assert!(!has_load_contiguous([16, 4], [16, 4], None));
        assert!(!has_load_contiguous([16, 4], [16, 4], Some([1.0, 0.0])));
        assert!(!has_load_contiguous([16, 4], [16, 4], Some([-0.5, 0.0])));
        assert!(!has_load_contiguous([16, 4], [16, 4], Some([0.25, 0.0])));
        assert!(!has_load_contiguous([19, 4], [19, 4], Some([0.0, 0.0])));
    }
}
