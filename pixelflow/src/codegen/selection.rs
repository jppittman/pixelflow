//! Structured instruction selection shared by physical and virtual machines.
//! The schedule owns nesting, guards and loop bounds. Targets represent
//! values, forward edges and loop-carried state in their own instruction set.
use crate::codegen::error::CompileError;
use crate::codegen::pass::Pass;
use crate::codegen::program::{
    BinaryOp, BinaryTranscendental, CompareOp, Def, Flow, Guard, IfArm, Item, LanePair, LoadStart,
    Looping, ScheduledOp, Scope, ScopedSchedule, UnaryTranscendental, UseKind, ValueId,
};
use crate::codegen::program::{ShiftOp, UnaryOp};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::ir::fold::{Binder, Bound, FoldHeader};
use crate::ir::kind::OpSet;
use crate::ir::lit::Lit;

/// The step beside a value bound: `FoldHeader::new` admits no other there.
const UNIT_STRIDE: u64 = 1;

/// An operation producing one lane value, with its operands already lanes.
/// Its ops are the closed set a program carries, so a backend's `match` over
/// one is exhaustive. A `Compare`'s result and `BitAnd`/`BitOr`'s operands
/// are masks: which file they live in is the backend's choice.
pub(crate) enum LaneOp<L, P> {
    Const(Lit),
    /// `[0, 1, …, L−1]`.
    Lanes,
    Unary(UnaryOp, L),
    /// Native unary transcendental preserved for GPU SFU dialects.
    UnaryTranscendental(UnaryTranscendental, L),
    Binary(BinaryOp, L, L),
    /// Native binary transcendental preserved for GPU SFU dialects.
    BinaryTranscendental(BinaryTranscendental, L, L),
    Compare(CompareOp, L, L),
    /// Multiply and add: `a * b + c`, one rounding. SIMD128 has no deterministic fused instruction.
    MulAdd(L, L, L),
    /// Negative multiply and add: `c - a * b`, one rounding.
    NegMulAdd(L, L, L),
    /// Bitwise `a & !b`, preserving mask representation when both operands are masks.
    BitAndNot(L, L),
    /// Bitwise `a | !b`, preserving mask representation when both operands are masks.
    BitOrNot(L, L),
    /// The `If`'s select: the mask picks each lane from the two arms, after
    /// both arms' guards have run.
    Blend {
        cond: L,
        if_true: L,
        if_false: L,
    },
    Shift(ShiftOp, L, u8),
    /// `base[index]`, one element per lane.
    Gather {
        base: P,
        index: L,
    },
    /// 2D clamped read of `base` at `(x, y)` for targets with `MemoryReads::Keep2D`.
    Gather2D {
        base: P,
        x: L,
        y: L,
    },
    /// `base[index]` for lane 0's index, in every lane.
    Broadcast {
        base: P,
        index: L,
    },
    /// Contiguous vector load `[base[i0], ..., base[i0 + L - 1]]` where `i0`
    /// is lane 0's truncated index, proven in bounds for all `L` lanes.
    LoadContiguous {
        base: P,
        index: L,
    },
    /// The four words from `base[index]`, lane 0's index, in every 128-bit
    /// lane: a lookup table's row. Only a target whose `NATIVE` holds
    /// `Lookup` is handed one.
    TableRow {
        base: P,
        index: L,
    },
    /// Select bytes of a register. Ordinary lookup indices are below 16.
    /// A target projection may use the high bit to select a zero byte.
    Shuffle {
        table: L,
        x: L,
    },
    /// The bits set in each lane. Only a target whose `NATIVE` holds
    /// `Popcount` is handed one.
    Popcount(L),
    /// The unsigned sum of two lanes, or `2^32 - 1` where that is smaller. Only
    /// a target whose `NATIVE` holds `UAddSat` is handed one.
    SaturatingAdd(L, L),
    /// A 4-byte dot product accumulated into `acc`. Only a target whose
    /// `NATIVE` holds the matching `OpKind` (`IDot`/`UDot`/`UIDot`) is handed one.
    Dot(crate::codegen::program::DotKind, L, L, L),
    /// The matrix `(m0, m1)`, columns, in the layout this target's product
    /// reads, for two lanes of each four. This and the two products after it
    /// are for a target whose native ops hold `BitMatXor`.
    MatrixRows {
        pair: LanePair,
        m0: L,
        m1: L,
    },
    /// `x` by the one matrix every lane of `rows` holds.
    MatrixProduct {
        rows: L,
        x: L,
    },
    /// `x` by each lane's own matrix.
    LanewiseMatrixProduct {
        low: L,
        high: L,
        x: L,
    },
    /// Four columns of a matrix, a word every lane holds, in the layout this
    /// target's nibble product reads.
    NibbleColumns(crate::codegen::program::NibbleJoin, L),
    /// `x` by the one matrix whose columns are `low` and `high`, joined by the same operation.
    NibbleProduct {
        join: crate::codegen::program::NibbleJoin,
        low: L,
        high: L,
        x: L,
    },
    Uniform {
        base: P,
        element: u64,
    },
}
impl<L: Copy, P: Copy> LaneOp<L, P> {
    /// Rebind the operands without changing the operation or immediates.
    pub(crate) fn map<C, V, A>(
        &self,
        ctx: &mut C,
        lane: impl Fn(&mut C, L) -> V,
        ptr: impl Fn(&mut C, P) -> A,
    ) -> LaneOp<V, A> {
        use LaneOp::*;
        match *self {
            Const(a) => Const(a),
            Lanes => Lanes,
            Unary(a, b) => Unary(a, lane(ctx, b)),
            UnaryTranscendental(a, b) => UnaryTranscendental(a, lane(ctx, b)),
            Binary(a, b, c) => Binary(a, lane(ctx, b), lane(ctx, c)),
            BinaryTranscendental(a, b, c) => BinaryTranscendental(a, lane(ctx, b), lane(ctx, c)),
            Compare(a, b, c) => Compare(a, lane(ctx, b), lane(ctx, c)),
            MulAdd(a, b, c) => MulAdd(lane(ctx, a), lane(ctx, b), lane(ctx, c)),
            NegMulAdd(a, b, c) => NegMulAdd(lane(ctx, a), lane(ctx, b), lane(ctx, c)),
            BitAndNot(a, b) => BitAndNot(lane(ctx, a), lane(ctx, b)),
            BitOrNot(a, b) => BitOrNot(lane(ctx, a), lane(ctx, b)),
            Blend {
                cond,
                if_true,
                if_false,
            } => Blend {
                cond: lane(ctx, cond),
                if_true: lane(ctx, if_true),
                if_false: lane(ctx, if_false),
            },
            Shift(a, b, c) => Shift(a, lane(ctx, b), c),
            Gather { base, index } => Gather {
                base: ptr(ctx, base),
                index: lane(ctx, index),
            },
            Gather2D { base, x, y } => Gather2D {
                base: ptr(ctx, base),
                x: lane(ctx, x),
                y: lane(ctx, y),
            },
            Broadcast { base, index } => Broadcast {
                base: ptr(ctx, base),
                index: lane(ctx, index),
            },
            LoadContiguous { base, index } => LoadContiguous {
                base: ptr(ctx, base),
                index: lane(ctx, index),
            },
            TableRow { base, index } => TableRow {
                base: ptr(ctx, base),
                index: lane(ctx, index),
            },
            Shuffle { table, x } => Shuffle {
                table: lane(ctx, table),
                x: lane(ctx, x),
            },
            Popcount(a) => Popcount(lane(ctx, a)),
            SaturatingAdd(a, b) => SaturatingAdd(lane(ctx, a), lane(ctx, b)),
            Dot(a, b, c, d) => Dot(a, lane(ctx, b), lane(ctx, c), lane(ctx, d)),
            MatrixRows { pair, m0, m1 } => MatrixRows {
                pair,
                m0: lane(ctx, m0),
                m1: lane(ctx, m1),
            },
            MatrixProduct { rows, x } => MatrixProduct {
                rows: lane(ctx, rows),
                x: lane(ctx, x),
            },
            LanewiseMatrixProduct { low, high, x } => LanewiseMatrixProduct {
                low: lane(ctx, low),
                high: lane(ctx, high),
                x: lane(ctx, x),
            },
            NibbleColumns(a, b) => NibbleColumns(a, lane(ctx, b)),
            NibbleProduct { join, low, high, x } => NibbleProduct {
                join,
                low: lane(ctx, low),
                high: lane(ctx, high),
                x: lane(ctx, x),
            },
            Uniform { base, element } => Uniform {
                base: ptr(ctx, base),
                element,
            },
        }
    }
}

/// An optional word op handed to a target with no instruction for it.
/// `passes::legalize_back` writes every such node in word arithmetic for a
/// target whose `NATIVE` lacks it, and `Selector::combine` does for a fold's
/// step, so this is a bypassed pipeline, not a kernel to refuse.
#[cold]
#[inline(never)]
pub(crate) fn not_native(op: &str) -> ! {
    panic!(
        "{op} reached a target with no instruction for it: `passes::legalize_back` \
         writes it in word arithmetic there, so the pipeline was bypassed"
    )
}

pub(crate) struct LoopScope {
    pub fold: usize,
    pub parent: Scope,
    pub count: Count,
}

/// The loop handle and loop-carried state opened at a loop header.
pub(crate) struct LoopHeader<H, C, S> {
    pub head: H,
    pub counter: C,
    pub state: S,
}

pub(crate) type ColumnsLoop<S> =
    LoopHeader<<S as Selection>::Loop, <S as Selection>::Index, <S as Selection>::Pointer>;
pub(crate) type CountedLoop<S> =
    LoopHeader<<S as Selection>::Loop, <S as Selection>::Index, Vec<<S as Selection>::Lane>>;
pub(crate) type FoldLoop<S> =
    LoopHeader<<S as Selection>::Loop, <S as Selection>::Lane, Vec<<S as Selection>::Lane>>;

/// How many times a loop's body runs, as far as the program says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Every bound is a literal.
    Exact(u64),
    /// A bound is a value: the fold as extraction saw it, for a target that
    /// needs a number to ask the model for one.
    Unknown(FoldHeader),
}

/// Structured target operations. The selector owns control flow and
/// value dependencies. Targets choose the representation of each value,
/// how to encode a guarded block and how to carry state around a loop.
pub(crate) trait Selection: Sized {
    type Output;
    type Lane: Copy;
    type Index: Copy;
    type Pointer: Copy;
    type Arm;
    type Loop;
    /// Only a target supporting grouped stores can interleave independent batches.
    fn column_batches(&self, _batches: u32, _definitions: usize, _arms: usize) -> u32 {
        1
    }
    /// The optional word ops (`Lookup`, `Popcount`, `UAddSat`, the bit matrix
    /// products) every machine this target names has an instruction for.
    /// [`Selection::lane`] is never handed one outside it, but for what a CPU's
    /// optional features add (`emit::native_ops`).
    const NATIVE: OpSet;
    /// Target cost vector used to price guard overhead against guarded work.
    fn cost_vector(&self) -> &crate::ir::PlatformCostVector;
    fn index(&mut self, value: u32) -> Self::Index;
    fn coordinate(&mut self, index: Self::Index) -> Self::Lane;
    fn advance(&mut self, index: Self::Index, stride: u32) -> Self::Index;
    fn context(&mut self, slot: u32) -> Result<Self::Pointer, CompileError>;
    fn table(&mut self, slot: u16) -> Result<Self::Pointer, CompileError>;
    /// Extra loop-carried vector on a scheduled sweep. Only needed by
    /// selectors that advertise mixed-width induction.
    fn carry_lane(&mut self, _lane: Self::Lane) {
        panic!("selector has no vector induction")
    }
    fn take_lane(&mut self) -> Self::Lane {
        panic!("selector has no vector induction")
    }
    fn byte_indices(
        &mut self,
        _bytes: crate::codegen::packed::register_map::Mask,
    ) -> Result<Self::Lane, CompileError> {
        panic!("selector cannot materialize byte indices")
    }
    fn half(
        &mut self,
        _op: crate::codegen::program::half::Op,
        _x: Self::Lane,
        _y: Self::Lane,
    ) -> Result<Self::Lane, CompileError> {
        panic!("narrow schedule reached an unsupported selector")
    }
    fn lane(&mut self, op: LaneOp<Self::Lane, Self::Pointer>) -> Result<Self::Lane, CompileError>;
    /// Read a batch at an exact integer word index. A target using only
    /// sampled addresses can convert this restricted index losslessly.
    fn load_sweep(
        &mut self,
        base: Self::Pointer,
        counter: Self::Index,
    ) -> Result<Self::Lane, CompileError> {
        let index = self.coordinate(counter);
        self.lane(LaneOp::LoadContiguous { base, index })
    }
    /// Select a lane op with target-agnostic consumer information from the
    /// schedule. Backends that defer single-use definitions override this;
    /// others inherit [`Self::lane`].
    fn lane_with_use(
        &mut self,
        op: LaneOp<Self::Lane, Self::Pointer>,
        _use_kind: UseKind,
    ) -> Result<Self::Lane, CompileError> {
        self.lane(op)
    }
    fn call(
        &mut self,
        key: crate::ir::KernelKey,
        x: Self::Lane,
        y: Self::Lane,
    ) -> Result<Self::Lane, CompileError>;
    fn argument(&mut self, axis: u8) -> Self::Lane;
    fn constant_is_rematerializable(&self) -> bool;
    fn open_arm(
        &mut self,
        scope: Scope,
        cond: Self::Lane,
        arm: IfArm,
    ) -> Result<Self::Arm, CompileError>;
    fn close_arm(&mut self, past: Self::Arm);
    /// An index-only loop for an outer sweep or for a strided inner store.
    fn begin_sweep(
        &mut self,
        scope: LoopScope,
        index: Self::Index,
    ) -> Result<(Self::Loop, Self::Index), CompileError>;
    /// Address of one SIMD batch on a caller-supplied pitch.
    fn output(&mut self, row: Self::Index, col: Self::Index) -> Self::Pointer;
    /// Contiguous inner batches also carry the output cursor across trips.
    fn begin_columns(
        &mut self,
        scope: LoopScope,
        row: Self::Index,
        index: Self::Index,
    ) -> Result<ColumnsLoop<Self>, CompileError>;
    fn store(
        &mut self,
        pointer: Self::Pointer,
        values: &[Self::Lane],
        lanes: u32,
    ) -> Result<Self::Pointer, CompileError>;
    fn repeat(
        &mut self,
        head: Self::Loop,
        step: Self::Index,
        end: SweepEnd<Self::Index, Self::Lane>,
        cursor: Option<Self::Pointer>,
    ) -> Result<(), CompileError>;
    fn begin_counted(
        &mut self,
        scope: LoopScope,
        start: Self::Index,
        identities: &[Self::Lane],
    ) -> Result<CountedLoop<Self>, CompileError>;
    fn next_counted(
        &mut self,
        head: Self::Loop,
        remaining: core::ops::Range<Self::Index>,
        sums: &[Self::Lane],
    ) -> Result<(), CompileError>;
    fn fold_coordinate(&mut self, index: Self::Index) -> Result<Self::Lane, CompileError>;
    fn begin_fold(
        &mut self,
        scope: LoopScope,
        start: Self::Lane,
        identities: &[Self::Lane],
    ) -> Result<FoldLoop<Self>, CompileError>;
    fn next_fold(
        &mut self,
        head: Self::Loop,
        done: Self::Lane,
        step: Self::Lane,
        sums: &[Self::Lane],
    ) -> Result<(), CompileError>;
    fn finish(self, scheduled: Vec<u64>) -> Self::Output;
}

pub(crate) fn scope_ix(scope: Scope) -> usize {
    match scope {
        Scope::Body => 0,
        Scope::Fold(j) => j + 1,
    }
}

pub(crate) struct Select<B: Selection>(pub B);
impl<B: Selection> Pass for Select<B> {
    type Input = crate::codegen::schedule::Ready;
    type Output = B::Output;

    /// # Errors
    ///
    /// [`CompileError::BudgetExceeded`] when the backend refuses a constant.
    fn run(self, scoped: Self::Input) -> Result<B::Output, CompileError> {
        let mut streams = scoped
            .folds
            .iter()
            .filter_map(|f| f.analysis.narrow.as_ref()?.stream.as_ref());
        let stream = streams.next();
        assert!(
            streams.next().is_none(),
            "a plane can carry only one induction stream"
        );
        let mut selector = Selector {
            width_slot: scoped.width_slot(),
            stream,
            current: None,
            scoped: &scoped,
            splats: BTreeMap::new(),
            indices: BTreeMap::new(),
            b: self.0,
            frames: Vec::new(),
            binders: Vec::new(),
            row_tile: None,
            scheduled: alloc::vec![0; scoped.folds.len() + 1],
        };
        for plan in scoped
            .folds
            .iter()
            .filter_map(|f| f.analysis.narrow.as_ref())
        {
            for mask in plan.selectors() {
                if let alloc::collections::btree_map::Entry::Vacant(entry) =
                    selector.indices.entry(mask)
                {
                    entry.insert(selector.b.byte_indices(mask)?);
                    selector.scheduled[scope_ix(Scope::Body)] += 1;
                }
            }
            for k in plan.constants() {
                let c = selector.constant(Lit::Int(i32::from(k)))?;
                let s = selector
                    .b
                    .half(crate::codegen::program::half::Op::Broadcast, c, c)?;
                selector.scheduled[scope_ix(Scope::Body)] += 1;
                selector.splats.insert(k, s);
            }
        }
        selector.scope(Scope::Body, &[])?;
        assert!(
            selector.width_slot.is_none(),
            "scheduled prefix was not lowered"
        );
        Ok(selector.b.finish(selector.scheduled))
    }
}

type BoundValue<B> = Binding<<B as Selection>::Lane, <B as Selection>::Index>;

/// The loop nest as it is entered: one binding frame per open scope, and the
/// binders and loops the code being selected is inside.
pub(crate) enum SweepEnd<I, L> {
    Fixed(I),
    Reached(L),
}

struct Selector<'s, B: Selection> {
    width_slot: Option<u64>,
    stream: Option<&'s crate::codegen::program::half::Induction>,
    current: Option<B::Lane>,
    splats: BTreeMap<u16, B::Lane>,
    indices: BTreeMap<crate::codegen::packed::register_map::Mask, B::Lane>,
    scoped: &'s ScopedSchedule<Flow>,
    b: B,
    /// Values by name, one frame per open scope, innermost last. Sibling folds
    /// share the `ValueId`s of what they carve out, so each binds in a frame
    /// of its own and a lookup searches outward.
    frames: Vec<Frame<B>>,
    /// Innermost last. A coordinate read projects an index into a lane,
    /// while a store uses the exact index directly.
    binders: Vec<(Binder, BoundValue<B>)>,
    /// Active outer row-tile indices and row-level frames when tiling along Y.
    row_tile: Option<RowTile<B>>,
    /// Scheduled ops selected, per scope.
    scheduled: Vec<u64>,
}

#[derive(Clone, Copy)]
enum Binding<L, I> {
    Index(I),
    /// Exact through the final trip. A sweep index has no such guarantee.
    FoldIndex(I),
    Sample(L),
}

impl<L, I> Binding<L, I> {
    fn index(self) -> I {
        let Self::Index(index) = self else {
            unreachable!("a sweep address must use a traversal index")
        };
        index
    }
}

/// A surviving `Reduce` as selection meets it: one field per field of
/// [`ScheduledOp::Reduce`].
#[derive(Clone, Copy)]
struct Looped {
    looping: Looping,
    lo: Bound<ValueId>,
    hi: Bound<ValueId>,
    body: ValueId,
}

/// Independent vectors computed by one column loop iteration.
struct ColumnGroup<I> {
    binder: Binder,
    index: I,
    stride: u32,
    factor: u32,
}

/// What one scope has defined. An operand knows by position which class it
/// reads (a `Uniform`'s base is an address, everything else is a lane), so a
/// value is looked up in the table of its class and the class check is that
/// lookup.
struct Frame<B: Selection> {
    lanes: BTreeMap<ValueId, B::Lane>,
    pointers: BTreeMap<ValueId, B::Pointer>,
}

impl<B: Selection> Clone for Frame<B> {
    fn clone(&self) -> Self {
        Self {
            lanes: self.lanes.clone(),
            pointers: self.pointers.clone(),
        }
    }
}

impl<B: Selection> Frame<B> {
    fn new() -> Self {
        Self {
            lanes: BTreeMap::new(),
            pointers: BTreeMap::new(),
        }
    }
}

/// Active outer row-tile indices and row-level frames when tiling along Y.
struct RowTile<B: Selection> {
    binder: Binder,
    rows: Vec<(B::Index, Frame<B>)>,
}

/// One point in the active N-D tile of enclosing sweeps.
struct TilePoint<B: Selection> {
    coords: Vec<(Binder, B::Index)>,
    accs: Vec<(Binder, B::Lane)>,
    point: Vec<u32>,
    frame: Frame<B>,
}

impl<B: Selection> Selector<'_, B> {
    /// Select `scope`'s schedule and return the lane of every root in `roots`
    /// (zero for an effect-only scope, one for a single-output loop, or many
    /// for a fused reduction). A fold's root may be a value an enclosing scope
    /// computed, which its schedule does not hold.
    fn scope(&mut self, scope: Scope, roots: &[ValueId]) -> Result<Vec<B::Lane>, CompileError> {
        let scoped = self.scoped;
        let (schedule, flow) = match scope {
            Scope::Body => (&scoped.body.schedule, &scoped.body.analysis),
            Scope::Fold(j) => (&scoped.folds[j].schedule, &scoped.folds[j].analysis),
        };
        self.frames.push(Frame::new());
        self.items(scope, schedule, flow, &flow.items)?;
        let results = roots.iter().map(|&root| self.lookup(root)).collect();
        self.frames.pop();
        Ok(results)
    }

    fn guard(
        &mut self,
        guard: &Guard,
        component: Option<&Frame<B>>,
    ) -> Result<(B::Lane, IfArm), CompileError> {
        let lookup = |selector: &Self, id| {
            component
                .and_then(|f| f.lanes.get(&id).copied())
                .unwrap_or_else(|| selector.lookup(id))
        };
        let paths = match guard {
            Guard::Edge(mask, arm) => return Ok((lookup(self, *mask), *arm)),
            Guard::Any(paths) => paths,
        };
        let mut masks = [None, None];
        for (&id, &arm) in paths.iter() {
            let entry = &mut masks[usize::from(arm == IfArm::False)];
            let value = lookup(self, id);
            let op = if arm == IfArm::True {
                BinaryOp::BitOr
            } else {
                BinaryOp::BitAnd
            };
            *entry = Some(match *entry {
                None => value,
                Some(previous) => self.lane(LaneOp::Binary(op, previous, value))?,
            });
        }
        // A | !B is true outside B, and A inside it.
        Ok(match masks {
            [Some(a), None] => (a, IfArm::True),
            [None, Some(b)] => (b, IfArm::False),
            [Some(a), Some(b)] => (self.lane(LaneOp::BitOrNot(a, b))?, IfArm::True),
            [None, None] => unreachable!("empty demand union"),
        })
    }

    fn items(
        &mut self,
        scope: Scope,
        schedule: &[Def],
        flow: &Flow,
        items: &[Item],
    ) -> Result<(), CompileError> {
        // The blocks being walked, innermost last, each arm with the block
        // that follows it. One explicit stack: arms nest as deep as a program
        // likes, and a call stack does not.
        let mut open = alloc::vec![(items.iter(), None)];
        while let Some((items, _)) = open.last_mut() {
            let Some(&item) = items.next() else {
                let (_, past) = open.pop().expect("a block is open");
                if let Some(past) = past {
                    self.b.close_arm(past);
                }
                continue;
            };
            match item {
                Item::Def(at) => self.definition(scope, &schedule[at], flow.use_kind(at))?,
                Item::Arm(arm) => {
                    let arm = &flow.arms[arm];
                    if !arm.needs_guard(schedule, self.b.cost_vector()) {
                        open.push((arm.items.iter(), None));
                        continue;
                    }
                    let (cond, polarity) = self.guard(&arm.guard, None)?;
                    let past = self.b.open_arm(scope, cond, polarity)?;
                    open.push((arm.items.iter(), Some(past)));
                }
            }
        }
        Ok(())
    }

    fn columns(
        &mut self,
        j: usize,
        body: ValueId,
        group: ColumnGroup<B::Index>,
    ) -> Result<Vec<B::Lane>, CompileError> {
        let scope = Scope::Fold(j);
        let fold = &self.scoped.folds[j];
        let flow = &fold.analysis;
        let ColumnGroup {
            binder,
            index,
            stride,
            factor,
        } = group;
        let col_indices: Vec<_> = (0..factor)
            .map(|i| {
                if i == 0 || self.stream.is_some_and(|s| !s.needs_batch_index) {
                    index
                } else {
                    let offset = self
                        .scoped
                        .product
                        .as_ref()
                        .map_or(i, |p| p.offsets()[i as usize]);
                    self.b.advance(index, offset * stride)
                }
            })
            .collect();
        if self.scoped.product.is_some() {
            let mut tile = if let Some(row_tile) = self.row_tile.take() {
                let mut pts = Vec::with_capacity(row_tile.rows.len() * col_indices.len());
                for (dy, (row_idx, row_frame)) in row_tile.rows.iter().enumerate() {
                    for (dx, &col_idx) in col_indices.iter().enumerate() {
                        pts.push(TilePoint {
                            coords: alloc::vec![(row_tile.binder, *row_idx), (binder, col_idx)],
                            accs: Vec::new(),
                            point: alloc::vec![dy as u32, dx as u32],
                            frame: row_frame.clone(),
                        });
                    }
                }
                self.row_tile = Some(row_tile);
                pts
            } else {
                col_indices
                    .iter()
                    .enumerate()
                    .map(|(dx, &col_idx)| TilePoint {
                        coords: alloc::vec![(binder, col_idx)],
                        accs: Vec::new(),
                        point: alloc::vec![dx as u32],
                        frame: Frame::new(),
                    })
                    .collect()
            };
            // A product tile evaluates shared operands and accumulator updates
            // sequentially per k-step; its tile points live as loop carries,
            // not `7 * tile.len()` simultaneous scratch temporaries.
            self.tile_body(j, &mut tile)?;
            return Ok(tile.into_iter().map(|pt| pt.frame.lanes[&body]).collect());
        }
        let mut batches: Vec<_> = col_indices
            .into_iter()
            .map(|column| (column, Frame::new()))
            .collect();
        // Traverse the schedule once. Each item has one independent binding
        // frame per vector. A guarded arm stays intact under its own mask.
        {
            use crate::codegen::program::half::{Action, Input, Op};
            let mut narrow = BTreeMap::new();
            for item in &flow.items {
                let step = flow.narrow.as_ref().and_then(|plan| {
                    let Item::Def(at) = *item else {
                        panic!("guard in mixed-width region")
                    };
                    let v = fold.schedule[at].value;
                    plan.actions.get(&v).map(|&act| (plan, v, act))
                });
                if matches!(step, None | Some((_, _, Action::Enter))) {
                    for (column, frame) in &mut batches {
                        self.binders.push((binder, Binding::Index(*column)));
                        self.frames.push(core::mem::replace(frame, Frame::new()));
                        match *item {
                            Item::Def(at) => {
                                self.definition(scope, &fold.schedule[at], flow.use_kind(at))?
                            }
                            Item::Arm(_) => self.items(
                                scope,
                                &fold.schedule,
                                flow,
                                core::slice::from_ref(item),
                            )?,
                        }
                        *frame = self.frames.pop().expect("batch frame");
                        self.binders.pop();
                    }
                }
                if let Some((plan, v, act)) = step {
                    assert_eq!(batches.len(), 2);
                    let arg = |input: Input| match input {
                        Input::Value(id) => narrow[&id],
                        Input::Constant(k) => self.splats[&k],
                    };
                    let (op, x, y) = match act {
                        Action::Induction => (
                            Op::Min,
                            self.current.expect("missing induction parameter"),
                            self.splats[&plan.stream.as_ref().expect("induction plan").limit],
                        ),
                        Action::Fused => continue,
                        Action::Enter => (
                            plan.route.enter,
                            batches[0].1.lanes[&v],
                            batches[1].1.lanes[&v],
                        ),
                        Action::Scaled(input, n) => {
                            for (_, frame) in &mut batches {
                                let x = frame
                                    .lanes
                                    .get(&input)
                                    .copied()
                                    .unwrap_or_else(|| self.lookup(input));
                                let word = self.b.half(Op::Quantize(n), x, x)?;
                                self.scheduled[scope_ix(scope)] += 1;
                                assert!(frame.lanes.insert(v, word).is_none());
                            }
                            (
                                plan.route.enter,
                                batches[0].1.lanes[&v],
                                batches[1].1.lanes[&v],
                            )
                        }
                        Action::Compute(op, x, y) => (op, arg(x), arg(y)),
                    };
                    let value = self.narrow(op, x, y)?;
                    self.scheduled[scope_ix(scope)] += op.instructions();
                    assert!(narrow.insert(v, value).is_none());
                    if plan.exports.contains(&v) {
                        for ((_, frame), exit) in batches.iter_mut().zip(plan.route.exit) {
                            let high = if plan.route.with_constant {
                                self.splats[&plan.fill[&v]]
                            } else {
                                value
                            };
                            let expanded = self.narrow(exit, value, high)?;
                            self.scheduled[scope_ix(scope)] += exit.instructions();
                            assert!(frame.lanes.insert(v, expanded).is_none());
                        }
                    }
                }
            }
        }
        Ok(batches
            .into_iter()
            .map(|(_, frame)| frame.lanes[&body])
            .collect())
    }

    // A single induction variable drives all components of the active N-D tile.
    // Every definition is memoized by its coordinate projection onto the axes
    // it actually varies with, so X-invariant values share across columns and
    // Y-invariant values share across rows automatically.
    fn tile_body(&mut self, j: usize, tile: &mut [TilePoint<B>]) -> Result<(), CompileError> {
        let scope = Scope::Fold(j);
        let fold = &self.scoped.folds[j];
        let mut open = alloc::vec![(fold.analysis.items.iter(), None, Vec::new())];
        while let Some((items, _, parents)) = open.last_mut() {
            let Some(&item) = items.next() else {
                let (_, past, _) = open.pop().expect("open block");
                if let Some(past) = past {
                    self.b.close_arm(past);
                }
                continue;
            };
            match item {
                Item::Arm(k) => {
                    let arm = &fold.analysis.arms[k];
                    if !arm.needs_guard(&fold.schedule, self.b.cost_vector()) {
                        let inherited = parents.clone();
                        open.push((arm.items.iter(), None, inherited));
                        continue;
                    }
                    // Intersect each component's path before joining them.
                    // Different tile points may satisfy disjoint parts of a path.
                    let mut active = Vec::with_capacity(tile.len());
                    let mut mask = None;
                    for (i, pt) in tile.iter().enumerate() {
                        let (cond, polarity) = self.guard(&arm.guard, Some(&pt.frame))?;
                        let next = match (polarity, parents.get(i).copied()) {
                            (IfArm::True, None) => cond,
                            (IfArm::True, Some(parent)) => {
                                self.binary(BinaryOp::BitAnd, parent, cond)?
                            }
                            (IfArm::False, Some(parent)) => {
                                self.lane(LaneOp::BitAndNot(parent, cond))?
                            }
                            (IfArm::False, None) => {
                                let ones = self.constant(Lit::Mask(true))?;
                                self.lane(LaneOp::BitAndNot(ones, cond))?
                            }
                        };
                        active.push(next);
                        mask = Some(match mask {
                            None => next,
                            Some(prev) => self.binary(BinaryOp::BitOr, prev, next)?,
                        });
                    }
                    let past =
                        self.b
                            .open_arm(scope, mask.expect("nonempty product"), IfArm::True)?;
                    open.push((arm.items.iter(), Some(past), active));
                }
                Item::Def(at) => {
                    let d = &fold.schedule[at];
                    if let ScheduledOp::Reduce {
                        looping: Looping::Fold(source, init),
                        lo,
                        hi,
                        body,
                    } = d.op
                    {
                        let child = self
                            .scoped
                            .folds
                            .iter()
                            .position(|f| f.parent == scope && f.contains(d.value))
                            .expect("reduction body");
                        let range = Looping::Fold(source, init)
                            .range(lo, hi)
                            .expect("static domain");
                        self.scheduled[scope_ix(scope)] += 1;
                        let inits: Vec<B::Lane> = tile
                            .iter()
                            .map(|pt| {
                                pt.frame
                                    .lanes
                                    .get(&init)
                                    .copied()
                                    .unwrap_or_else(|| self.lookup(init))
                            })
                            .collect();
                        let (head, sample, acc) = if self.scoped.folds[child].analysis.index_counter
                        {
                            assert_eq!(range.stride, UNIT_STRIDE, "nonunit index reduction");
                            let start = u32::try_from(lo.lit().expect("literal start"))
                                .expect("exact fold");
                            let index = self.b.index(start);
                            let LoopHeader {
                                head,
                                counter: i,
                                state: acc,
                            } = self.b.begin_counted(
                                LoopScope {
                                    fold: child,
                                    parent: scope,
                                    count: Count::Exact(range.trips),
                                },
                                index,
                                &inits,
                            )?;
                            (head, Binding::FoldIndex(i), acc)
                        } else {
                            let start =
                                self.constant(Lit::Real(lo.lit().expect("literal start") as f32))?;
                            let LoopHeader {
                                head,
                                counter: lane,
                                state: acc,
                            } = self.b.begin_fold(
                                LoopScope {
                                    fold: child,
                                    parent: scope,
                                    count: Count::Exact(range.trips),
                                },
                                start,
                                &inits,
                            )?;
                            (head, Binding::Sample(lane), acc)
                        };
                        self.binders.push((source.binder(), sample));
                        for (a, pt) in acc.into_iter().zip(tile.iter_mut()) {
                            pt.accs.push((source.acc(), a));
                        }
                        self.tile_body(child, tile)?;
                        for pt in tile.iter_mut() {
                            pt.accs.pop();
                        }
                        self.binders.pop();
                        let mut sums = Vec::with_capacity(tile.len());
                        for pt in tile.iter_mut() {
                            let sum = pt.frame.lanes[&body];
                            assert!(pt.frame.lanes.insert(d.value, sum).is_none());
                            sums.push(sum);
                        }
                        match sample {
                            Binding::FoldIndex(i) => {
                                let step = self.b.advance(i, 1);
                                let end = self.b.index(
                                    u32::try_from(hi.lit().expect("literal end"))
                                        .expect("exact fold"),
                                );
                                self.b.next_counted(head, step..end, &sums)?;
                            }
                            Binding::Sample(lane) => {
                                let stride = self.constant(Lit::Real(range.stride as f32))?;
                                let step = self.binary(BinaryOp::Add, lane, stride)?;
                                let end = self
                                    .constant(Lit::Real(hi.lit().expect("literal end") as f32))?;
                                let done = self.lane(LaneOp::Compare(CompareOp::Ge, step, end))?;
                                self.b.next_fold(head, done, step, &sums)?;
                            }
                            Binding::Index(_) => unreachable!("sweep in a reduction"),
                        }
                        continue;
                    }
                    let depends_on_tile_acc = tile.first().is_some_and(|pt| {
                        pt.accs.iter().any(|(b, _)| d.variance.depends_on(b.var()))
                    });
                    let shareable = !depends_on_tile_acc
                        && !matches!(d.op, ScheduledOp::Seq(..) | ScheduledOp::Write { .. });
                    let key_of = |pt: &TilePoint<B>| -> Vec<u32> {
                        pt.coords
                            .iter()
                            .zip(&pt.point)
                            .filter(|((b, _), _)| d.variance.depends_on(b.var()))
                            .map(|(_, &idx)| idx)
                            .collect()
                    };
                    let shared = shareable
                        && tile.len() > 1
                        && tile
                            .first()
                            .is_some_and(|pt| key_of(pt).len() < pt.coords.len());
                    let use_kind = if shared {
                        UseKind::Shared
                    } else {
                        fold.analysis.use_kind(at)
                    };
                    let mut lane_memo: BTreeMap<Vec<u32>, B::Lane> = BTreeMap::new();
                    let mut ptr_memo: BTreeMap<Vec<u32>, B::Pointer> = BTreeMap::new();
                    for pt in tile.iter_mut() {
                        if shareable {
                            let key = key_of(pt);
                            if let Some(&lane) = lane_memo.get(&key) {
                                assert!(pt.frame.lanes.insert(d.value, lane).is_none());
                                continue;
                            }
                            if let Some(&ptr) = ptr_memo.get(&key) {
                                assert!(pt.frame.pointers.insert(d.value, ptr).is_none());
                                continue;
                            }
                        }
                        for &(b, idx) in &pt.coords {
                            self.binders.push((b, Binding::Index(idx)));
                        }
                        for &(b, lane) in &pt.accs {
                            self.binders.push((b, Binding::Sample(lane)));
                        }
                        self.frames
                            .push(core::mem::replace(&mut pt.frame, Frame::new()));
                        self.definition(scope, d, use_kind)?;
                        pt.frame = self.frames.pop().expect("tile frame");
                        self.binders
                            .truncate(self.binders.len() - pt.coords.len() - pt.accs.len());
                        if shareable {
                            let key = key_of(pt);
                            if let Some(&lane) = pt.frame.lanes.get(&d.value) {
                                lane_memo.insert(key, lane);
                            } else if let Some(&ptr) = pt.frame.pointers.get(&d.value) {
                                ptr_memo.insert(key, ptr);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Select `def`, a def of `scope`'s schedule, and bind the value it
    /// defines.
    fn definition(
        &mut self,
        scope: Scope,
        def: &Def,
        use_kind: UseKind,
    ) -> Result<(), CompileError> {
        if self.stream.is_some_and(|s| s.skip.contains(&def.value)) {
            return Ok(());
        }
        let scoped = self.scoped;
        // A sequence and a binder's alias select nothing; a `Reduce`
        // counts once it is known to open a loop; a constant counts only
        // when its instruction is not one the allocator places at each
        // read, where it is counted as a remat.
        if !matches!(
            def.op,
            ScheduledOp::Const(_)
                | ScheduledOp::Seq(..)
                | ScheduledOp::Var(_)
                | ScheduledOp::Reduce { .. }
        ) {
            self.scheduled[scope_ix(scope)] += 1;
        }
        let value = match &def.op {
            ScheduledOp::Seq(..) => return Ok(()),
            // The column loop consumes this value and carries the advanced
            // output pointer on its back edge.
            ScheduledOp::Write { value, .. } => self.lookup(*value),
            &ScheduledOp::Reduce {
                looping,
                lo,
                hi,
                body,
            } => {
                let j = scoped
                    .folds
                    .iter()
                    .position(|f| f.parent == scope && f.contains(def.value))
                    .unwrap_or_else(|| panic!("{:?} opens no fold in its scope", def.value));
                if scoped.folds[j].reduce != def.value {
                    // Emitted as part of the fused loop opened by `reduce`,
                    // which must already have bound every member in this frame.
                    assert!(
                        self.frames
                            .last()
                            .is_some_and(|frame| frame.lanes.contains_key(&def.value)),
                        "non-anchor fused reduction {:?} visited before anchor {:?}",
                        def.value,
                        scoped.folds[j].reduce,
                    );
                    return Ok(());
                }
                self.scheduled[scope_ix(scope)] += 1;
                if let Some(results) = self.fold(
                    scope,
                    j,
                    Looped {
                        looping,
                        lo,
                        hi,
                        body,
                    },
                )? {
                    for (reduce_vid, lane) in scoped.folds[j].reduces().zip(results) {
                        self.bind(reduce_vid, lane);
                    }
                }
                return Ok(());
            }
            ScheduledOp::Var(binder) => match self.binder(*binder) {
                Binding::Sample(value) => value,
                Binding::Index(index) => self.b.coordinate(index),
                Binding::FoldIndex(index) => self.b.fold_coordinate(index)?,
            },
            ScheduledOp::Const(value) => {
                let lane = self.b.lane_with_use(LaneOp::Const(*value), use_kind)?;
                if !self.b.constant_is_rematerializable() {
                    self.scheduled[scope_ix(scope)] += 1;
                }
                lane
            }
            ScheduledOp::Lanes => self.b.lane_with_use(LaneOp::Lanes, use_kind)?,
            ScheduledOp::Unary(op, a) => {
                let a = self.lookup(*a);
                self.b.lane_with_use(LaneOp::Unary(*op, a), use_kind)?
            }
            ScheduledOp::UnaryTranscendental(op, a) => {
                let a = self.lookup(*a);
                self.b
                    .lane_with_use(LaneOp::UnaryTranscendental(*op, a), use_kind)?
            }
            ScheduledOp::Binary(op, a, b) => {
                let (a, b) = (self.lookup(*a), self.lookup(*b));
                self.b.lane_with_use(LaneOp::Binary(*op, a, b), use_kind)?
            }
            ScheduledOp::BinaryTranscendental(op, a, b) => {
                let (a, b) = (self.lookup(*a), self.lookup(*b));
                self.b
                    .lane_with_use(LaneOp::BinaryTranscendental(*op, a, b), use_kind)?
            }
            ScheduledOp::Compare(op, a, b) => {
                let (a, b) = (self.lookup(*a), self.lookup(*b));
                self.b.lane_with_use(LaneOp::Compare(*op, a, b), use_kind)?
            }
            ScheduledOp::ShiftImm(op, a, amount) => {
                let a = self.lookup(*a);
                self.b
                    .lane_with_use(LaneOp::Shift(*op, a, *amount), use_kind)?
            }
            ScheduledOp::MulAdd(a, b, c) => {
                let (a, b, c) = (self.lookup(*a), self.lookup(*b), self.lookup(*c));
                self.b.lane_with_use(LaneOp::MulAdd(a, b, c), use_kind)?
            }
            ScheduledOp::NegMulAdd(a, b, c) => {
                let (a, b, c) = (self.lookup(*a), self.lookup(*b), self.lookup(*c));
                self.b.lane_with_use(LaneOp::NegMulAdd(a, b, c), use_kind)?
            }
            ScheduledOp::If(cond, if_true, if_false) => {
                let (cond, if_true, if_false) = (
                    self.lookup(*cond),
                    self.lookup(*if_true),
                    self.lookup(*if_false),
                );
                self.b.lane_with_use(
                    LaneOp::Blend {
                        cond,
                        if_true,
                        if_false,
                    },
                    use_kind,
                )?
            }
            ScheduledOp::Call(key, x, y) => {
                let (x, y) = (self.lookup(*x), self.lookup(*y));
                self.b.call(*key, x, y)?
            }
            ScheduledOp::Argument(axis) => self.b.argument(*axis),
            ScheduledOp::Table(slot) => {
                let pointer = self.b.table(*slot)?;
                self.frame().pointers.insert(def.value, pointer);
                return Ok(());
            }
            ScheduledOp::Context(slot) => {
                let pointer = self.b.context(u32::from(*slot))?;
                self.frame().pointers.insert(def.value, pointer);
                return Ok(());
            }
            ScheduledOp::Uniform(base, element) => {
                let base = self.pointer(*base);
                self.b.lane_with_use(
                    LaneOp::Uniform {
                        base,
                        element: *element,
                    },
                    use_kind,
                )?
            }
            ScheduledOp::Gather(index, base) => {
                let (base, index) = (self.pointer(*base), self.lookup(*index));
                self.b
                    .lane_with_use(LaneOp::Gather { base, index }, use_kind)?
            }
            ScheduledOp::Gather2D(x, y, base) => {
                let (base, x, y) = (self.pointer(*base), self.lookup(*x), self.lookup(*y));
                self.b
                    .lane_with_use(LaneOp::Gather2D { base, x, y }, use_kind)?
            }
            ScheduledOp::Broadcast(index, base) => {
                let (base, index) = (self.pointer(*base), self.lookup(*index));
                self.b
                    .lane_with_use(LaneOp::Broadcast { base, index }, use_kind)?
            }
            ScheduledOp::LoadContiguous(LoadStart::Sweep(binder), base) => {
                let (base, index) = (self.pointer(*base), self.binder(*binder).index());
                self.b.load_sweep(base, index)?
            }
            ScheduledOp::LoadContiguous(LoadStart::Sample(index), base) => {
                let (base, index) = (self.pointer(*base), self.lookup(*index));
                self.b
                    .lane_with_use(LaneOp::LoadContiguous { base, index }, use_kind)?
            }
            ScheduledOp::TableRow(index, base) => {
                let (base, index) = (self.pointer(*base), self.lookup(*index));
                self.b
                    .lane_with_use(LaneOp::TableRow { base, index }, use_kind)?
            }
            ScheduledOp::Shuffle(table, x) => {
                let (table, x) = (self.lookup(*table), self.lookup(*x));
                self.b
                    .lane_with_use(LaneOp::Shuffle { table, x }, use_kind)?
            }
            ScheduledOp::Popcount(x) => {
                let x = self.lookup(*x);
                self.b.lane_with_use(LaneOp::Popcount(x), use_kind)?
            }
            ScheduledOp::SaturatingAdd(a, b) => {
                let (a, b) = (self.lookup(*a), self.lookup(*b));
                self.b
                    .lane_with_use(LaneOp::SaturatingAdd(a, b), use_kind)?
            }
            ScheduledOp::Dot(kind, acc, a, b) => {
                let (acc, a, b) = (self.lookup(*acc), self.lookup(*a), self.lookup(*b));
                self.b
                    .lane_with_use(LaneOp::Dot(*kind, acc, a, b), use_kind)?
            }
            ScheduledOp::MatrixRows(pair, m0, m1) => {
                let (pair, m0, m1) = (*pair, self.lookup(*m0), self.lookup(*m1));
                self.b
                    .lane_with_use(LaneOp::MatrixRows { pair, m0, m1 }, use_kind)?
            }
            ScheduledOp::MatrixProduct(rows, x) => {
                let (rows, x) = (self.lookup(*rows), self.lookup(*x));
                self.b
                    .lane_with_use(LaneOp::MatrixProduct { rows, x }, use_kind)?
            }
            ScheduledOp::LanewiseMatrixProduct(low, high, x) => {
                let [low, high, x] = [low, high, x].map(|&id| self.lookup(id));
                self.b
                    .lane_with_use(LaneOp::LanewiseMatrixProduct { low, high, x }, use_kind)?
            }
            ScheduledOp::NibbleColumns(join, word) => {
                let word = self.lookup(*word);
                self.b
                    .lane_with_use(LaneOp::NibbleColumns(*join, word), use_kind)?
            }
            ScheduledOp::NibbleProduct(join, low, high, x) => {
                let [low, high, x] = [low, high, x].map(|&id| self.lookup(id));
                self.b.lane_with_use(
                    LaneOp::NibbleProduct {
                        join: *join,
                        low,
                        high,
                        x,
                    },
                    use_kind,
                )?
            }
        };
        self.bind(def.value, value);
        Ok(())
    }

    /// Sweeps count exact indices. Each reduction carries its monoidal
    /// accumulator and the counter specified by its schedule. A dynamic
    /// endpoint always retains the sample-domain binder.
    fn fold(
        &mut self,
        parent: Scope,
        j: usize,
        looped: Looped,
    ) -> Result<Option<Vec<B::Lane>>, CompileError> {
        let Looped {
            looping,
            lo,
            hi,
            body,
        } = looped;
        let range = looping.range(lo, hi);
        assert!(
            range.is_none_or(|range| !range.empty),
            "an empty fold is its monoid's identity before it reaches selection"
        );
        let scope = |count| LoopScope {
            fold: j,
            parent,
            count,
        };
        let accumulated = match looping {
            Looping::Sweep { binder, stride } => {
                let literal = |bound: Bound<ValueId>| {
                    u32::try_from(bound.lit().expect("literal sweep bound"))
                        .expect("lattice extent fits u32")
                };
                let (start, end) = (literal(lo), literal(hi));
                let stride = u32::try_from(stride).expect("sweep stride");
                assert_eq!(
                    (end - start) % stride,
                    0,
                    "sweep must land exactly on its end"
                );
                let seed = self.b.index(start);
                let limit = self.b.index(end);
                let store = self.scoped.folds[j]
                    .schedule
                    .iter()
                    .find_map(|def| match def.op {
                        ScheduledOp::Write {
                            row, col, lanes, ..
                        } => {
                            assert_eq!(def.value, body);
                            Some((row, col, lanes))
                        }
                        _ => None,
                    });
                if let Some((row, _, lanes)) = store.filter(|(_, col, _)| *col == binder)
                    && let Some(element) = self.width_slot.take()
                {
                    assert!(self.stream.is_none() && self.row_tile.is_none());
                    assert_eq!((start, stride), (0, lanes));
                    let base = self.b.context(0)?;
                    let width = self.lane(LaneOp::Uniform { base, element })?;
                    let batches = end / stride;
                    let fold = &self.scoped.folds[j];
                    // A grouped tail may speculate arithmetic, never reads or calls
                    // outside the active prefix. Keep their original lane footprint.
                    let factor = if fold.schedule.iter().any(|d| {
                        matches!(
                            d.op,
                            ScheduledOp::Reduce { .. }
                                | ScheduledOp::Call(..)
                                | ScheduledOp::Gather(..)
                                | ScheduledOp::Gather2D(..)
                                | ScheduledOp::LoadContiguous(..)
                        )
                    }) {
                        1
                    } else {
                        self.b.column_batches(
                            batches,
                            fold.schedule.len(),
                            fold.analysis.arms.len(),
                        )
                    };
                    let (head, index) = self
                        .b
                        .begin_sweep(scope(Count::Exact(u64::from(batches / factor))), seed)?;
                    let values = self.columns(
                        j,
                        body,
                        ColumnGroup {
                            binder,
                            index,
                            stride,
                            factor,
                        },
                    )?;
                    let cursor = self.b.output(self.binder(row).index(), index);
                    let x = self.b.coordinate(index);
                    let left = self.binary(BinaryOp::Sub, width, x)?;
                    // All lanes agree on the count. A complete group uses the
                    // target's paired stores. Only its last vector can be partial.
                    let mut tails = Vec::new();
                    for n in (2..=factor * lanes).rev() {
                        let k = self.constant(Lit::Real(n as f32))?;
                        let mask = self.lane(LaneOp::Compare(CompareOp::Ge, left, k))?;
                        let full = self.b.open_arm(Scope::Fold(j), mask, IfArm::True)?;
                        let count = (n / lanes) as usize;
                        let mut ptr = cursor;
                        if count != 0 {
                            ptr = self.b.store(cursor, &values[..count], lanes)?;
                        }
                        if n % lanes != 0 {
                            self.b.store(ptr, &values[count..count + 1], n % lanes)?;
                        }
                        self.b.close_arm(full);
                        tails.push(self.b.open_arm(Scope::Fold(j), mask, IfArm::False)?);
                    }
                    self.b.store(cursor, &values[..1], 1)?;
                    for tail in tails.into_iter().rev() {
                        self.b.close_arm(tail);
                    }
                    let step = self.b.advance(index, stride * factor);
                    let x = self.b.coordinate(step);
                    let done = self.lane(LaneOp::Compare(CompareOp::Ge, x, width))?;
                    self.b.repeat(head, step, SweepEnd::Reached(done), None)?;
                    return Ok(None);
                }
                let outer = self.current;
                if let Some(s) = self.stream {
                    self.b
                        .carry_lane(outer.unwrap_or_else(|| self.indices[&s.seed]));
                }
                let (head, step, args) =
                    if let Some((row, _, lanes)) = store.filter(|(_, col, _)| *col == binder) {
                        let row_idx = self
                            .row_tile
                            .as_ref()
                            .map_or_else(|| self.binder(row).index(), |rt| rt.rows[0].0);
                        let batches = (end - start) / stride;
                        // The remainder has its own one-trip scope. Keep nested
                        // reductions single so their loops and feedback stay intact.
                        // A priced projection fixes both source vectors and the order of
                        // their inverse projections. Ordinary columns still choose freely.
                        let factor = if let Some(plan) = &self.scoped.folds[j].analysis.narrow {
                            let width = plan.route.exit.len() as u32;
                            assert!(self.scoped.product.is_none() && batches.is_multiple_of(width));
                            width
                        } else if let Some(product) = &self.scoped.product {
                            product.offsets().len() as u32
                        } else {
                            let fold = &self.scoped.folds[j];
                            if batches == 1
                                || fold
                                    .schedule
                                    .iter()
                                    .any(|d| matches!(d.op, ScheduledOp::Reduce { .. }))
                            {
                                1
                            } else {
                                self.b.column_batches(
                                    batches,
                                    fold.schedule.len(),
                                    fold.analysis.arms.len(),
                                )
                            }
                        };
                        let LoopHeader {
                            head,
                            counter: index,
                            state: mut cursor,
                        } = self.b.begin_columns(
                            scope(Count::Exact(u64::from(batches / factor))),
                            row_idx,
                            seed,
                        )?;
                        if self.stream.is_some() {
                            self.current = Some(self.b.take_lane());
                        }
                        let values = self.columns(
                            j,
                            body,
                            ColumnGroup {
                                binder,
                                index,
                                stride,
                                factor,
                            },
                        )?;
                        if let Some(row_tile) = self.row_tile.take() {
                            let cols = factor as usize;
                            for (dy, (r_idx, _)) in row_tile.rows.iter().enumerate() {
                                let slice = &values[dy * cols..(dy + 1) * cols];
                                if dy == 0 {
                                    cursor = self.b.store(cursor, slice, lanes)?;
                                } else {
                                    let row_cursor = self.b.output(*r_idx, index);
                                    self.b.store(row_cursor, slice, lanes)?;
                                }
                            }
                            self.row_tile = Some(row_tile);
                        } else {
                            cursor = self.b.store(cursor, &values, lanes)?;
                        }
                        let step = self.b.advance(index, stride * factor);
                        (head, step, Some(cursor))
                    } else if let Some(row_factor) = self
                        .scoped
                        .product
                        .as_ref()
                        .map(|p| p.axis_factor(1))
                        .filter(|&rf| {
                            rf > 1
                                && self.scoped.folds.iter().any(|f| {
                                    f.parent == Scope::Fold(j)
                                        && f.schedule.iter().any(|d| {
                                            matches!(d.op, ScheduledOp::Write { row, .. } if row == binder)
                                        })
                                })
                        })
                    {
                        let trips = range.expect("literal sweep bounds").trips;
                        let (head, index) = self
                            .b
                            .begin_sweep(scope(Count::Exact(trips / u64::from(row_factor))), seed)?;
                        let mut row_entries: Vec<_> = (0..row_factor)
                            .map(|dy| {
                                let r_idx = if dy == 0 {
                                    index
                                } else {
                                    self.b.advance(index, dy * stride)
                                };
                                (r_idx, Frame::new())
                            })
                            .collect();
                        let row_fold = &self.scoped.folds[j];
                        for &item in &row_fold.analysis.items {
                            let Item::Def(at) = item else {
                                unreachable!("row-tiled sweep has no guards")
                            };
                            let d = &row_fold.schedule[at];
                            if matches!(
                                d.op,
                                ScheduledOp::Reduce {
                                    looping: Looping::Sweep { .. },
                                    ..
                                }
                            ) {
                                self.row_tile = Some(RowTile {
                                    binder,
                                    rows: row_entries,
                                });
                                self.definition(Scope::Fold(j), d, row_fold.analysis.use_kind(at))?;
                                row_entries = self.row_tile.take().expect("row tile").rows;
                            } else {
                                let shared = d.variance.is_invariant_in(binder.var())
                                    && !matches!(
                                        d.op,
                                        ScheduledOp::Seq(..) | ScheduledOp::Write { .. }
                                    );
                                let use_kind = if shared {
                                    UseKind::Shared
                                } else {
                                    row_fold.analysis.use_kind(at)
                                };
                                let mut common_lane = None;
                                let mut common_ptr = None;
                                for (r_idx, r_frame) in &mut row_entries {
                                    if let Some(lane) = common_lane {
                                        assert!(r_frame.lanes.insert(d.value, lane).is_none());
                                        continue;
                                    }
                                    if let Some(ptr) = common_ptr {
                                        assert!(r_frame.pointers.insert(d.value, ptr).is_none());
                                        continue;
                                    }
                                    self.binders.push((binder, Binding::Index(*r_idx)));
                                    self.frames.push(core::mem::replace(r_frame, Frame::new()));
                                    self.definition(Scope::Fold(j), d, use_kind)?;
                                    *r_frame = self.frames.pop().expect("row frame");
                                    self.binders.pop();
                                    if shared {
                                        common_lane = r_frame.lanes.get(&d.value).copied();
                                        common_ptr = r_frame.pointers.get(&d.value).copied();
                                    }
                                }
                            }
                        }
                        let step = self.b.advance(index, stride * row_factor);
                        (head, step, None)
                    } else {
                        let trips = range.expect("literal sweep bounds").trips;
                        let (head, index) = self.b.begin_sweep(scope(Count::Exact(trips)), seed)?;
                        if self.stream.is_some() {
                            self.current = Some(self.b.take_lane());
                        }
                        self.binders.push((binder, Binding::Index(index)));
                        let root = store.map(|_| body);
                        let values = self.scope(Scope::Fold(j), root.as_slice())?;
                        self.binders.pop();
                        if let Some((row, col, lanes)) = store {
                            assert_eq!(row, binder);
                            assert_eq!(values.len(), 1, "inner row must produce a batch");
                            let cursor = self.b.output(index, self.binder(col).index());
                            self.b.store(cursor, &values, lanes)?;
                        }
                        let step = self.b.advance(index, stride);
                        (head, step, None)
                    };
                if let Some(s) = self.stream {
                    let k = self.splats[&s.step[j]];
                    let v = self.current.expect("sweep parameter");
                    let next = self.b.half(crate::codegen::program::half::Op::Add, v, k)?;
                    self.scheduled[scope_ix(Scope::Fold(j))] += 1;
                    self.b.carry_lane(next);
                    self.current = outer;
                }
                self.b.repeat(head, step, SweepEnd::Fixed(limit), args)?;
                None
            }
            Looping::Fold(fold, init) => {
                let extra = &self.scoped.folds[j].extra;
                let mut inits = Vec::with_capacity(1 + extra.len());
                inits.push(self.lookup(init));
                for output in extra {
                    inits.push(self.lookup(output.init));
                }
                let (head, sample, accs) = if self.scoped.folds[j].analysis.index_counter {
                    let r = range.expect("only a literal range can carry an index");
                    assert_eq!(r.stride, UNIT_STRIDE, "nonunit index reduction");
                    let start =
                        u32::try_from(lo.lit().expect("literal start")).expect("exact fold");
                    let index = self.b.index(start);
                    let LoopHeader {
                        head,
                        counter: i,
                        state: accs,
                    } = self
                        .b
                        .begin_counted(scope(Count::Exact(r.trips)), index, &inits)?;
                    (head, Binding::FoldIndex(i), accs)
                } else {
                    let seed = self.bound(lo)?;
                    // A dynamic -0 must start at the same +0 as a literal.
                    let start = match lo {
                        Bound::Lit(_) => seed,
                        Bound::Value(_) => {
                            let zero = self.constant(Lit::Real(0.0))?;
                            self.binary(BinaryOp::Add, seed, zero)?
                        }
                    };
                    let count = match range {
                        Some(range) => Count::Exact(range.trips),
                        None => {
                            Count::Unknown(FoldHeader::new(fold, lo.map(|_| ()), hi.map(|_| ())))
                        }
                    };
                    let LoopHeader {
                        head,
                        counter: i,
                        state: accs,
                    } = self.b.begin_fold(scope(count), start, &inits)?;
                    (head, Binding::Sample(i), accs)
                };
                let mut roots = Vec::with_capacity(1 + extra.len());
                roots.push(body);
                roots.extend(extra.iter().map(|output| output.body));
                let saved_binders = self.binders.len();
                self.binders.push((fold.binder(), sample));
                self.binders.push((fold.acc(), Binding::Sample(accs[0])));
                for (output, &acc_lane) in extra.iter().zip(&accs[1..]) {
                    self.binders
                        .push((output.fold.acc(), Binding::Sample(acc_lane)));
                }
                let values = self.scope(Scope::Fold(j), &roots)?;
                self.binders.truncate(saved_binders);
                match sample {
                    Binding::FoldIndex(i) => {
                        let step = self.b.advance(i, 1);
                        let end = self.b.index(
                            u32::try_from(hi.lit().expect("literal end")).expect("exact fold"),
                        );
                        self.b.next_counted(head, step..end, &values)?;
                    }
                    Binding::Sample(lane) => {
                        let stride = self.constant(Lit::Real(
                            range.map_or(UNIT_STRIDE, |range| range.stride) as f32,
                        ))?;
                        let step = self.binary(BinaryOp::Add, lane, stride)?;
                        let end = self.bound(hi)?;
                        let done = self.lane(LaneOp::Compare(CompareOp::Ge, step, end))?;
                        self.b.next_fold(head, done, step, &values)?;
                    }
                    Binding::Index(_) => unreachable!("sweep in a reduction"),
                }
                Some(values)
            }
        };

        Ok(accumulated)
    }

    fn narrow(
        &mut self,
        op: crate::codegen::program::half::Op,
        x: B::Lane,
        y: B::Lane,
    ) -> Result<B::Lane, CompileError> {
        let crate::codegen::program::half::Op::Tables(t) = op else {
            return self.b.half(op, x, y);
        };
        let mut acc = None;
        for (table, mask) in [x, y].into_iter().zip(t.masks()) {
            if let Some(mask) = mask {
                let value = self.lane(LaneOp::Shuffle {
                    table,
                    x: self.indices[&mask],
                })?;
                acc = Some(if let Some(old) = acc {
                    self.lane(LaneOp::Binary(BinaryOp::BitXor, old, value))?
                } else {
                    value
                });
            }
        }
        Ok(acc.expect("nonempty selector product"))
    }
    fn lane(&mut self, op: LaneOp<B::Lane, B::Pointer>) -> Result<B::Lane, CompileError> {
        self.b.lane(op)
    }

    fn constant(&mut self, value: Lit) -> Result<B::Lane, CompileError> {
        self.lane(LaneOp::Const(value))
    }

    /// The lane of a fold's bound: a literal is a constant, a value is the
    /// lane its scope (or an enclosing one) defined.
    fn bound(&mut self, bound: Bound<ValueId>) -> Result<B::Lane, CompileError> {
        match bound {
            Bound::Lit(n) => self.constant(Lit::Real(n as f32)),
            Bound::Value(value) => Ok(self.lookup(value)),
        }
    }

    fn binary(&mut self, op: BinaryOp, a: B::Lane, b: B::Lane) -> Result<B::Lane, CompileError> {
        self.lane(LaneOp::Binary(op, a, b))
    }

    /// One step of `fold`'s loop: `acc ⊕ value`. The loop's operation is no
    /// node of the program, so `legalize_back` never met it: a saturating add
    /// this target has no instruction for is written in word arithmetic here,
    /// by the expansion that pass uses.
    fn frame(&mut self) -> &mut Frame<B> {
        self.frames.last_mut().expect("a scope is open")
    }

    fn bind(&mut self, value: ValueId, lane: B::Lane) {
        let bound = self.frame().lanes.insert(value, lane);
        assert!(bound.is_none(), "{value:?} is defined twice in one scope");
    }

    /// The lane `value` lives in: the innermost scope that bound it.
    fn lookup(&self, value: ValueId) -> B::Lane {
        let found = self
            .frames
            .iter()
            .rev()
            .find_map(|frame| frame.lanes.get(&value));
        *found.unwrap_or_else(|| panic!("{value:?} is read as a lane before any scope defines it"))
    }

    /// The address `value` is: the innermost scope that bound it.
    fn pointer(&self, value: ValueId) -> B::Pointer {
        let found = self
            .frames
            .iter()
            .rev()
            .find_map(|frame| frame.pointers.get(&value));
        *found.unwrap_or_else(|| {
            panic!("{value:?} is read as an address before any scope defines it")
        })
    }

    /// The lane of `binder`, in the innermost fold that binds it.
    fn binder(&self, binder: Binder) -> BoundValue<B> {
        let found = self.binders.iter().rev().find(|(b, _)| *b == binder);
        let (_, lane) = found.unwrap_or_else(|| {
            panic!(
                "binder slot {} is read where no enclosing fold binds it",
                binder.slot()
            )
        });
        *lane
    }
}
