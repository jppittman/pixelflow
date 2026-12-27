//! SIMD128 instructions over typed locals. Branches and loop-carried values
//! arrive in structured order from the common instruction selector.
use crate::{
    CompileError,
    pass::Pass,
    program::{BinaryOp, CompareOp, IfArm, Scope, ShiftOp, UnaryOp},
    schedule::schedule_for_batches,
    selection::{Count, LaneOp, LoopScope, Select, Selection},
};
use pixelflow_ir::kind::{OpKind, OpSet};
use pixelflow_ir::{LatticeShape, Term};
use wasm_encoder::{Instruction::*, *};

type Error = Box<dyn std::error::Error>;
const LANES: u32 = 4;

/// Register width used by the SIMD emitter and its lattice schedule.
#[must_use]
pub const fn simd_bytes() -> usize {
    LANES as usize * size_of::<f32>()
}

/// Fixed-shape platform cost vector for WebAssembly SIMD128.
///
/// Reflects native `i8x16.swizzle` (`Lookup`/`RawLookup` and nibble-table
/// `BitMatOr`) and `i8x16.popcnt` + pairwise sums (`Popcount`), unfused
/// `MulAdd` (`f32x4.mul` + `f32x4.add`), division-based `Recip`/`Rsqrt`, scalar
/// lane loads for `Gather`, and software-emulated `UAddSat` and `BitMatXor`.
pub(crate) const COST_VECTOR: pixelflow_ir::PlatformCostVector =
    pixelflow_ir::PlatformCostVector::NEUTRAL
        .with_op(OpKind::MulAdd, 9)
        .with_op(OpKind::Recip, 12)
        .with_op(OpKind::Rsqrt, 26)
        .with_op(OpKind::Gather, 12)
        .with_op(OpKind::RawGather, 12)
        .with_op(OpKind::Lookup, 5)
        .with_op(OpKind::RawLookup, 5)
        .with_op(OpKind::Popcount, 5)
        .with_op(OpKind::UAddSat, 3)
        .with_op(OpKind::BitMatXor, 40)
        .with_op(OpKind::BitMatOr, 12)
        .with_branch_cycles(16)
        .with_guard_edge_min_work(0);

/// Fixed-shape platform cost vector for WebAssembly SIMD128.
#[must_use]
pub fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
    &COST_VECTOR
}

/// Cost model for WebAssembly SIMD128, constructed from [`cost_vector`].
#[must_use]
pub fn cost_model() -> &'static pixelflow_search::egraph::CostModel {
    static MODEL: std::sync::LazyLock<pixelflow_search::egraph::CostModel> =
        std::sync::LazyLock::new(|| {
            pixelflow_search::egraph::CostModel::from_platform_vector(COST_VECTOR)
        });
    &MODEL
}

/// Search model for WebAssembly SIMD128, pairing [`cost_model`] with its
/// derived cache/call matrix.
#[must_use]
pub fn search_model() -> &'static pixelflow_search::egraph::decision::SearchModel {
    static MODEL: std::sync::LazyLock<pixelflow_search::egraph::decision::SearchModel> =
        std::sync::LazyLock::new(|| {
            pixelflow_search::egraph::decision::SearchModel::from_cost_model(cost_model().clone())
        });
    &MODEL
}

const FIRST: u32 = 0;
const END: u32 = 1;
const TABLES: u32 = 2;
const ARGS: u32 = 3;
const OUT: u32 = 4;
const PARAMS: u32 = 5;

#[derive(Clone, Copy)]
pub(super) enum Abi {
    Linear { pages: u64 },
    Directory,
}

#[derive(Clone, Copy)]
struct Lane(u32);
#[derive(Clone, Copy)]
struct Index(u32);
#[derive(Clone, Copy)]
enum Address {
    Arguments,
    Origin,
    Table { base: u32, last: u32 },
    Cursor(u32),
}
enum BackEdge {
    Sweep(Index),
    Columns(Index, u32),
    Fold(Lane, Lane),
}

fn mem(offset: u32) -> MemArg {
    MemArg {
        offset: offset.into(),
        align: 2,
        memory_index: 0,
    }
}
fn vector(values: [f32; 4]) -> Instruction<'static> {
    V128Const(i128::from_le_bytes(
        values
            .map(f32::to_le_bytes)
            .as_flattened()
            .try_into()
            .unwrap(),
    ))
}

/// The `i8x16.swizzle` index that picks no byte: the result is zero.
const NO_BYTE: u8 = 0x80;
/// The low half of every byte of a vector.
const NIBBLES: [u8; 16] = [0x0f; 16];
/// Bits in half a byte.
const NIBBLE_BITS: i32 = 4;

/// The 16-byte `i8x16.swizzle` selector placing byte `col` of a four-column
/// word in the eight nibble entries whose bit `col` is set, and zero in the
/// rest.
const fn column_selector(col: u8) -> [u8; 16] {
    let bit = 1u8 << col;
    let mut bytes = [NO_BYTE; 16];
    let mut n = 0;
    while n < 16 {
        if (n as u8) & bit != 0 {
            bytes[n] = col;
        }
        n += 1;
    }
    bytes
}

#[derive(Default)]
struct Code {
    locals: Vec<ValType>,
    instructions: Vec<Instruction<'static>>,
}
impl Code {
    // Each virtual value has its own name during selection. A browser's
    // baseline compiler can reserve a stack slot per name, even for dead
    // values. Reuse slots of the same Wasm type after the final use.
    fn compact_locals(&mut self) {
        let mut first = vec![usize::MAX; self.locals.len()];
        let mut last = vec![0; self.locals.len()];
        let mut loops = Vec::new();
        let mut ends = Vec::new();
        for (pc, op) in self.instructions.iter().enumerate().rev() {
            match op {
                End => ends.push(pc),
                If(_) | Loop(_) => {
                    let end = ends.pop().expect("unterminated structured control");
                    if matches!(op, Loop(_)) {
                        loops.push((pc, end));
                    }
                }
                LocalGet(i) | LocalSet(i) | LocalTee(i) if *i >= PARAMS => {
                    let v = (*i - PARAMS) as usize;
                    first[v] = pc;
                    last[v] = last[v].max(pc);
                }
                _ => {}
            }
        }
        // A value defined outside a loop and read inside it lives until
        // the outermost such loop exits, including the last back edge.
        let mut slots = Vec::new();
        let mut names = vec![0; self.locals.len()];
        let mut free = [Vec::new(), Vec::new()];
        let mut active = Vec::new();
        for (pc, op) in self.instructions.iter_mut().enumerate() {
            if matches!(op, Loop(_)) {
                let (start, end) = loops.pop().expect("missing loop");
                assert_eq!(pc, start);
                active.push((start, end, Vec::<(usize, u32)>::new()));
            }
            if active.last().is_some_and(|(_, end, _)| *end == pc) {
                for (kind, slot) in active.pop().unwrap().2 {
                    free[kind].push(slot);
                }
            }
            let (LocalGet(i) | LocalSet(i) | LocalTee(i)) = op else {
                continue;
            };
            if *i < PARAMS {
                continue;
            }
            let v = (*i - PARAMS) as usize;
            let ty = self.locals[v];
            let kind = match ty {
                ValType::V128 => 0,
                ValType::I32 => 1,
                _ => unreachable!("unexpected SIMD local"),
            };
            let pool = &mut free[kind];
            if first[v] == pc {
                names[v] = pool.pop().unwrap_or_else(|| {
                    let slot = PARAMS + u32::try_from(slots.len()).expect("local overflow");
                    slots.push(ty);
                    slot
                });
            }
            *i = names[v];
            if last[v] == pc {
                if let Some((_, _, pending)) =
                    active.iter_mut().find(|(start, _, _)| first[v] < *start)
                {
                    pending.push((kind, *i));
                    continue;
                }
                pool.push(*i);
            }
        }
        self.locals = slots;
    }
    fn push(&mut self, op: Instruction<'static>) {
        self.instructions.push(op);
    }
    fn save(&mut self, ty: ValType) -> u32 {
        let id = PARAMS + u32::try_from(self.locals.len()).expect("too many wasm locals");
        self.locals.push(ty);
        self.push(LocalSet(id));
        id
    }
    fn begin_loop(&mut self, scope: LoopScope) {
        // Wasm loop bodies run at least once. Empty ranges must have
        // folded away or be protected by a dominating dynamic guard.
        assert_ne!(
            scope.count,
            Count::Exact(0),
            "empty loop in {:?}",
            scope.parent
        );
        assert_ne!(scope.parent, Scope::Fold(scope.fold), "cyclic fold nesting");
        self.push(Loop(BlockType::Empty));
    }
    fn copy(&mut self, local: u32, ty: ValType) -> u32 {
        self.push(LocalGet(local));
        self.save(ty)
    }
    fn lane(&mut self) -> Lane {
        Lane(self.save(ValType::V128))
    }
    fn index(&mut self) -> Index {
        Index(self.save(ValType::I32))
    }
    fn binary(&mut self, a: Lane, b: Lane, op: Instruction<'static>) {
        self.push(LocalGet(a.0));
        self.push(LocalGet(b.0));
        self.push(op);
    }
    fn read(&mut self, address: Address, index: Lane, width: u8) {
        let Address::Table { base, last } = address else {
            panic!("expected a table")
        };
        self.push(LocalGet(index.0));
        self.push(I32x4TruncSatF32x4U);
        self.read_int_indices(base, last, width);
    }
    fn read_int(&mut self, address: Address, index: Lane, width: u8) {
        let Address::Table { base, last } = address else {
            panic!("expected a table")
        };
        self.push(LocalGet(index.0));
        self.read_int_indices(base, last, width);
    }
    fn read_int_indices(&mut self, base: u32, last: u32, width: u8) {
        self.push(I32Const(last as i32));
        self.push(I32x4Splat);
        self.push(I32x4MinU);
        let indices = self.lane();
        let address = |c: &mut Code, lane| {
            c.push(LocalGet(base));
            c.push(LocalGet(indices.0));
            c.push(I32x4ExtractLane(lane));
            c.push(I32Const(2));
            c.push(I32Shl);
            c.push(I32Add);
        };
        address(self, 0);
        self.push(V128Load32Splat(mem(0)));
        for lane in 1..width {
            address(self, lane);
            self.push(I32Load(mem(0)));
            self.push(I32x4ReplaceLane(lane));
        }
    }
    /// The four words from the one lane 0 of `index` names, which legalization
    /// clamped to the first word of a row.
    fn table_row(&mut self, address: Address, index: Lane) {
        let Address::Table { base, .. } = address else {
            panic!("expected a table")
        };
        self.push(LocalGet(base));
        self.push(LocalGet(index.0));
        self.push(I32x4TruncSatF32x4U);
        self.push(I32x4ExtractLane(0));
        self.push(I32Const(2));
        self.push(I32Shl);
        self.push(I32Add);
        self.push(V128Load(mem(0)));
    }
    /// Four columns of a bit matrix as a 16-byte table for `i8x16.swizzle`:
    /// entry `n` is the or of the bytes `c` of `word` with bit `c` of `n` set.
    fn union_columns(&mut self, word: Lane) {
        for col in 0..4u8 {
            self.push(LocalGet(word.0));
            self.push(V128Const(i128::from_le_bytes(column_selector(col))));
            self.push(I8x16Swizzle);
            if col > 0 {
                self.push(V128Or);
            }
        }
    }
    /// Each byte of `x` by the matrix whose low and high columns are the
    /// nibble tables `low` and `high`, joined by or.
    fn union_product(&mut self, low: Lane, high: Lane, x: Lane) {
        let mask = V128Const(i128::from_le_bytes(NIBBLES));
        self.push(LocalGet(low.0));
        self.push(LocalGet(x.0));
        self.push(mask.clone());
        self.push(V128And);
        self.push(I8x16Swizzle);
        self.push(LocalGet(high.0));
        self.push(LocalGet(x.0));
        self.push(I32Const(NIBBLE_BITS));
        self.push(I32x4ShrU);
        self.push(mask);
        self.push(V128And);
        self.push(I8x16Swizzle);
        self.push(V128Or);
    }
    fn uniform(&mut self, abi: Abi, address: Address, element: u64) -> Result<(), CompileError> {
        let offset = u32::try_from(element)
            .ok()
            .and_then(|v| v.checked_mul(4))
            .ok_or(CompileError::BudgetExceeded(
                "uniform offset exceeds wasm32",
            ))?;
        match address {
            Address::Arguments => self.push(LocalGet(ARGS)),
            Address::Origin => match abi {
                Abi::Directory => self.push(LocalGet(FIRST)),
                Abi::Linear { .. } => {
                    self.push(vector([0.5; 4]));
                    if element == 1 {
                        self.push(LocalGet(FIRST));
                        self.push(F32ConvertI32U);
                        self.push(F32x4Splat);
                        self.push(F32x4Add);
                    }
                    return Ok(());
                }
            },
            _ => panic!("expected a uniform block"),
        }
        self.push(V128Load32Splat(mem(offset)));
        Ok(())
    }
}

struct Simd<'a> {
    code: &'a mut Code,
    abi: Abi,
    tables: &'a [(u32, u32)],
    width: u32,
}

impl Selection for Simd<'_> {
    type Output = ();
    type Index = Index;
    type Pointer = Address;
    type Lane = Lane;
    type Arm = ();
    type Loop = BackEdge;
    /// `i8x16.swizzle` against a `v128.load`ed row (and nibble tables for
    /// `BitMatOr`), and `i8x16.popcnt` with two pairwise sums. SIMD128
    /// saturates bytes and halfwords, never a 32-bit lane.
    const NATIVE: OpSet = OpSet::EMPTY
        .with(OpKind::Lookup)
        .with(OpKind::Popcount)
        .with(OpKind::BitMatOr);

    fn cost_vector(&self) -> &pixelflow_ir::PlatformCostVector {
        cost_vector()
    }

    fn index(&mut self, value: u32) -> Index {
        self.code.push(I32Const(value as i32));
        self.code.index()
    }
    fn coordinate(&mut self, index: Index) -> Lane {
        let c = &mut self.code;
        c.push(LocalGet(index.0));
        c.push(F32ConvertI32U);
        c.push(F32x4Splat);
        c.lane()
    }
    fn advance(&mut self, index: Index, stride: u32) -> Index {
        let c = &mut self.code;
        c.push(LocalGet(index.0));
        c.push(I32Const(stride as i32));
        c.push(I32Add);
        c.index()
    }
    fn context(&mut self, slot: u32) -> Result<Address, CompileError> {
        Ok(match slot {
            0 => Address::Arguments,
            1 => Address::Origin,
            _ => panic!("unknown context slot {slot}"),
        })
    }
    fn table(&mut self, slot: u16) -> Result<Address, CompileError> {
        let (offset, len) = self.tables[slot as usize];
        let c = &mut self.code;
        c.push(LocalGet(TABLES));
        match self.abi {
            Abi::Directory => c.push(I32Load(mem(u32::from(slot) * 4))),
            Abi::Linear { .. } => {
                c.push(I32Const(
                    offset.checked_mul(4).expect("table offset overflow") as i32,
                ));
                c.push(I32Add);
            }
        }
        Ok(Address::Table {
            base: c.save(ValType::I32),
            last: len.checked_sub(1).expect("empty table"),
        })
    }

    fn lane(&mut self, op: LaneOp<Lane, Address>) -> Result<Lane, CompileError> {
        let c = &mut self.code;
        match op {
            LaneOp::Const(v) => c.push(vector([f32::from_bits(v.bits()); 4])),
            LaneOp::Lanes => c.push(vector([0., 1., 2., 3.])),
            LaneOp::Unary(op, v) => {
                if matches!(op, UnaryOp::Recip | UnaryOp::Rsqrt) {
                    c.push(vector([1.; 4]));
                }
                c.push(LocalGet(v.0));
                let op = match op {
                    UnaryOp::Abs => F32x4Abs,
                    UnaryOp::Neg => F32x4Neg,
                    UnaryOp::Sqrt => F32x4Sqrt,
                    UnaryOp::Floor => F32x4Floor,
                    UnaryOp::Ceil => F32x4Ceil,
                    UnaryOp::Round => F32x4Nearest,
                    UnaryOp::TruncToInt => I32x4TruncSatF32x4S,
                    UnaryOp::IntToFloat => F32x4ConvertI32x4S,
                    UnaryOp::Recip => F32x4Div,
                    UnaryOp::Rsqrt => {
                        c.push(F32x4Sqrt);
                        F32x4Div
                    }
                };
                c.push(op);
            }
            LaneOp::Binary(op, a, b) => c.binary(
                a,
                b,
                match op {
                    BinaryOp::Add => F32x4Add,
                    BinaryOp::Sub => F32x4Sub,
                    BinaryOp::Mul => F32x4Mul,
                    BinaryOp::Div => F32x4Div,
                    BinaryOp::Min => F32x4Min,
                    BinaryOp::Max => F32x4Max,
                    BinaryOp::IAdd => I32x4Add,
                    BinaryOp::BitAnd => V128And,
                    BinaryOp::BitOr => V128Or,
                    BinaryOp::ISub => I32x4Sub,
                    BinaryOp::IMul => I32x4Mul,
                    BinaryOp::IMin => I32x4MinS,
                    BinaryOp::IMax => I32x4MaxS,
                    BinaryOp::UMin => I32x4MinU,
                    BinaryOp::BitXor => V128Xor,
                },
            ),
            LaneOp::Compare(op, a, b) => c.binary(
                a,
                b,
                match op {
                    CompareOp::Eq => F32x4Eq,
                    CompareOp::Ne => F32x4Ne,
                    CompareOp::Lt => F32x4Lt,
                    CompareOp::Le => F32x4Le,
                    CompareOp::Gt => F32x4Gt,
                    CompareOp::Ge => F32x4Ge,
                },
            ),
            LaneOp::Shift(op, a, n) => {
                c.push(LocalGet(a.0));
                c.push(I32Const(i32::from(n)));
                c.push(match op {
                    ShiftOp::Shl => I32x4Shl,
                    ShiftOp::Shr => I32x4ShrU,
                    ShiftOp::Sar => I32x4ShrS,
                });
            }
            LaneOp::Blend {
                cond,
                if_true,
                if_false,
            } => {
                c.push(LocalGet(if_true.0));
                c.push(LocalGet(if_false.0));
                c.push(LocalGet(cond.0));
                c.push(V128Bitselect);
            }
            LaneOp::MulAdd(a, b, d) => {
                c.binary(a, b, F32x4Mul);
                c.push(LocalGet(d.0));
                c.push(F32x4Add);
            }
            LaneOp::Gather { base, index } => c.read(base, index, LANES as u8),
            LaneOp::GatherInt { base, index } => c.read_int(base, index, LANES as u8),
            LaneOp::LoadContiguous { base, index } => c.table_row(base, index),
            LaneOp::Broadcast { base, index } => c.read(base, index, 1),
            LaneOp::Uniform { base, element } => c.uniform(self.abi, base, element)?,
            LaneOp::TableRow { base, index } => c.table_row(base, index),
            LaneOp::SaturatingAdd(..) => crate::selection::not_native("a saturating add"),
            LaneOp::MatrixRows { .. }
            | LaneOp::MatrixProduct { .. }
            | LaneOp::LanewiseMatrixProduct { .. } => {
                crate::selection::not_native("a bit matrix product")
            }
            LaneOp::NibbleColumns(crate::program::NibbleJoin::Xor, _)
            | LaneOp::NibbleProduct {
                join: crate::program::NibbleJoin::Xor,
                ..
            } => crate::selection::not_native("XOR nibble tables"),
            LaneOp::NibbleColumns(crate::program::NibbleJoin::Or, word) => c.union_columns(word),
            LaneOp::NibbleProduct {
                join: crate::program::NibbleJoin::Or,
                low,
                high,
                x,
            } => c.union_product(low, high, x),
            LaneOp::Shuffle { table, x } => c.binary(table, x, I8x16Swizzle),
            LaneOp::Popcount(x) => {
                c.push(LocalGet(x.0));
                c.push(I8x16Popcnt);
                c.push(I16x8ExtAddPairwiseI8x16U);
                c.push(I32x4ExtAddPairwiseI16x8U);
            }
        }
        Ok(c.lane())
    }
    fn constant_is_rematerializable(&self) -> bool {
        false
    }
    fn open_arm(&mut self, _: Scope, cond: Lane, arm: IfArm) {
        let c = &mut self.code;
        c.push(LocalGet(cond.0));
        if arm == IfArm::False {
            c.push(V128Not);
        }
        c.push(V128AnyTrue);
        c.push(If(BlockType::Empty));
    }
    fn close_arm(&mut self, (): ()) {
        self.code.push(End);
    }
    fn begin_sweep(&mut self, scope: LoopScope, seed: Index) -> (BackEdge, Index) {
        let index = Index(self.code.copy(seed.0, ValType::I32));
        self.code.begin_loop(scope);
        (BackEdge::Sweep(index), index)
    }
    fn output(&mut self, row: Index, seed: Index) -> Address {
        let c = &mut self.code;
        c.push(LocalGet(OUT));
        c.push(LocalGet(row.0));
        c.push(match self.abi {
            Abi::Linear { .. } => I32Const(self.width as i32),
            Abi::Directory => LocalGet(END),
        });
        c.push(I32Mul);
        c.push(LocalGet(seed.0));
        c.push(I32Add);
        c.push(I32Const(2));
        c.push(I32Shl);
        c.push(I32Add);
        Address::Cursor(c.save(ValType::I32))
    }
    fn begin_columns(
        &mut self,
        scope: LoopScope,
        row: Index,
        seed: Index,
    ) -> (BackEdge, Index, Address) {
        let index = Index(self.code.copy(seed.0, ValType::I32));
        let Address::Cursor(ptr) = self.output(row, seed) else {
            unreachable!("a pixel output address is a cursor")
        };
        let c = &mut self.code;
        c.begin_loop(scope);
        (BackEdge::Columns(index, ptr), index, Address::Cursor(ptr))
    }
    fn store(&mut self, address: Address, values: &[Lane], lanes: u32) -> Address {
        let Address::Cursor(ptr) = address else {
            panic!("expected a pixel cursor")
        };
        let &[value] = values else {
            panic!("expected one SIMD batch")
        };
        let c = &mut self.code;
        if lanes == LANES {
            c.push(LocalGet(ptr));
            c.push(LocalGet(value.0));
            c.push(V128Store(mem(0)));
        } else {
            for lane in 0..lanes {
                c.push(LocalGet(ptr));
                c.push(LocalGet(value.0));
                c.push(I32x4ExtractLane(lane as u8));
                c.push(I32Store(mem(4 * lane)));
            }
        }
        c.push(LocalGet(ptr));
        c.push(I32Const((4 * lanes) as i32));
        c.push(I32Add);
        Address::Cursor(c.save(ValType::I32))
    }
    fn repeat(&mut self, head: BackEdge, step: Index, limit: Index, cursor: Option<Address>) {
        let c = &mut self.code;
        let index = match (head, cursor) {
            (BackEdge::Sweep(index), None) => index,
            (BackEdge::Columns(index, ptr), Some(Address::Cursor(next))) => {
                c.push(LocalGet(next));
                c.push(LocalSet(ptr));
                index
            }
            _ => panic!("wrong sweep arguments"),
        };
        c.push(LocalGet(step.0));
        c.push(LocalTee(index.0));
        c.push(LocalGet(limit.0));
        c.push(I32LtU);
        c.push(BrIf(0));
        c.push(End);
    }
    fn begin_fold(
        &mut self,
        scope: LoopScope,
        start: Lane,
        identity: Lane,
    ) -> (BackEdge, Lane, Lane) {
        let c = &mut self.code;
        let index = Lane(c.copy(start.0, ValType::V128));
        let acc = Lane(c.copy(identity.0, ValType::V128));
        c.begin_loop(scope);
        (BackEdge::Fold(index, acc), index, acc)
    }
    fn next_fold(&mut self, head: BackEdge, done: Lane, step: Lane, sum: Lane) {
        let BackEdge::Fold(index, acc) = head else {
            panic!("expected a reduction")
        };
        let c = &mut self.code;
        c.push(LocalGet(step.0));
        c.push(LocalSet(index.0));
        c.push(LocalGet(sum.0));
        c.push(LocalSet(acc.0));
        c.push(LocalGet(done.0));
        c.push(V128AnyTrue);
        c.push(I32Eqz);
        c.push(BrIf(0));
        c.push(End);
    }
    fn finish(self, _: Vec<u64>, _: u32) {}
}

/// The name every emitted module exports its one function under.
const ENTRY: &str = "collapse";

pub(super) fn pixels(
    term: Term<'_>,
    lattice: LatticeShape,
    tables: &[(u32, u32)],
    abi: Abi,
    model: &pixelflow_search::egraph::decision::SearchModel,
) -> Result<Vec<u8>, Error> {
    let extent = lattice.extent();
    let [w, h] = extent;
    assert!(!extent.contains(&0), "invalid SIMD image");
    let mut code = Code::default();
    // The stripe ABI supplies the row interval dynamically. Its outer loop
    // calls the same single-row traversal with a different Y origin.
    let (shape, pages) = match abi {
        Abi::Linear { pages } => {
            code.instructions.extend([
                LocalGet(FIRST),
                LocalGet(END),
                I32GeU,
                LocalGet(END),
                I32Const(h as i32),
                I32GtU,
                I32Or,
                If(BlockType::Empty),
                Unreachable,
                End,
                Loop(BlockType::Empty),
            ]);
            ([w, 1], pages)
        }
        Abi::Directory => (extent, 0),
    };
    let target = Simd {
        code: &mut code,
        abi,
        tables,
        width: w,
    };
    schedule_for_batches(
        LatticeShape::new(shape),
        LANES,
        Simd::NATIVE,
        crate::program::Batches::Independent(model),
    )
    .then(Select(target))
    .run(term)?;
    if let Abi::Linear { .. } = abi {
        code.instructions.extend([
            LocalGet(OUT),
            I32Const(w.checked_mul(4).ok_or("row overflow")? as i32),
            I32Add,
            LocalSet(OUT),
            LocalGet(FIRST),
            I32Const(1),
            I32Add,
            LocalTee(FIRST),
            LocalGet(END),
            I32LtU,
            BrIf(0),
            End,
        ]);
    }
    code.compact_locals();
    code.push(End);
    let mut module = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32; 5], []);
    module.section(&types);
    module.section(ImportSection::new().import(
        "env",
        "memory",
        MemoryType {
            minimum: pages,
            maximum: Some(65536),
            shared: true,
            memory64: false,
            page_size_log2: None,
        },
    ));
    module.section(FunctionSection::new().function(0));
    module.section(ExportSection::new().export(ENTRY, ExportKind::Func, 0));
    let mut function = Function::new_with_locals_types(code.locals);
    for op in &code.instructions {
        function.instruction(op);
    }
    module.section(CodeSection::new().function(&function));
    Ok(module.finish())
}

pub(super) fn minimum_pages([w, h]: [u32; 2], words: u32, uniforms: usize) -> Result<u64, Error> {
    let start = words
        .checked_add(u32::try_from(uniforms)?)
        .ok_or("uniform overflow")?;
    let bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_add(start))
        .and_then(|n| n.checked_mul(4))
        .ok_or("wasm32 image overflow")?;
    Ok(u64::from(bytes).div_ceil(65536))
}
