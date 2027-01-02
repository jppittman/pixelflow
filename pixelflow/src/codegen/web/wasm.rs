//! SIMD128 instructions over typed locals. Branches and loop-carried values
//! arrive in structured order from the common instruction selector.
use crate::ir::Traversal as _;
use crate::codegen::{
    CompileError,
    pass::Pass,
    program::{BinaryOp, CompareOp, Comparison, IfArm, Relation, Scope, ShiftOp, UnaryOp},
    schedule::Native,
    selection::{Count, LaneOp, LoopHeader, LoopScope, Select, Selection},
};
use crate::ir::kind::{OpKind, OpSet};
use crate::ir::passes::LoweringTarget;
use crate::ir::{bounds, Term};
use wasm_encoder::{Instruction::*, *};

type Error = Box<dyn std::error::Error>;
pub(crate) const LANES: u32 = 4;

/// WebAssembly SIMD instruction-set profile targeted by the Wasm emitter.
///
/// [`SimdProfile::Baseline`] emits only portable SIMD128 instructions that run
/// on every WebAssembly SIMD engine. [`SimdProfile::Relaxed`] adds WebAssembly
/// Relaxed SIMD instructions (`f32x4.relaxed_madd`, `f32x4.relaxed_nmadd`,
/// `f32x4.relaxed_min`, `f32x4.relaxed_max`, `i32x4.relaxed_trunc_f32x4_s`,
/// and `i32x4.relaxed_laneselect` for proven canonical lane masks) for hosts
/// whose capability probe confirms Relaxed SIMD support.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SimdProfile {
    /// Portable WebAssembly SIMD128 (the default).
    #[default]
    Baseline,
    /// WebAssembly SIMD128 plus Relaxed SIMD instructions.
    Relaxed,
}

impl SimdProfile {
    /// Every Wasm SIMD profile.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 2] = [Self::Baseline, Self::Relaxed];

    /// Decode the active profile from the `jit.supports_relaxed_simd` host
    /// capability flag (`0` selects portable SIMD128; non-zero selects Relaxed
    /// SIMD).
    #[must_use]
    pub(crate) const fn from_probe_flag(relaxed_supported: u32) -> Self {
        if relaxed_supported != 0 {
            Self::Relaxed
        } else {
            Self::Baseline
        }
    }

    /// Fixed-shape platform cost vector for this profile.
    #[must_use]
    pub(crate) const fn cost_vector(self) -> &'static crate::ir::PlatformCostVector {
        match self {
            Self::Baseline => &COST_VECTOR,
            Self::Relaxed => &RELAXED_COST_VECTOR,
        }
    }

    /// Cost model for this profile, constructed from [`Self::cost_vector`].
    #[must_use]
    pub(crate) fn cost_model(self) -> &'static crate::search::egraph::CostModel {
        match self {
            Self::Baseline => baseline_cost_model(),
            Self::Relaxed => relaxed_cost_model(),
        }
    }

    /// Search model for this profile, pairing [`Self::cost_model`] with its
    /// derived cache/call matrix.
    #[must_use]
    pub(crate) fn search_model(self) -> &'static crate::search::egraph::decision::SearchModel {
        match self {
            Self::Baseline => baseline_search_model(),
            Self::Relaxed => relaxed_search_model(),
        }
    }
}

/// Fixed-shape platform cost vector for WebAssembly SIMD128.
///
/// Reflects native `i8x16.swizzle` (`Lookup`/`RawLookup` and nibble-table
/// `BitMatOr`) and `i8x16.popcnt` + pairwise sums (`Popcount`), unfused
/// `MulAdd` (`f32x4.mul` + `f32x4.add`), division-based `Recip`/`Rsqrt`, lane
/// loads for `Gather`, and software-emulated `UAddSat` and `BitMatXor`.
pub(crate) const COST_VECTOR: crate::ir::PlatformCostVector =
    crate::ir::PlatformCostVector::NEUTRAL
        .with_op(OpKind::MulAdd, 9)
        .with_op(OpKind::NegMulAdd, 9)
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
        // `f32x4.sub` + `f32x4.abs`, and two `f32x4.abs` + a comparison.
        .with_absolute_fusions_as_steps()
        .with_branch_cycles(16)
        .with_guard_edge_min_work(0);

/// Fixed-shape platform cost vector for WebAssembly Relaxed SIMD.
///
/// Lowers `MulAdd` and `NegMulAdd` to single-instruction `f32x4.relaxed_madd` /
/// `f32x4.relaxed_nmadd` latency.
pub(crate) const RELAXED_COST_VECTOR: crate::ir::PlatformCostVector = COST_VECTOR
    .with_op(OpKind::MulAdd, 5)
    .with_op(OpKind::NegMulAdd, 5);

/// Fixed-shape platform cost vector for portable WebAssembly SIMD128.
#[must_use]
pub fn cost_vector() -> &'static crate::ir::PlatformCostVector {
    SimdProfile::Baseline.cost_vector()
}

fn baseline_cost_model() -> &'static crate::search::egraph::CostModel {
    static MODEL: std::sync::LazyLock<crate::search::egraph::CostModel> =
        std::sync::LazyLock::new(|| {
            crate::search::egraph::CostModel::from_platform_vector(COST_VECTOR)
        });
    &MODEL
}

/// Cost model for portable WebAssembly SIMD128, constructed from [`cost_vector`].
#[must_use]
pub fn cost_model() -> &'static crate::search::egraph::CostModel {
    SimdProfile::Baseline.cost_model()
}

fn relaxed_cost_model() -> &'static crate::search::egraph::CostModel {
    static MODEL: std::sync::LazyLock<crate::search::egraph::CostModel> =
        std::sync::LazyLock::new(|| {
            crate::search::egraph::CostModel::from_platform_vector(RELAXED_COST_VECTOR)
        });
    &MODEL
}

fn baseline_search_model() -> &'static crate::search::egraph::decision::SearchModel {
    static MODEL: std::sync::LazyLock<crate::search::egraph::decision::SearchModel> =
        std::sync::LazyLock::new(|| {
            crate::search::egraph::decision::SearchModel::from_cost_model(
                baseline_cost_model().clone(),
            )
        });
    &MODEL
}

/// Search model for portable WebAssembly SIMD128, pairing [`cost_model`] with its
/// derived cache/call matrix.
#[must_use]
pub fn search_model() -> &'static crate::search::egraph::decision::SearchModel {
    SimdProfile::Baseline.search_model()
}

fn relaxed_search_model() -> &'static crate::search::egraph::decision::SearchModel {
    static MODEL: std::sync::LazyLock<crate::search::egraph::decision::SearchModel> =
        std::sync::LazyLock::new(|| {
            crate::search::egraph::decision::SearchModel::from_cost_model(
                relaxed_cost_model().clone(),
            )
        });
    &MODEL
}

const FIRST: u32 = 0;
const END: u32 = 1;
const TABLES: u32 = 2;
const ARGS: u32 = 3;
const OUT: u32 = 4;
const ENTRY_PARAMETERS: [ValType; 5] = [ValType::I32; 5];
// Definitions consume the two coordinates directly and share the entry's
// table and argument slots. They return one vector without an output pointer.
const DEFINITION_PARAMETERS: [ValType; 4] =
    [ValType::V128, ValType::V128, ValType::I32, ValType::I32];

#[derive(Clone, Copy)]
pub(super) enum Abi {
    Linear { pages: u64 },
    Directory,
}

#[derive(Clone, Copy)]
pub(super) struct Target {
    pub(super) abi: Abi,
    pub(super) profile: SimdProfile,
}

/// One 128-bit Wasm lane value in a virtual `v128` local.
///
/// Proven canonical lane masks (every 32-bit lane is all-ones or all-zeros:
/// comparisons, [`crate::ir::lit::Lit::Mask`], mask-preserving bitwise ops
/// on two masks, and mask-conditioned blends of two masks) are tagged
/// [`Lane::Mask`]. That lets `open_arm` emit `i32x4.all_true` + `i32.eqz`
/// without `v128.not`, and lets [`SimdProfile::Relaxed`] lower
/// [`LaneOp::Blend`] to `i32x4.relaxed_laneselect`, while arbitrary word-level
/// masks keep bit-exact `v128.not` + `v128.any_true` and `v128.bitselect`.
#[derive(Clone, Copy)]
enum Lane {
    Vector(u32),
    Mask(u32),
}

impl Lane {
    fn local(self) -> u32 {
        match self {
            Self::Vector(id) | Self::Mask(id) => id,
        }
    }

    fn mask(self) -> Option<u32> {
        match self {
            Self::Mask(id) => Some(id),
            Self::Vector(_) => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Index(u32);
#[derive(Clone, Copy)]
enum Address {
    Arguments,
    Table { base: u32, last: u32 },
    Cursor(u32),
}
enum BackEdge {
    Sweep(Index),
    Columns(Index, u32),
    Fold(Lane, Vec<Lane>),
    Counted(Index, Vec<Lane>),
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
    destination: Destination,
    locals: Vec<ValType>,
    instructions: Vec<Instruction<'static>>,
}
impl Code {
    fn parameters(&self) -> u32 {
        match self.destination {
            Destination::Pixels => ENTRY_PARAMETERS.len() as u32,
            Destination::Return => DEFINITION_PARAMETERS.len() as u32,
        }
    }
    fn function(mut self) -> Function {
        self.compact_locals();
        self.push(End);
        let mut function = Function::new_with_locals_types(self.locals);
        for op in &self.instructions {
            function.instruction(op);
        }
        function
    }
    // Each virtual value has its own name during selection. A browser's
    // baseline compiler can reserve a stack slot per name, even for dead
    // values. Reuse slots of the same Wasm type after the final use, and
    // elide unread locals produced by `LocalSet(v); LocalGet(v)` folding.
    fn compact_locals(&mut self) {
        let parameters = self.parameters();
        let mut first = vec![usize::MAX; self.locals.len()];
        let mut last = vec![0; self.locals.len()];
        let mut reads = vec![false; self.locals.len()];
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
                LocalGet(i) | LocalSet(i) | LocalTee(i) if *i >= parameters => {
                    let v = (*i - parameters) as usize;
                    first[v] = pc;
                    last[v] = last[v].max(pc);
                    if matches!(op, LocalGet(_)) {
                        reads[v] = true;
                    }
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
        let mut write = 0;
        for pc in 0..self.instructions.len() {
            if matches!(self.instructions[pc], Loop(_)) {
                let (start, end) = loops.pop().expect("missing loop");
                assert_eq!(pc, start);
                active.push((start, end, Vec::<(usize, u32)>::new()));
            }
            if active.last().is_some_and(|(_, end, _)| *end == pc) {
                for (kind, slot) in active.pop().unwrap().2 {
                    free[kind].push(slot);
                }
            }
            if let Some(v) = match self.instructions[pc] {
                LocalGet(i) | LocalSet(i) | LocalTee(i) if i >= parameters => {
                    Some((i - parameters) as usize)
                }
                _ => None,
            } {
                if !reads[v] {
                    // Unread locals arise when `push` folded a dead
                    // `LocalSet(v); LocalGet(v)` into `LocalTee(v)` or when a
                    // terminal cursor write is never consumed.
                    if matches!(self.instructions[pc], LocalTee(_)) {
                        continue;
                    }
                    debug_assert!(matches!(self.instructions[pc], LocalSet(_)));
                    self.instructions[pc] = Drop;
                } else {
                    let ty = self.locals[v];
                    let kind = match ty {
                        ValType::V128 => 0,
                        ValType::I32 => 1,
                        _ => unreachable!("unexpected SIMD local"),
                    };
                    let pool = &mut free[kind];
                    if first[v] == pc {
                        names[v] = pool.pop().unwrap_or_else(|| {
                            let slot =
                                parameters + u32::try_from(slots.len()).expect("local overflow");
                            slots.push(ty);
                            slot
                        });
                    }
                    let slot = names[v];
                    match &mut self.instructions[pc] {
                        LocalGet(i) | LocalSet(i) | LocalTee(i) => *i = slot,
                        _ => unreachable!(),
                    }
                    if last[v] == pc {
                        if let Some((_, _, pending)) =
                            active.iter_mut().find(|(start, _, _)| first[v] < *start)
                        {
                            pending.push((kind, slot));
                        } else {
                            pool.push(slot);
                        }
                    }
                }
            }
            if write != pc {
                self.instructions.swap(write, pc);
            }
            write += 1;
        }
        self.instructions.truncate(write);
        self.locals = slots;
    }
    fn push(&mut self, op: Instruction<'static>) {
        // Adjacent `LocalSet(x); LocalGet(x)` folds to `LocalTee(x)` in one
        // pass; `compact_locals` then drops `LocalTee(x)` whenever `x` has no
        // remaining reads, leaving the value directly on the operand stack.
        if let LocalGet(i) = op
            && self.is_just_saved(i)
        {
            *self.instructions.last_mut().unwrap() = LocalTee(i);
            return;
        }
        self.instructions.push(op);
    }
    fn is_just_saved(&self, local: u32) -> bool {
        matches!(self.instructions.last(), Some(LocalSet(last)) if *last == local)
    }
    fn save(&mut self, ty: ValType) -> u32 {
        let id =
            self.parameters() + u32::try_from(self.locals.len()).expect("too many wasm locals");
        self.locals.push(ty);
        self.push(LocalSet(id));
        id
    }
    fn accumulators(&mut self, identities: &[Lane]) -> Vec<Lane> {
        identities
            .iter()
            .map(|identity| Lane::Vector(self.copy(identity.local(), ValType::V128)))
            .collect()
    }

    fn update_accumulators(&mut self, accs: &[Lane], sums: &[Lane]) {
        assert_eq!(accs.len(), sums.len(), "accumulator count mismatch");
        for (&acc, &sum) in accs.iter().zip(sums) {
            self.push(LocalGet(sum.local()));
            self.push(LocalSet(acc.local()));
        }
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
        Lane::Vector(self.save(ValType::V128))
    }
    fn mask(&mut self) -> Lane {
        Lane::Mask(self.save(ValType::V128))
    }
    fn index(&mut self) -> Index {
        Index(self.save(ValType::I32))
    }
    fn binary(&mut self, a: Lane, b: Lane, op: Instruction<'static>) {
        self.push(LocalGet(a.local()));
        self.push(LocalGet(b.local()));
        self.push(op);
    }
    fn commutative(&mut self, a: Lane, b: Lane, op: Instruction<'static>) {
        let (first, second) = if self.is_just_saved(b.local()) {
            (b, a)
        } else {
            (a, b)
        };
        self.binary(first, second, op);
    }
    fn compare(&mut self, op: CompareOp, a: Lane, b: Lane) {
        let instruction = |relation| match relation {
            Relation::Eq => F32x4Eq,
            Relation::Ne => F32x4Ne,
            Relation::Lt => F32x4Lt,
            Relation::Le => F32x4Le,
            Relation::Gt => F32x4Gt,
            Relation::Ge => F32x4Ge,
        };
        let relation = match op.comparison() {
            // Wasm has no comparison of magnitudes, so one is its meaning:
            // each operand's absolute value, then the relation.
            Comparison::Magnitudes(inequality) => {
                for lane in [a, b] {
                    self.push(LocalGet(lane.local()));
                    self.push(F32x4Abs);
                }
                self.push(instruction(inequality.into()));
                return;
            }
            Comparison::Values(relation) => relation,
        };
        let (first, second, relation) = if self.is_just_saved(b.local()) {
            let flipped = match relation {
                Relation::Eq => Relation::Eq,
                Relation::Ne => Relation::Ne,
                Relation::Lt => Relation::Gt,
                Relation::Le => Relation::Ge,
                Relation::Gt => Relation::Lt,
                Relation::Ge => Relation::Le,
            };
            (b, a, flipped)
        } else {
            (a, b, relation)
        };
        self.binary(first, second, instruction(relation));
    }
    fn read(&mut self, address: Address, index: Lane, width: u8) {
        let Address::Table { base, last } = address else {
            panic!("expected a table")
        };
        self.push(LocalGet(index.local()));
        self.push(I32x4TruncSatF32x4U);
        self.push(I32Const(last as i32));
        self.push(I32x4Splat);
        self.push(I32x4MinU);
        let indices = self.lane();
        let address = |c: &mut Code, lane| {
            c.push(LocalGet(indices.local()));
            c.push(I32x4ExtractLane(lane));
            c.push(I32Const(2));
            c.push(I32Shl);
            c.push(LocalGet(base));
            c.push(I32Add);
        };
        // `v128.load32_lane` pops `[addr: i32, vec: v128]`, so push tail
        // addresses deepest-first, splat lane 0, then fill lanes 1..width.
        for lane in (1..width).rev() {
            address(self, lane);
        }
        address(self, 0);
        self.push(V128Load32Splat(mem(0)));
        for lane in 1..width {
            self.push(V128Load32Lane {
                memarg: mem(0),
                lane,
            });
        }
    }
    /// The four words from the one lane 0 of `index` names, which legalization
    /// clamped to the first word of a row.
    fn table_row(&mut self, address: Address, index: Lane) {
        self.push(LocalGet(index.local()));
        self.push(I32x4TruncSatF32x4U);
        self.push(I32x4ExtractLane(0));
        self.load_batch(address);
    }
    /// Consume the first word index on the stack and push a full batch.
    fn load_batch(&mut self, address: Address) {
        let Address::Table { base, .. } = address else {
            panic!("expected a table")
        };
        self.push(I32Const(2));
        self.push(I32Shl);
        self.push(LocalGet(base));
        self.push(I32Add);
        self.push(V128Load(mem(0)));
    }
    /// Four columns of a bit matrix as a 16-byte table for `i8x16.swizzle`:
    /// entry `n` is the or of the bytes `c` of `word` with bit `c` of `n` set.
    fn union_columns(&mut self, word: Lane) {
        for col in 0..4u8 {
            self.push(LocalGet(word.local()));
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
        self.push(LocalGet(low.local()));
        self.push(LocalGet(x.local()));
        self.push(mask.clone());
        self.push(V128And);
        self.push(I8x16Swizzle);
        self.push(LocalGet(high.local()));
        self.push(LocalGet(x.local()));
        self.push(I32Const(NIBBLE_BITS));
        self.push(I32x4ShrU);
        self.push(mask);
        self.push(V128And);
        self.push(I8x16Swizzle);
        self.push(V128Or);
    }
    fn uniform(
        &mut self,
        address: Address,
        element: u64,
        linear_row_slot: Option<u64>,
    ) -> Result<(), CompileError> {
        if linear_row_slot == Some(element) {
            self.push(LocalGet(FIRST));
            self.push(F32ConvertI32U);
            self.push(F32x4Splat);
            self.push(vector([0.5; 4]));
            self.push(F32x4Add);
            return Ok(());
        }
        let offset = u32::try_from(element)
            .ok()
            .and_then(|v| v.checked_mul(4))
            .ok_or(CompileError::BudgetExceeded(
                "address offset exceeded backend reach",
            ))?;
        match address {
            Address::Arguments => self.push(LocalGet(ARGS)),
            _ => panic!("expected a uniform block"),
        }
        self.push(V128Load32Splat(mem(offset)));
        Ok(())
    }
}

#[derive(Default)]
enum Destination {
    #[default]
    Pixels,
    Return,
}
type Symbols = alloc::collections::BTreeMap<u64, u32>;

struct Simd<'a> {
    symbols: &'a Symbols,
    costs: &'a crate::ir::PlatformCostVector,
    code: &'a mut Code,
    abi: Abi,
    profile: SimdProfile,
    tables: &'a [(u32, u32)],
    width: u32,
    linear_row_slot: Option<u64>,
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

    fn cost_vector(&self) -> &crate::ir::PlatformCostVector {
        self.costs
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

    fn load_sweep(&mut self, base: Address, counter: Index) -> Result<Lane, CompileError> {
        self.code.push(LocalGet(counter.0));
        self.code.load_batch(base);
        Ok(self.code.lane())
    }

    fn lane(&mut self, op: LaneOp<Lane, Address>) -> Result<Lane, CompileError> {
        let c = &mut self.code;
        let profile = self.profile;
        match op {
            LaneOp::Const(v) => {
                c.push(vector([f32::from_bits(v.bits()); 4]));
                return Ok(match v {
                    crate::ir::lit::Lit::Mask(_) => c.mask(),
                    crate::ir::lit::Lit::Real(_) | crate::ir::lit::Lit::Int(_) => c.lane(),
                });
            }
            LaneOp::Lanes => c.push(vector([0., 1., 2., 3.])),
            LaneOp::Unary(op, v) => {
                if matches!(op, UnaryOp::Recip | UnaryOp::Rsqrt) {
                    c.push(vector([1.; 4]));
                }
                c.push(LocalGet(v.local()));
                let op = match op {
                    UnaryOp::Abs => F32x4Abs,
                    UnaryOp::Neg => F32x4Neg,
                    UnaryOp::Sqrt => F32x4Sqrt,
                    UnaryOp::Floor => F32x4Floor,
                    UnaryOp::Ceil => F32x4Ceil,
                    UnaryOp::Round => F32x4Nearest,
                    UnaryOp::TruncToInt => match profile {
                        SimdProfile::Baseline => I32x4TruncSatF32x4S,
                        SimdProfile::Relaxed => I32x4RelaxedTruncF32x4S,
                    },
                    UnaryOp::IntToFloat => F32x4ConvertI32x4S,
                    UnaryOp::Recip => F32x4Div,
                    UnaryOp::Rsqrt => {
                        c.push(F32x4Sqrt);
                        F32x4Div
                    }
                };
                c.push(op);
            }
            LaneOp::Binary(op, a, b) => {
                match op {
                    BinaryOp::Add => c.commutative(a, b, F32x4Add),
                    BinaryOp::Sub => c.binary(a, b, F32x4Sub),
                    // No instruction: the difference, then its magnitude.
                    BinaryOp::AbsDiff => {
                        c.binary(a, b, F32x4Sub);
                        c.push(F32x4Abs);
                    }
                    BinaryOp::Mul => c.commutative(a, b, F32x4Mul),
                    BinaryOp::Div => c.binary(a, b, F32x4Div),
                    BinaryOp::Min => c.binary(
                        a,
                        b,
                        match profile {
                            SimdProfile::Baseline => F32x4Min,
                            SimdProfile::Relaxed => F32x4RelaxedMin,
                        },
                    ),
                    BinaryOp::Max => c.binary(
                        a,
                        b,
                        match profile {
                            SimdProfile::Baseline => F32x4Max,
                            SimdProfile::Relaxed => F32x4RelaxedMax,
                        },
                    ),
                    BinaryOp::IAdd => c.commutative(a, b, I32x4Add),
                    BinaryOp::BitAnd => c.commutative(a, b, V128And),
                    BinaryOp::BitOr => c.commutative(a, b, V128Or),
                    BinaryOp::ISub => c.binary(a, b, I32x4Sub),
                    BinaryOp::IMul => c.commutative(a, b, I32x4Mul),
                    BinaryOp::IMin => c.commutative(a, b, I32x4MinS),
                    BinaryOp::IMax => c.commutative(a, b, I32x4MaxS),
                    BinaryOp::UMin => c.commutative(a, b, I32x4MinU),
                    BinaryOp::BitXor => c.commutative(a, b, V128Xor),
                }
                return Ok(if op.on_masks(a.mask(), b.mask()).is_some() {
                    c.mask()
                } else {
                    c.lane()
                });
            }
            LaneOp::Compare(op, a, b) => {
                c.compare(op, a, b);
                return Ok(c.mask());
            }
            LaneOp::Shift(op, a, n) => {
                c.push(LocalGet(a.local()));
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
                c.push(LocalGet(if_true.local()));
                c.push(LocalGet(if_false.local()));
                c.push(LocalGet(cond.local()));
                match (profile, cond) {
                    (SimdProfile::Relaxed, Lane::Mask(_)) => c.push(I32x4RelaxedLaneselect),
                    _ => c.push(V128Bitselect),
                }
                return Ok(match (cond, if_true, if_false) {
                    (Lane::Mask(_), Lane::Mask(_), Lane::Mask(_)) => c.mask(),
                    _ => c.lane(),
                });
            }
            LaneOp::MulAdd(a, b, d) => {
                let (first, second) = if c.is_just_saved(b.local()) {
                    (b, a)
                } else {
                    (a, b)
                };
                match profile {
                    SimdProfile::Baseline => {
                        c.binary(first, second, F32x4Mul);
                        c.push(LocalGet(d.local()));
                        c.push(F32x4Add);
                    }
                    SimdProfile::Relaxed => {
                        c.push(LocalGet(first.local()));
                        c.push(LocalGet(second.local()));
                        c.push(LocalGet(d.local()));
                        c.push(F32x4RelaxedMadd);
                    }
                }
            }
            LaneOp::NegMulAdd(a, b, d) => match profile {
                SimdProfile::Baseline => {
                    c.push(LocalGet(d.local()));
                    c.binary(a, b, F32x4Mul);
                    c.push(F32x4Sub);
                }
                SimdProfile::Relaxed => {
                    let (first, second) = if c.is_just_saved(b.local()) {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    c.push(LocalGet(first.local()));
                    c.push(LocalGet(second.local()));
                    c.push(LocalGet(d.local()));
                    c.push(F32x4RelaxedNmadd);
                }
            },
            LaneOp::BitAndNot(a, b) => {
                c.binary(a, b, V128AndNot);
                return Ok(match (a, b) {
                    (Lane::Mask(_), Lane::Mask(_)) => c.mask(),
                    _ => c.lane(),
                });
            }
            LaneOp::BitOrNot(a, b) => {
                c.push(LocalGet(a.local()));
                c.push(LocalGet(b.local()));
                c.push(V128Not);
                c.push(V128Or);
                return Ok(match (a, b) {
                    (Lane::Mask(_), Lane::Mask(_)) => c.mask(),
                    _ => c.lane(),
                });
            }
            LaneOp::Gather { base, index } => c.read(base, index, LANES as u8),
            LaneOp::Gather2D { .. } => crate::codegen::selection::not_native("a 2D gather"),
            LaneOp::Broadcast { base, index } => c.read(base, index, 1),
            LaneOp::LoadContiguous { base, index } | LaneOp::TableRow { base, index } => {
                c.table_row(base, index)
            }
            LaneOp::UnaryTranscendental(..) | LaneOp::BinaryTranscendental(..) => {
                crate::codegen::selection::not_native("a native transcendental")
            }
            LaneOp::Uniform { base, element } => c.uniform(base, element, self.linear_row_slot)?,
            LaneOp::SaturatingAdd(..) => crate::codegen::selection::not_native("a saturating add"),
            LaneOp::Dot(kind, ..) => {
                panic!("unlegalized {kind:?} byte dot product reached SIMD128")
            }
            LaneOp::MatrixRows { pair, m0, m1 } => panic!(
                "unlegalized {pair:?} matrix rows in SIMD128 locals {} and {}",
                m0.local(),
                m1.local()
            ),
            LaneOp::MatrixProduct { rows, x } => panic!(
                "unlegalized SIMD128 matrix product of locals {} and {}",
                rows.local(),
                x.local()
            ),
            LaneOp::LanewiseMatrixProduct { low, high, x } => panic!(
                "unlegalized SIMD128 lanewise product of locals {}, {} and {}",
                low.local(),
                high.local(),
                x.local()
            ),
            LaneOp::NibbleColumns(crate::codegen::program::NibbleJoin::Xor, _)
            | LaneOp::NibbleProduct {
                join: crate::codegen::program::NibbleJoin::Xor,
                ..
            } => crate::codegen::selection::not_native("XOR nibble tables"),
            LaneOp::NibbleColumns(crate::codegen::program::NibbleJoin::Or, word) => {
                c.union_columns(word)
            }
            LaneOp::NibbleProduct {
                join: crate::codegen::program::NibbleJoin::Or,
                low,
                high,
                x,
            } => c.union_product(low, high, x),
            LaneOp::Shuffle { table, x } => c.binary(table, x, I8x16Swizzle),
            LaneOp::Popcount(x) => {
                c.push(LocalGet(x.local()));
                c.push(I8x16Popcnt);
                c.push(I16x8ExtAddPairwiseI8x16U);
                c.push(I32x4ExtAddPairwiseI16x8U);
            }
        }
        Ok(c.lane())
    }
    fn argument(&mut self, axis: u8) -> Lane {
        assert!(axis < 2);
        Lane::Vector(axis.into())
    }
    fn call(&mut self, key: crate::ir::KernelKey, x: Lane, y: Lane) -> Result<Lane, CompileError> {
        let c = &mut self.code;
        for slot in [x.local(), y.local(), TABLES, ARGS] {
            c.push(LocalGet(slot));
        }
        c.push(Call(self.symbols[&key.bits()]));
        Ok(c.lane())
    }
    fn constant_is_rematerializable(&self) -> bool {
        false
    }
    fn open_arm(&mut self, _: Scope, cond: Lane, arm: IfArm) -> Result<(), CompileError> {
        let c = &mut self.code;
        c.push(LocalGet(cond.local()));
        match (arm, cond) {
            (IfArm::True, _) => c.push(V128AnyTrue),
            // A proven canonical lane mask holds only `0` or `0xFFFF_FFFF`,
            // so `!all_true` is exact without a vector `v128.not`.
            (IfArm::False, Lane::Mask(_)) => {
                c.push(I32x4AllTrue);
                c.push(I32Eqz);
            }
            // Arbitrary word masks may have mixed 0 and 1 bits inside a single
            // non-zero lane, so check for any zero bit directly.
            (IfArm::False, Lane::Vector(_)) => {
                c.push(V128Not);
                c.push(V128AnyTrue);
            }
        }
        c.push(If(BlockType::Empty));
        Ok(())
    }
    fn close_arm(&mut self, (): ()) {
        self.code.push(End);
    }
    fn begin_sweep(
        &mut self,
        scope: LoopScope,
        seed: Index,
    ) -> Result<(BackEdge, Index), CompileError> {
        let index = Index(self.code.copy(seed.0, ValType::I32));
        self.code.begin_loop(scope);
        Ok((BackEdge::Sweep(index), index))
    }
    fn output(&mut self, row: Index, seed: Index) -> Address {
        let c = &mut self.code;
        if matches!(c.destination, Destination::Return) {
            return Address::Cursor(seed.0);
        }
        c.push(LocalGet(OUT));
        c.push(LocalGet(row.0));
        c.push(I32Const(self.width as i32));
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
    ) -> Result<LoopHeader<BackEdge, Index, Address>, CompileError> {
        let index = Index(self.code.copy(seed.0, ValType::I32));
        let Address::Cursor(ptr) = self.output(row, seed) else {
            unreachable!("a pixel output address is a cursor")
        };
        let c = &mut self.code;
        c.begin_loop(scope);
        Ok(LoopHeader {
            head: BackEdge::Columns(index, ptr),
            counter: index,
            state: Address::Cursor(ptr),
        })
    }
    fn store(
        &mut self,
        address: Address,
        values: &[Lane],
        lanes: u32,
    ) -> Result<Address, CompileError> {
        let Address::Cursor(ptr) = address else {
            panic!("expected a pixel cursor")
        };
        let &[value] = values else {
            panic!("expected one SIMD batch")
        };
        let c = &mut self.code;
        if matches!(c.destination, Destination::Return) {
            c.push(LocalGet(value.local()));
            c.push(Return);
            return Ok(address);
        }
        if lanes == LANES {
            c.push(LocalGet(ptr));
            c.push(LocalGet(value.local()));
            c.push(V128Store(mem(0)));
        } else {
            for lane in 0..lanes {
                c.push(LocalGet(ptr));
                c.push(LocalGet(value.local()));
                c.push(V128Store32Lane {
                    memarg: mem(4 * lane),
                    lane: lane as u8,
                });
            }
        }
        c.push(LocalGet(ptr));
        c.push(I32Const((4 * lanes) as i32));
        c.push(I32Add);
        Ok(Address::Cursor(c.save(ValType::I32)))
    }
    fn repeat(
        &mut self,
        head: BackEdge,
        step: Index,
        limit: crate::codegen::selection::SweepEnd<Index, Lane>,
        cursor: Option<Address>,
    ) -> Result<(), CompileError> {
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
        use crate::codegen::selection::SweepEnd;
        c.push(LocalSet(index.0));
        match limit {
            SweepEnd::Fixed(end) => {
                c.push(LocalGet(index.0));
                c.push(LocalGet(end.0));
                c.push(I32LtU);
            }
            SweepEnd::Reached(done) => {
                c.push(LocalGet(done.local()));
                c.push(V128AnyTrue);
                c.push(I32Eqz);
            }
        }
        c.push(BrIf(0));
        c.push(End);
        Ok(())
    }
    fn begin_counted(
        &mut self,
        scope: LoopScope,
        start: Index,
        identities: &[Lane],
    ) -> Result<LoopHeader<BackEdge, Index, Vec<Lane>>, CompileError> {
        let c = &mut self.code;
        let index = Index(c.copy(start.0, ValType::I32));
        let accs = c.accumulators(identities);
        c.begin_loop(scope);
        Ok(LoopHeader {
            head: BackEdge::Counted(index, accs.clone()),
            counter: index,
            state: accs,
        })
    }

    fn fold_coordinate(&mut self, index: Index) -> Result<Lane, CompileError> {
        Ok(self.coordinate(index))
    }

    fn next_counted(
        &mut self,
        head: BackEdge,
        remaining: core::ops::Range<Index>,
        sums: &[Lane],
    ) -> Result<(), CompileError> {
        let BackEdge::Counted(index, accs) = head else {
            panic!("expected an integer reduction")
        };
        self.code.update_accumulators(&accs, sums);
        self.repeat(
            BackEdge::Sweep(index),
            remaining.start,
            crate::codegen::selection::SweepEnd::Fixed(remaining.end),
            None,
        )
    }

    fn begin_fold(
        &mut self,
        scope: LoopScope,
        start: Lane,
        identities: &[Lane],
    ) -> Result<LoopHeader<BackEdge, Lane, Vec<Lane>>, CompileError> {
        let c = &mut self.code;
        let index = Lane::Vector(c.copy(start.local(), ValType::V128));
        let accs = c.accumulators(identities);
        c.begin_loop(scope);
        Ok(LoopHeader {
            head: BackEdge::Fold(index, accs.clone()),
            counter: index,
            state: accs,
        })
    }
    fn next_fold(
        &mut self,
        head: BackEdge,
        done: Lane,
        step: Lane,
        sums: &[Lane],
    ) -> Result<(), CompileError> {
        let BackEdge::Fold(index, accs) = head else {
            panic!("expected a reduction")
        };
        let c = &mut self.code;
        c.push(LocalGet(step.local()));
        c.push(LocalSet(index.local()));
        c.update_accumulators(&accs, sums);
        c.push(LocalGet(done.local()));
        c.push(V128AnyTrue);
        c.push(I32Eqz);
        c.push(BrIf(0));
        c.push(End);
        Ok(())
    }
    fn finish(self, _: Vec<u64>) {}
}

/// The name every emitted module exports its one function under.
const ENTRY: &str = "collapse";

pub(super) fn pixels(
    term: Term<'_>,
    lattice: bounds::Axes,
    tables: &[(u32, u32)],
    target: Target,
    model: &crate::search::egraph::decision::SearchModel,
) -> Result<Vec<u8>, Error> {
    let Target { abi, profile } = target;
    let extent = lattice.extent();
    let [w, h] = extent;
    assert!(!extent.contains(&0), "invalid SIMD image");
    let mut code = Code::default();
    // The stripe ABI supplies the row interval dynamically. Its outer loop
    // calls the same single-row traversal with a different Y origin.
    let linear_arena;
    let (shape, pages, linear_row_slot, term) = match abi {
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
            let mut shifted = crate::ir::ExprArena::new();
            for &decl in term.env().uniforms.iter() {
                shifted.declare_uniform(decl);
            }
            for &decl in term.env().buffers.iter() {
                shifted.declare_buffer(decl);
            }
            let orig_root = shifted.splice_term(term);
            let row_slot =
                u64::try_from(shifted.uniforms().len()).expect("wasm uniform slot overflow");
            let row_id = shifted.declare_uniform(crate::ir::arena::UniformDecl {
                id: crate::ir::arena::UniformIdentity::mint(),
                default: None,
            });
            let x = shifted.push_var(0);
            let half = shifted.push_const(0.5);
            let x_center = shifted.push_binary(OpKind::Add, x, half);
            let y_center = shifted.push_uniform(row_id);
            let root = shifted.substitute_vars_with(orig_root, &[(0, x_center), (1, y_center)]);
            linear_arena = Some((shifted, root));
            let (arena, root) = linear_arena.as_ref().unwrap();
            ([w, 1], pages, Some(row_slot), arena.term(*root))
        }
        Abi::Directory => (extent, 0, None, term),
    };
    let rows = crate::codegen::schedule::Rows::independent(
        core::num::NonZeroU32::new(LANES).expect("SIMD lanes"),
        model,
    );
    let ready = rows.prepare(
        Native::from(Simd::NATIVE).with_lowering(LoweringTarget::WASM),
        term.into(),
        if matches!(abi, Abi::Directory) {
            lattice
        } else {
            bounds::fixed(shape)
        },
    )?;
    assert_eq!(
        ready.schedule.lanes(),
        LANES,
        "SIMD schedule width mismatch"
    );
    assert_eq!(ready.tables, tables.len(), "SIMD table ABI mismatch");
    let mut symbols = Symbols::new();
    let mut functions = Vec::new();
    for (key, (schedule, prices)) in ready.definitions {
        let mut body = Code {
            destination: Destination::Return,
            ..Code::default()
        };
        Select(Simd {
            symbols: &symbols,
            costs: prices.costs.platform_vector(),
            code: &mut body,
            abi,
            profile,
            tables,
            width: LANES,
            linear_row_slot: None,
        })
        .run(schedule)?;
        body.push(Unreachable);
        functions.push(body.function());
        let index = u32::try_from(functions.len()).expect("function index overflow");
        assert!(
            symbols.insert(key, index).is_none(),
            "duplicate Wasm definition"
        );
    }
    let target = Simd {
        symbols: &symbols,
        costs: ready.model.costs.platform_vector(),
        code: &mut code,
        abi,
        profile,
        tables,
        width: w,
        linear_row_slot,
    };
    Select(target).run(ready.schedule)?;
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
    let mut module = Module::new();
    let mut types = TypeSection::new();
    types.ty().function(ENTRY_PARAMETERS, []);
    if !functions.is_empty() {
        types.ty().function(DEFINITION_PARAMETERS, [ValType::V128]);
    }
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
    let mut signatures = FunctionSection::new();
    signatures.function(0);
    for _ in &functions {
        signatures.function(1);
    }
    module.section(&signatures);
    module.section(ExportSection::new().export(ENTRY, ExportKind::Func, 0));
    let mut bodies = CodeSection::new();
    bodies.function(&code.function());
    for f in functions {
        bodies.function(&f);
    }
    module.section(&bodies);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn price_guards_and_integer_reductions_for_both_module_abis() {
        use crate::ir::{
            ExprArena,
            fold::{Binder, Bound, Monoid},
        };
        use crate::search::egraph::decision::{Site, induction};
        use std::sync::{Arc, Mutex};
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let mask = a.push_binary(OpKind::Lt, x, y);
        let sum = a.push_binary(OpKind::Add, x, y);
        let left = a.push_ternary(OpKind::If, mask, sum, y);
        let times = a.push_binary(OpKind::Mul, x, y);
        let right = a.push_ternary(OpKind::If, mask, times, x);
        let guarded = a.push_binary(OpKind::Add, left, right);
        let slot = Binder::from_slot(0).unwrap();
        let i = a.push_var(slot.var());
        let body = a.push_binary(OpKind::Mul, i, x);
        let reduction =
            a.push_monoid_fold((Monoid::SUM, slot), [Bound::Lit(2), Bound::Lit(8)], body);
        let root = a.push_binary(OpKind::Add, guarded, reduction);
        let profile = SimdProfile::Baseline;
        for abi in [Abi::Directory, Abi::Linear { pages: 1 }] {
            let modules = [false, true].map(|integer| {
                let seen = Arc::new(Mutex::new(Vec::new()));
                let log = seen.clone();
                let mut model = profile
                    .search_model()
                    .reweighted([(("guards.separate", "tests"), 1)])
                    .unwrap()
                    .observe(move |row| log.lock().unwrap().push(row.site));
                let charge = |expensive| induction::Weights {
                    setup: u32::from(expensive),
                    ..induction::Weights::ZERO
                };
                model.induction = induction::Matrix {
                    sample: charge(integer),
                    index: charge(!integer),
                };
                let bytes = pixels(
                    a.term(root),
                    bounds::fixed([8, 2]),
                    &[],
                    Target { abi, profile },
                    &model,
                )
                .unwrap();
                let events = seen.lock().unwrap();
                for site in [
                    Site::JoinGuards,
                    Site::SeparateGuards,
                    Site::IndexCounter,
                    Site::SampleCounter,
                ] {
                    assert!(
                        events.contains(&site),
                        "missing decision {site:?} in {events:?}"
                    );
                }
                bytes
            });
            assert_ne!(
                modules[0], modules[1],
                "counter prices must change the emitted loop"
            );
        }
    }

    #[test]
    fn simd_profile_invariants_and_relaxed_mul_add_cost() {
        use crate::ir::PlatformCostVector;

        assert_eq!(SimdProfile::default(), SimdProfile::Baseline);
        assert_eq!(SimdProfile::from_probe_flag(0), SimdProfile::Baseline);
        assert_eq!(SimdProfile::from_probe_flag(1), SimdProfile::Relaxed);
        assert_eq!(SimdProfile::from_probe_flag(u32::MAX), SimdProfile::Relaxed);

        for profile in SimdProfile::ALL {
            let vec = profile.cost_vector();
            let model = profile.cost_model();
            let search = profile.search_model();
            assert_eq!(model.platform_vector(), vec);
            assert_eq!(search.costs.platform_vector(), vec);
            assert!(vec.branch_cycles() > 0);
            for op in OpKind::all() {
                if PlatformCostVector::is_priced_real_op(op) {
                    assert!(vec.op_cost(op) > 0, "{profile:?} {op:?}");
                } else {
                    assert_eq!(vec.op_cost(op), 0, "{profile:?} {op:?}");
                }
            }
        }
        assert!(
            SimdProfile::Relaxed.cost_vector().op_cost(OpKind::MulAdd)
                < SimdProfile::Baseline.cost_vector().op_cost(OpKind::MulAdd)
        );
    }

    #[test]
    fn push_and_compact_elide_single_use_locals_and_keep_multi_use() {
        let mut code = Code::default();
        // Chain of two dead single-use temporaries: both `LocalSet; LocalGet`
        // pairs fold to `LocalTee` and drop completely during compaction.
        code.push(vector([1., 2., 3., 4.]));
        let t0 = code.lane();
        code.push(LocalGet(t0.local()));
        code.push(F32x4Sqrt);
        let t1 = code.lane();
        code.push(LocalGet(t1.local()));
        code.push(F32x4Floor);
        // Unread terminal `LocalSet` turns into `Drop` with zero slots.
        let _dead = code.lane();

        code.compact_locals();

        assert!(
            code.locals.is_empty(),
            "single-use chain should allocate 0 locals, got {:?}",
            code.locals
        );
        assert!(
            !code
                .instructions
                .iter()
                .any(|op| matches!(op, LocalGet(_) | LocalSet(_) | LocalTee(_))),
            "single-use chain should emit no local ops"
        );
        assert!(matches!(code.instructions.last(), Some(Drop)));
    }

    #[test]
    fn push_and_compact_preserve_multi_use_tee_and_loop_and_if_liveness() {
        let mut code = Code::default();
        // Multi-use value defined before a loop and read inside it.
        code.push(vector([2.; 4]));
        let outer = code.lane();
        // Immediate first read folds to `LocalTee`, second read inside loop
        // keeps `outer` live until the loop exits.
        code.push(LocalGet(outer.local()));
        code.push(F32x4Neg);
        let _discard = code.lane();

        code.push(Loop(BlockType::Empty));
        // Single-use temp inside loop is elided.
        code.push(LocalGet(outer.local()));
        code.push(F32x4Abs);
        let inner_dead = code.lane();
        code.push(LocalGet(inner_dead.local()));
        // Guarded `If` arm writes a value read after `End`: must keep a slot
        // distinct from `outer` while inside the loop.
        code.push(V128AnyTrue);
        code.push(If(BlockType::Empty));
        code.push(LocalGet(outer.local()));
        let from_if = code.lane();
        code.push(End);
        code.push(LocalGet(from_if.local()));
        code.push(Drop);
        // An entry parameter folds to `LocalTee` and is never elided.
        code.push(I32Const(1));
        code.push(LocalSet(FIRST));
        code.push(LocalGet(FIRST));
        code.push(BrIf(0));
        code.push(End);

        code.compact_locals();

        // `outer` and `from_if` must occupy two distinct v128 slots because
        // `outer` stays live across the back edge of the loop.
        assert_eq!(code.locals, vec![ValType::V128, ValType::V128]);
        assert!(
            code.instructions
                .iter()
                .any(|op| matches!(op, LocalTee(FIRST))),
            "parameter LocalSet+LocalGet must fold to LocalTee(FIRST) and stay"
        );
        let outer_slot = code
            .instructions
            .iter()
            .find_map(|op| match *op {
                LocalTee(slot) if slot >= ENTRY_PARAMETERS.len() as u32 => Some(slot),
                _ => None,
            })
            .expect("multi-use outer value should use LocalTee");
        let if_slot = code
            .instructions
            .iter()
            .find_map(|op| match *op {
                LocalSet(slot) if slot >= ENTRY_PARAMETERS.len() as u32 => Some(slot),
                _ => None,
            })
            .expect("cross-If value should keep its LocalSet");
        assert_ne!(
            outer_slot, if_slot,
            "inner local must not clobber outer loop-carried local"
        );
    }

    #[test]
    fn commutative_and_compare_ops_forward_rhs_without_extra_local() {
        let mut code = Code::default();
        code.push(vector([1.; 4]));
        let lhs = code.lane();
        code.push(vector([2.; 4]));
        let rhs = code.lane();
        // `rhs` is on top of stack (`LocalSet(rhs)`), so `commutative` pushes
        // `rhs` first, folding `LocalSet(rhs); LocalGet(rhs)` and eliding `rhs`.
        code.commutative(lhs, rhs, F32x4Add);
        let sum = code.lane();
        // `sum` is on top of stack; `compare(Lt, lhs, sum)` flips to `Gt(sum, lhs)`
        // and elides `sum`.
        code.compare(CompareOp::Lt, lhs, sum);
        code.push(Drop);

        code.compact_locals();

        // Only `lhs` (used twice) needs a local slot; `rhs` and `sum` stay on stack.
        assert_eq!(code.locals, vec![ValType::V128]);
        assert!(code.instructions.iter().any(|op| matches!(op, F32x4Gt)));
        assert!(!code.instructions.iter().any(|op| matches!(op, F32x4Lt)));
    }

    #[test]
    fn a_grid_read_indexes_v128_load_with_the_integer_column() {
        use crate::ir::arena::{BufferDecl, BufferIdentity, ExprArena};

        let mut a = ExprArena::new();
        let width = 2 * LANES;
        let buf = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width,
            height: 1,
        });
        let x = a.push_var(0);
        let half = a.push_const(0.5);
        let x_center = a.push_binary(OpKind::Add, x, half);
        let zero = a.push_const(0.);
        let root = a.push_gather(buf, x_center, zero);
        for profile in SimdProfile::ALL {
            let mut code = Code::default();
            let target = Simd {
                symbols: &Symbols::new(),
                costs: profile.cost_vector(),
                code: &mut code,
                abi: Abi::Directory,
                profile,
                tables: &[(0, width)],
                width,
                linear_row_slot: None,
            };
            crate::codegen::schedule::schedule_for_batches(
                bounds::fixed([width, 1]),
                LANES,
                Native::from(Simd::NATIVE).with_lowering(LoweringTarget::WASM),
                profile.search_model(),
            )
            .then(Select(target))
            .run(a.term(root))
            .expect("select a pixel-center grid read");
            assert!(code.instructions.iter().any(|op| matches!(op, V128Load(_))));
            assert!(
                !code
                    .instructions
                    .iter()
                    .any(|op| matches!(op, I32x4TruncSatF32x4U | F32ConvertI32U | F32x4Floor))
            );
        }
    }

    #[test]
    fn emitted_instruction_stream_has_no_redundant_local_set_get_pairs() {
        use crate::ir::{ExprArena, OpKind};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c1 = a.push_const(1.0);
        let c2 = a.push_const(2.0);
        let c3 = a.push_const(3.0);
        let s1 = a.push_binary(OpKind::Add, x, c1);
        let s2 = a.push_binary(OpKind::Mul, s1, c2);
        let s3 = a.push_binary(OpKind::Sub, s2, c3);
        let s4 = a.push_unary(OpKind::Sqrt, s3);
        let s5 = a.push_unary(OpKind::Floor, s4);
        let cond = a.push_binary(OpKind::Lt, x, y);
        let root = a.push_ternary(OpKind::If, cond, s5, y);

        for profile in SimdProfile::ALL {
            let mut code = Code::default();
            let target = Simd {
                symbols: &Symbols::new(),
                costs: profile.cost_vector(),
                code: &mut code,
                abi: Abi::Directory,
                profile,
                tables: &[],
                width: 7,
                linear_row_slot: None,
            };
            crate::codegen::schedule::schedule_for_batches(
                bounds::fixed([7, 2]),
                LANES,
                Native::from(Simd::NATIVE).with_lowering(LoweringTarget::WASM),
                profile.search_model(),
            )
            .then(Select(target))
            .run(a.term(root))
            .unwrap();
            code.compact_locals();

            assert!(
                !code
                    .instructions
                    .windows(2)
                    .any(|w| matches!(w, [LocalSet(dst), LocalGet(src)] if dst == src)),
                "{profile:?}: found unelided LocalSet(k); LocalGet(k) pair"
            );
            // Verify the chain's intermediates stayed on the operand stack
            // (`F32x4Sqrt` flows straight into `F32x4Floor` with no local traffic).
            assert!(
                code.instructions
                    .windows(2)
                    .any(|w| matches!(w, [F32x4Sqrt, F32x4Floor])),
                "{profile:?}: expected F32x4Sqrt to feed F32x4Floor directly on operand stack"
            );
        }
    }

    #[test]
    fn wasm_atan2_uses_exact_div_without_reciprocal_one_splat() {
        use crate::ir::{ExprArena, OpKind};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let root = a.push_binary(OpKind::Atan2, y, x);
        let one_bits = i128::from_le_bytes(
            [1.0f32; 4]
                .map(f32::to_le_bytes)
                .as_flattened()
                .try_into()
                .unwrap(),
        );

        for profile in SimdProfile::ALL {
            let mut code = Code::default();
            let target = Simd {
                symbols: &Symbols::new(),
                costs: profile.cost_vector(),
                code: &mut code,
                abi: Abi::Directory,
                profile,
                tables: &[],
                width: 4,
                linear_row_slot: None,
            };
            crate::codegen::schedule::schedule_for_batches(
                bounds::fixed([4, 1]),
                LANES,
                Native::from(Simd::NATIVE).with_lowering(LoweringTarget::WASM),
                profile.search_model(),
            )
            .then(Select(target))
            .run(a.term(root))
            .unwrap();
            code.compact_locals();

            let div_count = code
                .instructions
                .iter()
                .filter(|op| matches!(op, F32x4Div))
                .count();
            assert_eq!(
                div_count, 2,
                "{profile:?}: atan2 should emit two direct f32x4.div ratios (x/y and y/x)"
            );
            assert!(
                !code
                    .instructions
                    .windows(3)
                    .any(|w| matches!(w, [V128Const(bits), _, F32x4Div] if *bits == one_bits)),
                "{profile:?}: atan2 must not emit 1.0 / d reciprocal divisions"
            );
        }
    }
}
