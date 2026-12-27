//! Sibling gather index coalescing.
//!
//! Invoked by [`super::lower::arena_to_schedule`] when lowering `RawGather`
//! nodes:
//! - A lane-uniform index lowers to [`ScheduledOp::Broadcast`].
//! - Non-uniform gathers sharing a common base plus small integer offsets
//!   (`base + k`, or `row + clamp(cx + k, 0, max_col)`) convert the shared base
//!   once via `TruncToInt` and derive sibling indices with integer
//!   `IAdd`/`IMax`/`IMin`, lowering to [`ScheduledOp::GatherInt`].
//! - All other non-uniform gathers lower to [`ScheduledOp::Gather`].

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_ir::fold::Binder;
use pixelflow_ir::kind::OpKind;
use pixelflow_ir::passes::is_integer_valued;
use pixelflow_ir::variance::Variance;
use pixelflow_ir::{ExprData, Lit, Node, SideTable};

use super::lattice::Traversal;
use super::{BinaryOp, Def, ScheduledOp, UnaryOp, ValueId};

/// Maximum `f32` exact integer magnitude (`2^24`).
const MAX_EXACT_F32_INT: f32 = 16_777_216.0;
/// Same bound as `i64` for exact range checks before float pre-clamping.
const MAX_EXACT_F32_INT_I64: i64 = 16_777_216;

/// Pattern matched for sibling gather index coalescing.
#[derive(Clone, Copy, Debug)]
enum CoalescePattern {
    /// `base + k` (where `base` is integer-valued when `k != 0`).
    DirectOffset { base: ExprId, offset: i32 },
    /// `row + clamp(cx + k, 0, max_col)` where `row` and `cx` are integer-valued.
    ClampedRowCol {
        row: ExprId,
        cx: ExprId,
        offset: i32,
        max_col: i32,
    },
}

/// Aggregated sibling statistics for a shared clamped column base `cx`.
///
/// Pre-clamping `cx` in float to `[min_lo, max_hi]` before `TruncToInt`
/// preserves exact clamping semantics for every sibling `(offset, max_col)`
/// even when `cx` is outside `i32` range (e.g. `2^31`, `±1e10`, `±inf`):
/// - `cx <= -offset` clamps to `min_lo <= -offset`, so `cx_int + offset <= 0` -> `0`;
/// - `cx >= max_col - offset` clamps to `max_hi >= max_col - offset`, so
///   `cx_int + offset >= max_col` -> `max_col`;
/// - interior values stay exact and `cx_int + offset` never overflows `i32`.
#[derive(Clone, Copy, Debug)]
struct ClampedCxRange {
    count: u32,
    min_lo: i64,
    max_hi: i64,
}

impl ClampedCxRange {
    fn new(offset: i32, max_col: i32) -> Self {
        let off = i64::from(offset);
        Self {
            count: 1,
            min_lo: -off,
            max_hi: i64::from(max_col) - off,
        }
    }

    fn record(&mut self, offset: i32, max_col: i32) {
        let off = i64::from(offset);
        self.count += 1;
        self.min_lo = self.min_lo.min(-off);
        self.max_hi = self.max_hi.max(i64::from(max_col) - off);
    }

    fn fits_exact_f32(self) -> bool {
        self.min_lo.abs() <= MAX_EXACT_F32_INT_I64 && self.max_hi.abs() <= MAX_EXACT_F32_INT_I64
    }
}

/// Shared-base gather analysis computed once per [`super::lower::arena_to_schedule`]
/// call, plus memo tables for deduplicating `TruncToInt` conversions across
/// sibling gathers.
pub(super) struct GatherAnalyzer<'a> {
    arena: &'a ExprArena,
    variance: &'a SideTable<Variance>,
    lane: Option<Binder>,
    lanes: u32,
    shared_direct: BTreeMap<ExprId, u32>,
    shared_clamped_cx: BTreeMap<ExprId, ClampedCxRange>,
    trunc_memo: BTreeMap<ValueId, ValueId>,
    clamped_cx_memo: BTreeMap<ExprId, ValueId>,
}

/// Schedule emitter passed into [`GatherAnalyzer::lower_gather`].
pub(super) struct ScheduleEmitter<'a> {
    pub(super) schedule: &'a mut Vec<Def>,
    pub(super) next_id: &'a mut u64,
    pub(super) id_map: &'a SideTable<ValueId>,
}

impl ScheduleEmitter<'_> {
    fn define(&mut self, op: ScheduledOp, variance: Variance) -> ValueId {
        let value = ValueId(*self.next_id);
        *self.next_id += 1;
        self.schedule.push(Def {
            value,
            op,
            variance,
        });
        value
    }

    fn map(&self, arena: &ExprArena, id: ExprId) -> ValueId {
        let mapped = self.id_map[arena.at(id)];
        assert!(
            mapped.0 != u64::MAX,
            "gather lowering: node {id:?} not yet mapped"
        );
        mapped
    }
}

impl<'a> GatherAnalyzer<'a> {
    /// Construct a gather analyzer for `arena` and `traversal`.
    pub(super) fn new(
        arena: &'a ExprArena,
        variance: &'a SideTable<Variance>,
        traversal: Option<&'a Traversal>,
    ) -> Self {
        Self {
            arena,
            variance,
            lane: traversal.map(|t| t.lane),
            lanes: traversal.map_or(1, |t| t.lanes),
            shared_direct: BTreeMap::new(),
            shared_clamped_cx: BTreeMap::new(),
            trunc_memo: BTreeMap::new(),
            clamped_cx_memo: BTreeMap::new(),
        }
    }

    /// Analyze all reachable `RawGather` nodes in `arena` for shared gather
    /// bases, skipping any node that `skip_contiguous` lowers to
    /// [`ScheduledOp::LoadContiguous`].
    pub(super) fn scan_reachable(
        &mut self,
        reachable: &SideTable<bool>,
        mut skip_contiguous: impl FnMut(pixelflow_ir::arena::BufferId, Node<'a, ExprData>) -> bool,
    ) {
        if self.lanes <= 1 {
            return;
        }
        for n in self.arena.dag().iter().filter(|&n| reachable[n]) {
            let kids = n.kids();
            let (ExprData::Op(OpKind::RawGather), &[buf, idx]) = (n.get(), &*kids) else {
                continue;
            };
            if self
                .lane
                .is_some_and(|l| self.variance[idx].is_invariant_in(l.var()))
            {
                continue;
            }
            if let ExprData::Buffer(buf_id) = *buf
                && skip_contiguous(buf_id, idx)
            {
                continue;
            }
            let idx_id = self.arena.id_of(idx);
            if let Some(CoalescePattern::ClampedRowCol {
                cx,
                offset,
                max_col,
                ..
            }) = match_clamped_row_col(self.arena, idx_id)
            {
                self.shared_clamped_cx
                    .entry(cx)
                    .and_modify(|range| range.record(offset, max_col))
                    .or_insert_with(|| ClampedCxRange::new(offset, max_col));
            }
            if let Some(CoalescePattern::DirectOffset { base, .. }) =
                match_direct_offset(self.arena, idx_id)
            {
                *self.shared_direct.entry(base).or_insert(0) += 1;
            }
        }
    }

    /// Lower one `RawGather(buf, idx)` node into a [`ScheduledOp`], emitting
    /// any supporting definitions into `emit`.
    pub(super) fn lower_gather(
        &mut self,
        emit: &mut ScheduleEmitter<'_>,
        buf: Node<'a, ExprData>,
        idx: Node<'a, ExprData>,
    ) -> ScheduledOp {
        assert!(
            matches!(*buf, ExprData::Buffer(_)),
            "RawGather's first child must be a Buffer leaf, got {:?}",
            *buf
        );
        let buf_val = emit.id_map[buf];
        let idx_val = emit.id_map[idx];
        if self
            .lane
            .is_some_and(|l| self.variance[idx].is_invariant_in(l.var()))
        {
            return ScheduledOp::Broadcast(idx_val, buf_val);
        }
        if self.lanes <= 1 {
            return ScheduledOp::Gather(idx_val, buf_val);
        }

        let idx_id = self.arena.id_of(idx);
        let idx_var = self.variance[idx];

        if let Some(CoalescePattern::ClampedRowCol {
            row,
            cx,
            offset,
            max_col,
        }) = match_clamped_row_col(self.arena, idx_id)
            && let Some(&range) = self.shared_clamped_cx.get(&cx)
            && range.count >= 2
            && range.fits_exact_f32()
        {
            let row_int = self.trunc_to_int(emit, row);
            let cx_int = self.clamped_trunc_to_int(emit, cx, range);
            let cx_var = self.variance[self.arena.at(cx)];
            let shifted = if offset == 0 {
                cx_int
            } else {
                let k = emit.define(ScheduledOp::Const(Lit::Int(offset)), Variance::CONST);
                emit.define(ScheduledOp::Binary(BinaryOp::IAdd, cx_int, k), cx_var)
            };
            let zero = emit.define(ScheduledOp::Const(Lit::Int(0)), Variance::CONST);
            let at_least = emit.define(ScheduledOp::Binary(BinaryOp::IMax, shifted, zero), cx_var);
            let upper = emit.define(ScheduledOp::Const(Lit::Int(max_col)), Variance::CONST);
            let clamped = emit.define(ScheduledOp::Binary(BinaryOp::IMin, at_least, upper), cx_var);
            let linear = emit.define(
                ScheduledOp::Binary(BinaryOp::IAdd, row_int, clamped),
                idx_var,
            );
            return ScheduledOp::GatherInt(linear, buf_val);
        }

        if let Some(CoalescePattern::DirectOffset { base, offset }) =
            match_direct_offset(self.arena, idx_id)
            && self.shared_direct.get(&base).copied().unwrap_or(0) >= 2
        {
            let base_int = self.trunc_to_int(emit, base);
            let int_idx = if offset == 0 {
                base_int
            } else {
                let k = emit.define(ScheduledOp::Const(Lit::Int(offset)), Variance::CONST);
                emit.define(ScheduledOp::Binary(BinaryOp::IAdd, base_int, k), idx_var)
            };
            return ScheduledOp::GatherInt(int_idx, buf_val);
        }

        ScheduledOp::Gather(idx_val, buf_val)
    }

    fn trunc_to_int(&mut self, emit: &mut ScheduleEmitter<'_>, id: ExprId) -> ValueId {
        let src = emit.map(self.arena, id);
        if let Some(&cached) = self.trunc_memo.get(&src) {
            return cached;
        }
        let var = self.variance[self.arena.at(id)];
        let res = emit.define(ScheduledOp::Unary(UnaryOp::TruncToInt, src), var);
        self.trunc_memo.insert(src, res);
        res
    }

    /// Pre-clamp shared column `cx` in float to `[range.min_lo, range.max_hi]`
    /// before converting once via `TruncToInt`, so out-of-range floats (`±inf`,
    /// `±1e10`, `2^31`) clamp to the right edge without overflowing `i32`.
    fn clamped_trunc_to_int(
        &mut self,
        emit: &mut ScheduleEmitter<'_>,
        cx: ExprId,
        range: ClampedCxRange,
    ) -> ValueId {
        if let Some(&cached) = self.clamped_cx_memo.get(&cx) {
            return cached;
        }
        let src = emit.map(self.arena, cx);
        let var = self.variance[self.arena.at(cx)];
        let lo = emit.define(
            ScheduledOp::Const(Lit::Real(range.min_lo as f32)),
            Variance::CONST,
        );
        let at_least = emit.define(ScheduledOp::Binary(BinaryOp::Max, src, lo), var);
        let hi = emit.define(
            ScheduledOp::Const(Lit::Real(range.max_hi as f32)),
            Variance::CONST,
        );
        let clamped = emit.define(ScheduledOp::Binary(BinaryOp::Min, at_least, hi), var);
        let res = emit.define(ScheduledOp::Unary(UnaryOp::TruncToInt, clamped), var);
        self.clamped_cx_memo.insert(cx, res);
        res
    }
}

fn exact_i32_const(arena: &ExprArena, id: ExprId) -> Option<i32> {
    match *arena.at(id) {
        ExprData::Const(Lit::Real(v))
            if v.is_finite() && v.fract() == 0.0 && v.abs() < MAX_EXACT_F32_INT =>
        {
            Some(v as i32)
        }
        _ => None,
    }
}

fn split_int_offset(arena: &ExprArena, id: ExprId) -> (ExprId, i32) {
    let node = arena.at(id);
    let kids = node.kids();
    if let (ExprData::Op(OpKind::Add), &[a, b]) = (node.get(), &*kids) {
        let (aid, bid) = (arena.id_of(a), arena.id_of(b));
        if let Some(k) = exact_i32_const(arena, bid) {
            return (aid, k);
        }
        if let Some(k) = exact_i32_const(arena, aid) {
            return (bid, k);
        }
    }
    (id, 0)
}

fn match_direct_offset(arena: &ExprArena, idx: ExprId) -> Option<CoalescePattern> {
    let (base, offset) = split_int_offset(arena, idx);
    if offset == 0 || is_integer_valued(arena, base) {
        Some(CoalescePattern::DirectOffset { base, offset })
    } else {
        None
    }
}

fn match_clamped_col(arena: &ExprArena, col: ExprId) -> Option<(ExprId, i32, i32)> {
    let node = arena.at(col);
    let kids = node.kids();
    let (ExprData::Op(OpKind::Min), &[a, b]) = (node.get(), &*kids) else {
        return None;
    };
    let (aid, bid) = (arena.id_of(a), arena.id_of(b));
    let (inner_max, max_col) = if let Some(k) = exact_i32_const(arena, bid) {
        (aid, k)
    } else {
        let k = exact_i32_const(arena, aid)?;
        (bid, k)
    };
    if max_col < 0 {
        return None;
    }
    let max_node = arena.at(inner_max);
    let max_kids = max_node.kids();
    let (ExprData::Op(OpKind::Max), &[ma, mb]) = (max_node.get(), &*max_kids) else {
        return None;
    };
    let (maid, mbid) = (arena.id_of(ma), arena.id_of(mb));
    let raw_col = if exact_i32_const(arena, mbid) == Some(0) {
        maid
    } else if exact_i32_const(arena, maid) == Some(0) {
        mbid
    } else {
        return None;
    };
    let (cx, offset) = split_int_offset(arena, raw_col);
    if !is_integer_valued(arena, cx) {
        return None;
    }
    Some((cx, offset, max_col))
}

fn match_clamped_row_col(arena: &ExprArena, idx: ExprId) -> Option<CoalescePattern> {
    let node = arena.at(idx);
    let kids = node.kids();
    let (ExprData::Op(OpKind::Add), &[a, b]) = (node.get(), &*kids) else {
        return None;
    };
    let (aid, bid) = (arena.id_of(a), arena.id_of(b));
    if let Some((cx, offset, max_col)) = match_clamped_col(arena, bid)
        && is_integer_valued(arena, aid)
    {
        return Some(CoalescePattern::ClampedRowCol {
            row: aid,
            cx,
            offset,
            max_col,
        });
    }
    if let Some((cx, offset, max_col)) = match_clamped_col(arena, aid)
        && is_integer_valued(arena, bid)
    {
        return Some(CoalescePattern::ClampedRowCol {
            row: bid,
            cx,
            offset,
            max_col,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::lattice::{Coordinates, SweepOrder};
    use super::super::lower::arena_to_schedule;
    use super::super::{BinaryOp, ScheduledOp, UnaryOp, XorLayout};
    use super::*;
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity, UniformId};

    const RAW_ORIGIN: [UniformId; 2] = [UniformId(0), UniformId(1)];

    fn make_traversal(width: u32, height: u32, lanes: u32) -> Traversal {
        Traversal {
            order: SweepOrder::Rows,
            coordinates: Coordinates::Flat,
            fixed_origin: None,
            row: Binder::from_slot(0).expect("slot 0"),
            col: Binder::from_slot(1).expect("slot 1"),
            lane: Binder::from_slot(2).expect("slot 2"),
            extent: [width, height],
            lanes,
        }
    }

    #[test]
    fn unshared_non_uniform_gather_stays_gather() {
        let t = make_traversal(32, 4, 8);
        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 64,
            height: 4,
        });
        let buf = a.push_buffer(buf_id);
        let lane = a.push_var(t.lane.var());
        let two = a.push_const(2.0);
        let strided = a.push_binary(OpKind::Mul, lane, two);
        let root = a.push_binary(OpKind::RawGather, buf, strided);

        let (schedule, _) = arena_to_schedule(&a, root, RAW_ORIGIN, Some(&t), XorLayout::Rows);
        assert!(
            schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::Gather(..))),
            "expected Gather for unshared non-uniform index"
        );
        assert!(
            !schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::GatherInt(..))),
            "unshared gather should not emit GatherInt"
        );
    }

    #[test]
    fn sibling_gathers_with_constant_offsets_coalesce_trunc_to_int() {
        let t = make_traversal(32, 4, 8);
        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 320,
            height: 4,
        });
        let buf = a.push_buffer(buf_id);
        let lane = a.push_var(t.lane.var());
        let stride = a.push_const(10.0);
        let mul = a.push_binary(OpKind::Mul, lane, stride);
        let base = a.push_unary(OpKind::Floor, mul);
        let k1 = a.push_const(1.0);
        let k2 = a.push_const(2.0);
        let idx1 = a.push_binary(OpKind::Add, base, k1);
        let idx2 = a.push_binary(OpKind::Add, base, k2);

        let g0 = a.push_binary(OpKind::RawGather, buf, base);
        let g1 = a.push_binary(OpKind::RawGather, buf, idx1);
        let g2 = a.push_binary(OpKind::RawGather, buf, idx2);
        let sum01 = a.push_binary(OpKind::Add, g0, g1);
        let root = a.push_binary(OpKind::Add, sum01, g2);

        let (schedule, _) = arena_to_schedule(&a, root, RAW_ORIGIN, Some(&t), XorLayout::Rows);
        let truncs = schedule
            .iter()
            .filter(|d| matches!(d.op, ScheduledOp::Unary(UnaryOp::TruncToInt, _)))
            .count();
        let iadds = schedule
            .iter()
            .filter(|d| matches!(d.op, ScheduledOp::Binary(BinaryOp::IAdd, ..)))
            .count();
        let gather_ints = schedule
            .iter()
            .filter(|d| matches!(d.op, ScheduledOp::GatherInt(..)))
            .count();
        assert_eq!(truncs, 1, "shared base should convert once with TruncToInt");
        assert_eq!(iadds, 2, "two offset siblings should use integer IAdd");
        assert_eq!(
            gather_ints, 3,
            "all three sibling gathers should lower to GatherInt"
        );
    }

    #[test]
    fn sibling_clamped_row_col_gathers_coalesce_trunc_to_int() {
        let t = make_traversal(32, 4, 8);
        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 32,
            height: 4,
        });
        let buf = a.push_buffer(buf_id);
        let row = a.push_var(t.row.var());
        let width = a.push_const(32.0);
        let row_floor = a.push_unary(OpKind::Floor, row);
        let row_off = a.push_binary(OpKind::Mul, row_floor, width);
        let lane = a.push_var(t.lane.var());
        let scale = a.push_const(1.5);
        let scaled = a.push_binary(OpKind::Mul, lane, scale);
        let cx = a.push_unary(OpKind::Floor, scaled);
        let zero = a.push_const(0.0);
        let max_col = a.push_const(31.0);
        let one = a.push_const(1.0);

        let cx_lo = a.push_binary(OpKind::Max, cx, zero);
        let c0 = a.push_binary(OpKind::Min, cx_lo, max_col);
        let cx1 = a.push_binary(OpKind::Add, cx, one);
        let cx1_lo = a.push_binary(OpKind::Max, cx1, zero);
        let c1 = a.push_binary(OpKind::Min, cx1_lo, max_col);
        let idx0 = a.push_binary(OpKind::Add, row_off, c0);
        let idx1 = a.push_binary(OpKind::Add, row_off, c1);

        let g0 = a.push_binary(OpKind::RawGather, buf, idx0);
        let g1 = a.push_binary(OpKind::RawGather, buf, idx1);
        let root = a.push_binary(OpKind::Add, g0, g1);

        let (schedule, _) = arena_to_schedule(&a, root, RAW_ORIGIN, Some(&t), XorLayout::Rows);
        let truncs = schedule
            .iter()
            .filter(|d| matches!(d.op, ScheduledOp::Unary(UnaryOp::TruncToInt, _)))
            .count();
        let gather_ints = schedule
            .iter()
            .filter(|d| matches!(d.op, ScheduledOp::GatherInt(..)))
            .count();
        assert_eq!(
            truncs, 2,
            "shared row_off and cx should each convert once with TruncToInt"
        );
        assert_eq!(
            gather_ints, 2,
            "both clamped sibling gathers should lower to GatherInt"
        );

        // Verify that the shared `cx` TruncToInt consumes a float Min(Max(cx, -1.0), 31.0)
        // pre-clamp so out-of-range floats cannot overflow i32 before integer clamping.
        let mut saw_pre_clamped_cx = false;
        for def in &schedule {
            let ScheduledOp::Unary(UnaryOp::TruncToInt, src) = def.op else {
                continue;
            };
            let Some(min_def) = schedule.iter().find(|d| d.value == src) else {
                continue;
            };
            let ScheduledOp::Binary(BinaryOp::Min, at_least_id, hi_id) = min_def.op else {
                continue;
            };
            let Some(max_def) = schedule.iter().find(|d| d.value == at_least_id) else {
                continue;
            };
            let Some(hi_def) = schedule.iter().find(|d| d.value == hi_id) else {
                continue;
            };
            let ScheduledOp::Binary(BinaryOp::Max, _, lo_id) = max_def.op else {
                continue;
            };
            let Some(lo_def) = schedule.iter().find(|d| d.value == lo_id) else {
                continue;
            };
            if matches!(lo_def.op, ScheduledOp::Const(Lit::Real(v)) if v == -1.0)
                && matches!(hi_def.op, ScheduledOp::Const(Lit::Real(v)) if v == 31.0)
            {
                saw_pre_clamped_cx = true;
            }
        }
        assert!(
            saw_pre_clamped_cx,
            "shared cx must be float-clamped to [-1.0, 31.0] before TruncToInt"
        );
    }

    #[test]
    fn deep_shared_dag_column_analyzes_in_linear_time() {
        // 32 rounds of `cx = max(cx, cx * floor(row))` has 2^32 tree paths but
        // only ~100 DAG nodes. A recursive `is_integer_valued` without a visited
        // set would hang here.
        let t = make_traversal(32, 4, 8);
        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 32,
            height: 4,
        });
        let buf = a.push_buffer(buf_id);
        let row = a.push_var(t.row.var());
        let width = a.push_const(32.0);
        let row_floor = a.push_unary(OpKind::Floor, row);
        let row_off = a.push_binary(OpKind::Mul, row_floor, width);

        let lane = a.push_var(t.lane.var());
        let mut cx = a.push_unary(OpKind::Floor, lane);
        for _ in 0..32 {
            let prod = a.push_binary(OpKind::Mul, cx, row_floor);
            cx = a.push_binary(OpKind::Max, cx, prod);
        }

        let zero = a.push_const(0.0);
        let max_col = a.push_const(31.0);
        let one = a.push_const(1.0);
        let cx_lo = a.push_binary(OpKind::Max, cx, zero);
        let c0 = a.push_binary(OpKind::Min, cx_lo, max_col);
        let cx1 = a.push_binary(OpKind::Add, cx, one);
        let cx1_lo = a.push_binary(OpKind::Max, cx1, zero);
        let c1 = a.push_binary(OpKind::Min, cx1_lo, max_col);
        let idx0 = a.push_binary(OpKind::Add, row_off, c0);
        let idx1 = a.push_binary(OpKind::Add, row_off, c1);

        let g0 = a.push_binary(OpKind::RawGather, buf, idx0);
        let g1 = a.push_binary(OpKind::RawGather, buf, idx1);
        let root = a.push_binary(OpKind::Add, g0, g1);

        let (schedule, _) = arena_to_schedule(&a, root, RAW_ORIGIN, Some(&t), XorLayout::Rows);
        let gather_ints = schedule
            .iter()
            .filter(|d| matches!(d.op, ScheduledOp::GatherInt(..)))
            .count();
        assert_eq!(
            gather_ints, 2,
            "32-level shared DAG sibling gathers should coalesce cleanly to GatherInt"
        );
    }
}
