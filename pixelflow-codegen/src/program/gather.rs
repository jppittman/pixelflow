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
use pixelflow_ir::variance::Variance;
use pixelflow_ir::{ExprData, Lit, Node, SideTable};

use super::lattice::Traversal;
use super::{BinaryOp, Def, ScheduledOp, UnaryOp, ValueId};

/// Maximum `f32` exact integer magnitude (`2^24`).
const MAX_EXACT_F32_INT: f32 = 16_777_216.0;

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

/// Shared-base gather analysis computed once per [`super::lower::arena_to_schedule`]
/// call, plus a memo table for deduplicating `TruncToInt` conversions across
/// sibling gathers.
pub(super) struct GatherAnalyzer<'a> {
    arena: &'a ExprArena,
    variance: &'a SideTable<Variance>,
    lane: Option<Binder>,
    lanes: u32,
    shared_direct: BTreeMap<ExprId, u32>,
    shared_clamped_cx: BTreeMap<ExprId, u32>,
    trunc_memo: BTreeMap<ValueId, ValueId>,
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
        }
    }

    /// Analyze all reachable `RawGather` nodes in `arena` for shared gather
    /// bases.
    pub(super) fn scan_reachable(&mut self, reachable: &SideTable<bool>) {
        if self.lanes <= 1 {
            return;
        }
        for n in self.arena.dag().iter().filter(|&n| reachable[n]) {
            let kids = n.kids();
            let (ExprData::Op(OpKind::RawGather), &[_, idx]) = (n.get(), &*kids) else {
                continue;
            };
            if self
                .lane
                .is_some_and(|l| self.variance[idx].is_invariant_in(l.var()))
            {
                continue;
            }
            let idx_id = self.arena.id_of(idx);
            if let Some(CoalescePattern::ClampedRowCol { cx, .. }) =
                match_clamped_row_col(self.arena, idx_id)
            {
                *self.shared_clamped_cx.entry(cx).or_insert(0) += 1;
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
            && self.shared_clamped_cx.get(&cx).copied().unwrap_or(0) >= 2
        {
            let row_int = self.trunc_to_int(emit, row);
            let cx_int = self.trunc_to_int(emit, cx);
            let cx_var = self.variance[self.arena.at(cx)];
            let shifted = if offset == 0 {
                cx_int
            } else {
                let k = emit.define(ScheduledOp::Const(Lit::Int(offset)), Variance::CONST);
                emit.define(ScheduledOp::Binary(BinaryOp::IAdd, cx_int, k), cx_var)
            };
            let zero = emit.define(ScheduledOp::Const(Lit::Int(0)), Variance::CONST);
            let at_least =
                emit.define(ScheduledOp::Binary(BinaryOp::IMax, shifted, zero), cx_var);
            let upper = emit.define(ScheduledOp::Const(Lit::Int(max_col)), Variance::CONST);
            let clamped =
                emit.define(ScheduledOp::Binary(BinaryOp::IMin, at_least, upper), cx_var);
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

fn is_integer_valued(arena: &ExprArena, id: ExprId) -> bool {
    let node = arena.at(id);
    match *node {
        ExprData::Const(Lit::Real(v)) => !v.is_finite() || v.fract() == 0.0,
        ExprData::Op(OpKind::Floor | OpKind::Ceil | OpKind::Round) => true,
        ExprData::Op(OpKind::Neg) => node
            .children()
            .next()
            .is_some_and(|c| is_integer_valued(arena, arena.id_of(c))),
        ExprData::Op(
            OpKind::Add
            | OpKind::Sub
            | OpKind::Mul
            | OpKind::Min
            | OpKind::Max
            | OpKind::MulAdd,
        ) => node
            .children()
            .all(|c| is_integer_valued(arena, arena.id_of(c))),
        _ => false,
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
    use super::super::lattice::SweepOrder;
    use super::super::lower::arena_to_schedule;
    use super::super::{BinaryOp, ScheduledOp, UnaryOp, XorLayout};
    use super::*;
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity, UniformId};

    const RAW_ORIGIN: [UniformId; 2] = [UniformId(0), UniformId(1)];

    fn make_traversal(width: u32, height: u32, lanes: u32) -> Traversal {
        Traversal {
            order: SweepOrder::Rows,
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
        let cx = a.push_unary(OpKind::Floor, lane);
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
    }
}
