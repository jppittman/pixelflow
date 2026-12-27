//! Lane-stride analysis, bounds-safe contiguous vector load selection, and
//! sibling gather index coalescing.
//!
//! Invoked by [`super::lower::arena_to_schedule`] when lowering `RawGather`
//! nodes:
//! - A lane-uniform index lowers to [`ScheduledOp::Broadcast`].
//! - A unit-stride affine index (`base + lane`) with provable or runtime-guarded
//!   buffer bounds and no mid-batch clamping lowers to
//!   [`ScheduledOp::LoadContiguous`] (either directly when statically proven
//!   in-bounds, or under a lane-uniform `If` guard falling back to a gather).
//! - Remaining non-uniform gathers sharing a common base plus small integer
//!   offsets (`base + k`, or `row + clamp(cx + k, 0, max_col)`) convert the
//!   shared base once via `TruncToInt` and derive sibling indices with integer
//!   `IAdd`/`IMax`/`IMin`, lowering to [`ScheduledOp::GatherInt`].

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_ir::fold::Binder;
use pixelflow_ir::kind::OpKind;
use pixelflow_ir::variance::Variance;
use pixelflow_ir::{ExprData, Lit, Node, SideTable};

use super::lattice::Traversal;
use super::{BinaryOp, CompareOp, Def, ScheduledOp, UnaryOp, ValueId};

/// Maximum `f32` exact integer magnitude (`2^24`).
const MAX_EXACT_F32_INT: f32 = 16_777_216.0;

/// How to build the lane-0 (lane-uniform) value of a unit-stride expression.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BaseExpr {
    Zero,
    Uniform(ExprId),
    Add(Box<BaseExpr>, ExprId),
    Sub(Box<BaseExpr>, ExprId),
    MulAdd(ExprId, ExprId, Box<BaseExpr>),
    Floor(Box<BaseExpr>),
}

/// A lane-uniform inequality required for a unit-stride expression to avoid
/// mid-batch clamping or out-of-bounds vector loads.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BoundGuard {
    /// `lo <= val` (so lane 0 — and hence every lane — is `>= lo`).
    AtLeast { val: BaseExpr, lo: BoundOperand },
    /// `val + (lanes - 1) <= hi` (so lane `lanes - 1` — and hence every lane —
    /// is `<= hi`).
    AtMost { val: BaseExpr, hi: BoundOperand },
}

/// Right-hand bound of a [`BoundGuard`]: either an existing arena node or a
/// literal constant (for buffer-length bounds).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BoundOperand {
    Node(ExprId),
    ConstBits(u32),
}

impl BoundOperand {
    fn constant(v: f32) -> Self {
        Self::ConstBits(v.to_bits())
    }
}

/// Lane-stride classification of an arena node.
#[derive(Clone, Debug)]
enum LaneStride {
    Uniform,
    Unit {
        base: BaseExpr,
        guards: Vec<BoundGuard>,
    },
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StaticCheck {
    AlwaysTrue,
    AlwaysFalse,
    Dynamic,
}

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

/// Read-only gather analyses computed once per [`arena_to_schedule`] call, plus
/// memo tables for deduplicating materialized bases, guards, and `TruncToInt`
/// conversions across sibling gathers.
pub(super) struct GatherAnalyzer<'a> {
    arena: &'a ExprArena,
    traversal: Option<&'a Traversal>,
    variance: &'a SideTable<Variance>,
    stride: SideTable<LaneStride>,
    shared_direct: BTreeMap<ExprId, u32>,
    shared_clamped_cx: BTreeMap<ExprId, u32>,
    base_memo: BTreeMap<BaseExpr, (ValueId, Variance)>,
    guard_memo: BTreeMap<BoundGuard, (ValueId, Variance)>,
    cond_memo: BTreeMap<Vec<BoundGuard>, ValueId>,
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
    /// Analyze all reachable nodes in `arena` for lane-stride and shared gather
    /// bases.
    pub(super) fn new(
        arena: &'a ExprArena,
        reachable: &SideTable<bool>,
        variance: &'a SideTable<Variance>,
        traversal: Option<&'a Traversal>,
    ) -> Self {
        let lane = traversal.map(|t| t.lane);
        let mut stride = arena.dag().side_table(LaneStride::Other);

        if let Some(lane_binder) = lane {
            let lane_var = lane_binder.var();
            for n in arena.dag().iter() {
                if !reachable[n] {
                    continue;
                }
                if variance[n].is_invariant_in(lane_var) {
                    stride[n] = LaneStride::Uniform;
                    continue;
                }
                stride[n] = classify_stride(arena, n, lane_binder, &stride);
            }
        }

        let mut shared_direct: BTreeMap<ExprId, u32> = BTreeMap::new();
        let mut shared_clamped_cx: BTreeMap<ExprId, u32> = BTreeMap::new();
        let lanes = traversal.map_or(1, |t| t.lanes);
        if lanes > 1 {
            for n in arena.dag().iter().filter(|&n| reachable[n]) {
                let kids = n.kids();
                let (ExprData::Op(OpKind::RawGather), &[_, idx]) = (n.get(), &*kids) else {
                    continue;
                };
                if lane.is_some_and(|l| variance[idx].is_invariant_in(l.var())) {
                    continue;
                }
                let idx_id = arena.id_of(idx);
                if let Some(CoalescePattern::ClampedRowCol { cx, .. }) =
                    match_clamped_row_col(arena, idx_id)
                {
                    *shared_clamped_cx.entry(cx).or_insert(0) += 1;
                }
                if let Some(CoalescePattern::DirectOffset { base, .. }) =
                    match_direct_offset(arena, idx_id)
                {
                    *shared_direct.entry(base).or_insert(0) += 1;
                }
            }
        }

        Self {
            arena,
            traversal,
            variance,
            stride,
            shared_direct,
            shared_clamped_cx,
            base_memo: BTreeMap::new(),
            guard_memo: BTreeMap::new(),
            cond_memo: BTreeMap::new(),
            trunc_memo: BTreeMap::new(),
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
        let ExprData::Buffer(buf_id) = *buf else {
            panic!("RawGather's first child must be a Buffer leaf, got {:?}", *buf);
        };
        let buf_val = emit.id_map[buf];
        let idx_val = emit.id_map[idx];
        let lane = self.traversal.map(|t| t.lane);
        if lane.is_some_and(|l| self.variance[idx].is_invariant_in(l.var())) {
            return ScheduledOp::Broadcast(idx_val, buf_val);
        }

        let Some(traversal) = self.traversal else {
            return ScheduledOp::Gather(idx_val, buf_val);
        };
        let lanes = traversal.lanes;
        if lanes <= 1 {
            return ScheduledOp::Gather(idx_val, buf_val);
        }

        let decl = *self.arena.buffer_decl(buf_id);
        let buffer_len = u64::from(decl.width) * u64::from(decl.height);

        // Try unit-stride contiguous vector load when buffer_len >= lanes.
        if buffer_len >= u64::from(lanes)
            && buffer_len <= MAX_EXACT_F32_INT as u64
            && let LaneStride::Unit { base, guards } = &self.stride[idx]
        {
            let base = base.clone();
            let mut all_guards = guards.clone();
            // If `base` is `col_base + row` where `row` is already clamped into
            // `[0, (height - 1) * width]` and `all_guards` already proves
            // `0 <= col_base` and `col_base + (lanes - 1) <= width - 1`, then
            // `0 <= base` and `base + (lanes - 1) <= buffer_len - 1` follow
            // automatically, letting sibling taps on different rows share one
            // branch guard.
            if !self.row_col_implies_buffer_bounds(&base, &all_guards, decl) {
                all_guards.push(BoundGuard::AtLeast {
                    val: base.clone(),
                    lo: BoundOperand::constant(0.0),
                });
                all_guards.push(BoundGuard::AtMost {
                    val: base.clone(),
                    hi: BoundOperand::constant((buffer_len - 1) as f32),
                });
            }
            all_guards.sort();
            all_guards.dedup();

            let mut dynamic_guards = Vec::new();
            let mut impossible = false;
            for guard in all_guards {
                match self.check_guard_static(&guard, lanes) {
                    StaticCheck::AlwaysTrue => {}
                    StaticCheck::AlwaysFalse => {
                        impossible = true;
                        break;
                    }
                    StaticCheck::Dynamic => dynamic_guards.push(guard),
                }
            }

            if !impossible {
                let (base_val, _) = self.materialize_base(emit, &base);
                if dynamic_guards.is_empty() {
                    return ScheduledOp::LoadContiguous(base_val, buf_val);
                }
                let cond = self.materialize_guards(emit, &dynamic_guards, lanes);
                let idx_var = self.variance[idx];
                let contig =
                    emit.define(ScheduledOp::LoadContiguous(base_val, buf_val), idx_var);
                let fallback_op = self.lower_non_uniform_gather(emit, buf_val, idx);
                let fallback = emit.define(fallback_op, idx_var);
                return ScheduledOp::If(cond, contig, fallback);
            }
        }

        self.lower_non_uniform_gather(emit, buf_val, idx)
    }

    /// Lower a non-uniform gather, applying sibling index coalescing when a
    /// base is shared across two or more gathers.
    fn lower_non_uniform_gather(
        &mut self,
        emit: &mut ScheduleEmitter<'_>,
        buf_val: ValueId,
        idx: Node<'a, ExprData>,
    ) -> ScheduledOp {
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

        ScheduledOp::Gather(emit.id_map[idx], buf_val)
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

    fn materialize_base(
        &mut self,
        emit: &mut ScheduleEmitter<'_>,
        base: &BaseExpr,
    ) -> (ValueId, Variance) {
        if let Some(&cached) = self.base_memo.get(base) {
            return cached;
        }
        let result = match base {
            BaseExpr::Zero => (
                emit.define(ScheduledOp::Const(Lit::Real(0.0)), Variance::CONST),
                Variance::CONST,
            ),
            BaseExpr::Uniform(id) => (emit.map(self.arena, *id), self.variance[self.arena.at(*id)]),
            BaseExpr::Add(a, b) => {
                let (va, vara) = self.materialize_base(emit, a);
                let vb = emit.map(self.arena, *b);
                let var = vara.union(self.variance[self.arena.at(*b)]);
                (emit.define(ScheduledOp::Binary(BinaryOp::Add, va, vb), var), var)
            }
            BaseExpr::Sub(a, b) => {
                let (va, vara) = self.materialize_base(emit, a);
                let vb = emit.map(self.arena, *b);
                let var = vara.union(self.variance[self.arena.at(*b)]);
                (emit.define(ScheduledOp::Binary(BinaryOp::Sub, va, vb), var), var)
            }
            BaseExpr::MulAdd(a, b, c) => {
                let va = emit.map(self.arena, *a);
                let vb = emit.map(self.arena, *b);
                let (vc, varc) = self.materialize_base(emit, c);
                let var = self.variance[self.arena.at(*a)]
                    .union(self.variance[self.arena.at(*b)])
                    .union(varc);
                (emit.define(ScheduledOp::MulAdd(va, vb, vc), var), var)
            }
            BaseExpr::Floor(inner) => {
                let (v, var) = self.materialize_base(emit, inner);
                (emit.define(ScheduledOp::Unary(UnaryOp::Floor, v), var), var)
            }
        };
        self.base_memo.insert(base.clone(), result);
        result
    }

    fn materialize_bound(
        &self,
        emit: &mut ScheduleEmitter<'_>,
        bound: BoundOperand,
    ) -> (ValueId, Variance) {
        match bound {
            BoundOperand::Node(id) => (emit.map(self.arena, id), self.variance[self.arena.at(id)]),
            BoundOperand::ConstBits(bits) => (
                emit.define(
                    ScheduledOp::Const(Lit::Real(f32::from_bits(bits))),
                    Variance::CONST,
                ),
                Variance::CONST,
            ),
        }
    }

    fn materialize_guard(
        &mut self,
        emit: &mut ScheduleEmitter<'_>,
        guard: &BoundGuard,
        lanes: u32,
    ) -> (ValueId, Variance) {
        if let Some(&cached) = self.guard_memo.get(guard) {
            return cached;
        }
        let result = match guard {
            BoundGuard::AtLeast { val, lo } => {
                let (v, v_var) = self.materialize_base(emit, val);
                let (l, l_var) = self.materialize_bound(emit, *lo);
                let var = v_var.union(l_var);
                (
                    emit.define(ScheduledOp::Compare(CompareOp::Le, l, v), var),
                    var,
                )
            }
            BoundGuard::AtMost { val, hi } => {
                let (v, v_var) = self.materialize_base(emit, val);
                let span = emit.define(
                    ScheduledOp::Const(Lit::Real((lanes - 1) as f32)),
                    Variance::CONST,
                );
                let last = emit.define(ScheduledOp::Binary(BinaryOp::Add, v, span), v_var);
                let (h, h_var) = self.materialize_bound(emit, *hi);
                let var = v_var.union(h_var);
                (
                    emit.define(ScheduledOp::Compare(CompareOp::Le, last, h), var),
                    var,
                )
            }
        };
        self.guard_memo.insert(guard.clone(), result);
        result
    }

    fn materialize_guards(
        &mut self,
        emit: &mut ScheduleEmitter<'_>,
        guards: &[BoundGuard],
        lanes: u32,
    ) -> ValueId {
        if let Some(&cached) = self.cond_memo.get(guards) {
            return cached;
        }
        let mut iter = guards.iter();
        let first = iter.next().expect("non-empty dynamic guards");
        let (mut acc, mut acc_var) = self.materialize_guard(emit, first, lanes);
        for guard in iter {
            let (next, next_var) = self.materialize_guard(emit, guard, lanes);
            acc_var = acc_var.union(next_var);
            acc = emit.define(ScheduledOp::Binary(BinaryOp::BitAnd, acc, next), acc_var);
        }
        self.cond_memo.insert(guards.to_vec(), acc);
        acc
    }

    fn row_col_implies_buffer_bounds(
        &self,
        base: &BaseExpr,
        guards: &[BoundGuard],
        decl: pixelflow_ir::arena::BufferDecl,
    ) -> bool {
        let max_row = (u64::from(decl.height.saturating_sub(1)) * u64::from(decl.width)) as f32;
        let max_col = decl.width.saturating_sub(1) as f32;
        let (col_base, row_interval) = match base {
            BaseExpr::Add(col, row) => {
                let Some(iv) = self.node_interval(*row) else {
                    return false;
                };
                (col.as_ref(), iv)
            }
            BaseExpr::MulAdd(a, b, col) => {
                let (Some(ia), Some(ib)) = (self.node_interval(*a), self.node_interval(*b)) else {
                    return false;
                };
                let Some(iv) = mul_interval(ia, ib) else {
                    return false;
                };
                (col.as_ref(), iv)
            }
            _ => return false,
        };
        if row_interval.0 < 0.0 || row_interval.1 > max_row {
            return false;
        }
        let has_lo = guards.iter().any(|g| {
            matches!(g, BoundGuard::AtLeast { val, lo } if val == col_base && self.bound_interval(*lo).is_some_and(|(l, _)| l >= 0.0))
        });
        let has_hi = guards.iter().any(|g| {
            matches!(g, BoundGuard::AtMost { val, hi } if val == col_base && self.bound_interval(*hi).is_some_and(|(_, h)| h <= max_col))
        });
        has_lo && has_hi
    }

    fn check_guard_static(&self, guard: &BoundGuard, lanes: u32) -> StaticCheck {
        match guard {
            BoundGuard::AtLeast { val, lo } => {
                let Some((v_lo, v_hi)) = self.base_interval(val) else {
                    return StaticCheck::Dynamic;
                };
                let Some((l_lo, l_hi)) = self.bound_interval(*lo) else {
                    return StaticCheck::Dynamic;
                };
                if v_lo >= l_hi {
                    StaticCheck::AlwaysTrue
                } else if v_hi < l_lo {
                    StaticCheck::AlwaysFalse
                } else {
                    StaticCheck::Dynamic
                }
            }
            BoundGuard::AtMost { val, hi } => {
                let Some((v_lo, v_hi)) = self.base_interval(val) else {
                    return StaticCheck::Dynamic;
                };
                let Some((h_lo, h_hi)) = self.bound_interval(*hi) else {
                    return StaticCheck::Dynamic;
                };
                let span = (lanes - 1) as f32;
                if v_hi + span <= h_lo {
                    StaticCheck::AlwaysTrue
                } else if v_lo + span > h_hi {
                    StaticCheck::AlwaysFalse
                } else {
                    StaticCheck::Dynamic
                }
            }
        }
    }

    fn bound_interval(&self, bound: BoundOperand) -> Option<(f32, f32)> {
        match bound {
            BoundOperand::Node(id) => self.node_interval(id),
            BoundOperand::ConstBits(bits) => {
                let v = f32::from_bits(bits);
                v.is_finite().then_some((v, v))
            }
        }
    }

    fn base_interval(&self, base: &BaseExpr) -> Option<(f32, f32)> {
        match base {
            BaseExpr::Zero => Some((0.0, 0.0)),
            BaseExpr::Uniform(id) => self.node_interval(*id),
            BaseExpr::Add(a, b) => {
                let (al, ah) = self.base_interval(a)?;
                let (bl, bh) = self.node_interval(*b)?;
                finite_interval(al + bl, ah + bh)
            }
            BaseExpr::Sub(a, b) => {
                let (al, ah) = self.base_interval(a)?;
                let (bl, bh) = self.node_interval(*b)?;
                finite_interval(al - bh, ah - bl)
            }
            BaseExpr::MulAdd(a, b, c) => {
                let (al, ah) = self.node_interval(*a)?;
                let (bl, bh) = self.node_interval(*b)?;
                let (pl, ph) = mul_interval((al, ah), (bl, bh))?;
                let (cl, ch) = self.base_interval(c)?;
                finite_interval(pl + cl, ph + ch)
            }
            BaseExpr::Floor(inner) => {
                let (l, h) = self.base_interval(inner)?;
                finite_interval(l.floor(), h.floor())
            }
        }
    }

    fn node_interval(&self, id: ExprId) -> Option<(f32, f32)> {
        let node = self.arena.at(id);
        let kids = node.kids();
        match (node.get(), &*kids) {
            (ExprData::Const(Lit::Real(v)), _) => v.is_finite().then_some((*v, *v)),
            (ExprData::Var(v), _) => {
                let t = self.traversal?;
                let b = Binder::from_var(*v)?;
                if b == t.row {
                    Some((0.0, t.extent[1].saturating_sub(1) as f32))
                } else if b == t.col {
                    if t.extent[0] >= t.lanes && t.extent[0] % t.lanes == 0 {
                        Some((0.0, (t.extent[0] - t.lanes) as f32))
                    } else {
                        Some((0.0, t.extent[0].saturating_sub(1) as f32))
                    }
                } else {
                    None
                }
            }
            (ExprData::Op(OpKind::Floor), &[a]) => {
                let (l, h) = self.node_interval(self.arena.id_of(a))?;
                finite_interval(l.floor(), h.floor())
            }
            (ExprData::Op(OpKind::Add), &[a, b]) => {
                let (al, ah) = self.node_interval(self.arena.id_of(a))?;
                let (bl, bh) = self.node_interval(self.arena.id_of(b))?;
                finite_interval(al + bl, ah + bh)
            }
            (ExprData::Op(OpKind::Sub), &[a, b]) => {
                let (al, ah) = self.node_interval(self.arena.id_of(a))?;
                let (bl, bh) = self.node_interval(self.arena.id_of(b))?;
                finite_interval(al - bh, ah - bl)
            }
            (ExprData::Op(OpKind::Mul), &[a, b]) => {
                let a = self.node_interval(self.arena.id_of(a))?;
                let b = self.node_interval(self.arena.id_of(b))?;
                mul_interval(a, b)
            }
            (ExprData::Op(OpKind::MulAdd), &[a, b, c]) => {
                let a = self.node_interval(self.arena.id_of(a))?;
                let b = self.node_interval(self.arena.id_of(b))?;
                let (pl, ph) = mul_interval(a, b)?;
                let (cl, ch) = self.node_interval(self.arena.id_of(c))?;
                finite_interval(pl + cl, ph + ch)
            }
            (ExprData::Op(OpKind::Max), &[a, b]) => {
                let (al, ah) = self.node_interval(self.arena.id_of(a))?;
                let (bl, bh) = self.node_interval(self.arena.id_of(b))?;
                Some((al.max(bl), ah.max(bh)))
            }
            (ExprData::Op(OpKind::Min), &[a, b]) => {
                let (al, ah) = self.node_interval(self.arena.id_of(a))?;
                let (bl, bh) = self.node_interval(self.arena.id_of(b))?;
                Some((al.min(bl), ah.min(bh)))
            }
            _ => None,
        }
    }
}

fn finite_interval(lo: f32, hi: f32) -> Option<(f32, f32)> {
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn mul_interval((al, ah): (f32, f32), (bl, bh): (f32, f32)) -> Option<(f32, f32)> {
    let corners = [al * bl, al * bh, ah * bl, ah * bh];
    if corners.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let lo = corners.into_iter().fold(f32::INFINITY, f32::min);
    let hi = corners.into_iter().fold(f32::NEG_INFINITY, f32::max);
    Some((lo, hi))
}

fn combine_add_uniform(base: &BaseExpr, uniform: ExprId) -> BaseExpr {
    match base {
        BaseExpr::Zero => BaseExpr::Uniform(uniform),
        other => BaseExpr::Add(Box::new(other.clone()), uniform),
    }
}

fn is_const_one(node: Node<'_, ExprData>) -> bool {
    matches!(*node, ExprData::Const(Lit::Real(v)) if v == 1.0)
}

fn classify_stride(
    arena: &ExprArena,
    n: Node<'_, ExprData>,
    lane_binder: Binder,
    stride: &SideTable<LaneStride>,
) -> LaneStride {
    let kids = n.kids();
    match (n.get(), &*kids) {
        (ExprData::Var(i), _) if Binder::from_var(*i) == Some(lane_binder) => LaneStride::Unit {
            base: BaseExpr::Zero,
            guards: Vec::new(),
        },
        (ExprData::Op(OpKind::Add), &[a, b]) => match (&stride[a], &stride[b]) {
            (LaneStride::Unit { base, guards }, LaneStride::Uniform) => LaneStride::Unit {
                base: combine_add_uniform(base, arena.id_of(b)),
                guards: guards.clone(),
            },
            (LaneStride::Uniform, LaneStride::Unit { base, guards }) => LaneStride::Unit {
                base: combine_add_uniform(base, arena.id_of(a)),
                guards: guards.clone(),
            },
            _ => LaneStride::Other,
        },
        (ExprData::Op(OpKind::Sub), &[a, b]) => match (&stride[a], &stride[b]) {
            (LaneStride::Unit { base, guards }, LaneStride::Uniform) => LaneStride::Unit {
                base: BaseExpr::Sub(Box::new(base.clone()), arena.id_of(b)),
                guards: guards.clone(),
            },
            _ => LaneStride::Other,
        },
        (ExprData::Op(OpKind::Mul), &[a, b]) => match (&stride[a], &stride[b]) {
            (LaneStride::Unit { base, guards }, LaneStride::Uniform) if is_const_one(b) => {
                LaneStride::Unit {
                    base: base.clone(),
                    guards: guards.clone(),
                }
            }
            (LaneStride::Uniform, LaneStride::Unit { base, guards }) if is_const_one(a) => {
                LaneStride::Unit {
                    base: base.clone(),
                    guards: guards.clone(),
                }
            }
            _ => LaneStride::Other,
        },
        (ExprData::Op(OpKind::MulAdd), &[a, b, c]) => {
            match (&stride[a], &stride[b], &stride[c]) {
                (LaneStride::Uniform, LaneStride::Uniform, LaneStride::Unit { base, guards }) => {
                    LaneStride::Unit {
                        base: BaseExpr::MulAdd(
                            arena.id_of(a),
                            arena.id_of(b),
                            Box::new(base.clone()),
                        ),
                        guards: guards.clone(),
                    }
                }
                (LaneStride::Unit { base, guards }, LaneStride::Uniform, LaneStride::Uniform)
                    if is_const_one(b) =>
                {
                    LaneStride::Unit {
                        base: combine_add_uniform(base, arena.id_of(c)),
                        guards: guards.clone(),
                    }
                }
                (LaneStride::Uniform, LaneStride::Unit { base, guards }, LaneStride::Uniform)
                    if is_const_one(a) =>
                {
                    LaneStride::Unit {
                        base: combine_add_uniform(base, arena.id_of(c)),
                        guards: guards.clone(),
                    }
                }
                _ => LaneStride::Other,
            }
        }
        (ExprData::Op(OpKind::Floor), &[a]) => match &stride[a] {
            LaneStride::Unit { base, guards } => LaneStride::Unit {
                base: BaseExpr::Floor(Box::new(base.clone())),
                guards: guards.clone(),
            },
            _ => LaneStride::Other,
        },
        (ExprData::Op(OpKind::Max), &[a, b]) => match (&stride[a], &stride[b]) {
            (LaneStride::Unit { base, guards }, LaneStride::Uniform) => {
                let mut next = guards.clone();
                next.push(BoundGuard::AtLeast {
                    val: base.clone(),
                    lo: BoundOperand::Node(arena.id_of(b)),
                });
                LaneStride::Unit {
                    base: base.clone(),
                    guards: next,
                }
            }
            (LaneStride::Uniform, LaneStride::Unit { base, guards }) => {
                let mut next = guards.clone();
                next.push(BoundGuard::AtLeast {
                    val: base.clone(),
                    lo: BoundOperand::Node(arena.id_of(a)),
                });
                LaneStride::Unit {
                    base: base.clone(),
                    guards: next,
                }
            }
            _ => LaneStride::Other,
        },
        (ExprData::Op(OpKind::Min), &[a, b]) => match (&stride[a], &stride[b]) {
            (LaneStride::Unit { base, guards }, LaneStride::Uniform) => {
                let mut next = guards.clone();
                next.push(BoundGuard::AtMost {
                    val: base.clone(),
                    hi: BoundOperand::Node(arena.id_of(b)),
                });
                LaneStride::Unit {
                    base: base.clone(),
                    guards: next,
                }
            }
            (LaneStride::Uniform, LaneStride::Unit { base, guards }) => {
                let mut next = guards.clone();
                next.push(BoundGuard::AtMost {
                    val: base.clone(),
                    hi: BoundOperand::Node(arena.id_of(a)),
                });
                LaneStride::Unit {
                    base: base.clone(),
                    guards: next,
                }
            }
            _ => LaneStride::Other,
        },
        _ => LaneStride::Other,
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
    fn static_in_bounds_unit_stride_raw_gather_lowers_to_unguarded_load_contiguous() {
        let t = make_traversal(16, 4, 8);
        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 4,
        });
        let buf = a.push_buffer(buf_id);
        let col = a.push_var(t.col.var());
        let lane = a.push_var(t.lane.var());
        let idx = a.push_binary(OpKind::Add, col, lane);
        let root = a.push_binary(OpKind::RawGather, buf, idx);

        let (schedule, _) = arena_to_schedule(&a, root, RAW_ORIGIN, Some(&t), XorLayout::Rows);
        assert!(
            schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::LoadContiguous(..))),
            "expected LoadContiguous for statically in-bounds unit-stride gather"
        );
        assert!(
            !schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::Gather(..) | ScheduledOp::If(..))),
            "statically proven LoadContiguous should need no runtime branch or Gather fallback"
        );
    }

    #[test]
    fn buffer_shorter_than_lanes_falls_back_to_gather() {
        let t = make_traversal(4, 1, 8);
        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 1,
        });
        let buf = a.push_buffer(buf_id);
        let col = a.push_var(t.col.var());
        let lane = a.push_var(t.lane.var());
        let idx = a.push_binary(OpKind::Add, col, lane);
        let root = a.push_binary(OpKind::RawGather, buf, idx);

        let (schedule, _) = arena_to_schedule(&a, root, RAW_ORIGIN, Some(&t), XorLayout::Rows);
        assert!(
            !schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::LoadContiguous(..))),
            "buffer shorter than vector width must never emit LoadContiguous"
        );
        assert!(
            schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::Gather(..))),
            "expected Gather fallback when buffer_len < lanes"
        );
    }

    #[test]
    fn non_unit_stride_raw_gather_falls_back_to_gather() {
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
            !schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::LoadContiguous(..))),
            "stride-2 gather must not emit LoadContiguous"
        );
        assert!(
            schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::Gather(..))),
            "expected Gather for non-unit-stride index"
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
}
