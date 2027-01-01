//! Mixed-width lowering of proven unsigned integer regions. A layout is a
//! common permutation of samples throughout one lane-local region. Infer
//! the compatible projections once, before pricing any schedules.
use super::*;
use crate::ir::{LatticeShape, operations::OperationMatrix};
use crate::search::{egraph::decision::routing, runtime::LaneLayout};
use core::num::NonZeroU32;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    Tables(Tables),
    Gather,
    Transpose,
    Lower,
    Upper,
    Even,
    Odd,
    ZipLow,
    ZipHigh,
    Broadcast,
    Add,
    Sub,
    Min,
    Max,
    High,
    Copy,
    Product(u8),
    Quantize(u8),
}

mod induction;
pub(crate) use induction::Induction;
pub(crate) mod projections;
pub(crate) mod route;
use crate::codegen::packed::register_map::{Mask, Tables};
use route::{HALF, Route, SAMPLES};

/// Number of full word batches replaced by one halfword batch.
pub(crate) const BATCHES: u32 = u32::BITS / u16::BITS;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Input {
    Value(ValueId),
    Constant(u16),
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Action {
    Enter,
    Scaled(ValueId, u8),
    Induction,
    /// This definition is emitted with its only consumer.
    Fused,
    Compute(Op, Input, Input),
}
#[derive(Clone, Debug)]
pub(crate) struct Plan<R = Route> {
    pub stream: Option<Induction>,
    xy: BTreeSet<ValueId>,
    pub route: R,
    pub actions: BTreeMap<ValueId, Action>,
    pub exports: BTreeSet<ValueId>,
    pub fill: BTreeMap<ValueId, u16>,
}

#[derive(Clone, Copy, Debug)]
struct Range {
    lo: u32,
    hi: u32,
}
impl Range {
    fn narrow(self) -> bool {
        self.lo <= self.hi && self.hi <= u16::MAX.into()
    }
}

type Definitions<'a> = BTreeMap<ValueId, &'a ScheduledOp>;

// An operand paired with a finite nonnegative real, in either order.
// Used by the interval proof, fused scale and induction candidate.
fn with_literal(ops: &Definitions<'_>, id: ValueId, op: BinaryOp) -> Option<(ValueId, f32)> {
    let ScheduledOp::Binary(b, x, y) = **ops.get(&id)? else {
        return None;
    };
    if b != op {
        return None;
    }
    [(y, x), (x, y)]
        .into_iter()
        .find_map(|(v, k)| match **ops.get(&k)? {
            ScheduledOp::Const(Lit::Real(t)) if t.is_finite() && t >= 0. => Some((v, t)),
            _ => None,
        })
}

fn clamp(ops: &Definitions<'_>, id: ValueId) -> Option<(ValueId, f32, f32)> {
    let (lower, hi) = with_literal(ops, id, BinaryOp::Min)?;
    let (value, lo) = with_literal(ops, lower, BinaryOp::Max)?;
    Some((value, lo, hi))
}

// NaN also reaches zero on FCVTZS. Use the machine's f32 endpoints.
fn upper(ops: &Definitions<'_>, id: ValueId) -> Option<u32> {
    let (input, scale) = with_literal(ops, id, BinaryOp::Mul).unwrap_or((id, 1.));
    let (_, _, max) = clamp(ops, input)?;
    Some((max * scale) as u32)
}

struct Region<'a> {
    coordinates: Option<&'a induction::Coordinates<'a>>,
    ops: Definitions<'a>,
    uses: BTreeMap<ValueId, usize>,
    bounds: BTreeMap<ValueId, Range>,
    actions: BTreeMap<ValueId, Action>,
}

impl Region<'_> {
    fn arg(&self, v: ValueId) -> Option<(Input, Range)> {
        if let Some(ScheduledOp::Const(Lit::Int(n))) = self.ops.get(&v) {
            let k = u16::try_from(*n).ok()?;
            let value = u32::from(k);
            Some((
                Input::Constant(k),
                Range {
                    lo: value,
                    hi: value,
                },
            ))
        } else {
            Some((Input::Value(v), *self.bounds.get(&v)?))
        }
    }

    fn step(&self, d: &Def) -> Option<(Action, Range, Option<ValueId>)> {
        use {Action::*, BinaryOp as B, ScheduledOp::*, ShiftOp as S};
        let (action, range, absorbed) = match d.op {
            Unary(UnaryOp::TruncToInt, x) => (
                Enter,
                Range {
                    lo: 0,
                    hi: upper(&self.ops, x).or_else(|| self.coordinates?.upper(x))?,
                },
                None,
            ),
            ShiftImm(S::Shl, x, 1) => {
                let (a, r) = self.arg(x)?;
                (
                    Compute(Op::Add, a, a),
                    Range {
                        lo: 2 * r.lo,
                        hi: 2 * r.hi,
                    },
                    None,
                )
            }
            Binary(op, x, y) => {
                let (a, r) = self.arg(x)?;
                let (b, s) = self.arg(y)?;
                let (op, lo, hi) = match op {
                    B::IAdd => (Op::Add, r.lo + s.lo, r.hi + s.hi),
                    B::ISub => (Op::Sub, r.lo.checked_sub(s.hi)?, r.hi.checked_sub(s.lo)?),
                    B::IMin | B::UMin => (Op::Min, r.lo.min(s.lo), r.hi.min(s.hi)),
                    B::IMax => (Op::Max, r.lo.max(s.lo), r.hi.max(s.hi)),
                    _ => return None,
                };
                let act = match op {
                    Op::Min if r.hi <= s.lo => Compute(Op::Copy, a, a),
                    Op::Max if r.lo >= s.hi => Compute(Op::Copy, a, a),
                    Op::Min if s.hi <= r.lo => Compute(Op::Copy, b, b),
                    Op::Max if s.lo >= r.hi => Compute(Op::Copy, b, b),
                    _ => Compute(op, a, b),
                };
                (act, Range { lo, hi }, None)
            }
            ShiftImm(shift @ (S::Sar | S::Shr), p, n @ 1..=16) if self.uses[&p] == 1 => {
                let &Binary(B::IMul, x, y) = *self.ops.get(&p)? else {
                    return None;
                };
                let (a, r) = self.arg(x)?;
                let (b, s) = self.arg(y)?;
                let hi = r.hi * s.hi;
                if shift == S::Sar && hi > i32::MAX as u32 {
                    return None;
                }
                // SQDMULH truncates the doubled signed product. It has
                // exactly this shift if both inputs are nonnegative i16.
                let high = |v: Input, limit: u32, k: Input| {
                    let Input::Constant(k) = k else { return None };
                    let c = u32::from(k) << 15u8.checked_sub(n)?;
                    (limit <= i16::MAX as u32 && c <= i16::MAX as u32).then_some(Compute(
                        Op::High,
                        v,
                        Input::Constant(c as u16),
                    ))
                };
                let act = high(a, r.hi, b)
                    .or_else(|| high(b, s.hi, a))
                    .unwrap_or(Compute(Op::Product(n), a, b));
                (
                    act,
                    Range {
                        lo: (r.lo * s.lo) >> n,
                        hi: hi >> n,
                    },
                    Some(p),
                )
            }
            _ => return None,
        };
        range.narrow().then_some((action, range, absorbed))
    }

    fn build(
        scoped: &ScopedSchedule<Flow>,
        j: usize,
        coordinates: Option<&induction::Coordinates<'_>>,
    ) -> Option<(Plan<()>, OperationMatrix)> {
        let fold = &scoped.folds[j];
        if !fold.analysis.arms.is_empty()
            || fold
                .schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::Reduce { .. }))
        {
            return None;
        }
        let mut ops = Definitions::new();
        let mut scope = Scope::Fold(j);
        loop {
            for d in scoped.at(scope).0 {
                ops.entry(d.value).or_insert(&d.op);
            }
            let Scope::Fold(k) = scope else { break };
            scope = scoped.folds[k].parent;
        }
        let mut uses = BTreeMap::new();
        for d in &fold.schedule {
            for v in operands(&d.op) {
                *uses.entry(v).or_default() += 1;
            }
        }
        let mut region = Region {
            coordinates,
            ops,
            uses,
            bounds: BTreeMap::new(),
            actions: BTreeMap::new(),
        };
        for d in &fold.schedule {
            if let Some((action, range, fused)) = region.step(d) {
                if let Some(p) = fused {
                    assert!(region.actions.insert(p, Action::Fused).is_none())
                }
                region.actions.insert(d.value, action);
                region.bounds.insert(d.value, range);
            }
        }
        let row = fold
            .schedule
            .iter()
            .find_map(|d| match d.op {
                ScheduledOp::Write { row, .. } => Some(row),
                _ => None,
            })
            .expect("column store");
        let xy: BTreeSet<_> = fold
            .schedule
            .iter()
            .filter(|d| d.variance.depends_on(row.var()))
            .map(|d| d.value)
            .collect();
        let mut exports = BTreeSet::new();
        let mut inputs = BTreeSet::new();
        let mut removed = OperationMatrix::default();
        for d in &fold.schedule {
            let action = region.actions.get(&d.value);
            match action {
                None | Some(Action::Enter) => {
                    for arg in operands(&d.op) {
                        if matches!(region.actions.get(&arg), Some(Action::Compute(..))) {
                            exports.insert(arg);
                        }
                    }
                }
                Some(a) => {
                    if let Action::Compute(_, x, y) = a {
                        for arg in [x, y] {
                            if let Input::Value(v) = arg {
                                inputs.insert(*v);
                            }
                        }
                    }
                    let op = match d.op {
                        ScheduledOp::Binary(op, ..) => OpKind::from(op),
                        ScheduledOp::ShiftImm(op, ..) => OpKind::from(op),
                        _ => unreachable!("unpriced halfword definition"),
                    };
                    replace_batches(&mut removed, axes(&xy, d.value), op);
                }
            }
        }
        // A float consumer can use exactly the same final routing. In
        // this case the words are already available. Only offer a layout
        // when the final projection itself absorbs a consumer.
        if exports.is_empty() {
            for (&id, &act) in &region.actions {
                if matches!(act, Action::Enter) {
                    exports.insert(id);
                    inputs.insert(id);
                }
            }
            if exports.is_empty() {
                return None;
            }
        }
        region
            .actions
            .retain(|v, a| !matches!(a, Action::Enter) || inputs.contains(v));
        // A nonnegative power-of-two scale is exact on the proven
        // interval. The shift on FCVTZS absorbs the single-use multiply.
        // The two existing conversions stay in the base matrix.
        for d in &fold.schedule {
            if !matches!(region.actions.get(&d.value), Some(Action::Enter)) {
                continue;
            }
            let ScheduledOp::Unary(_, scaled) = d.op else {
                unreachable!()
            };
            if region.uses[&scaled] != 1 {
                continue;
            }
            if let Some((input, scale)) = with_literal(&region.ops, scaled, BinaryOp::Mul)
                && let Some(n) = (1u8..=32).find(|&n| scale == (1u64 << n) as f32)
                && fold.schedule.iter().any(|d| d.value == scaled)
            {
                region.actions.insert(d.value, Action::Scaled(input, n));
                assert!(region.actions.insert(scaled, Action::Fused).is_none());
                replace_batches(&mut removed, axes(&xy, scaled), OpKind::Mul);
            }
        }
        Some((
            Plan {
                xy,
                actions: region.actions,
                exports,
                route: (),
                stream: None,
                fill: BTreeMap::new(),
            },
            removed,
        ))
    }
}

fn axes(xy: &BTreeSet<ValueId>, v: ValueId) -> Variance {
    if xy.contains(&v) {
        Variance::COORDS
    } else {
        Variance::X
    }
}

fn replace_batches(removed: &mut OperationMatrix, axes: Variance, op: OpKind) {
    removed
        .record(axes, op, u128::from(BATCHES))
        .expect("replaced operation count overflow")
}

impl Op {
    pub(crate) fn instructions(self) -> u64 {
        match self {
            Op::Copy => 0,
            Op::Tables(t) => 2 * t.count() - 1,
            Op::Product(_) => 4,
            _ => 1,
        }
    }

    fn charge(self, issued: &mut OperationMatrix, axes: Variance, route: &mut routing::Inputs) {
        use OpKind as O;
        let mut record = |axes, op, n| {
            issued
                .record(axes, op, n)
                .expect("issued operation count overflow")
        };
        let op = match self {
            Self::Add => O::IAdd,
            Self::Sub => O::ISub,
            Self::Min => O::IMin,
            Self::Max => O::IMax,
            Self::Quantize(_) => O::TruncToInt,
            Self::High => O::IMul,
            Self::Tables(t) => {
                // Masks are hoisted. Every group that reaches this definition
                // needs a lookup per contributing input and one XOR per join.
                let n = u128::from(t.count());
                record(Variance::COORDS, O::Lookup, n);
                if n > 1 {
                    record(Variance::COORDS, O::BitXor, n - 1);
                }
                return;
            }
            Self::Copy => return,
            Self::Product(_) => {
                record(axes, O::IMul, 2);
                record(axes, O::Shr, 2);
                return;
            }
            _ => {
                let count = match self {
                    Self::ZipLow | Self::ZipHigh => &mut route.interleave,
                    Self::Even | Self::Odd => &mut route.split,
                    Self::Lower | Self::Upper => &mut route.extend,
                    Self::Gather => &mut route.gather,
                    Self::Transpose => &mut route.transpose,
                    Self::Broadcast => panic!("broadcast belongs to the constant row"),
                    _ => unreachable!("already charged arithmetic"),
                };
                *count = count.checked_add(1).expect("routing count overflow");
                return;
            }
        };
        record(axes, op, 1)
    }
}
impl Plan {
    // Absorb an exclusive chain of ORs only when the second source
    // occupies solely the complementary bits. Branches keep a normal exit.
    fn join_outputs(
        &mut self,
        scoped: &ScopedSchedule<Flow>,
        j: usize,
        removed: &mut OperationMatrix,
    ) -> Option<()> {
        let fold = &scoped.folds[j];
        let mut users: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for d in &fold.schedule {
            for v in operands(&d.op) {
                users.entry(v).or_default().push(d)
            }
        }
        let literal = |id| {
            let mut scope = Scope::Fold(j);
            loop {
                if let Some(d) = scoped.at(scope).0.iter().find(|d| d.value == id) {
                    return match d.op {
                        ScheduledOp::Const(k) => Some(k.bits()),
                        _ => None,
                    };
                }
                let Scope::Fold(k) = scope else { return None };
                scope = scoped.folds[k].parent;
            }
        };
        for original in core::mem::take(&mut self.exports) {
            let mut id = original;
            let mut mask = 0;
            while let Some([d]) = users.get(&id).map(Vec::as_slice) {
                let ScheduledOp::Binary(BinaryOp::BitOr, a, b) = d.op else {
                    break;
                };
                let Some(k) = literal(if id == a { b } else { a }) else {
                    break;
                };
                if k & u32::from(u16::MAX) != 0 {
                    break;
                }
                mask |= k;
                id = d.value;
                assert!(self.actions.insert(id, Action::Fused).is_none());
                replace_batches(removed, axes(&self.xy, id), OpKind::BitOr);
            }
            if id == original {
                return None;
            }
            self.fill.insert(id, (mask >> HALF) as u16);
            let v = Input::Value(original);
            self.actions.insert(id, Action::Compute(Op::Copy, v, v));
            self.exports.insert(id);
        }
        Some(())
    }

    pub(crate) fn constants(&self) -> BTreeSet<u16> {
        let mut splats: BTreeSet<_> = self.fill.values().copied().collect();
        if let Some(s) = &self.stream {
            splats.extend(s.step);
            splats.insert(s.limit);
        }
        for &act in self.actions.values() {
            if let Action::Compute(_, a, b) = act {
                for arg in [a, b] {
                    if let Input::Constant(k) = arg {
                        splats.insert(k);
                    }
                }
            }
        }
        splats
    }
    pub(crate) fn selectors(&self) -> BTreeSet<Mask> {
        let mut masks = BTreeSet::new();
        if let Some(s) = &self.stream {
            masks.insert(s.seed);
        }
        let enter = self
            .actions
            .values()
            .any(|a| matches!(a, Action::Enter | Action::Scaled(..)));
        for op in self
            .route
            .exit
            .into_iter()
            .chain(enter.then_some(self.route.enter))
        {
            if let Op::Tables(t) = op {
                masks.extend(t.masks().into_iter().flatten());
            }
        }
        masks
    }
    fn issued(&self, trips: u128) -> (OperationMatrix, routing::Inputs) {
        let mut out = OperationMatrix::default();
        let mut route = routing::Inputs::default();
        for (&v, &act) in &self.actions {
            let axes = axes(&self.xy, v);
            match act {
                Action::Enter | Action::Scaled(_, _) => {
                    self.route.enter.charge(&mut out, axes, &mut route)
                }
                Action::Induction => {
                    Op::Add.charge(&mut out, Variance::Y, &mut route);
                    Op::Add.charge(&mut out, Variance::COORDS, &mut route);
                    Op::Min.charge(&mut out, Variance::COORDS, &mut route);
                }
                Action::Fused => {}
                Action::Compute(op, ..) => op.charge(&mut out, axes, &mut route),
            }
            if self.exports.contains(&v) {
                for op in self.route.exit {
                    op.charge(&mut out, axes, &mut route)
                }
            }
        }
        // Only the nonconstant routes execute once per complete group.
        let mut route = routing::Inputs::from_row(
            route
                .row()
                .map(|n| n.checked_mul(trips).expect("routing count overflow")),
        );
        route.broadcast = self.constants().len() as u128 + self.selectors().len() as u128;
        (out, route)
    }
}

/// Sampling domain. A bound origin is part of the compiled entry's contract.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    pub shape: LatticeShape,
    pub origin: Option<[f32; 2]>,
}

impl From<LatticeShape> for Grid {
    fn from(shape: LatticeShape) -> Self {
        Self {
            shape,
            origin: None,
        }
    }
}

pub(crate) fn layouts(
    scoped: &ScopedSchedule<Flow>,
    grid: Grid,
    routes: &[Route],
) -> Vec<LaneLayout<(usize, Plan)>> {
    assert!(!routes.is_empty(), "empty matrix compilation");
    let mut layouts = Vec::new();
    if let Some(origin) = grid.origin {
        assert!(
            origin.into_iter().all(f32::is_finite),
            "nonfinite grid origin"
        );
    }
    let [width, height] = grid.shape.extent();
    let narrow =
        NonZeroU32::try_from(u32::try_from(SAMPLES).expect("register sample count overflow"))
            .expect("empty register map");
    assert!(narrow.get().is_multiple_of(BATCHES), "partial register map");
    let lanes = narrow.get() / BATCHES;
    for (j, fold) in scoped.folds.iter().enumerate() {
        let Some(col) = fold.schedule.iter().find_map(|d| match d.op {
            ScheduledOp::Write { col, lanes: n, .. } if n == lanes => Some(col),
            _ => None,
        }) else {
            continue;
        };
        let Some(ScheduledOp::Reduce {
            looping: looping @ Looping::Sweep { binder, .. },
            lo,
            hi,
            ..
        }) = scoped
            .at(fold.parent)
            .0
            .iter()
            .find(|d| d.value == fold.reduce)
            .map(|d| &d.op)
        else {
            continue;
        };
        let count = looping.range(*lo, *hi).expect("literal sweep");
        if *binder != col
            || count.stride != u64::from(lanes)
            || count.trips != u64::from(width / lanes)
            || !count.trips.is_multiple_of(u64::from(BATCHES))
        {
            continue;
        }
        let coordinates = (j == 1
            && fold
                .schedule
                .iter()
                .any(|d| matches!(d.op, ScheduledOp::Unary(UnaryOp::TruncToInt, _))))
        .then(|| Plan::coordinates(scoped, grid))
        .flatten();
        let Some((base, removed)) = Region::build(scoped, j, coordinates.as_ref()) else {
            continue;
        };
        // Price every provable single-stream plan beside the ordinary
        // computation. Register permutations reuse the same proofs.
        let streams = coordinates.and_then(|facts| base.inductions(scoped, facts, &removed));
        for (base, removed) in
            core::iter::once((base, removed)).chain(streams.into_iter().flatten())
        {
            for &route in routes {
                if !route.with_constant
                    && base
                        .exports
                        .iter()
                        .any(|id| matches!(base.actions[id], Action::Enter | Action::Scaled(..)))
                {
                    continue;
                }
                let mut plan = Plan {
                    stream: base.stream.as_ref().map(|s| s.placed(route)),
                    xy: base.xy.clone(),
                    route,
                    actions: base.actions.clone(),
                    exports: base.exports.clone(),
                    fill: BTreeMap::new(),
                };
                let mut removed = removed.clone();
                if route.with_constant && plan.join_outputs(scoped, j, &mut removed).is_none() {
                    continue;
                }
                let groups = LatticeShape::new([width / narrow, height]);
                let (issued, routing) = plan.issued(u128::from(groups.evals(Variance::COORDS)));
                layouts.push(LaneLayout {
                    lanes: narrow,
                    groups,
                    removed,
                    issued,
                    routing,
                    layout: (j, plan),
                });
            }
        }
    }
    layouts
}

#[cfg(test)]
mod range_tests {
    use super::*;

    #[test]
    fn routing_repeats_for_every_group_but_hoisted_constants_do_not() {
        let [a, sum] = [1, 2].map(ValueId);
        let plan = Plan {
            stream: None,
            xy: BTreeSet::from([a, sum]),
            route: Route {
                order: core::array::from_fn(|i| i),
                enter: Op::Gather,
                exit: [Op::Lower, Op::Upper],
                with_constant: false,
            },
            actions: BTreeMap::from([
                (a, Action::Enter),
                (
                    sum,
                    Action::Compute(Op::Add, Input::Value(a), Input::Constant(7)),
                ),
            ]),
            exports: BTreeSet::from([sum]),
            fill: BTreeMap::new(),
        };
        for trips in [1, 19] {
            let (work, routing) = plan.issued(trips);
            assert_eq!(work.row(Variance::COORDS)[OpKind::IAdd], 1);
            assert_eq!(routing.gather, trips);
            assert_eq!(routing.extend, 2 * trips);
            assert_eq!(routing.broadcast, 1);
        }
    }

    #[test]
    fn narrow_only_after_full_product_and_only_at_an_exclusive_shift() {
        let [a, b, p, y] = [1, 2, 3, 4].map(ValueId);
        let mul = ScheduledOp::Binary(BinaryOp::IMul, a, b);
        let mut region = Region {
            coordinates: None,
            ops: BTreeMap::from([(p, &mul)]),
            uses: BTreeMap::from([(p, 1)]),
            bounds: BTreeMap::from([
                (a, Range { lo: 0, hi: 16384 }),
                (b, Range { lo: 0, hi: 49152 }),
            ]),
            actions: BTreeMap::new(),
        };
        let shift = |op, n| Def {
            value: y,
            op: ScheduledOp::ShiftImm(op, p, n),
            variance: Variance::X,
        };
        assert!(
            matches!(region.step(&shift(ShiftOp::Sar,14)),Some((Action::Compute(Op::Product(14),..),Range{hi:49152,..},Some(id))) if id==p)
        );
        assert!(
            region.step(&shift(ShiftOp::Sar, 13)).is_none(),
            "output too wide"
        );
        region.bounds.get_mut(&a).unwrap().hi = 65535;
        assert!(
            region.step(&shift(ShiftOp::Sar, 16)).is_none(),
            "signed product could wrap"
        );
        assert!(region.step(&shift(ShiftOp::Shr, 16)).is_some());
        region.uses.insert(p, 2);
        assert!(
            region.step(&shift(ShiftOp::Shr, 16)).is_none(),
            "extra consumer still needs the word"
        );
    }
}
