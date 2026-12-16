//! Forward interval evaluation of the selected reads. Frame-wide expressions
//! are factored out of the spatial walk, including the lowered trig arithmetic.
use super::*;
use crate::IndexRange;
use alloc::collections::BTreeMap;
use pixelflow_ir::{Lit, arena::UniformDecl, variance};
use pixelflow_search::egraph::Interval;

enum Step {
    X,
    Y,
    Binary(OpKind, usize, usize),
    Floor(usize),
    Neg(usize),
    MulAdd(usize, usize, usize),
}

#[derive(Default)]
pub(crate) struct Window {
    fixed: Vec<(usize, ExprNode)>,
    moving: Vec<(usize, Step)>,
    slots: Vec<usize>,
    nodes: usize,
    tests: Vec<(usize, Interval)>,
    reads: Vec<[usize; 2]>,
}

fn index(id: ExprId) -> usize {
    id.0 as usize
}

fn point(x: f32) -> Option<Interval> {
    x.is_finite().then(|| Interval::point(x))
}

fn binary(op: OpKind, x: Interval, y: Interval) -> Option<Interval> {
    let [a, b] = x.endpoints()?;
    let [c, d] = y.endpoints()?;
    let (lo, hi) = match op {
        OpKind::Add => (a + c, b + d),
        OpKind::Sub => (a - d, b - c),
        OpKind::Mul | OpKind::Div => {
            if op == OpKind::Div && c <= 0. && d >= 0. {
                return None;
            }
            let apply = |u: f32, v: f32| if op == OpKind::Mul { u * v } else { u / v };
            let corners = [apply(a, c), apply(a, d), apply(b, c), apply(b, d)];
            (
                corners.into_iter().reduce(f32::min)?,
                corners.into_iter().reduce(f32::max)?,
            )
        }
        _ => return None,
    };
    Some(point(lo.next_down())?.hull(point(hi.next_up())?))
}

impl Window {
    pub(crate) fn new(
        src: &ExprArena,
        reads: impl Iterator<Item = [ExprId; 2]>,
        bounds: &BTreeMap<ExprId, f32>,
        uniforms: &[UniformDecl],
    ) -> Self {
        let mut a = ExprArena::new();
        let mut lower = |id| {
            let mut fragment = ExprArena::new();
            let root = fragment.splice(src, id);
            let root = pixelflow_ir::passes::expand_transcendentals(&mut fragment, root);
            index(a.splice(&fragment, root))
        };
        let reads: Vec<_> = reads.map(|p| p.map(&mut lower)).collect();
        if reads.is_empty() {
            return Self::default();
        }
        let tests = bounds
            .iter()
            .map(|(&id, &limit)| {
                (
                    lower(id),
                    Interval::point(-limit).hull(Interval::point(limit)),
                )
            })
            .collect();
        let mut w = Self {
            reads,
            tests,
            nodes: a.len(),
            ..Self::default()
        };
        for u in a.uniforms() {
            let Some(slot) = uniforms.iter().position(|d| d.id == u.id) else {
                return Self::default();
            };
            w.slots.push(slot);
        }
        let deps = variance::table(a.dag());
        for (id, n) in a.nodes() {
            let v = deps[a.at(id)];
            if v.depends_on_binder() {
                return Self::default();
            }
            if !v.depends_on_x() && !v.depends_on_y() {
                w.fixed.push((index(id), n));
                continue;
            }
            let step = match n {
                ExprNode::Var(0) => Step::X,
                ExprNode::Var(1) => Step::Y,
                ExprNode::Ternary(OpKind::MulAdd, l, r, c) => {
                    Step::MulAdd(index(l), index(r), index(c))
                }
                ExprNode::Unary(OpKind::Neg, i) => Step::Neg(index(i)),
                ExprNode::Unary(OpKind::Floor, i) => Step::Floor(index(i)),
                ExprNode::Binary(
                    op @ (OpKind::Add | OpKind::Sub | OpKind::Mul | OpKind::Div),
                    l,
                    r,
                ) => Step::Binary(op, index(l), index(r)),
                _ => return Self::default(),
            };
            w.moving.push((index(id), step));
        }
        w
    }

    pub(crate) fn visit(
        &self,
        region: crate::PlaneRegion,
        values: &[f32],
        extent: [usize; 2],
        mut request: impl FnMut(IndexRange),
    ) {
        // A worker owns its interval scratch for this walk. As with unknown
        // projections, over-budget projections demand the complete plane.
        match self.nodes {
            1..=128 => self.evaluate::<128>(region, values, extent, request),
            129..=512 => self.evaluate::<512>(region, values, extent, request),
            513..=2048 => self.evaluate::<2048>(region, values, extent, request),
            _ => request(IndexRange::new(0, 0, extent[0], extent[1])),
        }
    }

    #[inline(never)]
    fn evaluate<const N: usize>(
        &self,
        region: crate::PlaneRegion,
        values: &[f32],
        extent: [usize; 2],
        request: impl FnMut(IndexRange),
    ) {
        Evaluation {
            plan: self,
            values: &mut [None; N][..self.nodes],
            ranges: &mut [None; N][..self.nodes],
        }
        .visit(region, values, extent, request);
    }
}

struct Evaluation<'a> {
    plan: &'a Window,
    values: &'a mut [Option<Lit>],
    ranges: &'a mut [Option<Interval>],
}

impl Evaluation<'_> {
    fn bind(&mut self, values: &[f32]) -> Option<()> {
        for &(id, ref n) in &self.plan.fixed {
            let get = |i: ExprId| self.values[index(i)];
            let lit = match *n {
                ExprNode::Const(v) => v,
                ExprNode::Uniform(u) => Lit::Real(values[self.plan.slots[u.0 as usize]]),
                ExprNode::Unary(op, i) => op.eval_unary(get(i)?)?,
                ExprNode::Binary(op, l, r) => op.eval_binary(get(l)?, get(r)?)?,
                ExprNode::Ternary(op, x, y, z) => op.eval_ternary(get(x)?, get(y)?, get(z)?)?,
                _ => return None,
            };
            self.values[id] = Some(lit);
            self.ranges[id] = lit.real().and_then(point);
        }
        Some(())
    }

    fn direct(&self) -> bool {
        self.plan
            .moving
            .iter()
            .all(|(_, s)| matches!(s, Step::X | Step::Y))
    }

    fn project(&mut self, axes: [Interval; 2], extent: [usize; 2]) -> Option<Option<IndexRange>> {
        for &(id, ref step) in &self.plan.moving {
            let get = |i: usize| self.ranges[i];
            let interval = match *step {
                Step::X => axes[0],
                Step::Y => axes[1],
                Step::Binary(op, l, r) => binary(op, get(l)?, get(r)?)?,
                Step::MulAdd(l, r, c) => {
                    binary(OpKind::Add, binary(OpKind::Mul, get(l)?, get(r)?)?, get(c)?)?
                }
                Step::Neg(i) => binary(OpKind::Sub, point(0.)?, get(i)?)?,
                Step::Floor(i) => {
                    let [lo, hi] = get(i)?.endpoints()?;
                    point(lo.floor())?.hull(point(hi.floor())?)
                }
            };
            self.ranges[id] = Some(interval);
        }
        // Allow for contraction and reassociation between interval and JIT code.
        const MARGIN: f32 = 1.;
        for &(id, crop) in &self.plan.tests {
            let [lo, hi] = self.ranges[id]?.endpoints()?;
            if point(lo - MARGIN)?
                .hull(point(hi + MARGIN)?)
                .intersect(crop)
                .endpoints()
                .is_none()
            {
                return Some(None);
            }
        }
        let mut lo = extent;
        let mut hi = [0; 2];
        for read in &self.plan.reads {
            for axis in 0..2 {
                let [a, b] = self.ranges[read[axis]]?.endpoints()?;
                let margin = if self.direct() { 0. } else { MARGIN };
                lo[axis] = lo[axis].min(((a - margin) as usize).min(extent[axis] - 1));
                hi[axis] = hi[axis].max(((b + margin) as usize).min(extent[axis] - 1));
            }
        }
        Some(Some(IndexRange::new(
            lo[0],
            lo[1],
            hi[0] + 1 - lo[0],
            hi[1] + 1 - lo[1],
        )))
    }

    fn visit(
        &mut self,
        region: crate::PlaneRegion,
        values: &[f32],
        extent: [usize; 2],
        mut request: impl FnMut(IndexRange),
    ) {
        let origin = region.origin();
        let full = IndexRange::new(0, 0, extent[0], extent[1]);
        if self.plan.reads.is_empty() || self.bind(values).is_none() {
            return request(full);
        }
        if origin.iter().any(|v| !v.is_finite()) {
            return request(full);
        }
        self.split(
            origin,
            extent,
            IndexRange::new(0, 0, region.width, region.rows),
            &mut request,
        );
    }

    // Reject whole distant bands first. Split oblique images before
    // taking their hull so a long diagonal doesn't claim the entire plane.
    fn split(
        &mut self,
        origin: [f32; 2],
        extent: [usize; 2],
        r: IndexRange,
        request: &mut impl FnMut(IndexRange),
    ) {
        let start = [r.x0(), r.y0()];
        let size = [r.width(), r.rows()];
        let axes = core::array::from_fn(|i| {
            let end = start[i] + size[i] - 1;
            Interval::point(origin[i] + start[i] as f32)
                .hull(Interval::point(origin[i] + end as f32))
        });
        let rect = match self.project(axes, extent) {
            Some(Some(r)) => r,
            Some(None) => return,
            None => return request(IndexRange::new(0, 0, extent[0], extent[1])),
        };
        const BLOCK: usize = 16;
        if (r.width() <= BLOCK && r.rows() <= BLOCK)
            || (rect.width() <= BLOCK && rect.rows() <= BLOCK)
            || self.plan.tests.is_empty() && self.direct()
        {
            return request(rect);
        }
        let i = usize::from(r.rows() > r.width());
        let mut left = size;
        left[i] /= 2;
        let mut right = size;
        right[i] -= left[i];
        let mut next = start;
        next[i] += left[i];
        self.split(
            origin,
            extent,
            IndexRange::new(start[0], start[1], left[0], left[1]),
            request,
        );
        self.split(
            origin,
            extent,
            IndexRange::new(next[0], next[1], right[0], right[1]),
            request,
        );
    }
}
