//! Experimental CPU schedule for sums guarded by open intervals in a captured table.
//! The domain for a band is a stable subsequence. A surviving row still runs its
//! per-sample predicate, even when the projection of the band has gaps.
use super::manifold::{DiscreteParam, Manifold, PlaneRegion, UniformBlock};
use alloc::{sync::Arc, vec, vec::Vec};
use pixelflow_ir::{
    Bound, ExprArena, ExprId, ExprNode as E, Fold, Kernel, Lit, Monoid, OpKind as Op, Uniform,
};

struct Domain {
    source: Arc<[f32]>,
    width: usize,
    columns: [usize; 2],
    count: Uniform,
    param: DiscreteParam,
    compact: Arc<Vec<f32>>,
}

impl Domain {
    fn restrict(&mut self, min: f32, max: f32) -> usize {
        let [l, h] = self.columns;
        let dst = Arc::get_mut(&mut self.compact).expect("previous band still reads the table");
        let mut used = 0;
        for row in self.source.chunks_exact(self.width) {
            if row[l] < max && row[h] > min && row[l] < row[h] {
                dst[used..used + self.width].copy_from_slice(row);
                used += self.width;
            }
        }
        used / self.width
    }
}

// Compaction renumbers the binder. It must occur only as this table's row,
// and all reads of the table must use that binder.
fn row_local(a: &ExprArena, body: ExprId, table: ExprId, index: ExprId) -> bool {
    let mut seen = vec![false; a.len()];
    let mut work = vec![body];
    while let Some(id) = work.pop() {
        if core::mem::replace(&mut seen[id.0 as usize], true) {
            continue;
        }
        match a.node(id) {
            E::Ternary(Op::Gather, b, x, y) if b == table && y == index => work.push(x),
            E::Buffer(_) | E::Reduce { .. } | E::Placeholder(_) | E::Param(_) | E::Var(2..) => {
                return false;
            }
            _ => work.extend(a.children(id)),
        }
    }
    true
}

struct Candidate {
    table: ExprId,
    projection: ExprId,
    columns: [usize; 2],
}
fn candidate(a: &ExprArena, body: ExprId, fold: Fold, len: u64) -> Option<Candidate> {
    if fold != Fold::new(Monoid::SUM, fold.binder()) {
        return None;
    }
    let E::Ternary(Op::If, mask, _, zero) = a.node(body) else {
        return None;
    };
    let E::Const(Lit::Real(0.)) = a.node(zero) else {
        return None;
    };
    let E::Binary(Op::BitAnd, left, right) = a.node(mask) else {
        return None;
    };
    let E::Binary(Op::Gt, projection, lo) = a.node(left) else {
        return None;
    };
    let E::Binary(Op::Lt, p, hi) = a.node(right) else {
        return None;
    };
    let E::Ternary(Op::Gather, table, x, index) = a.node(lo) else {
        return None;
    };
    let E::Ternary(Op::Gather, b, z, j) = a.node(hi) else {
        return None;
    };
    let E::Buffer(slot) = a.node(table) else {
        return None;
    };
    let decl = a.buffer_decl(slot);
    if p != projection
        || b != table
        || index != j
        || !matches!(a.node(index),E::Var(v) if v==fold.binder().var())
        || len != u64::from(decl.height)
        || !row_local(a, body, table, index)
    {
        return None;
    }
    let column = |id| {
        let E::Const(Lit::Real(x)) = a.node(id) else {
            return None;
        };
        (x >= 0. && x < decl.width as f32 && x as usize as f32 == x).then_some(x as usize)
    };
    Some(Candidate {
        table,
        projection,
        columns: [column(x)?, column(z)?],
    })
}

/// One projected field and all qualifying sums sharing it. Scratch is worker-local.
pub struct ActiveBands {
    extent: [usize; 2],
    rows: usize,
    project: Manifold,
    projected: Arc<Vec<f32>>,
    plane: DiscreteParam,
    program: Manifold,
    domains: Vec<Domain>,
    values: UniformBlock,
    inputs: UniformBlock,
}

impl ActiveBands {
    /// Returns None without an eligible sum or if a table has no snapshot.
    #[must_use]
    pub fn compile(field: &Kernel, extent: [u32; 2], rows: u32) -> Option<Self> {
        assert!(rows > 0 && rows <= extent[1] && extent[0] > 0);
        assert!(
            extent.iter().all(|&n| n <= 1 << 23),
            "pixel centers must be exact"
        );
        let field = field.linked();
        if field
            .buffers()
            .iter()
            .any(|d| !field.buffer_data().any(|(id, _)| id == d.id))
        {
            return None;
        }
        let mut a = ExprArena::new();
        let root = a.splice_term(field.term());
        // Replacing an expression under differentiation would change its derivative.
        if a.nodes().any(|(_, n)| matches!(n, E::Binary(Op::Dwrt, ..))) {
            return None;
        }
        let mut dst = ExprArena::new();
        let mut replace = Vec::new();
        let mut domains = Vec::new();
        let plane = DiscreteParam::new(extent);
        let sample = dst.splice_term(plane.nearest().term());
        let mut projection = None;
        for (id, node) in a.nodes() {
            let E::Reduce {
                fold,
                lo: Bound::Lit(0),
                hi: Bound::Lit(n),
                body,
            } = node
            else {
                continue;
            };
            let Some(c) = candidate(&a, body, fold, n) else {
                continue;
            };
            if *projection.get_or_insert(c.projection) != c.projection {
                continue;
            }
            let E::Buffer(slot) = a.node(c.table) else {
                unreachable!()
            };
            let d = a.buffer_decl(slot);
            let source = field
                .buffer_data()
                .find(|(id, _)| *id == d.id)
                .expect("missing table")
                .1;
            let param = DiscreteParam::new([d.width, d.height]);
            let slot = dst.declare_buffer(param.nearest().buffers()[0]);
            let table = dst.push_buffer(slot);
            // Use exactly the samples that supplied the extrema, including
            // at strict boundaries under multiply-add contraction.
            let E::Ternary(Op::If, mask, _, _) = a.node(body) else {
                unreachable!()
            };
            let guard = dst.splice_replacing(&a, mask, &[(c.table, table), (c.projection, sample)]);
            let term = dst.splice_replacing(&a, body, &[(c.table, table), (mask, guard)]);
            let count = Uniform::new(0.);
            let end = dst.splice_term(count.kernel().term());
            let sum = dst.push_reduce(fold, Bound::Lit(0), Bound::Value(end), term);
            replace.push((id, sum));
            domains.push(Domain {
                source: source.clone(),
                width: d.width as usize,
                columns: c.columns,
                count,
                param,
                compact: Arc::new(vec![0.; source.len()]),
            });
        }
        let mut coord = ExprArena::new();
        let p = coord.splice(&a, projection?);
        if coord.nodes().any(|(_, node)| {
            !matches!(
                node,
                E::Var(0..=1)
                    | E::Const(_)
                    | E::Uniform(_)
                    | E::Unary(..)
                    | E::Binary(..)
                    | E::Ternary(..)
            )
        }) {
            return None;
        }
        let project = Manifold::compile(&Kernel::from_parts(coord, p), extent);
        let r = dst.splice_replacing(&a, root, &replace);
        let mut rewritten = Kernel::from_parts(dst, r);
        for (id, v) in field.buffer_data() {
            if rewritten.buffers().iter().any(|d| d.id == id) {
                rewritten = rewritten.with_buffer_data(id, v.clone());
            }
        }
        let tail = extent[1] % rows;
        let program = Manifold::compile_regions(
            &rewritten,
            [extent[0], rows],
            (tail != 0).then_some([extent[0], tail]),
        );
        let extent = extent.map(|n| n as usize);
        Some(Self {
            extent,
            rows: rows as usize,
            inputs: project.block(),
            values: program.block(),
            project,
            program,
            domains,
            plane,
            projected: Arc::new(vec![0.; extent[0] * extent[1]]),
        })
    }

    /// Set a source argument wherever it is used.
    pub fn set(&mut self, u: Uniform, v: f32) {
        let in_project = self.inputs.get(u).is_ok();
        if in_project {
            self.inputs.set(u, v).expect("projection argument");
        }
        if !in_project || self.values.get(u).is_ok() {
            self.values.set(u, v).expect("unknown field argument");
        }
    }

    /// Number of reductions narrowed per band.
    #[must_use]
    pub fn reductions(&self) -> usize {
        self.domains.len()
    }

    /// Render sequential worker bands, returning retained and original row counts.
    pub fn render(&mut self, out: &mut [u32]) -> (usize, usize) {
        let [w, h] = self.extent;
        assert_eq!(out.len(), w * h);
        self.project.with_uniforms(&self.inputs).collapse_rows(
            PlaneRegion::rows(w, 0, h),
            Arc::get_mut(&mut self.projected).expect("projection still in use"),
            w,
        );
        let mut args = Vec::with_capacity(self.domains.len() + 1);
        let mut kept = 0;
        let mut total = 0;
        for (band, pixels) in out.chunks_mut(self.rows * w).enumerate() {
            let top = band * self.rows;
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &x in &self.projected[top * w..top * w + pixels.len()] {
                assert!(x.is_finite(), "nonfinite projected coordinate");
                min = min.min(x);
                max = max.max(x);
            }
            args.clear();
            args.push(self.plane.snapshot(self.projected.clone()));
            for d in &mut self.domains {
                let n = d.restrict(min, max);
                self.values
                    .set(d.count, n as f32)
                    .expect("missing reduction bound");
                args.push(d.param.snapshot(d.compact.clone()));
                kept += n;
                total += d.source.len() / d.width;
            }
            self.program
                .with_inputs(&args)
                .with_uniforms(&self.values)
                .collapse_int_rows(PlaneRegion::rows(w, top, pixels.len() / w), pixels, w);
        }
        (kept, total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::DiscreteManifold;

    fn intervals(term: impl FnOnce(Kernel, &Kernel) -> Kernel) -> (Kernel, Uniform) {
        let data = DiscreteManifold::new(
            vec![
                1.5, 2.5, 100., 3., 5., 9., -1., 0.5, 25., 0., 1., 2., 0., 1., 3.,
            ],
            3,
            5,
        )
        .kernel();
        let shift = Uniform::new(0.);
        let p = Kernel::y().add(&shift.kernel());
        let sum = Kernel::sum_over(5, |i| {
            let value = |x: f32| data.at(Kernel::constant(x), i.clone());
            p.gt(&value(0.))
                .and(&p.lt(&value(1.)))
                .select(term(value(2.), i), Kernel::constant(0.))
        });
        (sum, shift)
    }

    #[test]
    fn strict_endpoints_empty_bands_tail_and_rebinding() {
        let (sum, shift) = intervals(|v, _| v);
        let mut plan = ActiveBands::compile(&sum, [7, 5], 2).expect("interval sum");
        let mut out = [0u32; 35];
        // The second band overlaps (1.5,2.5) only at the excluded endpoint.
        assert_eq!(plan.render(&mut out), (4, 15));
        for (line, expected) in out.chunks_exact(7).zip([5f32, 0., 0., 9., 9.]) {
            assert_eq!(line, [expected.to_bits(); 7]);
        }
        plan.set(shift, 10.);
        assert_eq!(plan.render(&mut out), (0, 15));
        assert_eq!(out, [0; 35]);
    }

    #[test]
    fn renumbering_cannot_change_the_summand() {
        let (sum, _) = intervals(|v, i| v.add(i));
        assert!(ActiveBands::compile(&sum, [7, 5], 2).is_none());
    }
}
