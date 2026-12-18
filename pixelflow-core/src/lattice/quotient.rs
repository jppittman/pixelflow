//! Ordered products of finite demands. Each producer is an ordinary field
//! over a lattice. The plan contains no samples, only immutable edges to
//! earlier planes. The same stages accept fresh snapshots on every pull.
use crate::{
    DiscreteArgument, DiscreteManifold, DiscreteParam, IndexRange, Kernel, Lattice, Manifold,
    Monoid,
};
use alloc::{sync::Arc, vec, vec::Vec};
pub use pixelflow_search::egraph::quotient::ProductCost;
use pixelflow_search::egraph::quotient::{Cells, Family, Use};

struct Stage<T> {
    program: T,
    width: usize,
    inputs: Vec<usize>,
    output: DiscreteParam,
}

/// A prepared alternative for a whole one-dimensional demand.
pub struct Quotient {
    stages: Vec<Stage<Manifold>>,
    digits: Vec<u32>,
}

impl Quotient {
    /// Prepare a product for repeated execution without inspecting any samples.
    #[must_use]
    pub fn compile(k: &Kernel, width: usize) -> Option<Self> {
        Self::prepare(k, width, |f| f.schedule(Use::Prepared))
    }

    /// Reprice the same legal alternatives for this target. Returns None if
    /// direct evaluation wins or the field has no certified factorization.
    #[must_use]
    pub fn priced(k: &Kernel, width: usize, cost: &impl ProductCost) -> Option<Self> {
        Self::prepare(k, width, |f| f.choose(cost))
    }

    pub(crate) fn choose(k: &Kernel, width: usize) -> Option<Self> {
        Self::prepare(k, width, |f| f.schedule(Use::Once))
    }
    fn prepare(k: &Kernel, width: usize, select: impl FnOnce(&Family) -> Vec<u32>) -> Option<Self> {
        let family = Family::derive(k, width)?;
        let digits = select(&family);
        if digits.is_empty() {
            return None;
        }
        let plan = Plan::new(family, width, &digits);
        let stages = plan
            .stages
            .into_iter()
            .map(|stage| Stage {
                program: Manifold::compile(&stage.program, [stage.width as u32, 1]),
                width: stage.width,
                inputs: stage.inputs,
                output: stage.output,
            })
            .collect();
        Some(Self { stages, digits })
    }
    /// Chosen factors from the finest to the coarsest domain.
    #[must_use]
    pub fn radices(&self) -> &[u32] {
        &self.digits
    }
    /// Number of sequential lattice collapses on the dependency path.
    #[must_use]
    pub fn stages(&self) -> usize {
        self.stages.len()
    }
    /// Total tabulated points including all intermediate planes.
    #[must_use]
    pub fn points(&self) -> usize {
        self.stages.iter().map(|s| s.width).sum()
    }
    /// Pull the complete demand against a single immutable input snapshot.
    #[must_use]
    pub fn collapse(&self, args: &[DiscreteArgument]) -> DiscreteManifold {
        let mut slots: Vec<DiscreteArgument> = Vec::with_capacity(self.stages.len());
        for (idx, stage) in self.stages.iter().enumerate() {
            let inputs: Vec<_> = stage.inputs.iter().map(|&i| slots[i].clone()).collect();
            let bound = stage
                .program
                .with_inputs(if idx == 0 { args } else { &inputs });
            let mut out = vec![0.; stage.width];
            Lattice::from_buffer(IndexRange::new(0, 0, stage.width, 1), &mut out).collapse(&bound);
            if idx + 1 == self.stages.len() {
                return DiscreteManifold::new(out, stage.width, 1);
            }
            slots.push(stage.output.snapshot(Arc::new(out)));
        }
        unreachable!("a quotient always has a root")
    }
}

struct Plan {
    stages: Vec<Stage<Kernel>>,
    op: Monoid,
    extension: usize,
}
impl Plan {
    fn new(family: Family, width: usize, digits: &[u32]) -> Self {
        // One terminal identity implements every omitted point of a
        // padded domain via the existing clamped lattice sampler. A group
        // wholly beyond the input therefore reduces to another identity.
        let capacity = digits.iter().product::<u32>() as usize;
        assert!(capacity >= family.width);
        let extension = usize::from(capacity > family.width);
        let values = if extension == 0 {
            family.values
        } else {
            let unit = Kernel::constant(family.op.identity().real().expect("real monoid"));
            Kernel::x()
                .lt(&Kernel::constant(family.width as f32))
                .select(family.values, unit)
        };
        let mut plan = Self {
            stages: vec![],
            op: family.op,
            extension,
        };
        let leaf = plan.push(values, family.width + extension, vec![]);
        plan.factor(leaf, width, family.selected, digits);
        plan
    }
    fn push(&mut self, program: Kernel, width: usize, inputs: Vec<usize>) -> usize {
        let output = DiscreteParam::new([width as u32, 1]);
        let i = self.stages.len();
        self.stages.push(Stage {
            program,
            width,
            inputs,
            output,
        });
        i
    }

    fn factor(&mut self, input: usize, demand: usize, mask: Cells, digits: &[u32]) -> usize {
        let (&radix, rest) = digits.split_first().expect("incomplete product");
        let n = self.stages[input].width - self.extension;
        let r = radix as usize;
        assert_eq!(rest.is_empty(), n <= r, "invalid final factor");
        let op = self.op;
        let x = Kernel::x();
        let z = Kernel::constant(0.);
        let unit = Kernel::constant(op.identity().real().expect("real monoid"));
        let source = self.stages[input].output.nearest();
        let scale = Kernel::constant(radix as f32);
        let parent = quotient(&x, radix);
        let split = mask.split();
        let mut inputs = vec![input];
        let mut contributions = Vec::new();
        if !rest.is_empty() {
            let start = x.mul(&scale);
            let merged = Kernel::over(op, 0..radix, |u| source.at(start.add(u), &z));
            let group = self.push(merged, n.div_ceil(r) + self.extension, vec![input]);
            let external = self.factor(group, demand.div_ceil(r), split.common, rest);
            inputs.push(external);
            contributions.push(self.stages[external].output.nearest().at(&parent, &z));
        }
        let base = parent.mul(&scale);
        let residual = split.residual;
        let local = Kernel::over(op, residual.support(radix), |u| {
            let i = base.add(u);
            residual.select(&i, &x, &source.at(&i, &z), &unit)
        });
        contributions.push(local);
        self.push(Kernel::fold(op, &contributions), demand, inputs)
    }
}

/// Euclidean quotient of lattice indices. A rounded reciprocal alone can
/// cross a cell seam. For nonbinary r >= 3 and x < 2^24 the estimate misses
/// by at most one (two roundings, each of relative error at most 2^-24).
/// Compare in the exact integer domain. Even a product above the last
/// representable index rounds to a value strictly greater than x.
fn quotient(x: &Kernel, r: u32) -> Kernel {
    let q = x.mul(&Kernel::constant(1. / r as f32)).floor();
    if r.is_power_of_two() {
        return q;
    }
    let scale = Kernel::constant(r as f32);
    let base = q.mul(&scale);
    let one = Kernel::constant(1.);
    let up = x.sub(&base).ge(&scale).select(&one, Kernel::constant(0.));
    let correction = base.gt(x).select(Kernel::constant(-1.), up);
    q.add(&correction)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quotient_at_high_and_low_seams() {
        for r in [3, 5, 7, 19, 23, 43, 60, 113, 257, 12347, 65537] {
            let k = quotient(&Kernel::x(), r);
            for start in [0, 1 << 19, (1 << 23) - 257, (1 << 24) - 1024] {
                let actual = IndexRange::new(start, 0, 1024, 1).bake(&k);
                for (offset, &v) in actual.buffer().iter().enumerate() {
                    let i = start + offset;
                    assert_eq!(v, (i / r as usize) as f32, "{i}/{r}");
                }
            }
        }
    }
}
