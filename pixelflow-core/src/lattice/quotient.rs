//! Factor a requested family over finite product domains.
//! Each stage is an ordinary compiled field over a smaller lattice.
//! No host code evaluates a term or combines samples.
use crate::{
    DiscreteArgument, DiscreteManifold, DiscreteParam, IndexRange, Kernel, Lattice, Manifold,
    Monoid,
};
use alloc::{sync::Arc, vec, vec::Vec};
use pixelflow_search::egraph::quotient::{Cells, Family};

struct Stage {
    program: Manifold,
    width: usize,
    inputs: Vec<usize>,
    output: DiscreteParam,
}

/// A candidate for a whole one-dimensional demand. Each slot is immutable
/// during a collapse. The same code accepts fresh discrete arguments.
pub struct Quotient {
    op: Monoid,
    stages: Vec<Stage>,
    digits: Vec<u8>,
}

impl Quotient {
    /// Construct an alternative for the whole demand. No data are sampled.
    #[must_use]
    pub fn compile(k: &Kernel, width: usize) -> Option<Self> {
        let family = Family::derive(k, width)?;
        let digits = family.schedule(width, false);
        Some(Self::build(family, width, digits))
    }
    /// Chosen factors from the finest to the coarsest domain.
    #[must_use]
    pub fn radices(&self) -> &[u8] {
        &self.digits
    }
    pub(crate) fn choose(k: &Kernel, width: usize) -> Option<Self> {
        let family = Family::derive(k, width)?;
        let digits = family.schedule(width, true);
        (!digits.is_empty()).then(|| Self::build(family, width, digits))
    }
    fn build(family: Family, width: usize, digits: Vec<u8>) -> Self {
        let mut plan = Self {
            op: family.op,
            stages: vec![],
            digits,
        };
        let leaf = plan.push(family.values, family.width, vec![]);
        plan.factor(leaf, width, family.selected, 0);
        plan
    }
    fn push(&mut self, field: Kernel, width: usize, inputs: Vec<usize>) -> usize {
        let extent = [width as u32, 1];
        let program = Manifold::compile(&field, extent);
        let index = self.stages.len();
        self.stages.push(Stage {
            program,
            width,
            inputs,
            output: DiscreteParam::new(extent),
        });
        index
    }
    fn factor(&mut self, input: usize, demand: usize, mask: Cells, depth: usize) -> usize {
        let n = self.stages[input].width;
        let op = self.op;
        let r = self.digits[depth] as usize;
        let x = Kernel::x();
        let z = Kernel::constant(0.);
        let unit = Kernel::constant(op.identity().real().expect("real monoid"));
        let source = self.stages[input].output.nearest();
        let read = |i: &Kernel| {
            let v = source.at(i, &z);
            if n.is_multiple_of(r) {
                v
            } else {
                i.lt(&Kernel::constant(n as f32)).select(v, &unit)
            }
        };
        let scale = Kernel::constant(r as f32);
        let parent = x.mul(&Kernel::constant(1. / r as f32)).floor();
        let split = mask.split(r);
        let mut inputs = vec![input];
        let mut contributions = Vec::new();
        if n > r {
            let start = x.mul(&scale);
            let terms: Vec<_> = (0..r)
                .map(|u| read(&start.add(&Kernel::constant(u as f32))))
                .collect();
            let group = self.push(Kernel::fold(op, &terms), n.div_ceil(r), vec![input]);
            let external = self.factor(group, demand.div_ceil(r), split.common, depth + 1);
            inputs.push(external);
            contributions.push(self.stages[external].output.nearest().at(&parent, &z));
        }
        let base = parent.mul(&scale);
        // On an integer lattice a cut at k is x > base + (k-1).
        // Reuse the same address expression as the corresponding sample.
        let cut = |k: u32| x.gt(&base.add(&Kernel::constant((k - 1) as f32)));
        for (digit, mut bits) in split.residual.into_iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let v = read(&base.add(&Kernel::constant(digit as f32)));
            if u32::from(bits) == (1u32 << r) - 1 {
                contributions.push(v);
                continue;
            }
            let mut predicate: Option<Kernel> = None;
            while bits != 0 {
                let lo = bits.trailing_zeros();
                let hi = lo + (bits >> lo).trailing_ones();
                bits &= !((1u32 << hi) - 1) as u16;
                let below = |k: u32| x.le(&base.add(&Kernel::constant((k - 1) as f32)));
                let interval = if lo == 0 {
                    below(hi)
                } else if hi == r as u32 {
                    cut(lo)
                } else {
                    cut(lo).and(&below(hi))
                };
                predicate = Some(match predicate {
                    None => interval,
                    Some(p) => p.or(&interval),
                });
            }
            contributions.push(predicate.expect("nonempty cell").select(v, &unit));
        }
        self.push(Kernel::fold(op, &contributions), demand, inputs)
    }
    /// Number of sequential lattice collapses on the dependency path.
    #[must_use]
    pub fn stages(&self) -> usize {
        self.stages.len()
    }
    /// Total tabulated points, including the source and all intermediates.
    #[must_use]
    pub fn points(&self) -> usize {
        self.stages.iter().map(|s| s.width).sum()
    }
    /// Evaluate the prepared schedule against one immutable input snapshot.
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
