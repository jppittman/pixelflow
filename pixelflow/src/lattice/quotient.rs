//! Ordered products of finite demands. Each producer is an ordinary field
//! over a lattice. The plan contains no samples, only immutable edges to
//! earlier planes. The same stages accept fresh snapshots on every pull.
pub mod action;

use crate::search::egraph::quotient::{Cells, Family};
pub use crate::search::egraph::quotient::{ProductCost, Rates, Use, pricing};
use crate::{
    DiscreteArgument, DiscreteManifold, DiscreteParam, IndexRange, Kernel, Lattice, Manifold,
    Monoid,
};
use alloc::{sync::Arc, vec, vec::Vec};

use core::convert::Infallible;

#[derive(Clone, Copy)]
enum Source {
    Arguments,
    Plane(usize),
}

/// A single tabulation and the output identities it reads. Only the
/// prepared program changes when the target changes.
pub(crate) struct Stage {
    inputs: Vec<Source>,
    pub output: DiscreteParam,
}

impl Stage {
    /// Borrow external parameters at the source and follow exactly the
    /// selected edges at every other stage. The target supplies the ABI.
    pub(crate) fn bindings<'a, V, A: Clone>(
        &self,
        slots: &'a [V],
        args: &'a [A],
        bind: impl Fn(&'a V) -> A,
    ) -> alloc::borrow::Cow<'a, [A]> {
        if matches!(self.inputs.as_slice(), [Source::Arguments]) {
            return alloc::borrow::Cow::Borrowed(args);
        }
        let mut bindings = Vec::with_capacity(self.inputs.len());
        for &input in &self.inputs {
            match input {
                Source::Arguments => bindings.extend_from_slice(args),
                Source::Plane(i) => bindings.push(bind(&slots[i])),
            }
        }
        alloc::borrow::Cow::Owned(bindings)
    }
}

/// An immutable dependency graph. Keeping the programs separate lets
/// a backend borrow them either immutably (SIMD) or exclusively (Metal).
pub(crate) struct Layout(Vec<Stage>);
impl Layout {
    /// A whole pull owns its intermediate snapshots. The stages are
    /// topologically ordered and the last output is the demanded field.
    pub(crate) fn pull<P, V, E>(
        &self,
        programs: impl ExactSizeIterator<Item = P>,
        mut run: impl FnMut(P, &Stage, &[V]) -> Result<V, E>,
    ) -> Result<V, E> {
        assert_eq!(self.0.len(), programs.len(), "missing stage program");
        let mut slots = Vec::with_capacity(self.0.len());
        for (stage, program) in self.0.iter().zip(programs) {
            slots.push(run(program, stage, &slots)?);
        }
        Ok(slots.pop().expect("a product always has a root"))
    }
}

/// A selected product of ordinary fields. Compilation preserves the
/// extracted shape and every edge, including shared inputs.
pub struct Stages<P> {
    pub(crate) layout: Layout,
    pub(crate) programs: Vec<P>,
    digits: Vec<u32>,
}

/// A prepared product for the default SIMD target.
pub type Quotient = Stages<Manifold>;

impl Stages<Kernel> {
    fn new(digits: Vec<u32>) -> Self {
        Self {
            layout: Layout(vec![]),
            programs: vec![],
            digits,
        }
    }

    fn push(&mut self, program: Kernel, extent: [u32; 2], inputs: Vec<Source>) -> (Kernel, Source) {
        let output = DiscreteParam::new(extent);
        let index = self.programs.len();
        self.programs.push(program);
        self.layout.0.push(Stage { inputs, output });
        (output.nearest(), Source::Plane(index))
    }

    pub(crate) fn lower<T, E>(
        self,
        mut compile: impl FnMut(&Kernel, [u32; 2]) -> Result<T, E>,
    ) -> Result<Stages<T>, E> {
        let programs = self
            .programs
            .iter()
            .zip(&self.layout.0)
            .map(|(k, stage)| compile(k, stage.output.extent()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Stages {
            programs,
            layout: self.layout,
            digits: self.digits,
        })
    }
}

/// A target can consume the selected stages when it can bind their
/// intermediate planes. Its prices affect extraction, never saturation.
pub trait ProductBackend {
    /// One prepared field.
    type Program;
    /// Preparation errors propagated to the lattice caller.
    type Error;
    /// Prices of compilation, indexing and tabulation.
    const RATES: Rates;
    /// First-use admission is separate from the price of any one factor.
    /// Prepared and explicitly priced plans already requested this search.
    const ADMISSION: pricing::admission::Admission = pricing::admission::Admission::DEFAULT;
    /// Prepare one stage without running it.
    fn stage(&self, kernel: &Kernel, extent: [u32; 2]) -> Result<Self::Program, Self::Error>;
}

/// Finish a closed product using the backend's ordinary table and error types.
pub(crate) trait BakeProduct: ProductBackend + crate::LatticeBackend {
    fn bake_product(plan: Result<Stages<Self::Program>, Self::Error>) -> Self::Baked;
}

/// A finite field with a direct definition and optional equivalent
/// products. Selection is over shapes and expressions only.
pub trait ProductField {
    /// The complete, unfactored expression.
    fn direct(&self, extent: [u32; 2]) -> Kernel;
    /// Choose a schedule without compiling or evaluating either candidate.
    fn schedule(&self, extent: [u32; 2], pricing: Pricing<'_>) -> Schedule;
}

/// Keep the selected definition, including when direct evaluation wins.
pub enum Schedule {
    /// One complete field on the original domain.
    Direct(Kernel),
    /// A product over a chain of smaller reductions.
    Product(Stages<Kernel>),
}

/// Every field sees the same choice of device or caller prices.
#[derive(Clone, Copy)]
pub enum Pricing<'a> {
    /// Execution rates for a first pull or a prepared program.
    Target(Use, Rates),
    /// Compare candidate traversals at alternate rates.
    Custom(&'a dyn ProductCost),
}

impl ProductField for Kernel {
    fn direct(&self, _: [u32; 2]) -> Kernel {
        self.clone()
    }
    fn schedule(&self, [width, height]: [u32; 2], pricing: Pricing<'_>) -> Schedule {
        let width = width as usize;
        let Some(family) = (height == 1).then(|| Family::derive(self, width)).flatten() else {
            return Schedule::Direct(self.clone());
        };
        let digits = match pricing {
            Pricing::Target(usage, rates) => family.at_rates(usage, rates),
            Pricing::Custom(cost) => family.choose(cost),
        };
        if digits.is_empty() {
            return Schedule::Direct(self.clone());
        }
        Schedule::Product(Plan::new(family, width, digits).result)
    }
}

impl<B: ProductBackend> Lattice<B> {
    /// Prepare a reusable product. Ok(None) means there is no applicable
    /// product. A device failure always propagates to the caller.
    pub fn prepare_product(
        &self,
        k: &impl ProductField,
    ) -> Result<Option<Stages<B::Program>>, B::Error> {
        self.product(k, Pricing::Target(Use::Prepared, B::RATES))
    }

    /// Compare all legal products under caller-supplied target costs.
    pub fn price_product(
        &self,
        k: &impl ProductField,
        cost: &impl ProductCost,
    ) -> Result<Option<Stages<B::Program>>, B::Error> {
        self.product(k, Pricing::Custom(cost))
    }

    pub(crate) fn once(&self, k: &Kernel) -> Result<Option<Stages<B::Program>>, B::Error> {
        if !B::ADMISSION.explores(self.extent[0]) {
            return Ok(None);
        }
        self.product(k, Pricing::Target(Use::Once, B::RATES))
    }

    fn product(
        &self,
        k: &impl ProductField,
        pricing: Pricing<'_>,
    ) -> Result<Option<Stages<B::Program>>, B::Error> {
        match k.schedule(self.extent, pricing) {
            Schedule::Direct(_) => Ok(None),
            Schedule::Product(plan) => plan
                .lower(|k, shape| self.backend.stage(k, shape))
                .map(Some),
        }
    }

    pub(crate) fn prepared(
        &self,
        field: &impl ProductField,
        usage: Use,
    ) -> Result<Stages<B::Program>, B::Error> {
        let plan = match field.schedule(self.extent, Pricing::Target(usage, B::RATES)) {
            Schedule::Product(plan) => plan,
            Schedule::Direct(kernel) => {
                let mut plan = Stages::new(vec![]);
                plan.push(kernel, self.extent, vec![Source::Arguments]);
                plan
            }
        };
        plan.lower(|k, shape| self.backend.stage(k, shape))
    }
}

impl<P> Stages<P> {
    /// Chosen factors from the finest to the coarsest domain.
    #[must_use]
    pub fn radices(&self) -> &[u32] {
        &self.digits
    }
    /// Number of sequential lattice collapses on the dependency path.
    #[must_use]
    pub fn stages(&self) -> usize {
        self.layout.0.len()
    }
    /// Total tabulated points including all intermediate planes.
    #[must_use]
    pub fn points(&self) -> usize {
        self.layout
            .0
            .iter()
            .try_fold(0usize, |n, stage| {
                let [w, h] = stage.output.extent();
                n.checked_add((w as usize).checked_mul(h as usize)?)
            })
            .expect("product size exceeds host address space")
    }
}

impl Quotient {
    /// Prepare a product for repeated execution without inspecting any samples.
    #[must_use]
    pub fn compile(k: &Kernel, width: usize) -> Option<Self> {
        let Ok(plan) = Lattice::new([u32::try_from(width).ok()?, 1]).prepare_product(k);
        plan
    }

    /// Reprice the same legal alternatives for this target. Returns None if
    /// direct evaluation wins or the field has no certified factorization.
    #[must_use]
    pub fn priced(k: &Kernel, width: usize, cost: &impl ProductCost) -> Option<Self> {
        let Ok(plan) = Lattice::new([u32::try_from(width).ok()?, 1]).price_product(k, cost);
        plan
    }

    /// Pull the complete demand against a single immutable input snapshot.
    #[must_use]
    pub fn collapse(&self, args: &[DiscreteArgument]) -> DiscreteManifold {
        let Ok(out) = self.layout.pull(
            self.programs.iter(),
            |program, stage, slots: &[DiscreteArgument]| {
                let linked = stage.bindings(slots, args, Clone::clone);
                let bound = program.with_inputs(&linked);
                let [w, h] = stage.output.extent().map(|n| n as usize);
                let mut out = vec![0.; w.checked_mul(h).expect("product output overflow")];
                Lattice::from_buffer(IndexRange::new(0, 0, w, h), &mut out).collapse(&bound);
                Ok::<_, Infallible>(stage.output.snapshot(Arc::new(out)))
            },
        );
        out.into_table()
    }
}

struct Field {
    read: Kernel,
    width: usize,
    source: Source,
}

/// Indexing an existing table on its own lattice is already a materialized
/// input. Preserve the gather itself, including clamping and captures.
/// A conditional can supply the first virtual endpoint directly. Later
/// groups each materialize at most one extra identity.
fn indexed(k: &Kernel) -> bool {
    use crate::ir::{ExprData, OpKind};
    let root = k.root();
    if !matches!(root.get(), ExprData::Op(OpKind::Gather)) {
        return false;
    }
    let [buffer, x, y] = *root.kids() else {
        unreachable!("gather arity")
    };
    matches!(*buffer, ExprData::Buffer(_))
        && *x == ExprData::Var(0)
        && matches!(*y, ExprData::Const(_))
}

struct Plan {
    result: Stages<Kernel>,
    op: Monoid,
    extension: usize,
}
impl Plan {
    fn new(family: Family, width: usize, digits: Vec<u32>) -> Self {
        // One terminal identity implements every omitted point of a
        // padded domain via the existing clamped lattice sampler. A group
        // wholly beyond the input therefore reduces to another identity.
        let capacity = digits.iter().product::<u32>() as usize;
        assert!(capacity >= family.width);
        let extension = usize::from(capacity > family.width);
        let reuse = indexed(&family.values);
        let values = if extension == 0 {
            family.values
        } else {
            let unit = Kernel::constant(family.op.identity().real().expect("real monoid"));
            Kernel::x()
                .lt(&Kernel::constant(family.width as f32))
                .select(family.values, unit)
        };
        let mut plan = Self {
            result: Stages::new(vec![]),
            op: family.op,
            extension,
        };
        let leaf = if reuse {
            Field {
                read: values,
                width: family.width + extension,
                source: Source::Arguments,
            }
        } else {
            plan.push(values, family.width + extension, vec![Source::Arguments])
        };
        plan.factor(leaf, width, family.selected, &digits);
        plan.result.digits = digits;
        plan
    }
    fn push(&mut self, program: Kernel, width: usize, inputs: Vec<Source>) -> Field {
        let (read, source) = self.result.push(program, [width as u32, 1], inputs);
        Field {
            read,
            width,
            source,
        }
    }

    fn factor(&mut self, input: Field, demand: usize, mask: Cells, digits: &[u32]) -> Field {
        let (&radix, rest) = digits.split_first().expect("incomplete product");
        let n = input.width - self.extension;
        let r = radix as usize;
        assert_eq!(rest.is_empty(), n <= r, "invalid final factor");
        let op = self.op;
        let x = Kernel::x();
        let z = Kernel::constant(0.);
        let unit = Kernel::constant(op.identity().real().expect("real monoid"));
        let source = input.read;
        let scale = Kernel::constant(radix as f32);
        let parent = quotient(&x, radix);
        let split = mask.split();
        let mut inputs = vec![input.source];
        let mut contributions = Vec::new();
        if !rest.is_empty() {
            let start = x.mul(&scale);
            let merged = Kernel::over(op, 0..radix, |u| {
                source.at([Kernel::from(start.add(u)), Kernel::from(&z)])
            });
            let group = self.push(merged, n.div_ceil(r) + self.extension, vec![input.source]);
            let external = self.factor(group, demand.div_ceil(r), split.common, rest);
            inputs.push(external.source);
            contributions.push(external.read.at([&parent, &z]));
        }
        let base = parent.mul(&scale);
        let residual = split.residual;
        let local = Kernel::over(op, residual.support(radix), |u| {
            let i = base.add(u);
            residual.select(&i, &x, &source.at([&i, &z]), &unit)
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
pub(super) fn quotient(x: &Kernel, r: u32) -> Kernel {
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
