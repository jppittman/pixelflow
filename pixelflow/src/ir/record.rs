//! A real record is a named product of existing scalar handles. The same
//! field order and aliases survive placement, compilation and tabulation.

use super::kernel::Pullback;
use crate::ir::{ExprArena, ExprId, Kernel};
use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};
use core::marker::PhantomData;

/// The result schema generated for a flat record returned by `kernel!`.
pub trait Record: Copy {
    /// Field names in declaration order.
    const FIELDS: &'static [&'static str];
}

/// A typed projection, such as `Contact::VOLUME`.
#[derive(Clone, Copy, Debug)]
pub struct RecordField<R> {
    index: usize,
    schema: PhantomData<fn() -> R>,
}

impl<R: Record> RecordField<R> {
    #[doc(hidden)]
    #[must_use]
    pub const fn new(index: usize) -> Self {
        assert!(index < R::FIELDS.len(), "record field index out of bounds");
        Self {
            index,
            schema: PhantomData,
        }
    }
}

/// A result with one handle per distinct output and a slot per field.
#[derive(Clone)]
pub struct Product<R, T> {
    slots: Arc<[usize]>,
    // Retain the first field name for diagnostics on a shared output.
    pub(crate) outputs: Arc<[(&'static str, T)]>,
    schema: PhantomData<fn() -> R>,
}

/// A kernel returning the record `R` at each sample.
pub type RecordKernel<R> = Kernel<Product<R, Kernel>, 2, Product<R, Kernel>>;
impl<R: Record> super::kernel::Output for Product<R, Kernel> {
    type Algebra = R;
}
impl<R: Record> Pullback<2> for Product<R, Kernel> {
    fn precompose(&self, args: [Kernel; 2]) -> Self {
        self.map(|_, field| field.at(args.each_ref()))
    }
}
impl<R: Record, T> Product<R, T> {
    fn collect<K: Copy + Ord>(
        keys: impl Iterator<Item = K>,
        mut build: impl FnMut(usize, K) -> T,
    ) -> Self {
        let mut seen = BTreeMap::new();
        let mut outputs = Vec::new();
        let slots: Vec<_> = keys
            .enumerate()
            .map(|(index, key)| {
                *seen.entry(key).or_insert_with(|| {
                    outputs.push((R::FIELDS[index], build(index, key)));
                    outputs.len() - 1
                })
            })
            .collect();
        assert!(!slots.is_empty(), "empty record result");
        assert_eq!(slots.len(), R::FIELDS.len(), "record arity mismatch");
        Self {
            slots: slots.into(),
            outputs: outputs.into(),
            schema: PhantomData,
        }
    }

    pub(crate) fn map<U>(&self, mut f: impl FnMut(&'static str, &T) -> U) -> Product<R, U> {
        let outputs = self
            .outputs
            .iter()
            .map(|&(name, ref value)| (name, f(name, value)))
            .collect();
        Product {
            slots: Arc::clone(&self.slots),
            outputs,
            schema: PhantomData,
        }
    }
}

impl<R: Record, T: Clone> Product<R, T> {
    /// Select one existing handle. No other field is compiled or copied.
    #[must_use]
    pub fn project(&self, field: RecordField<R>) -> T {
        self.outputs[self.slots[field.index]].1.clone()
    }
}

impl<R: Record> RecordKernel<R> {
    #[doc(hidden)]
    pub fn from_record(arena: ExprArena, roots: &[ExprId]) -> Self {
        assert_eq!(R::FIELDS.len(), roots.len(), "record arity mismatch");
        let fields = Kernel::from_roots(arena, roots);
        Self::from_body(Product::collect(roots.iter().copied(), |index, _| {
            fields[index].clone()
        }))
    }

    #[must_use]
    pub fn project(&self, field: RecordField<R>) -> Kernel {
        self.inner.project(field)
    }

    /// Choose a whole record with an existing scalar mask.
    #[must_use]
    pub fn select_record(mask: &Kernel, yes: &Self, no: &Self) -> Self {
        let (yes, no) = (&yes.inner, &no.inner);
        let pairs = yes.slots.iter().copied().zip(no.slots.iter().copied());
        Self::from_body(Product::collect(pairs, |_, (a, b)| {
            mask.select(&yes.outputs[a].1, &no.outputs[b].1)
        }))
    }
}

impl<R: Record, T> Product<R, T>
where
    for<'a> Kernel: From<&'a T>,
{
    /// Pull every distinct plane back into a kernel, retaining aliases.
    #[must_use]
    pub fn kernel(&self) -> RecordKernel<R> {
        RecordKernel::from_body(self.map(|_, plane| Kernel::from(plane)))
    }
}
