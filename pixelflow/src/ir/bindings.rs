//! The values a linked program's arguments hold, and which hold none yet.
//!
//! One type for every backend's argument block, so "an argument nobody set"
//! has one meaning: the block will not give up its values
//! ([`Bindings::values`]) until each argument has one. And "a value it does not
//! take" has one: [`Bindings::new`] and [`Bindings::set`] are the ways in, and
//! both refuse it.

use crate::ir::Uniform;
use crate::ir::arena::{UniformDecl, UniformIdentity};
use alloc::{sync::Arc, vec::Vec};

const INLINE: usize = 8;

#[derive(Clone, Debug)]
struct HeapBindings {
    values: Vec<f32>,
    open: Vec<bool>,
    remaining: usize,
}

#[derive(Clone, Debug)]
enum Storage {
    Inline {
        len: u8,
        open: u8,
        data: [f32; INLINE],
    },
    Heap(Arc<HeapBindings>),
}

/// One value per argument of a linked program, in block order.
#[derive(Clone, Debug)]
pub struct Bindings {
    storage: Storage,
    /// Which argument each slot is. Shared, so that a copy of a block copies
    /// its values and no more.
    arguments: Arc<[UniformIdentity]>,
}

impl Bindings {
    /// Every argument at the value its declaration carries; one that carries
    /// none is open.
    ///
    /// # Panics
    ///
    /// Panics when a declaration carries a value its argument does not take.
    #[must_use]
    pub fn new(decls: &[UniformDecl]) -> Self {
        let storage = if decls.len() <= INLINE {
            let mut data = [0.0; INLINE];
            let mut open = 0u8;
            for (i, d) in decls.iter().enumerate() {
                match d.default.map(|value| d.id.admit(value)) {
                    None => {
                        data[i] = f32::NAN;
                        open |= 1u8 << i;
                    }
                    Some(Ok(value)) => data[i] = value,
                    Some(Err(refused)) => panic!("{refused}"),
                }
            }
            Storage::Inline {
                len: decls.len() as u8,
                open,
                data,
            }
        } else {
            let remaining = decls.iter().filter(|d| d.default.is_none()).count();
            let values = decls
                .iter()
                .map(|d| match d.default.map(|value| d.id.admit(value)) {
                    None => f32::NAN,
                    Some(Ok(value)) => value,
                    Some(Err(refused)) => panic!("{refused}"),
                })
                .collect();
            let open = match remaining {
                0 => Vec::new(),
                _ => decls.iter().map(|d| d.default.is_none()).collect(),
            };
            Storage::Heap(Arc::new(HeapBindings {
                values,
                open,
                remaining,
            }))
        };
        Self {
            storage,
            arguments: decls.iter().map(|d| d.id).collect(),
        }
    }

    /// A writable copy whose heap storage (when larger than the inline limit)
    /// is uniquely owned, so the first write updates it in place. Small blocks
    /// are copied inline with no heap allocation.
    #[must_use]
    pub fn detached(&self) -> Self {
        let storage = match &self.storage {
            Storage::Inline { .. } => self.storage.clone(),
            Storage::Heap(heap) => Storage::Heap(Arc::new(heap.as_ref().clone())),
        };
        Self {
            storage,
            arguments: Arc::clone(&self.arguments),
        }
    }

    /// Bind `value` at `slot`.
    ///
    /// # Errors
    ///
    /// [`Inadmissible`] when the argument there does not take `value`; the
    /// slot is as it was.
    ///
    /// # Panics
    ///
    /// Panics if the program has no such slot.
    pub fn set(&mut self, slot: usize, value: f32) -> Result<(), Inadmissible> {
        let admitted = self.arguments[slot].admit(value)?;
        match &mut self.storage {
            Storage::Inline { open, data, .. } => {
                data[slot] = admitted;
                *open &= !(1u8 << slot);
            }
            Storage::Heap(heap) => {
                let h = Arc::make_mut(heap);
                h.values[slot] = admitted;
                if h.remaining > 0 && core::mem::take(&mut h.open[slot]) {
                    h.remaining -= 1;
                    if h.remaining == 0 {
                        h.open = Vec::new();
                    }
                }
            }
        }
        Ok(())
    }

    /// What `slot` holds: `None` while it is open.
    ///
    /// # Panics
    ///
    /// Panics if the program has no such slot.
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<f32> {
        match &self.storage {
            Storage::Inline { open, data, .. } => {
                let value = data[slot];
                ((open & (1u8 << slot)) == 0).then_some(value)
            }
            Storage::Heap(h) => {
                let value = h.values[slot];
                match h.open.get(slot) {
                    Some(true) => None,
                    _ => Some(value),
                }
            }
        }
    }

    /// The block a program reads.
    ///
    /// # Errors
    ///
    /// [`OpenArguments`] while any argument has no value.
    pub fn values(&self) -> Result<&[f32], OpenArguments> {
        match &self.storage {
            Storage::Inline { len, open: 0, data } => Ok(&data[..usize::from(*len)]),
            Storage::Inline { open, .. } => Err(OpenArguments(
                self.arguments
                    .iter()
                    .enumerate()
                    .filter_map(|(i, id)| ((open & (1u8 << i)) != 0).then_some(*id))
                    .collect(),
            )),
            Storage::Heap(h) if h.remaining == 0 => Ok(&h.values),
            Storage::Heap(h) => Err(OpenArguments(
                self.arguments
                    .iter()
                    .zip(&h.open)
                    .filter_map(|(id, is_open)| is_open.then_some(*id))
                    .collect(),
            )),
        }
    }

    /// This block with each slot at the value `from` holds for the same
    /// argument, which is at `slots` there.
    ///
    /// # Errors
    ///
    /// [`OpenArguments`] while any argument of `from` has no value.
    ///
    /// # Panics
    ///
    /// Panics when `slots` does not name this block's arguments in order.
    pub fn filled(&self, from: &Self, slots: &[usize]) -> Result<Self, OpenArguments> {
        let values = from.values()?;
        assert!(
            self.arguments
                .iter()
                .eq(slots.iter().map(|&slot| &from.arguments[slot])),
            "a block filled with another's arguments"
        );
        let storage = if slots.len() <= INLINE {
            let mut data = [0.0; INLINE];
            for (dst, &slot) in data.iter_mut().zip(slots) {
                *dst = values[slot];
            }
            Storage::Inline {
                len: slots.len() as u8,
                open: 0,
                data,
            }
        } else {
            Storage::Heap(Arc::new(HeapBindings {
                values: slots.iter().map(|&slot| values[slot]).collect(),
                open: Vec::new(),
                remaining: 0,
            }))
        };
        Ok(Self {
            storage,
            arguments: Arc::clone(&self.arguments),
        })
    }

    /// How many arguments the program reads.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.storage {
            Storage::Inline { len, .. } => usize::from(*len),
            Storage::Heap(h) => h.values.len(),
        }
    }

    /// Whether the program reads no arguments.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A value an argument does not take: NaN, infinite, or not one its
/// parameter admits ([`Admits`](crate::ir::arena::Admits)).
///
/// An error rather than a value passed on, because arithmetic hides it: a NaN
/// that reaches a comparison picks an arm, and the picture is plausible.
#[derive(Clone, Copy, Debug)]
pub struct Inadmissible {
    /// The argument it was for.
    pub argument: UniformIdentity,
    /// What was supplied.
    pub value: f32,
}

impl core::fmt::Display for Inadmissible {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let Self { argument, value } = self;
        let admits = argument.admits();
        write!(f, "{value} supplied for {argument}, which is {admits}")
    }
}

impl core::error::Error for Inadmissible {}

impl UniformIdentity {
    /// `value`, as this argument's.
    ///
    /// # Errors
    ///
    /// [`Inadmissible`] when it is not one the argument takes, as NaN and the
    /// infinities never are.
    pub fn admit(self, value: f32) -> Result<f32, Inadmissible> {
        if self.admits().contains(value) {
            return Ok(value);
        }
        Err(Inadmissible {
            argument: self,
            value,
        })
    }
}

/// Arguments a program reads that were declared without a value
/// ([`Uniform::open`](crate::ir::Uniform::open)) and never given one.
///
/// An error rather than a stand-in value, because the pixels would be
/// plausible: a forgotten pose drawn at zero is a character standing still.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenArguments(pub Vec<UniformIdentity>);

impl OpenArguments {
    /// Refuse a program that reads an open argument its caller does not
    /// promise to supply: `supplied` names every argument it will.
    ///
    /// # Errors
    ///
    /// The arguments left out.
    pub(crate) fn none_beyond<'a>(
        decls: impl IntoIterator<Item = &'a UniformDecl>,
        supplied: &[Uniform],
    ) -> Result<(), Self> {
        let left: Vec<_> = decls
            .into_iter()
            .filter(|d| d.default.is_none())
            .filter(|d| supplied.iter().all(|u| u.identity() != d.id))
            .map(|d| d.id)
            .collect();
        if left.is_empty() {
            Ok(())
        } else {
            Err(Self(left))
        }
    }
}

impl core::fmt::Display for OpenArguments {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "no value was given for ")?;
        for (i, id) in self.0.iter().enumerate() {
            let comma = if i == 0 { "" } else { ", " };
            write!(f, "{comma}{id}")?;
        }
        Ok(())
    }
}

impl core::error::Error for OpenArguments {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::arena::{Admits, Parameter};
    use alloc::string::ToString;

    static POSE: Parameter = Parameter {
        of: "hero",
        name: "pose",
        admits: Admits::Finite,
        stage: crate::ir::arena::BindingStage::Frame,
    };
    static LIFT: Parameter = Parameter {
        of: "hero",
        name: "lift",
        admits: Admits::Finite,
        stage: crate::ir::arena::BindingStage::Frame,
    };

    #[test]
    fn a_block_with_an_open_argument_withholds_its_values_and_names_it() {
        let decls = [
            Uniform::open(&POSE),
            Uniform::new(2.0),
            Uniform::open(&LIFT),
        ];
        let mut block = Bindings::new(&decls.map(Uniform::decl));
        assert_eq!([0, 1, 2].map(|i| block.get(i)), [None, Some(2.0), None]);
        let refusal = block.values().expect_err("two are open").to_string();
        assert!(
            refusal.contains("hero.pose") && refusal.contains("hero.lift"),
            "{refusal}"
        );

        block.set(2, 5.0).expect("a number");
        let refusal = block.values().expect_err("one is open").to_string();
        assert!(
            refusal.contains("hero.pose") && !refusal.contains("hero.lift"),
            "{refusal}"
        );

        block.set(0, 0.0).expect("a number");
        assert_eq!(block.values(), Ok(&[0.0, 2.0, 5.0][..]));
        block.set(0, 1.0).expect("a number");
        assert_eq!(block.get(0), Some(1.0), "a set argument stays set");
    }
    /// A write by slot is held to the argument's range, and an infinity is no
    /// number whatever the range says.
    #[test]
    fn a_write_by_slot_is_held_to_the_range() {
        static PULSE: Parameter = Parameter {
            of: "hero",
            name: "pulse",
            admits: Admits::Within([1.0, f32::INFINITY]),
            stage: crate::ir::arena::BindingStage::Frame,
        };
        let mut block = Bindings::new(&[Uniform::open(&PULSE).decl()]);
        for value in [0.5, f32::NAN, f32::INFINITY] {
            let refusal = block.set(0, value).expect_err("no pulse").to_string();
            assert!(refusal.contains("`hero.pulse`"), "{refusal}");
        }
        assert_eq!(block.get(0), None, "still open");
        block.set(0, 1.0).expect("the least");
        assert_eq!(block.values(), Ok(&[1.0][..]));
    }
    /// A whole number is one from 0 to the greatest, and nothing between.
    #[test]
    fn a_whole_number_is_never_a_fraction() {
        let three = Admits::Whole(2);
        for value in [0.0, 1.0, 2.0, -0.0] {
            assert!(three.contains(value), "{value}");
        }
        for value in [0.5, -1.0, 2.000_000_2, 3.0, f32::NAN, f32::INFINITY] {
            assert!(!three.contains(value), "{value}");
        }
        assert_eq!(three.to_string(), "a whole number in 0..=2");
    }
}
