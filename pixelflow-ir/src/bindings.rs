//! The values a linked program's arguments hold, and which hold none yet.
//!
//! One type for every backend's argument block, so "an argument nobody set"
//! has one meaning: the block will not give up its values
//! ([`Bindings::values`]) until each argument has one.

use crate::Uniform;
use crate::arena::{UniformDecl, UniformIdentity};
use alloc::vec::Vec;

/// One value per argument of a linked program, in block order.
#[derive(Clone, Debug)]
pub struct Bindings {
    values: Vec<f32>,
    /// Which argument each slot is while it is open, and how many are. What
    /// `values` holds at an open slot is never handed out. Empty once none is
    /// open, so a bound block is its values and costs no more to copy.
    open: Vec<Option<UniformIdentity>>,
    remaining: usize,
}

impl Bindings {
    /// Every argument at the value its declaration carries; one that carries
    /// none is open.
    #[must_use]
    pub fn new(decls: &[UniformDecl]) -> Self {
        let remaining = decls.iter().filter(|d| d.default.is_none()).count();
        let open = |d: &UniformDecl| d.default.is_none().then_some(d.id);
        Self {
            values: decls
                .iter()
                .map(|d| d.default.unwrap_or(f32::NAN))
                .collect(),
            open: match remaining {
                0 => Vec::new(),
                _ => decls.iter().map(open).collect(),
            },
            remaining,
        }
    }

    /// Bind `value` at `slot`.
    ///
    /// # Panics
    ///
    /// Panics if the program has no such slot, or on a value that is not
    /// finite: a caller that knows which argument it is refuses it by name
    /// first ([`UniformIdentity::admit`]).
    pub fn set(&mut self, slot: usize, value: f32) {
        assert!(
            value.is_finite(),
            "{value} supplied for slot {slot}: an argument is a finite number"
        );
        self.values[slot] = value;
        if self.remaining > 0 && self.open[slot].take().is_some() {
            self.remaining -= 1;
            if self.remaining == 0 {
                self.open = Vec::new();
            }
        }
    }

    /// What `slot` holds: `None` while it is open.
    ///
    /// # Panics
    ///
    /// Panics if the program has no such slot.
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<f32> {
        let value = self.values[slot];
        match self.open.get(slot) {
            Some(Some(_)) => None,
            _ => Some(value),
        }
    }

    /// The block a program reads.
    ///
    /// # Errors
    ///
    /// [`OpenArguments`] while any argument has no value.
    pub fn values(&self) -> Result<&[f32], OpenArguments> {
        if self.remaining == 0 {
            return Ok(&self.values);
        }
        Err(OpenArguments(self.open.iter().copied().flatten().collect()))
    }

    /// How many arguments the program reads.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the program reads no arguments.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// A value an argument does not take: NaN, infinite, or outside its
/// parameter's range.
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
        match argument.range() {
            Some([lo, hi]) => write!(
                f,
                "{value} supplied for {argument}, which is in {lo}..={hi}"
            ),
            None => write!(
                f,
                "{value} supplied for {argument}: an argument is a finite number"
            ),
        }
    }
}

impl core::error::Error for Inadmissible {}

impl UniformIdentity {
    /// Its parameter's range, when it has one.
    fn range(self) -> Option<[f32; 2]> {
        self.parameter()?.range
    }

    /// `value`, as this argument's.
    ///
    /// # Errors
    ///
    /// [`Inadmissible`] when it is NaN, infinite, or outside the parameter's
    /// range.
    pub fn admit(self, value: f32) -> Result<f32, Inadmissible> {
        let inside = match self.range() {
            Some([lo, hi]) => (lo..=hi).contains(&value),
            None => value.is_finite(),
        };
        if inside {
            return Ok(value);
        }
        Err(Inadmissible {
            argument: self,
            value,
        })
    }
}

/// Values with nothing open, for a block laid out from one already checked.
impl FromIterator<f32> for Bindings {
    fn from_iter<I: IntoIterator<Item = f32>>(values: I) -> Self {
        Self {
            values: values.into_iter().collect(),
            open: Vec::new(),
            remaining: 0,
        }
    }
}

/// Arguments a program reads that were declared without a value
/// ([`Uniform::open`](crate::Uniform::open)) and never given one.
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
    pub fn none_beyond<'a>(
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
    use crate::arena::Parameter;
    use alloc::string::ToString;

    static POSE: Parameter = Parameter {
        of: "hero",
        name: "pose",
        range: None,
    };
    static LIFT: Parameter = Parameter {
        of: "hero",
        name: "lift",
        range: None,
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

        block.set(2, 5.0);
        let refusal = block.values().expect_err("one is open").to_string();
        assert!(
            refusal.contains("hero.pose") && !refusal.contains("hero.lift"),
            "{refusal}"
        );

        block.set(0, 0.0);
        assert_eq!(block.values(), Ok(&[0.0, 2.0, 5.0][..]));
        block.set(0, 1.0);
        assert_eq!(block.get(0), Some(1.0), "a set argument stays set");
    }
}
