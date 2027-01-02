//! A constant is a typed literal.
//!
//! One lane is 32 bits, and what those bits *mean* is the literal's type,
//! not a convention a reader recovers from the pattern. [`Lit::Real`] is a
//! number; [`Lit::Int`] is a 32-bit word, the value the integer-domain ops
//! take and give (`IAdd`, `Shl`, `BitAnd`, …); [`Lit::Mask`] is a
//! comparison's answer, which every backend executes as an all-ones or
//! all-zero lane and blends bitwise (`If`'s final select, `BitAnd`, `BitOr`).
//! No two alias: a true mask, the NaN whose bits it shares and the integer
//! `-1` are three literals, so they are three arena nodes and three
//! e-classes, and nothing downstream has to ask "is this NaN really a mask?".
//!
//! Equality, hashing and order are by *typed value*: a real by its bits (so
//! `-0.0` and `0.0` are two constants and a NaN payload is equal to itself,
//! which interning and the content key both need), an integer by its value, a
//! mask by its truth.
//! `f32::eq` is neither reflexive nor what a key wants, so `Lit` implements
//! the traits itself rather than deriving them.
//!
//! That is why a word is never spelled as the real sharing its bits. The
//! words `0` and `0x8000_0000` are the reals `0.0` and `-0.0`, which `f32`'s
//! `==` calls equal, and the e-graph's union guard admits a merge of two reals
//! that are: spelled as reals, two different words could become one class.

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};

/// A constant: a number, a word, or a mask.
#[derive(Clone, Copy, Debug)]
pub enum Lit {
    /// A number, held as the `f32` it denotes.
    Real(f32),
    /// A 32-bit word, held as the `i32` it denotes. Arithmetic on it wraps, and
    /// an op that reads it as unsigned or as a bit pattern (`Shr`, `BitAnd`)
    /// reads the same 32 bits.
    Int(i32),
    /// A comparison's answer: `true` is an all-ones lane, `false` all-zero.
    Mask(bool),
}

impl Lit {
    /// The `Sort` of this literal.
    #[inline]
    #[must_use]
    pub const fn sort(self) -> crate::ir::Sort {
        match self {
            Self::Real(_) => crate::ir::Sort::Real,
            Self::Int(_) => crate::ir::Sort::Int,
            Self::Mask(_) => crate::ir::Sort::Mask,
        }
    }

    /// The number, if this literal is one.
    #[inline]
    #[must_use]
    pub const fn real(self) -> Option<f32> {
        match self {
            Self::Real(v) => Some(v),
            Self::Int(_) | Self::Mask(_) => None,
        }
    }

    /// The integer, if this literal is one.
    #[inline]
    #[must_use]
    pub const fn int(self) -> Option<i32> {
        match self {
            Self::Int(v) => Some(v),
            Self::Real(_) | Self::Mask(_) => None,
        }
    }

    /// The truth, if this literal is a mask.
    #[inline]
    #[must_use]
    pub const fn mask(self) -> Option<bool> {
        match self {
            Self::Mask(b) => Some(b),
            Self::Real(_) | Self::Int(_) => None,
        }
    }

    /// The 32-bit lane this literal tabulates to: a real's IEEE 754 bits, an
    /// integer's two's complement, a mask's all-ones or all-zero.
    ///
    /// The data plane's view of a constant, for the backend that materializes
    /// one and the formats that fingerprint an arena by its bits. It is a
    /// projection, not an identity: two literals with equal `bits()` need not
    /// be equal, which is the whole point of the type.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::Real(v) => v.to_bits(),
            Self::Int(v) => v as u32,
            Self::Mask(true) => u32::MAX,
            Self::Mask(false) => 0,
        }
    }

    /// The total order's key: the variant, then the value as the variant
    /// compares it.
    #[inline]
    const fn key(self) -> (u8, u32) {
        match self {
            Self::Real(v) => (0, v.to_bits()),
            Self::Mask(b) => (1, b as u32),
            Self::Int(v) => (2, v as u32),
        }
    }
}

impl PartialEq for Lit {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for Lit {}

impl Hash for Lit {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl PartialOrd for Lit {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Lit {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.key().cmp(&other.key())
    }
}

impl fmt::Display for Lit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Real(v) => write!(f, "{v}"),
            Self::Int(v) => write!(f, "{v}i"),
            Self::Mask(b) => write!(f, "{b}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Lit;
    use crate::ir::arena::ExprArena;

    /// A true mask and the NaN that shares its lane are two literals. This is
    /// the aliasing the type exists to close: keyed by bits they were one
    /// e-class, and a rule that fired on the NaN fired on the mask.
    #[test]
    fn a_true_mask_is_not_the_nan_with_its_bits() {
        let mask = Lit::Mask(true);
        let nan = Lit::Real(f32::from_bits(u32::MAX));
        assert_eq!(mask.bits(), nan.bits(), "they do share a lane");
        assert_ne!(mask, nan);
        assert_ne!(Lit::Mask(false), Lit::Real(0.0));
    }

    #[test]
    fn reals_compare_by_bits_so_signed_zeros_differ_and_nan_is_itself() {
        assert_ne!(Lit::Real(0.0), Lit::Real(-0.0));
        assert_eq!(Lit::Real(f32::NAN), Lit::Real(f32::NAN));
        assert_eq!(Lit::Real(1.5), Lit::Real(1.5));
    }

    /// An integer shares its lane with a real and, at `0` and `-1`, with a
    /// mask, and is none of them. The words `0` and `0x8000_0000` are the case
    /// that needs the type: as reals they are `0.0 == -0.0`.
    #[test]
    fn an_integer_is_not_the_real_or_the_mask_with_its_bits() {
        for word in [0u32, 0x8000_0000, u32::MAX, 0x3f80_0000, 0x7fc0_0000] {
            let int = Lit::Int(word as i32);
            assert_eq!(int.bits(), word);
            assert_ne!(int, Lit::Real(f32::from_bits(word)), "{word:#010x}");
        }
        assert_ne!(Lit::Int(0), Lit::Mask(false));
        assert_ne!(Lit::Int(-1), Lit::Mask(true));
        assert_ne!(Lit::Int(0), Lit::Int(i32::MIN));
        assert_eq!(Lit::Int(-7), Lit::Int(-7));
    }

    #[test]
    fn a_mask_tabulates_to_all_ones_or_all_zero() {
        assert_eq!(Lit::Mask(true).bits(), u32::MAX);
        assert_eq!(Lit::Mask(false).bits(), 0);
        assert_eq!(Lit::Real(1.0).bits(), 0x3f80_0000);
    }

    #[test]
    fn each_variant_answers_only_its_own_projection() {
        assert_eq!(Lit::Real(2.0).real(), Some(2.0));
        assert_eq!(Lit::Real(2.0).mask(), None);
        assert_eq!(Lit::Mask(true).mask(), Some(true));
        assert_eq!(Lit::Mask(true).real(), None);
        assert_eq!(Lit::Int(2).int(), Some(2));
        assert_eq!(Lit::Int(2).real(), None);
        assert_eq!(Lit::Int(2).mask(), None);
        assert_eq!(Lit::Real(2.0).int(), None);
        assert_eq!(Lit::Mask(true).int(), None);
    }

    /// `ExprArena::push_lit` interns by `Lit`'s own `Eq`/`Hash`: the same
    /// literal pushed twice is one node, and two distinct ones are two —
    /// the property the module's doc calls out as what interning needs.
    #[test]
    fn a_repeated_literal_interns_to_one_node_and_a_distinct_one_to_another() {
        let mut arena = ExprArena::new();
        let real = arena.push_const(1.5);
        assert_eq!(real, arena.push_const(1.5), "the same real interns once");
        let mask = arena.push_lit(Lit::Mask(true));
        assert_eq!(
            mask,
            arena.push_lit(Lit::Mask(true)),
            "the same mask interns once"
        );
        assert_ne!(
            real,
            arena.push_const(2.5),
            "a different real is a new node"
        );
        assert_ne!(
            mask,
            arena.push_lit(Lit::Mask(false)),
            "a different mask is a new node"
        );
    }
}
