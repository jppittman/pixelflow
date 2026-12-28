//! Entry contracts before choosing a machine representation.
use alloc::vec::Vec;
use core::num::NonZeroU64;

/// Closed bounds in the entry's declared algebra.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Domain {
    /// Nonnegative integers exactly representable by the current fold ABI.
    Count([u32; 2]),
    /// Finite real inputs transported by the scalar ABI.
    Real([f32; 2]),
}

/// The outer group is immutable for a specialization. The remainder are frame arguments.
#[derive(Clone, Debug)]
pub struct Requirement {
    /// Input domains in lowering order.
    pub inputs: Vec<Domain>,
    /// Length of the outer group.
    pub scheduled: usize,
    /// Maximum absolute output error as an exact rational.
    pub abs_error: (u64, NonZeroU64),
}

/// Whether a packed integer encoding is unsigned (`0..=2^bits - 1`) or
/// two's-complement signed (`-2^(bits-1)..=2^(bits-1) - 1`).
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Signedness {
    Unsigned,
    Signed,
}

/// Semantic range and error contract for one scalar output channel.
///
/// The compiler derives the tightest legal storage/compute width from
/// `[min, max]` and `abs_error`: for example `0..=10` packs into 4-bit nibbles
/// (8 per 32-bit word, directly indexable into `Lookup` / NEON `TBL`),
/// `0..=255` packs into `u8` (4 per word, e.g. `Rgba8` / `UDOT`), and
/// `-128..=127` packs into `i8` (`SDOT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChannelSpec {
    /// Inclusive lower bound of legal outputs.
    pub min: i64,
    /// Inclusive upper bound of legal outputs.
    pub max: i64,
    /// Maximum absolute output error as an exact rational `(num, den)`.
    pub abs_error: (u64, NonZeroU64),
}

impl ChannelSpec {
    /// Signedness implied by the output range.
    #[must_use]
    pub const fn signedness(&self) -> Signedness {
        if self.min < 0 {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        }
    }

    /// Smallest power-of-two packed bit width (`1`, `4`, `8`, `16`, or `32`)
    /// that holds every integer in `[self.min, self.max]`.
    #[must_use]
    pub const fn packed_bits(&self) -> u8 {
        match self.signedness() {
            Signedness::Unsigned => {
                if self.max <= 1 {
                    1
                } else if self.max <= 15 {
                    4
                } else if self.max <= 255 {
                    8
                } else if self.max <= 65_535 {
                    16
                } else {
                    32
                }
            }
            Signedness::Signed => {
                if self.min >= -8 && self.max <= 7 {
                    4
                } else if self.min >= -128 && self.max <= 127 {
                    8
                } else if self.min >= -32_768 && self.max <= 32_767 {
                    16
                } else {
                    32
                }
            }
        }
    }

    /// How many channels of this width pack into one 32-bit word (`32 / bits`).
    #[must_use]
    pub const fn lanes_per_word(&self) -> u32 {
        32 / (self.packed_bits() as u32)
    }

    /// Tightest `Encoding` for an exact integral output satisfying this spec.
    #[must_use]
    pub const fn packed_encoding(&self) -> Encoding {
        let bits = self.packed_bits();
        if bits < 32 {
            Encoding::Packed {
                bits,
                signedness: self.signedness(),
            }
        } else {
            Encoding::Fixed { fractional_bits: 0 }
        }
    }

    /// Maximum unsigned magnitude representable by `self.packed_bits()`.
    #[must_use]
    pub const fn max_magnitude(&self) -> u64 {
        let lo = self.min.unsigned_abs();
        let hi = self.max.unsigned_abs();
        if lo > hi { lo } else { hi }
    }
}

/// Type-class declaring the semantic output contract of a kernel's result.
///
/// Users name a semantic type (`Rgba8`, `Nibble`, `SignedByte`, `Unorm16`)
/// instead of raw machine widths; the compiler derives legal packed encodings
/// (`u4` nibble, `u8`, `i8`, `u16`, `Fixed`, `Binary32`) and picks the
/// cheapest certified one for the active target.
pub trait OutputType {
    /// Per-channel range and error contracts.
    const CHANNELS: &'static [ChannelSpec];
}

const ONE: NonZeroU64 = match NonZeroU64::new(1) {
    Some(v) => v,
    None => unreachable!(),
};

/// Four 8-bit unsigned color channels (`0..=255`, tolerance `1`): packs 4
/// channels into one 32-bit word (`u8` / `UDOT` / `UQADD`).
pub struct Rgba8;
impl OutputType for Rgba8 {
    const CHANNELS: &'static [ChannelSpec] = &[
        ChannelSpec { min: 0, max: 255, abs_error: (1, ONE) },
        ChannelSpec { min: 0, max: 255, abs_error: (1, ONE) },
        ChannelSpec { min: 0, max: 255, abs_error: (1, ONE) },
        ChannelSpec { min: 0, max: 255, abs_error: (1, ONE) },
    ];
}

/// Small unsigned integer (`0..=15`, exact): packs 8 nibbles per 32-bit word
/// and indexes directly into 16-entry `Lookup` / NEON `TBL` tables.
pub struct Nibble;
impl OutputType for Nibble {
    const CHANNELS: &'static [ChannelSpec] = &[ChannelSpec {
        min: 0,
        max: 15,
        abs_error: (1, ONE),
    }];
}

/// Signed byte (`-128..=127`, tolerance `1`): packs 4 bytes per word (`SDOT`).
pub struct SignedByte;
impl OutputType for SignedByte {
    const CHANNELS: &'static [ChannelSpec] = &[ChannelSpec {
        min: -128,
        max: 127,
        abs_error: (1, ONE),
    }];
}

/// 16-bit unsigned normalized integer (`0..=65535`, tolerance `1`): packs 2
/// halfwords per word (NEON `AddH`/`SubH`/`Umull`).
pub struct Unorm16;
impl OutputType for Unorm16 {
    const CHANNELS: &'static [ChannelSpec] = &[ChannelSpec {
        min: 0,
        max: 65_535,
        abs_error: (1, ONE),
    }];
}

/// Representation of a certified scalar before its boundary conversion.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Encoding {
    /// Bounded, rounded binary32 arithmetic.
    Binary32,
    /// Signed word with a binary point.
    Fixed {
        /// Bits below the binary point.
        fractional_bits: u32,
    },
    /// Narrow packed integer (`bits` in `{1, 4, 8, 16}`): enables multi-lane
    /// packing inside a 32-bit word (e.g. 4-bit nibbles for `TBL`, `u8`/`i8`
    /// for `UDOT`/`SDOT`, `u16`/`i16` for halfword ops).
    Packed {
        /// Storage width in bits (`1`, `4`, `8`, or `16`).
        bits: u8,
        /// Unsigned or two's-complement signed interpretation.
        signedness: Signedness,
    },
}

/// One proof per implementation, in operand order. Each returns the field ABI.
/// The error bound belongs to this expression only. Its alternatives are
/// never an assertion of exact equality, even when a parent consumes both.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Certificate {
    /// Internal arithmetic.
    pub encoding: Encoding,
    /// Absolute error as a rational.
    pub error: (u64, u64),
}

/// Input intervals, stored bit-exactly to keep the proof hashable.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Interval {
    /// Inclusive integer endpoints.
    Count([u32; 2]),
    /// Finite IEEE endpoints encoded by their bits.
    Real([u32; 2]),
}
impl From<Domain> for Interval {
    fn from(value: Domain) -> Self {
        match value {
            Domain::Count(bounds) => Self::Count(bounds),
            Domain::Real(bounds) => Self::Real(bounds.map(f32::to_bits)),
        }
    }
}

/// The first child is the mathematical source. Each subsequent child is
/// an implementation. The source is never an implicit fallback.

#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Precision {
    /// Domains in declaration order, including specialized operands.
    pub inputs: Vec<Interval>,
    /// Number of leading specialized operands.
    pub scheduled: usize,
    /// Maximum absolute error at this boundary.
    pub abs_error: (u64, NonZeroU64),
    /// In the order of the DAG edges.
    pub alternatives: Vec<Certificate>,
}

impl Precision {
    /// Canonical bytes shared by identity, the macro and build-local images.
    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.inputs.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.scheduled as u64).to_le_bytes());
        for input in &self.inputs {
            let (tag, [lo, hi]) = match *input {
                Interval::Count(b) => (0, b),
                Interval::Real(b) => (1, b),
            };
            out.push(tag);
            out.extend_from_slice(&lo.to_le_bytes());
            out.extend_from_slice(&hi.to_le_bytes());
        }
        let (n, d) = self.abs_error;
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&d.get().to_le_bytes());
        out.extend_from_slice(&(self.alternatives.len() as u64).to_le_bytes());
        for c in &self.alternatives {
            match c.encoding {
                Encoding::Binary32 => out.push(0),
                Encoding::Fixed { fractional_bits } => {
                    out.push(1);
                    out.extend_from_slice(&fractional_bits.to_le_bytes());
                }
                Encoding::Packed { bits, signedness } => {
                    out.push(2);
                    out.push(bits);
                    out.push(match signedness {
                        Signedness::Unsigned => 0,
                        Signedness::Signed => 1,
                    });
                }
            }
            out.extend_from_slice(&c.error.0.to_le_bytes());
            out.extend_from_slice(&c.error.1.to_le_bytes());
        }
    }

    /// Read a proof from a trusted build-local stream.
    ///
    /// # Panics
    /// Malformed or truncated input and invalid certificates are errors.
    pub fn read(input: &mut &[u8]) -> Self {
        fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
            input
                .split_off(..N)
                .expect("truncated precision record")
                .try_into()
                .expect("precision length")
        }
        let number = |b: &mut &[u8]| u64::from_le_bytes(take(b));
        let size = |b: &mut &[u8]| usize::try_from(number(b)).expect("oversized precision record");
        let count = size(input);
        let scheduled = size(input);
        assert!(count <= input.len() / 9, "truncated precision inputs");
        let inputs = (0..count)
            .map(|_| {
                let [tag] = take(input);
                let pair = [
                    u32::from_le_bytes(take(input)),
                    u32::from_le_bytes(take(input)),
                ];
                match tag {
                    0 => Interval::Count(pair),
                    1 => Interval::Real(pair),
                    _ => panic!("unknown input interval"),
                }
            })
            .collect();
        let abs_error = (
            number(input),
            NonZeroU64::new(number(input)).expect("zero error denominator"),
        );
        let arms = size(input);
        assert!(arms <= input.len() / 17, "truncated precision alternatives");
        let alternatives = (0..arms)
            .map(|_| {
                let encoding = match take(input) {
                    [0] => Encoding::Binary32,
                    [1] => Encoding::Fixed {
                        fractional_bits: u32::from_le_bytes(take(input)),
                    },
                    [2] => {
                        let [bits] = take(input);
                        assert!(
                            matches!(bits, 1 | 4 | 8 | 16),
                            "invalid packed bit width {bits}"
                        );
                        let signedness = match take(input) {
                            [0] => Signedness::Unsigned,
                            [1] => Signedness::Signed,
                            _ => panic!("unknown packed signedness"),
                        };
                        Encoding::Packed { bits, signedness }
                    }
                    _ => panic!("unknown precision encoding"),
                };
                Certificate {
                    encoding,
                    error: (number(input), number(input)),
                }
            })
            .collect();
        let proof = Self {
            inputs,
            scheduled,
            abs_error,
            alternatives,
        };
        proof.check(arms + 1);
        proof
    }

    /// Validate the evidence carried by the expression.
    ///
    /// # Panics
    /// Reject missing alternatives, invalid rationals and over-budget arms.
    pub fn check(&self, count: usize) {
        assert!(count > 1, "empty precision choice");
        assert!(
            self.scheduled <= self.inputs.len(),
            "invalid specialized argument group"
        );
        assert_eq!(
            count - 1,
            self.alternatives.len(),
            "missing precision certificate"
        );
        for interval in &self.inputs {
            match *interval {
                Interval::Count([lo, hi]) => assert!(
                    lo <= hi && u64::from(hi) <= crate::Fold::EXACT_BOUND,
                    "invalid count domain"
                ),
                Interval::Real(bounds) => {
                    let [lo, hi] = bounds.map(f32::from_bits);
                    assert!(
                        lo.is_finite() && hi.is_finite() && lo <= hi,
                        "invalid real domain"
                    );
                }
            }
        }
        let (n, d) = self.abs_error;
        for c in &self.alternatives {
            let (p, q) = c.error;
            assert!(
                q != 0 && u128::from(p) * u128::from(d.get()) <= u128::from(n) * u128::from(q),
                "candidate exceeds the declared precision"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn proof() -> Precision {
        Precision {
            inputs: alloc::vec![
                Interval::Count([0, 7]),
                Interval::Real([-1f32, 2.0].map(f32::to_bits))
            ],
            scheduled: 1,
            abs_error: (1, NonZeroU64::new(512).unwrap()),
            alternatives: alloc::vec![Certificate {
                encoding: Encoding::Fixed {
                    fractional_bits: 14
                },
                error: (1, 512)
            }],
        }
    }
    #[test]
    fn precision_is_delimited_and_part_of_the_key() {
        let p = proof();
        let mut bytes = Vec::new();
        p.write(&mut bytes);
        bytes.push(42);
        let mut rest = bytes.as_slice();
        assert_eq!(Precision::read(&mut rest), p);
        assert_eq!(rest, &[42]);
        let mut a = crate::ExprArena::new();
        let x = a.push_const(1.);
        let first = a.push_precision(p.clone().into(), &[x, x]);
        let mut q = p.clone();
        q.abs_error.0 = 2;
        let second = a.push_precision(q.into(), &[x, x]);
        let mut q = p;
        q.inputs[0] = Interval::Count([0, 8]);
        let third = a.push_precision(q.into(), &[x, x]);
        for key in [second, third] {
            assert_ne!(a.term(first).canonical().key, a.term(key).canonical().key);
        }
    }
    #[test]
    #[should_panic(expected = "exceeds the declared precision")]
    fn no_prices_can_admit_an_over_budget_arm() {
        let mut p = proof();
        p.alternatives[0].error = (1, 511);
        p.check(2);
    }
    #[test]
    #[should_panic(expected = "missing precision certificate")]
    fn refuses_partial_certificates() {
        proof().check(3);
    }

    #[test]
    fn channel_specs_derive_nibble_byte_and_halfword_packing() {
        let small = ChannelSpec {
            min: 0,
            max: 10,
            abs_error: (1, ONE),
        };
        assert_eq!(small.packed_bits(), 4);
        assert_eq!(small.lanes_per_word(), 8);
        assert_eq!(
            small.packed_encoding(),
            Encoding::Packed {
                bits: 4,
                signedness: Signedness::Unsigned,
            }
        );

        assert_eq!(Rgba8::CHANNELS.len(), 4);
        assert_eq!(Rgba8::CHANNELS[0].packed_bits(), 8);
        assert_eq!(Rgba8::CHANNELS[0].lanes_per_word(), 4);
        assert_eq!(
            Rgba8::CHANNELS[0].packed_encoding(),
            Encoding::Packed {
                bits: 8,
                signedness: Signedness::Unsigned,
            }
        );

        assert_eq!(
            SignedByte::CHANNELS[0].packed_encoding(),
            Encoding::Packed {
                bits: 8,
                signedness: Signedness::Signed,
            }
        );
        assert_eq!(
            Unorm16::CHANNELS[0].packed_encoding(),
            Encoding::Packed {
                bits: 16,
                signedness: Signedness::Unsigned,
            }
        );

        // Wire round-trip for Encoding::Packed.
        let mut p = proof();
        p.alternatives[0].encoding = Encoding::Packed {
            bits: 4,
            signedness: Signedness::Unsigned,
        };
        let mut bytes = Vec::new();
        p.write(&mut bytes);
        let mut rest = bytes.as_slice();
        assert_eq!(Precision::read(&mut rest), p);
    }
}
