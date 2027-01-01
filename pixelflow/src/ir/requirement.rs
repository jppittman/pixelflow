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
    /// Declared range of the result, when constrained.
    pub output: Option<Domain>,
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

/// Supported packed integer lane widths inside a 32-bit word.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum PackedWidth {
    /// 1-bit boolean/mask lane (32 lanes per 32-bit word).
    Bits1 = 1,
    /// 4-bit nibble lane (8 lanes per 32-bit word, e.g. `TBL`).
    Bits4 = 4,
    /// 8-bit byte lane (4 lanes per 32-bit word, e.g. `UDOT`/`SDOT`).
    Bits8 = 8,
    /// 16-bit halfword lane (2 lanes per 32-bit word).
    Bits16 = 16,
}

impl PackedWidth {
    /// Wire tag / bit width (`1`, `4`, `8`, or `16`).
    #[must_use]
    pub const fn bits(self) -> u8 {
        self as u8
    }

    /// Decode a wire bit-width tag into a legal [`PackedWidth`].
    #[must_use]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            1 => Some(Self::Bits1),
            4 => Some(Self::Bits4),
            8 => Some(Self::Bits8),
            16 => Some(Self::Bits16),
            _ => None,
        }
    }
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
    /// Narrow packed integer (`1`, `4`, `8`, or `16` bits): enables multi-lane
    /// packing inside a 32-bit word (e.g. 4-bit nibbles for `TBL`, `u8`/`i8`
    /// for `UDOT`/`SDOT`, `u16`/`i16` for halfword ops).
    Packed {
        /// Closed legal lane width.
        width: PackedWidth,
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
    /// A checked bound on the result of every certified implementation.
    pub output: Option<Interval>,
    /// Domains in declaration order, including specialized operands.
    pub inputs: Vec<Interval>,
    /// Number of leading specialized operands.
    pub scheduled: usize,
    /// Maximum absolute error at this boundary.
    pub abs_error: (u64, NonZeroU64),
    /// In the order of the DAG edges.
    pub alternatives: Vec<Certificate>,
}

// The high bit of the input count marks a trailing result interval.
// Unrestricted entries retain their existing canonical bytes.
pub(crate) const HAS_OUTPUT: u64 = 1 << 63;

impl Precision {
    /// Canonical bytes shared by identity, the macro and build-local images.
    pub fn write(&self, out: &mut Vec<u8>) {
        let mut count = self.inputs.len() as u64;
        if self.output.is_some() {
            count |= HAS_OUTPUT;
        }
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&(self.scheduled as u64).to_le_bytes());
        for input in self.inputs.iter().chain(&self.output) {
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
                Encoding::Packed { width, signedness } => {
                    out.push(2);
                    out.push(width.bits());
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
        let header = number(input);
        let has_output = header & HAS_OUTPUT != 0;
        let count = usize::try_from(header & !HAS_OUTPUT).expect("oversized input count");
        let scheduled = size(input);
        assert!(count <= input.len() / 9, "truncated precision inputs");
        let mut inputs: Vec<_> = (0..count + usize::from(has_output))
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
        let output = has_output.then(|| inputs.pop().expect("missing result interval"));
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
                        let width = PackedWidth::from_bits(bits)
                            .unwrap_or_else(|| panic!("invalid packed bit width {bits}"));
                        let signedness = match take(input) {
                            [0] => Signedness::Unsigned,
                            [1] => Signedness::Signed,
                            _ => panic!("unknown packed signedness"),
                        };
                        Encoding::Packed { width, signedness }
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
            output,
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
        for interval in self.inputs.iter().chain(&self.output) {
            match *interval {
                Interval::Count([lo, hi]) => assert!(
                    lo <= hi && u64::from(hi) <= crate::ir::Fold::EXACT_BOUND,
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
            output: None,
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
        let mut a = crate::ir::ExprArena::new();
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
    fn packed_encoding_roundtrips_on_the_wire() {
        let mut p = proof();
        p.alternatives[0].encoding = Encoding::Packed {
            width: PackedWidth::Bits4,
            signedness: Signedness::Unsigned,
        };
        let mut bytes = Vec::new();
        p.write(&mut bytes);
        let mut rest = bytes.as_slice();
        assert_eq!(Precision::read(&mut rest), p);
    }
}
