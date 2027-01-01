//! Packed GF(2) row contraction. Storage is independent of traversal.
use super::{Contraction, Gf2, read};
use crate::ir::{Int, Kernel, LatticeShape, Word, arena::BufferDecl};

/// `A[m,k] B[k,n]` over GF(2). One word holds 32 consecutive columns,
/// least significant bit first. No row padding or implicit tail bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedRows {
    left: BufferDecl,
    right: BufferDecl,
}

impl PackedRows {
    /// Validate nonempty, compatible shapes. Dimensions here are buffer
    /// words. Flat addresses must fit the shader and JIT word index.
    #[must_use]
    pub fn new(left: BufferDecl, right: BufferDecl) -> Option<Self> {
        if left.width.checked_mul(32)? != right.height || (left.id == right.id && left != right) {
            return None;
        }
        for [w, h] in [
            [left.width, left.height],
            [right.width, right.height],
            [right.width, left.height],
        ] {
            if w == 0 || h == 0 || w.checked_mul(h)? > 1 << 24 {
                return None;
            }
        }
        Some(Self { left, right })
    }

    /// Matrix dimensions in bits. The arithmetic uses host indices after
    /// validation against the exact f32 gather index domain.
    #[must_use]
    pub fn dimensions(self) -> [usize; 3] {
        [
            self.left.height as usize,
            self.right.height as usize,
            self.right.width as usize * 32,
        ]
    }

    /// Declared row-major inputs, in multiplication order.
    #[must_use]
    pub fn operands(self) -> [BufferDecl; 2] {
        [self.left, self.right]
    }

    /// One sample per output word.
    #[must_use]
    pub fn shape(self) -> LatticeShape {
        LatticeShape::new([self.right.width, self.left.height])
    }

    /// Portable word expression. A selected bit broadcasts to a full mask.
    /// A single word of A is shared across the 32 terms in the inner sum.
    #[must_use]
    pub fn kernel(self) -> Kernel {
        let out = Kernel::<Word>::xor_over(0..self.left.width, |word| {
            let a = read(self.left, word, &Kernel::y());
            let start = word.mul(&Kernel::constant(32.0));
            let term = |i: u32| {
                let bit = a.shr(i).and(&Kernel::<Word>::word(1));
                let mask = Int::constant(0).sub(&bit.int()).bits();
                let row = start.add(&Kernel::constant(i as f32));
                let rhs = read(self.right, &Kernel::x(), &row);
                mask.and(&rhs)
            };
            (0..32)
                .map(term)
                .reduce(|l, r| l.xor(&r))
                .expect("one word")
        });
        out.into_kernel()
    }
}

impl Contraction<Gf2> {
    /// Specialize a packed matrix product while retaining its row layout.
    #[must_use]
    pub fn from_rows(a: BufferDecl, b: BufferDecl) -> Option<PackedRows> {
        PackedRows::new(a, b)
    }
}
