//! The host leaf for packed row products. A panel can be a strided quadrant
//! of a larger product or a compact block in a sparse triangular solve.
//! Keep the join static. Only parity permits the seven-product split.

/// Right operand of a packed product with a row stride in words.
#[derive(Clone, Copy)]
pub struct Panel<'a> {
    data: &'a [u32],
    stride: usize,
    width: usize,
}

// The demand planner draws its batch widths from the same list as
// the packed row specializations.
macro_rules! widths {
    ($($w:literal),+) => {
        pub(super) const WIDTHS: &[usize] = &[$($w),+];
        impl Panel<'_> {
            #[inline]
            fn join(self, bits: &[u32], dst: &mut [u32], join: impl Fn(u32, u32) -> u32 + Copy) {
                assert_eq!(dst.len(), self.width, "packed product width mismatch");
                match dst.len() {
                    $($w => self.accumulate::<$w>(bits, dst, join),)+
                    _ => self.tail(bits, dst, join),
                }
            }
        }
    };
}
widths!(1, 2, 4, 8, 16, 32, 64);

impl<'a> Panel<'a> {
    /// Each set bit of the left row selects one row of this view.
    ///
    /// # Panics
    /// The width must be positive and fit both the stride and storage.
    #[must_use]
    #[inline]
    pub fn new(data: &'a [u32], stride: usize, width: usize) -> Self {
        assert!(
            width > 0 && width <= stride && width <= data.len(),
            "invalid packed panel"
        );
        Self {
            data,
            stride,
            width,
        }
    }

    #[inline]
    fn row(self, r: usize) -> &'a [u32] {
        let i = r.checked_mul(self.stride).expect("row offset overflow");
        &self.data[i..][..self.width]
    }

    /// XOR a row of a GF(2) product into the destination, including panel tails.
    ///
    /// # Panics
    /// The destination width must match the panel. Every set input bit
    /// must select a complete row, including for a partial panel.
    #[inline]
    pub fn parity(self, bits: &[u32], dst: &mut [u32]) {
        self.join(bits, dst, |a, b| a ^ b)
    }

    /// Boolean product. Contributions are idempotent even when two
    /// selected readers demand the same lane.
    #[inline]
    pub(crate) fn demand_into(self, bits: &[u32], dst: &mut [u32]) {
        self.join(bits, dst, |a, b| a | b)
    }

    /// One row of a Boolean product for 64 simultaneous demands. Even
    /// multiplicities remain live when the same trial reaches two inputs.
    ///
    /// # Panics
    /// Each selected row must contain exactly two words.
    #[must_use]
    #[inline]
    pub fn demand(self, bits: u32) -> u64 {
        assert_eq!(self.width, 2);
        let mut out = [0; 2];
        self.demand_into(&[bits], &mut out);
        u64::from(out[0]) | (u64::from(out[1]) << 32)
    }

    #[inline]
    fn tail(self, bits: &[u32], dst: &mut [u32], join: impl Fn(u32, u32) -> u32 + Copy) {
        const LAST: usize = WIDTHS[WIDTHS.len() - 1];
        for (j, chunk) in dst.chunks_mut(LAST).enumerate() {
            let panel = Self {
                data: &self.data[j * LAST..],
                width: chunk.len(),
                ..self
            };
            if chunk.len() == LAST {
                panel.accumulate::<LAST>(bits, chunk, join);
            } else {
                panel.visit(bits, |row| {
                    for (d, x) in chunk.iter_mut().zip(row) {
                        *d = join(*d, *x);
                    }
                });
            }
        }
    }
    #[inline(always)]
    fn visit(self, bits: &[u32], mut f: impl FnMut(&[u32])) {
        for (k, &mask) in bits.iter().enumerate() {
            let mut live = mask;
            while live != 0 {
                let index = 32 * k + live.trailing_zeros() as usize;
                live &= live - 1;
                f(self.row(index));
            }
        }
    }
    #[inline(always)]
    fn accumulate<const W: usize>(
        self,
        bits: &[u32],
        dst: &mut [u32],
        join: impl Fn(u32, u32) -> u32,
    ) {
        let mut acc = [0; W];
        acc.copy_from_slice(dst);
        self.visit(bits, |row| {
            let src = &row[..W];
            for i in 0..W {
                acc[i] = join(acc[i], src[i]);
            }
        });
        dst.copy_from_slice(&acc);
    }
}

#[test]
fn packed_row_parity_and_demand_have_distinct_joins() {
    let words = [0b111, 0x8000_0001, 42, 0b110, 0x8000_0000, 43];
    let panel = Panel::new(&words, 3, 2);
    let mut parity = [0, 0];
    panel.parity(&[3], &mut parity);
    assert_eq!(parity, [1, 1]);
    let mut dst = [0; 2];
    panel.demand_into(&[3], &mut dst);
    assert_eq!(panel.demand(3), 0x8000_0001_0000_0007);
    assert_eq!(dst, [7, 0x8000_0001]);
}

#[test]
fn strided_parity_accumulates_existing_words_across_partial_panels() {
    let stride = 137;
    let width = 131;
    let data: Vec<u32> = (0..(stride * 33 + width))
        .map(|i| (i as u32).wrapping_mul(0x82cb_a123))
        .collect();
    let panel = Panel::new(&data, stride, width);
    let mut out = vec![0xabcd_1234; width];
    panel.parity(&[0x8000_0001, 2], &mut out);
    for (i, word) in out.into_iter().enumerate() {
        assert_eq!(
            word,
            0xabcd_1234 ^ data[i] ^ data[31 * stride + i] ^ data[33 * stride + i]
        );
    }
}

#[test]
#[should_panic(expected = "packed product width mismatch")]
fn parity_rejects_the_wrong_destination_width() {
    Panel::new(&[1, 2], 2, 2).parity(&[1], &mut [0]);
}
