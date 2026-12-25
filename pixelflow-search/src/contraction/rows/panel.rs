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
        assert_eq!(dst.len(), self.width, "packed product width mismatch");
        match dst.len() {
            4 => self.accumulate::<4>(bits, dst, |a, b| a ^ b),
            8 => self.accumulate::<8>(bits, dst, |a, b| a ^ b),
            16 => self.accumulate::<16>(bits, dst, |a, b| a ^ b),
            32 => self.accumulate::<32>(bits, dst, |a, b| a ^ b),
            64 => self.accumulate::<64>(bits, dst, |a, b| a ^ b),
            _ => {
                for (j, chunk) in dst.chunks_mut(64).enumerate() {
                    let panel = Self {
                        data: &self.data[j * 64..],
                        width: chunk.len(),
                        ..self
                    };
                    if chunk.len() == 64 {
                        panel.accumulate::<64>(bits, chunk, |a, b| a ^ b);
                    } else {
                        panel.visit(bits, |row| {
                            for (d, x) in chunk.iter_mut().zip(row) {
                                *d ^= x;
                            }
                        });
                    }
                }
            }
        }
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
        self.accumulate::<2>(&[bits], &mut out, |a, b| a | b);
        u64::from(out[0]) | (u64::from(out[1]) << 32)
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
    assert_eq!(panel.demand(3), 0x8000_0001_0000_0007);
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
