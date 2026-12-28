//! Fixed masks serve as both the right operand of a GF(2) product and
//! the transposed right operand of a signed reduction. The cached result
//! and its operand advance together. No caller supplies an unchecked delta.
use super::{Calibration, Program};
use pixelflow_ir::{
    arena::{BufferDecl, BufferIdentity},
    contraction::PackedRows,
};
use pixelflow_search::contraction::rows;
use pixelflow_search::contraction::rows::updates::{Delta, Inputs, Prices, Traversal};
use std::collections::BTreeSet;

const WORD: usize = u32::BITS as usize;

/// The one-query case already arrives bit packed across the reduction.
/// Select once for all rows. There is no installed previous product.
#[cfg(any(test, feature = "dag-policy"))]
pub(crate) struct Vector<const N: usize> {
    input: [u64; N],
    columns: [usize; N],
    used: usize,
    traversal: Traversal,
}

#[cfg(any(test, feature = "dag-policy"))]
impl<const N: usize> Vector<N> {
    pub(crate) fn new(input: [u64; N], rows: usize, prices: Prices) -> Self {
        assert!(N != 0 && rows != 0, "empty parity product");
        let mut columns = [0; N];
        let mut used = 0;
        for (i, &word) in input.iter().enumerate() {
            if word != 0 {
                columns[used] = i;
                used += 1;
            }
        }
        let work = Inputs {
            fixed: 1,
            lanes: rows as u128 * N as u128,
            active: rows as u128 * used as u128,
            output: rows as u128,
            ..Inputs::default()
        };
        let traversal = prices.select(work, Some(0), Delta::Unavailable);
        Self {
            input,
            columns,
            used,
            traversal,
        }
    }

    pub(crate) fn parity(&self, row: &[u64; N]) -> bool {
        let word = match self.traversal {
            Traversal::Dense => row
                .iter()
                .zip(self.input)
                .fold(0, |sum, (x, q)| sum ^ (x & q)),
            Traversal::Sparse => self.columns[..self.used]
                .iter()
                .fold(0, |sum, &i| sum ^ (row[i] & self.input[i])),
            Traversal::Incremental => unreachable!("no previous query"),
        };
        word.count_ones() & 1 != 0
    }
}

/// A logical bit matrix. Only the last backing word of a row may be partial.
pub struct Masks {
    data: Vec<u32>,
    cols: usize,
    stride: usize,
}

impl Masks {
    /// Pack once, in the bit order consumed by the shared row product.
    pub fn new(rows: usize, cols: usize, bit: impl Fn(usize, usize) -> bool) -> Self {
        assert!(rows > 0 && cols > 0, "empty mask matrix");
        let stride = cols.div_ceil(WORD);
        let mut data = vec![0; rows.checked_mul(stride).expect("mask size overflow")];
        for (i, row) in data.chunks_exact_mut(stride).enumerate() {
            for j in 0..cols {
                row[j / WORD] |= u32::from(bit(i, j)) << (j % WORD);
            }
        }
        Self { data, cols, stride }
    }

    /// Reindex existing packed supports without decoding and repacking bits.
    #[must_use]
    pub fn gather_rows(&self, indices: impl ExactSizeIterator<Item = usize>) -> Self {
        let len = indices
            .len()
            .checked_mul(self.stride)
            .expect("support size overflow");
        assert_ne!(len, 0, "empty support selection");
        let mut data = Vec::with_capacity(len);
        for index in indices {
            data.extend_from_slice(self.row(index));
        }
        assert_eq!(data.len(), len, "incorrect support count");
        Self {
            data,
            cols: self.cols,
            stride: self.stride,
        }
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.data.len() / self.stride
    }
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }
    #[must_use]
    pub fn row(&self, i: usize) -> &[u32] {
        assert!(i < self.rows(), "mask row out of bounds");
        &self.data[i * self.stride..(i + 1) * self.stride]
    }
    #[must_use]
    pub fn at(&self, i: usize, j: usize) -> bool {
        assert!(j < self.cols, "mask column out of bounds");
        self.row(i)[j / WORD] >> (j % WORD) & 1 != 0
    }
}

/// Y = W M over GF(2). Edits toggle coordinates in W, including repeated
/// coordinates. The initial result for an empty W is known exactly.
pub struct Parity<'a> {
    masks: &'a Masks,
    active: BTreeSet<(usize, usize)>,
    output: Masks,
    product: Option<PackedRows>,
    prices: Prices,
}

impl<'a> Parity<'a> {
    #[must_use]
    pub fn zero(rows: usize, masks: &'a Masks, prices: Prices) -> Self {
        fn decl(height: usize, width: usize) -> Option<BufferDecl> {
            Some(BufferDecl {
                id: BufferIdentity::mint(),
                height: height.try_into().ok()?,
                width: width.try_into().ok()?,
            })
        }
        let k = masks.rows().div_ceil(WORD);
        let product = decl(rows, k).and_then(|l| PackedRows::new(l, decl(k * WORD, masks.stride)?));
        Self {
            masks,
            active: BTreeSet::new(),
            output: Masks::new(rows, masks.cols, |_, _| false),
            product,
            prices,
        }
    }

    #[must_use]
    pub fn result(&self) -> &Masks {
        &self.output
    }

    /// Apply a batch of edits, executing only the selected traversal.
    pub fn toggle(&mut self, edits: &[(usize, usize)]) -> Traversal {
        let m = self.masks;
        for &(r, bit) in edits {
            assert!(
                r < self.output.rows() && bit < m.rows(),
                "weight edit out of bounds"
            );
            if !self.active.insert((r, bit)) {
                assert!(self.active.remove(&(r, bit)));
            }
        }
        let output = self.output.data.len() as u128;
        let mut work = Inputs {
            fixed: 1,
            output,
            lanes: output * m.rows() as u128,
            calibrated_ns: 0,
            active: self.active.len() as u128 * m.stride as u128,
            changed: edits.len() as u128 * m.stride as u128,
        };
        let dense = self.product.map(|shape| {
            let [rows, k, n] = shape.dimensions();
            let density = self.active.len() as f64 / (rows * k) as f64;
            let plan = match Calibration::PlatformLocal.predict(shape, density) {
                Some(frontier) => {
                    let point = frontier.pick(usize::MAX, core::time::Duration::ZERO);
                    work.calibrated_ns = point.latency.as_nanos();
                    work.lanes = 0;
                    point.plan
                }
                None => {
                    assert!(crate::ROW_MODEL.is_none(), "invalid density");
                    rows::select(shape)
                }
            };
            let bytes =
                (plan.work().scratch_words + rows * (k / WORD) + k * (n / WORD)) * size_of::<u32>();
            (plan, bytes)
        });
        let choice = self
            .prices
            .select(work, dense.map(|(_, bytes)| bytes), Delta::Available);
        if choice == Traversal::Dense {
            self.dense(dense.expect("illegal dense product").0);
            return choice;
        }
        if choice == Traversal::Sparse {
            self.output.data.fill(0);
        }
        let add = |&(row, k): &(usize, usize)| {
            let dst = &mut self.output.data[row * m.stride..(row + 1) * m.stride];
            rows::Panel::new(m.row(k), m.stride, m.stride).parity(&[1], dst);
        };
        match choice {
            Traversal::Sparse => {
                self.active.iter().for_each(add);
            }
            Traversal::Incremental => edits.iter().for_each(add),
            Traversal::Dense => unreachable!(),
        }
        choice
    }

    fn dense(&mut self, plan: rows::Plan) {
        let [rows, k, _] = plan.product().dimensions();
        let mut left = vec![0; rows * (k / WORD)];
        for &(r, b) in &self.active {
            left[r * (k / WORD) + b / WORD] |= 1 << (b % WORD);
        }
        // PackedRows requires whole words. No padded coordinate can be
        // addressed by a caller, and the extra reduction terms are zero.
        let mut right = self.masks.data.clone();
        right.resize(k * self.masks.stride, 0);
        Program::from_plan(plan)
            .execute([&left, &right], &mut self.output.data)
            .expect("invalid parity buffers");
    }
}

/// Y = G Mᵀ with bits interpreted as 0/1. Signed timing gains must add
/// with multiplicity. XOR here would erase repeated evidence.
pub struct Signed<'a> {
    masks: &'a Masks,
    selected: Vec<Vec<usize>>,
    previous: Option<Vec<i64>>,
    output: Vec<i64>,
    prices: Prices,
}

impl<'a> Signed<'a> {
    #[must_use]
    pub fn new(rows: usize, masks: &'a Masks, prices: Prices) -> Self {
        assert!(rows > 0, "empty signed product");
        let selected = (0..masks.cols())
            .map(|c| (0..masks.rows()).filter(|&r| masks.at(r, c)).collect())
            .collect();
        Self {
            masks,
            selected,
            previous: None,
            output: vec![0; rows.checked_mul(masks.rows()).expect("signed output size")],
            prices,
        }
    }

    #[must_use]
    pub fn row(&self, row: usize) -> &[i64] {
        assert!(self.previous.is_some(), "uninitialized signed product");
        let n = self.masks.rows();
        assert!(row < self.output.len() / n, "signed row out of bounds");
        &self.output[row * n..(row + 1) * n]
    }

    /// Install a complete operand and update the cached projection.
    pub fn replace(&mut self, left: &[i64]) -> Traversal {
        let n = self.masks.rows();
        let k = self.masks.cols();
        let rows = self.output.len() / n;
        assert_eq!(
            left.len(),
            rows.checked_mul(k).expect("signed input size"),
            "signed input shape"
        );
        let mut work = Inputs {
            fixed: 1,
            lanes: left.len() as u128 * n as u128,
            output: self.output.len() as u128,
            ..Inputs::default()
        };
        let mut previous = self.previous.take();
        let mut legal = previous.is_some();
        let old = previous.get_or_insert_with(|| vec![0; left.len()]);
        for (i, (&a, &b)) in left.iter().zip(old.iter()).enumerate() {
            if a == 0 && b == 0 {
                continue;
            }
            let entries = self.selected[i % k].len() as u128;
            if a != 0 {
                work.active += entries;
            }
            if a != b {
                work.changed += entries;
                legal &= a.checked_sub(b).is_some();
            }
        }
        let delta = if legal {
            Delta::Available
        } else {
            Delta::Unavailable
        };
        let choice = self.prices.select(work, Some(0), delta);
        for ((new, prior), dst) in left
            .chunks_exact(k)
            .zip(old.chunks_exact_mut(k))
            .zip(self.output.chunks_exact_mut(n))
        {
            if choice != Traversal::Incremental {
                dst.fill(0);
            }
            for (c, (&value, last)) in new.iter().zip(prior).enumerate() {
                let change = match choice {
                    Traversal::Incremental => value.checked_sub(*last).expect("delta overflow"),
                    _ => value,
                };
                *last = value;
                if choice == Traversal::Dense {
                    for (j, total) in dst.iter_mut().enumerate() {
                        if self.masks.at(j, c) {
                            *total = total.checked_add(change).expect("dense sum overflow");
                        }
                    }
                } else if change != 0 {
                    for &j in &self.selected[c] {
                        dst[j] = dst[j].checked_add(change).expect("signed update overflow");
                    }
                }
            }
        }
        self.previous = previous;
        choice
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_search::contraction::rows::updates::Weights;

    fn prefer(winner: Traversal) -> Prices {
        let price = |kind| Weights {
            fixed: u32::from(kind != winner),
            ..Weights::ZERO
        };
        Prices {
            dense: price(Traversal::Dense),
            sparse: price(Traversal::Sparse),
            incremental: price(Traversal::Incremental),
        }
    }

    #[test]
    fn one_query_agrees_with_the_bit_oracle_and_original_supports() {
        for input in [[0; 3], [1, 0, 1 << 63], [u64::MAX; 3]] {
            for traversal in [Traversal::Sparse, Traversal::Dense] {
                let product = Vector::new(input, 2, prefer(traversal));
                assert_eq!(product.traversal, traversal);
                for row in [[1, 1, 1], [0xabcd, 0, 1 << 63]] {
                    let want = !(0..192)
                        .filter(|i| (input[i / 64] & row[i / 64]) >> (i % 64) & 1 != 0)
                        .count()
                        .is_multiple_of(2);
                    assert_eq!(product.parity(&row), want);
                }
            }
        }
        let m = Masks::new(7, 101, |r, c| c % 7 == r);
        let a = m.gather_rows([6, 1, 6].into_iter());
        for (i, j) in [6, 1, 6].into_iter().enumerate() {
            assert_eq!(a.row(i), m.row(j));
        }
    }

    #[test]
    fn repricing_parity_and_signed_projection_preserves_every_coordinate() {
        let basis = Masks::new(67, 71, |i, j| (i + j * 7) % 9 <= 3);
        let mut forward = Parity::zero(4, &basis, Prices::default());
        let mut backward = Signed::new(4, &basis, Prices::default());
        let mut w = [[false; 67]; 4];
        let mut gains = [[0_i64; 71]; 4];
        for (round, mode) in [
            Traversal::Sparse,
            Traversal::Incremental,
            Traversal::Dense,
            Traversal::Incremental,
            Traversal::Sparse,
        ]
        .into_iter()
        .enumerate()
        {
            let edits = [(3, 66), (2, 32), (0, 0), (0, 0), (round % 4, round)];
            forward.prices = prefer(mode);
            assert_eq!(forward.toggle(&edits), mode);
            for (r, b) in edits {
                w[r][b] ^= true;
            }
            gains[1][64] = 5 - 3 * round as i64;
            gains[2][0] = -9;
            gains[2][9] = -9;
            gains[3][70] ^= 2;
            backward.prices = prefer(mode);
            assert_eq!(backward.replace(gains.as_flattened()), mode);
            for r in 0..4 {
                for i in 0..71 {
                    assert_eq!(
                        forward.result().at(r, i),
                        (0..67).fold(false, |v, b| v ^ (w[r][b] && basis.at(b, i)))
                    );
                }
                for b in 0..67 {
                    let sum: i64 = (0..71)
                        .filter(|&i| basis.at(b, i))
                        .map(|i| gains[r][i])
                        .sum();
                    assert_eq!(backward.row(r)[b], sum);
                }
            }
        }
    }

    #[test]
    fn replacement_cannot_reuse_a_missing_or_unrepresentable_delta() {
        let m = Masks::new(1, 1, |_, _| true);
        let mut p = Signed::new(1, &m, prefer(Traversal::Incremental));
        assert_ne!(p.replace(&[i64::MIN]), Traversal::Incremental);
        assert_ne!(p.replace(&[i64::MAX]), Traversal::Incremental);
        assert_eq!(p.row(0), &[i64::MAX]);
    }
}
