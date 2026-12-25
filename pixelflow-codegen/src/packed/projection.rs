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
