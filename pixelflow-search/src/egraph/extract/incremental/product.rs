//! One sparse panel of A × D. A[producer, reader] is the selected use
//! relation. D[reader, trial] is demand after the trial cuts that reader.
//! Store only nonempty rows of A and stream scope exports through the
//! same panel so large reach sets never need a second dense copy.
use super::{Live, LiveTable};
use crate::contraction::rows::Panel;

pub(super) const COLUMNS: usize = u32::BITS as usize;

pub(super) struct Product {
    left: LiveTable<u32>,
    targets: Vec<Live>,
    right: [[u32; 2]; COLUMNS],
    used: usize,
}

impl Product {
    pub(super) fn new(len: usize) -> Self {
        Self {
            left: LiveTable::from_fn(len, |_| 0),
            targets: Vec::new(),
            right: [[0; 2]; COLUMNS],
            used: 0,
        }
    }

    /// Columns with empty right rows contribute nothing to any destination.
    pub(super) fn column(&mut self, lanes: u64) -> Option<u32> {
        if lanes == 0 {
            return None;
        }
        self.right[self.used] = [lanes as u32, (lanes >> 32) as u32];
        let bit = 1u32 << self.used;
        self.used += 1;
        Some(bit)
    }

    pub(super) fn edge(&mut self, bit: u32, target: Live) {
        let row = &mut self.left[target];
        if *row == 0 {
            self.targets.push(target);
        }
        *row |= bit;
    }

    /// Read the whole frontier before writing any row of the next one.
    pub(super) fn accumulate(&mut self, visible: &mut LiveTable<u64>) {
        if self.used == 0 {
            assert!(self.targets.is_empty());
            return;
        }
        let rhs = Panel::new(self.right[..self.used].as_flattened(), 2, 2);
        for id in self.targets.drain(..) {
            let bits = core::mem::take(&mut self.left[id]);
            visible[id] |= rhs.demand(bits);
        }
        self.used = 0;
    }
}

#[test]
fn packed_product_preserves_overlaps_and_short_last_panel() {
    let mut product = Product::new(39);
    let mut actual = LiveTable::from_fn(39, |_| 1);
    let mut expected = LiveTable::from_fn(39, |_| 1u64);
    for width in [32, 0, 1, 31, 4] {
        for i in 0..width {
            let lanes = 0x8000_0000_8000_0001u64.rotate_left(i);
            let bit = product.column(lanes).unwrap();
            for j in 0..39 {
                if (i + j) % 3 != 0 {
                    let id = Live::from_index(j as usize);
                    product.edge(bit, id);
                    expected[id] |= lanes;
                }
            }
        }
        assert!(product.column(0).is_none());
        product.accumulate(&mut actual);
        for i in 0..39 {
            let id = Live::from_index(i);
            assert_eq!(actual[id], expected[id]);
        }
    }
}
