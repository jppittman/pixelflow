//! Independent full vectors per column trip. The selector enumerates
//! only widths it can store and that divide this loop exactly.

use super::{SearchModel, Site};

crate::search::decision::features! {
    /// One column loop.
    fixed,
    /// Trips per row after grouping.
    trips,
    /// Definitions replicated across the group.
    definitions,
    /// Conditional blocks replicated across the group.
    arms,
}

/// Minimize the estimated cost per row. Equal scores prefer smaller groups.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// One vector per trip.
    pub single: Weights,
    /// Two independent vectors per trip.
    pub pair: Weights,
    /// Four independent vectors per trip.
    pub quad: Weights,
}

impl Default for Matrix {
    fn default() -> Self {
        // Prefer a pair wherever supported. If the pair is illegal,
        // the original single-vector loop wins the tie.
        let extra = Weights {
            fixed: 1,
            ..Weights::ZERO
        };
        Self {
            single: extra,
            pair: Weights::ZERO,
            quad: extra,
        }
    }
}

impl SearchModel {
    /// Cost of one admissible independent column grouping.
    ///
    /// # Panics
    /// Each width must have its own registered row.
    #[must_use]
    pub fn interleave_cost(&self, vectors: u32, inputs: Inputs) -> u128 {
        let weights = match vectors {
            1 => self.interleave.single,
            2 => self.interleave.pair,
            4 => self.interleave.quad,
            _ => panic!("unregistered column group of {vectors} vectors"),
        };
        self.evaluator().price(
            Site::Interleave(vectors),
            COLUMNS,
            inputs.row(),
            weights.row(),
        )
    }
}
