//! Vertical runs covering the same number of output samples.
use super::{SearchModel, Site};

crate::search::decision::features! {
    /// Samples issued by each thread.
    rows,
    /// Threads covering the comparison window.
    threads,
    /// Arithmetic across that window at the candidate's frequencies.
    work,
}

/// Compare legal run heights before comparing the tile with the frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// Minimum score wins, with shorter runs first on ties.
    pub height: Weights,
}

impl Default for Matrix {
    fn default() -> Self {
        Self {
            height: Weights {
                rows: 1,
                ..Weights::ZERO
            },
        }
    }
}

impl SearchModel {
    /// Price one eligible run of the given height.
    #[must_use]
    pub fn run_cost(&self, rows: u32, threads: u32, work: u128) -> u128 {
        let inputs = Inputs {
            rows: rows.into(),
            threads: threads.into(),
            work,
        };
        self.evaluator().price(
            Site::RunHeight(rows),
            COLUMNS,
            inputs.row(),
            self.runs.height.row(),
        )
    }
}
