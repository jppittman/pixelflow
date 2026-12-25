//! Scheduling work for products with a fixed operand. Count packed words
//! for parity and signed elements for a projection of measured gains.
//! The algebra determines which dense kernels and deltas are legal.

use super::{Frontier, Point};
use core::time::Duration;

crate::decision::features! {
    /// One invocation.
    fixed,
    /// Regular lane visits for a complete dense evaluation.
    lanes,
    /// Latency from the platform frontier, when available for this algebra.
    calibrated_ns,
    /// Output elements overwritten by a full evaluation.
    output,
    /// Contributions surviving selection by the inputs.
    active,
    /// Contributions changed since the installed product.
    changed,
}

/// The traversal chosen for one transition between operands.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Traversal {
    /// Rebuild using the regular product.
    Dense,
    /// Rebuild from nonzero terms.
    Sparse,
    /// Add the exact change to a known previous result.
    Incremental,
}

/// Whether the previous product can be updated with a representable delta.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Delta {
    Available,
    Unavailable,
}

/// Rows of one decision matrix. Weights are initial nanoseconds per
/// work unit. A calibrated parity product replaces the dense lane estimate.
/// These priors are separate from the measured gains being projected.
#[derive(Clone, Copy, Debug)]
pub struct Prices {
    pub dense: Weights,
    pub sparse: Weights,
    pub incremental: Weights,
}

impl Default for Prices {
    fn default() -> Self {
        Self {
            dense: Weights {
                lanes: 1,
                calibrated_ns: 1,
                output: 1,
                ..Weights::ZERO
            },
            sparse: Weights {
                active: 4,
                output: 1,
                ..Weights::ZERO
            },
            incremental: Weights {
                changed: 5,
                ..Weights::ZERO
            },
        }
    }
}

impl Prices {
    /// Project all legal traversals onto the same latency and scratch
    /// frontier as panel and split plans. An absent footprint rules out
    /// the regular product. A first projection has no reusable state.
    #[must_use]
    pub fn frontier(
        self,
        work: Inputs,
        dense_bytes: Option<usize>,
        delta: Delta,
    ) -> Frontier<Traversal> {
        let [d, s, i] = work.project([self.dense, self.sparse, self.incremental]);
        let points = [
            (Traversal::Dense, d, dense_bytes),
            (Traversal::Sparse, s, Some(0)),
            (
                Traversal::Incremental,
                i,
                (delta == Delta::Available).then_some(0),
            ),
        ]
        .into_iter()
        .filter_map(|(plan, score, bytes)| {
            Some(Point {
                plan,
                scratch_bytes: bytes?,
                latency: Duration::from_nanos(score.try_into().expect("projection price overflow")),
            })
        })
        .collect();
        Frontier::from_points(points)
    }
    /// Fastest feasible product when scratch has no extra charge.
    #[must_use]
    pub fn select(self, work: Inputs, dense_bytes: Option<usize>, delta: Delta) -> Traversal {
        self.frontier(work, dense_bytes, delta)
            .pick(usize::MAX, Duration::ZERO)
            .plan
    }
}

#[test]
fn only_legal_products_compete() {
    use Traversal::*;
    let p = Prices::default();
    let mut w = Inputs {
        fixed: 1,
        lanes: 1000,
        calibrated_ns: 0,
        active: 900,
        output: 50,
        changed: 2,
    };
    assert_eq!(p.select(w, Some(0), Delta::Unavailable), Dense);
    assert_eq!(p.select(w, None, Delta::Unavailable), Sparse);
    assert_eq!(p.select(w, Some(0), Delta::Available), Incremental);
    let f = p.frontier(w, Some(32), Delta::Unavailable);
    assert_eq!(f.pick(32, Duration::ZERO).plan, Dense);
    assert_eq!(f.pick(31, Duration::ZERO).plan, Sparse);
    w.active = 10;
    w.changed = 700;
    assert_eq!(p.select(w, Some(0), Delta::Available), Sparse);
}
