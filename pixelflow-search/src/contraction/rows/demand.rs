//! A demand cut removes one reader's contributions. XOR cannot undo an OR.
//! The single-edit plan keeps reader counts. Full rebuilds pack independent
//! edits together and retain the uncut result in bit zero.
use super::{
    Frontier,
    updates::{Inputs, Prices, Traversal, Weights},
};
use core::time::Duration;

/// Prices and workspace for the compiler's own Boolean products. The limit
/// counts additional payload over one word per vertex and a source word.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub prices: Prices,
    pub extra_bytes: usize,
    pub penalty_per_mib: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub traversal: Traversal,
    pub words: usize,
}

impl From<Plan> for Traversal {
    fn from(plan: Plan) -> Self {
        plan.traversal
    }
}

impl Plan {
    pub fn sites(self) -> usize {
        match self.traversal {
            Traversal::Incremental => 1,
            _ => self.words * u32::BITS as usize - 1,
        }
    }
}

/// Work visible without enumerating the result of any edit.
pub(crate) struct Shape {
    pub slots: usize,
    pub active: usize,
    pub edges: usize,
    pub sites: usize,
    pub reachable: u128,
}

impl Schedule {
    /// Initial work rates. The parity calibration does not apply to OR.
    pub const DEFAULT: Self = Self {
        prices: Prices {
            dense: Weights {
                fixed: 1,
                lanes: 1,
                output: 1,
                ..Weights::ZERO
            },
            sparse: Weights {
                fixed: 1,
                active: 1,
                output: 1,
                ..Weights::ZERO
            },
            incremental: Weights {
                fixed: 1,
                output: 1,
                changed: 5,
                ..Weights::ZERO
            },
        },
        extra_bytes: usize::MAX,
        penalty_per_mib: Duration::ZERO,
    };

    pub(crate) fn plan(self, shape: Shape) -> Plan {
        let Shape {
            slots,
            active,
            edges,
            sites,
            reachable,
        } = shape;
        assert!(
            sites > 0 && active <= slots && active != 0,
            "empty demand projection"
        );
        let mut points = Vec::new();
        let mut offer = |plan: Plan, work: Inputs, bytes: u128| {
            if bytes <= self.extra_bytes as u128 {
                points.push(self.prices.point(plan, work, bytes as usize));
            }
        };
        let (n, m, e) = (slots as u128, active as u128, edges as u128);
        let index = size_of::<usize>() as u128;
        let word = size_of::<u32>() as u128;
        // Use the packed leaf widths. Wider than a single leaf simply
        // repeats a full panel. No trial limit is imposed on the sweep.
        for &words in super::panel::WIDTHS {
            let dense = Plan {
                traversal: Traversal::Dense,
                words,
            };
            let sparse = Plan {
                traversal: Traversal::Sparse,
                words,
            };
            let batches = sites.div_ceil(dense.sites()) as u128;
            let w = words as u128;
            let scratch = (n + 1) * (w - 1) * word;
            // A packed row amortizes the destination update over readers.
            // A scatter visits each edge directly, without building a panel.
            let work = Inputs {
                fixed: batches,
                lanes: batches * (m * w + e),
                active: batches * e * w,
                output: batches * m * w,
                ..Inputs::default()
            };
            offer(sparse, work, scratch);
            offer(
                dense,
                work,
                scratch + n * (word + index) + (u32::BITS as u128 - 1) * w * word,
            );
            if dense.sites() >= sites {
                break;
            }
        }
        // A baseline built once plus a conservative estimate of touched
        // rows. Every edit restores the same counts before the next one.
        let state_words = COUNT_WORDS as u128;
        offer(
            Plan {
                traversal: Traversal::Incremental,
                words: 1,
            },
            Inputs {
                fixed: sites as u128,
                output: m + e,
                changed: reachable,
                ..Inputs::default()
            },
            n * (state_words * index - word),
        );
        Frontier::from_points(points)
            .pick(self.extra_bytes, self.penalty_per_mib)
            .plan
    }
}

/// Baseline and current reader and export counts, touched list, work stack.
pub(crate) const COUNT_WORDS: usize = 6;

#[cfg(test)]
pub(crate) fn controls() -> [Schedule; 5] {
    let slow = Weights {
        fixed: 1_000_000,
        ..Weights::ZERO
    };
    let wide = Weights {
        fixed: 1,
        ..Weights::ZERO
    };
    let force = |dense, sparse, incremental| Schedule {
        prices: Prices {
            dense,
            sparse,
            incremental,
        },
        ..Schedule::DEFAULT
    };
    [
        Schedule::DEFAULT,
        force(wide, slow, slow),
        force(slow, wide, slow),
        force(slow, slow, wide),
        Schedule {
            extra_bytes: 0,
            ..Schedule::DEFAULT
        },
    ]
}

#[test]
fn demand_traversal_and_layout_respond_to_prices_and_scratch() {
    let plans = controls().map(|s| {
        s.plan(Shape {
            slots: 500,
            active: 480,
            edges: 860,
            sites: 132,
            reachable: 650,
        })
    });
    assert_eq!(plans[1].traversal, Traversal::Dense);
    assert_eq!(plans[2].traversal, Traversal::Sparse);
    assert_eq!(plans[3].traversal, Traversal::Incremental);
    assert!(plans[1].sites() >= 132);
    assert!(plans[2].sites() >= 132);
    assert_eq!(plans[4].traversal, Traversal::Sparse);
    assert!(plans[4].sites() < 132);
}
