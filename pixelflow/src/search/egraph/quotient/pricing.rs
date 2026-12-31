//! Compare lawful product traversals without rebuilding their proof graph.
//! Count the emitted lattices, the work per lattice and first-use setup.
//! Both ordinary reductions and periodic actions use these observations.
use super::{ProductCost, Rates, Use};

/// Price the search itself before constructing a one-shot product graph.
/// Eligibility, such as a valid width and a single row, stays with the caller.
pub mod admission {
    crate::search::decision::features! {
        /// One request to discover a product decomposition.
        requests,
        /// Number of output columns that might amortize discovery.
        columns,
    }

    impl Inputs {
        /// One first-use request, before assigning a device price.
        #[must_use]
        pub fn for_width(columns: u32) -> Self {
            Self {
                requests: 1,
                columns: u128::from(columns),
            }
        }
    }

    /// Cost of constructing a search versus the work potentially saved.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct Admission {
        /// Fixed and per-column search overhead.
        pub search: Weights,
        /// Opportunity lost if discovery is skipped.
        pub skip: Weights,
    }
    impl Admission {
        /// Reproduce the current first-pull crossover. A tie admits search.
        pub const DEFAULT: Self = Self {
            search: Weights {
                requests: 8192,
                columns: 0,
            },
            skip: Weights {
                requests: 0,
                columns: 1,
            },
        };

        /// Export names and coefficient rows in comparison order.
        #[must_use]
        pub fn rows(self) -> [(&'static str, Weights); 2] {
            [("search", self.search), ("skip", self.skip)]
        }

        /// Reprice the same request without changing the proof budget.
        #[must_use]
        pub fn explores(self, columns: u32) -> bool {
            let input = Inputs::for_width(columns);
            self.search.dot(input) <= self.skip.dot(input)
        }
    }
}

crate::search::decision::features! {
    weight = u64;
    /// New programs compiled on a first use.
    compilations,
    /// Specialization work across all new programs.
    expansion,
    /// Lattices dispatched, including a grouping stage if present.
    launches,
    /// Source terms read on the direct path or at a low digit.
    visits,
    /// Output indices formed by the stage.
    indices,
    /// Outputs requiring correction of a non-power-of-two quotient.
    corrections,
    /// Source samples combined for the next coarser stage.
    groups,
}

/// Per-target coefficients. Occupancy is the number of idle lanes paid by
/// a dispatch. It changes visits, independently of the price of a visit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// Unfilled lanes per launch under this target model.
    pub occupancy: u32,
    /// Unfactored masked reduction.
    pub direct: Weights,
    /// One partition of a masked reduction.
    pub partition: Weights,
    /// One stage of a periodic action, including a one-stage direct action.
    pub action: Weights,
}

impl Rates {
    /// Convert the existing target description into editable rows. These
    /// priors reproduce the original traversal scores. Prices can be fitted
    /// independently, including the former fixed correction and term costs.
    #[must_use]
    pub fn matrix(self) -> Matrix {
        // Two comparisons, two selects, subtraction and addition.
        const CORRECTION: u64 = 6;
        // See docs/results/2026-12-17-periodic-actions.md. An action term
        // computes a residue, a component transform and a reduction.
        const TERM: u64 = 64;
        const MIN_LAUNCH: u64 = 128 * TERM;
        let partition = Weights {
            compilations: self.setup,
            expansion: self.expansion.into(),
            launches: self.launch.into(),
            visits: self.digit.into(),
            indices: self.index.into(),
            corrections: CORRECTION,
            groups: self.group.into(),
        };
        Matrix {
            occupancy: self.occupancy,
            direct: Weights {
                visits: 1,
                ..Weights::ZERO
            },
            partition,
            action: Weights {
                expansion: u64::from(self.expansion) * TERM,
                launches: u64::from(self.launch).max(MIN_LAUNCH),
                visits: TERM,
                ..partition
            },
        }
    }
}

/// A scalar extraction cost together with everything needed to replay it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Quote {
    /// Unweighted, target-dependent counts.
    pub inputs: Inputs,
    /// Row used for this implementation.
    pub weights: Weights,
}

impl Quote {
    /// Full score in the common accumulator, before the bounded product
    /// extractor maps costs into its machine-word range.
    #[must_use]
    pub fn score(self) -> u128 {
        self.weights.dot(self.inputs)
    }

    // ProductCost's top element is u64::MAX. Keep this explicit at the
    // extraction boundary, so export and fitting retain the raw score.
    fn bounded(self) -> u64 {
        self.score().min(u128::from(u64::MAX)) as u64
    }
}

#[derive(Clone, Copy, Debug)]
enum Domain {
    Masked { terms: u64, demand: u32 },
    Action { width: u32, components: u32 },
}

/// A comparison specialized to one domain and reuse horizon. Graph
/// discovery is independent of the matrix and can serve many comparisons.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    matrix: Matrix,
    usage: Use,
    domain: Domain,
}

impl Matrix {
    /// Export the stage coefficients. Occupancy is an input to the visit
    /// count and stays in the target description.
    #[must_use]
    pub fn rows(self) -> [(&'static str, Weights); 3] {
        [
            ("direct", self.direct),
            ("partition", self.partition),
            ("action", self.action),
        ]
    }

    /// Prices for a family of masked reductions. An explicit request for
    /// a prepared product compares only product orders.
    #[must_use]
    pub fn masked(self, usage: Use, terms: u64, demand: u32) -> Policy {
        Policy {
            matrix: self,
            usage,
            domain: Domain::Masked { terms, demand },
        }
    }

    /// Prices for the requested component lattice and its direct equivalent.
    #[must_use]
    pub fn periodic(self, usage: Use, [width, components]: [u32; 2]) -> Policy {
        Policy {
            matrix: self,
            usage,
            domain: Domain::Action { width, components },
        }
    }
}

impl Policy {
    /// Observation behind the unfactored alternative, when admitted.
    #[must_use]
    pub fn direct_quote(&self) -> Option<Quote> {
        match self.domain {
            Domain::Action { width, .. } => Some(self.factor_quote(width, width, width)),
            Domain::Masked { .. } if self.usage == Use::Prepared => None,
            Domain::Masked { terms, demand } => Some(Quote {
                inputs: Inputs {
                    visits: (u128::from(demand) + u128::from(self.matrix.occupancy))
                        * u128::from(terms),
                    ..Inputs::default()
                },
                weights: self.matrix.direct,
            }),
        }
    }

    /// Contribution of one factor. The graph owns the remaining factors,
    /// so a shared subproduct never pays an extra copy of the chain here.
    #[must_use]
    pub fn factor_quote(&self, width: u32, demand: u32, radix: u32) -> Quote {
        let r = u128::from(radix);
        let idle = u128::from(self.matrix.occupancy);
        let first = u128::from(self.usage == Use::Once);
        match self.domain {
            Domain::Masked { .. } => {
                let demand = u128::from(demand);
                let groups = u128::from(width > radix);
                let launches = 1 + groups;
                Quote {
                    inputs: Inputs {
                        compilations: first * launches,
                        expansion: first * launches * r * r,
                        launches,
                        visits: (demand + idle) * r,
                        indices: demand,
                        corrections: if radix.is_power_of_two() { 0 } else { demand },
                        groups: groups * (u128::from(width) + idle * r),
                    },
                    weights: self.matrix.partition,
                }
            }
            Domain::Action { width, components } => {
                let points = u128::from(width) * u128::from(components);
                Quote {
                    inputs: Inputs {
                        compilations: first,
                        expansion: first,
                        launches: 1,
                        visits: (points + idle) * r,
                        indices: points,
                        ..Inputs::default()
                    },
                    weights: self.matrix.action,
                }
            }
        }
    }
}

impl ProductCost for Policy {
    fn direct(&self) -> Option<u64> {
        self.direct_quote().map(Quote::bounded)
    }
    fn factor(&self, width: u32, demand: u32, radix: u32) -> u64 {
        self.factor_quote(width, demand, radix).bounded()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_probe_and_a_partition_have_independent_prices() {
        let mut admission = admission::Admission::DEFAULT;
        for columns in [0, 1, 8191, 8192, 8193] {
            assert_eq!(admission.explores(columns), columns >= 8192);
            let inputs = admission::Inputs::for_width(columns);
            let [search, skip] = admission.rows().map(|(_, row)| row.dot(inputs));
            assert_eq!(admission.explores(columns), search <= skip);
        }
        admission.skip.columns = 2;
        assert!(admission.explores(4096));
        assert!(!admission.explores(4095));
        let mut m = Rates::SIMD.matrix();
        let quote = m.masked(Use::Once, 60, 31).factor_quote(60, 31, 3);
        assert_eq!(m.rows()[1], ("partition", quote.weights));
        m.partition.corrections += 2;
        let new = m.masked(Use::Once, 60, 31).factor_quote(60, 31, 3);
        assert_eq!(quote.inputs, new.inputs);
        assert_eq!(new.score() - quote.score(), 62);
        assert!(admission.explores(4096));
    }

    #[test]
    fn default_rows_match_independent_term_counts_and_replay() {
        for rates in [
            Rates::SIMD,
            Rates {
                setup: 9_000_000_000,
                occupancy: 32768,
                launch: 70_000_000,
                expansion: 0,
                ..Rates::SIMD
            },
        ] {
            for usage in [Use::Once, Use::Prepared] {
                let first = u64::from(usage == Use::Once);
                let mask = rates.matrix().masked(usage, 31, 17);
                let idle = u64::from(rates.occupancy);
                assert_eq!(
                    mask.direct(),
                    (usage == Use::Once).then_some((17 + idle) * 31)
                );
                let policy = rates.matrix().periodic(usage, [60, 7]);
                assert_eq!(policy.direct().unwrap(), policy.factor(60, 60, 60));
                for radix in [2u32, 3, 4, 5, 6, 10, 12, 15, 30, 60] {
                    let r = u64::from(radix);
                    let stage = u64::from(rates.launch)
                        + first * (rates.setup + u64::from(rates.expansion) * r * r);
                    let grouped = if radix < 60 {
                        stage + (60 + idle * r) * u64::from(rates.group)
                    } else {
                        0
                    };
                    let correction = if radix.is_power_of_two() { 0 } else { 6 };
                    let expected = stage
                        + (17 + idle) * r * u64::from(rates.digit)
                        + 17 * (u64::from(rates.index) + correction)
                        + grouped;
                    assert_eq!(mask.factor(60, 17, radix), expected);
                    let action = first * (rates.setup + 64 * u64::from(rates.expansion))
                        + u64::from(rates.launch).max(8192)
                        + (420 + idle) * r * 64
                        + 420 * u64::from(rates.index);
                    assert_eq!(policy.factor(60, 17, radix), action);
                    for quote in [
                        mask.factor_quote(60, 17, radix),
                        policy.factor_quote(60, 17, radix),
                    ] {
                        let inputs = quote.inputs.row();
                        assert_eq!(COLUMNS.len(), inputs.len());
                        let replay = inputs
                            .into_iter()
                            .zip(quote.weights.row())
                            .map(|(n, w)| n * u128::from(w))
                            .sum::<u128>();
                        assert_eq!(quote.score(), replay);
                    }
                }
            }
        }
    }

    #[test]
    fn the_bounded_extractor_does_not_wrap_or_truncate_the_export() {
        let m = Rates {
            setup: u64::MAX,
            ..Rates::SIMD
        }
        .matrix();
        let policy = m.masked(Use::Once, 17, 17);
        let quote = policy.factor_quote(17, 17, 17);
        assert!(quote.score() > u128::from(u64::MAX));
        assert_eq!(policy.factor(17, 17, 17), u64::MAX);
    }
}
