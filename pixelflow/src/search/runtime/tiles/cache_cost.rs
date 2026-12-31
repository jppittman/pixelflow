//! One tunable linear model for evaluation, storage and call boundaries.
//!
//! Each observation is a row of unweighted measurements. The coefficient
//! rows have exactly the same schema. Dot products predict relative work,
//! so a fit can be rescaled to nonnegative fixed-point weights. Syntax,
//! domain, proof and capture equality are checked outside this module.

use crate::ir::{OpKind, Variance};

use crate::search::decision::features;
use crate::search::egraph::decision::{Evaluator, SearchModel, Site};

features! {
    /// Work removed when the last reader disappears, over the horizon.
    removed,
    /// Consumer work remaining after the cuts, before any new reads.
    residual,
    /// Once-only producer work that moved out of the consumer.
    producer,
    /// Producer work also required elsewhere, including other producers.
    duplicated,
    /// Addressing and interpolation introduced by filtered reads.
    read,
    /// Exact reads with X-only input on the consumer traversal.
    x_reads,
    /// Exact reads with Y-only input on the consumer traversal.
    y_reads,
    /// Exact reads with both input coordinates on the consumer traversal.
    xy_reads,
    /// Cells written by the producer.
    stores,
    /// Bytes reserved for results.
    bytes,
    /// Captured bytes requiring full equality checks for reuse.
    compare_bytes,
    /// Distinct new table producers, each with a setup cost.
    planes,
    /// Unit-work estimate of a prospective expansion.
    body_work,
    /// Of body work, the part exposed to reach a nested call.
    parent_work,
    /// Of remaining body work, the part exposed to simplify a named coordinate.
    coordinate_work,
    /// Conversion work exposed at the result of an ordinary word producer.
    result_conversion,
    /// Number of sites offered to the inliner.
    calls,
    /// Sites with at least one literal argument.
    literals,
    /// Uses of an axis factor with an identical projection at another call.
    shared_factors,
    /// Independent residual programs submitted for compilation.
    programs,
    /// Reachable operations after substituting the actual coordinates.
    linked_nodes,
    /// Linked operations times further uses of this program.
    repeated_nodes,
    /// External producer setup, amortized across the proposed reuse horizon.
    setup,
}

struct Plane {
    stores: u128,
    compare_bytes: u128,
}

impl Inputs {
    /// Split stores out of a tabulation to avoid charging them twice.
    ///
    /// # Panics
    /// The tabulation must include one store for every sample.
    #[must_use]
    pub fn plane(work: u128, stores: u128) -> Self {
        Self {
            producer: work.checked_sub(stores).expect("tabulation omitted stores"),
            stores,
            bytes: stores
                .checked_mul(size_of::<f32>() as u128)
                .expect("plane byte count exceeds u128"),
            planes: 1,
            ..Self::default()
        }
    }

    pub(crate) fn add_reads(&mut self, axes: Variance, visits: u128) {
        let column = match axes {
            Variance::X => &mut self.x_reads,
            Variance::Y => &mut self.y_reads,
            Variance::COORDS => &mut self.xy_reads,
            _ => panic!("exact plane must vary over X, Y or both"),
        };
        *column = column.checked_add(visits).expect("read count exceeds u128");
    }
}

/// Coefficient rows grouped by the alternatives compared at each decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecisionMatrix {
    /// Evaluate the original consumer.
    pub direct: Weights,
    /// Construct and read an intermediate.
    pub materialize: Weights,
    /// Validate and reuse an existing intermediate.
    pub reuse: Weights,
    /// Offer an expansion for equality search.
    pub open: Weights,
    /// Keep this callee opaque during search.
    pub hold: Weights,
    /// Restore unaffected names in the residual.
    pub restore: Weights,
    /// Submit the existing linked residual.
    pub linked: Weights,
}

/// The same matrix prices expression and cache choices.
pub use DecisionMatrix as CacheModel;

impl DecisionMatrix {
    /// Construct the baseline cache/call decision matrix parameterized by
    /// the target's per-sample gather cost (in cycles).
    ///
    /// Gather margins describe a traversal, while operation costs come from the
    /// platform [`CostModel`](crate::search::egraph::CostModel). Using the same unit
    /// for all alternatives keeps expression extraction and plane caching
    /// aligned.
    #[must_use]
    #[rustfmt::skip]
    pub const fn with_gather_cost(gather: u32) -> Self {
        let read = 10 * gather;
        let call_guard = 2 * gather;
        Self {
            direct:      Weights { residual:1, ..Weights::ZERO },
            materialize: Weights { residual:1, producer:1, duplicated:1, read:1, x_reads:read, y_reads:read, xy_reads:read, stores:1, bytes:1, setup:1, ..Weights::ZERO },
            reuse:       Weights { residual:1, read:1, x_reads:read, y_reads:read, xy_reads:read, compare_bytes:1, ..Weights::ZERO },
            open:        Weights { body_work:1, ..Weights::ZERO },
            hold:        Weights { calls:call_guard, literals:call_guard, parent_work:1, coordinate_work:1, result_conversion:1, ..Weights::ZERO },
            restore:     Weights { linked_nodes:1, ..Weights::ZERO },
            linked:      Weights { programs:2048, repeated_nodes:1, ..Weights::ZERO },
        }
    }

    /// Derive the cache/call decision matrix from a [`CostModel`](crate::search::egraph::CostModel)'s
    /// `Gather` cost so expression extraction and plane caching share one unit.
    ///
    /// # Panics
    /// Panics if the gather cost exceeds `u32::MAX`.
    #[must_use]
    pub fn from_cost_model(costs: &crate::search::egraph::CostModel) -> Self {
        let gather = u32::try_from(costs.cost(OpKind::Gather)).expect("gather cost exceeds u32");
        Self::with_gather_cost(gather)
    }
}

impl Default for DecisionMatrix {
    fn default() -> Self {
        Self::from_cost_model(&crate::search::egraph::CostModel::latency_prior())
    }
}

/// Costs are comparable only among the legal alternatives at one site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Scores {
    /// Cost of ordinary evaluation.
    pub direct: u128,
    /// Cost of constructing and reading a plane.
    pub materialize: u128,
    /// Cost of validating and sharing an existing plane.
    pub reuse: u128,
}

impl DecisionMatrix {
    /// Coefficient rows and stable names for fitting or recording a run.
    #[must_use]
    pub fn rows(&self) -> [(&'static str, Weights); 7] {
        [
            ("direct", self.direct),
            ("materialize", self.materialize),
            ("reuse", self.reuse),
            ("open", self.open),
            ("hold", self.hold),
            ("restore", self.restore),
            ("linked", self.linked),
        ]
    }
    /// Compare ordinary evaluation with a materialization or a reuse.
    /// The direct observation has no producers. Its residual contains
    /// the original work, irrespective of which cuts were considered.
    ///
    /// # Panics
    /// The measured consumer work must fit the accumulator.
    #[must_use]
    pub fn score(&self, inputs: Inputs) -> Scores {
        self.score_with(inputs, &Evaluator::LINEAR)
    }

    pub(crate) fn direct_with(&self, inputs: Inputs, evaluator: &Evaluator) -> u128 {
        evaluator.price(
            Site::Call("direct"),
            COLUMNS,
            inputs.row(),
            self.direct.row(),
        )
    }

    pub(crate) fn materialize_with(&self, inputs: Inputs, evaluator: &Evaluator) -> u128 {
        evaluator.price(
            Site::Call("materialize"),
            COLUMNS,
            inputs.row(),
            self.materialize.row(),
        )
    }

    pub(crate) fn score_with(&self, inputs: Inputs, evaluator: &Evaluator) -> Scores {
        let direct = Inputs {
            residual: inputs
                .residual
                .checked_add(inputs.removed)
                .expect("consumer work exceeds u128"),
            ..Inputs::default()
        };
        Scores {
            direct: self.direct_with(direct, evaluator),
            materialize: self.materialize_with(inputs, evaluator),
            reuse: evaluator.price(Site::Call("reuse"), COLUMNS, inputs.row(), self.reuse.row()),
        }
    }
    /// Compare a compatible resident plane with a new construction. When
    /// identity is free and the nonzero terms strictly dominate, skip the
    /// inventory traversal. Ties always keep a fresh construction.
    ///
    /// # Panics
    /// A nonempty plane includes at least one store per sample.
    #[must_use]
    pub fn prefers_reuse(
        &self,
        stores: u128,
        compare_bytes: u128,
        tabulate: impl FnOnce() -> u128,
    ) -> bool {
        self.prefers_reuse_with(
            Plane {
                stores,
                compare_bytes,
            },
            tabulate,
            &Evaluator::LINEAR,
        )
    }

    fn prefers_reuse_with(
        &self,
        Plane {
            stores,
            compare_bytes,
        }: Plane,
        tabulate: impl FnOnce() -> u128,
        evaluator: &Evaluator,
    ) -> bool {
        assert_ne!(stores, 0, "empty plane");
        let a = self.reuse;
        let b = self.materialize;
        if !evaluator.enabled()
            && compare_bytes == 0
            && a.producer <= b.producer
            && a.stores <= b.stores
            && a.bytes <= b.bytes
            && a.planes <= b.planes
            && (a.stores < b.stores || a.bytes < b.bytes || a.planes < b.planes)
        {
            return true;
        }
        let inputs = Inputs {
            compare_bytes,
            ..Inputs::plane(tabulate(), stores)
        };
        let [build_price, reuse_price] = evaluator.priorities(
            [Site::Call("materialize"), Site::Call("reuse")],
            inputs.row(),
            crate::search::egraph::decision::Columns(COLUMNS, [b.row(), a.row()]),
        );
        reuse_price < build_price
    }

    /// Whether the search can afford this legal expansion.
    #[must_use]
    pub fn opens(&self, inputs: Inputs) -> bool {
        self.opens_with(inputs, &Evaluator::LINEAR)
    }

    pub(crate) fn opens_with(&self, inputs: Inputs, evaluator: &Evaluator) -> bool {
        let [open, hold] = evaluator.priorities(
            [Site::Call("open"), Site::Call("hold")],
            inputs.row(),
            crate::search::egraph::decision::Columns(COLUMNS, [self.open.row(), self.hold.row()]),
        );
        open <= hold
    }
    /// Keep names on a tie to preserve future specialization opportunities.
    #[must_use]
    pub fn restores(&self, inputs: Inputs) -> bool {
        self.restores_with(inputs, &Evaluator::LINEAR)
    }

    pub(crate) fn restores_with(&self, inputs: Inputs, evaluator: &Evaluator) -> bool {
        let [restore, linked] = evaluator.priorities(
            [Site::Call("restore"), Site::Call("linked")],
            inputs.row(),
            crate::search::egraph::decision::Columns(
                COLUMNS,
                [self.restore.row(), self.linked.row()],
            ),
        );
        restore <= linked
    }
}

impl SearchModel {
    /// Price the live arithmetic of a direct storage alternative. Only the
    /// residual column is active, so an unobserved extraction can contract
    /// that one entry without constructing a full row for every node.
    #[inline]
    pub(crate) fn direct_residual_cost(&self, residual: u128) -> u128 {
        if !self.evaluator().enabled() {
            return residual
                .checked_mul(u128::from(self.calls.direct.residual))
                .expect("direct physical price overflow");
        }
        self.calls.direct_with(
            Inputs {
                residual,
                ..Inputs::default()
            },
            self.evaluator(),
        )
    }

    /// Price one legal materialization and emit its unweighted observation.
    ///
    /// # Panics
    /// The cost must fit u128.
    #[must_use]
    pub fn materialization_cost(&self, inputs: Inputs) -> u128 {
        self.calls.materialize_with(inputs, self.evaluator())
    }

    /// Compare a compatible plane with fresh generation. A proof of strict
    /// dominance avoids inventory only for an unobserved linear policy.
    /// Schedulers and observers see both alternatives even with equal captures.
    ///
    /// # Panics
    /// A plane must be nonempty and both prices must fit u128.
    #[must_use]
    pub fn prefers_reuse(
        &self,
        stores: u128,
        compare_bytes: u128,
        tabulate: impl FnOnce() -> u128,
    ) -> bool {
        self.calls.prefers_reuse_with(
            Plane {
                stores,
                compare_bytes,
            },
            tabulate,
            self.evaluator(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_dominance_does_not_hide_a_decision_from_the_scheduler() {
        let model = SearchModel::default().with_scheduler(|rows| {
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].site.row(), "calls.materialize");
            assert_eq!(rows[1].site.row(), "calls.reuse");
            assert!(rows[1].score < rows[0].score);
            vec![0, 1]
        });
        assert!(!model.prefers_reuse(64, 0, || 101));
    }

    #[test]
    fn skipping_the_inventory_agrees_with_the_full_plane_comparison() {
        let mut model = DecisionMatrix::default();
        assert!(model.prefers_reuse(64, 0, || panic!("strictly dominated build")));
        model.reuse = model.materialize;
        assert!(!model.prefers_reuse(64, 0, || 65), "ties rebuild");
        model.reuse.producer = 0;
        assert!(
            !model.prefers_reuse(64, 0, || 64),
            "zero producer work ties"
        );
        assert!(model.prefers_reuse(64, 0, || 65));
        for compare_bytes in [0, 4, 64] {
            for material in [0, 1, 10] {
                for reuse in [0, 1, 10] {
                    model.materialize.stores = material;
                    model.reuse.stores = reuse;
                    model.reuse.compare_bytes = 2;
                    let scores = model.score(Inputs {
                        compare_bytes,
                        ..Inputs::plane(101, 64)
                    });
                    assert_eq!(
                        model.prefers_reuse(64, compare_bytes, || 101),
                        scores.reuse < scores.materialize
                    );
                }
            }
        }
    }

    #[test]
    fn exported_matrix_reproduces_every_score() {
        let matrix = DecisionMatrix::default();
        let observations = Inputs {
            removed: 330,
            residual: 20,
            producer: 4,
            duplicated: 3,
            stores: 2,
            bytes: 8,
            compare_bytes: 2,
            x_reads: 2,
            ..Inputs::default()
        };
        let costs = matrix.score(observations);
        assert_eq!(costs.direct, 350);
        let gather = crate::search::egraph::CostModel::latency_prior().cost(OpKind::Gather) as u128;
        let lookup = 2 * 10 * gather;
        assert_eq!(costs.materialize, 20 + 4 + 3 + 2 + 8 + lookup);
        assert_eq!(costs.reuse, 20 + 2 + lookup);
        for (_, weights) in matrix.rows() {
            let product = observations
                .row()
                .into_iter()
                .zip(weights.row())
                .map(|(x, w)| x * u128::from(w))
                .sum::<u128>();
            assert_eq!(product, weights.dot(observations));
        }
        for (i, name) in COLUMNS.iter().enumerate() {
            assert!(!COLUMNS[..i].contains(name));
        }
    }

    #[test]
    fn matrix_derives_gather_weights_from_cost_model() {
        let mut custom_costs = crate::search::egraph::CostModel::latency_prior();
        custom_costs.set_cost(OpKind::Gather, 18);
        let matrix = DecisionMatrix::from_cost_model(&custom_costs);
        assert_eq!(matrix, DecisionMatrix::with_gather_cost(18));
        assert_eq!(matrix.materialize.x_reads, 180);
        assert_eq!(matrix.reuse.xy_reads, 180);
        assert_eq!(matrix.hold.calls, 36);
        assert_eq!(matrix.hold.literals, 36);

        let search = SearchModel::from_cost_model(custom_costs);
        assert_eq!(search.calls, matrix);
        assert_eq!(search.costs.cost(OpKind::Gather), 18);
    }

    #[test]
    #[should_panic(expected = "decision score exceeds u128")]
    fn overflowing_observations_are_rejected() {
        let weights = Weights {
            bytes: 2,
            ..Weights::ZERO
        };
        let _price = weights.dot(Inputs {
            bytes: u128::MAX,
            ..Inputs::default()
        });
    }
}
