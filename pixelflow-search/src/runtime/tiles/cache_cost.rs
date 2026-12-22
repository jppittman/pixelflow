//! One tunable linear model for evaluation, storage and call boundaries.
//!
//! Each observation is a row of unweighted measurements. The coefficient
//! rows have exactly the same schema. Dot products predict relative work,
//! so a fit can be rescaled to nonnegative fixed-point weights. Syntax,
//! domain, proof and capture equality are checked outside this module.

use pixelflow_ir::{OpKind, Variance};

macro_rules! features {
    ($(#[$doc:meta] $name:ident,)+) => {
        /// Stable export order for observation and coefficient rows.
        pub const COLUMNS: &[&str] = &[$(stringify!($name)),+];

        /// Measurements and weights share column names and order.
        #[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
        pub struct Features<T> { $(#[$doc] pub $name:T,)+ }
        impl<T> Features<T> {
            /// One row for a design matrix or coefficient table.
            #[must_use]
            pub fn row(self)->[T; COLUMNS.len()] { [$(self.$name),+] }
        }
        const ZERO:Weights=Weights { $($name:0,)+ };
    };
}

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
}

/// Observations before weighting.
pub type Inputs = Features<u128>;
/// Nonnegative fixed-point coefficients. All rows use the same scale.
pub type Weights = Features<u32>;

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

    pub(super) fn add_reads(&mut self, axes: Variance, visits: u128) {
        let column = match axes {
            Variance::X => &mut self.x_reads,
            Variance::Y => &mut self.y_reads,
            Variance::COORDS => &mut self.xy_reads,
            _ => panic!("exact plane must vary over X, Y or both"),
        };
        *column = column.checked_add(visits).expect("read count exceeds u128");
    }
}

impl Weights {
    /// Multiply one observation by one row of coefficients.
    ///
    /// # Panics
    /// An unrepresentable cost is a model error.
    #[must_use]
    pub fn dot(self, inputs: Inputs) -> u128 {
        inputs
            .row()
            .into_iter()
            .zip(self.row())
            .try_fold(0_u128, |sum, (x, w)| {
                sum.checked_add(x.checked_mul(u128::from(w))?)
            })
            .expect("decision score exceeds u128")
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

const GATHER: u32 = OpKind::Gather.default_cost() as u32;

// Initial priors, not fitted values. Gather margins describe a traversal,
// operation costs come from the existing latency model. Use the same unit
// for all alternatives, including the per-program setup estimate.
#[rustfmt::skip]
const DEFAULT: DecisionMatrix = DecisionMatrix {
    direct:      Weights { residual:1, ..ZERO },
    materialize: Weights { residual:1, producer:1, duplicated:1, read:1, x_reads:10*GATHER, y_reads:10*GATHER, xy_reads:10*GATHER, stores:1, bytes:1, ..ZERO },
    reuse:       Weights { residual:1, read:1, x_reads:10*GATHER, y_reads:10*GATHER, xy_reads:10*GATHER, compare_bytes:1, ..ZERO },
    open:        Weights { body_work:1, ..ZERO },
    hold:        Weights { calls:2*GATHER, literals:2*GATHER, ..ZERO },
    restore:     Weights { linked_nodes:1, ..ZERO },
    linked:      Weights { programs:2048, repeated_nodes:1, ..ZERO },
};

impl Default for DecisionMatrix {
    fn default() -> Self {
        DEFAULT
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
        let direct = Inputs {
            residual: inputs
                .residual
                .checked_add(inputs.removed)
                .expect("consumer work exceeds u128"),
            ..Inputs::default()
        };
        Scores {
            direct: self.direct.dot(direct),
            materialize: self.materialize.dot(inputs),
            reuse: self.reuse.dot(inputs),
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
        assert_ne!(stores, 0, "empty plane");
        let a = self.reuse;
        let b = self.materialize;
        if compare_bytes == 0
            && a.producer <= b.producer
            && a.stores <= b.stores
            && a.bytes <= b.bytes
            && a.planes <= b.planes
            && (a.stores < b.stores || a.bytes < b.bytes || a.planes < b.planes)
        {
            return true;
        }
        let score = self.score(Inputs {
            compare_bytes,
            ..Inputs::plane(tabulate(), stores)
        });
        score.reuse < score.materialize
    }

    /// Whether the search can afford this legal expansion.
    #[must_use]
    pub fn opens(&self, inputs: Inputs) -> bool {
        self.open.dot(inputs) <= self.hold.dot(inputs)
    }
    /// Keep names on a tie to preserve future specialization opportunities.
    #[must_use]
    pub fn restores(&self, inputs: Inputs) -> bool {
        self.restore.dot(inputs) <= self.linked.dot(inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let lookup = 2 * 10 * OpKind::Gather.default_cost() as u128;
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
    #[should_panic(expected = "decision score exceeds u128")]
    fn overflowing_observations_are_rejected() {
        let weights = Weights { bytes: 2, ..ZERO };
        let _price = weights.dot(Inputs {
            bytes: u128::MAX,
            ..Inputs::default()
        });
    }
}
