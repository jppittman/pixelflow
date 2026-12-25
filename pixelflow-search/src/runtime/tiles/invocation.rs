//! Cost of one opaque invocation. The competing inline arm is the ordinary
//! DAG in the same e-class. Its operands are priced in their own scopes,
//! so charging it a second copy of the operation inventory would be wrong.
use super::work::Frequencies;
use crate::decision::features;
use crate::egraph::{
    CostFunction, CostModel,
    decision::{SearchModel, Site},
};
use pixelflow_ir::{
    Kernel, Variance,
    operations::{OperationMatrix, OperationSummary, ROWS},
};

features! {
    /// Callee-local work for one batch, at the current op prices.
    body,
    /// Static branch and return instructions.
    branches,
    /// Pointer and pitch argument moves.
    moves,
    /// Allocating and releasing the argument area.
    stack,
    /// Input loads and retrieving the result.
    loads,
    /// Passing coordinates and writing the result.
    stores,
    /// One call. Its coefficient estimates register saves and reloads.
    calls,
}

/// Static interface facts supplied by the backend, independent of tuning.
/// The caller and callee access the indicated coordinates in vector units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Protocol {
    /// Counts for a call with no coordinate reads.
    pub fixed: Inputs,
    /// Additional input loads per used coordinate.
    pub coordinate_loads: u32,
}

impl Protocol {
    fn inputs(self, scope: Variance, body: u128) -> Inputs {
        let mut inputs = self.fixed;
        let args = scope.project_coordinates([1u128, 1], 0);
        inputs.loads += u128::from(self.coordinate_loads) * (args[0] + args[1]);
        inputs.body = body;
        inputs
    }
}

/// A closed definition specialized to its argument map. Operation counts
/// are kept separate from both price and spatial visit frequency.
pub struct Profile {
    /// Unweighted counts in constant, X, Y and XY rows.
    pub operations: OperationMatrix,
    scope: Variance,
}

impl Profile {
    /// Reuse the immutable kernel's structural inventory.
    #[must_use]
    pub fn of(k: &Kernel, costs: &CostModel) -> Self {
        Self {
            operations: super::operation_matrix(k, costs),
            scope: k.root().variance(),
        }
    }

    pub(super) fn at(
        a: &pixelflow_ir::ExprArena,
        id: pixelflow_ir::ExprId,

        costs: &CostModel,
    ) -> Self {
        Self {
            operations: OperationSummary::from_linked(a, id).matrix(|h| costs.trips(h)),
            scope: a.at(id).variance(),
        }
    }

    /// One call executes its entire closed body even when a sibling computes
    /// an equal subexpression. The extractor applies the result's frequency.
    #[must_use]
    pub fn inputs(&self, abi: Protocol, costs: &CostModel) -> Inputs {
        let unit = Frequencies([1; ROWS.len()]).price(&self.operations, costs);
        abi.inputs(self.scope, unit)
    }

    /// Exact GF(2) bit vector, low bit first. Each counter occupies two
    /// consecutive u64 words. The order is dependency row, then opcode,
    /// then the invocation columns. No hashing, clipping or floating point.
    #[must_use]
    pub fn packed(&self, inputs: Inputs) -> Vec<u64> {
        ROWS.into_iter()
            .flat_map(|axis| self.operations.row(axis).iter().map(|(_, n)| *n))
            .chain(inputs.row())
            .flat_map(|n| [n as u64, (n >> 64) as u64])
            .collect()
    }

    pub(in crate::runtime) fn price(&self, abi: Protocol, model: &SearchModel) -> usize {
        let inputs = self.inputs(abi, &model.costs);
        let score = model.evaluator().price(
            Site::Call("invoke"),
            COLUMNS,
            inputs.row(),
            model.boundary.invoke.row(),
        );
        usize::try_from(score.min(usize::MAX as u128)).expect("bounded invocation price")
    }
}

impl Weights {
    /// Initial instruction prices. Five save and five restore instructions
    /// were observed on the captured reduction ABI probe. This per-call
    /// prior is a registered coefficient, replaceable without saturation.
    #[must_use]
    pub const fn baseline() -> Self {
        Self {
            body: 1,
            branches: 1,
            moves: 1,
            stack: 1,
            loads: 1,
            stores: 1,
            calls: 10,
        }
    }
}

/// Competing ways to represent a family with the same closed structure.
pub mod family {
    crate::decision::features! {
        /// Total duplicated body nodes over all bindings.
        expanded,
        /// Body nodes with one definition per canonical structure.
        unique,
        /// Rebinding work at the sites.
        sites,
        /// Sites preferred by the initial expansion policy.
        preferred,
    }
}

impl SearchModel {
    pub(super) fn share_definitions(&self, inputs: family::Inputs) -> bool {
        let price = |name, weights: family::Weights| {
            self.evaluator().price(
                Site::Call(name),
                family::COLUMNS,
                inputs.row(),
                weights.row(),
            )
        };
        let shared = price("template", self.boundary.template);
        let separate = price("separate", self.boundary.separate);
        shared < separate
    }
}

/// Invocation row of the shared policy. The expansion uses the existing
/// extractor rows for its reached operations and operand interactions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// One closed call.
    pub invoke: Weights,
    /// Represent the bindings by a shared definition.
    pub template: family::Weights,
    /// Admit their full independent bodies.
    pub separate: family::Weights,
}
impl Default for Matrix {
    fn default() -> Self {
        Self {
            invoke: Weights::baseline(),
            template: family::Weights {
                unique: 1,
                sites: 1,
                ..family::Weights::ZERO
            },
            separate: family::Weights {
                expanded: 1,
                ..family::Weights::ZERO
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_counters_feed_integer_prices_and_boolean_bits() {
        let model = SearchModel::production();
        let f = Kernel::x().sin();
        let inventory = Profile::of(&f, &model.costs);
        let abi = Protocol {
            fixed: Inputs {
                calls: 1,
                loads: 1,
                ..Default::default()
            },
            coordinate_loads: 1,
        };
        let inputs = inventory.inputs(abi, &model.costs);
        assert_eq!(inputs.loads, 2);
        let bits = inventory.packed(inputs);
        let values: Vec<u128> = bits
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| w[0] as u128 | ((w[1] as u128) << 64))
            .collect();
        let split = values.len() - COLUMNS.len();
        assert_eq!(split, ROWS.len() * pixelflow_ir::OpKind::all().count());
        assert_eq!(&values[split..], &inputs.row());
        assert_eq!(values[..split].iter().sum::<u128>(), 2);
        assert_eq!(
            inventory.price(abi, model) as u128,
            model.boundary.invoke.dot(inputs)
        );
        let wide = Inputs {
            body: 1 << 127,
            ..inputs
        };
        assert_eq!(inventory.packed(wide)[2 * split + 1], 1 << 63);
        let ones = model
            .reweighted(
                COLUMNS
                    .iter()
                    .map(|&column| (("boundary.invoke", column), 1)),
            )
            .expect("registered invocation columns");
        assert!(ones.boundary.invoke.row().iter().all(|&n| n == 1));
    }
}
