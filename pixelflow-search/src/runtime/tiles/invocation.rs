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
    Kernel, KernelKey, Variance,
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

/// Semantic and cost contract for a linked kernel reference.
///
/// Enables O(1) variance pullback, e-graph extraction pricing, and inlineability
/// gating without walking the referent's IR body (and without depending on
/// `pixelflow-codegen`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefContract {
    /// Free coordinate dependencies of the callee's output.
    pub variance: Variance,
    /// Per-axis cofactor masks (`[X_cofactor, Y_cofactor]`): which coordinates
    /// the callee actually reads when warped.
    pub cofactors: [Variance; 2],
    /// Unweighted operation counts in constant, X, Y, and XY rows.
    pub operations: OperationMatrix,
    /// Fixed per-call overhead (in abstract cost units) carried by the ABI contract.
    pub call_overhead: u32,
    /// Whether an IR body is available for static inlining (`false` for opaque `.o`/`.so` units).
    pub inlineable: bool,
}

impl RefContract {
    /// Pull back this contract's output dependencies through a coordinate warp `[cx, cy]`.
    #[must_use]
    pub const fn pullback_variance(&self, warp: [Variance; 2]) -> Variance {
        let mut pulled = self.variance.without(Variance::COORDS);
        if !self.cofactors[0].is_const() {
            pulled = pulled.union(warp[0]);
        }
        if !self.cofactors[1].is_const() {
            pulled = pulled.union(warp[1]);
        }
        pulled
    }

    /// Build a pulled-back [`Profile`] directly from `self.operations` without
    /// walking any IR body.
    #[must_use]
    pub fn profile(&self, actual: [Variance; 2]) -> Profile {
        Profile {
            operations: self.operations.pullback(actual),
            scope: self.pullback_variance(actual),
        }
    }

    /// Price one evaluation of this contracted reference under `costs` plus
    /// `self.call_overhead`.
    #[must_use]
    pub fn unit_price(&self, costs: &CostModel) -> usize {
        let body = Frequencies([1; ROWS.len()]).price(&self.operations, costs);
        let total = body.saturating_add(u128::from(self.call_overhead));
        usize::try_from(total.min(usize::MAX as u128)).expect("bounded contract price")
    }
}

/// Seam providing linked-unit semantic contracts and target call protocols to
/// `pixelflow-search` without introducing a dependency on `pixelflow-codegen`.
pub trait LinkOracle: Send + Sync {
    /// Return the semantic/cost contract for a linked kernel reference, if known.
    fn contract(&self, key: KernelKey) -> Option<RefContract>;

    /// Return the native call [`Protocol`] for a linked kernel reference, if any.
    fn protocol(&self, key: KernelKey) -> Option<Protocol>;
}

/// Trivial [`LinkOracle`] that knows no external contracts or call protocols.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoLinkOracle;

impl LinkOracle for NoLinkOracle {
    fn contract(&self, _key: KernelKey) -> Option<RefContract> {
        None
    }

    fn protocol(&self, _key: KernelKey) -> Option<Protocol> {
        None
    }
}

impl<T: LinkOracle + ?Sized> LinkOracle for &T {
    fn contract(&self, key: KernelKey) -> Option<RefContract> {
        (**self).contract(key)
    }

    fn protocol(&self, key: KernelKey) -> Option<Protocol> {
        (**self).protocol(key)
    }
}

impl<T: LinkOracle> LinkOracle for Option<T> {
    fn contract(&self, key: KernelKey) -> Option<RefContract> {
        self.as_ref().and_then(|oracle| oracle.contract(key))
    }

    fn protocol(&self, key: KernelKey) -> Option<Protocol> {
        self.as_ref().and_then(|oracle| oracle.protocol(key))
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
    /// Construct a [`Profile`] directly from an [`OperationMatrix`] and output [`Variance`].
    #[must_use]
    pub const fn from_parts(operations: OperationMatrix, scope: Variance) -> Self {
        Self { operations, scope }
    }

    /// Output dependency scope of this profile.
    #[must_use]
    pub const fn scope(&self) -> Variance {
        self.scope
    }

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

    pub(in crate::runtime) fn price_with_overhead(
        &self,
        abi: Protocol,
        call_overhead: u32,
        model: &SearchModel,
    ) -> usize {
        self.price(abi, model)
            .saturating_add(call_overhead as usize)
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

    #[test]
    fn ref_contract_pullback_and_unit_price_avoid_body_walks() {
        let costs = CostModel::latency_prior();
        let mut ops = OperationMatrix::default();
        ops.record(Variance::X, pixelflow_ir::OpKind::Sin, 2)
            .unwrap();
        ops.record(Variance::CONST, pixelflow_ir::OpKind::Add, 1)
            .unwrap();
        let contract = RefContract {
            variance: Variance::X,
            cofactors: [Variance::X, Variance::CONST],
            operations: ops,
            call_overhead: 17,
            inlineable: false,
        };
        assert_eq!(
            contract.pullback_variance([Variance::Y, Variance::COORDS]),
            Variance::Y
        );
        let profile = contract.profile([Variance::Y, Variance::CONST]);
        assert_eq!(profile.scope(), Variance::Y);
        assert_eq!(
            profile.operations.row(Variance::Y)[pixelflow_ir::OpKind::Sin],
            2
        );
        let expected_unit =
            2 * costs.cost(pixelflow_ir::OpKind::Sin) + costs.cost(pixelflow_ir::OpKind::Add) + 17;
        assert_eq!(contract.unit_price(&costs), expected_unit);

        let key = Kernel::x().term().key();
        assert!(NoLinkOracle.contract(key).is_none());
        assert!(NoLinkOracle.protocol(key).is_none());
        let none_oracle: Option<&dyn LinkOracle> = None;
        assert!(none_oracle.contract(key).is_none());
        assert!(none_oracle.protocol(key).is_none());
    }
}
