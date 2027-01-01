//! Cost of one opaque invocation. The competing inline arm is the ordinary
//! DAG in the same e-class. Its operands are priced in their own scopes,
//! so charging it a second copy of the operation inventory would be wrong.
use super::work::Frequencies;
use crate::ir::{
    Kernel, KernelKey, LatticeShape, Variance,
    kind::OpMap,
    operations::{OperationMatrix, OperationSummary, ROWS},
};
use crate::search::decision::features;
use crate::search::egraph::{
    CostFunction, CostModel,
    decision::{SearchModel, Site},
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

    pub(in crate::search::runtime) fn price_body(
        self,
        scope: Variance,
        body: u128,
        model: &SearchModel,
    ) -> u64 {
        let inputs = self.inputs(scope, body);
        let score = model.evaluator().price(
            Site::Call("invoke"),
            COLUMNS,
            inputs.row(),
            model.boundary.invoke.row(),
        );
        u64::try_from(score).unwrap_or(u64::MAX)
    }
}

/// One hoisted spatial cut on a [`RefContract`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefCut {
    /// Strict spatial bound set (`CONST`, `X`, or `Y`).
    pub bound_set: Variance,
    /// Number of scalar wire fields crossing this cut's seam (`>= 1`).
    pub wire_width: u64,
    /// Operations lifted into this cut.
    pub ops: OpMap<u128>,
}

/// Spatial factorization carried on a [`RefContract`] for O(1) hoisted call pricing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RefFactorization {
    /// Canonical cuts in `CONST < X < Y` order.
    pub cuts: Vec<RefCut>,
}

impl RefFactorization {
    /// Empty factorization (zero hoisted cuts; all work lives in the residual).
    #[must_use]
    pub const fn empty() -> Self {
        Self { cuts: Vec::new() }
    }

    /// True when no hoistable cuts are exposed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    /// Look up the cut for a specific strict spatial `bound_set`.
    #[must_use]
    pub fn cut(&self, bound_set: Variance) -> Option<&RefCut> {
        self.cuts.iter().find(|c| c.bound_set == bound_set)
    }

    /// Pull back all cuts through a coordinate warp `actual` into a call whose
    /// output scope is `scope`.
    ///
    /// Each cut `c` maps to `b' = c.bound_set.pullback(actual)`. Cuts whose
    /// `b'` remains a strict spatial subset of `scope` (`CONST`, `X`, or `Y`,
    /// strictly narrower than `scope`) are retained and merged by `b'` in
    /// canonical `CONST < X < Y` order. All others collapse into the residual.
    #[must_use]
    pub fn pullback(&self, actual: [Variance; 2], scope: Variance) -> Self {
        if self.cuts.is_empty() {
            return Self::empty();
        }
        const STRICT_BOUNDS: [Variance; 3] = [Variance::CONST, Variance::X, Variance::Y];
        let mut merged: [Option<RefCut>; 3] = [None, None, None];
        for cut in &self.cuts {
            let pulled = cut.bound_set.pullback(actual);
            if pulled.depends_on_binder()
                || !pulled.without(Variance::COORDS).is_const()
                || pulled == Variance::COORDS
                || pulled == scope
                || !pulled.without(scope).is_const()
            {
                continue;
            }
            let slot = match pulled {
                Variance::CONST => 0,
                Variance::X => 1,
                Variance::Y => 2,
                _ => continue,
            };
            match &mut merged[slot] {
                Some(existing) => {
                    existing.wire_width = existing.wire_width.saturating_add(cut.wire_width);
                    for (op, &count) in cut.ops.iter() {
                        if count != 0 {
                            existing.ops[op] = existing.ops[op].saturating_add(count);
                        }
                    }
                }
                slot_entry @ None => {
                    *slot_entry = Some(RefCut {
                        bound_set: pulled,
                        wire_width: cut.wire_width,
                        ops: cut.ops,
                    });
                }
            }
        }
        let mut cuts = Vec::with_capacity(3);
        for (i, entry) in merged.into_iter().enumerate() {
            if let Some(cut) = entry {
                debug_assert_eq!(cut.bound_set, STRICT_BOUNDS[i]);
                cuts.push(cut);
            }
        }
        Self { cuts }
    }
}

/// Spatial visit count of a bound set on `shape`:
/// `CONST -> 1`, `X -> W`, `Y -> H`, `COORDS` (or binder) `-> W * H`.
#[must_use]
const fn spatial_evals(shape: LatticeShape, bound: Variance) -> u64 {
    if bound.depends_on_binder() {
        return shape.evals(bound);
    }
    let [w, h] = shape.extent();
    match (bound.depends_on(0), bound.depends_on(1)) {
        (false, false) => 1,
        (true, false) => w as u64,
        (false, true) => h as u64,
        (true, true) => (w as u64) * (h as u64),
    }
}

/// Weighted operation cost of an [`OpMap`] under `costs`.
#[must_use]
fn weighted_ops(ops: &OpMap<u128>, costs: &CostModel) -> u128 {
    ops.iter().fold(0u128, |acc, (op, &count)| {
        acc.saturating_add(count.saturating_mul(costs.cost(op) as u128))
    })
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
    /// Canonical spatial factorization cuts for O(1) hoisted call pricing.
    pub factorization: RefFactorization,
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

    /// Price calling this contracted reference at coordinate warp `actual` over
    /// `shape`, charging surviving pulled-back cuts at their bound set's spatial
    /// visit count plus wire-transfer cost, and all residual/unfactored ops at
    /// the call's output scope visit count.
    ///
    /// When `self.factorization` is empty (an unfactored opaque unit), every
    /// operation in `self.operations` is charged at `spatial_evals(shape, scope)`.
    #[must_use]
    pub fn factored_work(
        &self,
        actual: [Variance; 2],
        shape: LatticeShape,
        costs: &CostModel,
    ) -> u128 {
        let scope = self.pullback_variance(actual);
        let pulled = self.factorization.pullback(actual, scope);

        let mut residual_ops = OpMap::<u128>::default();
        for axis in ROWS {
            for (op, &count) in self.operations.row(axis).iter() {
                if count != 0 {
                    residual_ops[op] = residual_ops[op].saturating_add(count);
                }
            }
        }
        for cut in &pulled.cuts {
            for (op, &count) in cut.ops.iter() {
                if count != 0 {
                    residual_ops[op] = residual_ops[op].saturating_sub(count);
                }
            }
        }

        let scope_evals = u128::from(spatial_evals(shape, scope));
        let mut total = scope_evals.saturating_mul(weighted_ops(&residual_ops, costs));
        for cut in &pulled.cuts {
            let cut_evals = u128::from(spatial_evals(shape, cut.bound_set));
            let cut_work = cut_evals.saturating_mul(weighted_ops(&cut.ops, costs));
            let wire_transfer =
                u128::from(cut.wire_width).saturating_mul(cut_evals.saturating_add(scope_evals));
            total = total.saturating_add(cut_work).saturating_add(wire_transfer);
        }
        total
    }

    /// Price one evaluation of this contracted reference under `costs` plus
    /// `self.call_overhead`.
    #[must_use]
    pub fn unit_price(&self, costs: &CostModel) -> u64 {
        let body = Frequencies([1; ROWS.len()]).price(&self.operations, costs);
        let total = body.saturating_add(u128::from(self.call_overhead));
        u64::try_from(total).unwrap_or(u64::MAX)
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

    pub(super) fn at(a: &crate::ir::ExprArena, id: crate::ir::ExprId, costs: &CostModel) -> Self {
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

    pub(in crate::search::runtime) fn price(&self, abi: Protocol, model: &SearchModel) -> u64 {
        let inputs = self.inputs(abi, &model.costs);
        let score = model.evaluator().price(
            Site::Call("invoke"),
            COLUMNS,
            inputs.row(),
            model.boundary.invoke.row(),
        );
        u64::try_from(score).unwrap_or(u64::MAX)
    }

    pub(in crate::search::runtime) fn price_with_overhead(
        &self,
        abi: Protocol,
        call_overhead: u32,
        model: &SearchModel,
    ) -> u64 {
        self.price(abi, model)
            .saturating_add(u64::from(call_overhead))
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
    crate::search::decision::features! {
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
        assert_eq!(split, ROWS.len() * crate::ir::OpKind::all().count());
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
        ops.record(Variance::X, crate::ir::OpKind::Sin, 2).unwrap();
        ops.record(Variance::CONST, crate::ir::OpKind::Add, 1)
            .unwrap();
        let contract = RefContract {
            variance: Variance::X,
            cofactors: [Variance::X, Variance::CONST],
            operations: ops,
            call_overhead: 17,
            inlineable: false,
            factorization: RefFactorization::default(),
        };
        assert_eq!(
            contract.pullback_variance([Variance::Y, Variance::COORDS]),
            Variance::Y
        );
        let profile = contract.profile([Variance::Y, Variance::CONST]);
        assert_eq!(profile.scope(), Variance::Y);
        assert_eq!(
            profile.operations.row(Variance::Y)[crate::ir::OpKind::Sin],
            2
        );
        let expected_unit = (2 * costs.cost(crate::ir::OpKind::Sin)
            + costs.cost(crate::ir::OpKind::Add)
            + 17) as u64;
        assert_eq!(contract.unit_price(&costs), expected_unit);

        let key = Kernel::x().term().key();
        assert!(NoLinkOracle.contract(key).is_none());
        assert!(NoLinkOracle.protocol(key).is_none());
        let none_oracle: Option<&dyn LinkOracle> = None;
        assert!(none_oracle.contract(key).is_none());
        assert!(none_oracle.protocol(key).is_none());
    }

    fn op_map(entries: &[(crate::ir::OpKind, u128)]) -> OpMap<u128> {
        let mut map = OpMap::default();
        for &(op, count) in entries {
            map[op] = count;
        }
        map
    }

    #[test]
    fn ref_factorization_pullback_satisfies_functoriality_and_collapse_laws() {
        use crate::ir::OpKind;

        let fact = RefFactorization {
            cuts: vec![
                RefCut {
                    bound_set: Variance::CONST,
                    wire_width: 1,
                    ops: op_map(&[(OpKind::Exp, 1)]),
                },
                RefCut {
                    bound_set: Variance::X,
                    wire_width: 2,
                    ops: op_map(&[(OpKind::Sin, 3)]),
                },
                RefCut {
                    bound_set: Variance::Y,
                    wire_width: 1,
                    ops: op_map(&[(OpKind::Cos, 2)]),
                },
            ],
        };

        // Identity warp preserves all cuts in canonical CONST < X < Y order.
        let id = fact.pullback([Variance::X, Variance::Y], Variance::COORDS);
        assert_eq!(id, fact);

        // Transpose warp swaps X <-> Y and is an involution.
        let swapped = fact.pullback([Variance::Y, Variance::X], Variance::COORDS);
        assert_eq!(
            swapped.cuts.iter().map(|c| c.bound_set).collect::<Vec<_>>(),
            vec![Variance::CONST, Variance::X, Variance::Y]
        );
        assert_eq!(swapped.cut(Variance::X).unwrap().ops[OpKind::Cos], 2);
        assert_eq!(swapped.cut(Variance::Y).unwrap().ops[OpKind::Sin], 3);
        assert_eq!(swapped.cut(Variance::Y).unwrap().wire_width, 2);
        assert_eq!(
            swapped.pullback([Variance::Y, Variance::X], Variance::COORDS),
            fact
        );

        // Constant-X projection merges X into CONST when scope is Y, and drops Y (== scope).
        let proj = fact.pullback([Variance::CONST, Variance::Y], Variance::Y);
        assert_eq!(proj.cuts.len(), 1);
        let const_cut = proj.cut(Variance::CONST).expect("merged CONST cut");
        assert_eq!(const_cut.wire_width, 3);
        assert_eq!(const_cut.ops[OpKind::Exp], 1);
        assert_eq!(const_cut.ops[OpKind::Sin], 3);

        // Coupled warp [COORDS, Y] collapses the X cut into residual while CONST and Y survive.
        let coupled = fact.pullback([Variance::COORDS, Variance::Y], Variance::COORDS);
        assert_eq!(
            coupled.cuts.iter().map(|c| c.bound_set).collect::<Vec<_>>(),
            vec![Variance::CONST, Variance::Y]
        );

        // Constant output scope has no strict spatial subsets: every cut collapses.
        let const_scope = fact.pullback([Variance::CONST, Variance::CONST], Variance::CONST);
        assert!(const_scope.is_empty());
    }

    #[test]
    fn ref_contract_factored_work_perturbation_tests() {
        use crate::ir::OpKind;

        let costs = CostModel::latency_prior();
        let sin_cost = costs.cost(OpKind::Sin) as u128;
        let add_cost = costs.cost(OpKind::Add) as u128;
        assert!(sin_cost > 1, "Sin must have nontrivial cost");

        let shape = LatticeShape::new([64, 16]);
        let (w, h, wh) = (64u128, 16u128, 64u128 * 16u128);

        let mut ops = OperationMatrix::default();
        ops.record(Variance::X, OpKind::Sin, 4).unwrap();
        ops.record(Variance::COORDS, OpKind::Add, 1).unwrap();

        let base_cut = RefCut {
            bound_set: Variance::X,
            wire_width: 1,
            ops: op_map(&[(OpKind::Sin, 4)]),
        };
        let factored = RefContract {
            variance: Variance::COORDS,
            cofactors: [Variance::X, Variance::Y],
            operations: ops.clone(),
            call_overhead: 0,
            inlineable: false,
            factorization: RefFactorization {
                cuts: vec![base_cut.clone()],
            },
        };
        let unfactored = RefContract {
            factorization: RefFactorization::empty(),
            ..factored.clone()
        };

        // Exact Law L6 check for factored vs unfactored on multi-row lattice.
        let work_factored = factored.factored_work([Variance::X, Variance::Y], shape, &costs);
        let expected_factored = wh * add_cost + w * (4 * sin_cost) + (w + wh);
        assert_eq!(work_factored, expected_factored);

        let work_unfactored = unfactored.factored_work([Variance::X, Variance::Y], shape, &costs);
        let expected_unfactored = wh * (4 * sin_cost + add_cost);
        assert_eq!(work_unfactored, expected_unfactored);
        assert!(
            work_factored < work_unfactored,
            "factored (x, y) child with x-only work must be strictly cheaper than opaque unfactored child"
        );

        // 1. Perturb bound_set: X -> Y on non-square [64, 16] shifts cut work from W to H.
        let mut y_cut = factored.clone();
        y_cut.factorization.cuts[0].bound_set = Variance::Y;
        let work_y = y_cut.factored_work([Variance::X, Variance::Y], shape, &costs);
        let expected_y = wh * add_cost + h * (4 * sin_cost) + (h + wh);
        assert_eq!(work_y, expected_y);
        assert_eq!(work_factored - work_y, (w - h) * (4 * sin_cost + 1));

        // 1b. Coupled warp [COORDS, Y] collapses X cut to COORDS residual.
        let work_coupled = factored.factored_work([Variance::COORDS, Variance::Y], shape, &costs);
        assert_eq!(work_coupled, expected_unfactored);

        // 2. Perturb wire_width: 1 -> 8 increases factored_work by 7 * (W + W*H).
        let mut wide_wire = factored.clone();
        wide_wire.factorization.cuts[0].wire_width = 8;
        let work_wide = wide_wire.factored_work([Variance::X, Variance::Y], shape, &costs);
        assert_eq!(work_wide - work_factored, 7 * (w + wh));

        // 3a. Perturb ops: lifting only 1 of 4 Sin ops leaves 3 in the residual.
        let mut partial_ops = factored.clone();
        partial_ops.factorization.cuts[0].ops = op_map(&[(OpKind::Sin, 1)]);
        let work_partial = partial_ops.factored_work([Variance::X, Variance::Y], shape, &costs);
        assert_eq!(work_partial - work_factored, 3 * (wh - w) * sin_cost);

        // 3b. Perturb ops: increasing cut Sin count from 4 to 10 (with matching matrix) adds 6 * W * cost(Sin).
        let mut heavier = factored.clone();
        heavier
            .operations
            .record(Variance::X, OpKind::Sin, 6)
            .unwrap();
        heavier.factorization.cuts[0].ops = op_map(&[(OpKind::Sin, 10)]);
        let work_heavier = heavier.factored_work([Variance::X, Variance::Y], shape, &costs);
        assert_eq!(work_heavier - work_factored, 6 * w * sin_cost);
    }
}
