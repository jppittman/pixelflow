//! Work of a linked DAG on a traversal. Attribute loop-local work to
//! the enclosing reduction so two independent loops using the same binder
//! slot cannot appear to share it.
use crate::egraph::{CostFunction, CostModel};
use pixelflow_ir::operations::{MatrixError, OperationMatrix, ROWS, RowTotals, visit_fold_work};
use pixelflow_ir::{ExprArena, ExprData, LatticeShape, Node, SideTable, Variance, variance};

pub(crate) struct Work<'a> {
    shape: LatticeShape,
    costs: &'a CostModel,
    scopes: SideTable<Variance>,
    loops: Option<SideTable<u128>>,
}

impl<'a> Work<'a> {
    pub(crate) fn new(arena: &ExprArena, shape: LatticeShape, costs: &'a CostModel) -> Self {
        let scopes = variance::table(arena.dag());
        let loops = arena
            .dag()
            .iter()
            .any(|n| matches!(*n, ExprData::Reduce(_)))
            .then(|| loop_costs(arena, &scopes, costs));
        Self {
            shape,
            costs,
            scopes,
            loops,
        }
    }

    pub(crate) fn scope(&self, n: Node<'_, ExprData>) -> Variance {
        self.scopes[n]
    }

    pub(super) fn total(&self, root: Node<'_, ExprData>) -> u128 {
        root.descendants()
            .try_fold(0u128, |sum, n| sum.checked_add(self.price(n)))
            .expect("consumer work exceeds u128")
    }

    pub(crate) fn price(&self, n: Node<'_, ExprData>) -> u128 {
        self.on(self.shape, n)
    }

    // A projected producer has the same loop costs, on a smaller lattice.
    pub(crate) fn on(&self, shape: LatticeShape, n: Node<'_, ExprData>) -> u128 {
        let scope = self.scopes[n];
        if scope.depends_on_binder() {
            // Paid by the loop that discharges its last free index.
            return 0;
        }
        let unit = match *n {
            ExprData::Reduce(_) => self.loops.as_ref().expect("missing loop prices")[n],
            _ => self.costs.cost(n.kind()) as u128,
        };
        unit.checked_mul(u128::from(shape.evals(scope)))
            .expect("node work exceeds u128")
    }
}

// Process inner loops first. A loop owns its combiner and the work that
// varies with its index. Its bounds and invariant operands remain available
// for sharing in the next enclosing scope.
fn loop_costs(
    arena: &ExprArena,
    scopes: &SideTable<Variance>,
    costs: &CostModel,
) -> SideTable<u128> {
    let mut prices = arena.dag().side_table(0u128);
    // One invocation of the inline loop visits every spatial row of the
    // count matrix once. The caller applies the enclosing scope in Work::on.
    visit_fold_work(
        arena,
        scopes,
        |header| costs.trips(header),
        |node, matrix| {
            prices[node] = Frequencies([1; ROWS.len()]).price(matrix, costs);
        },
    );
    prices
}

/// Number of visits to the constant, X-only, Y-only and mixed rows.
/// Scheduling is independent of the immutable operation matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Frequencies(pub [u64; ROWS.len()]);

impl Frequencies {
    /// Existing row traversal. X-only work runs in each row.
    #[must_use]
    pub fn rows(shape: LatticeShape) -> Self {
        Self(ROWS.map(|v| shape.evals(v)))
    }

    /// Each distinct projection is evaluated once. Storage and reads must
    /// still be priced by the placement model before selecting this plan.
    #[must_use]
    pub fn projected(shape: LatticeShape) -> Self {
        Self(ROWS.map(|v| {
            let cells = v.cardinality(|axis| {
                shape
                    .extent()
                    .get(usize::from(axis))
                    .copied()
                    .map(u64::from)
            });
            u64::try_from(cells.expect("unbound projection")).expect("spatial product exceeds u64")
        }))
    }

    /// Contract the schedule, arithmetic counts and hardware cost vector.
    /// This operation never reads or expands a kernel.
    ///
    /// # Panics
    /// Costs that exceed u128 are rejected.
    #[must_use]
    pub fn price(self, counts: &OperationMatrix, hardware: &CostModel) -> u128 {
        self.contract(row_costs(counts, hardware))
            .expect("scheduled arithmetic cost exceeds u128")
    }

    /// Reprice four bound rows at these frequencies. The rows may come
    /// from a [specialized matrix](pixelflow_ir::operations::SymbolicRows).
    ///
    /// # Errors
    /// Returns [MatrixError::Overflow] if the scheduled work exceeds u128.
    pub fn contract(self, rows: RowTotals) -> Result<u128, MatrixError> {
        self.0
            .into_iter()
            .zip(rows)
            .try_fold(0u128, |total, (visits, units)| {
                total.checked_add(units.checked_mul(u128::from(visits))?)
            })
            .ok_or(MatrixError::Overflow)
    }
}

fn row_costs(counts: &OperationMatrix, hardware: &CostModel) -> RowTotals {
    counts
        .contract(hardware.costs())
        .expect("operation row cost exceeds u128")
}

/// A tile's live arithmetic and its dot products at the current operation
/// prices. Different targets can compare traversals without another DAG walk.
pub struct TileWork {
    counts: OperationMatrix,
    units: RowTotals,
}

impl TileWork {
    pub(super) fn from_linked(
        arena: &ExprArena,
        root: pixelflow_ir::ExprId,
        hardware: &CostModel,
    ) -> Self {
        let summary = pixelflow_ir::operations::OperationSummary::from_linked(arena, root);
        let counts = summary.matrix(|header| hardware.trips(header));
        let units = row_costs(&counts, hardware);
        Self { counts, units }
    }

    /// Unweighted counts, for inspection or repricing on another target.
    #[must_use]
    pub fn counts(&self) -> &OperationMatrix {
        &self.counts
    }

    /// Price execution at the supplied visit frequencies.
    #[must_use]
    pub fn price(&self, visits: Frequencies) -> u128 {
        visits
            .contract(self.units)
            .expect("scheduled arithmetic cost exceeds u128")
    }
}

#[derive(Clone, Copy)]
enum RowTarget {
    /// Preserve each row's spatial scope unchanged.
    Preserve,
    /// Collapse every row into an enclosing fold's `axes`, scaled by `trips`.
    Collapse { axes: Variance, trips: u128 },
}

fn add_matrix(dst: &mut OperationMatrix, src: &OperationMatrix, target: RowTarget) {
    let scale = match target {
        RowTarget::Preserve => 1,
        RowTarget::Collapse { trips, .. } => trips,
    };
    for axes in ROWS {
        let dest_axes = match target {
            RowTarget::Preserve => axes,
            RowTarget::Collapse { axes, .. } => axes,
        };
        for (op, &count) in src.row(axes).iter() {
            if count != 0 {
                let scaled = count
                    .checked_mul(scale)
                    .expect("scaled ref operation count overflows u128");
                dst.record(dest_axes, op, scaled)
                    .expect("operation count exceeds u128");
            }
        }
    }
}

/// Operation-count inventory parameterized by hardware trip-count policy and
/// optional [`OperationMatrix`] lookup for surviving `Ref`/`Apply` nodes.
pub(super) struct Inventory<'a, F> {
    hardware: &'a CostModel,
    ref_ops: F,
}

impl<'a, F: Fn(pixelflow_ir::KernelKey) -> Option<OperationMatrix>> Inventory<'a, F> {
    pub(super) fn new(hardware: &'a CostModel, ref_ops: F) -> Self {
        Self { hardware, ref_ops }
    }

    /// Build a [`TileWork`] inventory from an arena that may still contain
    /// opaque [`ExprData::Ref`] / [`ExprData::Apply`] nodes whose operation
    /// counts come from `ref_ops` instead of expanding their IR bodies.
    pub(super) fn tile_work(&self, arena: &ExprArena, root: pixelflow_ir::ExprId) -> TileWork {
        if !arena.at(root).names_a_kernel() {
            return TileWork::from_linked(arena, root, self.hardware);
        }
        let counts = self.operation_matrix(arena, root);
        let units = row_costs(&counts, self.hardware);
        TileWork { counts, units }
    }

    fn operation_matrix(&self, arena: &ExprArena, root: pixelflow_ir::ExprId) -> OperationMatrix {
        let scopes = variance::table(arena.dag());
        let mut counts = OperationMatrix::default();
        let mut live_folds = None;

        for n in arena.at(root).descendants() {
            if let ExprData::Reduce(_) = n.get() {
                live_folds.get_or_insert_with(|| arena.dag().side_table(false))[n] = true;
                continue;
            }
            if scopes[n].depends_on_binder() {
                continue;
            }
            match n.get() {
                ExprData::Ref(k) => {
                    if let Some(m) = (self.ref_ops)(k.key()) {
                        add_matrix(&mut counts, &m, RowTarget::Preserve);
                    }
                }
                ExprData::Apply(k) => {
                    if let Some(m) = (self.ref_ops)(k.key()) {
                        let mut kids = n.children();
                        let actual = [
                            kids.next().map_or(Variance::CONST, |c| scopes[c]),
                            kids.next().map_or(Variance::CONST, |c| scopes[c]),
                        ];
                        let pulled = m.pullback(actual);
                        add_matrix(&mut counts, &pulled, RowTarget::Preserve);
                    }
                }
                _ => {
                    counts
                        .record(scopes[n], n.kind(), 1)
                        .expect("operation count exceeds u128");
                }
            }
        }

        if let Some(live) = live_folds {
            let mut fold_matrices: std::collections::BTreeMap<
                pixelflow_ir::ExprId,
                OperationMatrix,
            > = std::collections::BTreeMap::new();
            pixelflow_ir::operations::visit_fold_bodies(arena, &scopes, |node, header, body| {
                if !live[node] {
                    return;
                }
                let trips = self.hardware.trips(header);
                let mut local = OperationMatrix::default();
                if trips > 0 {
                    let axes = scopes[node].without(Variance::BINDERS);
                    let trips_u128 = u128::from(trips);
                    let target = RowTarget::Collapse {
                        axes,
                        trips: trips_u128,
                    };
                    for &b in body {
                        match b.get() {
                            ExprData::Reduce(_) => {
                                if let Some(child_m) = fold_matrices.get(&arena.id_of(b)) {
                                    add_matrix(&mut local, child_m, target);
                                }
                            }
                            ExprData::Ref(k) => {
                                if let Some(m) = (self.ref_ops)(k.key()) {
                                    add_matrix(&mut local, &m, target);
                                }
                            }
                            ExprData::Apply(k) => {
                                if let Some(m) = (self.ref_ops)(k.key()) {
                                    add_matrix(&mut local, &m, target);
                                }
                            }
                            _ => {
                                local
                                    .record(axes, b.kind(), trips_u128)
                                    .expect("operation count exceeds u128");
                            }
                        }
                    }
                    if trips > 1 {
                        local
                            .record(axes, header.fold().combine_op(), u128::from(trips - 1))
                            .expect("operation count exceeds u128");
                    }
                }
                if !scopes[node].depends_on_binder() {
                    add_matrix(&mut counts, &local, RowTarget::Preserve);
                } else {
                    fold_matrices.insert(arena.id_of(node), local);
                }
            });
        }

        counts
    }
}

/// Reuse the kernel's structural summary with the current trip policy.
/// After resolving uncertain loop bounds, the matrix has no price data.
/// A standalone summary has no extent. Select certified alternatives at
/// one point, using the supplied operation prices. Plane pricing instead
/// uses its actual grid and full policy.
///
/// # Panics
/// A constrained implementation must be admitted for extraction.
#[must_use]
pub fn operation_matrix(k: &pixelflow_ir::Kernel, model: &CostModel) -> OperationMatrix {
    if k.term().has_precision() {
        return producer_matrix(
            k,
            LatticeShape::POINT.extent(),
            &super::SearchModel::from_cost_model(model.clone()),
        );
    }
    k.operations().matrix(|header| model.trips(header))
}

fn producer_matrix(
    k: &pixelflow_ir::Kernel,
    extent: [u32; 2],
    model: &super::SearchModel,
) -> OperationMatrix {
    let selected = crate::runtime::resolve_precision(k, extent, model)
        .expect("precision selection failed while pricing a producer");
    selected
        .operations()
        .matrix(|header| model.costs.trips(header))
}

/// The selected direct implementation and its equivalent row producer.
#[derive(Clone, Copy)]
pub(crate) struct JointWork<'a> {
    /// Already linked, unconstrained expression evaluated on the extended row.
    pub kernel: &'a pixelflow_ir::Kernel,
    /// Arithmetic lanes per batch. Storage and traffic count individual words.
    pub lanes: core::num::NonZeroU32,
    /// Whole-root price of a selected layout, when available. A zero is binding.
    pub settled: Option<u128>,
}

/// Compare a direct grid traversal with one fill of a proved joint strip
/// and one full draw. Returns (direct, table). Direct wins ties.
///
/// The caller certifies that every output row is a contiguous window of
/// the selected kernel on the first row extended to `keys` samples.
/// Both programs write the same destination. The strip writes each key
/// once and reads one contiguous source word per output sample.
///
/// # Panics
/// The kernel must be selected, closed and linked. The shape and key
/// count must describe a nonempty strip and all costs must fit in u128.
#[must_use]
pub(crate) fn joint_price(
    work: JointWork<'_>,
    key: &crate::representation::JointKey,
    model: &super::SearchModel,
) -> (u128, u128) {
    use super::cache_cost::{COLUMNS, Inputs};
    use crate::egraph::decision::Site;
    use crate::runtime::precision::batches;

    let JointWork {
        kernel,
        lanes,
        settled,
    } = work;
    let shape = key.shape();
    let keys = key.keys();
    let [width, height] = shape.extent();
    let words = u128::from(width) * u128::from(height);
    assert!(
        words != 0 && keys >= width && u128::from(keys) <= words,
        "invalid joint strip"
    );
    assert!(
        !kernel.root().names_a_kernel()
            && !kernel.term().has_precision()
            && kernel.uniforms().is_empty()
            && kernel.buffers().is_empty(),
        "joint pricing requires a closed, selected kernel"
    );
    let model = model.focused("placement", kernel.term());
    let counts = kernel
        .operations()
        .matrix(|header| model.costs.trips(header));
    let units = row_costs(&counts, &model.costs);
    let price = |grid| {
        Frequencies::rows(grid)
            .contract(units)
            .expect("joint work overflow")
    };
    let direct = Inputs {
        residual: settled.unwrap_or_else(|| price(batches(shape, lanes))),
        ..Inputs::default()
    };
    let stores = u128::from(keys);
    let fill = price(batches(LatticeShape::new([keys, 1]), lanes))
        .checked_add(stores)
        .expect("joint fill overflow");
    let table = Inputs {
        removed: direct.residual,
        // Unit-stride copies use the ordinary word traffic column. There
        // is no per-pixel address computation or indirect gather.
        read: words,
        ..Inputs::plane(fill, stores)
    };
    let [direct, table] = model
        .evaluator()
        .schedule(
            COLUMNS,
            &[
                (Site::Call("direct"), direct.row(), model.calls.direct.row()),
                (
                    Site::Call("materialize"),
                    table.row(),
                    model.calls.materialize.row(),
                ),
            ],
        )
        .try_into()
        .expect("two joint schedule prices");
    (direct, table)
}

/// Price the actual linked plane producer over its grid, including a
/// store per sample. The caller amortizes this once per physical plane.
///
/// # Panics
/// A producer must be closed over all indices and have a nonempty domain.
/// Unrepresentable projected work is an explicit model error.
#[must_use]
pub fn tabulation_cost(producer: &pixelflow_ir::Kernel, grid: [u32; 2]) -> u128 {
    tabulation_cost_with_search(producer, grid, super::SearchModel::production())
}

/// Price the producer at the same hardware and loop estimates as the consumer.
///
/// # Panics
/// Requires a nonempty domain, closed indices and representable work.
#[must_use]
pub fn tabulation_cost_with_search(
    producer: &pixelflow_ir::Kernel,
    grid: [u32; 2],
    model: &super::SearchModel,
) -> u128 {
    assert!(!grid.contains(&0), "empty tabulation grid");
    let stores = u128::from(grid[0]) * u128::from(grid[1]);
    let operations = producer_matrix(producer, grid, model);
    Frequencies::rows(LatticeShape::new(grid))
        .price(&operations, &model.costs)
        .checked_add(stores)
        .expect("tabulation work exceeds u128")
}

#[cfg(test)]
fn total(k: &pixelflow_ir::Kernel, shape: LatticeShape, costs: &CostModel) -> u128 {
    // Composition can concatenate two layouts with equal operations.
    // Intern once before adding costs, as for the consumer and its reads.
    let mut arena = ExprArena::new();
    let root = arena.splice_term(k.term());
    let work = Work::new(&arena, shape, costs);
    work.total(arena.at(root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{Kernel, OpKind};

    fn measure(k: &Kernel, costs: &CostModel) -> u128 {
        total(k, LatticeShape::new([7, 3]), costs)
    }

    #[test]
    fn joint_strip_charges_one_fill_and_contiguous_reads_at_a_tunable_price() {
        use crate::{egraph::decision::SearchModel, representation::JointKey};

        let shape = LatticeShape::new([960, 540]);
        let phase = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(2.)));
        let channel = phase.mul(&phase).trunc_to_int();
        let field = channel.shl(8).or(&channel).into_kernel();
        let key = JointKey::prove(field.term(), shape, [0.5; 2]).expect("shared quadratic cut");
        assert_eq!(key.keys(), 2038);
        let model = SearchModel::default();
        let work = JointWork {
            kernel: &field,
            lanes: core::num::NonZeroU32::MIN,
            settled: None,
        };
        let (direct, table) = joint_price(work, &key, &model);
        let samples = 960 * 540u128;
        let fill = total(&field, LatticeShape::new([key.keys(), 1]), &model.costs);
        let stores = u128::from(key.keys());
        let bytes = stores * 4;
        assert_eq!(direct, total(&field, shape, &model.costs));
        assert_eq!(table, fill + stores + bytes + samples);
        assert!(table < direct);

        // Cross the exact break-even read price without changing any other row.
        let price = u32::try_from((direct - (table - samples)) / samples + 1).unwrap();
        let expensive = model
            .reweighted([(("calls.materialize", "read"), price)])
            .unwrap();
        let (same, higher) = joint_price(work, &key, &expensive);
        assert_eq!(same, direct);
        assert_eq!(higher, table + samples * u128::from(price - 1));
        assert!(higher > direct);
        let local = model.clone().with_fixed_focus(move |scope, probe| {
            assert_eq!(scope, "placement");
            assert_eq!(probe(&[0, 0]), probe(&[1]));
            assert!(probe(&[1]).is_some());
            vec![(("calls.materialize", "read"), price)]
        });
        assert_eq!(joint_price(work, &key, &local), (same, higher));
        let reuse = model
            .reweighted([(("calls.reuse", "bytes"), u32::MAX)])
            .unwrap();
        assert_eq!(joint_price(work, &key, &reuse), (direct, table));

        // A partial final vector pays for its batch but only the live words.
        let vector = JointWork {
            lanes: core::num::NonZeroU32::new(4).unwrap(),
            ..work
        };
        let (full, projected) = joint_price(vector, &key, &model);
        assert_eq!(
            full,
            total(&field, LatticeShape::new([240, 540]), &model.costs)
        );
        assert_eq!(
            projected,
            total(&field, LatticeShape::new([510, 1]), &model.costs) + stores + bytes + samples
        );
        let narrow = JointWork {
            settled: Some(1),
            ..vector
        };
        assert_eq!(joint_price(narrow, &key, &model), (1, projected));
    }

    #[test]
    fn joint_strip_schedules_both_proved_options_in_one_observable_batch() {
        use crate::egraph::decision::{SearchModel, Site};
        use crate::representation::JointKey;
        use crate::runtime::tiles::cache_cost::Inputs;
        use std::sync::{Arc, Mutex};

        let field = Kernel::x().add(&Kernel::y()).sin();
        let shape = LatticeShape::new([16, 8]);
        let key = JointKey::prove(field.term(), shape, [0.; 2]).expect("diagonal cut");
        let log = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::clone(&log);
        let model = SearchModel::default()
            .with_scheduler(|rows| {
                let [direct, table] = rows else {
                    panic!("expected a joint pair")
                };
                assert_eq!(direct.site, Site::Call("direct"));
                assert_eq!(table.site, Site::Call("materialize"));
                let input = Inputs::from_row(table.inputs.try_into().unwrap());
                assert_eq!(input.removed, direct.score);
                assert_eq!(input.read, 16 * 8);
                assert_eq!((input.stores, input.bytes, input.planes), (23, 92, 1));
                assert_eq!((input.x_reads, input.y_reads, input.xy_reads), (0, 0, 0));
                vec![5, 11]
            })
            .observe(move |row| {
                observed.lock().unwrap().push((row.site, row.priority));
            });
        let work = JointWork {
            kernel: &field,
            lanes: core::num::NonZeroU32::MIN,
            settled: None,
        };
        assert_eq!(joint_price(work, &key, &model), (5, 11));
        assert_eq!(
            *log.lock().unwrap(),
            [
                (Site::Call("direct"), Some(5)),
                (Site::Call("materialize"), Some(11))
            ]
        );
    }

    #[test]
    fn a_table_pays_for_rows_once_and_loop_arithmetic_per_trip() {
        let c = CostModel::latency_prior();
        let row = Kernel::y().sin();
        let sum = Kernel::sum_over(7, |i| Kernel::x().mul(i).add(&row));
        let body = (c.cost(OpKind::Mul) + c.cost(OpKind::Add)) as u64;
        let price = c.fold_cost(sum.root().fold_header().fold(), 7, body);
        let grid = [31, 3];
        let expected = 3 * c.cost(OpKind::Sin) as u64 + 31 * 3 * (price + 1);
        assert_eq!(tabulation_cost(&sum, grid), u128::from(expected));
        // Composition can duplicate the layout, but the extra use of
        // the same row contributes only a per-pixel addition.
        assert_eq!(
            tabulation_cost(&sum.add(&row), grid),
            u128::from(expected + 31 * 3 * c.cost(OpKind::Add) as u64)
        );
    }

    #[test]
    fn a_row_invariant_has_one_reader_outside_and_one_in_the_loop() {
        let c = CostModel::latency_prior();
        let fixed = Kernel::y().sin();
        let sum = Kernel::sum_over(5, |i| fixed.add(i).abs());
        let field = sum.add(&fixed);
        let body = (c.cost(OpKind::Add) + c.cost(OpKind::Abs)) as u64;
        let loop_price = c.fold_cost(sum.root().fold_header().fold(), 5, body);
        assert_eq!(
            measure(&field, &c),
            3 * u128::from(c.cost(OpKind::Sin) as u64 + loop_price + c.cost(OpKind::Add) as u64)
        );
    }

    #[test]
    fn sibling_loops_pay_for_their_own_index_dependent_work() {
        let c = CostModel::latency_prior();
        let body = |i: &Kernel| Kernel::x().add(i).abs();
        let first = Kernel::sum_over(3, body);
        let second = Kernel::sum_over(5, body);
        let inner = (c.cost(OpKind::Add) + c.cost(OpKind::Abs)) as u64;
        let price = |k: &Kernel, t| c.fold_cost(k.root().fold_header().fold(), t, inner);
        let plus = c.cost(OpKind::Add) as u64;
        assert_eq!(
            measure(&first.add(&second), &c),
            21 * u128::from(price(&first, 3) + price(&second, 5) + plus)
        );
        assert_eq!(
            measure(&first.add(&first), &c),
            21 * u128::from(price(&first, 3) + plus)
        );
    }

    #[test]
    fn outer_arithmetic_reached_through_an_inner_loop_is_hoisted_one_level() {
        let c = CostModel::latency_prior();
        let k = Kernel::sum_over(3, |i| {
            let a = Kernel::x().add(i);
            Kernel::sum_over(5, |j| a.mul(j)).add(&a)
        });
        let fold = k.root().fold_header().fold();
        let inner = c.fold_cost(fold, 5, c.cost(OpKind::Mul) as u64);
        let outer = c.fold_cost(fold, 3, 2 * c.cost(OpKind::Add) as u64 + inner);
        assert_eq!(measure(&k, &c), 21 * u128::from(outer));
    }

    #[test]
    fn a_profile_survives_schedule_target_and_extent_changes() {
        let x = Kernel::x();
        let y = Kernel::y();
        let split = x.sin().mul(&y.cos()).add(&x.cos().mul(&y.sin()));
        let calls = split.by_ref();
        let mut prices = CostModel::latency_prior();
        let matrix = operation_matrix(&calls, &prices);
        let before = calls.operations();
        assert!(core::ptr::eq(before, calls.clone().operations()));
        for size in [[7, 3], [17, 19]] {
            let actual = tabulation_cost(&calls, size);
            let old = total(&calls.linked(), LatticeShape::new(size), &prices);
            assert_eq!(actual, old + u128::from(size[0]) * u128::from(size[1]));
        }
        for (v, sin, cos, mul, add) in [
            (Variance::CONST, 0, 0, 0, 0),
            (Variance::X, 1, 1, 0, 0),
            (Variance::Y, 1, 1, 0, 0),
            (Variance::COORDS, 0, 0, 2, 1),
        ] {
            let row = matrix.row(v);
            assert_eq!(
                [
                    row[OpKind::Sin],
                    row[OpKind::Cos],
                    row[OpKind::Mul],
                    row[OpKind::Add]
                ],
                [sin, cos, mul, add]
            );
        }
        let linked = calls.linked();
        for axes in ROWS {
            let row = matrix.row(axes);
            println!(
                "CELL\t{}\t{}\t{}\t{}\t{}",
                axes.bits(),
                row[OpKind::Sin],
                row[OpKind::Cos],
                row[OpKind::Mul],
                row[OpKind::Add]
            );
        }
        for cycles in [70, 1, 310] {
            prices.set_cost(OpKind::Sin, cycles);
            for size in [[1, 1], [1, 31], [49, 1], [960, 540], [3840, 2160]] {
                let shape = LatticeShape::new(size);
                let [w, h] = size.map(u128::from);
                let row = Frequencies::rows(shape).price(&matrix, &prices);
                let projected = Frequencies::projected(shape).price(&matrix, &prices);
                assert_eq!(row, total(&linked, shape, &prices));
                let trig = (cycles + prices.cost(OpKind::Cos)) as u128;
                let combine = (2 * prices.cost(OpKind::Mul) + prices.cost(OpKind::Add)) as u128;
                assert_eq!(row, (w * h + h) * trig + w * h * combine);
                assert_eq!(projected, (w + h) * trig + w * h * combine);
                println!("ARITHMETIC\t{cycles}\t{w}\t{h}\t{row}\t{projected}");
            }
        }
        assert!(core::ptr::eq(before, calls.operations()));
    }

    #[test]
    fn row_projection_cannot_prove_new_sharing() {
        let x = Kernel::x();
        let y = Kernel::y();
        let f = x.sin().add(&y.sin()).by_ref();
        let model = CostModel::latency_prior();
        let m = operation_matrix(&f, &model);
        let predicted = m.pullback([Variance::X, Variance::X]);
        assert_eq!(predicted.row(Variance::X)[OpKind::Sin], 2);
        let aliased = operation_matrix(&f.at(&x, &x), &model);
        assert_eq!(aliased.row(Variance::X)[OpKind::Sin], 1);
        let disjoint = operation_matrix(&f.at(&x, x.cos()), &model);
        assert_eq!(disjoint.row(Variance::X)[OpKind::Sin], 2);
        assert_eq!(disjoint.row(Variance::X)[OpKind::Cos], 1);
        let asymmetric = x.sin().mul(&y.cos()).by_ref();
        let predicted = operation_matrix(&asymmetric, &model).pullback([Variance::Y, Variance::X]);
        let measured = operation_matrix(&asymmetric.at(&y, &x), &model);
        assert_eq!(predicted, measured);
        let mixed =
            operation_matrix(&asymmetric, &model).pullback([Variance::COORDS, Variance::CONST]);
        assert_eq!(mixed.row(Variance::COORDS)[OpKind::Sin], 1);
        assert_eq!(mixed.row(Variance::CONST)[OpKind::Cos], 1);
    }

    #[test]
    fn a_diamond_across_calls_keeps_one_charge_per_unique_operation() {
        let x = Kernel::x();
        let y = Kernel::y();
        let f = x.sin().mul(&y.cos()).by_ref();
        let a = f.at(&x, &y);
        let b = f.at(&x, y.add(&Kernel::constant(1.)));
        let combined = a.add(&b).add(&a);
        let model = CostModel::latency_prior();
        let m = operation_matrix(&combined, &model);
        assert_eq!(m.row(Variance::X)[OpKind::Sin], 1);
        assert_eq!(m.row(Variance::Y)[OpKind::Cos], 2);
        assert_eq!(m.row(Variance::COORDS)[OpKind::Mul], 2);
        assert_eq!(m.row(Variance::COORDS)[OpKind::Add], 2);
        assert_eq!(m.row(Variance::Y)[OpKind::Add], 1);
        assert_eq!(
            Frequencies::rows(LatticeShape::new([7, 3])).price(&m, &model),
            measure(&combined.linked(), &model)
        );
    }

    #[test]
    fn a_mixed_fold_retains_the_support_of_its_inner_work() {
        use pixelflow_ir::operations::FoldSchedule;
        let field = Kernel::sum_over(5, |i| {
            let x = Kernel::x().mul(i).sin();
            let y = Kernel::y().add(i).cos();
            x.add(&y).add(&i.abs())
        });
        let prices = CostModel::latency_prior();
        let summary = field.operations();
        let inline = summary.matrix(|h| prices.trips(h));
        let split = summary.matrix_for(FoldSchedule::Projected, |h| prices.trips(h));
        assert_eq!(inline.row(Variance::COORDS)[OpKind::Sin], 5);
        assert_eq!(inline.row(Variance::COORDS)[OpKind::Cos], 5);
        assert_eq!(split.row(Variance::X)[OpKind::Sin], 5);
        assert_eq!(split.row(Variance::Y)[OpKind::Cos], 5);
        assert_eq!(split.row(Variance::CONST)[OpKind::Abs], 5);
        assert_eq!(split.row(Variance::COORDS)[OpKind::Add], 5 * 2 + 4);
        for shape in [LatticeShape::POINT, LatticeShape::new([31, 3])] {
            let scheduled = Frequencies::rows(shape).price(&inline, &prices);
            assert_eq!(scheduled, total(&field, shape, &prices));
            let projected = Frequencies::projected(shape).price(&split, &prices);
            if shape == LatticeShape::POINT {
                assert_eq!(projected, scheduled);
            } else {
                assert!(projected < scheduled);
            }
        }
        let nested = Kernel::sum_over(3, |i| {
            Kernel::sum_over(7, |j| Kernel::x().add(i).mul(j).sin().add(&Kernel::y()))
        });
        let split = nested
            .operations()
            .matrix_for(FoldSchedule::Projected, |h| prices.trips(h));
        assert_eq!(split.row(Variance::X)[OpKind::Sin], 21);
        assert_eq!(split.row(Variance::X)[OpKind::Add], 3);
        assert_eq!(split.row(Variance::COORDS)[OpKind::Add], 21 + 3 * 6 + 2);
    }

    #[test]
    fn the_same_body_in_independent_and_nested_folds_has_distinct_visits() {
        let row = Kernel::y().cos();
        let body = |i: &Kernel| Kernel::x().mul(i).add(&row);
        let left = Kernel::sum_over(3, body);
        let right = Kernel::sum_over(5, body);
        let inner = Kernel::sum_over(3, |i| {
            let a = i.add(&Kernel::x());
            Kernel::sum_over(5, |j| a.mul(j).add(&row)).add(&a)
        });
        let program = left.add(&right).add(&inner).add(&inner);
        let mut costs = CostModel::latency_prior();
        let m = operation_matrix(&program, &costs);
        assert_eq!(m.row(Variance::Y)[OpKind::Cos], 1);
        assert_eq!(m.row(Variance::COORDS)[OpKind::Mul], 3 + 5 + 3 * 5);
        for price in [0, 2, 51] {
            costs.set_cost(OpKind::Add, price);
            for shape in [LatticeShape::POINT, LatticeShape::new([31, 3])] {
                assert_eq!(
                    Frequencies::rows(shape).price(&m, &costs),
                    total(&program, shape, &costs)
                );
            }
        }
    }

    #[test]
    fn repricing_the_settled_dag_reproduces_choice_cost() {
        use crate::egraph::{EGraph, ENode, extract::extract_dag_scoped};
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let sx = g.add(ENode::apply(OpKind::Sin, &[x]));
        let cy = g.add(ENode::apply(OpKind::Cos, &[y]));
        let term = g.add(ENode::apply(OpKind::Mul, &[sx, cy]));
        let root = g.add(ENode::apply(OpKind::Add, &[term, term]));
        g.rebuild();
        let mut hardware = CostModel::latency_prior();
        let choice = extract_dag_scoped(&g, root, &hardware, LatticeShape::POINT);
        let (arena, entry) = choice.to_arena(g.as_frozen());
        let k = Kernel::from_parts(arena, entry);
        let matrix = operation_matrix(&k, &hardware);
        for latency in [1, 70, 199] {
            hardware.set_cost(OpKind::Sin, latency);
            for grid in [[1, 1], [1, 18], [7, 1], [122, 47], [960, 540]] {
                let shape = LatticeShape::new(grid);
                let reference = extract_dag_scoped(&g, root, &hardware, shape).cost();
                let prediction = Frequencies::rows(shape).price(&matrix, &hardware);
                assert_eq!(prediction, reference.dag as u128, "{grid:?}");
                assert!(reference.tree > reference.dag);
                println!(
                    "CHOICE\t{latency}\t{}\t{}\t{}\t{}\t{prediction}",
                    grid[0], grid[1], reference.tree, reference.dag
                );
            }
        }
    }

    #[test]
    fn the_caller_pays_for_live_arguments_once_and_drops_dead_ones() {
        let model = CostModel::latency_prior();
        let x = Kernel::x();
        let y = Kernel::y();
        let first = x.sin().by_ref();
        let argument = x.add(&y);
        let unused = y.cos().exp();
        let field = first.at(&argument, &unused).mul(&argument);
        let matrix = operation_matrix(&field, &model);
        assert_eq!(matrix.row(Variance::COORDS)[OpKind::Add], 1);
        assert_eq!(matrix.row(Variance::COORDS)[OpKind::Sin], 1);
        for axes in ROWS {
            assert_eq!(matrix.row(axes)[OpKind::Exp], 0);
            assert_eq!(matrix.row(axes)[OpKind::Cos], 0);
        }
        let f = x.sin().mul(&y.cos()).by_ref();
        let variants = [
            f.at(&x, &y),
            f.at(&y, &x),
            f.at(&argument, &y),
            f.at(&x, &x),
            field,
        ];
        for k in &variants {
            let counts = operation_matrix(k, &model);
            for dims in [[1, 1], [8, 3], [960, 540]] {
                let shape = LatticeShape::new(dims);
                assert_eq!(
                    Frequencies::rows(shape).price(&counts, &model),
                    total(&k.linked(), shape, &model)
                );
            }
        }
    }
}
