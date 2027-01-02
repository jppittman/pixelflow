//! Choose the outer sweep of a batch-aligned rectangle. An independent
//! store at every lattice point admits either order. Reduction binders
//! inside the value keep their original order in both schedules.
use crate::ir::Traversal as _;
use super::{Frequencies, TileWork};
use crate::ir::{ExprArena, ExprId, bounds, OpKind};
use crate::search::egraph::decision::{SearchModel, Site};

crate::search::decision::features! {
    /// X-only work repeated on every additional row.
    repeated_x,
    /// Y-only work repeated at every additional vector position.
    repeated_y,
    /// Mixed work whose throughput can change when the inner loop changes.
    mixed_work,
    /// The longest chain after both one-axis inputs become available.
    mixed_path,
    /// Number of vector stores. In a column sweep these are strided.
    stores,
}

/// The outer loop. Lanes always advance along X.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SweepOrder {
    /// Complete one row before advancing Y.
    Rows,
    /// Complete one vertical strip of SIMD width before advancing X.
    Columns,
}

/// Rows win ties. The coefficients express the extra cost of a pitched
/// store and the opportunity to overlap adjacent batches in a contiguous
/// sweep. They are independently tunable through the normal search model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// Coefficients for a contiguous inner sweep.
    pub rows: Weights,
    /// Coefficients for a pitched inner sweep.
    pub columns: Weights,
}

impl Default for Matrix {
    fn default() -> Self {
        Self {
            rows: Weights {
                repeated_x: 64,
                ..Weights::ZERO
            },
            columns: Weights {
                repeated_y: 64,
                mixed_work: 1,
                mixed_path: 24,
                stores: 128,
                ..Weights::ZERO
            },
        }
    }
}

impl Inputs {
    fn for_work(work: &TileWork, batches: u32, rows: u32, span: u64) -> Self {
        // Cancel the common visits [1, B, H, BH] before pricing:
        // the two schedules have [1, BH, H, BH] and [1, B, BH, BH].
        let (b, h) = (u64::from(batches), u64::from(rows));
        Self {
            repeated_x: work.price(Frequencies([0, b * (h - 1), 0, 0])),
            repeated_y: work.price(Frequencies([0, 0, h * (b - 1), 0])),
            mixed_work: work.price(Frequencies([0, 0, 0, b * h])),
            mixed_path: u128::from(span)
                .checked_mul(u128::from(b * h))
                .expect("sweep latency exceeds u128"),
            stores: u128::from(b * h),
        }
    }
}

impl SearchModel {
    /// Price a linked, closed expression just before substituting the
    /// lattice binders. Compare only sweeps that the backend can emit.
    ///
    /// # Panics
    /// A zero SIMD width, unbound expression, or overflowing price is invalid.
    #[must_use]
    pub fn sweep_order(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: bounds::Axes,
        lanes: u32,
    ) -> SweepOrder {
        assert_ne!(lanes, 0, "a sweep needs at least one lane");
        let extent @ [w, h] = shape.extent();
        // Keep the existing two-piece traversal for partial batches. Raw
        // loads may rely on path guards. High-level reads are bounded
        // during legalization, before any scheduled code can use them.
        if h <= 1
            || w == 0
            || !w.is_multiple_of(lanes)
            || arena
                .at(root)
                .descendants()
                .any(|n| n.kind() == OpKind::RawGather)
        {
            return SweepOrder::Rows;
        }
        let work = TileWork::from_linked(arena, root, &self.costs);
        let span = if work.price(Frequencies([0, 0, 0, 1])) == 0 {
            0
        } else {
            let scopes = crate::ir::variance::table(arena.dag());
            self.costs.critical_path_until(arena, root, |n| {
                let v = scopes[n];
                !v.depends_on_x() || !v.depends_on_y()
            })
        };
        let inputs = Inputs::for_work(&work, w / lanes, h, span).row();
        let local = self.evaluator().local("traversal", &|path| {
            crate::search::egraph::decision::focus::token(arena.term(root), path)
        });
        let score = |site, row: Weights| {
            self.evaluator()
                .price(site, COLUMNS, inputs, local.row(site, COLUMNS, row.row()))
        };
        let rows = score(Site::SweepRows(extent, lanes), self.sweep.rows);
        let columns = score(Site::SweepColumns(extent, lanes), self.sweep.columns);
        if columns < rows {
            SweepOrder::Columns
        } else {
            SweepOrder::Rows
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::CostModel;
    use std::sync::{Arc, Mutex};

    #[test]
    fn both_quotes_use_the_same_shared_operation_inventory() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let sx = arena.push_unary(OpKind::Sin, x);
        let cy = arena.push_unary(OpKind::Cos, y);
        let x2 = arena.push_binary(OpKind::Add, sx, sx);
        let root = arena.push_binary(OpKind::Mul, x2, cy);
        let mut costs = CostModel::zero();
        costs.set_cost(OpKind::Sin, 100);
        costs.set_cost(OpKind::Cos, 3);
        // The mixed span stops at the two independent inputs.
        costs.set_cost(OpKind::Mul, 7);
        let saved = Arc::new(Mutex::new(Vec::new()));
        let capture = Arc::clone(&saved);
        let model = SearchModel::from_cost_model(costs).observe(move |obs| {
            if let Site::SweepRows(shape, lanes) | Site::SweepColumns(shape, lanes) = obs.site {
                assert_eq!(shape, [24, 5]);
                assert_eq!(lanes, 4);
                assert_eq!(obs.columns, COLUMNS);
                assert_eq!(obs.inputs, &[100 * 6 * 4, 3 * 5 * 5, 7 * 30, 7 * 30, 6 * 5]);
                assert_eq!(
                    obs.score,
                    obs.inputs
                        .iter()
                        .zip(obs.weights)
                        .map(|(n, w)| n * u128::from(*w))
                        .sum::<u128>()
                );
                capture.lock().unwrap().push((obs.site.row(), obs.score));
            }
        });
        let choose = |m: &SearchModel| m.sweep_order(&arena, root, bounds::fixed([24, 5]), 4);
        assert_eq!(choose(&model), SweepOrder::Columns);
        assert_eq!(
            *saved.lock().unwrap(),
            [
                ("sweep.rows", 2400 * 64),
                ("sweep.columns", 75 * 64 + 210 * 25 + 30 * 128)
            ]
        );
        let costlier = model
            .reweighted([(("sweep.columns", "stores"), 6000)])
            .unwrap();
        assert_eq!(choose(&costlier), SweepOrder::Rows);
        assert_eq!(choose(&model), SweepOrder::Columns);
    }

    #[test]
    fn a_serial_chain_and_independent_branches_have_different_mixed_spans() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let sx = a.push_unary(OpKind::Sin, x);
        let sum = a.push_binary(OpKind::Add, sx, y);
        let first = a.push_unary(OpKind::Abs, sum);
        let second = a.push_unary(OpKind::Sqrt, sum);
        let parallel = a.push_binary(OpKind::Add, first, second);
        let both = a.push_unary(OpKind::Sqrt, first);
        let serial = a.push_binary(OpKind::Add, both, sum);
        let mut costs = CostModel::zero();
        costs.set_cost(OpKind::Sin, 40);
        costs.set_cost(OpKind::Sqrt, 20);
        costs.set_cost(OpKind::Abs, 20);
        let model = SearchModel::from_cost_model(costs)
            .reweighted([(("sweep.columns", "mixed_path"), 64)])
            .unwrap();
        let order = |root| model.sweep_order(&a, root, bounds::fixed([32, 8]), 4);
        assert_eq!(order(parallel), SweepOrder::Columns);
        assert_eq!(order(serial), SweepOrder::Rows);
    }

    #[test]
    fn rows_win_ties_and_mixed_width_rows_never_enter_the_matrix() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let only_x = a.push_unary(OpKind::Sin, x);
        let only_y = a.push_unary(OpKind::Sin, y);
        let mut model = SearchModel::default();
        model.costs.set_cost(OpKind::Sin, 999);
        model.sweep.columns.stores = 0;
        let choose = |id, shape| model.sweep_order(&a, id, bounds::fixed(shape), 4);
        assert_eq!(choose(only_x, [8, 2]), SweepOrder::Columns);
        assert_eq!(choose(only_y, [8, 2]), SweepOrder::Rows);
        let reject = model.observe(|obs| {
            assert!(!matches!(
                obs.site,
                Site::SweepRows(..) | Site::SweepColumns(..)
            ))
        });
        for extent in [[1, 8], [9, 8], [8, 1]] {
            assert_eq!(
                reject.sweep_order(&a, only_x, bounds::fixed(extent), 4),
                SweepOrder::Rows
            );
        }
        let zero = SearchModel::from_cost_model(CostModel::zero());
        let zero = zero.reweighted([(("sweep.columns", "stores"), 0)]).unwrap();
        assert_eq!(
            zero.sweep_order(&a, only_x, bounds::fixed([8, 2]), 4),
            SweepOrder::Rows
        );
    }
}
