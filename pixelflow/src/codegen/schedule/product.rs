//! Check that a chosen reduction can still share work after guard placement.
use super::{CompileError, Pass};
use crate::codegen::program::{
    Def, Flow, Item, Looping, ScheduledOp, Scope, ScopeFold, ScopedSchedule,
};
use crate::ir::fold::Binder;
use crate::search::runtime::ProductFold;
pub(super) struct AttachProduct(pub(super) Option<ProductFold>);

/// Whether `op` reads a table: per lane, one word for the batch, or a
/// lookup's row.
fn reads_a_table(op: &ScheduledOp) -> bool {
    matches!(
        op,
        ScheduledOp::Gather(..)
            | ScheduledOp::Gather2D(..)
            | ScheduledOp::Broadcast(..)
            | ScheduledOp::LoadContiguous(..)
            | ScheduledOp::TableRow(..)
    )
}

/// The tiled axes of a product column scope: always the column binder, and
/// optionally the enclosing row binder when `row_factor > 1`.
#[derive(Clone, Copy)]
struct TiledAxes {
    col: Binder,
    row: Option<Binder>,
}

impl TiledAxes {
    fn is_invariant(self, v: crate::ir::Variance) -> bool {
        v.is_invariant_in(self.col.var()) && self.row.is_none_or(|r| v.is_invariant_in(r.var()))
    }
}

/// Whether every guarded arm in `scope` avoids speculating a table read across
/// tiled components. Unguarded reads are always safe; a guarded read is safe
/// only when both its address/variance and the arm's guard are invariant in
/// every tiled axis.
fn guards_are_safe(scope: &ScopeFold<Flow>, col: &ScopeFold<Flow>, axes: TiledAxes) -> bool {
    let invariant_val = |value| {
        scope
            .schedule
            .iter()
            .chain(&col.schedule)
            .find(|d| d.value == value)
            .is_none_or(|d| axes.is_invariant(d.variance))
    };
    let guard_invariant = |guard: &crate::codegen::program::Guard| match guard {
        crate::codegen::program::Guard::Edge(mask, _) => invariant_val(*mask),
        crate::codegen::program::Guard::Any(paths) => paths.keys().copied().all(invariant_val),
    };
    scope.analysis.arms.iter().all(|arm| {
        let guarded_reads: Vec<&Def> = arm
            .items
            .iter()
            .filter_map(|it| match *it {
                Item::Def(at) if reads_a_table(&scope.schedule[at].op) => Some(&scope.schedule[at]),
                _ => None,
            })
            .collect();
        if guarded_reads.is_empty() {
            return true;
        }
        guard_invariant(&arm.guard) && guarded_reads.iter().all(|d| axes.is_invariant(d.variance))
    })
}

/// Whether every fold inside `scope_ix` (and recursively any nested child
/// folds) has static literal bounds, a clean body, and safe merged guards.
fn folds_in_tile_are_safe(scoped: &ScopedSchedule<Flow>, col_ix: usize, axes: TiledAxes) -> bool {
    let col = &scoped.folds[col_ix];
    if !guards_are_safe(col, col, axes) {
        return false;
    }
    let mut stack = vec![col_ix];
    while let Some(parent_ix) = stack.pop() {
        let parent = &scoped.folds[parent_ix];
        for d in &parent.schedule {
            let ScheduledOp::Reduce {
                looping: Looping::Fold(..),
                lo,
                hi,
                body,
            } = d.op
            else {
                continue;
            };
            if lo.lit().is_none() || hi.lit().is_none() {
                return false;
            }
            let Some((child_ix, inner)) = scoped
                .folds
                .iter()
                .enumerate()
                .find(|(_, f)| f.parent == Scope::Fold(parent_ix) && f.contains(d.value))
            else {
                return false;
            };
            if !inner.extra.is_empty() || !inner.schedule.iter().any(|x| x.value == body) {
                return false;
            }
            if !guards_are_safe(inner, col, axes) {
                return false;
            }
            stack.push(child_ix);
        }
    }
    true
}

impl Pass for AttachProduct {
    type Input = ScopedSchedule<Flow>;
    type Output = Self::Input;
    fn run(self, mut scoped: Self::Input) -> Result<Self::Output, CompileError> {
        // Factoring may have moved the reduction outside the column loop.
        // A merged guard must never speculate a memory access.
        scoped.product = self.0.filter(|product| {
            let (source, start, end) = product.domain();
            // Find the column scope holding the primary tiled fold.
            let Some(col_ix) = scoped.folds.iter().enumerate().find_map(|(j, f)| {
                let has_write = f
                    .schedule
                    .iter()
                    .any(|d| matches!(d.op, ScheduledOp::Write { .. }));
                let has_primary = f.schedule.iter().any(|d| match d.op {
                    ScheduledOp::Reduce {
                        looping: Looping::Fold(fold, _),
                        lo,
                        hi,
                        ..
                    } => fold == source && lo.lit() == Some(start) && hi.lit() == Some(end),
                    _ => false,
                });
                (has_write && has_primary).then_some(j)
            }) else {
                return false;
            };
            let col = &scoped.folds[col_ix];
            let Some((row_binder, col_binder)) = col.schedule.iter().find_map(|d| match d.op {
                ScheduledOp::Write {
                    axes: [col, row], ..
                } => Some((row, col)),
                _ => None,
            }) else {
                return false;
            };
            let row_factor = product.axis_factor(1);
            if row_factor > 1 {
                let Scope::Fold(row_j) = col.parent else {
                    return false;
                };
                let row_scope = &scoped.folds[row_j];
                if !row_scope.analysis.arms.is_empty()
                    || row_scope.analysis.narrow.is_some()
                    || col.analysis.narrow.is_some()
                {
                    return false;
                }
                let parent_schedule = match row_scope.parent {
                    Scope::Body => &scoped.body.schedule,
                    Scope::Fold(k) => &scoped.folds[k].schedule,
                };
                let row_ok = parent_schedule.iter().any(|d| match d.op {
                    ScheduledOp::Reduce {
                        looping: Looping::Sweep { binder, .. },
                        lo,
                        hi,
                        ..
                    } if binder == row_binder => {
                        let trips = Looping::Sweep { binder, stride: 1 }
                            .range(lo, hi)
                            .map(|r| r.trips);
                        trips.is_some_and(|t| t.is_multiple_of(u64::from(row_factor)))
                    }
                    _ => false,
                });
                if !row_ok {
                    return false;
                }
            }
            let axes = TiledAxes {
                col: col_binder,
                row: (row_factor > 1).then_some(row_binder),
            };
            folds_in_tile_are_safe(&scoped, col_ix, axes)
        });
        Ok(scoped)
    }
}
