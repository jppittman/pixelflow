//! Check that a chosen reduction can still share work after guard placement.
use super::{CompileError, Pass};
use crate::codegen::program::{Flow, Item, Looping, ScheduledOp, Scope, ScopedSchedule};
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

impl Pass for AttachProduct {
    type Input = ScopedSchedule<Flow>;
    type Output = Self::Input;
    fn run(self, mut scoped: Self::Input) -> Result<Self::Output, CompileError> {
        // Factoring may have moved the reduction outside the column loop.
        // A merged guard must never speculate a memory access.
        scoped.product = self.0.filter(|product| {
            let mut reductions = scoped.folds.iter().enumerate().flat_map(|(j, f)| {
                f.schedule.iter().filter_map(move |d| match d.op {
                    ScheduledOp::Reduce {
                        looping: Looping::Fold(fold, _),
                        lo,
                        hi,
                        body,
                    } => Some((j, d.value, fold, lo, hi, body)),
                    _ => None,
                })
            });
            let Some((j, value, fold, lo, hi, body)) = reductions.next() else {
                return false;
            };
            let (source, start, end) = product.domain();
            if reductions.next().is_some()
                || source != fold
                || lo.lit() != Some(start)
                || hi.lit() != Some(end)
            {
                return false;
            }
            let col = &scoped.folds[j];
            let Some((row_binder, col_binder)) = col.schedule.iter().find_map(|d| match d.op {
                ScheduledOp::Write { row, col, .. } => Some((row, col)),
                _ => None,
            }) else {
                return false;
            };
            let inner = scoped
                .folds
                .iter()
                .find(|f| f.parent == Scope::Fold(j) && f.contains(value))
                .expect("reduction scope");
            if !inner.extra.is_empty() || !inner.schedule.iter().any(|d| d.value == body) {
                return false;
            }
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
                let row_ok = parent_schedule
                    .iter()
                    .any(|d| match d.op {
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
            // Product guards can share a table read only if its guard does not
            // speculate across tiled components. Unguarded reads are always safe.
            let guarded_read = |schedule: &[crate::codegen::program::Def], item: &Item| {
                matches!(*item, Item::Def(at) if reads_a_table(&schedule[at].op))
            };
            if col
                .analysis
                .arms
                .iter()
                .any(|arm| arm.items.iter().any(|it| guarded_read(&col.schedule, it)))
            {
                return false;
            }
            if inner.analysis.arms.is_empty() {
                return true;
            }
            let has_guarded_inner_read = inner
                .analysis
                .arms
                .iter()
                .any(|arm| arm.items.iter().any(|it| guarded_read(&inner.schedule, it)));
            if !has_guarded_inner_read {
                return true;
            }
            let invariant_axes = |v: crate::ir::Variance| {
                v.is_invariant_in(col_binder.var())
                    && (row_factor == 1 || v.is_invariant_in(row_binder.var()))
            };
            inner.schedule.iter().all(|d| match &d.op {
                ScheduledOp::Gather(..)
                | ScheduledOp::Gather2D(..)
                | ScheduledOp::LoadContiguous(..) => false,
                op => !reads_a_table(op) || invariant_axes(d.variance),
            }) && inner.analysis.arms.iter().all(|arm| {
                let invariant = |mask| {
                    inner
                        .schedule
                        .iter()
                        .chain(&col.schedule)
                        .find(|d| d.value == mask)
                        .is_none_or(|d| invariant_axes(d.variance))
                };
                match &arm.guard {
                    crate::codegen::program::Guard::Edge(mask, _) => invariant(*mask),
                    crate::codegen::program::Guard::Any(paths) => {
                        paths.keys().copied().all(invariant)
                    }
                }
            })
        });
        Ok(scoped)
    }
}
