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
                        looping: Looping::Fold(fold),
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
            let Some(binder) = col.schedule.iter().find_map(|d| match d.op {
                ScheduledOp::Write { col, .. } => Some(col),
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
            // Product guards can share a broadcast only if its address
            // and the guards inside the reduction agree across vectors.
            let guarded_read =
                |item: &Item| matches!(*item, Item::Def(at) if reads_a_table(&col.schedule[at].op));
            if col
                .analysis
                .arms
                .iter()
                .any(|arm| arm.items.iter().any(guarded_read))
            {
                return false;
            }
            if !inner.schedule.iter().any(|d| reads_a_table(&d.op)) {
                return true;
            }
            inner.schedule.iter().all(|d| match &d.op {
                ScheduledOp::Gather(..)
                | ScheduledOp::Gather2D(..)
                | ScheduledOp::LoadContiguous(..) => false,
                op => !reads_a_table(op) || d.variance.is_invariant_in(binder.var()),
            }) && inner.analysis.arms.iter().all(|arm| {
                let invariant = |mask| {
                    inner
                        .schedule
                        .iter()
                        .chain(&col.schedule)
                        .find(|d| d.value == mask)
                        .is_none_or(|d| d.variance.is_invariant_in(binder.var()))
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
