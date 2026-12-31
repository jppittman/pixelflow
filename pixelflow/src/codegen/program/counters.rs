//! Choose the counter once, on a finished schedule. An unknown bound,
//! an inexact step, or a joint product latch has no second representation.

use super::{Def, Flow, Looping, ScheduledOp, ScopedSchedule};
use crate::codegen::error::CompileError;
use crate::codegen::pass::Pass;
use crate::ir::fold::Binder;
use crate::search::egraph::decision::{SearchModel, induction};

/// Price the two legal representations of an exact reduction counter.
pub(crate) struct PriceCounters<'a>(pub(crate) &'a SearchModel);

impl Pass for PriceCounters<'_> {
    type Input = ScopedSchedule<Flow>;
    type Output = Self::Input;
    fn run(self, mut nest: Self::Input) -> Result<Self::Output, CompileError> {
        if nest.product.is_some() {
            return Ok(nest);
        }
        let decisions = super::focus::Decisions::new(self.0, &nest);
        for j in 0..nest.folds.len() {
            let body = &nest.folds[j];
            let (parent, _, _) = nest.at(body.parent);
            let def = parent
                .iter()
                .find(|def| def.value == body.reduce)
                .expect("surviving fold must have a definition in its parent");
            let ScheduledOp::Reduce {
                looping, lo, hi, ..
            } = def.op
            else {
                panic!("fold opened by a non-reduction");
            };
            let Looping::Fold(fold, _) = looping else {
                // Lattice sweeps always count indices.
                continue;
            };
            // KnownRange validates both endpoints through 2^24. With
            // a unit step we reach the end exactly in either domain.
            let Some(range) = looping.range(lo, hi) else {
                continue;
            };
            if range.stride == 1 && !range.empty {
                let inputs = induction_inputs(&body.schedule, fold.binder(), range.trips);
                let index = decisions.at("counter", body.reduce).index_counter(inputs);
                nest.folds[j].analysis.index_counter = index;
            }
        }
        Ok(nest)
    }
}

/// The local work affected by changing a reduction counter. Count
/// definitions and direct loads in this scope only. Descendant reductions
/// have their own trip counts and may shadow this binder.
fn induction_inputs(schedule: &[Def], binder: Binder, trips: u64) -> induction::Inputs {
    let mut names = alloc::collections::BTreeSet::new();
    let mut loads = 0_u128;
    for d in schedule {
        match d.op {
            ScheduledOp::Var(b) if b == binder => {
                assert!(names.insert(d.value), "binder defined twice");
            }
            ScheduledOp::Broadcast(index, _) | ScheduledOp::TableRow(index, _)
                if names.contains(&index) =>
            {
                loads += 1
            }
            _ => {}
        }
    }
    let trips = u128::from(trips);
    induction::Inputs {
        setup: 1,
        trips,
        samples: trips * names.len() as u128,
        addresses: trips * loads,
    }
}
