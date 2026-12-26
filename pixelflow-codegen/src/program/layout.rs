//! The blocks of a scope: which arms are skipped by a branch, and where each
//! sits among the scope's values.
//!
//! **What gets a block.** An arm region that owns a value of this scope
//! (`ownership`; an `If` nested in it is one). A single arm is
//! skipped when no lane selects it, however little it holds. Where its mask
//! was computed does not matter, since selection reads the mask from whichever
//! enclosing scope defined it. An arm with nothing of its own has no block.
//! Selection prices additional union guards after adjacent definitions
//! have been grouped, so each block pays for one predicate and branch.
//!
//! **Where a block goes.** Sibling selects can share an arm region even
//! when a later sibling depends on an earlier result. Flush the region's
//! pending work before each consumer. A definition is emitted once, after
//! its inputs and any predicates needed for a union. Later siblings reuse the result
//! under the same guard. A skipped block leaves only values those siblings
//! also skip or mask out.
//!
//! Selection walks the [`Flow`]; the schedule itself is never reordered.

use alloc::vec::Vec;

use crate::error::CompileError;
use crate::pass::Pass;
use crate::program::ownership::Ownership;
use crate::program::{ArmBlock, Def, Flow, Guard, Item, ScopedSchedule};

/// Every scope's [`Flow`], from its [`Ownership`]: the last stage before
/// selection, which walks what it makes.
pub(crate) struct Layout;

impl Pass for Layout {
    type Input = ScopedSchedule<Ownership>;
    type Output = ScopedSchedule<Flow>;

    fn run(self, owned: ScopedSchedule<Ownership>) -> Result<ScopedSchedule<Flow>, CompileError> {
        Ok(owned.analyze(|nest, scope| {
            let (schedule, _, own) = nest.at(scope);
            Flow::of(schedule, own)
        }))
    }
}

impl Flow {
    /// The flow of `schedule`, from the ownership of its values.
    fn of(schedule: &[Def], own: &Ownership) -> Self {
        let mut items = alloc::vec![Vec::new(); own.region_count()];
        let mut arms = Vec::new();
        let mut pending = own.arms().iter().peekable();
        for slot in 0..schedule.len() {
            let pos = match own.unions.order.as_slice() {
                [] => slot,
                order => order[slot],
            };
            let here = own.region_of(pos).0;
            while let Some(arm) = pending.next_if(|arm| arm.at == pos) {
                let work = core::mem::take(&mut items[arm.region.0]);
                if work.is_empty() {
                    continue;
                }
                items[here].push(Item::Arm(arms.len()));
                arms.push(ArmBlock {
                    guard: Guard::Edge(arm.mask, arm.arm),
                    items: work,
                });
            }
            let Some(paths) = own.unions.guards.get(&pos) else {
                items[here].push(Item::Def(pos));
                continue;
            };
            if let Some(&Item::Arm(index)) = items[here].last()
                && let Guard::Any(previous) = &arms[index].guard
                && previous == paths
            {
                arms[index].items.push(Item::Def(pos));
                continue;
            }
            items[here].push(Item::Arm(arms.len()));
            arms.push(ArmBlock {
                guard: Guard::Any(paths.clone()),
                items: alloc::vec![Item::Def(pos)],
            });
        }
        assert!(pending.next().is_none(), "every arm is spliced at its If");
        let mut blocks = items.into_iter();
        let items = blocks.next().expect("the scope is block 0");
        assert!(blocks.all(|block| block.is_empty()), "unconsumed arm work");
        Self {
            items,
            arms,
            narrow: None,
            index_counter: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::ownership::FoldReads;
    use crate::program::{IfArm, ScheduledOp, ValueId as V, Variance};

    fn flow(ops: impl IntoIterator<Item = ScheduledOp>) -> Flow {
        let schedule: Vec<_> = ops
            .into_iter()
            .zip(0..)
            .map(|(op, id)| Def {
                value: V(id),
                op,
                variance: Variance::X,
            })
            .collect();
        Flow::of(&schedule, &Ownership::of(&schedule, &FoldReads::new()))
    }

    #[test]
    fn siblings_share_one_guard_for_their_common_and_exclusive_work() {
        use ScheduledOp::{Gather, If, MulAdd};
        let mask = V(10);
        let f = flow([
            Gather(V(11), V(12)),
            MulAdd(V(0), V(13), V(14)),
            MulAdd(V(0), V(15), V(16)),
            If(mask, V(1), V(14)),
            If(mask, V(2), V(16)),
        ]);
        assert!(matches!(
            f.items[..],
            [Item::Arm(0), Item::Def(3), Item::Def(4)]
        ));
        assert_eq!(f.arms.len(), 1);
        assert_eq!(f.arms[0].guard, Guard::Edge(mask, IfArm::True));
        assert!(matches!(
            f.arms[0].items[..],
            [Item::Def(0), Item::Def(1), Item::Def(2)]
        ));
    }

    /// A table op read under two different masks runs when either is live,
    /// as every other pure op does, and not on every batch.
    #[test]
    fn a_table_op_two_masks_read_is_guarded_by_either() {
        use ScheduledOp::{If, Popcount, Shuffle, TableRow};
        for op in [
            Popcount(V(11)),
            Shuffle(V(11), V(12)),
            TableRow(V(11), V(12)),
        ] {
            let f = flow([op.clone(), If(V(20), V(0), V(13)), If(V(21), V(0), V(14))]);
            assert!(
                matches!(f.items[..], [Item::Arm(0), Item::Def(1), Item::Def(2)]),
                "{op:?}"
            );
            let Guard::Any(paths) = &f.arms[0].guard else {
                panic!("{op:?} is guarded by one mask");
            };
            assert_eq!(paths.len(), 2, "{op:?}");
        }
    }

    #[test]
    fn shared_read_uses_the_first_visible_mask_on_each_nested_path() {
        use ScheduledOp::{Gather, If, Popcount};
        let f = flow([
            Gather(V(11), V(12)),
            Popcount(V(0)),
            If(V(20), V(1), V(22)),
            If(V(21), V(2), V(23)),
            Popcount(V(0)),
            If(V(24), V(25), V(4)),
            If(V(26), V(27), V(5)),
        ]);
        let [Item::Arm(id), ..] = f.items[..] else {
            panic!("the gather must be guarded before either consumer")
        };
        assert!(matches!(f.arms[id].items[..], [Item::Def(0)]));
        let Guard::Any(paths) = &f.arms[id].guard else {
            panic!("the first guard must cover both paths")
        };
        assert_eq!(
            paths.as_ref(),
            &[(V(21), IfArm::True), (V(26), IfArm::False)].into()
        );
    }

    #[test]
    fn nested_guard_cannot_skip_a_read_needed_to_decide_its_mask() {
        use ScheduledOp::{Gather, If, Popcount};
        let f = flow([
            Gather(V(11), V(12)),
            Popcount(V(0)),
            Popcount(V(0)),
            If(V(20), V(2), V(21)),
            If(V(1), V(3), V(22)),
            Popcount(V(0)),
            If(V(24), V(25), V(5)),
            If(V(26), V(27), V(6)),
        ]);
        assert!(matches!(f.items[..], [Item::Def(0), Item::Def(1), ..]));
    }

    #[test]
    fn later_sibling_can_depend_on_the_first_select() {
        use ScheduledOp::{Gather, If, MulAdd};
        let mask = V(10);
        let f = flow([
            Gather(V(11), V(12)),
            If(mask, V(13), V(0)),
            MulAdd(V(0), V(1), V(14)),
            If(mask, V(1), V(2)),
        ]);
        assert!(matches!(
            f.items[..],
            [Item::Arm(0), Item::Def(1), Item::Arm(1), Item::Def(3)]
        ));
        assert!(
            f.arms
                .iter()
                .all(|arm| arm.guard == Guard::Edge(mask, IfArm::False))
        );
        assert!(matches!(f.arms[0].items[..], [Item::Def(0)]));
        assert!(matches!(f.arms[1].items[..], [Item::Def(2)]));
    }

    #[test]
    fn opposite_polarities_and_different_parents_keep_shared_reads_live() {
        use ScheduledOp::{Gather, If};
        let mask = V(10);
        let opposite = flow([
            Gather(V(11), V(12)),
            If(mask, V(0), V(13)),
            If(mask, V(14), V(0)),
        ]);
        assert!(opposite.arms.is_empty());
        let nested = flow([
            Gather(V(11), V(12)),
            If(mask, V(0), V(13)),
            If(mask, V(0), V(14)),
            If(V(15), V(1), V(2)),
        ]);
        assert!(matches!(
            nested.items[..],
            [Item::Def(0), Item::Arm(_), Item::Arm(_), Item::Def(3)]
        ));
    }
}
