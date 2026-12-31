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

use crate::codegen::error::CompileError;
use crate::codegen::pass::Pass;
use crate::codegen::program::ownership::Ownership;
use crate::codegen::program::{
    ArmBlock, Def, Flow, Guard, Item, ScheduledOp, ScopedSchedule, UseKind, all_operands,
};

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
        // Flat straight-line segment ids for each open region queue and each
        // demand-union arm block. Any flushed arm or loop splits a segment so
        // `UseKind::SingleLocal` holds only when a def and its sole consumer
        // sit in the exact same flat block segment.
        let mut region_seg: Vec<u32> = (0..own.region_count() as u32).collect();
        let mut arm_seg: Vec<u32> = Vec::new();
        let mut next_seg = own.region_count() as u32;
        let mut seg_of = alloc::vec![u32::MAX; schedule.len()];
        let mut use_kind = alloc::vec![UseKind::Shared; schedule.len()];
        let mut bump = || {
            let seg = next_seg;
            next_seg += 1;
            seg
        };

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
                arm_seg.push(0);
                // Split both the enclosing region (around the branch) and the
                // flushed arm region (so later sibling flushes start fresh).
                region_seg[here] = bump();
                region_seg[arm.region.0] = bump();
            }
            let active_seg = if let Some(paths) = own.unions.guards.get(&pos) {
                if let Some(&Item::Arm(index)) = items[here].last()
                    && let Guard::Any(previous) = &arms[index].guard
                    && previous == paths
                {
                    arms[index].items.push(Item::Def(pos));
                    &mut arm_seg[index]
                } else {
                    region_seg[here] = bump();
                    let union_seg = bump();
                    items[here].push(Item::Arm(arms.len()));
                    arms.push(ArmBlock {
                        guard: Guard::Any(paths.clone()),
                        items: alloc::vec![Item::Def(pos)],
                    });
                    arm_seg.push(union_seg);
                    arm_seg.last_mut().expect("just pushed")
                }
            } else {
                items[here].push(Item::Def(pos));
                &mut region_seg[here]
            };

            let seg = *active_seg;
            for value in all_operands(&schedule[pos].op) {
                if let Some(def_pos) = own.position(value)
                    && own.sole_reader(def_pos) == Some(pos)
                    && seg_of[def_pos] == seg
                {
                    use_kind[def_pos] = UseKind::SingleLocal;
                }
            }
            seg_of[pos] = seg;
            if matches!(schedule[pos].op, ScheduledOp::Reduce { .. }) {
                *active_seg = bump();
            }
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
            use_kind,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::program::ownership::FoldReads;
    use crate::codegen::program::{IfArm, ScheduledOp, ValueId as V, Variance};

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

    #[test]
    fn use_kind_marks_single_flat_block_consumers_and_keeps_boundaries_shared() {
        use crate::codegen::program::{BinaryOp, CompareOp, Looping, UnaryOp};
        use crate::ir::fold::{Binder, Bound, Fold, Monoid};
        use ScheduledOp::{Binary, Compare, Gather, If, MulAdd, Reduce, Unary, Write};

        // 1. Straight-line single consumer -> SingleLocal; duplicate operand,
        //    multiple readers, or Write -> Shared.
        let straight = flow([
            Binary(BinaryOp::Sub, V(10), V(11)), // 0: sole reader is 1 -> SingleLocal
            Unary(UnaryOp::Abs, V(0)),           // 1: sole reader is 2 (Write) -> Shared
            Write {
                row: Binder::from_slot(0).unwrap(),
                col: Binder::from_slot(1).unwrap(),
                lane: Binder::from_slot(2).unwrap(),
                lanes: 4,
                value: V(1),
            },
            Unary(UnaryOp::Abs, V(10)), // 3: read twice by 4 -> Shared
            Binary(BinaryOp::Mul, V(3), V(3)), // 4: 0 readers -> Shared
            Unary(UnaryOp::Abs, V(11)), // 5: read by 6 and 7 -> Shared
            Binary(BinaryOp::Add, V(5), V(10)), // 6
            Binary(BinaryOp::Add, V(5), V(11)), // 7
        ]);
        assert_eq!(straight.use_kind(0), UseKind::SingleLocal);
        assert_eq!(straight.use_kind(1), UseKind::Shared);
        assert_eq!(straight.use_kind(3), UseKind::Shared);
        assert_eq!(straight.use_kind(4), UseKind::Shared);
        assert_eq!(straight.use_kind(5), UseKind::Shared);

        // 2. Def and sole consumer inside the same If arm -> SingleLocal;
        //    def consumed directly by If (arm or mask) -> Shared;
        //    def before an ArmBlock whose sole consumer is after it -> Shared.
        let arms = flow([
            Binary(BinaryOp::Sub, V(10), V(11)), // 0: in outer before Arm, read at 5 after Arm -> Shared
            Binary(BinaryOp::Sub, V(12), V(13)), // 1: inside True arm, sole reader is 2 in same Arm -> SingleLocal
            Unary(UnaryOp::Abs, V(1)),           // 2: inside True arm, read by If(4) -> Shared
            Compare(CompareOp::Gt, V(10), V(11)), // 3: mask of If(4) -> Shared
            If(V(3), V(2), V(14)),               // 4: flushes True arm [1, 2]
            Unary(UnaryOp::Abs, V(0)),           // 5: outer after Arm
        ]);
        assert_eq!(arms.use_kind(0), UseKind::Shared);
        assert_eq!(arms.use_kind(1), UseKind::SingleLocal);
        assert_eq!(arms.use_kind(2), UseKind::Shared);
        assert_eq!(arms.use_kind(3), UseKind::Shared);

        // 3. Sibling Ifs sharing one mask: def in first flush, sole consumer in
        //    second flush -> Shared (different ArmBlocks!).
        let mask = V(20);
        let sibling_flushes = flow([
            Binary(BinaryOp::Sub, V(10), V(11)), // 0: False(mask), flushed in Arm 0
            If(mask, V(12), V(0)),               // 1: reads 0 -> Shared anyway; test indirect!
            MulAdd(V(0), V(1), V(13)),           // 2
            If(mask, V(1), V(2)),                // 3
        ]);
        assert_eq!(sibling_flushes.use_kind(0), UseKind::Shared);

        // Same region, two flushes, single reader ONLY in second flush:
        // pos 0 is flushed into Arm 0 before pos 2 (first If on mask), while
        // pos 3 (sole reader of 0) is flushed into Arm 1 before pos 4 (second If).
        let split_sibling = flow([
            Binary(BinaryOp::Sub, V(10), V(11)), // 0: False(mask), flushed in Arm 0
            Gather(V(12), V(13)),                // 1: False(mask), read by If 2
            If(mask, V(14), V(1)),               // 2: flushes Arm 0 = [0, 1]
            Unary(UnaryOp::Abs, V(0)),           // 3: False(mask), flushed in Arm 1
            If(mask, V(15), V(3)),               // 4: flushes Arm 1 = [3]
        ]);
        assert_eq!(split_sibling.use_kind(0), UseKind::Shared);

        // 4. FoldReads and intervening Reduce split flat segments -> Shared.
        let fold = Fold::new(Binder::from_slot(0).unwrap(), Binder::from_slot(1).unwrap());
        let schedule: Vec<_> = [
            Binary(BinaryOp::Sub, V(10), V(11)), // 0: read across Reduce(2) by 3 -> Shared
            Unary(UnaryOp::Abs, V(12)),          // 1: read by FoldReads of Reduce(2) -> Shared
            Reduce {
                looping: Looping::Fold(fold, V(98)),
                lo: Bound::Lit(0),
                hi: Bound::Lit(4),
                body: V(99),
            },
            Unary(UnaryOp::Abs, V(0)), // 3: after Reduce(2)
        ]
        .into_iter()
        .zip(0..)
        .map(|(op, id)| Def {
            value: V(id),
            op,
            variance: Variance::X,
        })
        .collect();
        let mut folds = FoldReads::new();
        folds.insert(V(2), alloc::vec![V(1)]);
        let with_fold = Flow::of(&schedule, &Ownership::of(&schedule, &folds));
        assert_eq!(with_fold.use_kind(0), UseKind::Shared);
        assert_eq!(with_fold.use_kind(1), UseKind::Shared);
    }
}
