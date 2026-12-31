//! Share an edge test across successive flushes of one region.
//!
//! A later block may move to the end of an earlier sibling on the same
//! edge if its inputs are available there and no effect is
//! crossed. The original order witnesses availability. Moving a producer
//! earlier cannot invalidate that witness. No path condition changes.

use super::focus::Decisions;
use super::ownership::{FoldReads, Positions, reads};
use super::{
    ArmBlock, Def, Flow, Guard, Item, Looping, ScheduledOp, Scope, ScopedSchedule, ValueId,
};
use crate::codegen::error::CompileError;
use crate::codegen::pass::Pass;
use crate::search::egraph::decision::{SearchModel, guards};
use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap};
use alloc::vec::Vec;

pub(crate) struct JoinGuards<'a>(pub(crate) &'a SearchModel);

impl Pass for JoinGuards<'_> {
    type Input = ScopedSchedule<Flow>;
    type Output = Self::Input;

    fn run(self, mut nest: Self::Input) -> Result<Self::Output, CompileError> {
        if !self.0.has_focus() && !self.0.consider_guard_joins() {
            return Ok(nest);
        }
        let decisions = Decisions::new(self.0, &nest);
        for scope in core::iter::once(Scope::Body).chain((0..nest.folds.len()).map(Scope::Fold)) {
            let (_, _, flow) = nest.at(scope);
            if !repeated(flow) {
                continue;
            }
            let opened = nest.opened(scope);
            let (flow, defs) = match scope {
                Scope::Body => (&mut nest.body.analysis, &nest.body.schedule),
                Scope::Fold(j) => {
                    let fold = &mut nest.folds[j];
                    (&mut fold.analysis, &fold.schedule)
                }
            };
            decisions.join(flow, defs, &opened);
        }
        Ok(nest)
    }
}

fn repeated(flow: &Flow) -> bool {
    let mut seen = BTreeSet::new();
    flow.arms.len() > 1
        && flow
            .arms
            .iter()
            .any(|arm| matches!(arm.guard, Guard::Edge(mask, arm) if !seen.insert((mask, arm))))
}

/// All positions count completed definitions in execution order, including
/// those of nested arms. A block cannot be placed before `ready`.
#[derive(Clone, Copy, Default)]
struct Span {
    start: usize,
    end: usize,
    ready: usize,
}

fn spans(flow: &Flow, defs: &[Def], folds: &FoldReads) -> Vec<Span> {
    let positions = Positions::of(defs);
    let mut spans = alloc::vec![Span::default(); flow.arms.len()];
    let mut order = alloc::vec![0; defs.len()];
    let mut stack = alloc::vec![(flow.items.iter(), None::<usize>, BinaryHeap::new())];
    let (mut time, mut barrier) = (0, 0);
    while let Some((items, block, sources)) = stack.last_mut() {
        let Some(&item) = items.next() else {
            let (_, block, mut inputs) = stack.pop().expect("open layout block");
            let Some(index) = block else { break };
            let span = &mut spans[index];
            span.end = time;
            // A nested arm can read values local to its parent. Discard
            // them as the arm closes over those definitions. Meld heaps
            // instead of walking all ancestors on every operand.
            while inputs.peek().is_some_and(|&pos| pos > span.start) {
                inputs.pop();
            }
            span.ready = inputs.peek().copied().unwrap_or(0).max(barrier);
            if let Some((_, Some(_), caller)) = stack.last_mut() {
                caller.append(&mut inputs);
            }
            continue;
        };
        let read = |value: ValueId, into: &mut BinaryHeap<usize>| {
            if let Some(slot) = positions.get(value) {
                let at = order[slot];
                assert_ne!(at, 0, "input {value:?} must precede its use");
                into.push(at);
            }
            // An enclosing scope supplies every other input.
        };
        match item {
            Item::Arm(i) => {
                let child = &flow.arms[i];
                let mut inputs = BinaryHeap::new();
                match &child.guard {
                    Guard::Edge(mask, _) => read(*mask, &mut inputs),
                    Guard::Any(paths) => paths.keys().for_each(|&v| read(v, &mut inputs)),
                }
                spans[i].start = time;
                stack.push((child.items.iter(), Some(i), inputs));
            }
            Item::Def(pos) => {
                let def = &defs[pos];
                if block.is_some() {
                    reads(folds, def).for_each(|v| read(v, sources));
                }
                assert_eq!(order[pos], 0, "definition scheduled twice");
                time += 1;
                order[pos] = time;
                if matches!(
                    def.op,
                    ScheduledOp::Write { .. }
                        | ScheduledOp::Seq(..)
                        | ScheduledOp::Reduce {
                            looping: Looping::Sweep { .. },
                            ..
                        }
                ) {
                    // Also prevents moving the block that contains the effect.
                    barrier = time;
                }
            }
        }
    }
    assert_eq!(time, defs.len(), "every definition must be scheduled");
    spans
}

struct Layout<'a> {
    output: &'a mut Vec<ArmBlock>,
    spans: Vec<Span>,
    model: &'a Decisions<'a>,
}

impl Layout<'_> {
    /// Retain the original end of each earlier arm even after appending work.
    /// No input defined in the gap can thereby appear available by accident.
    fn siblings(&mut self, items: &mut Vec<Item>, children: &mut [Option<ArmBlock>]) {
        let mut seen = BTreeMap::<_, (usize, usize)>::new();
        items.retain_mut(|item| {
            let Item::Arm(index) = item else { return true };
            let mut arm = children[*index].take().expect("each arm has one parent");
            if let Guard::Edge(mask, polarity) = arm.guard {
                let later = self.spans[*index];
                if let Some(&(end, target)) = seen.get(&(mask, polarity)) {
                    assert!(end <= later.start, "overlapping siblings");
                    if end >= later.ready {
                        let gap = (later.start - end) as u128;
                        let definitions = (later.end - later.start) as u128;
                        if self.model.at("guard", mask).join_guards(guards::Inputs {
                            tests: 1,
                            gap,
                            definitions,
                            pressure: gap * definitions,
                        }) {
                            self.output[target].items.append(&mut arm.items);
                            return false;
                        }
                    }
                }
                seen.insert((mask, polarity), (later.end, self.output.len()));
            }
            *index = self.output.len();
            self.output.push(arm);
            true
        });
    }
}

#[cfg(test)]
impl JoinGuards<'_> {
    fn join(&self, flow: &mut Flow, defs: &[Def], folds: &FoldReads) {
        Decisions::isolated(self.0, defs).join(flow, defs, folds);
    }
}

impl Decisions<'_> {
    fn join(&self, flow: &mut Flow, defs: &[Def], folds: &FoldReads) {
        let spans = spans(flow, defs, folds);
        // Layout flushes children before parents. Rebuild that compact order
        // while consuming each arm once, including children of moved blocks.
        let mut arms: Vec<_> = flow.arms.drain(..).map(Some).collect();
        let mut layout = Layout {
            output: &mut flow.arms,
            spans,
            model: self,
        };
        for i in 0..arms.len() {
            let (children, parent) = arms.split_at_mut(i);
            let arm = parent[0].as_mut().expect("child before parent");
            layout.siblings(&mut arm.items, children);
        }
        layout.siblings(&mut flow.items, &mut arms);
        assert!(
            arms.iter().all(Option::is_none),
            "unreachable guarded block"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::program::{
        IfArm::{False, True},
        ValueId as V, Variance,
    };
    use alloc::vec;

    fn value(id: u64) -> Def {
        Def {
            value: V(id),
            variance: Variance::X,
            op: ScheduledOp::MulAdd(V(40), V(50), V(60)),
        }
    }

    fn pair() -> Flow {
        let mut flow = Flow::default();
        flow.items
            .extend([Item::Arm(0), Item::Def(1), Item::Arm(1)]);
        flow.arms.extend([0, 2].map(|pos| ArmBlock {
            guard: Guard::Edge(V(20), True),
            items: vec![Item::Def(pos)],
        }));
        flow
    }

    fn price() -> SearchModel {
        SearchModel::default()
            .reweighted([(("guards.separate", "tests"), 1)])
            .unwrap()
    }

    #[test]
    fn mask_operand_order_controls_the_guard_join() {
        use crate::codegen::program::CompareOp;
        use crate::ir::Lit;
        let model = SearchModel::default().with_fixed_focus(|scope, probe| {
            if scope == "guard" && probe(&[0]) == Some(1) && probe(&[1]) == Some(0x50b) {
                return vec![(("guards.separate", "tests"), 1)];
            }
            vec![]
        });
        let defs = [value(0), value(1), value(2)];
        for (a, b, count) in [(V(3), V(4), 1), (V(4), V(3), 2)] {
            let mut flow = pair();
            let mut graph = [value(3), value(4), value(20)];
            graph[0].op = ScheduledOp::Const(Lit::Real(1.));
            graph[1].op = ScheduledOp::Lanes;
            graph[2].op = ScheduledOp::Compare(CompareOp::Lt, a, b);
            Decisions::isolated(&model, &graph).join(&mut flow, &defs, &FoldReads::new());
            assert_eq!(flow.arms.len(), count);
        }
    }

    #[test]
    fn legal_placement_still_needs_a_strict_win() {
        let defs = [value(0), value(1), value(2)];
        let mut flow = pair();
        let mut model = price();
        model.guards.together.pressure = 1;
        JoinGuards(&model).join(&mut flow, &defs, &FoldReads::new());
        assert_eq!(flow.arms.len(), 2);
        JoinGuards(&price()).join(&mut flow, &defs, &FoldReads::new());
        assert_eq!(flow.arms.len(), 1);
        assert!(matches!(
            flow.arms[0].items[..],
            [Item::Def(0), Item::Def(2)]
        ));
        assert!(matches!(flow.items[..], [Item::Arm(0), Item::Def(1)]));
    }

    #[test]
    fn inputs_effects_and_polarity_are_constraints_even_at_the_highest_price() {
        let mut model = price();
        model.guards.separate.tests = u32::MAX;
        for case in 0..6 {
            let mut flow = pair();
            let mut defs = [value(0), value(1), value(2)];
            let mut folds = FoldReads::new();
            match case {
                0 => defs[2].op = ScheduledOp::Gather(V(50), V(1)),
                1 => defs[2].op = ScheduledOp::Gather(V(1), V(50)),
                2 => {
                    folds.insert(V(2), vec![V(1)]);
                }
                3 => defs[1].op = ScheduledOp::Seq(V(50), V(60)),
                4 => defs[2].op = ScheduledOp::Seq(V(50), V(60)),
                5 => flow.arms[1].guard = Guard::Edge(V(20), False),
                _ => unreachable!(),
            }
            JoinGuards(&model).join(&mut flow, &defs, &folds);
            assert_eq!(flow.arms.len(), 2, "case {case}");
        }
    }

    #[test]
    fn a_nested_demand_mask_is_an_input_even_if_it_is_the_only_external_read() {
        let defs = [value(0), value(1), value(2), value(3)];
        for mask in [V(1), V(2)] {
            let mut flow = pair();
            let mut last = flow.arms.pop().unwrap();
            flow.arms.push(ArmBlock {
                guard: Guard::Any(BTreeMap::from([(mask, True)]).into()),
                items: vec![Item::Def(3)],
            });
            last.items.push(Item::Arm(1));
            flow.arms.push(last);
            flow.items[2] = Item::Arm(2);
            JoinGuards(&price()).join(&mut flow, &defs, &FoldReads::new());
            if mask == V(1) {
                assert_eq!(flow.arms.len(), 3);
            } else {
                assert_eq!(flow.arms.len(), 2);
                assert!(matches!(
                    flow.arms[1].items[..],
                    [Item::Def(0), Item::Def(2), Item::Arm(0)]
                ));
            }
        }
    }

    #[test]
    fn a_deep_chain_does_not_recurse_or_merge_across_parents() {
        let mut flow = Flow::default();
        let count = 16_384;
        let mut item = Item::Def(0);
        for i in 0..count {
            flow.arms.push(ArmBlock {
                guard: Guard::Edge(V(20), True),
                items: vec![item],
            });
            item = Item::Arm(i);
        }
        flow.items.push(item);
        JoinGuards(&price()).join(&mut flow, &[value(0)], &FoldReads::new());
        assert_eq!(flow.arms.len(), count);
    }
}
