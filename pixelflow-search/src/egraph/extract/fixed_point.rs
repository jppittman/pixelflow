//! The initial component worklist establishes an acyclic choice map. The
//! shared pass then admits an improvement only when it lowers the root key.
//! Every accepted change strictly decreases a key in a finite space.
use super::decision::{
    Group, Site, schedule,
    visit::{self, Sweep},
};
use super::{
    Candidate, CostFunction, ENode, Edit, Live, LiveTable, OpKind, Priced, Settlement, Settling,
    SharedPricer, StageRecorder, TieBreak, Work, incremental::Frontier,
};
use alloc::vec::Vec;

enum Goal {
    Component,
    Root(Live),
}

impl<S: Settling> Settlement<'_, S> {
    fn focus(&self, choice: Candidate) -> super::decision::focus::Local {
        let graph = self.problem.egraph();
        self.pricer
            .policy()
            .evaluator
            .candidate(graph, graph.node(self.problem.graph().node_id(choice)))
    }
    fn visit_priorities(&self, sweep: Sweep, len: usize, at: impl Fn(usize) -> Live) -> Vec<u128> {
        let graph = self.problem.graph();
        sweep.classes(self.pricer.policy(), len, |i| {
            let live = at(i);
            let price = self.best[live].expect("seeded class").0;
            (
                Group::of(graph.class(live)),
                visit::Inputs {
                    position: i as u128,
                    remaining: (len - i - 1) as u128,
                    members: graph.candidates(live).len() as u128,
                    work: price.cost.prior() as u128,
                    critical_path: price.critical_path as u128,
                },
                self.focus(self.chosen(live)),
            )
        })
    }

    fn trials(&self, sweep: Sweep, live: Live) -> visit::Order {
        let graph = self.problem.graph();
        let len = graph.candidates(live).len();
        sweep.members(
            self.pricer.policy(),
            Group::of(graph.class(live)),
            (0..len).map(|i| {
                let candidate = graph.candidate(live, i).expect("member position");
                let children = graph.children(candidate);
                (
                    visit::alternative::Inputs {
                        position: i as u128,
                        remaining: (len - i - 1) as u128,
                        operands: children.iter().map(|c| c.uses as u128).sum(),
                        dependencies: children.len() as u128,
                    },
                    self.focus(candidate),
                )
            }),
        )
    }

    pub(super) fn class_priorities(
        &self,
        classes: &[Live],
        site: fn(Group) -> Site,
        weights: schedule::Weights,
    ) -> Vec<u128> {
        let graph = self.problem.graph();
        let rows: Vec<_> = classes
            .iter()
            .enumerate()
            .map(|(position, &live)| {
                let (price, _) = self.best[live].expect("scheduled class has a quote");
                let input = schedule::Inputs {
                    position: position as u128,
                    remaining: (classes.len() - position - 1) as u128,
                    alternatives: graph.candidates(live).len() as u128,
                    dependencies: graph.children(self.chosen(live)).len() as u128,
                    work: price.cost.prior() as u128,
                    critical_path: price.critical_path as u128,
                };
                let which = site(Group::of(graph.class(live)));
                (
                    which,
                    input.row(),
                    self.focus(self.chosen(live))
                        .row(which, schedule::COLUMNS, weights.row()),
                )
            })
            .collect();
        self.pricer
            .policy()
            .evaluator
            .schedule(schedule::COLUMNS, &rows)
    }

    /// Rank a copy. The witness itself must stay in dependency order.
    fn visits(&self, classes: &[Live], sweep: Sweep) -> Vec<Live> {
        let policy = self.pricer.policy();
        let (site, weights): (fn(Group) -> Site, _) = match sweep {
            Sweep::Component => (Site::Component, policy.component),
            Sweep::Root => (Site::Revisit, policy.revisit),
        };
        // With no visit preference, the stock rows read only position
        // (component) or remaining (root), each a strict permutation.
        if !policy.evaluator.enabled() {
            match sweep {
                Sweep::Component
                    if policy.component_visit == visit::Weights::ZERO
                        && weights == schedule::Weights::FORWARD =>
                {
                    return classes.to_vec();
                }
                Sweep::Root
                    if policy.root_visit == visit::Weights::ZERO
                        && weights == schedule::Weights::BACKWARD =>
                {
                    return classes.iter().rev().copied().collect();
                }
                _ => {}
            }
        }
        let priorities = self.class_priorities(classes, site, weights);
        // Existing visit rows are primary. The root visit row indexes the
        // reverse projection. Use the new class priorities within ties.
        let len = classes.len();
        let index = |i| match sweep {
            Sweep::Component => i,
            Sweep::Root => len - 1 - i,
        };
        let visits = self.visit_priorities(sweep, len, |i| classes[index(i)]);
        let mut ranked: Vec<_> = (0..len).collect();
        ranked.sort_by_key(|&i| (visits[index(i)], priorities[i]));
        ranked.into_iter().map(|i| classes[i]).collect()
    }

    /// The initial queue compared all ready candidates. Start with the
    /// late ones. After a move, reconsider every alternative in the SCC.
    pub(super) fn converge(
        &mut self,
        order: &mut Vec<Live>,
        affected: &mut LiveTable<bool>,
    ) -> Option<()> {
        let graph = self.problem.graph();
        let mut first = true;
        'round: loop {
            for live in self.visits(order, Sweep::Component) {
                let (old, idx) = self.best[live].expect("component was seeded");
                for member in self.trials(Sweep::Component, live) {
                    let candidate = graph.candidate(live, member).expect("member position");
                    if candidate.idx() == idx || (first && self.waiting[graph.slot(candidate)] == 0)
                    {
                        continue;
                    }
                    let node = self.problem.egraph().node(graph.node_id(candidate));
                    // Only guards and fold scopes can discount an operand.
                    let discounted =
                        matches!(node, ENode::Reduce { .. }) || node.op() == Some(OpKind::If);
                    if graph.children(candidate).iter().any(|c| {
                        c.live == live
                            || (!S::Work::SIGNED && !discounted && {
                                let child = self.best[c.live].expect("priced child").0;
                                self.pricer
                                    .policy()
                                    .member_floor(child.cost.prior(), child.critical_path)
                                    >= old.key
                            })
                    }) {
                        continue;
                    }
                    let price = self.pricer.price(candidate, node);
                    if price.key < old.key && self.improve(candidate, price, order, affected)? {
                        first = false;
                        continue 'round;
                    }
                }
            }
            return Some(());
        }
    }

    pub(super) fn chosen(&self, live: Live) -> Candidate {
        self.problem
            .graph()
            .candidate(live, self.best[live].expect("priced class").1)
            .expect("priced node exists")
    }

    /// Moving a class to the end also moves all its chosen readers, in
    /// order. Taking an input from that suffix would close a cycle.
    fn improve(
        &mut self,
        candidate: Candidate,
        price: Priced<S::Work>,
        order: &mut Vec<Live>,
        affected: &mut LiveTable<bool>,
    ) -> Option<bool> {
        let graph = self.problem.graph();
        let mut readers = Vec::new();
        for &live in order.iter() {
            if live == candidate.live()
                || graph
                    .children(self.chosen(live))
                    .iter()
                    .any(|c| affected[c.live])
            {
                readers.push(live);
                affected[live] = true;
            }
        }
        let cyclic = graph.children(candidate).iter().any(|c| affected[c.live]);
        let accepted = !cyclic
            && self.reprice(
                Edit {
                    choice: candidate,
                    price,
                    readers: &readers,
                },
                Goal::Component,
            )?;
        if accepted {
            order.retain(|&live| !affected[live]);
            order.extend_from_slice(&readers);
        }
        for live in readers {
            affected[live] = false;
        }
        Some(accepted)
    }

    /// Operand order cannot affect an ordinary operation's work, variance,
    /// reach set or longest path. Keep the first such quote. Guards and
    /// folds have ordered scopes and must be priced individually.
    pub(super) fn alternatives(&self, live: Live) -> Vec<Candidate> {
        let graph = self.problem.graph();
        let original = self.chosen(live);
        let mut seen = alloc::collections::BTreeSet::new();
        let mut alternatives = Vec::new();
        let trials = self
            .trials(Sweep::Root, live)
            .map(|idx| graph.candidate(live, idx).expect("member position"));
        for candidate in core::iter::once(original).chain(trials) {
            if let ENode::Op { op, .. } = self.problem.egraph().node(graph.node_id(candidate))
                && !S::Work::SIGNED
                && *op != OpKind::If
            {
                let mut inputs: Vec<_> = graph.children(candidate).iter().map(|c| c.live).collect();
                inputs.sort_unstable();
                if !seen.insert((*op, inputs)) {
                    continue;
                }
            }
            if candidate != original {
                alternatives.push(candidate);
            }
        }
        alternatives
    }
}

impl<C: CostFunction, T: TieBreak, R: StageRecorder, W: Work>
    Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>
{
    /// Compare a member in the context of all the root's other uses. No
    /// class-local lower bound is valid here because even an expensive operand
    /// can already be paid for. No arena or intermediate term is built.
    pub(super) fn converge_root(&mut self, affected: &mut LiveTable<bool>) -> Option<()> {
        let graph = self.problem.graph();
        let root = graph.root_live();
        let mut active = graph.table(false);
        let mut todo = Vec::new();
        let mut stack = Vec::new();
        let mut readers = Vec::new();
        let mut outside = Vec::new();
        let mut history = None;
        let mut first = true;
        loop {
            // Project the chosen edges onto the root. Only readers in this
            // projection can affect the comparison. An accepted edit may
            // change the projection, so rebuild it before the next edit.
            todo.push(root);
            active[root] = true;
            let mut cursor = 0;
            while cursor < todo.len() {
                for child in graph.children(self.chosen(todo[cursor])) {
                    if !active[child.live] {
                        active[child.live] = true;
                        todo.push(child.live);
                    }
                }
                cursor += 1;
            }
            // Only classes with a choice can change the root. The initial
            // sweep already compared the root itself in its full context.
            let eligible: Vec<_> = todo
                .iter()
                .copied()
                .skip(usize::from(first))
                .filter(|&live| graph.candidate(live, 1).is_some())
                .collect();
            if eligible.is_empty() {
                return Some(());
            }
            let mut changed = false;
            let mut frontier = Frontier::new(self, &todo, history);
            let sites: Vec<_> = self
                .visits(&eligible, Sweep::Root)
                .into_iter()
                .filter_map(|live| {
                    let alternatives = frontier.remaining(self, live);
                    (!alternatives.is_empty()).then_some((live, alternatives))
                })
                .collect();
            if sites.is_empty() {
                return Some(());
            }
            let mut projection = frontier.schedule(self, &sites);
            'sweep: for batch in sites.chunks(projection.batch_size()) {
                projection.project(self, batch);
                for (lane, &(live, ref alternatives)) in batch.iter().enumerate() {
                    // Reverse postorder of chosen use edges. Include off-root
                    // readers for cycle detection, but refresh their cached facts
                    // only if the edit wins.
                    stack.push((live, false));
                    while let Some((id, exit)) = stack.pop() {
                        if exit {
                            if active[id] {
                                readers.push(id);
                            } else {
                                outside.push(id);
                            }
                        } else if !affected[id] {
                            affected[id] = true;
                            stack.push((id, true));
                            for parent in graph.parents(id) {
                                if self.chosen(parent.live()).idx() == parent.idx() {
                                    stack.push((parent.live(), false));
                                }
                            }
                        }
                    }
                    readers.reverse();
                    debug_assert_eq!(readers.last(), Some(&root));
                    for &candidate in alternatives {
                        if graph.children(candidate).iter().any(|c| affected[c.live]) {
                            continue;
                        }
                        let node = self.problem.egraph().node(graph.node_id(candidate));
                        let price = self.pricer.price(candidate, node);
                        // After one win the other lanes describe the old projection.
                        // Finish this class in its original order and rebuild on the next sweep.
                        let edit = Edit {
                            choice: candidate,
                            price,
                            readers: &readers,
                        };
                        let prediction = if changed {
                            None
                        } else {
                            self.trial(&mut projection, lane, edit)
                        };
                        if prediction == Some(false) {
                            continue;
                        }
                        let won = self.reprice(edit, Goal::Root(root))?;
                        assert!(
                            prediction.is_none_or(|expected| expected == won),
                            "incremental winner disagrees with settlement"
                        );
                        changed |= won;
                    }
                    if changed {
                        for &id in outside.iter().rev() {
                            let chosen = self.chosen(id);
                            let price = self
                                .pricer
                                .price(chosen, self.problem.egraph().node(graph.node_id(chosen)));
                            if !self.pricer.settle(chosen, price) {
                                return None;
                            }
                            self.best[id] = Some((price, chosen.idx()));
                        }
                    }
                    if changed && let Some(history) = &mut projection.frontier.history {
                        history.invalidate(readers.iter().chain(&outside).copied());
                    }
                    for id in readers.drain(..).chain(outside.drain(..)) {
                        affected[id] = false;
                    }
                    if changed {
                        break 'sweep;
                    }
                }
            }
            if !changed {
                return Some(());
            }
            first = false;
            history = projection.frontier.history;
            for id in todo.drain(..) {
                active[id] = false;
            }
        }
    }
}

impl<S: Settling> Settlement<'_, S> {
    /// Sharing, variance and literal fold bounds can change downstream.
    /// Rebuild from the changed class towards its readers. Merging their
    /// reach sets includes new work and drops a producer only on its last
    /// use. Rejected proposals restore the prior facts in that same order.
    fn reprice(
        &mut self,
        Edit {
            choice: candidate,
            price,
            readers,
        }: Edit<'_, S::Work>,
        goal: Goal,
    ) -> Option<bool> {
        let graph = self.problem.graph();
        let mut changes = Vec::with_capacity(readers.len());
        for &live in readers {
            let old = self.chosen(live);
            let before = self.best[live].expect("priced class").0;
            let (next, after) = if live == candidate.live() {
                (candidate, price)
            } else {
                (
                    old,
                    self.pricer
                        .price(old, self.problem.egraph().node(graph.node_id(old))),
                )
            };
            changes.push((old, next, after));
            let reject = match goal {
                Goal::Component => after.key > before.key,
                Goal::Root(root) => live == root && after.key >= before.key,
            };
            if reject {
                for (previous, _, _) in changes {
                    let original = self.best[previous.live()].expect("priced reader").0;
                    if !self.pricer.settle(previous, original) {
                        return None;
                    }
                }
                return Some(false);
            }
            if !self.pricer.settle(next, after) {
                return None;
            }
        }
        for (_, next, after) in changes {
            self.best[next.live()] = Some((after, next.idx()));
        }
        Some(true)
    }
}
