//! The initial component worklist establishes an acyclic choice map. The
//! shared pass then admits an improvement only when it lowers the root key.
//! Every accepted change strictly decreases a key in a finite space.
use super::decision::{
    Group, Site, schedule,
    visit::{self, Sweep},
};
use super::grouped::ReadScope;
use super::{
    Candidate, CostFunction, ENode, Edit, Live, LiveTable, OpKind, Priced, Settlement, Settling,
    SharedPricer, StageRecorder, TieBreak, Work,
    incremental::{Frontier, Projection, Trial, TrialPrice},
};
use alloc::vec::Vec;

pub(super) enum Goal {
    Component,
    Root(Live),
}

impl<S: Settling> Settlement<'_, S> {
    pub(super) fn focus(&self, choice: Candidate) -> super::decision::focus::Local {
        self.pricer
            .progress()
            .local(self.problem, self.pricer.policy(), choice)
    }
    pub(super) fn spend(&self, units: super::decision::effort::Inputs) -> bool {
        self.pricer.progress().debit(self.pricer.policy(), units)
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
        // A failed comparison depends only on the incumbent and the
        // candidate's operands. A failed reader check is never memoized.
        let fixed = self.pricer.policy().evaluator.fixed_comparisons();
        let reuse = self.pricer.policy().evaluator.reusable();
        'round: loop {
            if !self.spend(super::decision::effort::Inputs::block(order.len())) {
                return Some(());
            }
            for live in self.visits(order, Sweep::Component) {
                let (old, idx) = self.best[live].expect("component was seeded");
                for member in self.trials(Sweep::Component, live) {
                    let candidate = graph.candidate(live, member).expect("member position");
                    if candidate.idx() == idx || (first && self.waiting[graph.slot(candidate)] == 0)
                    {
                        continue;
                    }
                    let slot = graph.slot(candidate);
                    let rejected = fixed && self.waiting[slot] == usize::MAX;
                    if rejected && reuse {
                        let progress = self.pricer.progress();
                        progress.skipped.set(progress.skipped.get() + 1);
                        continue;
                    }
                    if !rejected
                        && !self.spend(super::decision::effort::Inputs {
                            trials: 1,
                            ..Default::default()
                        })
                    {
                        return Some(());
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
                    assert!(
                        !rejected || price.key >= old.key,
                        "stale component rejection"
                    );
                    if price.key >= old.key {
                        if fixed {
                            self.waiting[slot] = usize::MAX
                        }
                    } else if self.improve(candidate, price, order, affected)? {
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
            && self.spend(super::decision::effort::Inputs {
                readers: readers.len() as u128,
                ..Default::default()
            })
            && self.reprice(
                Edit {
                    choice: candidate,
                    price,
                    readers: &readers,
                },
                Goal::Component,
            )?;
        if accepted {
            // A completed component no longer uses pending counts. A later
            // component initializes them before its first relaxation.
            for &id in &readers {
                for c in graph.candidates(id).chain(graph.parents(id)) {
                    self.waiting[graph.slot(c)] = 0;
                }
            }
            order.retain(|&live| !affected[live]);
            order.extend_from_slice(&readers);
        }
        for live in readers {
            affected[live] = false;
        }
        Some(accepted)
    }

    /// Merge operand permutations only when the price is independent of
    /// ports. Even an unsigned local head can change the operation's own
    /// work by probing its first operand. Guards and folds have ordered scopes.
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
                && !self.pricer.policy().evaluator.has_local_focus()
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
        let mut projection: Option<Projection<W>> = None;
        let mut first = true;
        let mut check_products = !self.problem.edits().is_empty();
        let mut check_tables = true;
        let mut cursor = 0;
        let mut positions = graph.table(0usize);
        let mut prefix = Vec::new();
        todo.push(root);
        active[root] = true;

        loop {
            let previous = todo.len();
            let state = self.pricer.progress();
            if !self.spend(super::decision::effort::Inputs::block(todo.len())) {
                return Some(());
            }
            state.reused.set(state.reused.get() + cursor);
            while cursor < todo.len() {
                prefix.push(todo.len());
                positions[todo[cursor]] = cursor;
                state.projected.set(state.projected.get() + 1);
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
            if !self.spend(super::decision::effort::Inputs {
                classes: (todo.len() - previous) as u128,
                ..Default::default()
            }) {
                return Some(());
            }
            // An accepted family changes reachability. Rebuild it before
            // asking the next family. Only consume a turn when that family
            // actually runs, even when the first edit succeeds.
            let product_changed = core::mem::take(&mut check_products)
                && self.coordinated_reads(&active, affected)?;
            if product_changed
                || (core::mem::take(&mut check_tables)
                    && self.coalesce_reads(&eligible, ReadScope::SharedTables, affected)?)
            {
                for live in todo.drain(..) {
                    active[live] = false;
                }
                active[root] = true;
                todo.push(root);
                prefix.clear();
                cursor = 0;
                first = false;
                continue;
            }
            let sites = self.visits(&eligible, Sweep::Root);
            let mut any_changed = false;
            if !sites.is_empty() {
                let proj = match &mut projection {
                    Some(proj) => {
                        proj.frontier.rebuild(self, &todo);
                        proj.reconfigure(self, &sites);
                        proj
                    }
                    None => {
                        let frontier = Frontier::new(self, &todo, None);
                        projection.insert(frontier.schedule(self, &sites))
                    }
                };
                let mut site_idx = 0;
                'batches: while site_idx < sites.len() {
                    let batch_end = (site_idx + proj.batch_size()).min(sites.len());
                    let batch = &sites[site_idx..batch_end];
                    // Debit the logical projection once per sweep. An equivalent
                    // physical tile width must not alter the program we select.
                    proj.project(self, batch);
                    for (lane, &live) in batch.iter().enumerate() {
                        if !active[live] {
                            continue;
                        }
                        let alternatives = proj.frontier.remaining(self, live);
                        if alternatives.is_empty() {
                            continue;
                        }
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
                        let mut changed = false;
                        for &candidate in &alternatives {
                            if graph.children(candidate).iter().any(|c| affected[c.live]) {
                                continue;
                            }
                            // Recording an already proved rejection must not take
                            // budget from the next distinct comparison.
                            let replay = (R::READERS || !self.pricer.policy().evaluator.reusable())
                                && proj.frontier.replays(graph, candidate);
                            if replay && changed {
                                // The observer can no longer replay the original
                                // comparison after a preceding edit changed its inputs.
                                continue;
                            }
                            if !replay
                                && !self.spend(super::decision::effort::Inputs {
                                    trials: 1,
                                    readers: (readers.len() + outside.len()) as u128,
                                    ..Default::default()
                                })
                            {
                                break;
                            }
                            let state = self.pricer.progress();
                            state.trials.set(state.trials.get() + 1);
                            let node = self.problem.egraph().node(graph.node_id(candidate));
                            // For non-scoped candidates, `trial` only needs local
                            // (own, critical_path, var) — defer the full reach-set
                            // union in `price` until an edit passes the trial check.
                            let (prediction, full_price) = if !changed
                                && !R::READERS
                                && !self.pricer.is_scoped(candidate, node)
                            {
                                let local = self.pricer.trial_price(candidate, node);
                                let pred = self.trial(
                                    proj,
                                    lane,
                                    Trial {
                                        choice: candidate,
                                        price: local,
                                        readers: &readers,
                                    },
                                );
                                (pred, None)
                            } else {
                                let price = self.pricer.price(candidate, node);
                                let pred = if changed {
                                    None
                                } else {
                                    self.trial(
                                        proj,
                                        lane,
                                        Trial {
                                            choice: candidate,
                                            price: TrialPrice {
                                                own: price.own,
                                                critical_path: price.critical_path,
                                                var: price.var,
                                            },
                                            readers: &readers,
                                        },
                                    )
                                };
                                (pred, Some(price))
                            };
                            if prediction.is_some() {
                                let state = self.pricer.progress();
                                state.deltas.set(state.deltas.get() + 1);
                            }
                            if prediction == Some(false) {
                                continue;
                            }
                            let price =
                                full_price.unwrap_or_else(|| self.pricer.price(candidate, node));
                            let edit = Edit {
                                choice: candidate,
                                price,
                                readers: &readers,
                            };
                            let won = self.reprice(edit, Goal::Root(root))?;
                            assert!(!replay || !won, "stale guard rejection");
                            assert!(
                                prediction.is_none_or(|expected| expected == won),
                                "incremental winner disagrees with settlement"
                            );
                            changed |= won;
                            if won {
                                let state = self.pricer.progress();
                                state.wins.set(state.wins.get() + 1);
                            }
                        }
                        if changed {
                            for &id in outside.iter().rev() {
                                let chosen = self.chosen(id);
                                let price = self.pricer.price(
                                    chosen,
                                    self.problem.egraph().node(graph.node_id(chosen)),
                                );
                                if !self.pricer.settle(chosen, price) {
                                    return None;
                                }
                                self.best[id] = Some((price, chosen.idx()));
                            }
                            if let Some(history) = &mut proj.frontier.history {
                                history.invalidate(readers.iter().chain(&outside).copied());
                            }
                            proj.invalidate_readers(readers.iter().chain(&outside).copied());
                        }
                        for id in readers.drain(..).chain(outside.drain(..)) {
                            affected[id] = false;
                        }
                        if self.pricer.progress().exhausted.get() {
                            return Some(());
                        }
                        if changed {
                            // Exactly one outgoing edge list changed. Update active
                            // classes, Frontier, and Projection incrementally and
                            // continue the sweep over remaining sites.
                            cursor = positions[live];
                            for id in todo.drain(prefix[cursor]..) {
                                active[id] = false;
                            }
                            prefix.truncate(cursor);
                            let state = self.pricer.progress();
                            state.reused.set(state.reused.get() + cursor);
                            while cursor < todo.len() {
                                prefix.push(todo.len());
                                positions[todo[cursor]] = cursor;
                                state.projected.set(state.projected.get() + 1);
                                for child in graph.children(self.chosen(todo[cursor])) {
                                    if !active[child.live] {
                                        active[child.live] = true;
                                        todo.push(child.live);
                                    }
                                }
                                cursor += 1;
                            }
                            any_changed = true;
                            first = false;
                            site_idx += lane + 1;
                            if site_idx < sites.len() {
                                proj.frontier.rebuild(self, &todo);
                                proj.reconfigure(self, &sites[site_idx..]);
                            }
                            continue 'batches;
                        }
                    }
                    site_idx = batch_end;
                }
                if any_changed {
                    continue;
                }
            }
            // Single-address trials follow local refinement. The shared
            // table trial above and both later stages draw on one budget.
            if (first || !self.coordinated_reads(&active, affected)?)
                && !self.coalesce_reads(&eligible, ReadScope::SingleAddress, affected)?
            {
                return Some(());
            }
            // Multiple outgoing lists changed together. No prior suffix
            // or replay certificate survives a successful group edit.
            for live in todo.drain(..) {
                active[live] = false;
            }
            active[root] = true;
            todo.push(root);
            prefix.clear();
            if let Some(proj) = &mut projection {
                proj.clear_scopes();
                if let Some(history) = &mut proj.frontier.history {
                    history.clear();
                }
            }
            cursor = 0;
            first = false;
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
        self.reprice_set(readers, goal, |s, live| {
            if live == candidate.live() {
                (candidate, price)
            } else {
                let old = s.chosen(live);
                let graph = s.problem.graph();
                (
                    old,
                    s.pricer
                        .price(old, s.problem.egraph().node(graph.node_id(old))),
                )
            }
        })
    }

    pub(super) fn reprice_set(
        &mut self,
        readers: &[Live],
        goal: Goal,
        mut proposal: impl FnMut(&mut Self, Live) -> (Candidate, Priced<S::Work>),
    ) -> Option<bool> {
        let mut changes = Vec::with_capacity(readers.len());
        for &live in readers {
            let old = self.chosen(live);
            let before = self.best[live].expect("priced class").0;
            let (next, after) = proposal(self, live);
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
