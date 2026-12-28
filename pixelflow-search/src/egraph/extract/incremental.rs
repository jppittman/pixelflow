//! Packed counterfactual demand on a settled DAG. Lane zero keeps the
//! incumbent. Each other lane cuts the outgoing edges of one live class.
//! Alternatives at that site all share the same outside demand, even when
//! they replace a large sub-DAG by a single reference.
//!
//! For an ordinary reader the selected work set is a union. Thus a trial
//! pays for (outside ∪ replacement), once per class, with updated charges
//! on the reader path. A scope that consumes the edit can change what it
//! exports. At an If we propagate changed memberships in packed words.
//! Changing a fold bound or its variance still needs scoped settlement.
use super::*;
use crate::egraph::and_or::AndOrGraph;

mod dominance;
mod guard;
mod product;
use crate::contraction::rows::{demand, updates::Traversal};
use dominance::{Guards, Rejections};
use guard::Changes;
use product::{Contribution, Counts, Packed, Product};

pub(super) struct Frontier {
    pub(super) history: Option<Rejections>,
    regions: Option<Guards>,
    uses: LiveTable<usize>,
    ready: Vec<Candidate>,
    order: Vec<Live>,
    ends: Vec<usize>,
    scopes: Vec<Live>,
    edges: usize,
}

pub(super) struct Projection<W> {
    pub(super) frontier: Frontier,
    guards: Option<Changes<W>>,
    product: Product,
    batch: usize,
    cut: LiveTable<usize>,
}

#[derive(Clone, Copy)]
pub(super) struct TrialPrice<W> {
    pub(super) own: W,
    pub(super) critical_path: usize,
    pub(super) var: Variance,
}

pub(super) struct Trial<'a, W> {
    pub(super) choice: Candidate,
    pub(super) price: TrialPrice<W>,
    pub(super) readers: &'a [Live],
}

impl Frontier {
    pub(super) fn new<C: CostFunction, T: TieBreak, R: StageRecorder, W: Work>(
        pass: &Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>,
        active: &[Live],
        history: Option<Rejections>,
    ) -> Self {
        let graph = pass.problem.graph();
        let mut frontier = Self {
            history: history.or_else(|| {
                pass.pricer
                    .policy()
                    .evaluator
                    .fixed_comparisons()
                    .then(|| Rejections::new(graph))
            }),
            regions: None,
            uses: graph.table(0usize),
            ready: Vec::with_capacity(active.len()),
            order: Vec::with_capacity(active.len()),
            ends: Vec::new(),
            scopes: Vec::new(),
            edges: 0,
        };
        frontier.rebuild(pass, active);
        frontier
    }

    pub(super) fn rebuild<C: CostFunction, T: TieBreak, R: StageRecorder, W: Work>(
        &mut self,
        pass: &Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>,
        active: &[Live],
    ) {
        let graph = pass.problem.graph();
        self.uses.fill(0);
        let mut guarded = false;
        let mut reduction = false;
        for &id in active {
            let choice = pass.chosen(id);
            let node = pass.problem.egraph().node(graph.node_id(choice));
            reduction |= matches!(node, ENode::Reduce { .. });
            guarded |= node.op() == Some(OpKind::If);
            for child in graph.children(choice) {
                self.uses[child.live] += 1;
            }
        }
        // Only static, nonnegative pricing is monotone in every
        // exported member. Folds may reclassify work with their binder.
        // Keep every trial on the normal path if the dense reach
        // bound can exceed the budget, even during a rejected edit.
        let sets = &pass.pricer.sets;
        let dense = graph.len().saturating_mul(sets.words * size_of::<u64>());
        let want_regions = guarded
            && dense <= sets.budget
            && !reduction
            && !W::SIGNED
            && pass.pricer.policy().evaluator.fixed_comparisons();
        if want_regions {
            match &mut self.regions {
                Some(regions) => regions.reset(),
                None => self.regions = Some(Guards::new(graph)),
            }
        } else {
            self.regions = None;
        }
        self.edges = 0;
        self.ready.clear();
        self.order.clear();
        self.ends.clear();
        self.scopes.clear();
        self.ready.push(pass.chosen(graph.root_live()));
        let mut start = 0;
        while start < self.ready.len() {
            // Freeze the ready frontier before admitting successors. No
            // two sources of one product can depend on each other.
            let end = self.ready.len();
            for i in start..end {
                let choice = self.ready[i];
                let node = pass.problem.egraph().node(graph.node_id(choice));
                let scoped = pass.pricer.scoped(choice, node);
                if let Some(regions) = &mut self.regions {
                    let guard = if scoped {
                        regions.enclose(choice.live())
                    } else {
                        regions.parent(choice.live())
                    };
                    regions.visit(guard, graph.children(choice));
                }
                if scoped {
                    self.scopes.push(choice.live());
                    self.edges += settled(&pass.pricer.sets.reach, choice.live()).len();
                } else {
                    self.order.push(choice.live());
                    self.edges += graph.children(choice).len();
                }
                for child in graph.children(choice) {
                    self.uses[child.live] -= 1;
                    if self.uses[child.live] == 0 {
                        self.ready.push(pass.chosen(child.live));
                    }
                }
            }
            self.ends.push(self.order.len());
            start = end;
        }
        assert_eq!(self.ready.len(), active.len(), "cyclic root projection");
        self.scopes.reverse();
    }

    // A guard proof can reject every alternative at a site. Choose a
    // layout only after those proofs have reduced the actual trial set.
    pub(super) fn schedule<C: CostFunction, T: TieBreak, R: StageRecorder, W: Work>(
        self,
        pass: &Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>,
        sites: &[Live],
    ) -> Projection<W> {
        let graph = pass.problem.graph();
        let plan = self.plan(pass, sites);
        let product = match plan.traversal {
            Traversal::Incremental => {
                Product::Delta(Counts::new(graph, &self, |id, kind, visit| {
                    pass.forward(id, kind, visit)
                }))
            }
            _ => Product::Full(Packed::new(graph.len(), plan)),
        };
        Projection {
            frontier: self,
            guards: None,
            product,
            batch: plan.sites(),
            cut: graph.table(0),
        }
    }

    fn plan<C: CostFunction, T: TieBreak, R: StageRecorder, W: Work>(
        &self,
        pass: &Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>,
        sites: &[Live],
    ) -> demand::Plan {
        let graph = pass.problem.graph();
        let schedule = pass.pricer.policy().demand;
        let shape = demand::Shape {
            active: self.order.len() + self.scopes.len(),
            slots: graph.len(),
            edges: self.edges,
            sites: sites.len(),
            reachable: sites
                .iter()
                .map(|id| settled(&pass.pricer.sets.reach, *id).len() as u128)
                .sum(),
        };
        schedule.plan(shape)
    }

    pub(super) fn remaining<C: CostFunction, T: TieBreak, R: StageRecorder, W: Work>(
        &mut self,
        pass: &mut Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>,
        live: Live,
    ) -> Vec<Candidate> {
        // A passive observer still gets the complete alternative batches.
        if R::READERS || !pass.pricer.policy().evaluator.reusable() {
            return pass.alternatives(live);
        }
        let history = self.history.as_mut().expect("fixed comparison history");
        history.collect(pass.chosen(live), || pass.alternatives(live));
        let choices = history.alternatives(live);
        let Some(guard) = self.regions.as_ref().and_then(|r| r.boundary(live)) else {
            return choices.to_vec();
        };
        let mut pending = Vec::new();
        for &choice in choices {
            if !history.excludes(pass.problem.graph(), choice, guard) {
                pending.push(choice);
            } else {
                #[cfg(test)]
                if pass.pricer.dp.rec.verify_rejection() {
                    let (path, work) = pass.replay(choice);
                    let old = pass.best[pass.problem.graph().root_live()].expect("root").0;
                    assert!(
                        path >= old.critical_path && work.prior() >= old.cost.prior(),
                        "cached guard rejection improved a complete replay"
                    );
                }
            }
        }
        pending
    }

    /// A passive observer requests the comparison even when the proof
    /// removed it from the production trial set at the start of this sweep.
    pub(super) fn replays(&self, graph: &AndOrGraph, choice: Candidate) -> bool {
        self.regions
            .as_ref()
            .and_then(|regions| regions.boundary(choice.live()))
            .is_some_and(|guard| {
                self.history
                    .as_ref()
                    .expect("guard history")
                    .excludes(graph, choice, guard)
            })
    }
}

impl<W: Work> Projection<W> {
    pub(super) fn batch_size(&self) -> usize {
        self.batch
    }

    pub(super) fn invalidate_readers(&mut self, readers: impl Iterator<Item = Live>) {
        if let Some(guards) = &mut self.guards {
            guards.invalidate(readers);
        }
    }

    pub(super) fn clear_scopes(&mut self) {
        if let Some(guards) = &mut self.guards {
            guards.clear_scopes();
        }
    }

    pub(super) fn reconfigure<C: CostFunction, T: TieBreak, R: StageRecorder>(
        &mut self,
        pass: &Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>,
        sites: &[Live],
    ) {
        let graph = pass.problem.graph();
        let plan = self.frontier.plan(pass, sites);
        match (&mut self.product, plan.traversal) {
            (Product::Delta(counts), Traversal::Incremental) => {
                counts.rebuild(graph, &self.frontier, |id, kind, visit| {
                    pass.forward(id, kind, visit)
                });
            }
            (Product::Full(packed), Traversal::Dense | Traversal::Sparse) => {
                packed.reconfigure(graph.len(), plan);
            }
            (_, Traversal::Incremental) => {
                self.product =
                    Product::Delta(Counts::new(graph, &self.frontier, |id, kind, visit| {
                        pass.forward(id, kind, visit)
                    }));
            }
            _ => {
                self.product = Product::Full(Packed::new(graph.len(), plan));
            }
        }
        self.batch = plan.sites();
    }

    pub(super) fn project<C: CostFunction, T: TieBreak, R: StageRecorder>(
        &mut self,
        pass: &Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>,
        batch: &[Live],
    ) {
        let graph = pass.problem.graph();
        // If the root is scoped, every non-root trial propagates its
        // own membership delta. No trial reads the plain cut product.
        if self.frontier.scopes.last() == Some(&graph.root_live()) {
            return;
        }
        assert!(!batch.is_empty() && batch.len() <= self.batch);
        match &mut self.product {
            Product::Delta(counts) => counts.cut(
                batch[0],
                |id| {
                    let choice = pass.chosen(id);
                    pass.pricer
                        .scoped(choice, pass.problem.egraph().node(graph.node_id(choice)))
                },
                |id, kind, visit| pass.forward(id, kind, visit),
            ),
            Product::Full(product) => {
                for (i, &id) in batch.iter().enumerate() {
                    assert_eq!(self.cut[id], 0, "duplicate trial site");
                    self.cut[id] = i + 1;
                }
                product.start(graph.root_live(), batch.len());
                let mut start = 0;
                for &end in &self.frontier.ends {
                    product.push(&self.frontier.order[start..end], &self.cut, |id, visit| {
                        pass.forward(id, Contribution::Reader, visit)
                    });
                    start = end;
                }
                // A terminal export must not become a new source.
                // Visit nested scope readers before their parents export.
                product.push(&self.frontier.scopes, &self.cut, |id, visit| {
                    pass.forward(id, Contribution::Export, visit)
                });
                for &id in batch {
                    self.cut[id] = 0;
                }
            }
        }
    }
}

impl<C: CostFunction, T: TieBreak, R: StageRecorder, W: Work> SharedPricer<'_, '_, C, T, R, W> {
    pub(super) fn is_scoped(&self, choice: Candidate, node: &ENode) -> bool {
        self.scoped(choice, node)
    }

    pub(super) fn trial_price(&self, choice: Candidate, node: &ENode) -> TrialPrice<W> {
        let twin =
            node.literal_twin(|class| self.chosen[self.problem.egraph().find(class).index()]);
        let form = twin.as_ref().unwrap_or(node);
        let (own, critical_path, var, _) = self.local(choice, node, form);
        TrialPrice {
            own,
            critical_path,
            var,
        }
    }

    fn scoped(&self, choice: Candidate, node: &ENode) -> bool {
        matches!(node, ENode::Reduce { .. }) || self.if_operands(choice, node).is_some()
    }

    /// A freshly priced scope has already put exactly the exported members
    /// in scratch. A plain candidate exposes the union of its operands.
    fn exports(&self, choice: Candidate, mut enter: impl FnMut(Live)) {
        let graph = self.problem.graph();
        let mut push = |m: u32| enter(Live::from_index(m as usize));
        if self.scoped(choice, self.problem.egraph().node(graph.node_id(choice))) {
            self.sets.scratch.iter().copied().for_each(push);
        } else {
            for child in graph.children(choice) {
                settled(&self.sets.reach, child.live).for_each(&mut push);
            }
        }
    }

    fn changes(&self, panel: &mut Projection<W>, lane: usize, choice: Candidate) -> (W, W, usize) {
        let sets = &self.sets;

        let mut gained = W::default();
        let mut lost = W::default();
        let mut count = 0;
        self.exports(choice, |live| {
            if panel.cut[live] == 0 {
                panel.cut[live] = 1;
                count += 1;
                if !panel.product.visible(live, 0) {
                    gained = gained.add(sets.own[live]);
                }
            }
        });

        settled(&sets.reach, choice.live()).for_each(|m| {
            let live = Live::from_index(m as usize);
            if !panel.product.visible(live, lane + 1) && panel.cut[live] == 0 {
                lost = lost.add(sets.own[live]);
            }
        });
        self.exports(choice, |live| panel.cut[live] = 0);
        (lost, gained, count)
    }
}

impl<C: CostFunction, T: TieBreak, R: StageRecorder, W: Work>
    Settlement<'_, SharedPricer<'_, '_, C, T, R, W>>
{
    fn forward(&self, id: Live, kind: Contribution, visit: &mut dyn FnMut(Live)) {
        if matches!(kind, Contribution::Export) {
            settled(&self.pricer.sets.reach, id).for_each(|m| visit(Live::from_index(m as usize)));
        } else {
            for child in self.problem.graph().children(self.chosen(id)) {
                visit(child.live);
            }
        }
    }

    /// Some(false) proves that settlement would roll the move back. A win
    /// still commits through the shared settlement, in the original order.
    pub(super) fn trial(
        &mut self,
        panel: &mut Projection<W>,
        lane: usize,
        Trial {
            choice,
            price,
            readers,
        }: Trial<'_, W>,
    ) -> Option<bool> {
        let graph = self.problem.graph();
        let root = graph.root_live();
        let (before, _) = self.best[root].expect("settled root");
        if before.cost.prior() == usize::MAX || choice.live() == root {
            return None;
        }
        let boundary = panel
            .frontier
            .regions
            .as_ref()
            .and_then(|r| r.boundary(choice.live()));
        if R::READERS && boundary.is_none() {
            return None;
        }
        let mut guarded = false;
        if !panel.frontier.scopes.is_empty() {
            for &id in &readers[1..] {
                let parent = self.chosen(id);
                let node = self.problem.egraph().node(graph.node_id(parent));
                if matches!(node, ENode::Reduce { .. }) {
                    // The step must use the same binder classification and count.
                    if price.var != self.best[choice.live()].expect("settled class").0.var
                        || self.problem.egraph().node(graph.node_id(choice)).literal()
                            != self.pricer.chosen[choice.class().index()]
                    {
                        return None;
                    }
                    guarded = true;
                } else {
                    guarded |= self.pricer.if_operands(parent, node).is_some();
                }
            }
        }
        let (mut overlay, mut lost, mut gained, added) = if guarded {
            let delta = panel
                .guards
                .get_or_insert_with(|| Changes::new(graph.len()));
            let n = delta.begin(self.pricer, choice, price.own)?;
            (Some(delta), W::default(), W::default(), n)
        } else {
            let (lost, gained, n) = self.pricer.changes(panel, lane, choice);
            (None, lost, gained, n)
        };
        // Every added member can grow each row by at most one sparse index.
        // Guards can also reveal previously private members of their inputs.
        let sets = &self.pricer.sets;
        let growth = added
            .saturating_mul(size_of::<u32>())
            .min(sets.words * size_of::<u64>());
        if growth.saturating_mul(readers.len()) > sets.budget - sets.bytes {
            return None;
        }
        // A plain unsigned ancestor reads only the variances of its children
        // for its own work. At unchanged variance the cut already tells us
        // the entire change in work. Max-plus latency falls by at most the
        // improvement at the edited site, even when several paths use it.
        let incumbent = self.best[choice.live()].expect("settled choice").0;
        let policy = self.pricer.policy();
        let stable = !W::SIGNED && price.var == incumbent.var && policy.evaluator.reusable();
        if stable && !guarded && !R::READERS {
            let work = before
                .cost
                .remove(lost.add(incumbent.own))
                .add(gained)
                .add(price.own);
            let drop = incumbent.critical_path.saturating_sub(price.critical_path);
            let path_floor = before.critical_path.saturating_sub(drop);
            // Only this frozen root member's rows are relevant here.
            // Nonnegative weights make omitted local terms lower bounds.
            let floor = if policy.evaluator.has_local_focus() {
                let focus = self.focus(self.chosen(root));
                let group = decision::Group::of(graph.class(root));
                let index = self.chosen(root).idx();
                let weights = [
                    (Site::SharedMember(group, index), policy.member),
                    (Site::SharedMemberTie(group, index), policy.member_tie),
                ];
                decision::member::Inputs {
                    work: work.prior() as u128,
                    critical_path: path_floor as u128,
                    ..Default::default()
                }
                .project(weights.map(|(site, w)| {
                    decision::member::Weights::from_row(focus.row(
                        site,
                        decision::member::COLUMNS,
                        w.row(),
                    ))
                }))
            } else {
                policy.member_floor(work.prior(), path_floor)
            };
            if floor >= before.key {
                #[cfg(test)]
                if self.pricer.dp.rec.verify_increment() {
                    let (actual, total) = self.replay(choice);
                    assert_eq!(work.prior(), total.prior(), "cut work vs full replay");
                    assert!(path_floor <= actual, "critical path bound exceeds replay");
                }
                return Some(false);
            }
        }
        let old = self.chosen(choice.live());
        let old_shape = self.problem.egraph().node(graph.node_id(old)).shape();
        if let Some(kinds) = &mut self.pricer.kinds {
            kinds[choice.live()] = self.problem.egraph().node(graph.node_id(choice)).shape();
        }
        let mut own = price.own;
        let mut cp = price.critical_path;
        let mut var = price.var;
        let mut complete = true;
        let mut dominated = false;
        let mut visited = 0;
        for (idx, &id) in readers.iter().enumerate() {
            if id != choice.live() {
                let parent = self.chosen(id);
                let node = self.problem.egraph().node(graph.node_id(parent));
                let original = self.best[id].expect("settled ancestor").0;
                let is_scoped = self.pricer.scoped(parent, node);
                let twin;
                let form = if stable && original.critical_path != usize::MAX && !is_scoped {
                    // No intrinsic cost has changed. Recover the latency of the
                    // operation from the settled max-plus path. Scoped operations
                    // include work from their arms or body, so reprice those.
                    let mut old_max = 0;
                    let mut new_max = 0;
                    for input in self.problem.operands(parent, node) {
                        old_max =
                            old_max.max(self.best[input].expect("settled operand").0.critical_path);
                        new_max =
                            new_max.max(self.pricer.critical_path[input].expect("priced operand"));
                    }
                    own = original.own;
                    var = original.var;
                    cp = (original.critical_path - old_max).saturating_add(new_max);
                    node
                } else {
                    twin = node.literal_twin(|class| {
                        self.pricer.chosen[self.problem.egraph().find(class).index()]
                    });
                    let form = twin.as_ref().unwrap_or(node);
                    (own, cp, var, _) = self.pricer.local(parent, node, form);
                    form
                };
                if let Some(delta) = &mut overlay {
                    let Some(updated) = delta.propagate(
                        self.pricer,
                        Resolved {
                            choice: parent,
                            form,
                        },
                        own,
                    ) else {
                        complete = false;
                        break;
                    };
                    // All selected paths through the edited site have
                    // converged here. With the same exported set, unchanged
                    // variance, and no cheaper member or shorter path, every
                    // outer union, guard split and max-plus path is monotone.
                    if price.var == incumbent.var
                        && Some(id) == boundary
                        && cp >= original.critical_path
                        && delta.nondecreasing(id)
                    {
                        dominated = true;
                    }
                    own = updated;
                }
            }
            if !guarded {
                lost = lost.add(self.pricer.sets.own[id]);
                gained = gained.add(own);
            }
            self.pricer.critical_path[id] = Some(cp);
            self.pricer.var[graph.class(id).index()] = var;
            visited = idx + 1;
            if dominated && !R::READERS {
                #[cfg(test)]
                let verify = self.pricer.dp.rec.verify_increment();
                #[cfg(not(test))]
                let verify = false;
                if !verify {
                    break;
                }
            }
        }
        for &id in &readers[..visited] {
            let prior = self.best[id].expect("settled reader").0;
            self.pricer.critical_path[id] = Some(prior.critical_path);
            self.pricer.var[graph.class(id).index()] = prior.var;
        }
        if let Some(kinds) = &mut self.pricer.kinds {
            kinds[choice.live()] = old_shape;
        }
        if !complete {
            return None;
        }
        if dominated {
            panel
                .frontier
                .history
                .as_mut()
                .expect("guard history")
                .record(
                    graph.slot(choice),
                    boundary.expect("dominates through a guard"),
                );
            if !R::READERS && visited < readers.len() {
                return Some(false);
            }
        }
        if R::READERS {
            // The proof above determines the budget on subsequent sweeps.
            // Only the full settlement writes to the witness.
            return None;
        }
        let cost = match overlay {
            Some(delta) => delta.total(root, before.cost),
            None => before.cost.remove(lost).add(gained),
        };
        let root_choice = self.chosen(root);
        let quote = self.pricer.dp.priced(
            CostScale::Dag,
            root_choice,
            self.problem,
            Estimate {
                cost,
                critical_path: cp,
                own,
                var,
                evaluations: self.pricer.dp.costs.evaluations(self.pricer.dp.shape, var),
            },
        );
        #[cfg(test)]
        if self.pricer.dp.rec.verify_increment() {
            self.verify_trial(choice, quote);
        }
        if dominated {
            assert!(
                quote.key >= before.key,
                "a dominated edit improved the root"
            );
        }
        Some(quote.key < before.key)
    }

    #[cfg(test)]
    fn verify_trial(&self, choice: Candidate, quoted: Priced<W>) {
        let (path, dag) = self.replay(choice);
        assert_eq!(
            (
                quoted.cost.prior(),
                quoted.cost.adjustment(),
                quoted.critical_path
            ),
            (dag.prior(), dag.adjustment(), path),
            "incremental quote vs full replay for {choice:?}"
        );
    }

    #[cfg(test)]
    fn replay(&self, choice: Candidate) -> (usize, W) {
        let picked = Selection::settled(self.problem, |id| {
            Some(if id == choice.live() {
                choice.idx()
            } else {
                self.chosen(id).idx()
            })
        });
        let dp = &self.pricer.dp;
        let (actual, _, dag) = picked.price_work::<W, _>(self.problem, dp.costs, |v| {
            dp.costs.evaluations(dp.shape, v)
        });
        (actual.critical_path, dag)
    }
}
