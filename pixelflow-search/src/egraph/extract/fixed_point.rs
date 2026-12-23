//! Local fixed point over finite choice maps. Keep an explicit topological
//! witness. Each accepted move strictly lowers one class key and raises
//! none in its component. The finite product order therefore terminates,
//! even when recursive price equations alone would admit infinite terms.
use super::{Candidate, ENode, Live, LiveTable, OpKind, Priced, Settlement, Settling};
use alloc::vec::Vec;

impl<S: Settling> Settlement<'_, S> {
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
            for i in 0..order.len() {
                let live = order[i];
                let (old, idx) = self.best[live].expect("component was seeded");
                for candidate in graph.candidates(live) {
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
                            || (!discounted && {
                                let child = self.best[c.live].expect("priced child").0;
                                self.pricer
                                    .member_order()
                                    .floor(child.cost, child.critical_path)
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

    fn chosen(&self, live: Live) -> Candidate {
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
        price: Priced,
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
        let accepted = !cyclic && self.reprice(candidate, price, &readers)?;
        if accepted {
            order.retain(|&live| !affected[live]);
            order.extend_from_slice(&readers);
        }
        for live in readers {
            affected[live] = false;
        }
        Some(accepted)
    }

    /// Sharing, variance and literal fold bounds can change downstream.
    /// Rebuild those facts from the witness, restoring them if a reader
    /// gets more expensive. None propagates the shared pass's byte limit.
    fn reprice(&mut self, candidate: Candidate, price: Priced, readers: &[Live]) -> Option<bool> {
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
            if after.key > before.key {
                for (previous, _, _) in changes {
                    let original = self.pricer.price(
                        previous,
                        self.problem.egraph().node(graph.node_id(previous)),
                    );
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
