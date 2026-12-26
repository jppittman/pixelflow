//! A common subexpression can be cheaper than several tables of functions
//! of it, even if dropping any *one* table is a loss. Test the simultaneous
//! substitution in the same whole-root settlement as individual edits.
use super::fixed_point::Goal;
use super::{Candidate, Live, LiveTable, OpKind, Settlement, Settling, decision};
use alloc::{collections::BTreeMap, vec::Vec};

pub(super) enum ReadScope {
    SharedTables,
    SingleAddress,
}

impl<S: Settling> Settlement<'_, S> {
    /// Compare each coordinated substitution under the current incumbent.
    /// A single remaining change is handled by ordinary member refinement.
    pub(super) fn coordinated_reads(
        &mut self,
        active: &LiveTable<bool>,
        affected: &mut LiveTable<bool>,
    ) -> Option<bool> {
        for proposal in self.problem.edits() {
            let edits: Vec<_> = proposal
                .iter()
                .copied()
                .filter(|c| active[c.live()] && self.chosen(c.live()) != *c)
                .collect();
            if edits.len() < 2 {
                continue;
            }
            let before = self.pricer.progress().trials.get();
            let accepted = self.try_group(&edits, affected)?;
            let progress = self.pricer.progress();
            if std::env::var_os("PF_PATH_AUDIT").is_some() {
                if before == progress.trials.get() {
                    let reason = if progress.exhausted.get() {
                        "allowance"
                    } else {
                        "dependency"
                    };
                    eprintln!(
                        "STORAGE_GROUP_SKIP {} {} {reason}",
                        proposal.len(),
                        edits.len()
                    );
                } else {
                    eprintln!(
                        "STORAGE_GROUP {} {} {accepted}",
                        proposal.len(),
                        edits.len()
                    );
                }
            }
            if progress.exhausted.get() {
                return Some(false);
            }
            if accepted {
                return Some(true);
            }
        }
        Some(false)
    }

    pub(super) fn coalesce_reads(
        &mut self,
        eligible: &[Live],
        scope: ReadScope,
        affected: &mut LiveTable<bool>,
    ) -> Option<bool> {
        let graph = self.problem.graph();
        let node = |c| self.problem.egraph().node(graph.node_id(c));
        let mut grouped = BTreeMap::new();
        for &live in eligible {
            let current = node(self.chosen(live));
            if current.op() != Some(OpKind::Gather) {
                continue;
            }
            let [_, x, y] = current.children_slice() else {
                panic!("malformed table lookup")
            };
            // A unique direct form makes this an unambiguous edit. Other
            // choices remain available to ordinary single-site refinement.
            let mut direct = graph
                .candidates(live)
                .filter(|&c| node(c).op() != Some(OpKind::Gather));
            if let (Some(one), None) = (direct.next(), direct.next()) {
                grouped.entry((*x, *y)).or_insert_with(Vec::new).push(one);
            }
        }
        // Distinct warps can retain the same set of table handles. A
        // single-address change cannot recover their last-reader costs.
        // Price the complete edit while the refinement budget is available.
        if matches!(scope, ReadScope::SharedTables) {
            let mut families = BTreeMap::new();
            for group in grouped.into_values().filter(|g| g.len() > 1) {
                let mut tables: Vec<_> = group
                    .iter()
                    .map(|c| node(self.chosen(c.live())).children_slice()[0])
                    .collect();
                tables.sort_unstable();
                let family = families.entry(tables).or_insert_with(Vec::new);
                family.extend(group);
            }
            for (tables, group) in families {
                if group.len() > tables.len() && self.try_group(&group, affected)? {
                    return Some(true);
                }
            }
            return Some(false);
        }
        for group in grouped.into_values().filter(|g| g.len() > 1) {
            if self.try_group(&group, affected)? {
                return Some(true);
            }
        }
        Some(false)
    }

    fn try_group(&mut self, group: &[Candidate], affected: &mut LiveTable<bool>) -> Option<bool> {
        let graph = self.problem.graph();
        let root = graph.root_live();
        let mut edits = BTreeMap::new();
        let mut readers = Vec::new();
        let mut stack = Vec::new();
        // A reverse postorder of all old users, including inactive users
        // whose cached costs may enter a subsequent trial.
        for &choice in group {
            edits.insert(choice.live(), choice);
            stack.push((choice.live(), false));
            while let Some((live, exit)) = stack.pop() {
                if exit {
                    readers.push(live);
                } else if !affected[live] {
                    affected[live] = true;
                    stack.push((live, true));
                    for parent in graph.parents(live) {
                        if self.chosen(parent.live()) == parent {
                            stack.push((parent.live(), false));
                        }
                    }
                }
            }
        }
        // Any newly selected dependency into this suffix would invalidate
        // the order and may introduce a cycle.
        let safe = group
            .iter()
            .all(|&c| graph.children(c).iter().all(|x| !affected[x.live]));
        for &live in &readers {
            affected[live] = false;
        }
        if !safe
            || !self.spend(decision::effort::Inputs {
                trials: group.len() as u128,
                readers: readers.len() as u128,
                ..Default::default()
            })
        {
            return Some(false);
        }
        readers.reverse();
        let state = self.pricer.progress();
        state.trials.set(state.trials.get() + group.len());
        let won = self.reprice_set(&readers, Goal::Root(root), |s, live| {
            let c = edits.get(&live).copied().unwrap_or_else(|| s.chosen(live));
            let price = s.pricer.price(c, s.problem.egraph().node(graph.node_id(c)));
            (c, price)
        })?;
        if won {
            let state = self.pricer.progress();
            state.wins.set(state.wins.get() + 1);
        }
        Some(won)
    }
}
