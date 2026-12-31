//! Rejections local to a guarded region of a settled selection.
//!
//! A guard dominates a site when every selected path from the root to
//! that site crosses the guard. If a trial leaves the guard's exports
//! unchanged, saves no work on any exported member and cannot shorten
//! its critical path, no outside use can make the change profitable.
//! A future sweep must reestablish dominance. A change to the guard's
//! selected sub-DAG or an operand of the alternative voids the proof.

use super::*;
use crate::search::egraph::and_or::AndOrGraph;

/// In the root-first traversal all readers arrive before their inputs.
/// Each input inherits the deepest common enclosing guard of its readers.
/// The root is the sentinel for no usable strict dominator.
pub(super) struct Guards {
    root: Live,
    enclosing: LiveTable<Option<Live>>,
    depth: LiveTable<usize>,
}

impl Guards {
    pub(super) fn new(graph: &AndOrGraph) -> Self {
        let root = graph.root_live();
        let mut enclosing = graph.table(None);
        enclosing[root] = Some(root);
        Self {
            root,
            enclosing,
            depth: graph.table(0),
        }
    }

    pub(super) fn reset(&mut self) {
        self.enclosing.fill(None);
        self.enclosing[self.root] = Some(self.root);
        self.depth.fill(0);
    }

    pub(super) fn parent(&self, id: Live) -> Live {
        self.enclosing[id].expect("a selected node has a reader or is the root")
    }

    fn common(&self, mut a: Live, mut b: Live) -> Live {
        while a != b {
            if self.depth[a] >= self.depth[b] {
                a = self.parent(a);
            } else {
                b = self.parent(b);
            }
        }
        a
    }

    pub(super) fn enclose(&mut self, id: Live) -> Live {
        if id != self.root {
            self.depth[id] = self.depth[self.parent(id)] + 1;
        }
        id
    }

    pub(super) fn visit(&mut self, guard: Live, children: &[Child]) {
        for child in children {
            let slot = child.live;
            self.enclosing[slot] = Some(match self.enclosing[slot] {
                None => guard,
                Some(prev) => self.common(guard, prev),
            });
        }
    }

    pub(super) fn boundary(&self, id: Live) -> Option<Live> {
        let guard = self.parent(id);
        (guard != self.root).then_some(guard)
    }
}

/// Dates are local to a single shared pass. The selected classes touched
/// by an edit include its off-root readers, which can feed future trials.
pub(in super::super) struct Rejections {
    date: usize,
    changed: LiveTable<usize>,
    proof: Vec<Option<(Live, usize)>>,
    alternatives: LiveTable<Option<(usize, Vec<Candidate>)>>,
}

impl Rejections {
    pub(in super::super) fn new(graph: &AndOrGraph) -> Self {
        Self {
            date: 0,
            changed: graph.table(0),
            proof: vec![None; graph.slot_count()],
            alternatives: graph.table(None),
        }
    }

    pub(in super::super) fn clear(&mut self) {
        self.date = 0;
        self.changed.fill(0);
        self.proof.fill(None);
        self.alternatives.fill(None);
    }

    pub(in super::super) fn invalidate(&mut self, readers: impl Iterator<Item = Live>) {
        self.date = self
            .date
            .checked_add(1)
            .expect("extraction revision overflow");
        for id in readers {
            self.changed[id] = self.date;
        }
    }

    /// Static trial rows depend only on the candidate's operand ports
    /// and its original position. Only deduplication against the current
    /// member changes when this class switches choice.
    pub(super) fn collect(&mut self, incumbent: Candidate, build: impl FnOnce() -> Vec<Candidate>) {
        let slot = &mut self.alternatives[incumbent.live()];
        if slot.as_ref().is_none_or(|(idx, _)| *idx != incumbent.idx()) {
            *slot = Some((incumbent.idx(), build()));
        }
    }

    pub(super) fn alternatives(&self, live: Live) -> &[Candidate] {
        &self.alternatives[live]
            .as_ref()
            .expect("ranked alternatives")
            .1
    }

    pub(super) fn record(&mut self, slot: usize, guard: Live) {
        self.proof[slot] = Some((guard, self.date));
    }

    pub(in super::super) fn excludes(
        &self,
        graph: &AndOrGraph,
        choice: Candidate,
        guard: Live,
    ) -> bool {
        let Some((prior, date)) = self.proof[graph.slot(choice)] else {
            return false;
        };
        prior == guard
            && self.changed[guard] <= date
            && graph
                .children(choice)
                .iter()
                .all(|c| self.changed[c.live] <= date)
    }
}

/// The alternate member can read a producer the incumbent does not.
/// Editing that producer invalidates a rejection even when the selected
/// guard's own sub-DAG and every reader outside it stayed unchanged.
#[test]
fn an_unselected_input_can_invalidate_a_guard_rejection() {
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let y = g.add(ENode::Var(1));
    let negative = g.add(ENode::apply(OpKind::Neg, &[x]));
    let abs = g.add(ENode::apply(OpKind::Abs, &[x]));
    let max = g.add(ENode::apply(OpKind::Max, &[x, negative]));
    let site = g.union(abs, max);
    let mask = g.add(ENode::apply(OpKind::Lt, &[x, y]));
    let branch = g.add(ENode::apply(OpKind::If, &[mask, site, y]));
    let root = g.add(ENode::apply(OpKind::Add, &[branch, y]));
    g.rebuild();
    let frozen = Frozen::new(g.as_frozen(), g.find(root));
    let graph = frozen.problem().graph();
    let live = |class| {
        graph
            .lives()
            .find(|&id| graph.class(id) == g.find(class))
            .expect("reachable")
    };
    let guard = live(branch);
    let alt = graph
        .candidates(live(site))
        .find(|c| graph.children(*c).len() == 2)
        .expect("max");
    let mut history = Rejections::new(graph);
    history.record(graph.slot(alt), guard);
    history.invalidate([graph.root_live()].into_iter());
    assert!(history.excludes(graph, alt, guard));
    assert!(!history.excludes(graph, alt, graph.root_live()));
    history.invalidate([live(negative)].into_iter());
    assert!(!history.excludes(graph, alt, guard));
    history.record(graph.slot(alt), guard);
    history.invalidate([guard].into_iter());
    assert!(!history.excludes(graph, alt, guard));
}
