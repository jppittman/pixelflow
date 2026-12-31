//! A fact survives at a class only if every incoming use entails it.
//! This is a price, never permission to erase an operand from the program.
use super::interval::Path;
use super::{AndOrGraph, ENodeId, FrozenGraph, Live, LiveIndex};
use crate::ir::OpKind;
use crate::search::egraph::ENode;
use alloc::vec::Vec;
use alloc::{collections::BTreeMap, rc::Rc};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Demand {
    #[default]
    Either,
    Then,
    Else,
}

impl Demand {
    /// Under a known guard the active arm is unconditional. For reach
    /// union it is therefore common to both paths.
    pub(crate) fn arms<T: Copy>(self, yes: T, no: T) -> (T, T) {
        match self {
            Self::Either => (yes, no),
            Self::Then => (yes, yes),
            Self::Else => (no, no),
        }
    }
}

#[derive(Default)]
pub(super) struct Guards(BTreeMap<ENodeId, Demand>);

impl Guards {
    pub(super) fn heap_bytes(&self) -> usize {
        self.0.len() * (core::mem::size_of::<ENodeId>() + core::mem::size_of::<Demand>())
    }
}

impl AndOrGraph {
    pub(crate) fn demand(&self, node: ENodeId) -> Demand {
        self.guards.0.get(&node).copied().unwrap_or_default()
    }

    pub(super) fn guards(&self, graph: &FrozenGraph, index: &LiveIndex) -> Guards {
        let live = |id| index.position(graph.find(id));
        let mut guards = Guards::default();
        if self
            .node_of_slot
            .iter()
            .filter(|&&id| graph.node(id).op() == Some(OpKind::If))
            .take(2)
            .count()
            < 2
        {
            return guards;
        }
        let empty = Rc::new(Path::default());
        // None is unreachable. The first edge installs a conjunction,
        // later edges can only weaken it. Cycles thus converge.
        let mut facts = self.table(None::<Rc<Path>>);
        // The same component DAG as pricing, in reverse. Merge incoming
        // paths before visiting a consumer's dependencies. Only a cycle
        // can require revisiting a class.
        let mut work = Vec::new();
        let mut active = self.table(false);
        let mut queued = self.table(false);
        facts[self.root_live()] = Some(empty.clone());
        for component in self.components().rev() {
            for &live in component {
                active[live] = true;
                if facts[live].is_some() {
                    work.push(live);
                    queued[live] = true;
                }
            }
            while let Some(parent) = work.pop() {
                queued[parent] = false;
                let path = facts[parent].clone().expect("queued class is reachable");
                for candidate in self.candidates(parent) {
                    let id = self.node_id(candidate);
                    let node = graph.node(id);
                    let inputs = node.children_slice();
                    let mut send = |child: Live, incoming: &Rc<Path>| {
                        if let Some(current) = &mut facts[child] {
                            if Rc::ptr_eq(current, incoming)
                                || current.is_empty()
                                || !Rc::make_mut(current).join(incoming)
                            {
                                return;
                            }
                        } else {
                            facts[child] = Some(incoming.clone());
                        }
                        if active[child] && !queued[child] {
                            work.push(child);
                            queued[child] = true;
                        }
                    };
                    if node.op() != Some(OpKind::If) {
                        for (i, &child) in inputs.iter().enumerate() {
                            // A fold body has its own binder environment.
                            if i == 0 && matches!(node, ENode::Reduce { .. }) {
                                send(live(child), &empty);
                            } else {
                                send(live(child), &path);
                            }
                        }
                        continue;
                    }
                    let [mask, yes, no] = inputs else {
                        unreachable!("If arity")
                    };
                    let mask = graph.find(*mask);
                    send(live(mask), &path);
                    let arm = path.demand(graph, mask);
                    if arm != Demand::Either {
                        guards.0.insert(id, arm);
                        send(live(arm.arms(*yes, *no).0), &path);
                        continue;
                    }
                    guards.0.remove(&id);
                    for (child, arm) in [(*yes, Demand::Then), (*no, Demand::Else)] {
                        send(live(child), &Rc::new(path.branch(graph, mask, arm)));
                    }
                }
            }
            for &live in component {
                active[live] = false;
                facts[live] = None;
            }
        }
        guards
    }
}
