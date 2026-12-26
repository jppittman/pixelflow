//! An ordered observation of the input and output wiring for this edit.
//! Local ordinals are assigned on first use. Sharing produces another edge,
//! never another traversal. The actual matcher supplies the bound member.
use super::*;
#[derive(Clone, Copy)]
pub(super) enum View {
    Immediate,
    Ordered,
}
impl View {
    pub(super) fn observe(self, b: &BoundEdit<'_>) -> Key {
        let mut key = Key::observe(b);
        if matches!(self, Self::Immediate) {
            return key;
        }
        let g = b.graph;
        let p = g.predict_rewrite(b.action, &mut Default::default());
        let canonical = |id: pixelflow_search::egraph::native::EClassId| {
            if id.index() < p.base_classes {
                g.find(id)
            } else {
                id
            }
        };
        let mut nodes = vec![b.member];
        let mut slots = HashMap::new();
        let mut prefix = vec![2, 8];
        for part in b
            .rules
            .id(b.target.rule_idx)
            .get()
            .to_be_bytes()
            .as_chunks::<2>()
            .0
        {
            prefix.push(u16::from_be_bytes(*part));
        }
        let mut edge = |id, dag: &mut Vec<_>| {
            let id = canonical(id);
            *slots.entry(id).or_insert_with(|| {
                let idx = dag.len();
                dag.push(if id.index() < p.base_classes {
                    g.nodes(id).next().expect("empty producer")
                } else {
                    &p.minted[id.index() - p.base_classes]
                });
                u64::try_from(idx).expect("too many operand slots")
            })
        };
        if let Some(root) = p.root {
            key.support.push((prefix.clone(), edge(root, &mut nodes)));
        }
        let mut i = 0;
        while i < nodes.len() {
            let n = nodes[i];
            let mut path = prefix.clone();
            path.push(u16::try_from(i).expect("too many local producers"));
            key.support.push((path.clone(), symbol(n)));
            for (port, &id) in n.children_slice().iter().enumerate() {
                let mut p = path.clone();
                p.push(u16::try_from(port).expect("too many operands"));
                key.support.push((p, edge(id, &mut nodes)));
            }
            i += 1;
        }
        key.support.sort_unstable();
        Key::from_support(b.remaining, key.support)
    }
}
use std::collections::HashMap;
