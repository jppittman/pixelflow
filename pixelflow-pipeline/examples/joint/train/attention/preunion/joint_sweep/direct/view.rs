//! A path alternates between a member slot and an ordered operand.
//! Example [0,1,2] reads the third member at the root's right port.
//! The rewrite probe first selects the matched LHS or the predicted RHS.
//! IDs are only used to walk this graph. No ID enters a model.
use super::*;
use pixelflow_search::egraph::native::PredictedRewrite;
use std::collections::VecDeque;

fn symbol(n: &ENode) -> u64 {
    match n {
        ENode::Var(i) => 0x300 + u64::from(*i),
        ENode::Uniform(_) => 4,
        ENode::Buffer(_) => 5,
        ENode::Ref { .. } => 6,
        ENode::Param(_) => 8,
        ENode::Const(l) => lit(*l),
        ENode::Reduce { header, .. } => {
            0x200 + u64::from(header.fold().combine_op().marshal().to_bytes()[0])
        }
        ENode::Op { op: o, .. } => op(*o),
        ENode::Shift { .. } | ENode::Derivative { .. } => op(n.op().unwrap()),
        _ => panic!("unexpected non-scalar alternative {n:?}"),
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Root {
    Member,
    Class(EClassId),
}
pub(super) struct View<'a> {
    g: &'a EGraph,
    root: EClassId,
    edit: Option<(&'a ENode, PredictedRewrite)>,
}
impl<'a> View<'a> {
    pub fn graph(g: &'a Graph) -> Self {
        Self {
            g: &g.g,
            root: g.root,
            edit: None,
        }
    }
    pub fn edit(b: &BoundEdit<'a>) -> Self {
        let prediction = b.graph.predict_rewrite(b.action, &mut Default::default());
        let root = prediction
            .root
            .expect("legal paired edit has no replacement");
        Self {
            g: b.graph,
            root,
            edit: Some((b.member, prediction)),
        }
    }
    fn class(&self, c: EClassId) -> Root {
        if let Some((_, p)) = &self.edit
            && c.index() >= p.base_classes
        {
            return Root::Class(c);
        }
        Root::Class(self.g.find(c))
    }
    fn member(&self, id: Root, i: usize) -> Option<&ENode> {
        match id {
            Root::Member => {
                if i == 0 {
                    Some(self.edit.as_ref().unwrap().0)
                } else {
                    None
                }
            }
            Root::Class(c) => {
                if let Some((_, p)) = &self.edit
                    && c.index() >= p.base_classes
                {
                    return (i == 0).then(|| &p.minted[c.index() - p.base_classes]);
                }
                self.g.nodes(c).nth(i)
            }
        }
    }
    pub fn read(&self, mut path: &[u16]) -> Option<u64> {
        let mut root = self.class(self.root);
        if self.edit.is_some() {
            let (&side, rest) = path.split_first().expect("missing rewrite side");
            root = match side {
                0 => Root::Member,
                1 => root,
                _ => panic!("invalid edit side"),
            };
            path = rest;
        }
        loop {
            let (&slot, rest) = path.split_first().expect("missing member slot");
            let n = self.member(root, usize::from(slot))?;
            let Some((&port, next)) = rest.split_first() else {
                return Some(symbol(n));
            };
            root = self.class(*n.children_slice().get(usize::from(port))?);
            path = next;
        }
    }
    // Propose paths for training once per unique class. Keep incoming ports
    // distinct even when they reach the same class. Probe the union of
    // proposed addresses on each example again to handle shared descendants.
    pub fn paths(&self) -> Vec<Vec<u16>> {
        let mut queue = VecDeque::new();
        if self.edit.is_some() {
            queue.push_back((Root::Member, vec![0]));
            queue.push_back((self.class(self.root), vec![1]));
        } else {
            queue.push_back((self.class(self.root), vec![]));
        }
        let mut expanded = BTreeSet::new();
        let mut out = vec![];
        while let Some((root, path)) = queue.pop_front() {
            if !expanded.insert(root) {
                continue;
            }
            for i in 0.. {
                let Some(n) = self.member(root, i) else { break };
                let mut address = path.clone();
                address.push(u16::try_from(i).expect("local path member slot overflow"));
                for (j, &child) in n.children_slice().iter().enumerate() {
                    let mut next = address.clone();
                    next.push(u16::try_from(j).unwrap());
                    if !expanded.contains(&self.class(child)) {
                        queue.push_back((self.class(child), next.clone()));
                    }
                    // Every immediate operand occurrence, including alias and back edges.
                    next.push(0);
                    out.push(next);
                }
                out.push(address);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_nonfirst_members_and_keeps_unrelated_ports_independent() {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let a = g.add(ENode::apply(OpKind::Add, &[x, x]));
        let two = g.add(ENode::constant(2.));
        let b = g.add(ENode::apply(OpKind::Mul, &[x, two]));
        let c = g.union(a, b);
        let r = g.add(ENode::apply(OpKind::Sub, &[c, y]));
        let s = g.add(ENode::apply(OpKind::Sub, &[c, x]));
        g.rebuild();
        for root in [r, s] {
            let view = View {
                g: &g,
                root,
                edit: None,
            };
            let left = view.read(&[0, 0, 0]).expect("head");
            let alt = view.read(&[0, 0, 1]).expect("alternative");
            assert_ne!(left, alt);
            assert_eq!(view.read(&[0, 0, 2]), None);
            assert!(view.paths().contains(&vec![0, 0, 1]));
            assert_eq!(
                view.read(&[0, 1, 0]),
                Some(if root == r { 0x301 } else { 0x300 })
            );
        }
    }
}
