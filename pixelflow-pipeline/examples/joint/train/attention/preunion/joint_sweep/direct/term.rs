//! A selected term is a graph with one member per class. Reading a
//! fitted key follows only its requested ports, including a named body.
use super::*;
use pixelflow_ir::{ExprData, Term};
use std::collections::{BTreeSet, VecDeque};

fn token(data: &ExprData) -> u64 {
    match data {
        ExprData::Op(o) => op(*o),
        ExprData::Const(l) => lit(*l),
        ExprData::Var(i) => 0x300 + u64::from(*i),
        ExprData::Reduce(h) => 0x200 + u64::from(h.fold().combine_op().marshal().to_bytes()[0]),
        ExprData::Uniform(_) => 4,
        ExprData::Buffer(_) => 5,
        ExprData::Ref(_) => 6,
        ExprData::Apply(_) => 7,
        ExprData::Param(_) => 8,
        ExprData::Precision(_) => 14,
        ExprData::Placeholder(_) => panic!("attention requires a closed binder"),
    }
}

fn body(t: Term<'_>) -> Option<Term<'_>> {
    match t.node().get() {
        ExprData::Ref(r) | ExprData::Apply(r) => Some(r.kernel().term()),
        _ => None,
    }
}

/// The shared grammar alternates member and operand indices. A nonzero
/// member may be available before extraction but is absent from a term.
pub(super) fn read(mut t: Term<'_>, path: &[u16]) -> Option<u64> {
    let (&member, ports) = path.split_first().expect("missing term member");
    let (edges, rest) = ports.as_chunks::<2>();
    assert!(rest.is_empty(), "incomplete path");
    if member != 0 {
        return None;
    }
    for edge in edges {
        if edge[1] != 0 {
            return None;
        }
        t = if edge[0] == u16::MAX {
            body(t)?
        } else {
            t.at(t.node().children().nth(usize::from(edge[0]))?)
        };
    }
    Some(token(t.node().get()))
}

/// Discover paths in breadth-first source order. Every reader contributes
/// its direct edge, and only the first shortest visit expands a producer.
pub(super) fn paths(t: Term<'_>) -> Vec<Vec<u16>> {
    let mut expanded = BTreeSet::new();
    let mut queue = VecDeque::from([(t, vec![0])]);
    let mut result = Vec::new();
    while let Some((term, path)) = queue.pop_front() {
        let node = term.node();
        // Node storage stays borrowed throughout the walk, across all bodies.
        // Its address only elides duplicate visits. It never enters a key.
        if expanded.insert(std::ptr::from_ref(node.get())) {
            let mut enqueue = |port, child| {
                let mut next = path.clone();
                next.extend([port, 0]);
                queue.push_back((child, next));
            };
            for (i, child) in node.children().enumerate() {
                let port = u16::try_from(i).expect("operand port overflow");
                assert_ne!(port, u16::MAX, "operand overlaps reference-body port");
                enqueue(port, term.at(child));
            }
            if let Some(definition) = body(term) {
                enqueue(u16::MAX, definition);
            }
        }
        result.push(path);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{ExprArena, OpKind};
    #[test]
    fn both_reads_survive_but_shared_producer_expands_once() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let p = a.push_unary(OpKind::Sin, x);
        let r = a.push_binary(OpKind::Add, p, p);
        let t = a.term(r);
        let path = paths(t);
        assert_eq!(
            path,
            vec![vec![0], vec![0, 0, 0], vec![0, 1, 0], vec![0, 0, 0, 0, 0]]
        );
        assert_eq!(read(t, &[0, 1, 0, 0, 0]), Some(0x300));
        assert_eq!(read(t, &[0, 1, 1]), None);
        assert_eq!(read(t, &[0, u16::MAX, 0]), None);
    }

    #[test]
    fn probes_keep_operand_order_and_arbitrary_depth() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let mut r = a.push_binary(OpKind::Sub, x, y);
        for _ in 0..80 {
            r = a.push_unary(OpKind::Sin, r);
        }
        let t = a.term(r);
        let paths = paths(t);
        assert_eq!(paths.len(), 83);
        assert_eq!(read(t, &paths[81]), Some(0x300));
        assert_eq!(read(t, &paths[82]), Some(0x301));
    }
}
