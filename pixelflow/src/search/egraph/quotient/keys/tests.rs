use super::*;

fn key(rows: &[u8]) -> Space {
    let mut result = Space::default();
    for &r in rows {
        result.insert(r);
    }
    result
}

fn representative(space: Space, bits: u8) -> u8 {
    space.0.iter().enumerate().fold(0, |v, (i, row)| {
        v | (((bits & row).count_ones() as u8 & 1) << i)
    })
}

#[test]
fn equivalent_cuts_have_two_classes_a_second_reader_requires_four() {
    let q1 = key(&[0b011, 0b100]);
    let q2 = key(&[0b001, 0b110]);
    let common = q1.common(q2, 3);
    let shared = common.joint(key(&[1]));
    assert_eq!(common, key(&[0b111]));
    let count = |space| {
        (0..8)
            .map(|v| representative(space, v))
            .collect::<BTreeSet<_>>()
            .len()
    };
    assert_eq!([q1, q2, common, shared].map(count), [4, 4, 2, 4]);
    for assignment in 0..8 {
        let alone = representative(common, assignment);
        let both = representative(shared, assignment);
        assert_eq!(alone, assignment.count_ones() as u8 & 1);
        assert_eq!(both & 1, assignment & 1);
        for t in 0..=1 {
            let residual = |x: u8| (x.count_ones() as u8 ^ t) & 1;
            assert_eq!(residual(assignment), residual(alone));
            assert_eq!(residual(assignment), residual(both));
        }
    }
}

fn apply(g: &mut EGraph, op: O, xy: [EClassId; 2]) -> EClassId {
    g.add(ENode::apply(op, &xy))
}
fn parity(g: &mut EGraph, xy: [EClassId; 2]) -> EClassId {
    let a = apply(g, O::BitAnd, xy);
    let b = apply(g, O::BitOr, xy);
    apply(g, O::BitXor, [a, b])
}
fn words(g: &mut EGraph) -> [EClassId; 3] {
    [0, 1, 2].map(|i| {
        let real = g.add(ENode::Var(i));
        g.add(ENode::apply(O::Bits, &[real]))
    })
}

#[test]
fn last_reader_changes_live_keys_in_the_real_graph() {
    let mut g = EGraph::new();
    let [a, b, c] = words(&mut g);
    let ab = apply(&mut g, O::BitXor, [a, b]);
    let bc = apply(&mut g, O::BitXor, [b, c]);
    let x = parity(&mut g, [ab, c]);
    let y = parity(&mut g, [a, bc]);
    let root = g.union(x, y);
    g.rebuild();
    let root = g.find(root);
    let demand = apply(&mut g, O::IAdd, [root, a]);
    let inspect = |id| {
        let mut graph = g.clone();
        assert!(seed(&mut graph, id));
        graph.rebuild();
        let has = |inputs: [EClassId; 2]| {
            graph
                .nodes(graph.find(root))
                .any(|n| *n == ENode::apply(O::BitXor, &inputs))
        };
        [has([ab, c]), has([a, bc])]
    };
    // a is only a live independent reader of the combined root.
    assert_eq!(inspect(root), [true, false]);
    assert_eq!(inspect(demand), [true, true]);
}

#[test]
fn no_projection_from_a_restricted_slice_or_a_floating_point_addition() {
    let mut g = EGraph::new();
    let [a, b, c] = words(&mut g);
    // If a were observed to be zero, a&b would not depend on b. The
    // other assignments disprove that local claim at this boundary.
    let and = apply(&mut g, O::BitAnd, [a, b]);
    assert_eq!(Space::invariant(COLUMNS[0] & COLUMNS[1], 2).rank(), 2);
    assert!(!seed(&mut g, and));
    let sum = apply(&mut g, O::Add, [a, b]);
    let x = apply(&mut g, O::BitXor, [sum, c]);
    let same = apply(&mut g, O::BitXor, [x, c]);
    assert!(!seed(&mut g, same));
}

#[test]
fn all_packed_boolean_residuals_on_four_atoms_preserve_the_full_domain() {
    for bits in 0..=u16::MAX {
        let proof = Space::invariant(u32::from(bits) | (u32::from(bits) << 16), 4);
        for v in 0..16 {
            let projected = representative(proof, v);
            assert_eq!((bits >> v) & 1, (bits >> projected) & 1);
        }
    }
}

#[test]
fn typed_word_cut_changes_the_shared_extracted_program_when_xor_is_repriced() {
    use crate::ir::{Bits, Kernel, LatticeShape};
    use crate::search::egraph::CostModel;
    use crate::search::runtime::{runtime_optimizer, seed_with_witness};

    let a = Kernel::x().bits();
    let b = Kernel::y().bits();
    let c = Kernel::x().mul(&Kernel::y()).bits();
    let invert = Bits::constant(u32::MAX);
    // all-equal(a,b,c) = (a & b & c) | !(a | b | c)
    // = !((a XOR c) | (b XOR c)).
    let original = a
        .and(&b)
        .and(&c)
        .or(&a.or(&b).or(&c).xor(&invert))
        .into_kernel();
    let shape = LatticeShape::new([64, 64]);
    let optimizer = runtime_optimizer(shape);
    let (graph, source) = seed_with_witness(original.term(), &optimizer).expect("word kernel");
    let choose = |xor| {
        let mut costs = CostModel::latency_prior();
        costs.set_cost(O::BitAnd, 100);
        costs.set_cost(O::BitOr, 1);
        costs.set_cost(O::BitXor, xor);
        let dag =
            crate::search::egraph::extract::extract_dag_scoped(&graph, source.root, &costs, shape);
        let (arena, id) = dag.to_arena(graph.as_frozen());
        [O::BitAnd, O::BitXor].map(|op| {
            arena
                .at(id)
                .descendants()
                .filter(|n| n.kind() == op)
                .count()
        })
    };
    assert_eq!(choose(1), [0, 3]);
    assert_eq!(choose(1_000_000), [2, 1]);
}
