use super::*;

#[test]
fn equivalent_cuts_have_two_classes_a_second_reader_requires_four() {
    let [a, b, c, ..] = COLUMNS;
    let parity = a ^ b ^ c;
    let count = |outputs: &[u32]| Partition::joint(7, outputs).blocks.len();
    assert_eq!(
        [
            count(&[a ^ b, c]),
            count(&[a, b ^ c]),
            count(&[parity]),
            count(&[parity, a])
        ],
        [4, 4, 2, 4]
    );
}

#[test]
fn joint_nonlinear_classes_and_variance() {
    let [a, b, c, ..] = COLUMNS;
    let mut p = Partition::joint(7, &[a & b, a | b]);
    assert_eq!(p.blocks, [0x11, 0x66, 0x88]);
    assert_eq!(p.support(), 3);
    p.refine(c);
    assert_eq!(p.blocks.len(), 6);
    assert_eq!(p.support(), 7);
    p.refine(a);
    assert_eq!(p.blocks.len(), 8);
}

#[test]
fn invisible_axis_is_absent_before_search() {
    use crate::ir::Variance;
    let mut g = EGraph::new();
    let [a, b, _] = words(&mut g);
    let both = apply(&mut g, O::BitAnd, [a, b]);
    let root = apply(&mut g, O::BitOr, [a, both]);
    assert_eq!(g.variance(root), Variance::X);
    assert!(seed(&mut g, root));
    g.rebuild();
    assert_eq!(g.find(root), g.find(a));
    assert_eq!(g.variance(root), Variance::X);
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
    assert_eq!(
        predicate_support(COLUMNS[0] & COLUMNS[1], 2).count_ones(),
        2
    );
    assert!(!seed(&mut g, and));
    let sum = apply(&mut g, O::Add, [a, b]);
    let x = apply(&mut g, O::BitXor, [sum, c]);
    let same = apply(&mut g, O::BitXor, [x, c]);
    assert!(!seed(&mut g, same));
}

#[test]
fn all_packed_boolean_residuals_on_four_atoms_preserve_the_full_domain() {
    for bits in 0..=u16::MAX {
        let chart = u32::from(bits) | (u32::from(bits) << 16);
        let support = predicate_support(chart, 4);
        for d in [1, 2, 4, 8] {
            assert_eq!(
                support & d != 0,
                (0..16u8).any(|v| ((chart >> v) ^ (chart >> (v ^ d))) & 1 != 0)
            );
        }
        for v in 0..16u8 {
            assert_eq!((chart >> v) & 1, (chart >> (v & support)) & 1);
        }
    }
}

#[test]
fn typed_word_cut_changes_the_shared_extracted_program_when_xor_is_repriced() {
    use crate::ir::{Kernel, LatticeShape, Word};
    use crate::search::egraph::CostModel;
    use crate::search::runtime::{runtime_optimizer, seed_with_witness};

    let a = Kernel::x().bits();
    let b = Kernel::y().bits();
    let c = Kernel::x().mul(&Kernel::y()).bits();
    let invert = Kernel::<Word>::word(u32::MAX);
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

#[test]
fn nonlinear_cut_has_two_classes_despite_two_live_inputs() {
    let [x, y, z, ..] = COLUMNS;
    let bits = (x & z) ^ y;
    let labels = [0, 1, 4, 5].map(|b| cofactor(bits, 5, b));
    assert_eq!(labels[0], labels[1]);
    assert_eq!(labels[0], labels[2]);
    assert_ne!(labels[0], labels[3]);
    assert_eq!(predicate_support(bits, 3), 7);
    for bound in 0..32u8 {
        for assignment in 0..32u8 {
            let row = cofactor(bits, bound, assignment & bound);
            assert_eq!((row >> (assignment & !bound)) & 1, (bits >> assignment) & 1);
        }
    }
}

#[test]
fn nonlinear_word_cut_constructs_a_shared_or_encoder() {
    let mut g = EGraph::new();
    let [a, b, c] = words(&mut g);
    let ac = apply(&mut g, O::BitAnd, [a, c]);
    let bc = apply(&mut g, O::BitAnd, [b, c]);
    let original = apply(&mut g, O::BitOr, [ac, bc]);
    let [x, y, z, ..] = COLUMNS;
    let bits = (x & z) | (y & z);
    assert_eq!(predicate_support(bits, 3).count_ones(), 3);
    assert_eq!(classes(bits, 3), vec![(0, 1), (z & !x & !y, 0b1110)]);
    assert!(seed(&mut g, original));
    g.rebuild();
    let encoder = apply(&mut g, O::BitOr, [a, b]);
    let residual = apply(&mut g, O::BitAnd, [encoder, c]);
    assert_eq!(g.find(original), g.find(residual));
}

#[test]
fn every_four_input_table_round_trips_through_the_sparse_partition() {
    for low in 0..=u16::MAX {
        let bits = u32::from(low) * 0x10001;
        let partition = classes(bits, 0b0101);
        let mut seen = 0;
        for (i, &(row, members)) in partition.iter().enumerate() {
            assert!(partition[..i].iter().all(|&(other, _)| row != other));
            assert_eq!(seen & members, 0);
            seen |= members;
            for b in [0, 1, 4, 5] {
                if members & (1 << b) == 0 {
                    continue;
                }
                for f in [0, 2, 8, 10] {
                    assert_eq!((row >> f) & 1, (bits >> (b | f)) & 1);
                }
            }
        }
        assert_eq!(seen, 0b110011);
    }
}

#[test]
fn all_joint_cuts_round_trip_over_every_free_completion() {
    let [a, b, c, d, e] = COLUMNS;
    let outputs = [(a & b) ^ c, (a | b) & d, (c & d) | e];
    for bound in 0..32u8 {
        let p = Partition::joint(bound, &outputs);
        let stride = p.blocks.len().next_power_of_two();
        for bits in outputs {
            let residual = p.decoder(bits);
            for x in 0..32u8 {
                let code = p
                    .blocks
                    .iter()
                    .position(|&m| m & (1 << (x & bound)) != 0)
                    .unwrap();
                let free = (0..(x & !bound)).filter(|v| v & bound == 0).count();
                assert_eq!((bits >> x) & 1, (residual >> (code + stride * free)) & 1);
            }
        }
    }
}

#[test]
fn readers_with_different_free_inputs_reuse_one_nonlinear_code() {
    let mut g = EGraph::new();
    let [a, b, c] = words(&mut g);
    let d = g.add(ENode::Const(Lit::Int(37)));
    let [x, y] = [c, d].map(|free| {
        let l = apply(&mut g, O::BitAnd, [a, free]);
        let r = apply(&mut g, O::BitAnd, [b, free]);
        apply(&mut g, O::BitOr, [l, r])
    });
    let root = apply(&mut g, O::IAdd, [x, y]);
    assert!(seed(&mut g, root));
    g.rebuild();
    let code = apply(&mut g, O::BitOr, [a, b]);
    for (out, free) in [(x, c), (y, d)] {
        let read = apply(&mut g, O::BitAnd, [code, free]);
        assert_eq!(g.find(out), g.find(read));
    }
}
