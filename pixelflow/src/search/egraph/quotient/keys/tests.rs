use super::*;

fn eval(d: &Diagram, mut f: Function, input: usize) -> bool {
    while let Some((i, arms)) = d.split(f) {
        f = arms[input >> i & 1];
    }
    f == TRUE
}

fn code(d: &Diagram, obs: &std::collections::BTreeSet<Function>, x: usize) -> Vec<bool> {
    obs.iter().map(|&f| eval(d, f, x)).collect()
}

#[test]
fn joint_nonlinear_classes_and_variance() {
    let mut d = Diagram::default();
    let [a, b, c] = [0, 1, 2].map(|i| d.variable(i));
    let and = d.binary(O::BitAnd, [a, b]);
    let or = d.binary(O::BitOr, [a, b]);
    let parity = d.binary(O::BitXor, [a, b]);
    let parity = d.binary(O::BitXor, [parity, c]);
    let mut count = |outputs: &[Function]| {
        let obs = d.quotient(outputs, 3);
        (0..8)
            .map(|x| code(&d, &obs, x))
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    assert_eq!(count(&[and, or]), 3);
    assert_eq!(count(&[and, or, c]), 6);
    assert_eq!(count(&[and, or, c, a]), 8);
    assert_eq!(count(&[parity]), 2);
    assert_eq!(count(&[parity, a]), 4);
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
    let [a, b, _c] = words(&mut g);
    // If a were observed to be zero, a&b would not depend on b. The
    // other assignments disprove that local claim at this boundary.
    let and = apply(&mut g, O::BitAnd, [a, b]);
    assert_eq!(g.variance(and), crate::ir::Variance::COORDS);
    assert!(!seed(&mut g, and));
    let ra = g.add(ENode::apply(O::Float, &[a]));
    let rb = g.add(ENode::apply(O::Float, &[b]));
    let fsum = apply(&mut g, O::Add, [ra, rb]);
    assert!(!seed(&mut g, fsum));
}

#[test]
fn every_four_input_function_has_exact_derivatives_and_classes() {
    use crate::ir::{arena::Axis, library};
    let mut d = Diagram::default();
    for chart in 0..=u16::MAX {
        let [lo, hi] = chart.to_le_bytes();
        let f = d.branch(3, [lo.into(), hi.into()]);
        let support = d.support(f);
        let obs = d.quotient(&[f], 2);
        for i in 0..4 {
            let diff = match i {
                0 => library::derivative(&mut d, f, Axis::X),
                1 => library::derivative(&mut d, f, Axis::Y),
                _ => d.difference(f, i),
            };
            assert_eq!(support.contains(&i), diff != 0);
            for x in 0..16 {
                assert_eq!(
                    eval(&d, diff, x),
                    ((chart >> x) ^ (chart >> (x ^ (1 << i)))) & 1 != 0
                );
            }
        }
        for x in 0..4 {
            for y in 0..x {
                assert_eq!(
                    code(&d, &obs, x) == code(&d, &obs, y),
                    ((chart >> x) ^ (chart >> y)) & 0x1111 == 0
                );
            }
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

#[test]
fn nonlinear_word_cut_constructs_a_shared_or_encoder() {
    let mut g = EGraph::new();
    let [a, b, c] = words(&mut g);
    let ac = apply(&mut g, O::BitAnd, [a, c]);
    let bc = apply(&mut g, O::BitAnd, [b, c]);
    let original = apply(&mut g, O::BitOr, [ac, bc]);
    assert!(seed(&mut g, original));
    g.rebuild();
    let encoder = apply(&mut g, O::BitOr, [a, b]);
    let residual = apply(&mut g, O::BitAnd, [encoder, c]);
    assert_eq!(g.find(original), g.find(residual));
}

#[test]
fn all_joint_cuts_round_trip_over_every_free_completion() {
    for mask in 0..32usize {
        let mut d = Diagram::default();
        let mut positions = [0, 1, 2, 3, 4];
        positions.sort_by_key(|i| mask & (1 << i) == 0);
        let [a, b, c, e, h] =
            [0, 1, 2, 3, 4].map(|i| d.variable(positions.iter().position(|&p| p == i).unwrap()));
        let ab = d.binary(O::BitAnd, [a, b]);
        let either = d.binary(O::BitOr, [a, b]);
        let ce = d.binary(O::BitAnd, [c, e]);
        let outputs = [
            d.binary(O::BitXor, [ab, c]),
            d.binary(O::BitAnd, [either, e]),
            d.binary(O::BitOr, [ce, h]),
        ];
        let bound = mask.count_ones() as usize;
        let obs = d.quotient(&outputs, bound);
        for x in 0..1 << bound {
            for y in 0..x {
                let equal = (0..(32 >> bound)).all(|u| {
                    outputs
                        .iter()
                        .all(|&f| eval(&d, f, x | (u << bound)) == eval(&d, f, y | (u << bound)))
                });
                assert_eq!(code(&d, &obs, x) == code(&d, &obs, y), equal);
            }
        }
    }
}

#[test]
fn wide_nonlinear_residuals_discharge_an_axis_before_saturation() {
    let mut g = EGraph::new();
    let [x, y, _] = words(&mut g);
    let mut left = y;
    let mut right = y;
    for k in 1..=80 {
        let word = g.add(ENode::Const(Lit::Int(k)));
        left = apply(&mut g, O::BitXor, [left, word]);
        right = apply(&mut g, O::BitXor, [word, right]);
    }
    let a = apply(&mut g, O::BitAnd, [x, left]);
    let b = apply(&mut g, O::BitAnd, [x, right]);
    let zero = apply(&mut g, O::BitXor, [a, b]);
    assert_eq!(g.variance(zero), crate::ir::Variance::CONST);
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
