use super::*;
use crate::egraph::CostModel;

fn costs() -> CostModel {
    let mut costs = CostModel::latency_prior();
    for (op, cost) in [
        (OpKind::Lt, 1),
        (OpKind::If, 1),
        (OpKind::Abs, 60),
        (OpKind::Neg, 100),
        (OpKind::Add, 1),
    ] {
        costs.set_cost(op, cost);
    }
    costs
}

#[test]
fn repeated_guard_is_not_an_independent_coin_flip() {
    for active in [true, false] {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let m = g.add(ENode::apply(OpKind::Lt, &[x, y]));
        let work = g.add(ENode::apply(OpKind::Neg, &[x]));
        let inner = g.add(ENode::apply(OpKind::If, &[m, work, y]));
        let args = if active { [m, inner, y] } else { [m, y, inner] };
        let outer = g.add(ENode::apply(OpKind::If, &args));
        let (tree, shared) = extract_dag_objectives(&g, outer, &costs(), LatticeShape::POINT);
        // Shared pays the mask once. Tree pays its second use inside the outer arm.
        assert_eq!(tree.total_cost, if active { 53 } else { 3 });
        assert_eq!(shared.dag_cost, if active { 53 } else { 3 });
    }
}

#[test]
fn unconditional_reader_forgets_the_guard() {
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let y = g.add(ENode::Var(1));
    let m = g.add(ENode::apply(OpKind::Lt, &[x, y]));
    let work = g.add(ENode::apply(OpKind::Neg, &[x]));
    let inner = g.add(ENode::apply(OpKind::If, &[m, work, y]));
    let outer = g.add(ENode::apply(OpKind::If, &[m, inner, y]));
    let root = g.add(ENode::apply(OpKind::Add, &[outer, inner]));
    let (tree, _) = extract_dag_objectives(&g, root, &costs(), LatticeShape::POINT);
    assert_eq!(tree.total_cost, 1 + 52 + 2 + 26);
}

#[test]
fn late_finite_guard_beats_the_first_exit_from_a_cycle() {
    // A = abs(x) = if x<0 { B } else { x }
    // B = -x = if x<0 { A } else { -A }
    // A settles at 60 before B at 100, but A via B costs only 52.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    let m = g.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let a = g.add(ENode::apply(OpKind::Abs, &[x]));
    let b = g.add(ENode::apply(OpKind::Neg, &[x]));
    let neg_a = g.add(ENode::apply(OpKind::Neg, &[a]));
    let other_a = g.add(ENode::apply(OpKind::If, &[m, b, x]));
    let other_b = g.add(ENode::apply(OpKind::If, &[m, a, neg_a]));
    g.union(a, other_a);
    g.union(b, other_b);
    g.rebuild();
    let check = |costs: &CostModel| {
        let (tree, shared) = extract_dag_objectives(&g, g.find(a), costs, LatticeShape::POINT);
        for answer in [tree, shared] {
            assert_eq!(answer.dag_cost, 52);
            assert_eq!(answer.total_cost, 52);
            assert_eq!(answer.to_arena(g.as_frozen()).0.len(), 5);
        }
    };
    let mut model = costs();
    check(&model);
    // Force a tie on the primary row. The late improvement is entirely
    // in the secondary score, despite its longer critical path.
    model.extraction.member = decision::member::Weights::ZERO;
    model.extraction.member_tie = decision::member::Weights {
        work: 1,
        ..decision::member::Weights::ZERO
    };
    check(&model);
}

#[test]
fn demand_changes_which_representation_wins() {
    // abs(x) = m ? (m ? -x : 0) : x. Independent discounts
    // would give the two guards a price of 28 instead of 53.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    let mask = g.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[x]));
    let inner = g.add(ENode::apply(OpKind::If, &[mask, neg, zero]));
    let outer = g.add(ENode::apply(OpKind::If, &[mask, inner, x]));
    let abs = g.add(ENode::apply(OpKind::Abs, &[x]));
    let root = g.union(outer, abs);
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Abs, 40);
    let picked = extract_dag(&g, g.find(root), &prices);
    assert_eq!(picked.dag_cost, 40);
    let (arena, id) = picked.to_arena(g.as_frozen());
    assert_eq!(arena.at(id).kind(), OpKind::Abs);
}

#[test]
fn a_discounted_back_edge_cannot_purchase_recursion() {
    // A = abs(x), B = -(-A), A = x < 0 ? B : x.
    // Taking B looks cheap at 33, but B's only witness already needs A.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    let mask = g.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let a = g.add(ENode::apply(OpKind::Abs, &[x]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[a]));
    let b = g.add(ENode::apply(OpKind::Neg, &[neg]));
    let indirect = g.add(ENode::apply(OpKind::If, &[mask, b, x]));
    let root = g.union(a, indirect);
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Neg, 1);
    let (tree, shared) = extract_dag_objectives(&g, g.find(root), &prices, LatticeShape::POINT);
    for answer in [tree, shared] {
        assert_eq!(answer.dag_cost, 60);
        let (arena, id) = answer.to_arena(g.as_frozen());
        assert_eq!(arena.at(id).kind(), OpKind::Abs);
    }
}

#[test]
fn a_second_improvement_reprices_the_first_winner() {
    // All three classes denote |x|. Initially A, B, C cost 40, 60, 100.
    // A via B costs 32. Then B via C costs 52, bringing A down to 28.
    // The back edge from C keeps the entire example in one component.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    // x < 1 leaves x <= 0 undecided. The old x < 0 implied it,
    // so demand correctly stopped discounting the second branch.
    let one = g.add(ENode::constant(1.0));
    let lt = g.add(ENode::apply(OpKind::Lt, &[x, one]));
    let le = g.add(ENode::apply(OpKind::Le, &[x, zero]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[x]));
    let a = g.add(ENode::apply(OpKind::Abs, &[x]));
    let b = g.add(ENode::apply(OpKind::Abs, &[neg]));
    let c = g.add(ENode::apply(OpKind::Max, &[x, neg]));
    let via_b = g.add(ENode::apply(OpKind::If, &[lt, b, x]));
    let via_c = g.add(ENode::apply(OpKind::If, &[le, c, x]));
    let redundant = g.add(ENode::apply(OpKind::Abs, &[a]));
    let via_a = g.add(ENode::apply(OpKind::Abs, &[redundant]));
    g.union(a, via_b);
    g.union(b, via_c);
    g.union(c, via_a);
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Abs, 40);
    prices.set_cost(OpKind::Neg, 20);
    prices.set_cost(OpKind::Max, 80);
    prices.set_cost(OpKind::Le, 1);
    let (tree, shared) = extract_dag_objectives(&g, g.find(a), &prices, LatticeShape::POINT);
    for answer in [tree, shared] {
        assert_eq!(answer.dag_cost, 28);
        assert_eq!(answer.total_cost, 28);
    }
}

#[test]
fn interval_proof_changes_the_winner_without_deleting_either_arm() {
    // abs(x) = x < 0 ? (x < 10 ? -x : 0) : x.
    // A second independent discount would make the guarded form cost 28.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.));
    let ten = g.add(ENode::constant(10.));
    let negative = g.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let small = g.add(ENode::apply(OpKind::Gt, &[ten, x]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[x]));
    let inner = g.add(ENode::apply(OpKind::If, &[small, neg, zero]));
    let outer = g.add(ENode::apply(OpKind::If, &[negative, inner, x]));
    let priced = extract_dag(&g, outer, &costs());
    assert!(priced.dag_cost >= 52);
    let abs = g.add(ENode::apply(OpKind::Abs, &[x]));
    let root = g.union(outer, abs);
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Gt, 1);
    prices.set_cost(OpKind::Abs, 40);
    let answer = extract_dag(&g, g.find(root), &prices);
    assert_eq!(answer.dag_cost, 40);
    let (arena, id) = answer.to_arena(g.as_frozen());
    assert_eq!(arena.at(id).kind(), OpKind::Abs);
}
