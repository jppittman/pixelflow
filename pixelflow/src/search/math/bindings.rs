//! Shared operand projections for the math matchers.

use crate::ir::OpKind;
use crate::search::egraph::decision::binding;
use crate::search::egraph::{EClassId, EGraph, ENode};

fn unary(node: &ENode, kind: OpKind) -> Option<EClassId> {
    let ENode::Op { op, children } = node else {
        return None;
    };
    (*op == kind && children.len() == 1).then(|| children[0])
}

/// Retain original member positions even when other operators intervene.
/// Trig patterns probe many large classes without a single matching operation.
pub(super) fn unary_members(
    graph: &EGraph,
    class: EClassId,
    kind: OpKind,
) -> impl Iterator<Item = (u128, EClassId)> + '_ {
    graph
        .may_hold(class, kind)
        .then(|| graph.nodes(class))
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(move |(i, node)| Some((i as u128, unary(node, kind)?)))
}

/// Place a unary match at the corresponding operand of the root.
pub(super) fn unary_operand(
    graph: &EGraph,
    source: binding::Operand,
    kind: OpKind,
) -> impl Iterator<Item = (binding::Inputs, EClassId)> + '_ {
    use binding::Operand::{Left, Right, Swapped};
    let (Left(class) | Right(class) | Swapped(class)) = source;
    unary_members(graph, class, kind).map(move |(member, arg)| {
        let mut row = binding::Inputs::default();
        match source {
            Left(_) => row.left_member = member,
            Right(_) | Swapped(_) => row.right_member = member,
        }
        if matches!(source, Swapped(_)) {
            row.swap_root = 1;
        } else {
            row.ordered = 1;
        }
        (row, arg)
    })
}

/// Bind x in outer(inner(x)). The inner operation occupies port zero.
pub(super) fn nested_unary<'g>(
    graph: &'g EGraph,
    node: &ENode,
    [outer, inner]: [OpKind; 2],
) -> impl Iterator<Item = (binding::Inputs, EClassId)> + 'g {
    unary(node, outer)
        .into_iter()
        .flat_map(move |class| unary_operand(graph, binding::Operand::Left(class), inner))
}

/// Bind x in a product x*x only after comparing canonical children.
pub(super) fn squares(
    graph: &EGraph,
    source: binding::Operand,
) -> impl Iterator<Item = (binding::Inputs, EClassId)> + '_ {
    source
        .binary(graph, OpKind::Mul)
        .filter_map(|(row, a, b)| (graph.find(a) == graph.find(b)).then_some((row, a)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::OpKind::{Add, Cos, Mul, Neg, Pow, Sin, Sub};
    use crate::search::egraph::decision::SearchModel;
    use crate::search::egraph::{Budget, Optimizer, Rewrite, RuleSet};
    use crate::search::math::{algebra, exp, parity, trig};

    fn optimizer(rule: Box<dyn Rewrite>, weights: binding::Weights) -> Optimizer {
        let mut model = SearchModel::default();
        model.exploration.binding = weights;
        Optimizer::production()
            .rules(RuleSet::new(vec![rule]))
            .model(&model)
            .budget(Budget::Applications(1))
    }

    fn alternatives(graph: &mut EGraph) -> [EClassId; 2] {
        let x = graph.add(ENode::Var(0));
        let zero = graph.add(ENode::constant(0.0));
        [x, graph.add(ENode::apply(Add, &[x, zero]))]
    }

    #[test]
    fn power_combine_joins_on_the_base_before_ranking() {
        // x⁴ = (x²)² and x⁶ = (x²)³. The first pair has different bases.
        for (left_member, right_member, winner) in [(0, 0, 0), (0, 1, 1), (1, 1, 0), (2, 1, 0)] {
            let mut opt = optimizer(
                exp::PowerCombine::new(),
                binding::Weights {
                    left_member,
                    right_member,
                    ..Default::default()
                },
            );
            let mut g = opt.egraph();
            let x = g.add(ENode::Var(0));
            let [two, three, four, six] = [2.0, 3.0, 4.0, 6.0].map(|n| g.add(ENode::constant(n)));
            let pow = |x, n| ENode::apply(Pow, &[x, n]);
            let square = g.add(pow(x, two));
            let [a, b, c, d] = [
                pow(x, four),
                pow(square, two),
                pow(square, three),
                pow(x, six),
            ]
            .map(|p| g.add(p));
            let left = g.union(a, b);
            let right = g.union(c, d);
            g.rebuild();
            let root = g.add(ENode::apply(Mul, &[left, right]));
            let sums = [[four, six], [two, three]].map(|args| g.add(ENode::apply(Add, &args)));
            let expected = [pow(x, sums[0]), pow(square, sums[1])];
            assert_eq!(opt.saturate_term(&mut g).applications, 1);
            assert!(g.nodes(root).any(|n| n == &expected[winner]));
            assert!(!g.nodes(root).any(|n| n == &expected[1 - winner]));
        }
    }

    #[test]
    fn reverse_angle_checks_both_arguments_before_pricing_ports() {
        for (swap_left, winner) in [(0, 0), (1, 1)] {
            let mut opt = optimizer(
                trig::ReverseAngleAddition::new(),
                binding::Weights {
                    swap_left,
                    ..Default::default()
                },
            );
            let mut g = opt.egraph();
            let ax = alternatives(&mut g);
            let b = g.add(ENode::Var(1));
            let [sa, sc] = ax.map(|a| g.add(ENode::apply(Sin, &[a])));
            let [ca, cc] = ax.map(|a| g.add(ENode::apply(Cos, &[a])));
            let sb = g.add(ENode::apply(Sin, &[b]));
            let cb = g.add(ENode::apply(Cos, &[b]));
            let [l0, l1, r0, r1] = [[cb, sa], [sc, cb], [cc, sb], [ca, sb]]
                .map(|pair| g.add(ENode::apply(Mul, &pair)));
            let left = g.union(l0, l1);
            let right = g.union(r0, r1);
            g.rebuild();
            let root = g.add(ENode::apply(Add, &[left, right]));
            let expected = ax.map(|a| {
                let sum = g.add(ENode::apply(Add, &[a, b]));
                ENode::apply(Sin, &[sum])
            });
            assert_eq!(opt.saturate_term(&mut g).applications, 1);
            assert!(g.nodes(root).any(|n| n == &expected[winner]));
            assert!(!g.nodes(root).any(|n| n == &expected[1 - winner]));
        }
    }

    #[test]
    fn parity_prices_reuse_of_a_later_negation() {
        for (minted, winner) in [(0, 0), (1, 1)] {
            let mut opt = optimizer(
                parity::ParityNegation::<parity::CosParity>::new(),
                binding::Weights {
                    minted,
                    ..Default::default()
                },
            );
            let mut g = opt.egraph();
            let xs = alternatives(&mut g);
            let [a, b] = xs.map(|x| g.add(ENode::apply(Neg, &[x])));
            let arg = g.union(a, b);
            g.rebuild();
            let root = g.add(ENode::apply(Cos, &[arg]));
            let expected = xs.map(|x| ENode::apply(Cos, &[x]));
            g.add(expected[1]);
            assert_eq!(opt.saturate_term(&mut g).applications, 1);
            assert!(g.nodes(root).any(|n| n == &expected[winner]));
            assert!(!g.nodes(root).any(|n| n == &expected[1 - winner]));
        }
    }

    #[test]
    fn cancellation_prices_commutation_and_rejects_unrelated_sums() {
        for (swap_left, winner) in [(0, 0), (1, 1)] {
            let mut opt = optimizer(
                algebra::Cancellation::<algebra::AddNeg>::new(),
                binding::Weights {
                    swap_left,
                    ..Default::default()
                },
            );
            let mut g = opt.egraph();
            let xs = alternatives(&mut g);
            let y = g.add(ENode::Var(1));
            let z = g.add(ENode::Var(2));
            let [a, b] = [[y, xs[0]], [xs[1], y]].map(|pair| g.add(ENode::apply(Add, &pair)));
            let arg = g.union(a, b);
            g.rebuild();
            let bad = g.add(ENode::apply(Sub, &[arg, z]));
            let root = g.add(ENode::apply(Sub, &[arg, y]));
            assert_eq!(opt.saturate_term(&mut g).applications, 1);
            assert_eq!(g.nodes(bad).count(), 1);
            assert_eq!(g.find(root), g.find(xs[winner]));
            assert_ne!(g.find(root), g.find(xs[1 - winner]));
        }
    }

    #[test]
    fn half_angle_joins_by_argument_and_pythagorean_is_only_a_predicate() {
        for (right_member, winner) in [(0, 0), (1, 1)] {
            let mut opt = optimizer(
                trig::HalfAngleProduct::new(),
                binding::Weights {
                    right_member,
                    ..Default::default()
                },
            );
            let mut g = opt.egraph();
            let xs = alternatives(&mut g);
            let [a, b] = xs.map(|x| g.add(ENode::apply(Sin, &[x])));
            // Class membership follows insertion order, regardless of the union arguments.
            let [d, c] = [xs[1], xs[0]].map(|x| g.add(ENode::apply(Cos, &[x])));
            let sin = g.union(a, b);
            let cos = g.union(d, c);
            g.rebuild();
            assert_eq!(g.nodes(cos).next(), Some(&ENode::apply(Cos, &[xs[1]])));
            let sums = xs.map(|x| ENode::apply(Add, &[x, x]));
            g.add(ENode::apply(Mul, &[sin, cos]));
            assert_eq!(opt.saturate_term(&mut g).applications, 1);
            let count = g.node_count();
            g.add(sums[winner]);
            assert_eq!(g.node_count(), count);
            g.add(sums[1 - winner]);
            assert_eq!(g.node_count(), count + 1);

            let [ss, cc] = [sin, cos].map(|x| g.add(ENode::apply(Mul, &[x, x])));
            let sum = ENode::apply(Add, &[ss, cc]);
            let site = g.add(sum);
            assert!(matches!(trig::Pythagorean::new().apply(&g, site, &sum),
                Some(crate::search::egraph::RewriteAction::Create(n)) if n.is_const(1.0)));
        }
    }
}
