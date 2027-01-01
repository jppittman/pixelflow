//! Exact alternatives for fold indices. A reserved binder always denotes
//! an integer. Its narrower range belongs only to the enclosing reduction.
//! Never attach a fact from one loop to a shared variable class.
use super::{EClassId as Id, EGraph, ENode, OpKind as O};
use crate::ir::{Binder, ExprArena, KnownRange, Lit, Monoid, ShiftCount, Variance};
use crate::search::egraph::ShiftDirection;
use crate::search::representation::Exact;
use std::collections::{BTreeMap, BTreeSet};

// The same variable class can occur both in 0..5 and in 0..130. Keep
// exp2's clamp for the full binder domain, even for short literal loops.
// Its fractional part is always zero and the polynomial evaluates to 1.
fn exponent(g: &EGraph, node: &ENode) -> Option<(Id, O)> {
    if node.op() != Some(O::Exp2) {
        return None;
    }
    let operand = g.find(node.children_slice()[0]);
    let index = |id| {
        g.nodes(id)
            .any(|n| matches!(n, ENode::Var(v) if Binder::from_var(*v).is_some()))
    };
    if index(operand) {
        return Some((operand, O::IAdd));
    }
    g.nodes(operand).find_map(|n| {
        if n.op() != Some(O::Neg) {
            return None;
        }
        let id = g.find(n.children_slice()[0]);
        index(id).then_some((id, O::ISub))
    })
}

fn power(g: &mut EGraph, index: Id, op: O) -> Id {
    use crate::ir::passes::{EXP2_CLAMP, EXP2_POLY};
    const {
        assert!(EXP2_CLAMP == 126. && EXP2_POLY[0] == 1.);
    }
    let bias = g.add(ENode::Const(Lit::Int(127)));
    let limit = g.add(ENode::Const(Lit::Int(EXP2_CLAMP as i32)));
    let i = g.add(ENode::apply(O::TruncToInt, &[index]));
    let clamped = g.add(ENode::apply(O::IMin, &[i, limit]));
    let biased = g.add(ENode::apply(op, &[bias, clamped]));
    let bits = g.add(ENode::Shift {
        direction: ShiftDirection::Left,
        operand: biased,
        count: ShiftCount::from_literal(23.).expect("binary32 fraction width"),
    });
    g.add(ENode::apply(O::Float, &[bits]))
}

pub(super) fn seed(g: &mut EGraph) -> bool {
    let mut powers = Vec::new();
    let mut folds = Vec::new();
    for class in g.class_ids() {
        for node in g.nodes(class) {
            if let Some((i, op)) = exponent(g, node) {
                powers.push((class, i, op));
            }
            if let Some((fold, lo, hi, init, step)) = node.as_fold()
                && let Some((monoid, _, body)) =
                    crate::search::egraph::fold_rules::monoid_step(g, fold.acc(), [init, step])
                && matches!(
                    monoid,
                    Monoid::SUM | Monoid::MIN | Monoid::MAX | Monoid::PRODUCT
                )
                && let Some(range) = KnownRange::of(fold, lo, hi)
                && !range.is_empty()
                && g.variance(g.find(body)) == Variance::from_var(fold.binder().var())
            {
                folds.push((class, fold, monoid, range, g.find(body)));
            }
        }
    }
    let mut changed = false;
    for (class, fold, monoid, range, body) in folds {
        let axis = fold.binder().var();
        // Never recurse on the host stack. Keep a nested reduction opaque
        // here. It gets its own proof in the outer worklist.
        let mut stack = vec![(body, None)];
        let mut seen = BTreeSet::new();

        let is_exact_primitive = |op: O| matches!(op, O::Add | O::Sub | O::Mul | O::Min | O::Max);
        let is_exact_op = |op: O| {
            is_exact_primitive(op) || op.meaning().is_some_and(|m| m.all_ops(is_exact_primitive))
        };

        let mut exact = BTreeMap::<Id, Exact>::new();
        let mut scratch = ExprArena::new();
        while let Some((id, done)) = stack.pop() {
            let Some(node): Option<ENode> = done else {
                if !seen.insert(id) {
                    continue;
                }
                let mut choices = g.nodes(id);
                let n = *choices.next().expect("empty class");
                if choices.next().is_some()
                    || !matches!(n, ENode::Var(_) | ENode::Const(_))
                        && !n.op().is_some_and(is_exact_op)
                {
                    continue;
                }
                stack.push((id, Some(n)));
                stack.extend(n.children_slice().iter().map(|&v| (g.find(v), None)));
                continue;
            };
            let args = node.children_slice();
            {
                let a = &mut scratch;
                let read = |k: usize| exact.get(&g.find(args[k])).copied();
                let x = match node {
                    ENode::Var(i) if i == axis => Exact::index(i, range, a),
                    ENode::Const(Lit::Real(x)) => Exact::literal(x, a),
                    _ => match node.op() {
                        Some(op) if is_exact_primitive(op) => {
                            read(0).zip(read(1)).and_then(|(x, y)| x.binary(op, y, a))
                        }
                        Some(op) => op.meaning().and_then(|m| {
                            m.eval(read, |_, _| None, |prim, l, r| l.binary(prim, r, a))
                        }),
                        _ => None,
                    },
                };
                if let Some(x) = x {
                    exact.insert(id, x);
                }
            }
        }
        let Some(result) = exact.get(&body) else {
            continue;
        };
        if let Some(sum) = result.closed(monoid, range) {
            let literal = g.add(ENode::constant(sum));
            g.union(class, literal);
            changed = true;
        }
        let a = &mut scratch;
        if let Some(root) = result.reduction(
            crate::search::representation::MonoidRange {
                fold,
                monoid,
                range,
            },
            a,
        ) {
            let other = crate::search::egraph::insert(
                a.term(root),
                g,
                crate::search::egraph::Vocabulary::Runtime,
            )
            .expect("closed exact index reduction");
            g.union(class, other);
            changed = true;
        }
    }
    for (class, index, op) in powers {
        let alt = power(g, index, op);
        g.union(class, alt);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Bound, Fold};
    use crate::search::egraph::{CostModel, extract::extract};

    fn axis() -> Binder {
        Binder::from_slot(0).unwrap()
    }
    fn acc() -> Binder {
        Binder::from_slot(2).unwrap()
    }
    fn mfold(g: &mut EGraph, op: Monoid, stride: u64, [lo, hi]: [Bound<Id>; 2], body: Id) -> Id {
        let init = g.add(ENode::Const(op.identity()));
        let acc_c = g.add(ENode::Var(acc().var()));
        let step = g.add(ENode::apply(op.op(), &[acc_c, body]));
        g.add(ENode::fold(
            Fold::strided(axis(), acc(), stride),
            [lo, hi],
            [init, step],
        ))
    }
    fn sum(g: &mut EGraph, b: Id, start: u64, end: u64, stride: u64) -> Id {
        mfold(
            g,
            Monoid::SUM,
            stride,
            [Bound::Lit(start), Bound::Lit(end)],
            b,
        )
    }
    #[test]
    fn clamped_power_is_shared_across_short_long_and_other_monoids() {
        let mut g = EGraph::new();
        let v = g.add(ENode::Var(axis().var()));
        let p = g.add(ENode::apply(O::Exp2, &[v]));
        let short = sum(&mut g, p, 0, 5, 1);
        let long = sum(&mut g, p, 0, 130, 1);
        let minimum = mfold(&mut g, Monoid::MIN, 1, [Bound::Lit(0), Bound::Lit(5)], p);
        let product = mfold(
            &mut g,
            Monoid::PRODUCT,
            1,
            [Bound::Lit(0), Bound::Lit(5)],
            p,
        );
        assert!(seed(&mut g));
        g.rebuild();
        assert_eq!(g.nodes(g.find(p)).count(), 2);
        for id in [short, minimum, product, long] {
            assert_eq!(g.nodes(g.find(id)).count(), 1);
        }
        let mut prices = CostModel::latency_prior();
        prices.set_cost(O::Exp2, 1000);
        let chosen = |costs: &CostModel| {
            let (a, r, _) = extract(&g, g.find(short), costs);
            a.at(r).descendants().any(|n| n.kind() == O::Exp2)
        };
        assert!(!chosen(&prices));
        prices.set_cost(O::TruncToInt, 10000);
        assert!(chosen(&prices));
    }
    #[test]
    fn affine_and_square_sums_require_every_partial_sum_to_fit() {
        let mut g = EGraph::new();
        let v = g.add(ENode::Var(axis().var()));
        let half = g.add(ENode::constant(0.5));
        let t = g.add(ENode::apply(O::Mul, &[v, half]));
        let total = sum(&mut g, t, 1, 17, 4);
        let square = g.add(ENode::apply(O::Mul, &[t, t]));
        let good = sum(&mut g, square, 1, 17, 4);
        let bad = sum(&mut g, square, 0, 1024, 1);
        assert!(seed(&mut g));
        g.rebuild();
        assert!(
            g.nodes(g.find(total))
                .any(|n| n.literal() == Some(Lit::Real(14.)))
        );
        assert_eq!(g.nodes(g.find(bad)).count(), 1);
        assert_eq!(g.nodes(g.find(good)).count(), 2);
        let mut prices = CostModel::latency_prior();
        prices.set_cost(O::Mul, 1000);
        let (a, r, _) = extract(&g, g.find(good), &prices);
        assert!(
            a.at(r)
                .descendants()
                .any(|n| matches!(n.get(), crate::ir::ExprData::Fold(_))
                    && n.kids()[1].op() == Some(O::IAdd))
        );
    }
    #[test]
    fn negative_slope_uses_visited_endpoints_and_stays_local_to_the_fold() {
        let mut g = EGraph::new();
        let i = g.add(ENode::Var(axis().var()));
        let k = g.add(ENode::constant(-0.5));
        let t = g.add(ENode::apply(O::Mul, &[i, k]));
        let four = g.add(ENode::constant(4.));
        let body = g.add(ENode::apply(O::Add, &[four, t]));
        let cases =
            [(Monoid::SUM, 2.), (Monoid::MIN, -2.5), (Monoid::MAX, 3.5)].map(|(op, expected)| {
                let id = mfold(&mut g, op, 4, [Bound::Lit(1), Bound::Lit(17)], body);
                (id, expected)
            });
        let outer = Binder::from_slot(1).unwrap();
        let end = g.add(ENode::Var(outer.var()));
        let dynamic = mfold(
            &mut g,
            Monoid::SUM,
            1,
            [Bound::Lit(0), Bound::Value(end)],
            body,
        );
        assert!(seed(&mut g));
        g.rebuild();
        for (id, expected) in cases {
            assert!(
                g.nodes(g.find(id))
                    .any(|n| n.literal() == Some(Lit::Real(expected)))
            );
        }
        assert_eq!(g.nodes(g.find(dynamic)).count(), 1);
        assert_eq!(g.nodes(g.find(body)).count(), 1);
    }

    #[test]
    fn a_nonzero_decode_bound_cannot_enter_the_equality_class() {
        let mut g = EGraph::new();
        let i = g.add(ENode::Var(axis().var()));
        let [exact, needs_budget] = [8_388_608., 8_388_609.].map(|factor| {
            let k = g.add(ENode::constant(factor));
            let body = g.add(ENode::apply(O::Mul, &[i, k]));
            sum(&mut g, body, 0, 2, 1)
        });
        assert!(seed(&mut g));
        g.rebuild();
        assert!(g.nodes(g.find(exact)).count() > 1);
        assert_eq!(g.nodes(g.find(needs_budget)).count(), 1);
    }

    #[test]
    fn neg_mul_add_closes_exact_index_reductions_like_sub_mul() {
        let run = |fused: bool| {
            let mut g = EGraph::new();
            let i = g.add(ENode::Var(axis().var()));
            let half = g.add(ENode::constant(0.5));
            let four = g.add(ENode::constant(4.));
            // `4.0 - 0.5 * i` over `i in {1, 5, 9, 13}`:
            // values are `3.5, 1.5, -0.5, -2.5` -> SUM = 2.0, MIN = -2.5, MAX = 3.5.
            let body = if fused {
                g.add(ENode::apply(O::NegMulAdd, &[i, half, four]))
            } else {
                let prod = g.add(ENode::apply(O::Mul, &[i, half]));
                g.add(ENode::apply(O::Sub, &[four, prod]))
            };
            let ids = [Monoid::SUM, Monoid::MIN, Monoid::MAX]
                .map(|op| mfold(&mut g, op, 4, [Bound::Lit(1), Bound::Lit(17)], body));
            assert!(seed(&mut g));
            g.rebuild();
            ids.map(|id| {
                g.nodes(g.find(id))
                    .find_map(|n| match n.literal() {
                        Some(Lit::Real(v)) => Some(v),
                        _ => None,
                    })
                    .expect("expected closed exact literal")
            })
        };
        let unfused = run(false);
        let fused = run(true);
        assert_eq!(unfused, [2.0, -2.5, 3.5]);
        assert_eq!(fused, unfused);
    }

    #[test]
    fn abs_diff_is_read_through_its_meaning_like_abs_of_a_difference() {
        // The exact index domain has no reading of `Abs`, so a reduction over
        // `|i - 4|` stays open. `AbsDiff(i, 4)` means the same and must get
        // the same answer: neither closed by a wrong reading of the op, nor
        // treated differently from the two ops it means.
        let run = |fused: bool| {
            let mut g = EGraph::new();
            let i = g.add(ENode::Var(axis().var()));
            let four = g.add(ENode::constant(4.));
            let body = if fused {
                g.add(ENode::apply(O::AbsDiff, &[i, four]))
            } else {
                let difference = g.add(ENode::apply(O::Sub, &[i, four]));
                g.add(ENode::apply(O::Abs, &[difference]))
            };
            let ids = [Monoid::SUM, Monoid::MIN, Monoid::MAX]
                .map(|op| mfold(&mut g, op, 4, [Bound::Lit(1), Bound::Lit(17)], body));
            let changed = seed(&mut g);
            g.rebuild();
            let closed = ids.map(|id| g.nodes(g.find(id)).find_map(|n| n.literal()));
            (changed, closed)
        };
        let unfused = run(false);
        assert_eq!(unfused, (false, [None, None, None]));
        assert_eq!(run(true), unfused);
    }

    #[test]
    fn a_coordinate_is_not_an_integer_binder() {
        let mut g = EGraph::new();
        let v = g.add(ENode::Var(0));
        let p = g.add(ENode::apply(O::Exp2, &[v]));
        let k = g.add(ENode::constant(130.));
        let _root = mfold(&mut g, Monoid::SUM, 1, [Bound::Lit(0), Bound::Value(k)], p);
        assert!(!seed(&mut g));
    }
}
