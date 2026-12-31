//! Lower a projected replacement to the graph's typed edits. The binding
//! ranker reads their ordered producer classes, and the growth predictor and
//! commit point share their allocation order. No rule names enter this step.

use super::{Column, EClassId, ENode, Lit, OpKind, RewriteAction, Schema};
use crate::search::math::trig::Sign;

impl Schema {
    /// The matcher has already checked repeated variables. Gather just the
    /// inputs the action needs, directly from the declaration's projection.
    pub(super) fn production_action(&self, wiring: &[EClassId]) -> RewriteAction {
        use Column::{Gate as G, Input as I, Literal as C};
        use OpKind::{Add, Div, Ln, Log2, Mul, Neg, Pow, Recip, Sin, Sub};
        use RewriteAction as A;

        if let Some((template, indices)) = &self.declaration {
            return template.instantiate(indices.iter().map(|&i| wiring[i]).collect());
        }
        let rhs = self
            .rhs
            .as_ref()
            .expect("production edit needs a paired declaration");
        let route = self.ports.output.as_slice();
        let at = |i: usize| wiring[route[i]];
        // Side::append numbers occurrences in postorder, so gate arities
        // determine their children. Check repetition on the projection itself:
        // two different inputs can happen to coincide in the current graph.
        match rhs.cols.as_slice() {
            [I(0)] => A::Union(at(0)),
            [C(lit)] => A::Create(ENode::Const(*lit)),
            [I(0), G(op, _)] => A::Create(ENode::apply(*op, &[at(0)])),
            [I(0), I(1), G(Add, _)] if route[0] == route[1] => A::Halving { a: at(0) },
            [I(0), I(1), G(op, _)] => A::Create(ENode::apply(*op, &[at(0), at(1)])),
            [I(0), I(1), I(2), G(op, _)] => A::Create(ENode::apply(*op, &[at(0), at(1), at(2)])),

            [C(Lit::Real(2.0)), I(0), G(Mul, _)] => A::Doubling { a: at(0) },
            [I(0), G(func, _), G(Neg, _)] => A::OddParity {
                func: *func,
                inner: at(0),
            },
            [I(0), I(1), G(log_op @ (Ln | Log2), _), G(Mul, _)] => A::LogPower {
                log_op: *log_op,
                base: at(1),
                exponent: at(0),
            },
            [I(0), I(1), G(inverse @ (Neg | Recip), _), G(target, _)] => A::Canonicalize {
                target: *target,
                inverse: *inverse,
                a: at(0),
                b: at(1),
            },
            [I(0), G(func, _), I(1), G(other, _), G(target_op, _)] if func == other => {
                A::Homomorphism {
                    func: *func,
                    target_op: *target_op,
                    a: at(0),
                    b: at(1),
                }
            }
            [I(0), I(1), I(2), G(Add, _), G(Pow, _)] => A::PowerCombine {
                base: at(0),
                exp_a: at(1),
                exp_b: at(2),
            },
            [I(0), I(1), I(2), G(outer, _), G(inner, _)] if outer == inner => A::Associate {
                op: *outer,
                a: at(0),
                b: at(1),
                c: at(2),
            },
            [I(0), I(1), G(op, _), I(2), G(other, _)] if op == other => A::ReverseAssociate {
                op: *op,
                a: at(0),
                b: at(1),
                c: at(2),
            },
            [I(0), I(1), I(2), G(outer, _), G(inner, _)]
                if outer.arity() == 2 && inner.arity() == 2 =>
            {
                A::Factor {
                    outer: *outer,
                    inner: *inner,
                    common: at(0),
                    unique_l: at(1),
                    unique_r: at(2),
                }
            }
            [
                I(0),
                I(1),
                G(outer, _),
                I(2),
                I(3),
                G(other, _),
                G(inner, _),
            ] if outer == other && outer.arity() == 2 && route[0] == route[2] => A::Distribute {
                outer: *outer,
                inner: *inner,
                a: at(0),
                b: at(1),
                c: at(3),
            },
            [I(0), I(1), G(Add, _), I(2), I(3), G(Sub, _), G(Mul, _)]
                if route[0] == route[2] && route[1] == route[3] =>
            {
                A::DiffOfSquares { a: at(0), b: at(1) }
            }

            [I(0), I(1), G(Add, _), G(trig_op, _)] => A::ReverseAngleAddition {
                trig_op: *trig_op,
                a: at(0),
                b: at(1),
            },
            [
                I(0),
                I(1),
                G(Add, _),
                G(Sin, _),
                C(Lit::Real(2.0)),
                G(Div, _),
            ] if route[0] == route[1] => A::HalfAngleProduct { x: at(0) },
            [
                I(0),
                G(f, _),
                I(1),
                G(g, _),
                G(Mul, _),
                I(2),
                G(h, _),
                I(3),
                G(k, _),
                G(Mul, _),
                G(sign @ (Add | Sub), _),
            ] if route[0] == route[2] && route[1] == route[3] => A::AngleAddition {
                term1_op1: *f,
                term1_op2: *g,
                term2_op1: *h,
                term2_op2: *k,
                term2_sign: if *sign == Add {
                    Sign::Plus
                } else {
                    Sign::Minus
                },
                a: at(0),
                b: at(1),
            },
            // The two independent squares are allocated before the cross
            // term. The graph's ExpandSquare builder preserves that order.
            [
                I(0),
                I(1),
                G(Mul, _),
                C(Lit::Real(2.0)),
                I(2),
                I(3),
                G(Mul, _),
                G(Mul, _),
                G(Add, _),
                I(4),
                I(5),
                G(Mul, _),
                G(Add, _),
            ] if route[0] == route[1]
                && route[1] == route[2]
                && route[3] == route[4]
                && route[4] == route[5] =>
            {
                A::ExpandSquare { a: at(0), b: at(3) }
            }
            cols => panic!("no typed production edit for {cols:?} with projection {route:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::{EGraph, RuleSet};

    #[test]
    fn production_actions_preserve_every_declared_producer_in_order() {
        let rules = RuleSet::runtime();
        let mut paired = 0;
        for idx in rules.indices() {
            let rule = rules.rule(idx);
            let Some(schema) = Schema::derive(rule) else {
                continue;
            };
            if schema.rhs.is_none() {
                continue;
            }
            paired += 1;
            // A fresh arena preserves the RHS construction order even if a
            // literal was already interned for the LHS (the exponent in x²).
            let mut arena = crate::ir::arena::ExprArena::new();
            let root = rule
                .rhs_template(&mut arena)
                .expect("missing paired output");
            let rhs = super::super::Side::lower(&arena, root);
            for coincident in [false, true] {
                let mut graph = EGraph::new();
                let mut resolve = |&v: &u8| graph.add(ENode::Var(if coincident { 0 } else { v }));
                let wiring: Vec<_> = schema.lhs.variables.iter().map(&mut resolve).collect();
                // Independent of the production route, gather by variable name.
                let expected = rhs.emit(&rhs.variables.iter().map(resolve).collect::<Vec<_>>());
                let action = schema.production_action(&wiring);
                assert!(!matches!(action, RewriteAction::Plan(_)), "{}", rule.name());
                let mut scratch = Default::default();
                let reference = graph.predict_rewrite(&expected, &mut scratch);
                let actual = graph.predict_rewrite(&action, &mut scratch);
                assert_eq!(actual.root, reference.root, "{}", rule.name());
                assert_eq!(actual.minted, reference.minted, "{}", rule.name());
            }
        }
        assert_eq!(paired, 65 + crate::search::math::laws::LAWS.len());
    }
}
