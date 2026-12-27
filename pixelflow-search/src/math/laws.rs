//! Paired declarations for the real algebra. The ordered repetitions of a
//! variable are equality rows. Predicates restrict their legal bindings.
use crate::egraph::{EClassId, EGraph, ENode, Rewrite, template::TemplateRewrite};
use pixelflow_ir::OpKind::*;
use pixelflow_ir::arena::{ExprArena, ExprId};

type Guard = fn(&EGraph, &[EClassId]) -> bool;
pub(crate) struct Law {
    pub(crate) name: &'static str,
    sides: fn(&mut ExprArena) -> [ExprId; 2],
    guard: Option<Guard>,
}

impl Law {
    pub(super) fn compile(&self) -> Box<dyn Rewrite> {
        let mut arena = ExprArena::new();
        let [lhs, rhs] = (self.sides)(&mut arena);
        let rule = TemplateRewrite::new(self.name, arena, lhs, rhs);
        Box::new(match self.guard {
            Some(guard) => rule.when(guard),
            None => rule,
        })
    }
}

fn real(g: &EGraph, id: EClassId) -> Option<f32> {
    g.nodes(g.find(id))
        .find_map(ENode::as_f32)
        .filter(|v| v.is_finite())
}

fn nonnegative(g: &EGraph, id: EClassId) -> bool {
    g.nodes(g.find(id)).any(|n| match n.op() {
        Some(Abs | Sqrt | Exp | Exp2) => true,
        Some(Mul) => n
            .binary_operands()
            .is_some_and(|(a, b)| g.find(a) == g.find(b)),
        Some(Max) => n
            .children_slice()
            .iter()
            .any(|&c| real(g, c).is_some_and(|v| v >= 0.)),
        _ => n.as_f32().is_some_and(|v| v.is_finite() && v >= 0.),
    })
}

fn integer(g: &EGraph, id: EClassId) -> bool {
    real(g, id).is_some_and(|v| v.fract() == 0.)
}

fn even(g: &EGraph, id: EClassId) -> bool {
    real(g, id).is_some_and(|v| v % 2. == 0.)
}

// Quotients are equal on the original domain, which already excludes a
// vanishing denominator. Refuse a known zero base before any cancellation.
fn quotient(g: &EGraph, v: &[EClassId]) -> bool {
    real(g, v[0]) != Some(0.)
}

pub(crate) const LAWS: &[Law] = &[
    Law {
        name: "sqrt-square",
        sides: |a| {
            let x = a.push_var(0);
            let square = a.push_binary(Mul, x, x);
            [a.push_unary(Sqrt, square), a.push_unary(Abs, x)]
        },
        guard: None,
    },
    Law {
        name: "square-sqrt",
        sides: |a| {
            let x = a.push_var(0);
            let root = a.push_unary(Sqrt, x);
            [a.push_binary(Mul, root, root), x]
        },
        guard: Some(|g, v| nonnegative(g, v[0])),
    },
    // The sign of x survives integer composition. With fractional outer
    // powers an even inner power discards that sign before taking the root.
    Law {
        name: "power-nested",
        sides: |a| {
            let [x, m, n] = [0, 1, 2].map(|i| a.push_var(i));
            let inner = a.push_binary(Pow, x, m);
            let product = a.push_binary(Mul, m, n);
            [a.push_binary(Pow, inner, n), a.push_binary(Pow, x, product)]
        },
        guard: Some(|g, v| nonnegative(g, v[0]) || (integer(g, v[1]) && integer(g, v[2]))),
    },
    Law {
        name: "power-even-root",
        sides: |a| {
            let [x, m, n] = [0, 1, 2].map(|i| a.push_var(i));
            let inner = a.push_binary(Pow, x, m);
            let magnitude = a.push_unary(Abs, x);
            let product = a.push_binary(Mul, m, n);
            [
                a.push_binary(Pow, inner, n),
                a.push_binary(Pow, magnitude, product),
            ]
        },
        guard: Some(|g, v| even(g, v[1]) && !integer(g, v[2]) && !nonnegative(g, v[0])),
    },
    Law {
        name: "sqrt-power",
        sides: |a| {
            let x = a.push_var(0);
            let n = a.push_var(1);
            let inner = a.push_binary(Pow, x, n);
            let magnitude = a.push_unary(Abs, x);
            let half = a.push_const(0.5);
            let exponent = a.push_binary(Mul, n, half);
            [
                a.push_unary(Sqrt, inner),
                a.push_binary(Pow, magnitude, exponent),
            ]
        },
        guard: Some(|g, v| even(g, v[1]) || nonnegative(g, v[0])),
    },
    Law {
        name: "power-of-square",
        sides: |a| {
            let x = a.push_var(0);
            let n = a.push_var(1);
            let square = a.push_binary(Mul, x, x);
            let magnitude = a.push_unary(Abs, x);
            let two = a.push_const(2.);
            let exponent = a.push_binary(Mul, n, two);
            [
                a.push_binary(Pow, square, n),
                a.push_binary(Pow, magnitude, exponent),
            ]
        },
        guard: None,
    },
    Law {
        name: "power-of-sqrt",
        sides: |a| {
            let x = a.push_var(0);
            let n = a.push_var(1);
            let root = a.push_unary(Sqrt, x);
            let half = a.push_const(0.5);
            let exponent = a.push_binary(Mul, n, half);
            [a.push_binary(Pow, root, n), a.push_binary(Pow, x, exponent)]
        },
        guard: Some(|g, v| nonnegative(g, v[0])),
    },
    Law {
        name: "power-quotient",
        sides: |a| {
            let [x, m, n] = [0, 1, 2].map(|i| a.push_var(i));
            let p = a.push_binary(Pow, x, m);
            let q = a.push_binary(Pow, x, n);
            let difference = a.push_binary(Sub, m, n);
            [a.push_binary(Div, p, q), a.push_binary(Pow, x, difference)]
        },
        guard: Some(quotient),
    },
    Law {
        name: "power-over-base",
        sides: |a| {
            let x = a.push_var(0);
            let n = a.push_var(1);
            let p = a.push_binary(Pow, x, n);
            let one = a.push_const(1.);
            let difference = a.push_binary(Sub, n, one);
            [a.push_binary(Div, p, x), a.push_binary(Pow, x, difference)]
        },
        guard: Some(quotient),
    },
    Law {
        name: "base-over-power",
        sides: |a| {
            let x = a.push_var(0);
            let n = a.push_var(1);
            let q = a.push_binary(Pow, x, n);
            let one = a.push_const(1.);
            let difference = a.push_binary(Sub, one, n);
            [a.push_binary(Div, x, q), a.push_binary(Pow, x, difference)]
        },
        guard: Some(quotient),
    },
    Law {
        name: "excess-over-min",
        sides: |a| {
            let x = a.push_var(0);
            let y = a.push_var(1);
            let low = a.push_binary(Min, x, y);
            let difference = a.push_binary(Sub, x, y);
            let zero = a.push_const(0.);
            [
                a.push_binary(Sub, x, low),
                a.push_binary(Max, difference, zero),
            ]
        },
        guard: None,
    },
    // A literal Div folds to its rounded quotient. Explicit Recip remains
    // the target estimate. Avoid reproducing 1 / d as its own child.
    Law {
        name: "constant-divisor",
        sides: |a| {
            let x = a.push_var(0);
            let d = a.push_var(1);
            let one = a.push_const(1.);
            let reciprocal = a.push_binary(Div, one, d);
            [a.push_binary(Div, x, d), a.push_binary(Mul, x, reciprocal)]
        },
        guard: Some(|g, v| {
            real(g, v[0]).is_none()
                && real(g, v[1]).is_some_and(|d| d != 0. && d.recip().is_normal())
        }),
    },
    Law {
        name: "subtract-product",
        sides: |a| {
            let [x, y, z] = [0, 1, 2].map(|i| a.push_var(i));
            let product = a.push_binary(Mul, y, z);
            let neg = a.push_unary(Neg, z);
            [
                a.push_binary(Sub, x, product),
                a.push_ternary(MulAdd, neg, y, x),
            ]
        },
        guard: None,
    },
    Law {
        name: "subtract-self",
        sides: |a| {
            let x = a.push_var(0);
            [a.push_binary(Sub, x, x), a.push_const(0.)]
        },
        guard: None,
    },
    Law {
        name: "subtract-zero",
        sides: |a| {
            let x = a.push_var(0);
            let zero = a.push_const(0.);
            [a.push_binary(Sub, x, zero), x]
        },
        guard: None,
    },
    // Ordered ports. Neither orientation requires spending a second
    // application on a commutative swap to expose the cancellation.
    Law {
        name: "add-difference",
        sides: |a| {
            let [x, y] = [0, 1].map(|i| a.push_var(i));
            let delta = a.push_binary(Sub, y, x);
            [a.push_binary(Add, x, delta), y]
        },
        guard: None,
    },
    Law {
        name: "difference-add",
        sides: |a| {
            let [x, y] = [0, 1].map(|i| a.push_var(i));
            let delta = a.push_binary(Sub, y, x);
            [a.push_binary(Add, delta, x), y]
        },
        guard: None,
    },
    Law {
        name: "equal-branches",
        sides: |a| {
            let [mask, x] = [0, 1].map(|i| a.push_var(i));
            [a.push_ternary(If, mask, x, x), x]
        },
        guard: None,
    },
];

/// At frame scope a contraction may return an existing input or zero.
/// The patterns consume only pointwise operations, so a captured term
/// stays at its original binder depth. Use the same compiled declarations
/// and binding guards as ordinary saturation, including symmetric ports.
pub(crate) fn frame() -> &'static crate::egraph::RuleSet {
    use crate::egraph::RuleSet;
    use pixelflow_ir::{ExprData, Lit};
    use std::sync::LazyLock;

    static FRAME: LazyLock<RuleSet> = LazyLock::new(|| {
        let rules = super::all_math_rules()
            .into_iter()
            .filter(|r| {
                let mut a = ExprArena::new();
                let (Some(lhs), Some(rhs)) = (r.lhs_template(&mut a), r.rhs_template(&mut a))
                else {
                    // Computed rules have no declarative contraction certificate.
                    return false;
                };
                matches!(
                    *a.at(rhs),
                    ExprData::Var(_) | ExprData::Const(Lit::Real(0.))
                ) && a.at(lhs).descendants().all(|n| {
                    matches!(
                        *n,
                        ExprData::Var(_) | ExprData::Const(_) | ExprData::Op(Add | Sub | Mul | If)
                    )
                })
            })
            .collect();
        RuleSet::new(rules)
    });
    &FRAME
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::{Budget, Optimizer, RuleSet};

    #[test]
    fn cancel_powers_in_the_production_graph() {
        let mut opt = Optimizer::production().budget(Budget::Applications(768));
        let mut g = opt.egraph();
        let x = g.add(ENode::Var(0));
        let [quarter, two, three, four, five] =
            [0.25, 2., 3., 4., 5.].map(|v| g.add(ENode::constant(v)));
        let [cube, fourth, fifth] = [three, four, five].map(|n| g.add(ENode::apply(Pow, &[x, n])));
        let root = g.add(ENode::apply(Pow, &[fourth, quarter]));
        let quotient = g.add(ENode::apply(Div, &[fifth, cube]));
        let square = g.add(ENode::apply(Pow, &[x, two]));
        let fourth_root = g.add(ENode::apply(Sqrt, &[fourth]));
        let abs = g.add(ENode::apply(Abs, &[x]));
        let square_abs = g.add(ENode::apply(Mul, &[abs, abs]));
        let product = g.add(ENode::apply(Mul, &[x, x]));
        let spine = g.add(ENode::apply(Sqrt, &[product]));
        let result = opt.run(&mut g, spine);
        assert_eq!(g.find(root), g.find(abs));
        assert_eq!(g.find(quotient), g.find(square));
        assert_eq!(g.find(fourth_root), g.find(square_abs));
        assert_eq!(g.find(spine), g.find(abs));
        let (a, id) = result.to_arena(g.graph(), spine);
        assert_eq!(a.at(id).kind(), Abs);
    }

    #[test]
    fn nearby_exponents_cannot_take_a_shortcut_through_square_expansion() {
        let mut opt = Optimizer::production().budget(Budget::Applications(768));
        let mut g = opt.egraph();
        let x = g.add(ENode::Var(0));
        let near_two = g.add(ENode::constant(f32::from_bits(2f32.to_bits() + 1)));
        let power = g.add(ENode::apply(Pow, &[x, near_two]));
        let root = g.add(ENode::apply(Sqrt, &[power]));
        let square = g.add(ENode::apply(Mul, &[x, x]));
        let abs = g.add(ENode::apply(Abs, &[x]));
        let _ = opt.run(&mut g, root);
        assert_ne!(g.find(power), g.find(square));
        assert_ne!(g.find(root), g.find(abs));
    }

    #[test]
    fn reject_invalid_bindings_before_ranking() {
        let rules = RuleSet::runtime();
        let mut g = EGraph::new();
        let [x, y] = [0, 1].map(|i| g.add(ENode::Var(i)));
        let [zero, half, two, three, close] = [0., 0.5, 2., 3., f32::from_bits(2f32.to_bits() + 1)]
            .map(|v| g.add(ENode::constant(v)));
        let mixed = g.add(ENode::apply(Mul, &[x, y]));
        let cube = g.add(ENode::apply(Pow, &[x, three]));
        let approx = g.add(ENode::apply(Pow, &[x, close]));
        let other = g.add(ENode::apply(Pow, &[y, two]));
        let singular = g.add(ENode::apply(Pow, &[zero, two]));
        let pos = g.add(ENode::apply(Exp, &[x]));
        let power = g.add(ENode::apply(Pow, &[pos, y]));
        let matches = |name, node: ENode| {
            let rule = rules
                .indices()
                .map(|i| rules.rule(i))
                .find(|r| r.name() == name)
                .unwrap();
            rule.apply(&g, x, &node).is_some()
        };
        assert!(!matches("sqrt-square", ENode::apply(Sqrt, &[mixed])));
        assert!(!matches(
            "power-quotient",
            ENode::apply(Div, &[cube, other])
        ));
        assert!(!matches(
            "power-quotient",
            ENode::apply(Div, &[singular, singular])
        ));
        assert!(!matches("constant-divisor", ENode::apply(Div, &[x, zero])));
        for base in [cube, approx] {
            assert!(!matches(
                "power-even-root",
                ENode::apply(Pow, &[base, half])
            ));
            assert!(!matches("power-nested", ENode::apply(Pow, &[base, half])));
        }
        assert!(matches("power-nested", ENode::apply(Pow, &[power, x])));
        assert!(matches("power-nested", ENode::apply(Pow, &[cube, two])));
    }

    #[test]
    fn share_the_clamped_residual_and_offer_the_literal_and_fused_forms() {
        let mut opt = Optimizer::production().budget(Budget::Applications(768));
        let mut g = opt.egraph();
        let [x, y] = [0, 1].map(|i| g.add(ENode::Var(i)));
        let [zero, period, slope, scale] = [0., 0.16, 0.9, 6.25].map(|v| g.add(ENode::constant(v)));
        let low = g.add(ENode::apply(Min, &[x, y]));
        let excess = g.add(ENode::apply(Sub, &[x, low]));
        let diff = g.add(ENode::apply(Sub, &[x, y]));
        let clamped = g.add(ENode::apply(Max, &[diff, zero]));
        let product = g.add(ENode::apply(Mul, &[low, slope]));
        let bx = g.add(ENode::apply(Sub, &[x, product]));
        let quotient = g.add(ENode::apply(Div, &[bx, period]));
        opt.saturate_term(&mut g);
        assert_eq!(g.find(excess), g.find(clamped));
        let scaled = g.add(ENode::apply(Mul, &[bx, scale]));
        assert_eq!(g.find(quotient), g.find(scaled));
        let neg = g.add(ENode::constant(-0.9));
        let fused = g.add(ENode::apply(MulAdd, &[neg, low, x]));
        assert_eq!(g.find(bx), g.find(fused));
    }
}
