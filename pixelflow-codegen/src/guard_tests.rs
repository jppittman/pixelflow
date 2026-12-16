//! Check the work inside the generated branches, independent of temporary names.
use pixelflow_ir::{ExprArena, ExprId, OpKind as Op};

#[test]
fn wgsl_guard_placement() {
    check(|a, root| crate::wgsl::pixels(a, root, &[]).unwrap());
}

pub(crate) fn check(source: impl Fn(&ExprArena, ExprId) -> String) {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let m = a.push_binary(Op::Gt, x, y);
    let v = a.push_unary(Op::Sqrt, x);
    let w = a.push_binary(Op::Mul, v, y);
    let left = a.push_ternary(Op::If, m, v, y);
    let right = a.push_ternary(Op::If, m, w, x);
    let siblings = a.push_binary(Op::Add, left, right);
    let inner = a.push_binary(Op::Lt, x, y);
    let blend = a.push_ternary(Op::If, inner, w, v);
    let nested = a.push_ternary(Op::If, m, blend, y);
    let opposite = a.push_ternary(Op::If, m, x, v);
    let complementary = a.push_binary(Op::Add, right, opposite);
    let zero = a.push_const(0.);
    let other = a.push_binary(Op::Gt, x, zero);
    let second = a.push_ternary(Op::If, other, w, y);
    let cheap = a.push_binary(Op::Add, left, second);
    let costly = a.push_ternary(Op::If, m, w, y);
    let independent = a.push_binary(Op::Add, costly, second);
    // The same work breaks even when the masks need a mixed-sign blend.
    let inverted = a.push_ternary(Op::If, other, y, w);
    let mixed = a.push_binary(Op::Add, costly, inverted);
    let dependent = a.push_binary(Op::Gt, left, zero);
    let last = a.push_ternary(Op::If, dependent, v, x);
    let chained = a.push_binary(Op::Add, left, last);

    for (root, depth) in [
        (siblings, 1),
        (nested, 1),
        (complementary, 0),
        (chained, 0),
        (cheap, 0),
        (mixed, 0),
        (independent, 1),
    ] {
        let code = source(&a, root);
        let mut level = 0usize;
        let mut roots = Vec::new();
        for line in code.lines() {
            if line.starts_with("if (") {
                level += 1;
            }
            if line.contains("sqrt(") {
                roots.push(level);
            }
            if line == "}" && level > 0 {
                level -= 1;
            }
        }
        assert_eq!(roots, [depth], "{root:?}\n{code}");
        if root == complementary {
            assert!(
                code.find("sqrt(").unwrap() < code.find("if (").unwrap(),
                "{code}"
            );
        }
        if root == nested {
            let branches: Vec<_> = code.match_indices("if (").map(|(i, _)| i).collect();
            assert_eq!(branches.len(), 2, "{code}");
            assert!(
                (branches[0]..branches[1]).contains(&code.find("sqrt(").unwrap()),
                "{code}"
            );
        }
        if root == cheap {
            assert!(!code.contains(" || "), "{code}");
        }
        if root == independent {
            assert!(code.contains(" || "), "{code}");
        }
    }

    use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
    let binder = Binder::from_slot(0).unwrap();
    let i = a.push_var(binder.var());
    let body = a.push_binary(Op::Add, i, x);
    let sum = a.push_reduce(
        Fold::new(Monoid::SUM, binder),
        Bound::Lit(0),
        Bound::Lit(12),
        body,
    );
    let l = a.push_ternary(Op::If, m, sum, zero);
    let r = a.push_ternary(Op::If, other, sum, zero);
    let result = a.push_binary(Op::Add, l, r);
    let code = source(&a, result);
    let (_, branch) = code.split_once(" || ").expect("independent fold guards");
    let (_, guarded) = branch.split_once("if (").expect("guard around fold");
    let loops = |s: &str| s.matches("loop {").count() + s.matches("while (true) {").count();
    assert_eq!(loops(&code), 1, "{code}");
    assert_eq!(loops(guarded), 1, "{code}");
}
