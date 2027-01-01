//! Check the work inside the generated branches, independent of temporary names.
use crate::ir::{ExprArena, ExprId, OpKind as Op};

#[test]
fn wgsl_guard_placement() {
    check(|a, root| crate::codegen::wgsl::pixels(a, root, &[]).unwrap());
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
            let branches: Vec<_> = code
                .match_indices("if (")
                .filter(|(i, _)| code[..*i].ends_with('\n') || *i == 0)
                .map(|(i, _)| i)
                .collect();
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

    use crate::ir::fold::{Binder, Bound, Monoid};
    let binder = Binder::from_slot(0).unwrap();
    let i = a.push_var(binder.var());
    let body = a.push_binary(Op::Add, i, x);
    let sum = a.push_monoid_fold((Monoid::SUM, binder), [Bound::Lit(0), Bound::Lit(12)], body);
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

#[test]
fn portable_allocation_prices_preserve_the_neutral_prior() {
    use crate::ir::PlatformCostVector;
    use crate::search::egraph::decision::allocation::Matrix;

    for model in [
        crate::codegen::web::search_model(),
        &crate::search::egraph::decision::SearchModel::from_cost_model(
            crate::codegen::metal_cost::cost_model().clone(),
        ),
        &crate::search::egraph::decision::SearchModel::from_cost_model(
            crate::codegen::wgsl_compute::cost_model().clone(),
        ),
    ] {
        let vector = model.costs.platform_vector();
        assert_eq!(vector.carry(), PlatformCostVector::NEUTRAL.carry());
        assert_eq!(model.allocation, Matrix::from_platform(vector));
    }
}

#[test]
fn portable_platforms_share_identical_cost_vector_shape_and_invariants() {
    use crate::ir::{OpKind, PLATFORM_COST_LEN, PlatformCostVector};
    use crate::search::egraph::CostModel;

    let platforms: [(&str, &PlatformCostVector, &CostModel); 3] = [
        (
            "wasm",
            crate::codegen::web::cost_vector(),
            crate::codegen::web::cost_model(),
        ),
        (
            "metal",
            crate::codegen::metal_cost::cost_vector(),
            crate::codegen::metal_cost::cost_model(),
        ),
        (
            "webgpu",
            crate::codegen::wgsl::cost_vector(),
            crate::codegen::wgsl_compute::cost_model(),
        ),
    ];

    let names = PlatformCostVector::column_names();
    assert_eq!(names.len(), PLATFORM_COST_LEN);

    for (label, vec, model) in platforms {
        let raw = vec.to_array();
        assert_eq!(
            raw.len(),
            PLATFORM_COST_LEN,
            "{label}: vector length mismatch"
        );
        assert_eq!(
            PlatformCostVector::from_array(raw),
            *vec,
            "{label}: round-trip mismatch"
        );
        assert_eq!(
            model.platform_vector(),
            vec,
            "{label}: CostModel drifted from PlatformCostVector"
        );
        assert_eq!(model.branch_cycles(), vec.branch_cycles(), "{label}");
        assert_eq!(
            model.guard_edge_min_work(),
            vec.guard_edge_min_work(),
            "{label}"
        );
        assert!(
            vec.branch_cycles() > 0,
            "{label}: branch_cycles must be > 0"
        );

        for op in OpKind::all() {
            let cost = vec.op_cost(op);
            assert_eq!(model.cost(op), cost, "{label}: {op:?}");
            if PlatformCostVector::is_priced_real_op(op) {
                assert!(cost > 0, "{label}: real op {op:?} must have non-zero cost");
            } else {
                assert_eq!(
                    cost, 0,
                    "{label}: leaf/structural/reinterpret op {op:?} must be free"
                );
            }
        }
    }

    // GPU backends carry higher warp/subgroup divergence branch costs than CPU.
    assert!(
        crate::codegen::metal_cost::cost_vector().branch_cycles()
            > PlatformCostVector::DEFAULT_BRANCH_CYCLES
    );
    assert!(
        crate::codegen::wgsl::cost_vector().branch_cycles()
            > PlatformCostVector::DEFAULT_BRANCH_CYCLES
    );
    // Active host exports agree with each other.
    assert_eq!(
        crate::codegen::platform_cost_model().platform_vector(),
        crate::codegen::platform_cost_vector()
    );
    assert_eq!(
        (*crate::codegen::PLATFORM_COST_MODEL).platform_vector(),
        crate::codegen::platform_cost_vector()
    );
}
