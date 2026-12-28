//! Bind the retained matrix without specializing the expression.
#![cfg(feature = "std")]

use pixelflow_ir::{
    Binder, Bound, ExprArena, Fold, Kernel, Monoid, OpKind, Uniform, Variance,
    arena::{Admits, Parameter},
    fold::BoundEnd,
    operations::{FoldSchedule, MatrixError, OperationSummary, ROWS, UniformLoopError},
};

fn sum(end: Uniform, body: impl FnOnce(&Kernel) -> Kernel) -> Kernel {
    Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &end.kernel(), body)
}

#[test]
fn linked_fold_prices_survive_rebinding_and_nested_empty_ranges() {
    use pixelflow_ir::operations::LinkedRows;
    let [n, m] = [Uniform::new(0.), Uniform::new(0.)];
    let k = sum(n, |i| {
        sum(m, |j| Kernel::x().mul(j).add(i).sin().add(&Kernel::y()))
    });
    let weights =
        pixelflow_ir::kind::OpMap::from_fn(|op| usize::from(op.marshal().to_bytes()[0]) + 1);
    for scope in [FoldSchedule::Inline, FoldSchedule::Projected] {
        let s = k.operations().symbolic(scope).unwrap();
        let rows = s.contract(&weights).unwrap();
        let mut words = Vec::new();
        rows.write(&[m, n], |w| words.push(w)).unwrap();
        let slots = [Uniform::new(0.), Uniform::new(0.)];
        let mut iter = words.into_iter();
        let linked = LinkedRows::read(|| iter.next().unwrap(), &slots);
        assert_eq!(iter.next(), None);
        for a in [0., 1., 9., 17., 0.] {
            for b in [4., 0., 1., 12.] {
                let expected = rows
                    .bind(|id| Some(if id == n.identity() { a } else { b }))
                    .unwrap();
                let actual = linked
                    .bind(|id| Some(if id == slots[1].identity() { a } else { b }))
                    .unwrap();
                assert_eq!(actual, expected);
            }
        }
        assert!(linked.bind(|_| None).is_err());
        assert!(linked.bind(|_| Some(2.5)).is_err());
    }
}

#[test]
fn nested_folds_keep_products_and_per_index_support() {
    let n = Uniform::new(0.0);
    let m = Uniform::new(0.0);
    let field = sum(n, |i| {
        sum(m, |j| Kernel::x().add(i).mul(j).sin().add(&Kernel::y()))
    });
    let summary = field.operations();
    for schedule in [FoldSchedule::Inline, FoldSchedule::Projected] {
        let symbolic = summary.symbolic(schedule).unwrap();
        assert_eq!(symbolic.parameters().len(), 2);
        for a in [0_u64, 1, 3, 11] {
            for b in [0_u64, 1, 7, 2] {
                let bound = symbolic
                    .bind(|id| {
                        [(n.identity(), a as f32), (m.identity(), b as f32)]
                            .into_iter()
                            .find_map(|(u, v)| (u == id).then_some(v))
                    })
                    .unwrap();
                let mut counts = [b, a].into_iter();
                assert_eq!(
                    bound,
                    summary.matrix_for(schedule, |_| counts.next().unwrap())
                );
                assert_eq!(counts.next(), None);
                let (a, b) = (u128::from(a), u128::from(b));
                let xy = bound.row(Variance::COORDS);
                let adds = a * b + a * b.saturating_sub(1) + a.saturating_sub(1);
                match schedule {
                    FoldSchedule::Projected => {
                        assert_eq!(bound.row(Variance::X)[OpKind::Sin], a * b);
                        assert_eq!(bound.row(Variance::X)[OpKind::Add], a);
                        assert_eq!(xy[OpKind::Add], adds);
                    }
                    FoldSchedule::Inline => {
                        assert_eq!(xy[OpKind::Sin], a * b);
                        assert_eq!(xy[OpKind::Add], adds + a);
                    }
                }
            }
        }
    }
}

#[test]
fn identical_headers_can_have_different_bounds_and_share_a_closed_child() {
    let n = Uniform::new(4.0);
    let m = Uniform::new(4.0);
    let common = sum(n, |j| j.abs()).by_ref();
    let left = sum(n, |i| i.sin().add(&common));
    let right = sum(m, |i| i.cos().add(&common));
    let field = left.add(&right).add(&left);
    let summary = field.operations();
    let symbolic = summary.symbolic(FoldSchedule::Inline).unwrap();
    let mut reads = Vec::new();
    let bound = symbolic
        .bind(|id| {
            reads.push(id);
            if id == n.identity() {
                return Some(3.0);
            }
            (id == m.identity()).then_some(5.0)
        })
        .unwrap();
    assert_eq!(reads.len(), 2);
    assert!(reads.contains(&n.identity()) && reads.contains(&m.identity()));
    let fixed = bound.row(Variance::CONST);
    assert_eq!(fixed[OpKind::Abs], 3);
    assert_eq!(fixed[OpKind::Sin], 3);
    assert_eq!(fixed[OpKind::Cos], 5);
    let mut counts = [3, 3, 5].into_iter();
    let mut headers = vec![];
    assert_eq!(
        bound,
        summary.matrix(|h| {
            headers.push(h);
            counts.next().unwrap()
        })
    );
    assert_eq!(headers.len(), 3);
    assert!(headers.iter().all(|h| h == &headers[0]));
}

#[test]
fn linked_arguments_keep_the_original_bound_identity() {
    let scale = Uniform::new(1.0);
    let count = Uniform::new(1.0);
    let named = sum(count, |i| Kernel::x().mul(&scale.kernel()).add(i).sin()).by_ref();
    let swapped = named.at(Kernel::y(), Kernel::x());
    for (kernel, axes) in [(&named, Variance::X), (&swapped, Variance::Y)] {
        let symbolic = kernel
            .operations()
            .symbolic(FoldSchedule::Projected)
            .unwrap();
        assert_eq!(symbolic.parameters(), &[count.identity()]);
        assert_eq!(
            symbolic.bind(|id| (id == scale.identity()).then_some(7.0)),
            Err(MatrixError::Unbound(count.identity()))
        );
        let matrix = symbolic
            .bind(|id| (id == count.identity()).then_some(7.0))
            .unwrap();
        assert_eq!(matrix.row(axes)[OpKind::Sin], 7);
    }
}

#[test]
fn a_lower_bound_can_also_be_an_upper_bound() {
    let n = Uniform::new(1.0);
    let m = Uniform::new(1.0);
    let left = Kernel::over_values(Monoid::SUM, &n.kernel(), &m.kernel(), |i| i.sin());
    let right = Kernel::over_values(Monoid::PRODUCT, &m.kernel(), &Kernel::constant(7.), |i| {
        i.cos()
    });
    let field = left.add(&right);
    let symbolic = field.operations().symbolic(FoldSchedule::Inline).unwrap();
    for (a, b) in [(2_u32, 6_u32), (3, 3), (10, 8), (4, 1)] {
        let matrix = symbolic
            .bind(|id| {
                Some(if id == n.identity() {
                    a as f32
                } else {
                    b as f32
                })
            })
            .unwrap();
        let fixed = matrix.row(Variance::CONST);
        assert_eq!(fixed[OpKind::Sin], u128::from(b.saturating_sub(a)));
        assert_eq!(fixed[OpKind::Cos], u128::from(7_u32.saturating_sub(b)));
        assert_eq!(fixed[OpKind::Mul], u128::from(6_u32.saturating_sub(b)));
    }
}

#[test]
fn literal_strides_bind_without_parameters() {
    let mut arena = ExprArena::new();
    let i = Binder::from_slot(0).unwrap();
    let idx = arena.push_var(i.var());
    let body = arena.push_unary(OpKind::Sin, idx);
    let root = arena.push_reduce(
        Fold::strided(Monoid::SUM, i, 3),
        Bound::Lit(2),
        Bound::Lit(17),
        body,
    );
    let summary = OperationSummary::from_linked(&arena, root);
    drop(arena);
    let symbolic = summary.symbolic(FoldSchedule::Projected).unwrap();
    assert!(symbolic.parameters().is_empty());
    let matrix = symbolic
        .bind(|_| panic!("a literal has no inputs"))
        .unwrap();
    assert_eq!(matrix, summary.matrix(|h| h.known_range().unwrap().len()));
    assert_eq!(matrix.row(Variance::CONST)[OpKind::Sin], 5);
    assert_eq!(matrix.row(Variance::CONST)[OpKind::Add], 4);
}

#[test]
fn strip_coefficients_reconstruct_the_general_inline_matrix() {
    let n = Uniform::new(0.0);
    let field = sum(n, |i| Kernel::x().add(i).sin().add(&i.abs()));
    let summary = field.operations();
    let symbolic = summary.symbolic(FoldSchedule::Inline).unwrap();
    let strip = summary.uniform_loop(n).unwrap();
    assert!(matches!(
        summary.uniform_loop(Uniform::new(0.0)),
        Err(UniformLoopError::Range)
    ));
    for a in [0_u128, 1, 9, 1 << 24] {
        let matrix = symbolic.bind(|_| Some(a as f32)).unwrap();
        for axis in ROWS {
            for (op, &count) in matrix.row(axis).iter() {
                assert_eq!(
                    count,
                    strip.fixed.row(axis)[op]
                        + a * strip.step.row(axis)[op]
                        + a.saturating_sub(1) * strip.combine.row(axis)[op]
                );
            }
        }
    }
}

#[test]
fn invalid_and_unbound_counts_are_distinct_from_zero() {
    let n = Uniform::open(&Parameter {
        of: "repeat",
        name: "n",
        admits: Admits::Whole(4),
    });
    let field = sum(n, |i| i.sin());
    let symbolic = field.operations().symbolic(FoldSchedule::Inline).unwrap();
    assert_eq!(
        symbolic.bind(|_| None),
        Err(MatrixError::Unbound(n.identity()))
    );
    assert_eq!(
        symbolic.bind(|_| Some(5.)),
        Err(MatrixError::InvalidCount(n.identity()))
    );
    let m = Uniform::new(0.);
    let field = sum(m, |i| i.cos());
    let symbolic = field.operations().symbolic(FoldSchedule::Inline).unwrap();
    for v in [f32::NAN, f32::INFINITY, -1., 1.5, 16_777_218.] {
        assert_eq!(
            symbolic.bind(|_| Some(v)),
            Err(MatrixError::InvalidCount(m.identity()))
        );
    }
    assert_eq!(
        symbolic.bind(|_| Some(-0.0)).unwrap(),
        field.operations().matrix(|_| 0)
    );
}

#[test]
fn triangular_and_computed_bounds_refuse_independent_trips() {
    let mut arena = ExprArena::new();
    let i = Binder::from_slot(0).unwrap();
    let j = Binder::from_slot(1).unwrap();
    let inside = arena.push_var(i.var());
    let outside = arena.push_var(j.var());
    let inner = arena.push_reduce(
        Fold::new(Monoid::SUM, i),
        Bound::Lit(0),
        Bound::Value(outside),
        inside,
    );
    let outer = arena.push_reduce(
        Fold::new(Monoid::SUM, j),
        Bound::Lit(0),
        Bound::Lit(4),
        inner,
    );
    let two = arena.push_const(2.);
    let computed = arena.push_binary(OpKind::Add, two, two);
    let lower = arena.push_reduce(
        Fold::new(Monoid::SUM, i),
        Bound::Value(computed),
        Bound::Lit(7),
        inside,
    );
    for (root, end) in [(outer, BoundEnd::Hi), (lower, BoundEnd::Lo)] {
        let summary = OperationSummary::from_linked(&arena, root);
        assert_eq!(
            summary.symbolic(FoldSchedule::Inline).err(),
            Some(MatrixError::UnsupportedBound { reduction: 0, end })
        );
    }
}

#[test]
fn checked_overflow_only_escapes_a_demanded_product() {
    fn nested(depth: u32, n: Uniform, term: &Kernel) -> Kernel {
        if depth == 0 {
            return term.sin();
        }
        sum(n, |i| nested(depth - 1, n, &term.mul(i)))
    }
    let n = Uniform::new(0.0);
    let m = Uniform::new(0.0);
    let field = sum(m, |i| nested(6, n, i));
    let symbolic = field.operations().symbolic(FoldSchedule::Inline).unwrap();
    assert_eq!(symbolic.parameters().len(), 2);
    let bind = |a, b| symbolic.bind(|id| Some(if id == n.identity() { a } else { b }));
    assert_eq!(
        bind(2., 3.).unwrap().row(Variance::CONST)[OpKind::Sin],
        3 * 64
    );
    let max = Fold::EXACT_BOUND as f32;
    assert_eq!(bind(max, 1.), Err(MatrixError::Overflow));
    assert_eq!(bind(max, 0.).unwrap().row(Variance::CONST)[OpKind::Sin], 0);
}
