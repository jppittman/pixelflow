//! Specialize operation prices first, then bind uniform trip counts and
//! compare schedules without walking the expression or its columns again.

use crate::ir::{
    Fold, Kernel, LatticeShape, Monoid, OpKind, Uniform,
    operations::{FoldSchedule, MatrixError},
};
use crate::search::{
    egraph::CostModel,
    runtime::tiles::{
        Frequencies,
        cache_cost::{DecisionMatrix, Inputs},
    },
};

fn sum(n: Uniform, body: impl FnOnce(&Kernel) -> Kernel) -> Kernel {
    Kernel::over_values(Monoid::SUM, &Kernel::constant(0.), &n.kernel(), body)
}

#[test]
fn early_contraction_matches_full_matrices_on_shared_and_nested_work() {
    let n = Uniform::new(0.);
    let m = Uniform::new(0.);
    let shared = sum(n, |j| Kernel::y().mul(j).cos()).by_ref();
    let nested = sum(n, |i| {
        Kernel::over_values(Monoid::PRODUCT, &n.kernel(), &m.kernel(), |j| {
            Kernel::x().add(i).mul(j).sin().add(&shared)
        })
    });
    let field = nested.add(&shared).add(&nested);
    let mut only_cos = CostModel::zero();
    only_cos.set_cost(OpKind::Cos, 1);
    for schedule in [FoldSchedule::Inline, FoldSchedule::Projected] {
        let matrix = field.operations().symbolic(schedule).unwrap();
        for weights in [&CostModel::latency_prior(), &only_cos] {
            let priced = matrix.contract(weights.costs()).unwrap();
            for (a, b) in [(0, 7), (1, 2), (3, 7), (4, 4), (7, 3)] {
                let value = |id| {
                    if id == n.identity() {
                        return Some(a as f32);
                    }
                    (id == m.identity()).then_some(b as f32)
                };
                let mut reads = 0;
                let rows = priced
                    .bind(|id| {
                        reads += 1;
                        value(id)
                    })
                    .unwrap();
                assert_eq!(reads, 2);
                let counts = matrix.bind(value).unwrap();
                assert_eq!(rows, counts.contract(weights.costs()).unwrap());
                if weights.cost(OpKind::Cos) == 1 {
                    assert_eq!(rows, [0, 0, a, 0], "the closed child is paid once");
                }
                for shape in [LatticeShape::POINT, LatticeShape::new([13, 7])] {
                    for visits in [Frequencies::rows(shape), Frequencies::projected(shape)] {
                        assert_eq!(
                            visits.contract(rows).unwrap(),
                            visits.price(&counts, weights)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn both_uniforms_can_switch_a_direct_evaluation_to_an_exact_x_strip() {
    // The same X-only producer is read on each row at the same pixel centres.
    // A strip writes one f32 per X, then supplies one exact read per pixel.
    let n = Uniform::new(0.);
    let m = Uniform::new(0.);
    let producer = sum(n, |i| sum(m, |j| Kernel::x().mul(i).mul(j)));
    let matrix = producer
        .operations()
        .symbolic(FoldSchedule::Inline)
        .unwrap();
    let weights = CostModel::latency_prior();
    let priced = matrix.contract(weights.costs()).unwrap();
    let model = DecisionMatrix::from_cost_model(&weights);
    let shape = LatticeShape::new([8, 3]);
    let quote = |a, b| {
        let rows = priced
            .bind(|id| Some(if id == n.identity() { a } else { b }))
            .unwrap();
        let removed = Frequencies::rows(shape).contract(rows).unwrap();
        let populate = Frequencies::projected(shape).contract(rows).unwrap();
        model.score(Inputs {
            removed,
            x_reads: 24,
            ..Inputs::plane(populate + 8, 8)
        })
    };
    for (a, b) in [(4., 3.), (3., 4.)] {
        let scores = quote(a, b);
        assert!(scores.direct < scores.materialize);
    }
    let scores = quote(4., 4.);
    assert!(scores.materialize < scores.direct);
    // 20 multiplications and 20 step adds per X (each fold's step runs N times).
    // The strip also pays for 8 stores, 32 bytes and 24 reads at the neutral
    // target's gather price.
    assert_eq!((scores.direct, scores.materialize), (4320, 3880));
}

#[test]
fn binding_and_repricing_fail_explicitly_at_the_overflowing_stage() {
    fn power(n: Uniform, depth: usize, term: &Kernel) -> Kernel {
        if depth == 0 {
            return term.sin();
        }
        sum(n, |i| power(n, depth - 1, &term.mul(i)))
    }
    let n = Uniform::new(0.);
    let m = Uniform::new(0.);
    let field = sum(m, |i| power(n, 5, i));
    let matrix = field.operations().symbolic(FoldSchedule::Inline).unwrap();
    let mut weights = CostModel::zero();
    weights.set_cost(OpKind::Sin, 256);
    let expensive = matrix.contract(weights.costs()).unwrap();
    // 2^120 sine evaluations fit. Their weighted cost is 2^128.
    let binding = |id| {
        Some(if id == n.identity() {
            Fold::EXACT_BOUND as f32
        } else {
            1.
        })
    };
    let counts = matrix.bind(binding).unwrap();
    assert_eq!(counts.contract(weights.costs()), Err(MatrixError::Overflow));
    weights.set_cost(OpKind::Sin, 1);
    assert_eq!(expensive.bind(binding), Err(MatrixError::Overflow));
    assert_eq!(
        expensive
            .bind(|id| if id == m.identity() {
                Some(0.)
            } else {
                binding(id)
            })
            .unwrap(),
        [0; 4]
    );
    let cheap = matrix.contract(weights.costs()).unwrap();
    let rows = cheap.bind(binding).unwrap();
    assert_eq!(rows, [1 << 120, 0, 0, 0]);
    assert_eq!(
        Frequencies([256; 4]).contract(rows),
        Err(MatrixError::Overflow)
    );
    for missing in [None, Some(0.5), Some(f32::NAN)] {
        let bad = |id| {
            if id == n.identity() {
                missing
            } else {
                Some(1.)
            }
        };
        assert_eq!(cheap.bind(bad).unwrap_err(), matrix.bind(bad).unwrap_err());
    }
}
