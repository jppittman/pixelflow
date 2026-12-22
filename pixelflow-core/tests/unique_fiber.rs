//! Compare the compiled lattice against independent finite-domain oracles.
use pixelflow_core::{Kernel as K, Lattice};
use pixelflow_ir::{LatticeShape, Monoid, OpKind};
use pixelflow_search::runtime::optimize_runtime;
fn eq(a: &K, b: &K) -> K {
    a.le(b).and(&a.ge(b))
}
fn check(k: K, count: usize, oracle: impl Fn(f32) -> f32) {
    let values = Lattice::index(count).bake(&k);
    for (x, &v) in values.buffer().iter().enumerate() {
        assert_eq!(v, oracle(x as f32), "at {x}");
    }
}
#[test]
fn unique_index_respects_bounds_fractional_queries_and_identities() {
    let q = K::x().mul(&K::constant(0.5)).sub(&K::constant(2.));
    for (m, id) in [
        (Monoid::SUM, 0.),
        (Monoid::PRODUCT, 1.),
        (Monoid::MIN, f32::INFINITY),
        (Monoid::MAX, f32::NEG_INFINITY),
    ] {
        let k = K::over(m, 3..67, |i| {
            eq(&q, i).select(i.add(&K::constant(2.)), K::constant(id))
        });
        check(k, 145, |x| {
            let t = x * 0.5 - 2.;
            if t.fract() == 0. && (3.0..67.).contains(&t) {
                t + 2.
            } else {
                id
            }
        });
    }
}
#[test]
fn translated_index_with_distinct_ranges_and_both_binders() {
    let q = K::x().mul(&K::constant(0.5)).sub(&K::constant(1.));
    let k = K::over(Monoid::SUM, 2..35, |i| {
        K::over(Monoid::SUM, 5..69, |j| {
            eq(&j.add(i), &q).select(j.sub(i), K::constant(0.))
        })
    })
    .linked();
    let optimized = optimize_runtime(k.term(), LatticeShape::new([213, 1])).unwrap();
    assert!(
        optimized
            .0
            .dag()
            .iter()
            .filter(|n| n.kind() == OpKind::Reduce)
            .count()
            < 2,
        "expected extraction to eliminate the inner dimension"
    );
    check(k, 213, |x| {
        let mut s = 0.;
        for i in 2..35 {
            for j in 5..69 {
                if (i + j) as f32 == x * 0.5 - 1. {
                    s += (j - i) as f32;
                }
            }
        }
        s
    });
}
#[test]
fn multiple_preimages_and_nonidentity_terms_are_preserved() {
    let q = K::x();
    let two = K::constant(2.);
    check(
        K::sum_over(35, |i| eq(&q, &i.max(&two)).select(&two, K::constant(0.))),
        40,
        |x| 2. * (0..35).filter(|i| (*i).max(2) as f32 == x).count() as f32,
    );
    check(K::sum_over(35, |i| eq(i, &q).select(i, &two)), 40, |x| {
        (0..35).map(|i| if i as f32 == x { x } else { 2. }).sum()
    });
    check(
        K::sum_over(35, |i| eq(i, &q.min(i)).select(&two, K::constant(0.))),
        40,
        |x| 2. * (0..35).filter(|&i| i as f32 <= x).count() as f32,
    );
}

#[test]
fn independent_inputs_weight_the_same_preimage_in_each_snapshot() {
    use pixelflow_core::{DiscreteParam, IndexRange, Manifold};
    use std::sync::Arc;
    let (m, n) = (47u32, 71u32);
    let size = (m + n + 3) as usize;
    let a = DiscreteParam::new([m, 1]);
    let b = DiscreteParam::new([n, 1]);
    let z = K::constant(0.);
    let k = K::sum_over(m, |i| {
        K::sum_over(n, |j| {
            let s = i.add(j);
            let term = a.nearest().at(i, &z).mul(&b.nearest().at(j, &z));
            K::x().le(&s).and(&s.le(&K::x())).select(term, &z)
        })
    })
    .linked();
    let shape = [size as u32, 1];
    let (ref extracted, _) = *optimize_runtime(k.term(), LatticeShape::new(shape)).unwrap();
    assert_eq!(
        extracted
            .dag()
            .iter()
            .filter(|node| node.kind() == OpKind::Reduce)
            .count(),
        1,
        "one freely varying binder should survive"
    );
    let prepared = Manifold::compile(&k, shape);
    for seed in [0, 7, 19] {
        let left: Vec<_> = (0..m).map(|i| ((i + seed) % 9) as f32 - 4.).collect();
        let right: Vec<_> = (0..n).map(|j| ((j * 3 + seed) % 11) as f32 - 5.).collect();
        let mut expected = vec![0.; size];
        for (i, x) in left.iter().enumerate() {
            for (j, y) in right.iter().enumerate() {
                expected[i + j] += x * y;
            }
        }
        let bound =
            prepared.with_inputs(&[b.snapshot(Arc::new(right)), a.snapshot(Arc::new(left))]);
        let mut out = vec![f32::NAN; size];
        Lattice::from_buffer(IndexRange::new(0, 0, size, 1), &mut out).collapse(&bound);
        assert_eq!(out, expected, "seed={seed}");
    }
}

#[test]
fn translated_and_reflected_preimages_reject_fractional_queries_before_rounding() {
    // With these offsets, adding a quarter can round into the binder range.
    let q = K::x().mul(&K::constant(0.25)).sub(&K::constant(5.));
    let lo = 4_194_304;
    for reverse in [true, false] {
        let k = K::over(Monoid::SUM, lo..lo + 13, |i| {
            K::over(Monoid::MAX, lo..lo + 23, |j| {
                let delta = if reverse { i.sub(j) } else { j.sub(i) };
                let outside = delta.lt(&q).or(&q.lt(&delta));
                outside.select(
                    K::constant(f32::NEG_INFINITY),
                    j.sub(&K::constant(lo as f32)),
                )
            })
        });
        check(k, 41, |x| {
            let t = x * 0.25 - 5.;
            (0..13)
                .map(|i| {
                    (0..23)
                        .filter(|&j| (if reverse { i - j } else { j - i }) as f32 == t)
                        .map(|j| j as f32)
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .sum()
        });
    }
}

#[test]
fn bounds_on_different_expressions_do_not_prove_equality() {
    let one = K::constant(1.);
    let k = K::sum_over(73, |i| {
        i.ge(&K::x())
            .and(&i.le(&K::x().add(&one)))
            .select(&one, K::constant(0.))
    });
    check(k, 76, |x| {
        (0..73)
            .filter(|&i| (x..=x + 1.).contains(&(i as f32)))
            .count() as f32
    });
}

#[test]
fn a_nested_body_keeps_its_own_index() {
    let k = K::sum_over(31, |i| {
        let nested = K::sum_over(11, |j| j.add(&i.mul(&K::constant(2.))));
        eq(i, &K::x()).select(nested, K::constant(0.))
    });
    check(k, 35, |x| if x < 31. { 55. + 22. * x } else { 0. });
}

/// An or of words optimizes as their exclusive or does: the word `0` is the
/// identity of both, so one matching index is evaluated and not searched for,
/// and a fold of constants is a constant.
#[test]
fn an_or_of_words_optimizes_as_an_exclusive_or_does() {
    use pixelflow_core::Bits;
    let at_the_index = |i: &K| {
        let word = i.add(&K::y()).trunc_to_int();
        Bits::select(&eq(i, &K::x().floor()), &word, &Bits::constant(0))
    };
    let or = Bits::or_over(0..1000, at_the_index).into_kernel();
    let xor = Bits::xor_over(0..1000, at_the_index).into_kernel();
    let shape = LatticeShape::new([64, 4]);
    for (name, kernel) in [("or", &or), ("xor", &xor)] {
        let optimized = optimize_runtime(kernel.term(), shape).unwrap();
        let folds = optimized
            .0
            .term(optimized.1)
            .node()
            .descendants()
            .filter(|n| n.kind() == OpKind::Reduce)
            .count();
        assert_eq!(folds, 0, "{name} still searches for its index");
    }
    let image = Lattice::frame(64, 4).bake(&or);
    for (i, value) in image.buffer().iter().enumerate() {
        assert_eq!(value.to_bits(), (i % 64 + i / 64) as u32, "sample {i}");
    }

    for n in [1, 4, 7] {
        let five = Bits::or_over(0..n, |_| Bits::constant(5)).into_kernel();
        let optimized = optimize_runtime(five.term(), shape).unwrap();
        assert_eq!(
            *optimized.0.term(optimized.1).node().get(),
            pixelflow_ir::ExprData::Const(pixelflow_ir::Lit::Int(5)),
            "the or of {n} fives"
        );
    }
}
