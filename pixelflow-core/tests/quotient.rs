//! A scalar oracle checks the compiled family, including masks that are not prefixes.
use pixelflow_core::{
    DiscreteManifold as D, DiscreteParam, Kernel as K, Lattice, Monoid as M,
    lattice::quotient::Quotient,
};
use std::sync::Arc;

#[test]
fn comparison_cells_on_odd_partial_and_padded_domains() {
    let z = K::constant(0.);
    let x = K::x();
    for (lo, end, n) in [
        (0, 2, 2),
        (0, 3, 5),
        (2, 19, 11),
        (1, 13, 32),
        (0, 64, 64),
        (5, 72, 73),
    ] {
        for mask in [1, 3, 4, 5, 6] {
            let k = K::over(M::SUM, lo..end, |i| {
                let v = i.mul(&K::constant(2.)).add(&K::constant(1.));
                match mask {
                    1 => x.gt(i).select(&v, &z),
                    3 => i.gt(&x).select(&z, &v),
                    4 => i.gt(&x).select(&v, &z),
                    5 => i.lt(&x).or(&x.lt(i)).select(&v, &z),
                    6 => i.ge(&x).select(&v, &z),
                    _ => unreachable!(),
                }
            });
            let plan = Quotient::compile(&k, n).expect("order cells");
            let result = plan.collapse(&[]);
            for (j, &v) in result.buffer().iter().enumerate() {
                let expected: u32 = (lo..end)
                    .filter(|&i| match mask {
                        1 => i < j as u32,
                        3 => i <= j as u32,
                        4 => i > j as u32,
                        5 => i != j as u32,
                        6 => i >= j as u32,
                        _ => unreachable!(),
                    })
                    .map(|i| 2 * i + 1)
                    .sum();
                assert_eq!(v, expected as f32, "{lo}..{end} x={j} mask={mask}");
            }
        }
    }
}
#[test]
fn other_monoids_use_their_own_identity() {
    let x = K::x();
    for op in [M::MIN, M::MAX, M::PRODUCT] {
        let id = op.identity().real().unwrap();
        let k = K::over(op, 0..9, |i| {
            i.gt(&x).select(i.add(&K::constant(1.)), K::constant(id))
        });
        let out = Quotient::compile(&k, 12).unwrap().collapse(&[]);
        for (j, &v) in out.buffer().iter().enumerate() {
            let expected = (j + 1..9).map(|a| (a + 1) as f32).fold(id, |acc, a| {
                if op == M::PRODUCT {
                    acc * a
                } else if op == M::MIN {
                    acc.min(a)
                } else {
                    acc.max(a)
                }
            });
            assert_eq!(v, expected);
        }
    }
}
#[test]
fn changing_snapshots_keep_log_depth_and_linear_tabulation() {
    let n = 65537;
    let p = DiscreteParam::new([n, 1]);
    let z = K::constant(0.);
    let k = K::sum_over(n, |i| i.lt(&K::x()).select(p.nearest().at(i, &z), &z));
    let plan = Quotient::compile(&k, n as usize).unwrap();
    assert_eq!(plan.stages(), 2 * plan.radices().len());
    assert!(plan.stages() <= 2 * n.ilog2() as usize + 2);
    assert!(plan.points() < 5 * n as usize);
    for seed in [7, 19] {
        let v: Vec<_> = (0..n).map(|i| ((i + seed) % 23) as f32 - 11.).collect();
        let result = plan.collapse(&[p.snapshot(Arc::new(v.clone()))]);
        let mut expected = 0.;
        for (&x, y) in result.buffer().iter().zip(v) {
            assert_eq!(x, expected);
            expected += y;
        }
    }
}
#[test]
fn normal_bake_on_an_embedded_table() {
    let n = 32769usize;
    let v: Vec<_> = (0..n).map(|i| (i % 5) as f32).collect();
    let source = D::new(v.clone(), n, 1).kernel();
    let k = K::sum_over(n as u32, |i| {
        i.le(&K::x())
            .select(source.at(i, K::constant(0.)), K::constant(0.))
    });
    let out = Lattice::index(n).bake(&k);
    let mut expected = 0.;
    for (&x, y) in out.buffer().iter().zip(v) {
        expected += y;
        assert_eq!(x, expected);
    }
}
#[test]
fn rejects_unproved_sharing() {
    let x = K::x();
    let z = K::constant(0.);
    for k in [
        K::sum_over(32, |i| i.lt(&x).select(&x, &z)),
        K::sum_over(32, |i| i.lt(&x).select(i, K::constant(1.))),
        K::sum_over(32, |i| i.lt(&x.mul(&x)).select(i, &z)),
    ] {
        assert!(Quotient::compile(&k, 32).is_none());
    }
}

#[test]
fn full_residual_word_and_last_partial_block() {
    let n = u16::BITS;
    let p = DiscreteParam::new([n, 1]);
    let zero = K::constant(0.);
    let values: Vec<_> = (1..=n).map(|v| v as f32).collect();
    let args = [p.snapshot(Arc::new(values.clone()))];
    for end in [n, n - 1] {
        let k = K::sum_over(end, |i| {
            i.le(&K::x()).select(p.nearest().at(i, &zero), &zero)
        });
        let plan = Quotient::compile(&k, n as usize).unwrap();
        assert_eq!(plan.radices(), &[n as u8]);
        let out = plan.collapse(&args);
        for (j, &actual) in out.buffer().iter().enumerate() {
            assert_eq!(
                actual,
                values[..(j + 1).min(end as usize)].iter().sum::<f32>()
            );
        }
    }
}
