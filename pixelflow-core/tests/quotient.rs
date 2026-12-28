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
    assert_eq!(plan.stages() + 1, 2 * plan.radices().len());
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
/// A name denotes its referent, so a fold keeps its products under one, and a
/// name for something else is a field with none rather than a panic.
#[test]
fn a_named_field_factors_as_its_referent() {
    const WIDTH: u32 = 4096;
    let (x, y) = (K::x(), K::y());
    let z = K::constant(0.);
    let fold = K::sum_over(WIDTH, |i| i.lt(&x).select(K::constant(1.), &z)).by_ref();
    for field in [fold.clone(), fold.at(&x, &y)] {
        let plan = Quotient::compile(&field, WIDTH as usize).expect("named order cells");
        for (i, &v) in plan.collapse(&[]).buffer().iter().enumerate() {
            assert_eq!(v, i as f32);
        }
    }
    let half = K::constant(0.5);
    let other = x.lt(&half).select(&z, &x).by_ref();
    for field in [other.clone(), other.at(x.mul(&half), &z)] {
        assert!(Quotient::compile(&field, WIDTH as usize).is_none());
    }
    let table = Lattice::index(WIDTH as usize).bake(&other.at(x.add(&half), &z));
    assert_eq!(table.buffer()[7], 7.5);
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
fn residual_wider_than_a_word_and_last_partial_block() {
    let n = 67;
    let p = DiscreteParam::new([n, 1]);
    let zero = K::constant(0.);
    let values: Vec<_> = (1..=n).map(|v| v as f32).collect();
    let args = [p.snapshot(Arc::new(values.clone()))];
    for end in [n, n - 1] {
        let k = K::sum_over(end, |i| {
            i.le(&K::x()).select(p.nearest().at(i, &zero), &zero)
        });
        struct Wide;
        impl pixelflow_core::lattice::quotient::ProductCost for Wide {
            fn direct(&self) -> Option<u64> {
                None
            }
            fn factor(&self, n: u32, _: u32, r: u32) -> u64 {
                u64::from(n) + if n == r { 0 } else { 1000 }
            }
        }
        let plan = Quotient::priced(&k, n as usize, &Wide).unwrap();
        assert_eq!(plan.radices(), &[n]);
        let out = plan.collapse(&args);
        for (j, &actual) in out.buffer().iter().enumerate() {
            assert_eq!(
                actual,
                values[..(j + 1).min(end as usize)].iter().sum::<f32>()
            );
        }
    }
}

#[test]
fn all_nonbinary_orders_preserve_source_and_demand_coordinates() {
    // Prefer one quotient at each width. Every requested radix still
    // has to be discovered by the graph.
    struct Order([u32; 3]);
    impl pixelflow_core::lattice::quotient::ProductCost for Order {
        fn direct(&self) -> Option<u64> {
            None
        }
        fn factor(&self, n: u32, _: u32, r: u32) -> u64 {
            let [a, b, c] = self.0;
            if [(a * b * c, a), (b * c, b), (c, c)].contains(&(n, r)) {
                1
            } else {
                1_000
            }
        }
    }
    for factors in [
        [3, 4, 5],
        [5, 3, 4],
        [4, 5, 3],
        [4, 3, 5],
        [3, 5, 4],
        [5, 4, 3],
    ] {
        let k = K::over(M::SUM, 7..60, |i| i.gt(&K::x()).select(i, K::constant(0.)));
        let q = Quotient::priced(&k, 53, &Order(factors)).expect("a product is available");
        assert_eq!(q.radices(), factors);
        let out = q.collapse(&[]);
        for (x, &actual) in out.buffer().iter().enumerate() {
            let expected = (7..60).filter(|&i| i > x).sum::<usize>();
            assert_eq!(actual, expected as f32, "{factors:?} at {x}");
        }
    }
}

#[test]
fn large_one_shot_prices_keep_a_real_product_on_32_bit_targets() {
    use pixelflow_search::egraph::quotient::{Family, Use};
    for n in [65_537, 1 << 22, (1 << 24) - 1, 1 << 24] {
        let k = K::sum_over(n, |i| i.lt(&K::x()).select(i, K::constant(0.)));
        let f = Family::derive(&k, n as usize).expect("order cells");
        for usage in [Use::Once, Use::Prepared] {
            let path = f.schedule(usage);
            let width = path.iter().product::<u32>();
            assert!(width == n || width == n.next_power_of_two(), "{n} {path:?}");
            assert!(path.len() > 1, "{n} {path:?}");
            let work: u64 = path
                .iter()
                .scan(u64::from(width), |remaining, &r| {
                    let work = *remaining * u64::from(r);
                    *remaining /= u64::from(r);
                    Some(work)
                })
                .sum();
            assert!(work < 16 * u64::from(width), "{n} {path:?}, work {work}");
        }
    }
}

#[test]
fn reprice_above_the_machine_word_in_common_units() {
    use pixelflow_search::egraph::quotient::{Family, ProductCost};
    struct Large;
    impl ProductCost for Large {
        fn direct(&self) -> Option<u64> {
            Some(u64::MAX)
        }
        fn factor(&self, width: u32, _: u32, radix: u32) -> u64 {
            if width == radix && radix > 3 {
                u64::MAX
            } else {
                1 << 61
            }
        }
    }
    let k = K::sum_over(9, |i| i.le(&K::x()).select(i, K::constant(0.)));
    assert_eq!(Family::derive(&k, 9).unwrap().choose(&Large), [3, 3]);
}

#[test]
fn clamped_padding_propagates_the_identity_through_partial_groups() {
    struct Pairs;
    impl pixelflow_core::lattice::quotient::ProductCost for Pairs {
        fn direct(&self) -> Option<u64> {
            None
        }
        fn factor(&self, _: u32, _: u32, r: u32) -> u64 {
            if r == 2 { 1 } else { 1000 }
        }
    }
    // The final source element is alone in the upper half. It must
    // appear once even after several reads past the end of the table.
    for op in [M::SUM, M::PRODUCT, M::MIN, M::MAX] {
        let unit = K::constant(op.identity().real().unwrap());
        let k = K::over(op, 0..33, |i| {
            let v = i
                .ge(&K::constant(32.))
                .select(K::constant(3.), K::constant(1.));
            i.gt(&K::x()).select(v, &unit)
        });
        let q = Quotient::priced(&k, 33, &Pairs).expect("certified padded domain");
        assert_eq!(q.radices(), &[2; 6]);
        let out = q.collapse(&[]);
        for (x, &v) in out.buffer().iter().enumerate() {
            let expected = if x == 32 {
                op.identity().real().unwrap()
            } else if op == M::SUM {
                (31 - x) as f32 + 3.
            } else if op == M::MIN && x < 31 {
                1.
            } else {
                3.
            };
            assert_eq!(v, expected, "x={x}");
        }
    }
}

#[test]
fn indexed_inputs_are_reused_but_their_coordinates_and_captures_survive() {
    let n = 64;
    let p = DiscreteParam::new([11, 2]);
    let table: Vec<f32> = (0..22).map(|x| x as f32).collect();
    let y = K::constant(1.);
    let k = K::sum_over(n, |i| {
        i.le(&K::x()).select(p.nearest().at(i, &y), K::constant(0.))
    });
    let grid = Lattice::index(n as usize);
    let open = grid.prepare_product(&k).unwrap().unwrap();
    assert_eq!(open.stages() + 1, 2 * open.radices().len());
    let captured = p.capture(k, Arc::from(table.clone()));
    let closed = grid.prepare_product(&captured).unwrap().unwrap();
    assert_eq!(open.stages(), closed.stages());
    let a = open.collapse(&[p.snapshot(Arc::new(table.clone()))]);
    let b = closed.collapse(&[]);
    let mut expected = 0.;
    for x in 0..n as usize {
        expected += table[11 + x.min(10)];
        assert_eq!(a.buffer()[x], expected);
        assert_eq!(b.buffer()[x], expected);
    }
}
