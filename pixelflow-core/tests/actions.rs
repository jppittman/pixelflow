//! The compiler sees only a periodic action and an indexed reduction.
//! Scalar arithmetic below is an independent oracle for the resulting planes.
use pixelflow_core::{
    DiscreteParam, Kernel as K, Lattice,
    lattice::quotient::{
        ProductCost, ProductField,
        action::{Action, Weighted},
    },
};
use std::sync::Arc;

#[path = "../examples/rotations/field.rs"]
mod field;
use field::{Rotation, check_rotation, input};

#[test]
fn rotations_on_mixed_and_prime_domains_keep_pull_snapshots() {
    for n in [1, 3, 6, 12, 35, 60, 64, 127, 256] {
        let p = DiscreteParam::new([n, 2]);
        let field = Weighted::new(p.nearest(), &K::x().mul(&K::y()), Rotation(n)).unwrap();
        let grid = Lattice::index2(n as usize, 2);
        let plan = grid.compile(&field).unwrap();
        if n == 12 {
            assert!(plan.radices().is_empty(), "a small direct pull is cheaper");
        }
        if n >= 35 && n != 127 {
            assert!(plan.radices().len() > 1, "n={n}: {:?}", plan.radices());
        }
        if !plan.radices().is_empty() {
            assert_eq!(plan.radices().iter().product::<u32>(), n);
            assert_eq!(plan.points(), 2 * n as usize * plan.stages());
        }
        let a = Arc::new(input(n as usize, 1));
        let b = Arc::new(input(n as usize, 2));
        let first = plan.collapse(&[p.snapshot(a.clone())]);
        let second = plan.collapse(&[p.snapshot(b.clone())]);
        check_rotation(&a, first.buffer(), n, -1.);
        check_rotation(&b, second.buffer(), n, -1.);
    }
}

struct Shift(u32);
impl Action for Shift {
    fn components(&self) -> u32 {
        self.0
    }
    fn period(&self) -> u32 {
        self.0
    }
    fn reduce(&self, extent: u32, body: impl FnOnce(&K) -> K) -> K {
        K::max_over(extent, body)
    }
    fn apply(&self, t: &K, c: &K, v: &dyn Fn(&K) -> K) -> K {
        let next = c.add(t);
        let m = K::constant(self.0 as f32);
        v(&next.ge(&m).select(next.sub(&m), next))
    }
}

struct Order([u32; 3]);
impl ProductCost for Order {
    fn direct(&self) -> Option<u64> {
        None
    }
    fn factor(&self, w: u32, _: u32, r: u32) -> u64 {
        let mut remaining = 60;
        for d in self.0 {
            if w == remaining && r == d {
                return 1;
            }
            remaining /= d;
        }
        100
    }
}

#[test]
fn a_nonlinear_index_and_maximum_use_the_same_products() {
    let p = DiscreteParam::new([60, 5]);
    let i = K::x();
    let j = K::y();
    let index = i
        .mul(&i)
        .mul(&j)
        .add(&j.mul(&K::constant(3.)))
        .sub(&i)
        .sub(&K::constant(2.));
    let field = Weighted::new(p.nearest(), &index, Shift(5)).unwrap();
    let grid = Lattice::index2(60, 5);
    let values = Arc::new(
        (0..300)
            .map(|i| -((i * 19 + 13) % 311) as f32)
            .collect::<Vec<_>>(),
    );
    for order in [[3, 4, 5], [5, 4, 3], [4, 3, 5]] {
        let plan = grid
            .price_product(&field, &Order(order))
            .unwrap()
            .expect("certified exact product");
        assert_eq!(plan.radices(), order);
        let result = plan.collapse(&[p.snapshot(values.clone())]);
        for c in 0..5i32 {
            for x in 0..60i32 {
                let expected = (0..60)
                    .map(|i| {
                        let y = (c + i * i * x + 3 * x - i - 2).rem_euclid(5);
                        values[(i + 60 * y) as usize]
                    })
                    .fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(
                    result.buffer()[(c * 60 + x) as usize],
                    expected,
                    "order={order:?} c={c} x={x}"
                );
            }
        }
    }
}

#[test]
fn incompatible_period_stays_direct_and_negative_coefficients_are_exact() {
    let n = 15;
    let p = DiscreteParam::new([n, 2]);
    let index = K::x().mul(&K::y()).neg();
    let f = Weighted::new(p.nearest(), &index, Rotation(7)).unwrap();
    let grid = Lattice::index2(n as usize, 2);
    let plan = grid.compile(&f).unwrap();
    assert_eq!(plan.stages(), 1);
    let values = Arc::new(input(n as usize, 3));
    let result = plan.collapse(&[p.snapshot(values.clone())]);
    check_rotation(&values, result.buffer(), 7, 1.);
    let kernel = f.direct([n, 2]);
    let fixed = p.capture(kernel, values.as_slice().into());
    check_rotation(&values, grid.bake(&fixed).buffer(), 7, 1.);
}

#[test]
fn an_invalid_index_or_period_is_a_construction_error() {
    for k in [K::constant(0.5), K::x().sin(), K::constant(f32::NAN)] {
        assert!(Weighted::new(K::x(), &k, Shift(5)).is_err());
    }
    for m in [0, (1 << 24) + 1] {
        assert!(Weighted::new(K::x(), &K::x(), Shift(m)).is_err());
    }
}

#[test]
fn the_mixed_coefficient_can_discharge_a_larger_period() {
    let n = 60;
    let p = DiscreteParam::new([n, 2]);
    let grid = Lattice::index2(n as usize, 2);
    let index = K::x().mul(&K::y()).mul(&K::constant(2.));
    let f = Weighted::new(p.nearest(), &index, Rotation(2 * n)).unwrap();
    let plan = grid.compile(&f).unwrap();
    assert!(plan.radices().len() > 1);
    let values = Arc::new(input(n as usize, 3));
    let result = plan.collapse(&[p.snapshot(values.clone())]);
    check_rotation(&values, result.buffer(), n, -1.);
}

#[test]
fn unmixed_terms_only_need_their_own_period() {
    let i = K::x();
    let x = K::y();
    let index = i.mul(&i).sub(&x.mul(&x)).add(&K::constant(5.));
    let p = DiscreteParam::new([60, 7]);
    let grid = Lattice::index2(60, 7);
    let f = Weighted::new(p.nearest(), &index, Shift(7)).unwrap();
    let plan = grid.price_product(&f, &Order([4, 3, 5])).unwrap().unwrap();
    assert_eq!(plan.radices(), [4, 3, 5]);
    let values = Arc::new(
        (0..420)
            .map(|i| ((i * 17) % 421) as f32)
            .collect::<Vec<_>>(),
    );
    let result = plan.collapse(&[p.snapshot(values.clone())]);
    for c in 0..7i32 {
        for x in 0..60i32 {
            let expected = (0..60)
                .map(|i| {
                    let y = (c + i * i - x * x + 5).rem_euclid(7);
                    values[(i + 60 * y) as usize]
                })
                .fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(result.buffer()[(c * 60 + x) as usize], expected);
        }
    }
}

#[test]
fn a_trivial_action_preserves_the_reduction_on_every_query() {
    let grid = Lattice::index2(60, 1);
    let f = Weighted::new(K::x(), &K::x().mul(&K::y()), Shift(1)).unwrap();
    let plan = grid.price_product(&f, &Order([3, 4, 5])).unwrap().unwrap();
    assert_eq!(plan.collapse(&[]).buffer(), &[59.; 60]);
    assert_eq!(grid.bake(&f).buffer(), &[59.; 60]);
}

#[test]
fn a_large_translation_retains_the_direct_definition() {
    let mut index = K::x();
    for _ in 0..8 {
        index = index.mul(&index);
    }
    let grid = Lattice::index2(60, 5);
    let f = Weighted::new(K::y(), &index, Shift(5)).unwrap();
    assert!(grid.price_product(&f, &Order([4, 3, 5])).unwrap().is_none());
    let plan = grid.compile(&f).unwrap();
    assert!(plan.radices().is_empty());
    let result = plan.collapse(&[]);
    for c in 0..5usize {
        // Over the residues modulo 5, i^256 is either zero or one.
        let expected = c.max((c + 1) % 5) as f32;
        assert_eq!(&result.buffer()[c * 60..(c + 1) * 60], &[expected; 60]);
    }
}

#[test]
#[should_panic(expected = "action component count differs from the lattice")]
fn reject_incompatible_planes_before_compiling() {
    let f = Weighted::new(K::x(), &K::x(), Rotation(60)).unwrap();
    let _plan = Lattice::index2(60, 3).compile(&f).unwrap();
}

// A two-component permutation also has every even integer
// as a period. Reducing the exponent must preserve its lowest bit.
struct Swap(u32);
impl Action for Swap {
    fn components(&self) -> u32 {
        2
    }
    fn period(&self) -> u32 {
        self.0
    }
    fn reduce(&self, extent: u32, body: impl FnOnce(&K) -> K) -> K {
        K::max_over(extent, body)
    }
    fn apply(&self, t: &K, c: &K, v: &dyn Fn(&K) -> K) -> K {
        let even = t.mul(&K::constant(0.5)).floor().mul(&K::constant(2.));
        v(&t.gt(&even).select(K::constant(1.).sub(c), c))
    }
}

#[test]
fn a_wide_exponent_still_selects_the_correct_component() {
    for (n, m) in [(64u32, 1 << 24), (94, (1 << 24) - 2)] {
        let i = K::x();
        let x = K::y();
        let index = i
            .mul(&K::constant((m - 3) as f32))
            .add(&x.mul(&K::constant((m - 1) as f32)))
            .add(&i.mul(&x).mul(&K::constant((m / n) as f32)));
        let source = K::y().mul(&K::constant(1000.)).add(&K::x());
        let f = Weighted::new(source, &index, Swap(m)).unwrap();
        let grid = Lattice::index2(n as usize, 2);
        let plan = grid.compile(&f).unwrap();
        assert!(plan.radices().len() > 1);
        let out = plan.collapse(&[]);
        let (n, m) = (u64::from(n), u64::from(m));
        for c in 0..2 {
            for q in 0..n {
                let expected = (0..n)
                    .map(|i| {
                        let exponent = ((m - 3) * i + (m - 1) * q + (m / n) * i * q) % m;
                        1000 * ((c + exponent) % 2) + i
                    })
                    .max()
                    .unwrap();
                assert_eq!(
                    out.buffer()[(c * n + q) as usize],
                    expected as f32,
                    "m={m} q={q} c={c}"
                );
            }
        }
    }
}
