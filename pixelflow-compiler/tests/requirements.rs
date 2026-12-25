//! The same syntax exercises parsing, selection, binding and native execution.
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Manifold};
use pixelflow_ir::OpKind;
kernel! {
    pub fn shade(n: { k in Count | 0 < k and k <= 32 })
        (gain: { g in Real | 0 <= g and g <= 3 }) -> Real where abs_error <= 1 / 255 {
        gain * (0..n).map(|i| i as Real).sum()
    }
    pub fn coarse(x:{v in Real | 0 <= v and v <= 3}) -> Real where abs_error <= 1 { (x + 1) * 2 }
    pub fn fine(x:{v in Real | 0 <= v and v <= 3}) -> Real where abs_error <= 1 / 255 { (x + 1) * 2 }
    pub fn pixel(x:{v in Real | 0 <= v and v <= 3}) -> Real where abs_error <= 1 / 255 { X.clamp(0, 1) * x }
    pub fn exact(n:{k in Count | 1 <= k and k <= 255}) -> Real where abs_error <= 0 { (n as Real) * (n as Real) }
}
// Reproduce the old fixed-point controls independently of which legal
// representation has the best platform price.
fn first_fixed(k: &Kernel) -> Kernel {
    let mut arena = pixelflow_ir::ExprArena::new();
    let root = arena.splice_term(k.term());
    let selected = pixelflow_ir::passes::rebuild_arena(&mut arena, root, |_, data, kids| {
        if let pixelflow_ir::ExprData::Precision(proof) = data {
            let index = proof
                .alternatives
                .iter()
                .position(|c| {
                    matches!(
                        c.encoding,
                        pixelflow_ir::requirement::Encoding::Fixed { .. }
                    )
                })
                .expect("missing fixed candidate");
            Some(kids[index + 1])
        } else {
            None
        }
    });
    Kernel::from_parts(arena, selected)
}
fn eval(k: &Kernel) -> f32 {
    Manifold::compile(k, [1, 1]).eval_at(0., 0.)
}
#[test]
fn precision() {
    let a = coarse(0.75);
    let b = fine(0.75);
    assert_eq!(eval(&first_fixed(&a)), 4.);
    assert!((eval(&a) - 3.5).abs() <= 1.);
    assert_eq!(eval(&b), 3.5);
    assert!(
        first_fixed(&b)
            .root()
            .descendants()
            .any(|n| n.kind() == OpKind::IAdd)
    );
    let point = Manifold::compile(&pixel(2.11), [1, 1]);
    for i in 0..=256 {
        let x = i as f32 / 256.;
        assert!((point.eval_at(x, 0.) - x * 2.11).abs() <= 1. / 255.);
    }
}
#[test]
fn count() {
    let k = exact(255);
    assert_eq!(eval(&k), 65025.);
    let mut block = Manifold::compile(&k, [1, 1]).block();
    for x in [0., 1.5, 256., f32::NAN] {
        assert!(block.set_declared([x]).is_err());
    }
}
#[test]
fn stages() {
    let brush = shade(3);
    let k = brush(0.8);
    let m = Manifold::compile(&k, [1, 1]);
    let mut block = m.block();
    assert!((m.eval_at(0., 0.) - 2.4).abs() <= 1. / 255.);
    assert!(block.set_declared([3., 0.8]).is_err());
    assert!(block.set_declared([3.1]).is_err());
    block.set_declared([1.2]).unwrap();
    assert!((m.with_uniforms(&block).eval_at(0., 0.) - 3.6).abs() <= 1. / 255.);
}

kernel! {
    pub fn low_scale(n:{i in Count | 0 <= i and i <= 2})(x:{v in Real | -1 <= v and v <= 1}) -> Real
    where abs_error <= 1 / 16 { (x + 1) * (n as Real) }
    pub fn high_scale(n:{i in Count | 0 <= i and i <= 256})(x:{v in Real | -1 <= v and v <= 1}) -> Real
    where abs_error <= 1 / 16 { (x + 1) * (n as Real) }
    pub fn direct(x:{v in Real | 0 <= v and v <= 3}) -> Real where abs_error <= 1 / 255 { x * x }
}
#[test]
fn the_declared_domain_controls_selection_even_at_the_same_binding() {
    let x = 0.01171875;
    let low = low_scale(2)(x);
    let high = high_scale(2)(x);
    assert_ne!(eval(&first_fixed(&low)), eval(&first_fixed(&high)));
    assert_ne!(low.term().canonical().key, high.term().canonical().key);
    for value in [eval(&low), eval(&high)] {
        assert!((value - (x + 1.) * 2.).abs() <= 1. / 16.);
    }
    let f = direct(1.25);
    let result =
        pixelflow_search::runtime::optimize_runtime(f.term(), pixelflow_ir::LatticeShape::POINT)
            .unwrap();
    assert!(
        result
            .0
            .at(result.1)
            .descendants()
            .all(|n| n.kind() != OpKind::TruncToInt)
    );
    assert_eq!(eval(&f), 1.5625);
}
#[test]
fn refuse_bad_bindings_before_narrowing() {
    for n in [0, 33, usize::MAX] {
        assert!(std::panic::catch_unwind(|| shade(n)).is_err());
    }
    for x in [f32::NAN, f32::INFINITY, -0.1, 3.1] {
        assert!(std::panic::catch_unwind(|| shade(2)(x)).is_err());
    }
}

#[test]
fn the_image_keeps_the_count_interval() {
    use pixelflow_core::lattice::manifold::image::{Drawing, encode_pixels};
    let image = encode_pixels(&exact(4), &[], [16, 1]);
    let mut drawing = Drawing::new(&image.bytes);
    let loaded = drawing.bind([16, 1], &[5.]);
    let mut block = loaded.block();
    assert!(block.set_declared([1.5]).is_err());
    assert!(block.set_declared([0.]).is_err());
    assert!(block.set_declared([255.]).is_ok());
}

kernel! {
    pub fn product(
        a:{ x in Real | -1 <= x and x <= 1 },
        b:{ y in Real | -2 <= y and y <= 2 }
    )->Real where abs_error <= 1/255 { (a-b)*(a+b) }
    pub fn line(n:{k in Count | k <= 8})
        (gain:{g in Real | 0 <= g and g <= 3})->Real where abs_error <= 1/255 {
        let s = (0..n).map(|i| X.clamp(0,1)).sum();
        gain * s + Y.clamp(0,1)
    }
    pub fn total(n:{i in Count | i <= 256})()->Real where abs_error <= 0 {
        (0..n).map(|i| i as Real).sum()
    }
}
#[test]
fn signed_products_respect_the_final_budget() {
    let m = Manifold::compile(&product(0., 0.), [1, 1]);
    let mut block = m.block();
    for i in -31..=31 {
        for j in -31..=31 {
            let a = i as f32 / 31.;
            let b = j as f32 / 15.5;
            block.set_declared([a, b]).unwrap();
            let actual = m.with_uniforms(&block).eval_at(0., 0.);
            let (a, b) = (f64::from(a), f64::from(b));
            assert!((f64::from(actual) - (a - b) * (a + b)).abs() <= 1. / 255.);
        }
    }
}
#[test]
fn scheduled_counts_include_the_empty_sum() {
    for n in [0, 1, 2, 3, 256] {
        let k = total(n)();
        assert_eq!(eval(&k), (n * n.saturating_sub(1) / 2) as f32);
    }
}

#[test]
fn final_budget_includes_coordinates_and_repetition() {
    for n in [0, 1, 3, 8] {
        let m = Manifold::compile(&line(n)(2.93), [1, 1]);
        for x in [-1., 0., 0.1234567, 0.999991, 1., 2.] {
            let actual = m.eval_at(x, 0.456);
            let reference =
                f64::from(2.93f32) * n as f64 * f64::from(x.clamp(0., 1.)) + f64::from(0.456f32);
            assert!((f64::from(actual) - reference).abs() <= 1. / 255.);
        }
    }
}

kernel! {
    pub fn half_tone() -> Real where abs_error <= 1 / 2048 {
        let t = Y.clamp(0, 1);
        0.5 * (t * t * (3 - 2 * t))
    }
    pub fn signed_cubic(x: { v in Real | -1 <= v and v <= 1 })
        -> Real where abs_error <= 1 / 2048 {
        x * x * x
    }
}

#[test]
fn intermediate_precision_covers_negative_products_and_rebinding() {
    let m = Manifold::compile(&signed_cubic(0.), [1, 1]);
    let mut block = m.block();
    for i in -129..=129 {
        let x = i as f32 / 129.;
        block.set_declared([x]).unwrap();
        let value = m.with_uniforms(&block).eval_at(0., 0.);
        assert!((f64::from(value) - f64::from(x).powi(3)).abs() <= 1. / 2048.);
    }
}

#[test]
fn coordinate_only_entry_projects_a_half_intensity_curve() {
    let k = half_tone();
    let m = Manifold::compile(&k, [1, 1]);
    for i in -1..=4097 {
        let y = i as f32 / 4096.;
        let t = f64::from(y).clamp(0., 1.);
        let want = 0.5 * t * t * (3. - 2. * t);
        let got = m.eval_at(0., y);
        assert!(
            (f64::from(got) - want).abs() <= 1. / 2048.,
            "{y} {got} {want}"
        );
    }
}
