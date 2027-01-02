//! The same indicator through a literal sample grid and a guarded reduction.
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice, quadrature::Midpoint};
use pixelflow_graphics::sdf::circle;

kernel! {
    fn disk(x: f32, y: f32, r: f32) -> bool {
        x * x + y * y < r * r
    }

    // Membership is a lazy union. If the left disk contains the sample,
    // nothing on the right can change the answer.
    pub fn ink() -> f32 {
        if disk(X - 12.0, Y - 10.0, 6.0) {
            1.0
        } else if disk(X - 20.0, Y - 10.0, 5.0) {
            1.0
        } else {
            0.0
        }
    }

    // Arbitrary predicates: a half-pixel diagonal is smaller than one.
    pub fn full() -> bool {
        disk(X - 12.0, Y - 10.0, 5.0) | disk(X - 20.0, Y - 10.0, 4.0)
    }
    pub fn near() -> bool {
        disk(X - 12.0, Y - 10.0, 7.0) | disk(X - 20.0, Y - 10.0, 6.0)
    }
}

fn scene(rule: Midpoint) -> Kernel {
    let integral = rule.pixel_average(&ink());
    let edge = near().select(&integral, Kernel::constant(0.));
    full().select(Kernel::constant(1.), &edge)
}

#[test]
fn guarded_union_matches_every_sample() {
    let pixels = Lattice::frame(40, 24).bake(&scene(Midpoint::new(8)));
    for (i, &got) in pixels.buffer().iter().enumerate() {
        let mut count = 0;
        for j in 0..8 {
            for k in 0..8 {
                let x = (i % 40) as f32 + (j as f32 + 0.5) / 8.0 - 0.5;
                let y = (i / 40) as f32 + (k as f32 + 0.5) / 8.0 - 10.5;
                count +=
                    usize::from((x - 12.).powi(2) + y * y < 36. || (x - 20.).powi(2) + y * y < 25.);
            }
        }
        assert_eq!(got, count as f32 / 64., "pixel {i}");
    }
}

#[test]
fn signed_distance_keeps_the_deeper_overlap_and_skips_the_gap() {
    for (offset, query, want) in [
        (2., 2., -3.),
        (12., 6., 1.),
        (12., 12., -3.),
        (12., 0., -3.),
    ] {
        let left = circle(3.);
        let right = circle(3.).at(offset, 0.);
        let both = left.union(&right);
        let d = both.sample(&Kernel::x(), &Kernel::y(), 1.).distance;
        assert_eq!(Lattice::eval_at(&d, query, 0.), want);
    }
}

#[test]
fn a_thin_stroke_is_an_explicit_resolution_choice() {
    let ink = kernel!(|| if (X - 0.0625).abs() < 0.05 { 1.0 } else { 0.0 });
    let coverage = |n| Lattice::eval_at(&Midpoint::new(n).pixel_average(&ink), 0., 0.);
    assert_eq!(coverage(1), 0.);
    assert_eq!(coverage(8), 0.125);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_tests {
    use super::*;
    #[test]
    fn metal_folds_the_same_indicator() {
        let image = scene(Midpoint::new(8));
        let lattice = Lattice::frame(40, 24);
        let cpu = lattice.bake(&image);
        let gpu = lattice
            .on(pixelflow_core::Metal)
            .bake(&image)
            .expect("Metal nested integral");
        assert_eq!(cpu.buffer(), gpu.buffer());
    }
}

/// Run with --release --ignored --nocapture. Repeat the same cell to give
/// both kernels identical input and realistic mixtures of active SIMD lanes.
#[test]
#[ignore = "release CPU timing"]
fn compare_guarded_folds() {
    use pixelflow_core::Manifold;
    use std::time::Instant;
    let extent = [1920, 1080];
    let tile = kernel!(|| (X / 40.0).fract() * 40.0);
    let row = kernel!(|| (Y / 24.0).fract() * 24.0);
    let compile = |f: Kernel| pixelflow_core::Lattice::new(extent).compile(&f.at([&tile, &row]));
    let rule = Midpoint::new(8);
    let dense = compile(rule.pixel_average(&ink()));
    let guarded = compile(scene(rule));
    let domain = Lattice::new(extent);
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..11 {
        let mut images = Vec::new();
        for j in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            let image = domain.collapse([&dense, &guarded][j]);
            if i > 0 {
                times[j].push(start.elapsed());
            }
            images.push(image);
        }
        assert!(
            images[0].buffer() == images[1].buffer(),
            "guard changed the image"
        );
    }
    for (name, mut runs) in ["dense", "guarded"].into_iter().zip(times) {
        runs.sort();
        eprintln!("{name} 1080p median {:?}", (runs[4] + runs[5]) / 2);
    }
}
