//! A crop written with `kernel!` reaches the planner in the shape it reads.
//!
//! The planner recognizes a crop as `|x - r| < r` before saturation, so it
//! reads the kernel as the macro left it. A macro that fused that shape into
//! one op would hide the crop: the pixels would not change, but the cropped
//! layer's table would be recomputed every frame instead of cached once.

use pixelflow_compiler::{kernel, kernel_raw};
use pixelflow_core::lattice::materialize::{Automatic, Plan};
use pixelflow_core::{Kernel, Uniform};

/// The planes chosen for an expensive layer that moves along X behind one
/// `crop` per axis.
fn cached_planes(crop: &Kernel) -> usize {
    let pose = Uniform::new(0.);
    let [x, y] = [Kernel::x(), Kernel::y()];
    let ink = (0..16).fold(x.mul(&y), |v, _| v.sin()).by_ref();
    let u = x.add(&pose.kernel());
    let inside = crop.at(&u, 0.).and(&crop.at(&y, 0.));
    let field = inside.select(ink.at(&u, &y), 0.);
    let frames = 120.try_into().expect("a nonzero frame count");
    let (_, plan) = Plan::repeated(&field, [8; 2], &[pose], Automatic { frames })
        .expect("an automatic plan for a bounded layer");
    plan.planes.len()
}

#[test]
fn a_crop_written_with_the_macro_still_caches_its_layer() {
    assert_eq!(cached_planes(&kernel_raw!(|| (X - 4.0).abs() < 4.0)), 1);
    assert_eq!(cached_planes(&kernel!(|| (X - 4.0).abs() < 4.0)), 1);
}
