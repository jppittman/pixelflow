//! Behavioral regression tests for co-ranging sibling reductions (`noise::fbm`,
//! `Map::curl`, `sdf::aa`, and disjoint-body independent siblings).

use pixelflow::Monoid;
use pixelflow_core::{Kernel, Lattice, Manifold, Uniform};
use pixelflow_graphics::coord::Map;
use pixelflow_graphics::noise;
use pixelflow_graphics::sdf;

const W: u32 = 256;
const H: u32 = 256;

fn fbm_field() -> Kernel {
    noise::fbm_noise(1.5).at(
        Kernel::x().mul(&Kernel::constant(0.02)),
        Kernel::y().mul(&Kernel::constant(0.02)),
    )
}

fn warped_field() -> Kernel {
    noise::warped_noise(1.25, 0.6, 2.0).at(
        Kernel::x().mul(&Kernel::constant(0.02)),
        Kernel::y().mul(&Kernel::constant(0.02)),
    )
}

/// Two independent co-ranging `[0, n)` reductions in the same scope whose
/// bodies share zero computed binder-dependent definitions (only the loop
/// binder itself).
fn disjoint_siblings_kernel() -> Kernel {
    let x = Kernel::x().mul(&Kernel::constant(0.02));
    let y = Kernel::y().mul(&Kernel::constant(0.02));
    let lo = Kernel::constant(0.0);
    let hi = Uniform::new(8.0).kernel();

    let a = Kernel::over_values(Monoid::SUM, &lo, &hi, |k| {
        let denom = k.add(&Kernel::constant(1.0));
        let phase = x
            .mul(&denom)
            .add(&y.mul(&Kernel::constant(0.31)))
            .add(&Kernel::constant(0.13));
        phase.sin().div(&denom)
    });
    let b = Kernel::over_values(Monoid::SUM, &lo, &hi, |k| {
        let freq = k.mul(&Kernel::constant(0.73)).add(&Kernel::constant(2.3));
        let denom = k.mul(&Kernel::constant(0.5)).add(&Kernel::constant(1.5));
        let phase = y
            .mul(&freq)
            .sub(&x.mul(&Kernel::constant(0.47)))
            .sub(&Kernel::constant(0.37));
        phase.cos().div(&denom)
    });
    a.add(&b)
}

fn eval_field(kernel: &Kernel) -> Vec<f32> {
    let program = Manifold::compile(kernel, [W, H]);
    Lattice::frame(W as usize, H as usize)
        .collapse(&program)
        .buffer()
        .to_vec()
}

#[test]
fn sdf_aa_and_map_curl_jit_output_is_finite_and_in_range() {
    let fbm = fbm_field();

    let aa = sdf::aa(&fbm);
    assert!(
        eval_field(&aa)
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
        "sdf::aa(fbm) coverage must be finite and in [0, 1]"
    );

    let curl = Map::curl(&fbm, 10.0);
    let curl_sum = curl.u().add(curl.v());
    assert!(
        eval_field(&curl_sum).iter().all(|&v| v.is_finite()),
        "Map::curl(fbm) output must be finite"
    );

    let warped = warped_field();
    let warped_aa = sdf::aa(&warped);
    assert!(
        eval_field(&warped_aa)
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
        "sdf::aa(warped) coverage must be finite and in [0, 1]"
    );

    let disjoint = disjoint_siblings_kernel();
    assert!(
        eval_field(&disjoint).iter().all(|&v| v.is_finite()),
        "disjoint_siblings output must be finite"
    );
}
