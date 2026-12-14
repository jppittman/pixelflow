//! Inspect the materialization policy on the shader benchmark suite at 1080p.
use pixelflow_core::{Kernel, Uniform, lattice::materialize::Plan};
use pixelflow_pipeline::shader_bench::*;
fn report(name: &str, k: Kernel) {
    let plan = Plan::discover(&k);
    let costs = plan.candidates().iter().map(|c| c.cost).collect::<Vec<_>>();
    println!(
        "{name:24} {:>8} {:>8}  {costs:?}",
        k.uniforms().len(),
        plan.selected([1920, 1080]).len()
    );
}
fn main() {
    println!("shader                   uniforms selected  static 2D frontier costs");
    for name in SHADERTOY_KERNEL_NAMES.into_iter().chain(NAMED_KERNEL_NAMES) {
        report(name, named_kernel(name).expect("registered shader"));
    }
    let c = pixelflow_graphics::render::psychedelic::channels(1920, 1080, Uniform::new(0.));
    report(
        "psychedelic",
        pixelflow_graphics::render::packed::packed_kernel(&c.into(), [16, 8, 0, 24]),
    );
}

#[test]
fn selected_scalar_shaders_agree_with_live_pixel_samples() {
    use pixelflow_core::{Lattice, PlaneRegion};
    let extent = [127, 73];
    let lattice = Lattice::new(extent);
    let render = |kernel: &Kernel| {
        let program = lattice.compile(kernel);
        let mut result = vec![0.; 127 * 73];
        program
            .bind(&[])
            .collapse_rows(PlaneRegion::rows(127, 0, 73), &mut result, 127);
        result
    };
    let mut checked = 0;
    for name in SHADERTOY_KERNEL_NAMES.into_iter().chain(NAMED_KERNEL_NAMES) {
        let field = named_kernel(name).expect("registered shader");
        let plan = Plan::discover(&field);
        if plan.selected(extent).is_empty() {
            continue;
        }
        let cached = plan.pixel_program(extent);
        for (pixel, (a, b)) in render(&field).into_iter().zip(render(&cached)).enumerate() {
            assert!(
                a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-5 * (1. + a.abs()),
                "{name} pixel {pixel}: {a} vs {b}"
            );
        }
        checked += 1;
    }
    assert!(checked > 0, "no shader exercised the cache");
}
