//! Inspect the materialization policy on the shader benchmark suite at 1080p.
use pixelflow_core::{CellGridMetrics, CellGridShape, Kernel, Uniform, lattice::materialize::Plan};
use pixelflow_graphics::{
    fonts::{Font, text},
    render::{Bgra8, Pixel, packed::packed_kernel},
};
use pixelflow_pipeline::shader_bench::*;
fn report(name: &str, k: Kernel, extent: [u32; 2]) {
    let plan = Plan::discover(&k);
    let costs = plan.candidates().iter().map(|c| c.cost).collect::<Vec<_>>();
    let samples: u64 = plan
        .selected(extent)
        .iter()
        .map(|c| {
            let [w, h] = c.grid(extent);
            u64::from(w) * u64::from(h)
        })
        .sum();
    println!(
        "{name:24} {:>8} {:>8} {samples:>9}  {costs:?}",
        k.uniforms().len(),
        plan.selected(extent).len()
    );
}
fn main() {
    let frame = [1920, 1080];
    let shifts = Bgra8::packed_shifts().expect("packed BGRA");
    println!("shader                   uniforms selected   samples  static frontier costs");
    for name in SHADERTOY_KERNEL_NAMES.into_iter().chain(NAMED_KERNEL_NAMES) {
        report(name, named_kernel(name).expect("registered shader"), frame);
    }
    let c = pixelflow_graphics::render::psychedelic::channels(1920, 1080, Uniform::new(0.));
    report("psychedelic", packed_kernel(&c.into(), shifts), frame);
    let font = Font::parse(include_bytes!(
        "../../pixelflow-graphics/assets/DejaVuSansMono-Fallback.ttf"
    ))
    .expect("demo font");
    report(
        "glyph A",
        font.glyph_kernel_scaled('A', 32.)
            .expect("glyph A")
            .kernel(),
        [32, 32],
    );
    report("run", text(&font, "PixelFlow", 32.).kernel(), [180, 40]);
    let shape = CellGridShape {
        cols: 120,
        rows: 33,
        atlas_width: 1024,
        atlas_height: 512,
        frame_w: frame[0],
        frame_h: frame[1],
    };
    let grid = shape.channel_kernels();
    report(
        "cell grid (uniform)",
        packed_kernel(&grid.channels.into(), shifts),
        frame,
    );
    let fixed = shape.specialized_channels(CellGridMetrics {
        cell_w: 8.,
        cell_h: 16.,
        density: 2.,
        scale: 2.,
        tile_w: 32,
        tile_h: 32,
    });
    report(
        "cell grid (fixed)",
        packed_kernel(&fixed.channels.into(), shifts),
        frame,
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
        program.collapse_rows(PlaneRegion::rows(127, 0, 73), &mut result, 127);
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
