//! Frame tables and a clock bound per frame, a reduction bound per schedule.
use pixelflow_core::{DiscreteManifold, DiscreteParam, Kernel, Uniform};
use pixelflow_graphics::{
    colors::Rgba,
    render::scene::{SceneField, Viewport},
};
use pixelflow_ir::Monoid;
use scene_build::Geometry;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let count = Uniform::new(2.);
    let clock = Uniform::new(0.);
    let sum = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.), &count.kernel(), |i| {
        Kernel::x().add(i)
    });
    let ramp = DiscreteManifold::new(vec![1., 0.5, 0.25, 0.125], 4, 1);
    let ink = DiscreteParam::new([4, 1]);
    let mask = DiscreteParam::new([1, 2]);
    let color = Rgba::new(
        sum.mul(&Kernel::constant(1. / 1024.)),
        ink.nearest()
            .add(&clock.kernel().mul(&ramp.kernel()).mul(&mask.nearest())),
        Kernel::y().mul(&Kernel::constant(1. / 32.)),
        1.,
    );
    let field = SceneField {
        color: &color,
        params: [count, clock],
        sampling: None,
    };
    let size = [129, 7];
    let geometry = if cfg!(feature = "fixed") {
        Geometry::Fixed(size)
    } else {
        Geometry::Adaptive(Viewport::Pixels(size))
    };
    // Export order deliberately differs from the order the shader reads.
    scene_build::write_with_inputs(field, geometry, &[mask, ink])
}
