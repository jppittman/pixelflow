//! Frame tables and a clock bound per frame, a reduction bound per schedule.
use pixelflow_core::{DiscreteManifold, DiscreteParam, Kernel, Lattice, Uniform};
use pixelflow_graphics::{
    colors::Rgba,
    render::scene::{SceneField, Viewport},
};
use pixelflow_ir::Monoid;
use pixelflow_runtime::audio::Start;
use scene_build::{Geometry, Samples};
use std::{error::Error, path::Path};

pub(super) fn build(entry: &str, directory: &Path) -> Result<(), Box<dyn Error>> {
    let size = [129, 7];
    let geometry = match entry {
        "fixed_scene" => Geometry::Fixed(size),
        "adaptive_scene" => Geometry::Adaptive(Viewport::Pixels(size)),
        "fit_scene" => Geometry::Adaptive(Viewport::Fit(size)),
        "ink_pass" => return Ok(ink(directory)?),
        "controls" => return Ok(scene_build::pointers(directory, 2, [&super::button()])?),
        "soundtrack" => return Ok(super::score(&Start::whole()).export_library(directory)?),
        _ => return Err(format!("unknown program {entry}").into()),
    };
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
    // Export order deliberately differs from the order the shader reads.
    field.export_with_inputs(geometry, directory, &[mask, ink])
}

fn ink(directory: &Path) -> std::io::Result<()> {
    let source = DiscreteParam::new([64, 32]);
    let gain = Uniform::new(1.);
    // A second pass reads a fold ordinal and only one spatial coordinate
    // per factor. Rebinding gain changes only the horizontal producer.
    let wave = |v: Kernel| v.sin().sin().sin();
    let folded = Kernel::sum_over(8, |i| {
        let x = Kernel::x().add(&gain.kernel()).sub(i);
        let y = Kernel::y().sub(i);
        wave(x).mul(&wave(y))
    });
    scene_build::pixels(
        directory,
        &Lattice::new([64, 32]),
        Samples {
            fields: [source.nearest().mul(&gain.kernel()), folded],
            params: vec![gain],
            inputs: vec![source],
            assets: vec![],
        },
    )
}
