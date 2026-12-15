//! Build the two browser targets and native reference frames from one scene.
use super::*;
use pixelflow_graphics::render::scene::Scene;
use pixelflow_graphics::render::{Frame, Rgba8, scene::compile_packed_for};
use std::{fs, path::Path};

pub fn build(dir: &Path) -> anyhow::Result<()> {
    use pixelflow_runtime::platform::export;
    let (color, params) = field(SIZE);
    export::scene(dir, SIZE, &color, &params).map_err(|e| anyhow::anyhow!("{e}"))?;
    export::cue(
        dir,
        "takeoff",
        &sound::takeoff(sound::TAKEOFF.as_secs_f32()),
        sound::TAKEOFF,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    export::cue(dir, "music", &sound::tune(), None).map_err(|e| anyhow::anyhow!("{e}"))?;
    let cpu = compile_packed_for::<Rgba8>(&color, SIZE);
    let mut block = cpu.block();
    let mut frame = Frame::<Rgba8>::new(SIZE[0], SIZE[1]);
    for room in 0..game::ROOMS.len() {
        let args = game::reference(room);
        for (arg, v) in params.into_iter().zip(args) {
            block.set(arg, v).expect("reference uniform");
        }
        Scene::Packed(cpu.bind_with(&[], &block)).render(&mut frame, 2);
        fs::write(dir.join(format!("room{room}.rgba")), frame.as_bytes())?;
    }
    Ok(())
}
