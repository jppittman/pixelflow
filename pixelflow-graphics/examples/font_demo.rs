//! Paint a run of text through the scene renderer and write its RGBA frame.
//! Run with `cargo run --release -p pixelflow-graphics --example font_demo -- out.png`.

#[path = "support/png.rs"]
mod png;

use pixelflow_graphics::fonts::{Font, text};
use pixelflow_graphics::render::{
    Frame,
    color::Rgba8,
    scene::{Scene, compile_packed_for},
};

const FONT_BYTES: &[u8] = include_bytes!("../assets/DejaVuSansMono-Fallback.ttf");

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "font_demo.png".to_string());

    let font = Font::parse(FONT_BYTES).expect("parse font");
    let message = "pixelflow: fonts are Kernels now";
    let size = 32.0f32;

    let run = text(&font, message, size);
    let color = run.paint(0xffffff, 0x000000);
    let [width, height] = [620, (size * 1.4) as u32];
    let mut frame = Frame::<Rgba8>::new(width, height);
    let program = compile_packed_for::<Rgba8>(&color, [width, height]);
    Scene::Packed(program.frame_with(&program.block())).render(&mut frame, 1);
    png::write_png(&out_path, width, height, frame.as_bytes());
    println!("wrote {out_path}");
}
