//! A statically linked SVG, placed in a scene and rendered to an RGBA8 file.
//!
//! ```sh
//! cargo run --release -p pixelflow-svg --example badge -- badge.rgba
//! magick -size 370x230 -depth 8 rgba:badge.rgba badge.png
//! ```
use pixelflow_core::{Kernel, Lattice};
use pixelflow_graphics::colors::Rgba;
use pixelflow_graphics::svg::Svg;
use pixelflow_svg::include_svg;

/// Compiled while this example was: the binary holds its producers' code.
static BADGE: Svg = include_svg!("tests/assets/badge.svg", scale = 5.0);

fn main() -> std::io::Result<()> {
    let output = std::env::args().nth(1).expect("usage: badge <output.rgba>");
    let [w, h] = BADGE.extent();
    let channels = BADGE
        .at(Kernel::x(), Kernel::y())
        .over(&Rgba::rgb(0xffffff));
    let rgba = channels.packed_for::<pixelflow_graphics::Rgba8>();
    let pixels = Lattice::new([w, h]).bake(&rgba);
    let bytes: Vec<u8> = pixels
        .expect("bake packed words")
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    std::fs::write(&output, bytes)?;
    eprintln!("{w}x{h} RGBA8 -> {output}");
    Ok(())
}
