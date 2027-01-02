pub mod cell_grid;
pub mod color;
pub mod frame;
pub mod packed;
pub mod pixel;
pub mod psychedelic;
pub mod renderer;
pub mod scene;

#[cfg(test)]
mod pict; // PICT-style pairwise covering-array generator (POC)
#[cfg(test)]
mod pict_color_tests; // Pairwise color/pixel testing built on `pict`

pub use color::{AttrFlags, Bgra8, Color, NamedColor, Rgba8};
pub use frame::Frame;
pub use pixel::Pixel;

/// The offset from a pixel index to its center on each axis.
pub const PIXEL_CENTER: f32 = 0.5;

/// Contramap a continuous field so integer lattice indices `(x, y)` sample
/// pixel centers `(x + 0.5, y + 0.5)`.
#[must_use]
pub fn at_pixel_centers(field: &pixelflow_core::Kernel) -> pixelflow_core::Kernel {
    let half = pixelflow_core::Kernel::constant(PIXEL_CENTER);
    field.at(
        pixelflow_core::Kernel::x().add(&half),
        pixelflow_core::Kernel::y().add(&half),
    )
}
