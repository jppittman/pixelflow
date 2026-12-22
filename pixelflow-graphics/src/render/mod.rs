pub mod cell_grid;
pub mod color;
mod contract;
pub mod frame;
pub mod packed;
pub mod pixel;
pub mod psychedelic;
pub use pixelflow_core::raster;
pub mod renderer;
pub mod scene;

#[cfg(test)]
mod pict; // PICT-style pairwise covering-array generator (POC)
#[cfg(test)]
mod pict_color_tests; // Pairwise color/pixel testing built on `pict`

pub use color::{AttrFlags, Bgra8, Color, NamedColor, Rgba8, WebPixel, X11Pixel};
pub use frame::Frame;
pub use pixel::Pixel;
