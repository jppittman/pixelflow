#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod cell_grid;
pub mod color;
mod contract;
pub mod frame;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod packed;
pub mod pixel;
#[cfg(not(target_os = "wasi"))]
pub mod psychedelic;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_os = "wasi"))]
pub use pixelflow_core::raster;
pub mod renderer;
#[cfg(not(target_os = "wasi"))]
pub mod scene;
#[cfg(target_os = "wasi")]
#[path = "web_scene.rs"]
pub mod scene;

#[cfg(test)]
mod pict; // PICT-style pairwise covering-array generator (POC)
#[cfg(test)]
mod pict_color_tests; // Pairwise color/pixel testing built on `pict`

pub use color::{AttrFlags, Bgra8, Color, NamedColor, Rgba8, WebPixel, X11Pixel};
pub use frame::Frame;
pub use pixel::Pixel;
