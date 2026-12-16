//! # PixelFlow Graphics
//!
//! Describe a scene as a function of position, then compile it at the
//! drawable extent. [`scene3d::Rgba`] holds four normalized channel fields
//! or a choice between whole colors. The [packer](render::packed) quantizes
//! the channels and preserves each choice as one conditional on packed words.
//! [`Pixel::packed_shifts`] supplies the destination byte order.
//!
//! ## Render a CPU frame
//!
//! ```
//! use pixelflow_graphics::{Frame, Rgba8, scene3d::Rgba};
//! use pixelflow_graphics::render::scene::{compile_packed_for, Scene};
//!
//! let color = Rgba::rgb(0xffba68);
//! let program = compile_packed_for::<Rgba8>(&color, [64, 48]);
//! let mut frame = Frame::<Rgba8>::new(64, 48);
//! Scene::Packed(program.frame()).render(&mut frame, 2);
//! assert_eq!(&frame.as_bytes()[..4], &[255, 186, 104, 255]);
//! ```
//!
//! For repeated scenes, [`render::scene::SceneLattice`] plans reusable
//! static fields and [`render::scene::SceneProgram`] binds frame inputs.
//! CPU workers claim bands aligned to the compiled traversal. On macOS
//! the `metal` feature also supports a BGRA surface through the runtime.
//!
//! ## Geometry and lighting
//!
//! [`sdf::Point`] groups antialiased hits with conservative bounds.
//! [`lighting::CutoutLight`] queries the same contour for directional
//! visibility and contact darkening. [`lighting::DiffuseSh`] supplies
//! diffuse environment light. For analytic 3-D scenes, [`scene3d::Ray`]
//! intersects spheres and planes. [`scene3d::Hit::select`] chooses the
//! material or the background.
//!
//! ## Menus and HUDs
//!
//! [`ui::Surface`] pairs a premultiplied picture with a field of replies.
//! One placement governs both. Compile the color for display and collapse
//! only the input projection at the active pointer positions.
//!
//! ## Text and grids
//!
//! [`fonts::text()`] combines signed areas across a run of TrueType glyphs.
//! For repeated glyphs, [`fonts::GlyphAtlas`] caches pixel-center coverage
//! in one floating-point buffer. [`render::cell_grid::CellGridView`]
//! specializes extents and metrics, then accepts fresh cell and atlas
//! snapshots. [`render::scene::compile_cell_grid_for`] also supports
//! animated metrics through uniforms.
//!
//! [`Color`] and [`NamedColor`] describe ANSI, indexed and RGB inputs.
//! [`Color::to_f32_rgba`] supplies the channel values. [`Rgba8`] and
//! [`Bgra8`] describe storage. [`PlatformPixel`] selects the native layout.

mod components;
pub use components::*;
pub mod render;
#[cfg(test)]
mod test_support;

// Re-export render
pub use render::color::{
    AttrFlags, Bgra8, Color, NamedColor, Pixel, PlatformPixel, Rgba8, WebPixel, X11Pixel,
};
