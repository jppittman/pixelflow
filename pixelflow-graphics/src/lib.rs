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
//! Scene::Packed(program.frame()).render(&mut frame);
//! assert_eq!(&frame.as_bytes()[..4], &[255, 186, 104, 255]);
//! ```
//!
//! For repeated scenes, [`render::scene::SceneLattice`] plans reusable
//! static fields and [`render::scene::SceneProgram`] binds frame inputs.
//! The [renderer](render::renderer) shares a frame among several threads. On macOS
//! the `metal` feature also supports a BGRA surface through the runtime.
//!
//! ## Maps, unit fields, geometry, noise, warps, and lighting
//!
//! [`coord::Map`] models smooth 2-D coordinate maps (`ℝ² → ℝ²`) with
//! contravariant pullback ([`coord::Map::apply`], [`coord::Map::pull`]),
//! diagram composition ([`coord::Map::then`]), and canonical generators
//! (`translate`, `scale`, `rotate`, `fold_radial`, `segment`, `tile`,
//! `refract`, `curl`). [`unit::Unit`] models closed `[0, 1]` scalar fields
//! with explicit `Real → Unit` transfers (`ramp`, `smooth`, `optical`,
//! `from_signed`) and clamp-free closed algebra.
//! [`sdf::Point`] groups antialiased hits with conservative bounds, while
//! [`sdf::aa`], [`sdf::bloom`], and [`sdf::segment_frame`] operate directly on
//! raw signed distance fields. [`noise`] provides periodic value, gradient,
//! fBm, and domain-warped noise fields. [`warp::Warp`] composes additive 2-D
//! coordinate displacements (shake, punch, shockwave, swirl) alongside
//! [`warp::vignette`], [`warp::luma`], and [`warp::chromatic`].
//! [`lighting::CutoutLight`] queries the same contour for directional
//! visibility and contact darkening, [`lighting::DiffuseSh`] supplies
//! diffuse environment light, and [`lighting::radial_falloff`] / [`lighting::star8`]
//! provide compact 2-D falloffs and glints. For analytic 3-D scenes under the
//! fixed observer at the origin, [`scene3d::Ray`] intersects spheres and
//! horizontal/depth planes ([`scene3d::Plane::at_height`], [`scene3d::Plane::at_depth`]),
//! supports pinhole projection, reflection, Snell refraction, Schlick
//! [`scene3d::fresnel`], and heightfield [`scene3d::height_normal`].
//! [`scene3d::Hit::select`] chooses the material or the background.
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
//! For repeated glyphs, [`fonts::GlyphAtlas`] keeps pixel-center coverage
//! in one floating-point table, whose tiles are computed by the first frame
//! that draws them. [`render::cell_grid::CellGridView`]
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
