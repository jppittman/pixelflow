//! # Font Rendering Pipeline
//!
//! Bridges vector font formats (TTF) to glyph coverage kernels
//! ([`pixelflow_core::Kernel`]).
//!
//! ## Architecture: Four Layers
//!
//! ```text
//! Text Layer (text())
//!      ↓
//!      │  Layout: advances/kerning; one outline, placed
//!      │
//! Atlas Layer (GlyphAtlas)
//!      ↓
//!      │  Lattice::bake_pixels f32 AA coverage tiles in one buffer
//!      │
//! Coverage Layer (loop_blinn)
//!      ↓
//!      │  An outline's area under each pixel, as one Kernel
//!      │
//! Font Layer (Font, outline)
//!      ↓
//!      │  TTF parsing; a glyph is geometry, in the caller's frame
//!      │
//! Loading Layer (loader: DataSource, EmbeddedSource, MmapSource, LoadedFont)
//!      ↓
//! In-Memory Font Data
//! ```
//!
//! ## Coverage semantics: the exact area under ink
//!
//! A glyph's coverage of a pixel is `min(|F|, 1)`, where `F` is the pixel's
//! signed area under ink — the non-zero rule's winding number integrated
//! over the pixel. [`loop_blinn`] writes `F` as a formula, one term per
//! monotone arc of the outline, each the area of the pixel to the arc's
//! left within its band, written in closed form
//! (docs/archive/plans/2026-09-23-a-glyph-is-a-formula.md). A pixel on an
//! edge reads the fraction of it the ink covers; a corner and a thin stem
//! read their areas, not a ramp on one distance. Where two contours overlap
//! inside a pixel, `|F|` clamped reads their union as FreeType's rasterizer
//! does, off by the overlap of two fractions.
//!
//! The pixel is the frame's unit square about the sample, so the glyph is
//! built in the frame it is drawn in (every scale is applied to control
//! points on the host) and a caller places it with a translation. There is
//! no separate hard/AA mode — coverage is antialiased by construction.
//!
//! ## Layer 1: Font Loading (`loader` module)
//!
//! Font bytes come from a [`FontSource`]: [`DataSource`] (owned bytes),
//! [`EmbeddedSource`] (bytes baked into the binary), or [`MmapSource`]
//! (zero-copy memory-mapped file). [`LoadedFont`] owns the source and
//! lends out parsed [`Font`] views.
//!
//! ## Layer 2: Glyph Compilation (`outline`, `loop_blinn` and `ttf`)
//!
//! [`Font::parse`] reads the TTF tables (cmap, glyf, loca, hmtx, kern), and
//! `ttf` produces **geometry**: an [`Outline`] of line and quadratic
//! segments, with compound glyphs flattened through their component
//! transforms. Every affine map — the em scale, the screen flip, a
//! component's placement, a pen position — is applied to control points on
//! the host, so the kernel is built in the frame it is evaluated in.
//!
//! [`loop_blinn`] turns an outline into coverage: [`loop_blinn::glyph`] as
//! one kernel over the whole plane, cut to an exact [`Support`]. Metrics
//! come from `advance`/`kern` and their `*_by_id`/`*_scaled` variants.
//!
//! ## Layer 3: Glyph Atlas (`atlas` module)
//!
//! Analytical evaluation walks every curve per sample. [`GlyphAtlas`] bakes
//! glyphs on first use into a uniform grid of square tiles in a single
//! row-major `f32` coverage buffer (with a one-texel zero apron per tile so
//! bilinear taps fade cleanly at tile edges). See the [`atlas`] module docs
//! for the tile layout and growth protocol.
//!
//! ```
//! use pixelflow_graphics::fonts::{Font, atlas::GlyphAtlas};
//!
//! let bytes = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/DejaVuSansMono-Fallback.ttf"));
//! let font = Font::parse(bytes).unwrap();
//! let mut atlas = GlyphAtlas::new(16.0, 1.0, 128);
//! atlas.warm(&font, "AB".chars());
//!
//! assert_ne!(atlas.uv(&font, 'A'), atlas.uv(&font, 'B'));
//! assert_ne!(atlas.uv(&font, 'A'), atlas.blank_uv());
//! ```
//!
//! ## Layer 4: Text Layout (`text` module)
//!
//! [`text()`](text::text) places outlines into one run and sums signed areas
//! before clamping coverage.
//!
//! Both layers produce coverage in `[0, 1]`. Use [`Glyph::paint`] to blend two
//! colors, or `lattice.bake_pixels(&glyph.kernel())` to cache coverage.

//! ## Supported Formats
//!
//! - **TTF** (TrueType): quadratic Bézier outlines, cmap formats 4 and 12,
//!   horizontal kerning (kern format 0).
//!
//! [`Outline`]: outline::Outline
//! [`Support`]: loop_blinn::Support
//!
pub mod atlas;
#[cfg(any(unix, windows))]
pub mod loader;
pub use crate::vector::{loop_blinn, outline};
pub mod text;
pub mod ttf;

#[cfg(test)]
pub(crate) use pixelflow_core::lattice::PIXEL_CENTER;

// Re-export font types (user-facing only)
pub use loop_blinn::{FontPrograms, Glyph, GlyphRows, Support};
pub use outline::{Affine, Contour, ContourError, Outline, Segment};
pub use ttf::Font;

// Re-export loader types
#[cfg(any(unix, windows))]
pub use loader::DataSource;
#[cfg(any(unix, windows))]
pub use loader::EmbeddedSource;
#[cfg(any(unix, windows))]
pub use loader::FontSource;
#[cfg(any(unix, windows))]
pub use loader::LoadedFont;
#[cfg(any(unix, windows))]
pub use loader::MmapSource;

// Re-export text
pub use text::text;

// Re-export atlas
pub use atlas::GlyphAtlas;

/// Embedded monospaced fallback face for applications that need predictable metrics.
pub const FALLBACK_MONO: &[u8] = include_bytes!("../../assets/DejaVuSansMono-Fallback.ttf");
