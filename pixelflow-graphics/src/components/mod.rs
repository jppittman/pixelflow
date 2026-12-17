#[path = "../colors.rs"]
pub mod colors;
#[path = "../fonts/mod.rs"]
pub mod fonts;
#[cfg(not(target_os = "wasi"))]
#[path = "../lighting.rs"]
pub mod lighting;
#[cfg(not(target_os = "wasi"))]
#[path = "../scene3d.rs"]
pub mod scene3d;
#[path = "../sdf.rs"]
pub mod sdf;
#[path = "../ui/mod.rs"]
pub mod ui;
#[path = "../vector/mod.rs"]
pub mod vector;

#[path = "../space.rs"]
pub mod space;

// Re-export fonts (user-facing types only)
#[cfg(not(target_os = "wasi"))]
pub use fonts::CachedGlyph;
#[cfg(not(target_os = "wasi"))]
pub use fonts::CachedText;
#[cfg(not(target_os = "wasi"))]
pub use fonts::Font;
#[cfg(not(target_os = "wasi"))]
pub use fonts::GlyphCache;

pub use crate::render::frame::Frame;
