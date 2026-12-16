#[cfg(not(target_os = "wasi"))]
#[path = "../colors.rs"]
pub mod colors;
#[cfg(not(target_os = "wasi"))]
#[path = "../fonts/mod.rs"]
pub mod fonts;
#[cfg(not(target_os = "wasi"))]
#[path = "../lighting.rs"]
pub mod lighting;
#[cfg(not(target_os = "wasi"))]
#[path = "../scene3d.rs"]
pub mod scene3d;
#[cfg(not(target_os = "wasi"))]
#[path = "../sdf.rs"]
pub mod sdf;
#[cfg(not(target_os = "wasi"))]
#[path = "../ui/mod.rs"]
pub mod ui;
#[cfg(not(target_os = "wasi"))]
#[path = "../vector/mod.rs"]
pub mod vector;

#[cfg(not(target_os = "wasi"))]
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
