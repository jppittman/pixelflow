//! macOS platform support.

pub mod cocoa;
pub mod events;
pub mod platform;
pub mod sys;
pub mod window;

pub use platform::MetalOps;

/// Where a macOS frame's pixels live. A heap block while presentation still
/// copies into a Metal texture; an `IOSurface` once it does not
/// (`docs/runtime/2026-12-11-zero-copy-presentation.md` §5, PR 3).
pub type PlatformMemory = Vec<super::PlatformPixel>;
