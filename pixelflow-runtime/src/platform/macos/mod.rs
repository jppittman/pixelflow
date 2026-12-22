//! macOS platform support.

pub mod audio;
pub mod cocoa;
mod display_link;
pub mod events;
pub mod platform;
mod surface;
pub mod sys;
pub mod window;

pub use audio::MacAudioSink;
pub use platform::MetalOps;
pub use window::Presentation;

/// Where a macOS frame's pixels live: an `IOSurface` in `PlatformPixel`'s format, locked while the
/// CPU may write it, which the window server reads with no copy
/// (`docs/runtime/2026-12-11-zero-copy-presentation.md` §5, PR 3).
pub type PlatformMemory = surface::IoSurfaceMemory;
