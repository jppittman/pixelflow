pub mod events;
pub mod platform;
pub mod window;

pub use platform::{LinuxOps, set_shared_waker};

/// Where a Linux frame's pixels live. A heap block while presentation still
/// copies through `XPutImage`; the X11 image memory once it does not
/// (`docs/runtime/2026-12-11-zero-copy-presentation.md` §5, PR 2).
pub type PlatformMemory = Vec<super::PlatformPixel>;
