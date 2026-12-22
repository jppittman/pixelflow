pub mod audio;
mod connection;
pub mod events;
mod memory;
pub mod platform;
mod refresh;
mod screen_format;
pub mod window;

pub use audio::LinuxAudioSink;
pub use platform::{LinuxOps, set_shared_waker};

/// Where a Linux frame's pixels live: a MIT-SHM segment the X server reads in
/// place, or a heap block copied to it on a display without MIT-SHM. Which,
/// is probed once at startup (`docs/runtime/2026-12-11-zero-copy-presentation.md`
/// §5, PR 2).
pub type PlatformMemory = memory::X11Memory;
