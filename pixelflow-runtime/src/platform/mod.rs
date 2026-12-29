pub mod waker;

#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(target_os = "linux")]
pub mod linux;

#[cfg(target_os = "macos")]
pub use macos::*;

#[cfg(target_os = "linux")]
pub use linux::*;

pub use pixelflow_graphics::render::color::PlatformPixel;

// Where a frame's pixels live: memory this platform's compositor can read.
// Chosen once per OS, like `PlatformPixel`, so every frame of a run has the
// same kind and nothing downstream asks which (zero-copy presentation §2).
#[cfg(target_os = "linux")]
pub use linux::PlatformMemory;
#[cfg(target_os = "macos")]
pub use macos::PlatformMemory;

#[cfg(all(feature = "audio", target_os = "linux"))]
pub use linux::LinuxAudioSink as NativeAudioSink;
#[cfg(all(feature = "audio", target_os = "macos"))]
pub use macos::MacAudioSink as NativeAudioSink;

/// The one frame type the runtime carries: platform pixels in platform memory.
pub type PlatformFrame = pixelflow_graphics::render::Frame<PlatformPixel, PlatformMemory>;

pub type PlatformDriver = crate::display::driver::DriverActor<ActivePlatform>;

// Re-export platform-specific types
#[cfg(target_os = "macos")]
pub type ActivePlatform = crate::display::platform::PlatformActor<macos::MetalOps>;

#[cfg(target_os = "linux")]
pub type ActivePlatform = crate::display::platform::PlatformActor<linux::LinuxOps>;

#[cfg(target_os = "wasi")]
pub mod web;
#[cfg(target_os = "wasi")]
pub use web::PlatformMemory;
#[cfg(target_os = "wasi")]
pub type ActivePlatform = crate::display::platform::PlatformActor<web::WebOps>;

mod init;
pub(crate) use init::seal_init;
pub use init::{PlatformInit, send_init};

#[cfg(target_os = "linux")]
use linux::set_memory_limit;
#[cfg(target_os = "macos")]
use macos::set_memory_limit;
#[cfg(target_os = "wasi")]
use web::set_memory_limit;

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod entry;
