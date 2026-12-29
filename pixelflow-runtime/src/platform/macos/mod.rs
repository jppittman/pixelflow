//! macOS platform support.

#[cfg(feature = "audio")]
pub mod audio;
pub mod cocoa;
mod display_link;
pub mod events;
pub mod platform;
mod surface;
pub mod sys;
pub mod window;

#[cfg(feature = "audio")]
pub use audio::MacAudioSink;
pub use platform::MetalOps;
pub use window::Presentation;

/// Where a macOS frame's pixels live: an `IOSurface` in `PlatformPixel`'s format, locked while the
/// CPU may write it, which the window server reads with no copy
/// (`docs/runtime/2026-12-11-zero-copy-presentation.md` §5, PR 3).
pub type PlatformMemory = surface::IoSurfaceMemory;

pub(super) fn set_memory_limit(_: std::num::NonZeroU64) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "macOS cannot enforce a PixelFlow address-space ceiling",
    ))
}

#[cfg(test)]
mod init_tests {
    #[test]
    fn no_advisory_success_for_memory_limit() {
        let bytes = std::num::NonZeroU64::new(1 << 30).unwrap();
        let error = super::set_memory_limit(bytes).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::Unsupported);
    }
}
