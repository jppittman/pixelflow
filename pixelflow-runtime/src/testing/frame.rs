//! A frame in this platform's memory, made with no platform running.

use crate::platform::{PlatformFrame, PlatformMemory, PlatformPixel};

/// Platform memory a test can make at an extent without the platform's connection or window.
/// Returns the memory and its pitch in pixels.
///
/// Implemented beside each memory type: here for the heap, and by the platform for its own
/// (an `IOSurface` needs only IOKit, not a window server).
pub trait TestMemory: Sized {
    fn with_extent(width: u32, height: u32) -> (Self, u32);
}

impl TestMemory for Vec<PlatformPixel> {
    fn with_extent(width: u32, height: u32) -> (Self, u32) {
        let len = width as usize * height as usize;
        (vec![PlatformPixel::default(); len], width)
    }
}

/// A `width × height` frame in [`PlatformMemory`], at whatever pitch that memory has: what a
/// test hands the driver where production hands it a frame the platform allocated.
///
/// # Panics
///
/// Panics if the platform cannot make the memory.
#[must_use]
pub fn frame(width: u32, height: u32) -> PlatformFrame
where
    PlatformMemory: TestMemory,
{
    let (memory, pitch) = PlatformMemory::with_extent(width, height);
    PlatformFrame::from_memory(memory, width, height, pitch)
}
