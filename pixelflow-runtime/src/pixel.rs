//! The platform's framebuffer: its pixel format, the memory frames live in,
//! and the frame type the two make.

pub use crate::platform::{PlatformFrame, PlatformMemory, PlatformPixel};

/// A `width × height` frame in heap memory, rows packed (`pitch == width`),
/// filled with the default pixel.
///
/// Heap memory is a kind every platform can show — by copying it — so
/// `PlatformMemory` takes a `Vec` on every platform. This is the frame a
/// platform whose display cannot share memory allocates, and the one a test
/// that drives the pull with no OS behind it hands round.
#[must_use]
pub fn heap_frame(width: u32, height: u32) -> PlatformFrame {
    let pixels = (width as usize) * (height as usize);
    PlatformFrame::from_memory(
        PlatformMemory::from(vec![PlatformPixel::default(); pixels]),
        width,
        height,
        width,
    )
}
