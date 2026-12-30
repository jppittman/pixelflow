pub mod frame;
pub mod mock_engine;
pub mod scene;

pub use frame::{TestMemory, frame};
pub use mock_engine::MockEngine;
pub use scene::{black_scene, constant_scene};

/// A `width × height` physical extent in device pixels for tests that construct
/// driver-reported geometry without a live platform driver.
#[must_use]
pub const fn physical_size(width: u32, height: u32) -> crate::geometry::PhysicalSize {
    crate::geometry::PhysicalSize::new(width, height)
}
