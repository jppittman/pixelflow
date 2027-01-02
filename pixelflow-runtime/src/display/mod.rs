// src/display/mod.rs
//! Channel-based display system.
//!
//! - `PlatformOps`: Platform-specific display backend operations (Metal, X11, Web)
//! - `PlatformActor`: Drives `PlatformOps`, pacing, and buffer loans
//! - `DriverActor`: Wraps a `Platform` implementation as a troupe actor
//! - Messages: Display events and render snapshots

// pub mod generic;
pub mod ops;
pub mod platform;
pub mod window_keeper;

pub mod driver;
pub mod messages;

pub use driver::DriverActor;
pub use messages::DisplayEvent;
pub use platform::Platform;
