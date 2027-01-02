//! The display: one window's buffers and pacing on the thread that owns the window.
//!
//! - `driver`: the actor that thread runs, and what it does between messages
//! - `ops`: what a platform supplies (X11, Cocoa, a browser)
//! - `window_keeper`: who holds each frame buffer
//! - `pacing`: which refreshes become frame requests
//! - `messages`: what the driver hears and what it reports

pub(crate) mod driver;
pub mod messages;
pub mod ops;
mod pacing;
pub mod window_keeper;

pub use messages::DisplayEvent;
