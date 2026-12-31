//! # The renderer
//!
//! [`start`] puts a renderer on a run queue and returns its handle. A [`RenderRequest`] carries
//! a scene, a frame and a payload of the caller's. The [`RenderResponse`] brings the frame and
//! the payload back, even when rendering is paused.
//!
//! Several helpers draw a frame together, one band a turn, so whatever else is on the queue gets
//! its turn between bands. Nobody waits for a frame: the last helper to finish causes the answer.
//! Frame memory with a device of its own, such as a macOS surface, has that device draw the
//! scenes made for it ([`RenderTarget`](crate::render::scene::RenderTarget)).

mod actor;
mod messages;
mod pass;
#[cfg(test)]
pub(super) mod tests;

pub use actor::start;
pub use messages::{
    RenderConfig, RenderControl, RenderManagement, RenderRequest, RenderResponse, RendererHandle,
};
