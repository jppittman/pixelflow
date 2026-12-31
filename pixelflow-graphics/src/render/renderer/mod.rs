//! # The renderer
//!
//! [`start`] puts a renderer on a run queue and returns its handle. A [`RenderRequest`] carries
//! a scene, a frame and a payload of the caller's. The [`RenderResponse`] brings the frame and
//! the payload back, even when rendering is paused.
//!
//! The renderer specializes a grid for its shape, metrics and pixel format. Helpers compute
//! one missing tile per turn, then draw one dense band per turn. The last ticket returns
//! the frame to the caller.

mod actor;
mod messages;
mod pass;
#[cfg(test)]
pub(super) mod tests;

pub use actor::start;
pub use messages::{
    RenderConfig, RenderControl, RenderManagement, RenderRequest, RenderResponse, RendererHandle,
};
