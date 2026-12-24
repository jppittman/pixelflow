//! # The render actor
//!
//! A [`RenderRequest`] carries a scene, frame and caller payload. The actor
//! delegates drawing to the frame storage's [`RenderTarget`](crate::render::scene::RenderTarget)
//! implementation. The default target renders CPU bands. A macOS surface
//! can also run a Metal scene. [`RenderResponse`] returns the frame and
//! payload even when rendering is paused.
//!
//! `RenderCore` decides from the pause state and thread count each message carries. [`RendererActor`]
//! handles the startup handshake and response channel.

pub mod actor;
pub mod messages;

pub use actor::RendererActor;
pub use messages::{
    RenderConfig, RenderControl, RenderManagement, RenderRequest, RenderResponse, RendererHandle,
    RendererSetup, RendererSetupHandle,
};
