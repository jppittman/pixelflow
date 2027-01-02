//! What a renderer is sent and what it sends back.
//!
//! - **Data**: a frame to draw.
//! - **Control**: pause and resume.
//! - **Management**: the thread count, and a query for the configuration.

use crate::render::Pixel;
use crate::render::frame::Frame;
use crate::render::scene::Scene;
use actor_scheduler::ActorHandle;
use std::sync::mpsc::Sender;
use std::time::Duration;

/// A frame to draw (Data lane).
pub struct RenderRequest<P: Pixel, Meta = (), M = Vec<P>> {
    /// The scene to render: four channel kernels compiled at the frame's
    /// lattice shape for pixel format `P`.
    pub scene: Scene<P>,
    /// The frame buffer to render into, in whatever memory `M` its owner
    /// allocated it in.
    pub frame: Frame<P, M>,
    /// Caller-owned payload, returned untouched in the [`RenderResponse`].
    ///
    /// The renderer never reads this. It exists so a caller that has to split a larger value
    /// apart to send the frame here can send the *rest of it* along too, instead of stashing it
    /// somewhere and reassembling on completion — the state that gets stashed is not
    /// coordination state, it is half of a torn value. Defaults to `()` for callers with
    /// nothing to carry.
    pub meta: Meta,
}

/// Completed frame rendering response.
pub struct RenderResponse<P: Pixel, Meta = (), M = Vec<P>> {
    /// The rendered frame.
    pub frame: Frame<P, M>,
    /// Time taken to render, or `None` if the renderer was paused and did not render.
    ///
    /// The frame comes back either way — see [`RenderRequest::frame`]. Whether it was *rendered*
    /// is the optional part; whether the caller gets its buffer back never was.
    pub render_time: Option<Duration>,
    /// The [`RenderRequest::meta`] payload, returned exactly as it was given.
    pub meta: Meta,
}

/// Playback changes (Control lane). They overtake requests that are still waiting.
///
/// `Message::Shutdown` stops the renderer.
#[derive(Debug, Clone, Copy)]
pub enum RenderControl {
    /// Return every frame undrawn until [`Resume`](Self::Resume).
    Pause,
    /// Draw frames again.
    Resume,
}

/// Configuration (Management lane). It overtakes requests that are still waiting.
pub enum RenderManagement {
    /// Set how many threads may draw one frame together. At least one always does.
    SetThreadCount(usize),
    /// Query current configuration (sends response via channel).
    GetConfig { response_tx: Sender<RenderConfig> },
}

/// Current renderer configuration.
#[derive(Debug, Clone, Copy)]
pub struct RenderConfig {
    /// Threads that may draw one frame together. There are never more than there are cores.
    pub num_threads: usize,
    /// Whether rendering is paused.
    pub paused: bool,
}

/// Sends requests to a renderer. [`start`](super::start) returns it.
pub type RendererHandle<P, Meta = (), M = Vec<P>> =
    ActorHandle<RenderRequest<P, Meta, M>, RenderControl, RenderManagement>;

// Implement message traits for actor-scheduler integration
actor_scheduler::impl_control_message!(RenderControl);
