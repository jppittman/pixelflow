use actor_scheduler::ActorHandle;

pub use crate::api::public::WindowId;

use crate::display::messages::{DisplayEvent, Window};

// Engine data message (high throughput, frame timing)
pub enum EngineData {
    FromDriver(DisplayEvent),
    FromApp(crate::api::public::AppData),
    VSync {
        /// Drawable sampled at this tick.
        target: crate::display::messages::FrameTarget,
        timestamp: std::time::Instant,
        target_timestamp: std::time::Instant,
        refresh_interval: std::time::Duration,
    },
    /// The driver granted the window buffer in answer to a `DisplayMgmt::RequestWindow`.
    ///
    /// The driver is the buffer's resting owner, so `Present` *is* the return and there is
    /// nothing to acknowledge.
    WindowGranted(Window),
}

impl std::fmt::Debug for EngineData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FromDriver(event) => f.debug_tuple("FromDriver").field(event).finish(),
            Self::FromApp(data) => f.debug_tuple("FromApp").field(data).finish(),
            Self::VSync {
                target,
                timestamp,
                target_timestamp,
                refresh_interval,
            } => f
                .debug_struct("VSync")
                .field("target", target)
                .field("timestamp", timestamp)
                .field("target_timestamp", target_timestamp)
                .field("refresh_interval", refresh_interval)
                .finish(),
            Self::WindowGranted(window) => f.debug_tuple("WindowGranted").field(window).finish(),
        }
    }
}

/// Engine control message (low frequency, configuration/lifecycle)
#[derive(Debug, Default)]
pub enum EngineControl {
    /// Ask for at most this many frames a second.
    UpdateRefreshRate(f64),
    /// End the run.
    #[default]
    Quit,
}

pub type EngineActorHandle =
    ActorHandle<EngineData, EngineControl, crate::api::public::AppManagement>;
