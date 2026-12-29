use super::messages::{DisplayControl, DisplayData, DisplayMgmt};
use super::platform::Platform;
use actor_scheduler::{Actor, ActorStatus, HandlerError, HandlerResult, SystemStatus};

/// The Driver Actor - wraps a Platform implementation as an Actor.
///
/// The troupe! macro owns the scheduler. This actor just delegates to the Platform.
/// Marked [main] in the troupe - runs on the calling thread (GUI/main thread).
pub struct DriverActor<P: Platform> {
    platform: P,
}

impl<P: Platform> DriverActor<P> {
    /// Create a new DriverActor wrapping the given platform.
    pub fn new(platform: P) -> Self {
        Self { platform }
    }
}

impl<P: Platform> Actor<DisplayData, DisplayControl, DisplayMgmt> for DriverActor<P> {
    fn handle_data(&mut self, data: DisplayData) -> HandlerResult {
        self.platform.handle_data(data)
    }

    fn handle_control(&mut self, ctrl: DisplayControl) -> HandlerResult {
        self.platform.handle_control(ctrl)
    }

    fn handle_management(&mut self, mgmt: DisplayMgmt) -> HandlerResult {
        self.platform.handle_management(mgmt)
    }

    fn handle_os(&mut self, status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        // Delegate to platform's handle_os - this is where OS event loop integration happens
        self.platform.handle_os(status)
    }
}
