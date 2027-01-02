//! What a platform supplies to the [driver](super::driver).

use super::messages::{DisplayControl, DisplayEvent, DisplayMgmt, Surface, Window};
use crate::pixel::PlatformFrame;
use actor_scheduler::{Bell, HandlerError, HandlerResult};
use std::time::{Duration, Instant};

/// A native display observation in the process monotonic time domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refresh {
    /// Time of the source refresh.
    pub timestamp: Instant,
    /// Expected display deadline.
    pub target_timestamp: Instant,
    /// Native period, independent of the application's frame limit.
    pub refresh_interval: Duration,
}

/// What a platform saw happen.
#[derive(Debug, Default)]
pub struct DriverOut {
    /// The latest refresh. Superseded opportunities are coalesced.
    pub refresh: Option<Refresh>,
    /// Input and window-lifecycle events, oldest first.
    pub events: Vec<DisplayEvent>,
    /// Shown frames the compositor has finished reading.
    pub released: Vec<Window>,
}

impl DriverOut {
    /// Queue an input or window-lifecycle event.
    pub fn event(&mut self, event: DisplayEvent) {
        self.events.push(event);
    }
}

/// Whether [`PlatformOps::pump`] may wait for the OS.
#[derive(Clone, Copy)]
pub enum Pump<'a> {
    /// Take what is there and return.
    Look,
    /// Nothing else to do. Wait for an event, or for this bell, which wakes the event loop. A
    /// platform with no event loop to wait in yet parks on the bell itself.
    Wait(&'a Bell),
}

/// Backend-specific operations for the display platform.
///
/// Implementors own their platform resources (the X11 window, the `NSApplication`) and nothing
/// else, in particular **not** a handle to the engine. What happened is *returned* via
/// [`DriverOut`], so an implementation can be driven and observed with no engine and no channels
/// in the loop. Only [`pump`](Self::pump) may wait.
///
/// The ops also make frame memory, because only the platform can make memory its compositor
/// reads without a copy (on X11, only through its display connection). They allocate when asked
/// and decide nothing about how many frames exist or who holds them; that is the
/// [`WindowKeeper`](super::window_keeper::WindowKeeper)'s.
pub trait PlatformOps: Send + 'static {
    /// Frames per window: one is shown while the others are drawn. At least one; with one, the
    /// renderer waits for every present. How many a platform needs depends on how long its
    /// compositor holds a shown frame, so it is the platform's to say, by measurement.
    const FRAMES: usize;

    /// Start observing display refreshes. The driver asks once; a test that drives the ops
    /// alone may leave them quiet.
    fn observe_refresh(&mut self) {}

    /// One frame for `surface`, at its `physical` size, not its `logical` one. Its
    /// pitch is whatever this platform's memory needs, at least the physical width.
    ///
    /// Called [`FRAMES`](Self::FRAMES) times per surface change, by the
    /// [`WindowKeeper`](super::window_keeper::WindowKeeper). There is no way to refuse: a
    /// platform that cannot allocate a frame for a window it just reported cannot show that
    /// window, and panics saying why.
    fn allocate(&mut self, surface: &Surface) -> PlatformFrame;

    /// Show a frame. Returns it if the compositor is finished with it already. Otherwise a later
    /// [`pump`](Self::pump) reports its release.
    ///
    /// # Errors
    ///
    /// Fails if the platform cannot show it.
    fn present(&mut self, window: Window) -> Result<Option<Window>, HandlerError>;

    /// Carry out a request that changes no set of windows.
    ///
    /// # Errors
    ///
    /// Fails if the platform refuses it.
    fn handle_control(&mut self, ctrl: DisplayControl, out: &mut DriverOut) -> HandlerResult;

    /// Open or close a window or an audio sink.
    ///
    /// # Errors
    ///
    /// Fails if the platform cannot, or if the message names something that is not open.
    fn handle_management(&mut self, mgmt: DisplayMgmt, out: &mut DriverOut) -> HandlerResult;

    /// Report everything the OS has for us.
    ///
    /// # Errors
    ///
    /// Fails if the connection to the OS did.
    fn pump(&mut self, pump: Pump<'_>, out: &mut DriverOut) -> HandlerResult;
}
