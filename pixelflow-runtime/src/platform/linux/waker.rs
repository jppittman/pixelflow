use actor_scheduler::WakeHandler;
use std::mem;
use std::sync::{Arc, Mutex};
use x11::xlib;

/// Inner state for X11Waker, populated once window exists.
struct WakerInner {
    display: *mut xlib::Display,
    window: xlib::Window,
    wake_atom: xlib::Atom,
}

// SAFETY: XInitThreads is called before any X11 operations, making xlib thread-safe.
// The display pointer and window ID can be safely shared across threads.
unsafe impl Send for WakerInner {}
unsafe impl Sync for WakerInner {}

/// Posts a ClientMessage to the window, which ends a blocking `XNextEvent`.
///
/// The waker starts empty and is initialized by `set_target()` once the X11 window is
/// created. Until then `wake()` does nothing, and the driver waits on its bell instead.
#[derive(Clone)]
pub struct X11Waker {
    inner: Arc<Mutex<Option<WakerInner>>>,
}

impl Default for X11Waker {
    fn default() -> Self {
        Self::new()
    }
}

impl X11Waker {
    /// Create a new uninitialized waker.
    ///
    /// Call `set_target()` once the X11 window is created.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(None)),
        }
    }

    /// Initialize the waker with the X11 display and window.
    ///
    /// Call this from `run()` after creating the window.
    ///
    /// # Safety
    /// The display pointer must be valid.
    pub unsafe fn set_target(&self, display: *mut xlib::Display, window: xlib::Window) {
        unsafe {
            let wake_atom = xlib::XInternAtom(display, c"PIXELFLOW_WAKE".as_ptr(), xlib::False);

            let mut guard = self.inner.lock().unwrap();
            *guard = Some(WakerInner {
                display,
                window,
                wake_atom,
            });
        }
    }

    /// Whether `other` is a handle to this same waker, so that a target set through one
    /// is the target the other wakes.
    #[cfg(test)]
    pub(crate) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Clear the waker target, making subsequent `wake()` calls no-ops.
    ///
    /// Call this before destroying the X11 window to prevent BadWindow errors.
    pub fn clear_target(&self) {
        let mut guard = self.inner.lock().unwrap();
        *guard = None;
    }
}

impl WakeHandler for X11Waker {
    fn wake(&self) {
        let guard = self.inner.lock().unwrap();
        let Some(inner) = guard.as_ref() else {
            return;
        };
        // SAFETY: the target is a live window on a live connection until `clear_target`,
        // which waits for this lock. The event outlives the call that copies it.
        unsafe {
            let mut event: xlib::XClientMessageEvent = mem::zeroed();
            event.type_ = xlib::ClientMessage;
            event.window = inner.window;
            event.message_type = inner.wake_atom;
            event.format = 32;

            xlib::XSendEvent(
                inner.display,
                inner.window,
                xlib::False,
                xlib::NoEventMask,
                &mut event as *mut _ as *mut xlib::XEvent,
            );
            xlib::XFlush(inner.display);
        }
    }
}
