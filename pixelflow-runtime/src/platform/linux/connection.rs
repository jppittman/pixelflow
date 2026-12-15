//! The connection to the X server, shared by everything that needs it alive.

use crate::error::RuntimeError;
use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use x11::xlib;

/// One open Xlib display connection, closed when the last holder lets go.
///
/// Shared rather than owned by the window, because a frame's memory is attached to the X
/// server through this connection and must be detached through it too: a superseded frame can
/// be dropped after its window is gone, or on the renderer's thread
/// (`docs/runtime/2026-12-11-zero-copy-presentation.md` §3.10). So the window and every shared
/// segment hold an `Arc<Connection>`, and `XCloseDisplay` runs after the last of them.
pub struct Connection {
    display: NonNull<xlib::Display>,
}

// SAFETY: `open` calls `XInitThreads` before `XOpenDisplay`, so every Xlib call on this
// connection takes the display's own lock and may come from any thread. The one call that
// must not race another is `XCloseDisplay`, and it runs in `Drop`, when no holder is left.
unsafe impl Send for Connection {}
unsafe impl Sync for Connection {}

impl Connection {
    /// Open the default display (`$DISPLAY`), with Xlib made thread-safe first.
    pub fn open() -> Result<Arc<Self>, RuntimeError> {
        // SAFETY: plain Xlib calls; `XInitThreads` precedes any other in this process's use
        // of Xlib (it is idempotent if something called it already).
        unsafe {
            if xlib::XInitThreads() == 0 {
                return Err(RuntimeError::XInitThreadsFailed);
            }
            let display = NonNull::new(xlib::XOpenDisplay(ptr::null()))
                .ok_or(RuntimeError::XOpenDisplayFailed)?;
            Ok(Arc::new(Self { display }))
        }
    }

    /// The raw display, for Xlib calls. Valid for as long as `self` is.
    #[must_use]
    pub fn display(&self) -> *mut xlib::Display {
        self.display.as_ptr()
    }
}

impl fmt::Debug for Connection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Connection")
            .field("display", &self.display)
            .finish()
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // SAFETY: the last holder is gone, so nothing else can be using the display.
        unsafe {
            xlib::XCloseDisplay(self.display.as_ptr());
        }
    }
}
