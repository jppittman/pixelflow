//! Browser event loop adapter. Pair one Wasm instance with one MessageChannel
//! using `callback.js`. The instance owns the receiving actor and its scheduler.
#![cfg(target_arch = "wasm32")]

use actor_scheduler::{Actor, ActorScheduler, WakeHandler};
use std::sync::atomic::{AtomicBool, Ordering};

#[link(wasm_import_module = "scheduler")]
unsafe extern "C" {
    // No pointers cross the boundary. The host only queues a future task.
    safe fn request_callback(destination: u32);
}

/// The receiving event loop's address, preserved when a sender runs in
/// another worker. JavaScript owns the ports in each execution context.
pub struct WebWaker {
    destination: u32,
    pending: AtomicBool,
}

impl WakeHandler for WebWaker {
    fn wake(&self) {
        if !self.pending.swap(true, Ordering::AcqRel) {
            request_callback(self.destination);
        }
    }
}

impl WebWaker {
    /// Construct one shared notification token per receiving scheduler.
    #[must_use]
    pub const fn new(destination: u32) -> Self {
        Self {
            destination,
            pending: AtomicBool::new(false),
        }
    }

    /// Consume this scheduler's notification before draining its mailboxes.
    /// Return false when the browser should release the callback.
    ///
    /// # Panics
    /// Panics on handler failure or if the scheduler has no wake handler.
    #[must_use]
    pub fn dispatch<D, C, M>(
        &self,
        scheduler: &mut ActorScheduler<D, C, M>,
        actor: &mut impl Actor<D, C, M>,
    ) -> bool {
        // A producer either published before this exchange and the drain sees
        // its work, or it observes a free token and queues another callback.
        self.pending.swap(false, Ordering::AcqRel);
        scheduler.dispatch(actor).is_continue()
    }
}

#[cfg(target_os = "wasi")]
mod host;
#[cfg(target_os = "wasi")]
pub use host::WebWorkers;
