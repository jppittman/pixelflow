//! # PTY I/O
//!
//! Two mailboxes on the shared run queue carry bytes between a shell and the
//! terminal, and one thread waits on descriptors for both:
//!
//! ```text
//!            AnsiBatch, ChildExited          bytes, Resize
//!   app ◀──────────────────────── reader       app ────────▶ writer
//!                                  ▲  │                       ▲  │
//!                            Ready │  │ arm             Ready │  │ arm
//!                                  │  ▼                       │  ▼
//!                                        poller
//! ```
//!
//! Neither mailbox waits. Each does a bounded piece of work and then says when
//! it wants its next turn: after everybody else's, or when the descriptor is
//! ready. The reader reads nothing while the app has no room for what it read
//! last, so the shell feels the app's backpressure through the kernel's buffer.

mod held_child;
mod mailbox;
mod poller;
pub mod pty;
pub mod reader;
pub mod writer;

pub use mailbox::{Ready, Running};

/// Represents dimensions for a resize command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resize {
    /// Number of columns in the terminal grid.
    pub cols: u16,
    /// Number of rows in the terminal grid.
    pub rows: u16,
}

#[cfg(test)]
mod pty_tests;

#[cfg(target_os = "linux")]
#[path = "spawn_linux.rs"]
mod spawn;
#[cfg(target_os = "macos")]
#[path = "spawn_macos.rs"]
mod spawn;

#[cfg(target_os = "linux")]
#[path = "epoll.rs"]
mod monitor;
#[cfg(target_os = "macos")]
#[path = "kqueue.rs"]
mod monitor;
