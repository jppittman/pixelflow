// src/io/event_monitor_actor/writer.rs

//! PTY writer actor.
//!
//! Owns the primary PTY FD (RAII: dropping it hangs up the child). Bytes for
//! the shell arrive on the data lane; `Resize` arrives on the control lane and
//! therefore preempts any queued bulk writes — the scheduler drains Control
//! before Data by construction.
//!
//! Writes are nonblocking. If the kernel PTY buffer fills (a stopped shell mid
//! large paste), the unwritten tail is queued in `pending` and `handle_os()` waits
//! for `EPOLLOUT` — with the waker registered alongside, so Resize and
//! Shutdown still get through while the queue drains.
//!
//! # Pre-bind buffering
//!
//! The app holds the writer handle before the troupe's `Bind` lands, and a
//! `Resize` (Control) actually outranks `Bind` (Management) in a scheduler
//! wake. So the writer accepts Data and Control while unbound: writes queue in
//! `pending`, and a resize is coalesced into `pending_resize` and applied when
//! `Bind` arrives. (The PTY is already sized at spawn, so a pre-bind resize is
//! only ever a refinement.)

use super::{Directory, WriterControl, WriterManagement};
use crate::io::Resize;
use crate::io::event::{Event, EventFlags, EventMonitor};
use crate::io::pty::{NixPty, PtyChannel};
use crate::io::waker::FdWaker;
use actor_scheduler::{
    Actor, ActorStatus, ActorTypes, HandlerError, HandlerResult, SystemStatus, TroupeActor,
};
use log::*;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::Arc;

const TOKEN_PTY: u64 = 0;
const TOKEN_WAKER: u64 = 1;

pub(super) struct PtyWriter {
    /// PTY + monitor + waker, present once `Bind` has been handled.
    bound: Option<BoundWriter>,
    /// Bytes accepted but not yet written. Accumulates even while unbound.
    pending: VecDeque<Vec<u8>>,
    /// Offset of the first unwritten byte in `pending.front()`.
    cursor: usize,
    /// Latest resize requested while unbound, applied at `Bind`.
    pending_resize: Option<Resize>,
}

struct BoundWriter {
    pty: NixPty,
    monitor: EventMonitor,
    waker: Arc<FdWaker>,
    events: Vec<Event>,
}

impl BoundWriter {
    fn bind(pty: NixPty, waker: Arc<FdWaker>) -> anyhow::Result<Self> {
        let monitor = EventMonitor::new()?;
        // Registered permanently; handle_os() only polls while `pending` is
        // non-empty, so level-triggered "always writable" costs nothing.
        monitor.add(&pty, TOKEN_PTY, EventFlags::EPOLLOUT)?;
        monitor.add(&*waker, TOKEN_WAKER, EventFlags::EPOLLIN)?;
        Ok(Self {
            pty,
            monitor,
            waker,
            events: Vec::with_capacity(16),
        })
    }
}

/// A write to a PTY whose child side has closed fails with `EIO`.
fn child_hung_up(error: &std::io::Error) -> bool {
    error.raw_os_error() == Some(nix::libc::EIO)
}

/// A resize whose `SIGWINCH` found no process: the child has exited and been
/// reaped. Any other resize failure is the terminal's own.
fn child_gone(error: &anyhow::Error) -> bool {
    error.root_cause().downcast_ref::<nix::Error>() == Some(&nix::Error::ESRCH)
}

impl PtyWriter {
    /// Write queued bytes until done or the kernel buffer is full. No-op while
    /// unbound (bytes stay queued for the post-`Bind` flush).
    ///
    /// Bytes for a child that has hung up have nowhere to go and are dropped;
    /// the reader sees the same hangup and reports the exit to the app. Every
    /// other write failure is this actor's failure and is returned, so the
    /// scheduler stops the terminal instead of leaving it deaf to its keyboard.
    fn flush_pending(&mut self) -> HandlerResult {
        let Some(bound) = self.bound.as_mut() else {
            return Ok(());
        };
        while let Some(front) = self.pending.front() {
            match bound.pty.write(&front[self.cursor..]) {
                Ok(n) => {
                    self.cursor += n;
                    if self.cursor == front.len() {
                        self.pending.pop_front();
                        self.cursor = 0;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) if child_hung_up(&e) => {
                    info!(
                        "PTY child hung up; {} queued buffers have no reader",
                        self.pending.len()
                    );
                    self.pending.clear();
                    self.cursor = 0;
                    return Ok(());
                }
                Err(e) => {
                    return Err(HandlerError::new(format!(
                        "PTY write failed with {} buffers queued: {e}",
                        self.pending.len()
                    )));
                }
            }
        }
        Ok(())
    }

    fn apply_resize(&mut self, resize: Resize) -> HandlerResult {
        let Some(bound) = self.bound.as_ref() else {
            // Not bound yet: remember the latest requested size.
            self.pending_resize = Some(resize);
            return Ok(());
        };
        match bound.pty.resize(resize.cols, resize.rows) {
            Ok(()) => debug!("PTY resized to {}x{}", resize.cols, resize.rows),
            Err(e) if child_gone(&e) => info!(
                "PTY child has exited; nobody to tell about {}x{}",
                resize.cols, resize.rows
            ),
            Err(e) => {
                return Err(HandlerError::new(format!(
                    "Failed to resize PTY to {}x{}: {e:#}",
                    resize.cols, resize.rows
                )));
            }
        }
        Ok(())
    }
}

impl ActorTypes for PtyWriter {
    type Data = Vec<u8>;
    type Control = WriterControl;
    type Management = WriterManagement;
}

impl TroupeActor<Directory> for PtyWriter {
    fn new(_dir: Directory) -> Self {
        Self {
            bound: None,
            pending: VecDeque::new(),
            cursor: 0,
            pending_resize: None,
        }
    }
}

impl Actor<Vec<u8>, WriterControl, WriterManagement> for PtyWriter {
    fn handle_data(&mut self, bytes: Vec<u8>) -> HandlerResult {
        if bytes.is_empty() {
            return Ok(());
        }
        self.pending.push_back(bytes);
        // Common case (bound, queue was empty, PTY writable): flushes inline
        // and handle_os() never needs to poll. Unbound: stays queued.
        self.flush_pending()
    }

    fn handle_control(&mut self, msg: WriterControl) -> HandlerResult {
        let WriterControl::Resize(resize) = msg;
        self.apply_resize(resize)
    }

    fn handle_management(&mut self, msg: WriterManagement) -> HandlerResult {
        let WriterManagement::Bind { pty, waker } = msg;
        match BoundWriter::bind(pty, waker) {
            Ok(bound) => self.bound = Some(bound),
            Err(e) => {
                return Err(HandlerError::new(format!("PTY writer bind failed: {e}")));
            }
        }
        // Apply anything queued before the bind.
        if let Some(resize) = self.pending_resize.take() {
            self.apply_resize(resize)?;
        }
        self.flush_pending()
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        if self.pending.is_empty() {
            // Message-driven: let the scheduler block on the doorbell. With
            // the waker unarmed, sends to this actor cost no wake syscall —
            // this is the common state (keystrokes flush inline).
            return Ok(ActorStatus::Idle);
        }
        let Some(bound) = self.bound.as_mut() else {
            return Ok(ActorStatus::Idle); // unbound: nothing to poll on yet
        };

        // Kernel buffer was full; wait until it drains or a message arrives.
        if !bound.waker.arm() {
            return Ok(ActorStatus::Busy); // raced-in messages: drain first
        }

        let poll = bound.monitor.events(&mut bound.events, -1);
        bound.waker.disarm();
        poll.map_err(|e| HandlerError::new(format!("PTY writer poll failed: {e}")))?;

        let mut pty_writable = false;
        for event in &bound.events {
            match event.token {
                TOKEN_WAKER => {} // already drained by disarm()
                TOKEN_PTY => pty_writable = true,
                other => debug!("PTY writer: unexpected poll token {}", other),
            }
        }

        if pty_writable {
            self.flush_pending()?;
        }

        Ok(ActorStatus::Busy)
    }
}

// Coverage for pre-bind write queueing, pre-bind resize coalescing, and
// bound writes/resizes lives in `event_monitor_actor::tests`, exercised
// through the real actor message-passing surface (`PtyTroupe`/`writer_handle`).
// A failing descriptor cannot be had through that surface, and the troupe does
// not say when its writer has handled a message, so failures are injected here.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::pty::PtyConfig;
    use actor_scheduler::{ActorScheduler, Message};

    fn writer_on(pty: NixPty) -> PtyWriter {
        let waker = Arc::new(FdWaker::new().expect("waker"));
        PtyWriter {
            bound: Some(BoundWriter::bind(pty, waker).expect("bind")),
            pending: VecDeque::new(),
            cursor: 0,
            pending_resize: None,
        }
    }

    /// A writer bound to the read end of a pipe: every write fails with
    /// `EBADF` and every resize with `ENOTTY`, and neither is a hangup.
    fn writer_on_an_unwritable_fd() -> PtyWriter {
        let (read_end, _write_end) = nix::unistd::pipe().expect("pipe");
        writer_on(NixPty::from_master(read_end).expect("master"))
    }

    /// A hangup is the one write failure that is not the writer's own. The
    /// scheduler panics on a handler error, so the writer has to answer `Ok`
    /// to everything a dead child is sent.
    #[test]
    fn it_should_survive_writes_and_resizes_sent_to_a_child_that_has_exited() {
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/sh",
            args: &["-c", "exit 0"],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty");
        // Reaping it here is what makes the exit certain: the child's side of
        // the PTY is closed, and `SIGWINCH` has no process to go to.
        nix::sys::wait::waitpid(pty.child_pid(), None).expect("reap the child");

        let mut writer = writer_on(pty);
        let (tx, mut scheduler) = ActorScheduler::new(8, 8);
        for message in [
            Message::Data(b"typed-after-exit".to_vec()),
            Message::Control(WriterControl::Resize(Resize {
                cols: 100,
                rows: 40,
            })),
            Message::Data(b"and-again".to_vec()),
        ] {
            tx.send(message).expect("the writer is still running");
            assert!(
                !scheduler.poll_once(&mut writer),
                "the writer outlives the hangup"
            );
            assert!(writer.pending.is_empty(), "nothing waits for a dead child");
        }
    }

    #[test]
    fn it_should_fail_the_handler_when_a_write_fails_for_a_reason_other_than_hangup() {
        let mut writer = writer_on_an_unwritable_fd();

        let error = writer
            .handle_data(b"keystroke".to_vec())
            .expect_err("a failed write must not be answered with Ok");
        assert!(
            error.to_string().contains("PTY write failed"),
            "unexpected error: {error}"
        );
        // Nothing latched: the next write is attempted and fails again.
        assert!(writer.handle_data(b"again".to_vec()).is_err());
    }

    #[test]
    fn it_should_fail_the_handler_when_a_resize_fails_for_a_reason_other_than_child_exit() {
        let mut writer = writer_on_an_unwritable_fd();

        let error = writer
            .handle_control(WriterControl::Resize(Resize { cols: 80, rows: 24 }))
            .expect_err("a failed resize must not be answered with Ok");
        assert!(
            error.to_string().contains("Failed to resize PTY"),
            "unexpected error: {error}"
        );
    }
}
