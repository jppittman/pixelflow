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

use super::WriterControl;
use crate::io::Resize;
use crate::io::event::{Event, EventFlags, EventMonitor};
use crate::io::pty::{NixPty, PtyChannel};
use crate::io::waker::FdWaker;
use actor_scheduler::{Actor, ActorStatus, HandlerError, HandlerResult, SystemStatus};
use log::*;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::Arc;

const TOKEN_PTY: u64 = 0;
const TOKEN_WAKER: u64 = 1;

pub(super) struct PtyWriter {
    pty: NixPty,
    monitor: EventMonitor,
    waker: Arc<FdWaker>,
    events: Vec<Event>,
    /// Bytes accepted but not yet written.
    pending: VecDeque<Vec<u8>>,
    /// Offset of the first unwritten byte in `pending.front()`.
    cursor: usize,
    /// Set on unrecoverable write errors (child gone); further writes drop.
    broken: bool,
}

impl PtyWriter {
    pub(super) fn new(pty: NixPty, waker: Arc<FdWaker>) -> anyhow::Result<Self> {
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
            pending: VecDeque::new(),
            cursor: 0,
            broken: false,
        })
    }

    /// Write queued bytes until done or the kernel buffer is full.
    fn flush_pending(&mut self) {
        while let Some(front) = self.pending.front() {
            match self.pty.write(&front[self.cursor..]) {
                Ok(n) => {
                    self.cursor += n;
                    if self.cursor == front.len() {
                        self.pending.pop_front();
                        self.cursor = 0;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return,
                Err(e) => {
                    error!(
                        "PTY write error, dropping {} queued buffers: {}",
                        self.pending.len(),
                        e
                    );
                    self.pending.clear();
                    self.cursor = 0;
                    self.broken = true;
                    return;
                }
            }
        }
    }

    fn apply_resize(&mut self, resize: Resize) {
        // Resize failures are non-fatal (child may have exited).
        if let Err(e) = self.pty.resize(resize.cols, resize.rows) {
            warn!(
                "Failed to resize PTY to {}x{}: {}",
                resize.cols, resize.rows, e
            );
        } else {
            debug!("PTY resized to {}x{}", resize.cols, resize.rows);
        }
    }
}

impl Actor<Vec<u8>, WriterControl, !> for PtyWriter {
    fn handle_data(&mut self, bytes: Vec<u8>) -> HandlerResult {
        if self.broken || bytes.is_empty() {
            return Ok(());
        }
        self.pending.push_back(bytes);
        // Common case (queue was empty, PTY writable): flushes inline and
        // handle_os() never needs to poll.
        self.flush_pending();
        Ok(())
    }

    fn handle_control(&mut self, msg: WriterControl) -> HandlerResult {
        let WriterControl::Resize(resize) = msg;
        self.apply_resize(resize);
        Ok(())
    }

    fn handle_management(&mut self, msg: !) -> HandlerResult {
        msg
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        if self.broken || self.pending.is_empty() {
            // Message-driven: let the scheduler block on the doorbell. With
            // the waker unarmed, sends to this actor cost no wake syscall —
            // this is the common state (keystrokes flush inline).
            return Ok(ActorStatus::Idle);
        }

        // Kernel buffer was full; wait until it drains or a message arrives.
        if !self.waker.arm() {
            return Ok(ActorStatus::Busy); // raced-in messages: drain first
        }

        let poll = self.monitor.events(&mut self.events, -1);
        self.waker.disarm();
        poll.map_err(|e| HandlerError::new(format!("PTY writer poll failed: {e}")))?;

        let mut pty_writable = false;
        for event in &self.events {
            match event.token {
                TOKEN_WAKER => {} // already drained by disarm()
                TOKEN_PTY => pty_writable = true,
                other => debug!("PTY writer: unexpected poll token {}", other),
            }
        }

        if pty_writable {
            self.flush_pending();
        }

        Ok(ActorStatus::Busy)
    }
}
