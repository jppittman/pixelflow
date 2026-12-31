// src/io/event_monitor_actor/reader.rs

//! PTY reader actor.
//!
//! Owns a clone of the PTY master FD and a fixed pool of read buffers. Its
//! **data lane is the buffer recycler**: the parser returns drained buffers as
//! `Data` messages.
//!
//! `handle_os()` is the bridge to the OS: it blocks in `epoll_wait`/`kevent` on
//! `{pty, waker}` and returns `Busy` so the scheduler polls the doorbell with
//! `try_recv` instead of blocking on it. Two cases return `Idle` and let the
//! scheduler block on the doorbell instead:
//!
//! - **Pool empty**: reading is impossible; only a recycled buffer (a doorbell
//!   event) can. Unread PTY output waits in the kernel buffer, which blocks the
//!   shell — that is the backpressure chain working.
//! - **EOF seen**: the PTY is deregistered; only `Shutdown` is left to handle.
//!
//! On EOF (or a fatal read error) the reader tells the app the child exited, so
//! the terminal can quit instead of sitting on a dead session. The parser and
//! the app both outlive it, so finding either gone means it crashed, and the
//! reader panics.

use super::{FilledBuf, ParserGone};
use crate::io::event::{Event, EventFlags, EventMonitor};
use crate::io::pty::NixPty;
use crate::io::waker::FdWaker;
use crate::messages::{AppMessage, TerminalData};
use actor_scheduler::mealy::PortTarget;
use actor_scheduler::{
    Actor, ActorHandle, ActorStatus, HandlerError, HandlerResult, Message, SystemStatus,
};
use log::*;
use std::io::Read;
use std::sync::Arc;

/// Size of each read buffer. One kernel PTY buffer's worth is plenty.
pub(super) const READ_BUFFER_SIZE: usize = 4096;

/// Number of buffers in circulation. Bounds both memory and the number of
/// unparsed batches in flight; the reader stops reading when all are out.
pub(super) const POOL_SIZE: usize = 8;

const TOKEN_PTY: u64 = 0;
const TOKEN_WAKER: u64 = 1;

/// Where the reader sends.
pub(super) struct ReaderPorts {
    /// Filled buffers. Never more than [`POOL_SIZE`] are out at once.
    pub(super) parser: ActorHandle<FilledBuf, !, !>,
    /// The child's exit, sent once.
    pub(super) app: Box<dyn PortTarget<AppMessage> + Send>,
}

pub(super) struct PtyReader {
    pty: NixPty,
    monitor: EventMonitor,
    waker: Arc<FdWaker>,
    ports: ReaderPorts,
    /// Buffers available for reading.
    /// Invariant: every buffer has `len() == READ_BUFFER_SIZE` — buffers are
    /// never resized, so no read ever pays a re-zeroing memset.
    pool: Vec<Vec<u8>>,
    events: Vec<Event>,
    eof: bool,
}

impl PtyReader {
    pub(super) fn new(
        pty: NixPty,
        waker: Arc<FdWaker>,
        ports: ReaderPorts,
    ) -> anyhow::Result<Self> {
        let monitor = EventMonitor::new()?;
        monitor.add(&pty, TOKEN_PTY, EventFlags::EPOLLIN)?;
        monitor.add(&*waker, TOKEN_WAKER, EventFlags::EPOLLIN)?;
        // Seed the pool. These are the only read buffers the pipeline ever
        // allocates; they ship at full length so reads never resize them.
        let pool = (0..POOL_SIZE)
            .map(|_| vec![0u8; READ_BUFFER_SIZE])
            .collect();
        Ok(Self {
            pty,
            monitor,
            waker,
            ports,
            pool,
            events: Vec::with_capacity(16),
            eof: false,
        })
    }

    fn mark_eof(&mut self) -> HandlerResult {
        self.eof = true;
        if let Err(e) = self.monitor.delete(&self.pty) {
            debug!("PTY reader: failed to deregister PTY fd: {}", e);
        }
        // This is the only message on this port, so its ring cannot be full.
        self.ports
            .app
            .try_deliver(Message::Data(TerminalData::ChildExited))
            .map_err(|_| HandlerError::new("the app is gone; nobody to tell of the child's exit"))
    }

    /// Read until the PTY would block or the pool runs dry, forwarding each
    /// batch to the parser.
    fn read_available(&mut self) -> HandlerResult {
        while let Some(mut buf) = self.pool.pop() {
            match self.pty.read(&mut buf) {
                Ok(0) => {
                    info!("PTY returned EOF, child exited");
                    return self.mark_eof();
                }
                Ok(len) => self
                    .ports
                    .parser
                    .send(Message::Data(FilledBuf { data: buf, len }))
                    .map_err(|e| HandlerError::new(format!("the PTY parser is gone: {e}")))?,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    self.pool.push(buf);
                    return Ok(());
                }
                Err(e) => {
                    error!("PTY read error: {}", e);
                    return self.mark_eof();
                }
            }
        }
        Ok(())
    }
}

impl Actor<Vec<u8>, ParserGone, !> for PtyReader {
    fn handle_data(&mut self, mut buf: Vec<u8>) -> HandlerResult {
        if self.eof {
            return Ok(()); // pool no longer needed; let recycled buffers drop
        }
        // Restore the pool invariant if a producer hands us a nonconforming
        // buffer; the cost lands here (once per recycle, normally a no-op)
        // instead of on every read.
        if buf.len() != READ_BUFFER_SIZE {
            buf.resize(READ_BUFFER_SIZE, 0);
        }
        self.pool.push(buf);
        Ok(())
    }

    fn handle_control(&mut self, ParserGone: ParserGone) -> HandlerResult {
        Err(HandlerError::new("the PTY parser is gone"))
    }

    fn handle_management(&mut self, msg: !) -> HandlerResult {
        msg
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        if self.eof || self.pool.is_empty() {
            return Ok(ActorStatus::Idle);
        }

        // Wakes that raced in while we were processing mean messages are
        // queued: hand back Busy so the scheduler drains them now instead of
        // blocking with their wake bytes already consumed.
        if !self.waker.arm() {
            return Ok(ActorStatus::Busy);
        }

        let poll = self.monitor.events(&mut self.events, -1);
        self.waker.disarm();
        poll.map_err(|e| HandlerError::new(format!("PTY reader poll failed: {e}")))?;

        let mut pty_ready = false;
        for event in &self.events {
            match event.token {
                TOKEN_WAKER => {} // already drained by disarm()
                TOKEN_PTY => pty_ready = true,
                other => debug!("PTY reader: unexpected poll token {}", other),
            }
        }

        if pty_ready {
            self.read_available()?;
        }

        // Busy: this actor's real doorbell is the event monitor, so the
        // scheduler must come back through handle_os() instead of blocking on
        // the channel doorbell.
        Ok(ActorStatus::Busy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::pty::PtyConfig;
    use std::os::fd::AsRawFd;

    #[test]
    fn a_failed_read_is_reported_to_the_app_as_the_childs_exit() {
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/cat",
            args: &[],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty");
        let fd = pty.as_raw_fd();
        let (parser, _to_parser) = actor_scheduler::ActorScheduler::new(1, POOL_SIZE);
        let (app, exits) = std::sync::mpsc::channel();
        let ports = ReaderPorts {
            parser,
            app: Box::new(app),
        };
        let waker = Arc::new(FdWaker::new().expect("waker"));
        let mut reader = PtyReader::new(pty, waker, ports).expect("reader");

        // Reading the write end of a pipe fails with EBADF, which is neither
        // the end of the output nor a reason to wait.
        let (_read, write) = nix::unistd::pipe().expect("pipe");
        // SAFETY: both descriptors are open, and `fd` keeps its one owner.
        assert_eq!(unsafe { libc::dup2(write.as_raw_fd(), fd) }, fd);

        reader.read_available().expect("the app was told");
        assert!(reader.eof);
        assert!(matches!(
            exits.try_recv(),
            Ok(Message::Data(TerminalData::ChildExited))
        ));
    }
}
