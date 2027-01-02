//! The PTY writer: carries keystrokes, pastes and resizes to the shell.

use super::Resize;
use super::mailbox::{Again, Ready, Resume, Running};
use super::poller::Interest;
use super::pty::NixPty;
use actor_scheduler::mealy::{Flush, Wiring};
use actor_scheduler::{
    ActorHandle, Handler, HandlerError, MailboxBuilder, RunQueue, SchedulerParams, Stateful,
};
use anyhow::Result;
use log::{debug, info};
use std::collections::VecDeque;
use std::io::{ErrorKind, Write};
use std::os::fd::AsFd;

/// How many writes the app can have waiting before the writer takes them.
const CAPACITY: usize = 1024;

/// How much one turn writes.
const WRITE_SIZE: usize = 4096;

/// The way to the writer: bytes for the shell on Data, and `Resize` on Control,
/// which is why a resize overtakes queued writes. `Ready` is for the writer's
/// own use.
pub type PtyWriterHandle = ActorHandle<Vec<u8>, Resize, Ready>;

/// Start writing to `pty`, which must be the handle that owns the child: the
/// child is hung up when the writer leaves.
///
/// # Errors
///
/// If the descriptor cannot be watched.
pub fn start(pty: NixPty) -> Result<(PtyWriterHandle, Running)> {
    let place = RunQueue::shared().place();
    let mut mailbox = MailboxBuilder::new(place, CAPACITY, SchedulerParams::DEFAULT);
    let handle = mailbox.add_producer();
    let (resume, gone) = Resume::new(&mut mailbox, pty.as_fd(), Interest::Writable)?;
    let writer = Writer {
        pty,
        pending: VecDeque::new(),
    };
    let seat = mailbox.start(Stateful::new(PtyWriter, writer), WriterWiring(resume));
    Ok((handle, Running::new(seat, gone)))
}

struct PtyWriter;

struct Writer {
    pty: NixPty,
    /// What the shell has been sent and has not taken. While there is any, a
    /// [`Ready`] is on its way.
    ///
    /// It has no bound. The shell may not read until its own output is taken,
    /// and the app that takes it must never wait here.
    pending: VecDeque<u8>,
}

impl Writer {
    /// Offer the kernel some of what is pending.
    ///
    /// Bytes for a child that has hung up have nowhere to go and are dropped.
    /// The reader sees the same hangup and reports the exit to the app. Any
    /// other failure is an error, because a terminal that is deaf to its
    /// keyboard should stop.
    fn write(mut self) -> Result<(Self, Option<Again>), HandlerError> {
        let (front, _) = self.pending.as_slices();
        match self.pty.write(&front[..front.len().min(WRITE_SIZE)]) {
            Ok(taken) => drop(self.pending.drain(..taken)),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                return Ok((self, Some(Again::WhenReady)));
            }
            Err(e) if e.raw_os_error() == Some(libc::EIO) => {
                info!("PTY child hung up; nobody to read {}B", self.pending.len());
                self.pending.clear();
            }
            Err(e) => {
                return Err(HandlerError::new(format!(
                    "PTY write failed with {} bytes queued: {e}",
                    self.pending.len()
                )));
            }
        }
        if self.pending.is_empty() {
            // One huge paste should not be paid for until the shell exits.
            self.pending.shrink_to(WRITE_SIZE);
            return Ok((self, None));
        }
        Ok((self, Some(Again::Next)))
    }
}

/// A resize whose `SIGWINCH` found no process: the child has exited and been
/// reaped. Any other resize failure is the terminal's own.
fn child_gone(error: &anyhow::Error) -> bool {
    error.root_cause().downcast_ref::<nix::Error>() == Some(&nix::Error::ESRCH)
}

impl Handler<(Writer, Vec<u8>), (Writer, Resize), (Writer, Ready)> for PtyWriter {
    type Out = (Writer, Option<Again>);

    fn handle_data(
        &self,
        (mut writer, bytes): (Writer, Vec<u8>),
    ) -> Result<Self::Out, HandlerError> {
        let ready_is_coming = !writer.pending.is_empty();
        writer.pending.extend(bytes);
        if ready_is_coming {
            return Ok((writer, None));
        }
        writer.write()
    }

    fn handle_control(
        &self,
        (writer, resize): (Writer, Resize),
    ) -> Result<Self::Out, HandlerError> {
        match writer.pty.resize(resize.cols, resize.rows) {
            Ok(()) => debug!("PTY took {resize:?}"),
            Err(e) if child_gone(&e) => info!("PTY child has exited; nobody to tell of {resize:?}"),
            Err(e) => {
                return Err(HandlerError::new(format!("PTY refused {resize:?}: {e:#}")));
            }
        }
        Ok((writer, None))
    }

    fn handle_management(
        &self,
        (writer, Ready): (Writer, Ready),
    ) -> Result<Self::Out, HandlerError> {
        writer.write()
    }
}

struct WriterWiring(Resume<Vec<u8>, Resize>);

impl Wiring for WriterWiring {
    type Out = Option<Again>;

    fn flush(&mut self, out: &mut Option<Again>) -> Flush {
        self.0.flush(out)
    }
}

// What a live child receives is tested with the reader. Here the descriptor
// fails, which no live child can bring about.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::pty::PtyConfig;
    use std::time::{Duration, Instant};

    const SIZE: Resize = Resize {
        cols: 100,
        rows: 40,
    };

    fn writer_on(pty: NixPty) -> Writer {
        Writer {
            pty,
            pending: VecDeque::new(),
        }
    }

    /// A writer bound to the read end of a pipe: every write fails with
    /// `EBADF` and every resize with `ENOTTY`, and neither is a hangup.
    fn writer_on_an_unwritable_fd() -> Writer {
        let (read_end, _write_end) = nix::unistd::pipe().expect("pipe");
        writer_on(NixPty::from_master(read_end).expect("master"))
    }

    #[test]
    fn a_child_that_has_exited_can_be_sent_anything() {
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

        let typed = |writer| PtyWriter.handle_data((writer, b"typed-after-exit".to_vec()));
        let (writer, again) = typed(writer_on(pty)).expect("a write");
        assert_eq!(again, None);
        let (writer, again) = PtyWriter.handle_control((writer, SIZE)).expect("a resize");
        assert_eq!(again, None);
        let (writer, again) = typed(writer).expect("another write");
        assert_eq!(again, None);
        assert!(writer.pending.is_empty(), "nothing waits for a dead child");
    }

    #[test]
    fn input_left_unread_by_a_child_that_hung_up_is_dropped() {
        // It lives on without a terminal, as a daemon does.
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/sh",
            args: &[
                "-c",
                "stty raw; sleep 0.2; exec 0<&- 1>&- 2>&-; exec sleep 60",
            ],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty");
        let paste = vec![b'x'; 1 << 20];
        let (mut writer, mut again) = PtyWriter
            .handle_data((writer_on(pty), paste))
            .expect("a write");
        let deadline = Instant::now() + Duration::from_secs(10);
        while again.is_some() {
            assert!(Instant::now() < deadline, "waiting for nobody to read");
            std::thread::sleep(Duration::from_millis(1));
            (writer, again) = writer.write().expect("another write");
        }
        assert!(writer.pending.is_empty());
    }

    #[test]
    fn a_write_that_fails_for_another_reason_than_a_hangup_fails_the_writer() {
        let writer = writer_on_an_unwritable_fd();
        let Err(error) = PtyWriter.handle_data((writer, b"keystroke".to_vec())) else {
            panic!("a failed write must not be answered with Ok");
        };
        assert!(error.to_string().contains("PTY write failed"), "{error}");
    }

    #[test]
    fn a_resize_that_fails_for_another_reason_than_an_exit_fails_the_writer() {
        let writer = writer_on_an_unwritable_fd();
        let Err(error) = PtyWriter.handle_control((writer, SIZE)) else {
            panic!("a failed resize must not be answered with Ok");
        };
        assert!(error.to_string().contains("PTY refused"), "{error}");
    }

    #[test]
    fn bytes_that_arrive_while_a_turn_is_promised_ask_for_no_second_one() {
        let (_read, write) = nix::unistd::pipe().expect("pipe");
        let writer = writer_on(NixPty::from_master(write).expect("master"));
        let (writer, again) = PtyWriter
            .handle_data((writer, vec![b'x'; 3 * WRITE_SIZE]))
            .expect("write");
        assert_eq!(writer.pending.len(), 2 * WRITE_SIZE, "one turn is bounded");
        assert_eq!(again, Some(Again::Next));
        let (_, again) = PtyWriter
            .handle_data((writer, b"more".to_vec()))
            .expect("write");
        assert_eq!(again, None);
    }
}
