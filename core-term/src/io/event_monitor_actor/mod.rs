// src/io/event_monitor_actor/mod.rs

//! # PTY actors
//!
//! Three actors carry bytes between the PTY and the app:
//!
//! ```text
//!                    recycled buffers (Data lane)
//!            ┌──────────────────────────────────────┐
//!            ▼                                      │
//!      ┌───────────┐   FilledBuf (Data)    ┌────────┴───┐   AnsiBatch
//!      │ PtyReader │──────────────────────▶│ PtyParser  │───────────────▶ app
//!      │ thread    │                       │ mailbox    │
//!      │ epoll/kq  │                       └────────────┘
//!      │           │── ChildExited ──────────────────────────────────▶ app
//!      └───────────┘
//!
//!      ┌───────────┐   Data: bytes for the shell
//!      │ PtyWriter │◀─────────────────────  app
//!      │ thread    │   Control: Resize      (resize preempts queued writes)
//!      └───────────┘
//! ```
//!
//! **Blocking.** The reader and writer have a thread each, because they block
//! in `epoll_wait`/`kevent` on `{pty, waker}` inside `handle_os()`. Their
//! [`FdWaker`]s let a send interrupt that poll. The parser blocks on nothing,
//! so it is a mailbox on [`RunQueue::shared`].
//!
//! **Backpressure.** The reader has a fixed pool of buffers and stops reading
//! when all are with the parser. Both rings between the two hold the whole
//! pool, so neither can fill.
//!
//! **Lifecycle.** [`PtyTroupe::writer_handle`] mints the app's handle to the
//! writer, and [`PtyTroupe::spawn`] starts all three, once the app exists to
//! receive from them. What the app sent the writer before then waits in its
//! lanes. Dropping the returned [`PtyTroupeHandle`] stops both threads, joins
//! them, and then evicts the parser.

mod parser;
mod reader;
mod writer;

use crate::ansi::AnsiProcessor;
use crate::io::Resize;
use crate::io::pty::NixPty;
use crate::io::waker::FdWaker;
use crate::messages::AppMessage;
use actor_scheduler::mealy::PortTarget;
use actor_scheduler::{
    Actor, ActorBuilder, ActorHandle, ActorScheduler, MailboxBuilder, Message, RunQueue,
    SchedulerParams, Seat, Stateful,
};
use anyhow::{Context, Result};
use log::*;
use parser::{ParserWiring, PtyParser};
use reader::{POOL_SIZE, PtyReader, ReaderPorts};
use std::sync::Arc;
use std::thread::JoinHandle;
use writer::PtyWriter;

/// How many writes the app can have waiting before the writer takes them.
const WRITER_CAPACITY: usize = 1024;

/// A read result flowing reader → parser: `data[..len]` holds PTY output.
///
/// The buffer itself always keeps `len() == READ_BUFFER_SIZE`; carrying the
/// valid length out-of-band means buffers are never resized as they circulate,
/// so a read never pays a re-zeroing memset and a recycle is a pure move.
#[derive(Debug)]
pub(crate) struct FilledBuf {
    pub(crate) data: Vec<u8>,
    pub(crate) len: usize,
}

impl FilledBuf {
    /// The valid portion of the buffer.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

/// Control messages for the PTY writer. Drained before queued Data (writes),
/// which is exactly the priority a resize wants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriterControl {
    /// Set the PTY window size (`TIOCSWINSZ` + `SIGWINCH`).
    Resize(Resize),
}

/// Tells the reader that the parser's mailbox has left the queue.
#[derive(Debug)]
pub(crate) struct ParserGone;

/// A way to the reader: `Data` = drained buffers.
type ReaderHandle = ActorHandle<Vec<u8>, ParserGone, !>;

/// The app's handle to the PTY writer: `Data` = bytes for the shell,
/// `Control` = resize.
pub type PtyWriterHandle = ActorHandle<Vec<u8>, WriterControl, !>;

/// A PTY and the way to its writer, before anything runs.
///
/// Two-phase because the app is built with a handle to the writer, and the
/// parser and reader are built with handles to the app.
pub struct PtyTroupe {
    pty: NixPty,
    writer: ActorBuilder<Vec<u8>, WriterControl, !>,
    writer_waker: Arc<FdWaker>,
}

impl PtyTroupe {
    /// Prepare the pipeline around a freshly spawned PTY.
    ///
    /// `pty` is the primary master handle; the writer actor takes ownership of
    /// it (RAII: closing it hangs up the child).
    pub fn new(pty: NixPty) -> Result<Self> {
        let writer_waker = Arc::new(FdWaker::new().context("Failed to create writer waker")?);
        Ok(Self {
            pty,
            writer: ActorBuilder::new(WRITER_CAPACITY, Some(writer_waker.clone())),
            writer_waker,
        })
    }

    /// Mint a handle to the PTY writer for the app.
    pub fn writer_handle(&mut self) -> PtyWriterHandle {
        self.writer.add_producer()
    }

    /// Start the reader, the parser and the writer.
    ///
    /// * `parser_sink` - the parser's route to the app (parsed output)
    /// * `reader_sink` - the reader's route to the app (`ChildExited`)
    ///
    /// Both must outlive the returned handle. A sink that closes earlier is a
    /// crashed app, and panics whoever finds out.
    pub fn spawn(
        mut self,
        parser_sink: impl PortTarget<AppMessage> + Send + 'static,
        reader_sink: impl PortTarget<AppMessage> + Send + 'static,
    ) -> Result<PtyTroupeHandle> {
        let pty_read = self
            .pty
            .try_clone()
            .context("Failed to clone PTY for reader")?;
        let reader_waker = Arc::new(FdWaker::new().context("Failed to create reader waker")?);
        let mut to_reader = ActorBuilder::new(POOL_SIZE, Some(reader_waker.clone()));
        let mut to_parser = MailboxBuilder::new(
            RunQueue::shared().place(),
            POOL_SIZE,
            SchedulerParams::DEFAULT,
        );

        let reader = PtyReader::new(
            pty_read,
            reader_waker,
            ReaderPorts {
                parser: to_parser.add_producer(),
                app: Box::new(reader_sink),
            },
        )
        .context("Failed to set up the PTY reader")?;
        let writer = PtyWriter::new(self.pty, self.writer_waker)
            .context("Failed to set up the PTY writer")?;
        let parser = to_parser.start(
            Stateful::new(PtyParser, AnsiProcessor::new()),
            ParserWiring {
                reader: to_reader.add_producer(),
                app: parser_sink,
            },
        );

        let writer_handle = self.writer.add_producer();
        let reader_handle = to_reader.add_producer();
        let threads = vec![
            run("pty-writer", self.writer.build(), writer)?,
            run("pty-reader", to_reader.build(), reader)?,
        ];
        // The reader has no message to wait for, only the PTY. A scheduler
        // looks at its doorbell before it first calls `handle_os`.
        reader_handle.waker().wake();

        info!("PTY actors started: reader, parser, writer");
        Ok(PtyTroupeHandle {
            writer: writer_handle,
            reader: reader_handle,
            threads,
            _parser: parser,
        })
    }
}

/// Run an actor that blocks in the OS on a thread of its own.
fn run<D, C, M>(
    name: &str,
    mut scheduler: ActorScheduler<D, C, M>,
    mut actor: impl Actor<D, C, M> + Send + 'static,
) -> Result<JoinHandle<()>>
where
    D: Send + 'static,
    C: Send + 'static,
    M: Send + 'static,
{
    std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || scheduler.run(&mut actor))
        .with_context(|| format!("Failed to spawn the {name} thread"))
}

/// Running PTY actors. Dropping it shuts them down and joins the two threads.
pub struct PtyTroupeHandle {
    writer: PtyWriterHandle,
    reader: ReaderHandle,
    threads: Vec<JoinHandle<()>>,
    /// Dropped after the threads are joined, so that a reader never finds the
    /// parser gone unless the parser crashed.
    _parser: Seat,
}

#[cfg(test)]
impl PtyTroupeHandle {
    /// Whether either thread has ended.
    pub(crate) fn has_stopped(&self) -> bool {
        self.threads.iter().any(JoinHandle::is_finished)
    }
}

impl Drop for PtyTroupeHandle {
    fn drop(&mut self) {
        debug!("PtyTroupeHandle dropped, shutting down PTY actors");

        // Each Shutdown also rings that actor's waker, interrupting any poll.
        // Errors mean the actor already exited.
        for (name, result) in [
            ("writer", self.writer.send(Message::Shutdown)),
            ("reader", self.reader.send(Message::Shutdown)),
        ] {
            if let Err(e) = result {
                debug!("PTY {} already gone at shutdown: {}", name, e);
            }
        }

        let panics: Vec<_> = self
            .threads
            .drain(..)
            .filter_map(|thread| thread.join().err())
            .collect();
        for panic_payload in panics {
            if std::thread::panicking() {
                eprintln!("PTY thread panicked (during unwind): {:?}", panic_payload);
            } else {
                std::panic::resume_unwind(panic_payload);
            }
        }

        debug!("PTY cleanup complete");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ansi::AnsiSink;
    use crate::ansi::commands::AnsiCommand;
    use crate::io::pty::PtyConfig;
    use crate::messages::TerminalData;
    use actor_scheduler::TrySendError;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    /// Long enough for `/bin/sh -c printf` to write its output and finish.
    const CHILD_HEAD_START: Duration = Duration::from_millis(200);

    /// An app that records parsed output and the child-exit signal.
    #[derive(Clone, Default)]
    struct CaptureSink {
        text: Arc<Mutex<String>>,
        child_exited: Arc<AtomicBool>,
    }

    impl PortTarget<AppMessage> for CaptureSink {
        fn try_deliver(&self, msg: AppMessage) -> Result<(), TrySendError<AppMessage>> {
            match msg {
                Message::Data(TerminalData::Pty(mut batch)) => {
                    batch.drain_into(&mut Record(&mut self.text.lock().unwrap()));
                }
                Message::Data(TerminalData::ChildExited) => {
                    self.child_exited.store(true, Ordering::SeqCst);
                }
                other => panic!("the PTY never sends the app {other:?}"),
            }
            Ok(())
        }
    }

    /// An app that has crashed.
    struct GoneApp;

    impl PortTarget<AppMessage> for GoneApp {
        fn try_deliver(&self, msg: AppMessage) -> Result<(), TrySendError<AppMessage>> {
            Err(TrySendError::Disconnected(msg))
        }
    }

    /// Reads a batch the way the app does, keeping only the printed text.
    struct Record<'a>(&'a mut String);

    impl AnsiSink for Record<'_> {
        fn text(&mut self, run: &str) {
            self.0.push_str(run);
        }

        fn command(&mut self, _command: AnsiCommand) {}
    }

    impl CaptureSink {
        fn printed_text(&self) -> String {
            self.text.lock().unwrap().clone()
        }

        fn wait_for(&self, timeout: Duration, pred: impl Fn(&Self) -> bool) -> bool {
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                if pred(self) {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            false
        }
    }

    fn spawn_troupe(
        command: &str,
        args: &[&str],
    ) -> (CaptureSink, PtyWriterHandle, PtyTroupeHandle) {
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: command,
            args,
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("Failed to spawn PTY");

        let sink = CaptureSink::default();
        let mut troupe = PtyTroupe::new(pty).expect("troupe");
        let writer = troupe.writer_handle();
        let handle = troupe
            .spawn(sink.clone(), sink.clone())
            .expect("spawn troupe");
        (sink, writer, handle)
    }

    #[test]
    fn it_should_deliver_output_and_child_exit_through_the_troupe() {
        let (sink, writer, handle) = spawn_troupe("/bin/sh", &["-c", "printf 'hello-troupe'"]);

        assert!(
            sink.wait_for(Duration::from_secs(5), |s| s
                .printed_text()
                .contains("hello-troupe")),
            "expected shell output, got: {:?}",
            sink.printed_text()
        );
        assert!(
            sink.wait_for(Duration::from_secs(5), |s| s
                .child_exited
                .load(Ordering::SeqCst)),
            "reader should report child exit after EOF"
        );

        drop(writer);
        drop(handle);
    }

    #[test]
    fn it_should_deliver_the_output_of_a_child_that_finished_before_the_first_read() {
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/sh",
            args: &["-c", "printf 'early-exit'"],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty");

        // No reader exists yet, so the child writes and finishes first and the
        // reader's first poll reports the output and the hangup together.
        std::thread::sleep(CHILD_HEAD_START);

        let sink = CaptureSink::default();
        let mut troupe = PtyTroupe::new(pty).expect("troupe");
        let writer = troupe.writer_handle();
        let handle = troupe.spawn(sink.clone(), sink.clone()).expect("spawn");

        assert!(
            sink.wait_for(Duration::from_secs(5), |s| s
                .printed_text()
                .contains("early-exit")),
            "output written before the first read was lost, got: {:?}",
            sink.printed_text()
        );
        assert!(
            sink.wait_for(Duration::from_secs(5), |s| s
                .child_exited
                .load(Ordering::SeqCst)),
            "reader should report child exit after draining"
        );

        drop(writer);
        drop(handle);
    }

    #[test]
    fn it_should_round_trip_writes_through_the_child() {
        let (sink, writer, handle) = spawn_troupe("/bin/cat", &[]);

        writer
            .send(Message::Data(b"echo-me".to_vec()))
            .expect("write to shell");

        assert!(
            sink.wait_for(Duration::from_secs(5), |s| s
                .printed_text()
                .contains("echo-me")),
            "expected cat to echo input back, got: {:?}",
            sink.printed_text()
        );

        drop(writer);
        drop(handle);
    }

    #[test]
    fn it_should_interrupt_a_blocked_reader_on_shutdown() {
        let (_sink, writer, handle) = spawn_troupe("/bin/cat", &[]);

        // Give the reader time to enter its epoll/kqueue wait.
        std::thread::sleep(Duration::from_millis(100));

        let start = Instant::now();
        drop(writer);
        drop(handle); // must not hang
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "shutdown should not block on a live child"
        );
    }

    #[test]
    fn it_should_flush_writes_queued_before_the_writer_started() {
        // Data sent on the writer handle before spawn() must be written once
        // the writer runs, not be dropped.
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/cat",
            args: &[],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty");
        let sink = CaptureSink::default();
        let mut troupe = PtyTroupe::new(pty).expect("troupe");
        let writer = troupe.writer_handle();

        writer
            .send(Message::Data(b"queued-early".to_vec()))
            .expect("early write");

        let handle = troupe.spawn(sink.clone(), sink.clone()).expect("spawn");

        assert!(
            sink.wait_for(Duration::from_secs(5), |s| s
                .printed_text()
                .contains("queued-early")),
            "the writer should flush what was queued before it started"
        );

        drop(writer);
        drop(handle);
    }

    #[test]
    fn it_should_apply_a_resize_that_arrives_before_the_writer_started() {
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/cat",
            args: &[],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty");
        let sink = CaptureSink::default();
        let mut troupe = PtyTroupe::new(pty).expect("troupe");
        let writer = troupe.writer_handle();

        // Fire a resize before spawn() starts the writer.
        writer
            .send(Message::Control(WriterControl::Resize(Resize {
                cols: 100,
                rows: 40,
            })))
            .expect("early resize");

        let handle = troupe.spawn(sink.clone(), sink.clone()).expect("spawn");

        // If the early resize wedged the writer, a subsequent echo wouldn't
        // round-trip. It does, so the writer survived the early resize.
        writer
            .send(Message::Data(b"after-resize".to_vec()))
            .expect("write");
        assert!(
            sink.wait_for(Duration::from_secs(5), |s| s
                .printed_text()
                .contains("after-resize")),
            "writer should work after an early resize"
        );

        drop(writer);
        drop(handle);
    }

    #[test]
    fn it_should_leave_no_parser_on_the_queue_after_shutdown() {
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/cat",
            args: &[],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty");
        let sink = CaptureSink::default();
        let handle = PtyTroupe::new(pty)
            .expect("troupe")
            .spawn(sink.clone(), sink.clone())
            .expect("spawn");
        assert_eq!(Arc::strong_count(&sink.text), 3);
        drop(handle);
        assert!(
            sink.wait_for(Duration::from_secs(5), |s| Arc::strong_count(&s.text) == 1),
            "the parser's mailbox is still on the shared queue"
        );
    }

    /// Runs a child that prints and then waits, with one of the app's ends
    /// gone, and checks that the reader's panic comes out of the handle.
    fn assert_a_gone_app_is_loud(
        script: &str,
        spawn: impl FnOnce(PtyTroupe) -> Result<PtyTroupeHandle>,
    ) {
        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/sh",
            args: &["-c", script],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty");
        let handle = spawn(PtyTroupe::new(pty).expect("troupe")).expect("spawn");
        let deadline = Instant::now() + Duration::from_secs(5);
        while !handle.has_stopped() {
            assert!(Instant::now() < deadline, "the reader went on in silence");
            std::thread::sleep(Duration::from_millis(5));
        }
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(handle)));
        assert!(stopped.is_err());
    }

    #[test]
    fn it_should_panic_when_the_parser_dies_under_the_reader() {
        // The parser finds the app gone and panics, and the queue drops it.
        // The shell says nothing more, so the reader has to be told.
        assert_a_gone_app_is_loud("echo once; exec cat", |troupe| {
            troupe.spawn(GoneApp, CaptureSink::default())
        });
    }

    #[test]
    fn it_should_panic_when_the_parser_dies_with_every_buffer() {
        assert_a_gone_app_is_loud("yes", |troupe| {
            troupe.spawn(GoneApp, CaptureSink::default())
        });
    }

    #[test]
    fn it_should_panic_when_nobody_can_be_told_the_child_exited() {
        assert_a_gone_app_is_loud("exit 0", |troupe| {
            troupe.spawn(CaptureSink::default(), GoneApp)
        });
    }
}
