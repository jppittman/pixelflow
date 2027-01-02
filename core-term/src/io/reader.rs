//! The PTY reader: turns what the shell prints into batches for the app.

use super::mailbox::{Again, Ready, Resume, Running};
use super::poller::Interest;
use super::pty::NixPty;
use crate::ansi::{AnsiParser, AnsiProcessor};
use crate::messages::{AppMessage, TerminalData};
use actor_scheduler::mealy::{Flush, PortTarget, Wiring, all, send_port};
use actor_scheduler::{
    Handler, HandlerError, MailboxBuilder, Message, RunQueue, SchedulerParams, Stateful,
};
use anyhow::Result;
use log::{error, info};
use std::io::{ErrorKind, Read};
use std::os::fd::AsFd;

/// How much one turn reads and parses.
const READ_SIZE: usize = 4096;

/// Start reading `pty` for `app`, which gets the shell's output in order and
/// then, once, the child's exit.
///
/// `app` must outlive what this returns. One that is gone earlier has crashed,
/// and the reader panics when it finds out.
///
/// # Errors
///
/// If the descriptor cannot be watched.
pub fn start(pty: NixPty, app: impl PortTarget<AppMessage> + Send + 'static) -> Result<Running> {
    let mut mailbox =
        MailboxBuilder::<!, !, Ready>::new(RunQueue::shared().place(), 0, SchedulerParams::DEFAULT);
    let (resume, gone) = Resume::new(&mut mailbox, pty.as_fd(), Interest::Readable)?;
    // Nobody else would give it a first turn.
    resume.flush(&mut Some(Again::WhenReady));
    let reader = Reader {
        pty,
        parser: AnsiProcessor::new(),
        buffer: vec![0; READ_SIZE],
    };
    let seat = mailbox.start(
        Stateful::new(PtyReader, reader),
        ReaderWiring { app, resume },
    );
    Ok(Running::new(seat, gone))
}

struct PtyReader;

/// What the reader remembers from one read to the next.
struct Reader {
    pty: NixPty,
    /// Holds a half-read escape sequence.
    parser: AnsiProcessor,
    buffer: Vec<u8>,
}

struct Output {
    app: Option<AppMessage>,
    /// Absent once the child has exited, so that is said once.
    again: Option<Again>,
}

impl Handler<(Reader, !), (Reader, !), (Reader, Ready)> for PtyReader {
    type Out = (Reader, Output);

    fn handle_management(
        &self,
        (mut reader, Ready): (Reader, Ready),
    ) -> Result<Self::Out, HandlerError> {
        let exited = Output {
            app: Some(Message::Data(TerminalData::ChildExited)),
            again: None,
        };
        let output = match reader.pty.read(&mut reader.buffer) {
            Ok(0) => {
                info!("PTY returned EOF, child exited");
                exited
            }
            Ok(len) => {
                let batch = reader.parser.process_bytes(&reader.buffer[..len]);
                Output {
                    // Empty when the bytes only extended an unfinished sequence.
                    app: (!batch.is_empty()).then_some(Message::Data(TerminalData::Pty(batch))),
                    again: Some(Again::Next),
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => Output {
                app: None,
                again: Some(Again::WhenReady),
            },
            Err(e) => {
                error!("PTY read error: {e}");
                exited
            }
        };
        Ok((reader, output))
    }

    fn handle_data(&self, (_, msg): (Reader, !)) -> Result<Self::Out, HandlerError> {
        msg
    }

    fn handle_control(&self, (_, msg): (Reader, !)) -> Result<Self::Out, HandlerError> {
        msg
    }
}

struct ReaderWiring<App> {
    /// The mailbox takes no turn while this is full, so it reads nothing.
    app: App,
    resume: Resume<!, !>,
}

impl<App: PortTarget<AppMessage>> Wiring for ReaderWiring<App> {
    type Out = Output;

    fn flush(&mut self, out: &mut Output) -> Flush {
        all([
            send_port(&mut out.app, &self.app),
            self.resume.flush(&mut out.again),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ansi::{AnsiCommand, AnsiSink};
    use crate::io::Resize;
    use crate::io::pty::PtyConfig;
    use crate::io::writer::{self, PtyWriterHandle};
    use actor_scheduler::TrySendError;
    use actor_scheduler::spsc::{SpscReceiver, spsc_channel};
    use nix::sys::wait::waitpid;
    use nix::unistd::Pid;
    use std::sync::mpsc::{Receiver, channel};
    use std::time::{Duration, Instant};

    const PATIENCE: Duration = Duration::from_secs(10);

    fn shell(script: &str) -> NixPty {
        NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/sh",
            args: &["-c", script],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("pty")
    }

    /// Keeps a batch's printed text.
    impl AnsiSink for String {
        fn text(&mut self, run: &str) {
            self.push_str(run);
        }

        fn command(&mut self, _command: AnsiCommand) {}
    }

    /// Adds what the reader said to `text`. Whether there is more to come.
    fn hear(message: AppMessage, text: &mut String) -> bool {
        match message {
            Message::Data(TerminalData::Pty(mut batch)) => batch.drain_into(text),
            Message::Data(TerminalData::ChildExited) => return false,
            other => panic!("the PTY never sends the app {other:?}"),
        }
        true
    }

    /// Everything printed until `heard` is satisfied.
    fn listen(app: &Receiver<AppMessage>, heard: impl Fn(&str) -> bool) -> String {
        let mut text = String::new();
        while !heard(&text) {
            let message = app.recv_timeout(PATIENCE).expect("more output");
            assert!(hear(message, &mut text), "it ended after {text:?}");
        }
        text
    }

    /// Everything printed until the child's exit, after which nobody can say more.
    fn listen_to_the_end(app: &Receiver<AppMessage>) -> String {
        let mut text = String::new();
        while hear(app.recv_timeout(PATIENCE).expect("the exit"), &mut text) {}
        app.recv_timeout(Duration::from_millis(50))
            .expect_err("the exit comes last, and once");
        text
    }

    #[test]
    fn output_arrives_whole_and_before_the_childs_one_exit() {
        let (app, output) = channel();
        let _reader = start(shell("seq 1 20000"), app).expect("reader");
        let numbers: String = (1..=20000).map(|n| n.to_string()).collect();
        assert_eq!(listen_to_the_end(&output), numbers);
    }

    #[test]
    fn output_buffered_before_a_visible_hangup_is_delivered() {
        // A pipe whose write end is closed holds its bytes and its hangup
        // before the reader exists, so the first readiness reports both.
        let (master, slave) = nix::unistd::pipe().expect("pipe");
        nix::unistd::write(&slave, b"early-exit").expect("buffer output");
        drop(slave);
        let (app, output) = channel();
        let _reader = start(NixPty::from_master(master).expect("master"), app).expect("reader");
        assert_eq!(listen_to_the_end(&output), "early-exit");
    }

    #[test]
    fn a_failed_read_is_reported_as_the_childs_exit() {
        // Reading the write end of a pipe fails with EBADF, which is neither
        // the end of the output nor a reason to wait.
        let (_read, write) = nix::unistd::pipe().expect("pipe");
        let reader = Reader {
            pty: NixPty::from_master(write).expect("master"),
            parser: AnsiProcessor::new(),
            buffer: vec![0; READ_SIZE],
        };
        let (_, output) = PtyReader
            .handle_management((reader, Ready))
            .expect("the app is told");
        assert!(matches!(
            output.app,
            Some(Message::Data(TerminalData::ChildExited))
        ));
        assert_eq!(output.again, None);
    }

    #[test]
    fn an_app_that_is_behind_gets_every_byte_from_a_child_that_waits_for_it() {
        const BYTES: usize = 1 << 20;
        // The child makes its mark once the kernel has taken its last byte.
        let mark = std::env::temp_dir().join(format!("core-term-mark-{}", std::process::id()));
        let script = format!(
            "head -c {BYTES} /dev/zero | tr '\\0' x; : > {}",
            mark.display()
        );
        let (app, mut output): (_, SpscReceiver<AppMessage>) = spsc_channel(2);
        let _reader = start(shell(&script), app).expect("reader");
        std::thread::sleep(Duration::from_millis(200));
        assert!(!mark.exists(), "somebody took {BYTES} bytes for the app");

        let mut text = String::new();
        let deadline = Instant::now() + PATIENCE;
        let mut more = true;
        while more {
            assert!(Instant::now() < deadline, "stuck after {}", text.len());
            match output.try_recv() {
                Ok(message) => more = hear(message, &mut text),
                Err(_) => std::thread::yield_now(),
            }
        }
        assert_eq!(text.len(), BYTES);
        std::fs::remove_file(mark).expect("the child finished");
    }

    /// An app that has crashed.
    struct GoneApp;

    impl PortTarget<AppMessage> for GoneApp {
        fn try_deliver(&self, message: AppMessage) -> Result<(), TrySendError<AppMessage>> {
            Err(TrySendError::Disconnected(message))
        }
    }

    #[test]
    fn a_reader_that_finds_the_app_gone_fails() {
        for script in ["echo once; exec cat", "exit 0"] {
            let reader = start(shell(script), GoneApp).expect("reader");
            let deadline = Instant::now() + PATIENCE;
            while !reader.has_left() {
                assert!(Instant::now() < deadline, "the reader went on in silence");
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }

    /// A shell with both mailboxes, as `main` starts them.
    struct Pipeline {
        child: Pid,
        output: Receiver<AppMessage>,
        writer: PtyWriterHandle,
        reading: Running,
        writing: Running,
    }

    fn pipeline(script: &str) -> Pipeline {
        let pty = shell(script);
        let child = pty.child_pid();
        let (app, output) = channel();
        let reads = pty.try_clone().expect("clone");
        let (writer, writing) = writer::start(pty).expect("writer");
        Pipeline {
            child,
            output,
            writer,
            reading: start(reads, app).expect("reader"),
            writing,
        }
    }

    #[test]
    fn a_resize_and_then_typing_reach_the_child() {
        let shell = pipeline("read line; stty size; echo \"$line\"");
        let size = Resize {
            cols: 100,
            rows: 40,
        };
        shell.writer.send(Message::Control(size)).expect("resize");
        shell
            .writer
            .send(Message::Data(b"typed\n".to_vec()))
            .expect("write");
        assert_eq!(listen_to_the_end(&shell.output), "40 100typed");
    }

    #[test]
    fn a_paste_bigger_than_every_buffer_comes_back_whole_from_a_child_that_echoes_it() {
        const BYTES: usize = 1 << 20;
        let shell = pipeline(&format!("echo ready; sleep 0.2; exec head -c {BYTES}"));
        listen(&shell.output, |text| text == "ready");
        let mut paste: String = (0..BYTES).map(|n| n.to_string()).take(BYTES / 4).collect();
        paste.truncate(BYTES);
        for chunk in paste.as_bytes().chunks(BYTES / 16) {
            shell
                .writer
                .send(Message::Data(chunk.to_vec()))
                .expect("paste");
        }
        assert!(listen_to_the_end(&shell.output) == paste);
    }

    #[test]
    fn dropping_both_mailboxes_hangs_up_a_quiet_child_at_once() {
        let shell = pipeline("exec cat");
        let start = Instant::now();
        drop(shell.reading);
        drop(shell.writing);
        waitpid(shell.child, None).expect("the child was hung up");
        assert!(start.elapsed() < PATIENCE);
        assert!(shell.writer.send(Message::Data(vec![0])).is_err());
    }
}
