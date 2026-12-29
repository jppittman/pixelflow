// src/io/event_monitor_actor/parser.rs

//! PTY parser actor.
//!
//! Receives raw byte batches from the reader on its data lane, parses them
//! into an `AnsiBatch` (the CPU-heavy step), forwards the batch to the app,
//! and recycles the drained buffer back to the reader's data lane. Purely
//! message-driven — no OS blocking, so no waker.
//!
//! The reader-recycle handle comes from the troupe `Directory`; the app sink
//! arrives via the `Bind` management message.

use super::{Directory, FilledBuf, ParserControl, ParserManagement, ReaderManagement};
use crate::ansi::{AnsiParser, AnsiProcessor};
use crate::io::traits::PtySender;
use actor_scheduler::{
    Actor, ActorHandle, ActorStatus, ActorTypes, HandlerError, HandlerResult, Message,
    SystemStatus, TroupeActor,
};
use log::*;

/// Handle to the reader for buffer recycling (from the troupe `Directory`).
type ReaderTx = ActorHandle<Vec<u8>, !, ReaderManagement>;

pub(super) struct PtyParser {
    parser: AnsiProcessor,
    reader_tx: ReaderTx,
    /// App sink, delivered by `Bind`.
    app_tx: Option<Box<dyn PtySender>>,
}

impl ActorTypes for PtyParser {
    type Data = FilledBuf;
    type Control = ParserControl;
    type Management = ParserManagement;
}

impl TroupeActor<Directory> for PtyParser {
    fn new(dir: Directory) -> Self {
        Self {
            parser: AnsiProcessor::new(),
            reader_tx: dir.reader,
            app_tx: None,
        }
    }
}

impl Actor<FilledBuf, ParserControl, ParserManagement> for PtyParser {
    fn handle_data(&mut self, filled: FilledBuf) -> HandlerResult {
        let parsed = self.parser.process_bytes(filled.bytes());

        // Recycle the buffer; if the reader is gone the buffer just drops.
        if let Err(e) = self.reader_tx.send(Message::Data(filled.data)) {
            debug!("PTY parser: reader gone, dropping recycled buffer: {}", e);
        }

        if parsed.is_empty() {
            return Ok(());
        }
        // Bind (Management) always drains before Data, so the sink is set; and
        // the app outlives this troupe, so a batch it cannot take is output
        // the screen would never show.
        let app_tx = self
            .app_tx
            .as_ref()
            .ok_or_else(|| HandlerError::new("PTY parser: received data before Bind"))?;
        app_tx
            .send(parsed)
            .map_err(|e| HandlerError::new(format!("PTY parser: {e}")))
    }

    fn handle_control(&mut self, msg: ParserControl) -> HandlerResult {
        match msg {
            ParserControl::Reset => {
                // Drop any half-parsed escape sequence state.
                self.parser = AnsiProcessor::new();
            }
        }
        Ok(())
    }

    fn handle_management(&mut self, msg: ParserManagement) -> HandlerResult {
        let ParserManagement::Bind { app_tx } = msg;
        self.app_tx = Some(app_tx);
        Ok(())
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        // Purely message-driven; the scheduler may block on the doorbell.
        Ok(ActorStatus::Idle)
    }
}

// The troupe's app sink never refuses a batch, so the two failures a handler
// can return are injected here, on the actor itself.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ansi::AnsiBatch;
    use actor_scheduler::ActorScheduler;

    /// An app sink that takes nothing.
    struct GoneApp;

    impl PtySender for GoneApp {
        fn send(&self, _batch: AnsiBatch) -> Result<(), anyhow::Error> {
            Err(anyhow::anyhow!("app channel disconnected"))
        }
        fn send_child_exited(&self) -> Result<(), anyhow::Error> {
            Err(anyhow::anyhow!("app channel disconnected"))
        }
    }

    type ReaderScheduler = ActorScheduler<Vec<u8>, !, ReaderManagement>;

    /// A parser with no app sink yet, and the reader end that keeps its
    /// recycle lane open.
    fn unbound_parser() -> (PtyParser, ReaderScheduler) {
        let (reader_tx, reader_rx) = ReaderScheduler::new(8, 8);
        let parser = PtyParser {
            parser: AnsiProcessor::new(),
            reader_tx,
            app_tx: None,
        };
        (parser, reader_rx)
    }

    fn output(text: &[u8]) -> FilledBuf {
        FilledBuf {
            data: text.to_vec(),
            len: text.len(),
        }
    }

    #[test]
    fn it_should_fail_the_handler_when_the_app_does_not_take_a_parsed_batch() {
        let (mut parser, _reader_rx) = unbound_parser();
        parser
            .handle_management(ParserManagement::Bind {
                app_tx: Box::new(GoneApp),
            })
            .expect("bind");

        let error = parser
            .handle_data(output(b"printed"))
            .expect_err("output the app never got must not be answered with Ok");
        assert!(
            error.to_string().contains("app channel disconnected"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn it_should_fail_the_handler_when_output_arrives_before_bind() {
        let (mut parser, _reader_rx) = unbound_parser();

        let error = parser
            .handle_data(output(b"printed"))
            .expect_err("output with no sink must not be answered with Ok");
        assert!(
            error.to_string().contains("received data before Bind"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn it_should_have_nothing_to_deliver_for_an_empty_read() {
        let (mut parser, _reader_rx) = unbound_parser();

        parser
            .handle_data(output(b""))
            .expect("an empty batch asks nothing of the app");
    }
}
