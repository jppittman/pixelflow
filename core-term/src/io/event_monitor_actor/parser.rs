// src/io/event_monitor_actor/parser.rs

//! PTY parser mailbox.
//!
//! Receives raw byte batches from the reader, parses them into an `AnsiBatch`
//! (the CPU-heavy step), and returns two things: the drained buffer for the
//! reader and the batch for the app. It lives on the shared run queue, because
//! it only ever waits for messages.

use super::{FilledBuf, ParserGone, ReaderHandle};
use crate::ansi::{AnsiParser, AnsiProcessor};
use crate::messages::{AppMessage, TerminalData};
use actor_scheduler::mealy::{Flush, PortTarget, Wiring, all, send_port};
use actor_scheduler::{Handler, HandlerError, Message};

/// The parser. What it remembers between batches, a half-read escape sequence,
/// is the [`AnsiProcessor`] that comes with each message.
pub(super) struct PtyParser;

pub(super) struct Parsed {
    /// The buffer the bytes came in, on its way back to the reader.
    recycled: Option<Message<Vec<u8>, ParserGone, !>>,
    /// Absent when the bytes only extended an unfinished sequence.
    batch: Option<AppMessage>,
}

impl Handler<(AnsiProcessor, FilledBuf), (AnsiProcessor, !), (AnsiProcessor, !)> for PtyParser {
    type Out = (AnsiProcessor, Parsed);

    fn handle_data(
        &self,
        (mut processor, filled): (AnsiProcessor, FilledBuf),
    ) -> Result<Self::Out, HandlerError> {
        let batch = processor.process_bytes(filled.bytes());
        let parsed = Parsed {
            recycled: Some(Message::Data(filled.data)),
            batch: (!batch.is_empty()).then_some(Message::Data(TerminalData::Pty(batch))),
        };
        Ok((processor, parsed))
    }

    fn handle_control(&self, (_, msg): (AnsiProcessor, !)) -> Result<Self::Out, HandlerError> {
        msg
    }

    fn handle_management(&self, (_, msg): (AnsiProcessor, !)) -> Result<Self::Out, HandlerError> {
        msg
    }
}

pub(super) struct ParserWiring<App: PortTarget<AppMessage>> {
    /// Holds every buffer in the pool, so it is never full.
    pub(super) reader: ReaderHandle,
    /// When this is full the parser rests, the pool runs dry and the reader
    /// stops reading. When it is gone the app has crashed.
    pub(super) app: App,
}

impl<App: PortTarget<AppMessage>> Wiring for ParserWiring<App> {
    type Out = Parsed;

    fn flush(&mut self, out: &mut Parsed) -> Flush {
        let recycled = match send_port(&mut out.recycled, &self.reader) {
            // The reader stops first at shutdown, and then nobody reads into this buffer again.
            Flush::Disconnected => {
                out.recycled = None;
                Flush::Done
            }
            sent => sent,
        };
        all([recycled, send_port(&mut out.batch, &self.app)])
    }
}

/// The parser may have taken every buffer with it, and a reader without one
/// waits for a message.
impl<App: PortTarget<AppMessage>> Drop for ParserWiring<App> {
    fn drop(&mut self) {
        // Refused only by a reader that has already stopped, as at shutdown.
        drop(self.reader.try_deliver(Message::Control(ParserGone)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use actor_scheduler::{ActorScheduler, TrySendError};

    /// An app that has crashed.
    struct GoneApp;

    impl PortTarget<AppMessage> for GoneApp {
        fn try_deliver(&self, message: AppMessage) -> Result<(), TrySendError<AppMessage>> {
            Err(TrySendError::Disconnected(message))
        }
    }

    fn parse(text: &[u8]) -> Parsed {
        let filled = FilledBuf {
            data: text.to_vec(),
            len: text.len(),
        };
        let (_, parsed) = PtyParser
            .handle_data((AnsiProcessor::new(), filled))
            .expect("parsed");
        parsed
    }

    #[test]
    fn output_the_app_never_got_stops_the_parser() {
        let (reader, _recycled) = ActorScheduler::new(8, 8);
        let mut wiring = ParserWiring {
            reader,
            app: GoneApp,
        };
        assert_eq!(wiring.flush(&mut parse(b"printed")), Flush::Disconnected);
    }

    #[test]
    fn an_empty_read_asks_nothing_of_the_app() {
        assert!(parse(b"").batch.is_none());
    }
}
