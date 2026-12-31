//! What the terminal asks of the world, and how it gets there.
//!
//! A handler returns [`Effects`]. [`AppWiring`] delivers them in order to the PTY writer and to
//! the engine. The terminal may wait for either, because neither waits for the terminal.

use crate::io::event_monitor_actor::{PtyWriterHandle, WriterControl};
use actor_scheduler::Message;
use actor_scheduler::mealy::{Flush, PortTarget, Wiring, send_port};
use actor_scheduler::spsc::{SpscReceiver, SpscSender, spsc_channel};
use pixelflow_runtime::api::private::{EngineControl, EngineData};
use pixelflow_runtime::api::public::{AppManagement, EngineHandle};
use std::collections::VecDeque;

pub(super) type EngineMessage = Message<EngineData, EngineControl, AppManagement>;
pub(super) type WriterMessage = Message<Vec<u8>, WriterControl, !>;

/// One thing the terminal asks of a peer.
pub(super) enum Effect {
    Engine(EngineMessage),
    Writer(WriterMessage),
}

/// The terminal's output word: everything one message made it ask for, oldest first.
pub(super) type Effects = VecDeque<Effect>;

/// Delivers [`Effects`] in order. An effect waits for the ones before it, whoever they are for.
pub(super) struct AppWiring {
    engine: EngineHandle,
    writer: PtyWriterHandle,
    /// Sends the emptied word back for the next message to fill.
    emptied: SpscSender<Effects>,
}

impl AppWiring {
    /// The wiring, and where the terminal finds the words it has emptied.
    pub(super) fn new(
        engine: EngineHandle,
        writer: PtyWriterHandle,
    ) -> (Self, SpscReceiver<Effects>) {
        let (emptied, refill) = spsc_channel(1);
        let wiring = Self {
            engine,
            writer,
            emptied,
        };
        (wiring, refill)
    }
}

impl Wiring for AppWiring {
    type Out = Effects;

    fn flush(&mut self, out: &mut Effects) -> Flush {
        while let Some(effect) = out.pop_front() {
            let refused = match effect {
                Effect::Engine(message) => {
                    deliver(message, &self.engine, "engine").map(Effect::Engine)
                }
                Effect::Writer(message) => {
                    deliver(message, &self.writer, "PTY writer").map(Effect::Writer)
                }
            };
            if let Some(effect) = refused {
                out.push_front(effect);
                return Flush::Blocked;
            }
        }
        // One word is out at a time, so there is room. Without it the next word is a new one.
        drop(self.emptied.try_send(std::mem::take(out)));
        Flush::Done
    }
}

/// Deliver `message`, or give it back if `target` is full.
///
/// A target that is gone is not an error here. The engine and the writer both stop before the
/// terminal does, and the terminal may still be answering the shell when they do.
///
/// `T` is not required to be `Debug`, so that what is dropped cannot be logged. It may be a
/// password or the clipboard.
fn deliver<T>(message: T, target: &impl PortTarget<T>, peer: &'static str) -> Option<T> {
    let mut port = Some(message);
    if send_port(&mut port, target) == Flush::Disconnected {
        log::warn!("The {peer} has stopped; dropping a message for it");
        return None;
    }
    port
}
