//! What the terminal asks of the world, and how it gets there.
//!
//! A handler returns [`Effects`]. [`AppWiring`] delivers them in order to the PTY writer and to
//! the engine. The terminal may wait for either, because neither waits for the terminal.

use crate::io::{Ready, Resize};
use actor_scheduler::Message;
use actor_scheduler::mealy::{Flush, PortTarget, Wiring, send_port};
use actor_scheduler::spsc::{SpscReceiver, SpscSender, spsc_channel};
use pixelflow_runtime::api::private::{EngineControl, EngineData};
use pixelflow_runtime::api::public::AppManagement;
use std::collections::VecDeque;
use std::sync::mpsc;

pub(super) type EngineMessage = Message<EngineData, EngineControl, AppManagement>;
pub(super) type WriterMessage = Message<Vec<u8>, Resize, Ready>;

/// One thing the terminal asks of a peer.
///
/// It is not `Debug`, so that one that is dropped cannot be logged. It may hold a password or the
/// clipboard.
pub(super) enum Effect {
    Engine(EngineMessage),
    Writer(WriterMessage),
}

/// The terminal's output word: everything one message made it ask for, oldest first.
pub(super) type Effects = VecDeque<Effect>;

/// Where the terminal is in its life, which decides what a missing peer means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Life {
    /// The engine and the PTY writer are both expected to be there.
    Running,
    /// A quit was asked for, a close was announced, or the engine was found shut down. The PTY
    /// writer has been told to stop, so finding either peer gone is the expected end, not a loss.
    Closing,
}

/// Delivers [`Effects`] in order. An effect waits for the ones before it, whoever they are for.
pub(super) struct AppWiring<E, W> {
    engine: E,
    writer: W,
    life: Life,
    /// Sends the emptied word back for the next message to fill.
    emptied: SpscSender<Effects>,
    /// Dropped last, when the terminal has let go of everything else.
    _present: mpsc::Sender<!>,
}

/// What the rest of the terminal holds of its wiring.
pub(super) struct FarEnds {
    /// The words the wiring has emptied.
    pub(super) emptied: SpscReceiver<Effects>,
    /// Disconnects when the terminal is gone.
    pub(super) gone: mpsc::Receiver<!>,
}

impl<E: PortTarget<EngineMessage>, W: PortTarget<WriterMessage>> AppWiring<E, W> {
    pub(super) fn new(engine: E, writer: W) -> (Self, FarEnds) {
        let (emptied, refill) = spsc_channel(1);
        let (present, gone) = mpsc::channel();
        let wiring = Self {
            engine,
            writer,
            life: Life::Running,
            emptied,
            _present: present,
        };
        let ends = FarEnds {
            emptied: refill,
            gone,
        };
        (wiring, ends)
    }

    #[cfg(test)]
    pub(super) fn life(&self) -> Life {
        self.life
    }

    /// Deliver `message` to the engine, or give it back if there is no room.
    ///
    /// An engine that is gone has shut down in order, because one that fails takes the process
    /// with it. It may do so before its `CloseRequested` is handled here, so this is also how the
    /// terminal learns that it is closing.
    fn send_engine(&mut self, message: EngineMessage) -> Option<EngineMessage> {
        let mut port = Some(message);
        if send_port(&mut port, &self.engine) == Flush::Disconnected {
            log::info!("The engine has shut down; dropping a message for it");
            self.close();
            return None;
        }
        port
    }

    /// Deliver `message` to the PTY writer, or give it back if there is no room.
    ///
    /// # Panics
    ///
    /// If the writer is gone and nothing has told this terminal to close, because the shell
    /// missed something. The writer outlives the terminal, so that is a crash.
    fn send_writer(&mut self, message: WriterMessage) -> Option<WriterMessage> {
        let mut port = Some(message);
        if send_port(&mut port, &self.writer) != Flush::Disconnected {
            return port;
        }
        assert!(
            self.life == Life::Closing,
            "the PTY writer is gone while the terminal runs"
        );
        log::debug!("The PTY writer has stopped; dropping a message for it");
        None
    }

    /// Stop the PTY writer, so that nothing more is written during the teardown. Shutdown is a
    /// latch, so it needs no room.
    fn close(&mut self) {
        if self.life == Life::Closing {
            return;
        }
        self.life = Life::Closing;
        log::info!("[TERM] Closing; shutting down the PTY writer");
        send_port(&mut Some(Message::Shutdown), &self.writer);
    }
}

impl<E: PortTarget<EngineMessage>, W: PortTarget<WriterMessage>> Wiring for AppWiring<E, W> {
    type Out = Effects;

    fn flush(&mut self, out: &mut Effects) -> Flush {
        while let Some(effect) = out.pop_front() {
            let refused = match effect {
                Effect::Engine(message) => self.send_engine(message).map(Effect::Engine),
                Effect::Writer(Message::Shutdown) => {
                    self.close();
                    None
                }
                Effect::Writer(message) => self.send_writer(message).map(Effect::Writer),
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
