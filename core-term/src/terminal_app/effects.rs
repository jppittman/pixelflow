//! What the terminal asks of the world, and how it gets there.
//!
//! A handler returns [`Effects`]. [`AppWiring`] delivers them in order, to the PTY writer
//! directly and to the engine through an [`EngineOutbox`].

use crate::io::event_monitor_actor::{PtyWriterHandle, WriterControl};
use actor_scheduler::mealy::{Flush, PortTarget, Step, Wiring, send_port};
use actor_scheduler::spsc::{SpscReceiver, SpscSender, spsc_channel};
use actor_scheduler::{Message, Place, Run, Seat, TrySendError, Waker};
use pixelflow_runtime::api::private::{EngineControl, EngineData};
use pixelflow_runtime::api::public::{AppData, AppManagement, EngineHandle};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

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
pub(super) struct AppWiring<Engine> {
    engine: Engine,
    writer: PtyWriterHandle,
    /// Sends the emptied word back for the next message to fill.
    emptied: SpscSender<Effects>,
}

impl<Engine: PortTarget<EngineMessage>> AppWiring<Engine> {
    /// The wiring, and where the terminal finds the words it has emptied.
    pub(super) fn new(engine: Engine, writer: PtyWriterHandle) -> (Self, SpscReceiver<Effects>) {
        let (emptied, refill) = spsc_channel(1);
        let wiring = Self {
            engine,
            writer,
            emptied,
        };
        (wiring, refill)
    }
}

impl<Engine: PortTarget<EngineMessage>> Wiring for AppWiring<Engine> {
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

/// How many messages wait for the engine before a new one replaces those it makes pointless.
const BACKLOG: usize = 128;

type Backlog = Mutex<VecDeque<EngineMessage>>;

fn lock(backlog: &Backlog) -> MutexGuard<'_, VecDeque<EngineMessage>> {
    backlog
        .lock()
        .expect("a queue operation panicked, which only an allocation failure does")
}

/// The terminal's way to the engine, which is never full.
///
/// The engine and the terminal send to each other. If the terminal could wait for the engine,
/// each could wait for the other. So what the engine has no room for waits here, and a mailbox
/// of its own, the [`EngineCourier`], waits with it.
///
/// Past [`BACKLOG`] messages, a new one replaces the waiting ones it [`supersedes`]. A copy that
/// a clipboard read follows stays, and the terminal limits how many reads the shell may have
/// unanswered. That bounds what the shell's output can put here. What remains answers something
/// the engine sent.
pub(super) struct EngineOutbox {
    backlog: Arc<Backlog>,
    courier: Waker,
    /// The courier leaves with the terminal.
    _seat: Seat,
}

impl EngineOutbox {
    /// Start a courier at `place`.
    pub(super) fn new(engine: EngineHandle, place: Place) -> Self {
        let backlog = Arc::new(Backlog::default());
        Self {
            backlog: Arc::clone(&backlog),
            courier: place.waker(),
            _seat: place.start(EngineCourier {
                backlog,
                engine,
                next: None,
            }),
        }
    }
}

impl PortTarget<EngineMessage> for EngineOutbox {
    fn try_deliver(&self, message: EngineMessage) -> Result<(), TrySendError<EngineMessage>> {
        post(&mut lock(&self.backlog), message);
        self.courier.wake();
        Ok(())
    }
}

fn post(backlog: &mut VecDeque<EngineMessage>, message: EngineMessage) {
    if backlog.len() >= BACKLOG {
        // A read sees the copies before it, so those stay.
        let mut seen = backlog
            .iter()
            .rposition(|waiting| is_read_before(&message, waiting))
            .map_or(0, |read| read + 1);
        backlog.retain(|waiting| {
            if seen > 0 {
                seen -= 1;
                return true;
            }
            !supersedes(&message, waiting)
        });
    }
    backlog.push_back(message);
}

/// Whether `old` reads the selection that `new` writes.
fn is_read_before(new: &EngineMessage, old: &EngineMessage) -> bool {
    use AppManagement::{Copy, RequestPaste};
    matches!(
        (new, old),
        (
            Message::Management(Copy { selection: written, .. }),
            Message::Management(RequestPaste(read)),
        ) if written == read
    )
}

/// Whether the engine loses nothing by never seeing `old`, given `new` and no read between them.
///
/// A targeted frame and a skipped one each return a frame credit, so neither is ever replaced.
fn supersedes(new: &EngineMessage, old: &EngineMessage) -> bool {
    use AppManagement::{Bell, Copy, SetTitle};
    match (new, old) {
        (Message::Management(new), Message::Management(old)) => match (new, old) {
            (SetTitle(_), SetTitle(_)) | (Bell, Bell) => true,
            (Copy { selection: new, .. }, Copy { selection: old, .. }) => new == old,
            _ => false,
        },
        (
            Message::Data(EngineData::FromApp(new)),
            Message::Data(EngineData::FromApp(AppData::RenderSurface(_))),
        ) => !matches!(new, AppData::Skipped),
        _ => false,
    }
}

/// Takes the backlog to the engine in order, one message a turn.
struct EngineCourier {
    backlog: Arc<Backlog>,
    engine: EngineHandle,
    /// Taken from the backlog and not yet delivered.
    next: Option<EngineMessage>,
}

impl Run for EngineCourier {
    fn poll(&mut self) -> Step {
        if self.next.is_none() {
            self.next = lock(&self.backlog).pop_front();
        }
        let Some(message) = self.next.take() else {
            return Step::Idle;
        };
        self.next = deliver(message, &self.engine, "engine");
        match self.next {
            None => Step::Ran,
            Some(_) => Step::Blocked,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::term::action::Selection;

    fn copy(selection: Selection, text: &str) -> EngineMessage {
        let text = text.to_string();
        Message::Management(AppManagement::Copy { selection, text })
    }

    fn read(selection: Selection) -> EngineMessage {
        Message::Management(AppManagement::RequestPaste(selection))
    }

    /// What the clipboard traffic in `messages` looks like after `bells` other messages.
    fn clipboard_after(bells: usize, messages: Vec<EngineMessage>) -> Vec<String> {
        let mut backlog = VecDeque::new();
        backlog.extend((0..bells).map(|_| EngineMessage::Management(AppManagement::Bell)));
        for message in messages {
            post(&mut backlog, message);
        }
        backlog
            .into_iter()
            .filter_map(|message| match message {
                Message::Management(AppManagement::Copy { text, .. }) => Some(text),
                Message::Management(AppManagement::RequestPaste(_)) => Some("read".to_string()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_read_sees_the_copy_before_it_however_long_the_backlog() {
        for bells in 0..=BACKLOG + 3 {
            let seen = clipboard_after(
                bells,
                vec![
                    copy(Selection::Clipboard, "old"),
                    read(Selection::Clipboard),
                    copy(Selection::Clipboard, "new"),
                ],
            );
            assert_eq!(seen, ["old", "read", "new"], "behind {bells} bells");
        }
    }

    #[test]
    fn a_copy_replaces_those_no_read_can_see() {
        let seen = clipboard_after(
            BACKLOG,
            vec![
                copy(Selection::Clipboard, "read later"),
                read(Selection::Clipboard),
                copy(Selection::Clipboard, "never seen"),
                read(Selection::Primary),
                copy(Selection::Clipboard, "last"),
            ],
        );
        assert_eq!(seen, ["read later", "read", "read", "last"]);
    }
}
