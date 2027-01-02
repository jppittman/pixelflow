//! A mailbox run by a host thread between waits on its own event loop.

use actor_scheduler::mealy::{Flush, Node, Step, Wiring};
use actor_scheduler::{
    ActorHandle, Bell, Handler, HandlerError, Mail, MailboxBuilder, Message, SchedulerParams,
    Stateful, WakeHandler,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[derive(Default)]
struct EventLoop(AtomicUsize);

impl WakeHandler for EventLoop {
    fn wake(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct Sum(u64);

/// Adds data. Control doubles, so a message out of place changes the total.
struct Add;
impl Handler<(Sum, u64), (Sum, ()), (Sum, !)> for Add {
    type Out = (Sum, ());
    fn handle_data(&self, (Sum(sum), msg): (Sum, u64)) -> Result<Self::Out, HandlerError> {
        Ok((Sum(sum + msg), ()))
    }
    fn handle_control(&self, (Sum(sum), ()): (Sum, ())) -> Result<Self::Out, HandlerError> {
        Ok((Sum(sum * 2), ()))
    }
    fn handle_management(&self, (_, msg): (Sum, !)) -> Result<Self::Out, HandlerError> {
        msg
    }
}

struct Nowhere;
impl Wiring for Nowhere {
    type Out = ();
    fn flush(&mut self, (): &mut ()) -> Flush {
        Flush::Done
    }
}

type Mailbox = Node<Stateful<Add, Sum, u64, (), !>, Nowhere, Mail<u64, (), !>>;

fn mailbox(bell: &Arc<Bell>) -> (ActorHandle<u64, (), !>, Mailbox) {
    let mut builder = MailboxBuilder::hosted(Arc::clone(bell), 8, SchedulerParams::DEFAULT);
    let handle = builder.add_producer();
    let node = Node::new(Stateful::new(Add, Sum(0)), builder.mail(), Nowhere);
    (handle, node)
}

#[test]
fn the_event_loop_is_woken_once_an_answer() {
    let events = Arc::new(EventLoop::default());
    let bell = Arc::new(Bell::new(Some(events.clone())));
    let (handle, mut node) = mailbox(&bell);

    for msg in 1..=3 {
        handle.send(Message::Data(msg)).expect("the host is here");
    }
    handle.send(Message::Control(())).expect("the host is here");
    assert_eq!(events.0.load(Ordering::SeqCst), 1);

    assert!(bell.answer(), "nobody sent a shutdown");
    assert!(!bell.is_rung());
    while node.poll() == Step::Ran {}
    assert_eq!(node.actor().state().0, 6, "control came first");

    handle.send(Message::Data(1)).expect("the host is here");
    assert!(
        bell.is_rung(),
        "a message after the answer ends the next wait"
    );
    assert_eq!(events.0.load(Ordering::SeqCst), 2);

    drop(handle);
    assert!(bell.answer());
    assert_eq!(node.poll(), Step::Ran);
    assert_eq!(node.poll(), Step::Halted, "no sender is left");
}

#[test]
fn a_shutdown_outranks_what_is_waiting_and_is_never_forgotten() {
    let bell = Arc::new(Bell::new(None));
    let (handle, _node) = mailbox(&bell);
    handle.send(Message::Data(1)).expect("the host is here");
    handle
        .send(Message::Shutdown)
        .expect("a shutdown always fits");
    assert!(!bell.answer());
    assert!(!bell.answer());
}

/// Every message must end a park, whichever side of the host's last look it lands on. A lost
/// wake hangs here.
#[test]
fn a_parked_host_hears_every_message() {
    const MESSAGES: u64 = 20_000;
    let bell = Arc::new(Bell::new(None));
    let (handle, mut node) = mailbox(&bell);
    let sender = thread::spawn(move || {
        for msg in 0..MESSAGES {
            handle.send(Message::Data(msg)).expect("the host is here");
        }
    });
    loop {
        assert!(bell.answer(), "nobody sent a shutdown");
        let step = loop {
            match node.poll() {
                Step::Ran => {}
                step => break step,
            }
        };
        if step == Step::Halted {
            break;
        }
        bell.park();
    }
    sender.join().expect("the sender finished");
    assert_eq!(node.actor().state().0, MESSAGES * (MESSAGES - 1) / 2);
}
