//! Example browser actor. Its tiny mailbox forces several turns for one burst.
#![cfg(target_arch = "wasm32")]

use actor_scheduler::{
    Actor, ActorHandle, ActorScheduler, ActorStatus, HandlerError, HandlerResult, Message,
    SystemStatus, WakeHandler,
    mealy::{Flush, send_port},
};
use actor_scheduler_web::WebWaker;
use std::{cell::RefCell, sync::Arc};

#[link(wasm_import_module = "probe")]
unsafe extern "C" {
    safe fn observed(value: u32);
    safe fn turn();
    safe fn address() -> u32;
}

struct Probe;

impl Actor<u32, (), ()> for Probe {
    fn handle_data(&mut self, value: u32) -> HandlerResult {
        observed(value);
        Ok(())
    }
    fn handle_control(&mut self, (): ()) -> HandlerResult {
        Err(HandlerError::new("unexpected control"))
    }
    fn handle_management(&mut self, (): ()) -> HandlerResult {
        Err(HandlerError::new("unexpected management"))
    }
    fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
        turn();
        Ok(ActorStatus::Idle)
    }
}

type Sender = ActorHandle<u32, (), ()>;
type Scheduler = ActorScheduler<u32, (), ()>;

thread_local! {
    static MAILBOX: (Sender, RefCell<Scheduler>, Arc<WebWaker>) = {
        let waker = Arc::new(WebWaker::new(address()));
        let (tx, rx) = Scheduler::new_with_wake_handler(2, 8, Some(waker.clone()));
        (tx, RefCell::new(rx), waker)
    };
}

#[unsafe(no_mangle)]
pub extern "C" fn enqueue(value: u32) {
    MAILBOX.with(|(tx, ..)| {
        let mut output = Some(Message::Data(value));
        assert_eq!(
            send_port(&mut output, tx),
            Flush::Done,
            "probe mailbox unavailable"
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn shutdown() {
    MAILBOX.with(|(tx, ..)| tx.send(Message::Shutdown).expect("probe disconnected"));
}

#[unsafe(no_mangle)]
pub extern "C" fn dispatch() -> bool {
    MAILBOX.with(|(_, rx, waker)| waker.dispatch(&mut rx.borrow_mut(), &mut Probe))
}

#[unsafe(no_mangle)]
pub extern "C" fn notify(destination: u32) {
    WebWaker::new(destination).wake();
}
