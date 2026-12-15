//! Four owned buffers circulate through three actors' bounded data lanes.
#![cfg(all(target_arch = "wasm32", target_os = "wasi"))]

use actor_scheduler::{
    Actor, ActorHandle, ActorStatus, ActorTypes, HandlerError, HandlerResult, Message,
    SchedulerFor, SystemStatus, TroupeActor,
    mealy::{Flush, send_port},
};
use actor_scheduler_web::{WebWaker, WebWorkers};
use std::{cell::RefCell, sync::Arc};

const IN_FLIGHT: usize = 4;
const ROUNDS: u32 = 1024;
type Block = Box<[u32; 64]>;
type Out<T> = ActorHandle<T, (), ()>;
actor_scheduler::troupe! {
    main: Main [main],
    rotate: Worker<Request>,
    add: Worker<Rotated>,
}

struct Request {
    sequence: u32,
    block: Block,
}

struct Rotated {
    sequence: u32,
    block: Block,
}

struct Reply {
    sequence: u32,
    block: Block,
}

fn deliver<T>(target: &Out<T>, value: T) {
    // No lane can contain more messages than there are blocks.
    let mut message = Some(Message::Data(value));
    assert_eq!(
        send_port(&mut message, target),
        Flush::Done,
        "broken mailbox or credit invariant"
    );
}

trait Stage: Send + 'static {
    type Output: Send + 'static;
    fn target(directory: Directory) -> Out<Self::Output>;
    fn transform(self, expected: u32) -> Self::Output;
}

impl Stage for Request {
    type Output = Rotated;
    fn target(directory: Directory) -> Out<Rotated> {
        directory.add
    }
    fn transform(self, expected: u32) -> Rotated {
        let Self {
            sequence,
            mut block,
        } = self;
        assert_eq!(sequence, expected, "rotate received out of order");
        for (index, word) in block.iter_mut().enumerate() {
            assert_eq!(*word, sequence ^ index as u32, "corrupt request");
            *word = word.rotate_left(7);
        }
        Rotated { sequence, block }
    }
}

impl Stage for Rotated {
    type Output = Reply;
    fn target(directory: Directory) -> Out<Reply> {
        directory.main
    }
    fn transform(self, expected: u32) -> Reply {
        let Self {
            sequence,
            mut block,
        } = self;
        assert_eq!(sequence, expected, "add received out of order");
        for (index, word) in block.iter_mut().enumerate() {
            assert_eq!(
                *word,
                (sequence ^ index as u32).rotate_left(7),
                "corrupt intermediate"
            );
            *word = word.wrapping_add(sequence);
        }
        Reply { sequence, block }
    }
}

struct Worker<T: Stage> {
    output: Out<T::Output>,
    next: u32,
}

impl<T: Stage> ActorTypes for Worker<T> {
    type Data = T;
    type Control = ();
    type Management = ();
}

impl<T: Stage> TroupeActor<Directory> for Worker<T> {
    fn new(directory: Directory) -> Self {
        // Exercise the same WASI import the allocator needs during concurrent teardown.
        std::thread::yield_now();
        Self {
            output: T::target(directory),
            next: 0,
        }
    }
}

impl<T: Stage> Actor<T, (), ()> for Worker<T> {
    fn handle_data(&mut self, input: T) -> HandlerResult {
        deliver(&self.output, input.transform(self.next));
        self.next += 1;
        Ok(())
    }

    fn handle_control(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected worker control")
    }
    fn handle_management(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected worker management")
    }
    fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

struct Main {
    requests: Option<Out<Request>>,
    addresses: [usize; IN_FLIGHT],
    next: u32,
    received: u32,
}

impl Main {
    fn request(&mut self, mut block: Block) {
        let sequence = self.next;
        self.next += 1;
        for (index, word) in block.iter_mut().enumerate() {
            *word = sequence ^ index as u32;
        }
        deliver(
            self.requests.as_ref().expect("request after shutdown"),
            Request { sequence, block },
        );
    }
}

impl Actor<Reply, (), ()> for Main {
    fn handle_data(&mut self, reply: Reply) -> HandlerResult {
        let Reply { sequence, block } = reply;
        assert_eq!(sequence, self.received, "main received out of order");
        let slot = sequence as usize % IN_FLIGHT;
        assert_eq!(
            block.as_ptr() as usize,
            self.addresses[slot],
            "worker replaced allocation"
        );
        for (index, word) in block.iter().enumerate() {
            let expected = (sequence ^ index as u32)
                .rotate_left(7)
                .wrapping_add(sequence);
            assert_eq!(*word, expected, "corrupt reply");
        }
        self.received += 1;
        if self.next < ROUNDS {
            self.request(block);
        }
        if self.received == ROUNDS {
            drop(self.requests.take().expect("duplicate completion"));
        }
        Ok(())
    }

    fn handle_control(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected main control")
    }
    fn handle_management(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected main management")
    }
    fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

impl ActorTypes for Main {
    type Data = Reply;
    type Control = ();
    type Management = ();
}

impl TroupeActor<Directory> for Main {
    fn new(directory: Directory) -> Self {
        let mut main = Main {
            requests: Some(directory.rotate),
            addresses: [0; IN_FLIGHT],
            next: 0,
            received: 0,
        };
        for slot in 0..IN_FLIGHT {
            let block = Box::new([0; 64]);
            main.addresses[slot] = block.as_ptr() as usize;
            main.request(block);
        }
        main
    }
}

struct Session {
    waker: Arc<WebWaker>,
    inbox: SchedulerFor<Main>,
    main: Main,
}

impl Session {
    fn start() -> Self {
        let waker = Arc::new(WebWaker::new(0));
        let (inbox, main) = Troupe::new_with_waker(Some(waker.clone())).launch(WebWorkers);
        Self { waker, inbox, main }
    }
}

thread_local! {
    static SESSION: RefCell<Session> = RefCell::new(Session::start());
}

#[unsafe(no_mangle)]
pub extern "C" fn dispatch() -> bool {
    SESSION.with_borrow_mut(|Session { waker, inbox, main }| {
        let running = waker.dispatch(inbox, main);
        if !running {
            assert_eq!(main.received, ROUNDS, "early main shutdown");
        }
        running
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn received() -> u32 {
    SESSION.with_borrow(|session| session.main.received)
}
