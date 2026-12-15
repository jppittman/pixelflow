//! Both launch paths construct actors where they run, including non-Send state.
use actor_scheduler::{
    Actor, ActorStatus, ActorTypes, HandlerError, HandlerResult, Message, SystemStatus,
    TroupeActor, troupe,
};
use std::{
    rc::Rc,
    thread::{self, ThreadId},
};

troupe! {
    main: Receiver [main],
    left: Sender,
    right: Sender,
}

struct Sender;
impl ActorTypes for Sender {
    type Data = ();
    type Control = ();
    type Management = ();
}

impl TroupeActor<Directory> for Sender {
    fn new(dir: Directory) -> Self {
        dir.main
            .send(Message::Data(thread::current().id()))
            .expect("main receiver gone");
        Self
    }
}

impl Actor<(), (), ()> for Sender {
    fn handle_data(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected data")
    }
    fn handle_control(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected control")
    }
    fn handle_management(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected management")
    }
    fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

struct Receiver {
    owner: Rc<ThreadId>,
    senders: Vec<ThreadId>,
}

impl ActorTypes for Receiver {
    type Data = ThreadId;
    type Control = ();
    type Management = ();
}

impl TroupeActor<Directory> for Receiver {
    fn new(_: Directory) -> Self {
        Self {
            owner: Rc::new(thread::current().id()),
            senders: Vec::new(),
        }
    }
}

impl Actor<ThreadId, (), ()> for Receiver {
    fn handle_data(&mut self, sender: ThreadId) -> HandlerResult {
        assert_eq!(*self.owner, thread::current().id());
        assert_ne!(*self.owner, sender);
        assert!(!self.senders.contains(&sender));
        self.senders.push(sender);
        Ok(())
    }
    fn handle_control(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected control")
    }
    fn handle_management(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected management")
    }
    fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

#[test]
fn launch_returns_the_main_actor_and_drains_both_worker_directories() {
    thread::scope(|scope| {
        let (mut inbox, mut actor) = Troupe::new().launch(scope);
        assert_eq!(*actor.owner, thread::current().id());
        assert!(actor.senders.is_empty());
        inbox.run(&mut actor);
        assert_eq!(actor.senders.len(), 2);
    });
}

#[test]
fn play_joins_the_same_topology() {
    Troupe::new().play().expect("scoped troupe failed");
}
