//! Drive the scheduler only when the event loop has a pending callback.
use actor_scheduler::{
    Actor, ActorBuilder, ActorScheduler, ActorStatus, HandlerError, HandlerResult, Message,
    SchedulerParams, SystemStatus, WakeHandler,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[derive(Default)]
struct EventLoop(AtomicBool);

impl WakeHandler for EventLoop {
    fn wake(&self) {
        self.0.store(true, Ordering::Release);
    }
}

impl EventLoop {
    fn take(&self) -> bool {
        self.0.swap(false, Ordering::AcqRel)
    }
}

#[derive(Default)]
struct Recorder {
    data: Vec<u32>,
    busy_once: bool,
}

impl Actor<u32, (), ()> for Recorder {
    fn handle_data(&mut self, value: u32) -> HandlerResult {
        self.data.push(value);
        Ok(())
    }
    fn handle_control(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected control message")
    }
    fn handle_management(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected management message")
    }
    fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
        if std::mem::take(&mut self.busy_once) {
            return Ok(ActorStatus::Busy);
        }
        Ok(ActorStatus::Idle)
    }
}

#[test]
fn one_coalesced_wake_drains_multiple_bursts_and_then_goes_quiet() {
    let events = Arc::new(EventLoop::default());
    let (tx, mut scheduler) = ActorScheduler::new_with_wake_handler(2, 8, Some(events.clone()));
    let mut actor = Recorder::default();
    for value in 0..5 {
        tx.send(Message::Data(value)).unwrap();
    }
    for count in [2, 4, 5] {
        assert!(
            events.take(),
            "missing callback for burst ending at {count}"
        );
        assert!(scheduler.dispatch(&mut actor).is_continue());
        assert_eq!(actor.data.len(), count);
    }
    assert_eq!(actor.data, [0, 1, 2, 3, 4]);
    assert!(!events.take(), "idle actors must not spin");
    std::thread::spawn(move || drop(tx)).join().unwrap();
    assert!(events.take(), "last sender must wake an idle callback");
    assert!(scheduler.dispatch(&mut actor).is_break());
}

#[test]
fn busy_without_input_schedules_a_follow_up_and_shutdown_preempts_data() {
    let events = Arc::new(EventLoop::default());
    let (tx, mut scheduler) = ActorScheduler::new_with_wake_handler(2, 8, Some(events.clone()));
    let mut actor = Recorder {
        busy_once: true,
        ..Recorder::default()
    };
    assert!(scheduler.dispatch(&mut actor).is_continue());
    assert!(events.take());
    assert!(scheduler.dispatch(&mut actor).is_continue());
    assert!(!events.take());

    tx.send(Message::Data(42)).unwrap();
    tx.send(Message::Shutdown).unwrap();
    assert!(events.take());
    assert!(scheduler.dispatch(&mut actor).is_break());
    assert!(actor.data.is_empty());
    drop(tx);
    assert!(!events.take());
}

#[test]
fn final_disconnect_does_not_strand_a_partial_burst() {
    let events = Arc::new(EventLoop::default());
    let (tx, mut scheduler) = ActorScheduler::new_with_wake_handler(1, 4, Some(events.clone()));
    let mut actor = Recorder::default();
    tx.send(Message::Data(7)).unwrap();
    tx.send(Message::Data(8)).unwrap();
    assert!(events.take());
    assert!(scheduler.dispatch(&mut actor).is_continue());
    drop(tx);
    assert!(events.take());
    assert!(scheduler.dispatch(&mut actor).is_continue());
    assert!(events.take());
    assert!(scheduler.dispatch(&mut actor).is_break());
    assert_eq!(actor.data, [7, 8]);
    assert!(!events.take());
}

#[test]
fn disconnect_coalesced_with_the_only_message_still_finishes() {
    let events = Arc::new(EventLoop::default());
    let (tx, mut scheduler) = ActorScheduler::new_with_wake_handler(4, 8, Some(events.clone()));
    let mut actor = Recorder::default();
    tx.send(Message::Data(7)).unwrap();
    drop(tx);
    assert!(events.take());
    assert!(scheduler.dispatch(&mut actor).is_continue());
    assert_eq!(actor.data, [7]);
    assert!(
        events.take(),
        "a short last batch still needs a disconnect check"
    );
    assert!(scheduler.dispatch(&mut actor).is_break());
}

#[derive(Default)]
struct LaneCounter {
    control: usize,
}

impl Actor<(), u32, u32> for LaneCounter {
    fn handle_data(&mut self, (): ()) -> HandlerResult {
        Ok(())
    }
    fn handle_control(&mut self, _: u32) -> HandlerResult {
        self.control += 1;
        Ok(())
    }
    fn handle_management(&mut self, _: u32) -> HandlerResult {
        Ok(())
    }
    fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

/// Lanes whose Control ring holds two messages, drained one per half-burst.
fn two_message_bursts() -> SchedulerParams {
    SchedulerParams {
        control_mgmt_buffer_size: 2,
        control_burst_multiplier: 1,
        ..SchedulerParams::DEFAULT
    }
}

#[test]
fn control_backlog_past_one_burst_requests_another_callback() {
    let events = Arc::new(EventLoop::default());
    let mut builder = ActorBuilder::new_with_params(8, Some(events.clone()), two_message_bursts());
    let tx = builder.add_producer();
    let mut scheduler = builder.build();
    let mut actor = LaneCounter::default();
    for value in 0..2 {
        tx.send(Message::Control(value)).unwrap();
    }
    assert!(events.take());
    assert!(scheduler.dispatch(&mut actor).is_continue());
    assert_eq!(actor.control, 2);
    assert!(
        events.take(),
        "control backlog must keep the callback armed"
    );
}
