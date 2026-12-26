//! The public contract of `Transducer::on_some` and the `PortTarget` for `mpsc::Sender`.
use actor_scheduler::mealy::{PortTarget, Transducer};
use actor_scheduler::{HandlerError, TrySendError};
use std::sync::mpsc;

/// Adds each input to a running total and emits the total so far.
#[derive(Default)]
struct RunningTotal(u32);

impl Transducer for RunningTotal {
    type Input = u32;
    type Output = u32;
    fn step(&mut self, input: u32) -> Result<u32, HandlerError> {
        self.0 += input;
        Ok(self.0)
    }
}

#[test]
fn on_some_emits_the_machines_output_for_a_present_input() {
    let mut machine = RunningTotal::default().on_some();
    assert_eq!(machine.step(Some(3)).unwrap(), Some(3));
    assert_eq!(machine.step(Some(4)).unwrap(), Some(7));
}

#[test]
fn on_some_emits_nothing_and_leaves_state_untouched_for_an_absent_input() {
    let mut machine = RunningTotal::default().on_some();
    assert_eq!(machine.step(Some(3)).unwrap(), Some(3));
    assert_eq!(machine.step(None).unwrap(), None);
    assert_eq!(machine.step(Some(1)).unwrap(), Some(4));
}

#[test]
fn mpsc_sender_delivers_the_message_to_its_receiver() {
    let (tx, rx) = mpsc::channel();
    assert!(tx.try_deliver(9u32).is_ok());
    assert_eq!(rx.try_recv(), Ok(9));
}

#[test]
fn mpsc_sender_hands_the_message_back_as_disconnected_when_the_receiver_is_gone() {
    let (tx, rx) = mpsc::channel();
    drop(rx);
    assert!(matches!(
        tx.try_deliver(9u32),
        Err(TrySendError::Disconnected(9))
    ));
}
