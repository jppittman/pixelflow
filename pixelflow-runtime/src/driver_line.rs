//! How a mailbox reaches the driver, and what the driver learns when one leaves.

use crate::display::messages::{DisplayControl, DisplayData, DisplayMgmt};
use actor_scheduler::mealy::{PortTarget, send_port};
use actor_scheduler::{ActorHandle, Message, TrySendError};
use std::sync::mpsc::Sender;

pub(crate) type DriverMessage = Message<DisplayData, DisplayControl, DisplayMgmt>;

/// A mailbox's own producer of the driver.
///
/// The driver stops when any line drops, so a window cannot stay up without a mailbox it needs.
/// Whoever runs the driver tells the two endings apart by whether [`quit`](Self::quit) came first.
pub(crate) struct DriverLine {
    driver: ActorHandle<DisplayData, DisplayControl, DisplayMgmt>,
    /// Closes when the last line drops.
    quits: Sender<()>,
}

impl DriverLine {
    pub(crate) fn new(
        driver: ActorHandle<DisplayData, DisplayControl, DisplayMgmt>,
        quits: Sender<()>,
    ) -> Self {
        Self { driver, quits }
    }

    /// End the run on purpose.
    pub(crate) fn quit(&self) {
        // Nobody listens once the run has ended, and then there is nothing left to quit.
        self.quits.send(()).ok();
        self.stop();
    }

    /// End the run. Shutdown is a latch and not a message in a ring, so it never waits for room.
    pub(crate) fn stop(&self) {
        send_port(&mut Some(Message::Shutdown), &self.driver);
    }
}

impl Drop for DriverLine {
    fn drop(&mut self) {
        self.stop();
    }
}

impl PortTarget<DriverMessage> for DriverLine {
    fn try_deliver(&self, msg: DriverMessage) -> Result<(), TrySendError<DriverMessage>> {
        self.driver.try_deliver(msg)
    }
}
