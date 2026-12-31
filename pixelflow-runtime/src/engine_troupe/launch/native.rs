use super::super::*;
use actor_scheduler::mealy::Step;
use std::time::Duration;

/// How long the driver rests before it offers a full engine the same message again. Draining a
/// ring wakes a run queue's mailbox and not a thread, so the thread has to look.
const FULL_ENGINE_RETRY: Duration = Duration::from_millis(2);

impl<Ops: PlatformOps> Run<Ops> {
    /// Drive the driver on this thread until it stops, and wait until every mailbox has left.
    pub(crate) fn play(mut self) -> Played {
        loop {
            match self.driver.pass() {
                Step::Halted => break,
                Step::Blocked => self.driver.bell.park_timeout(FULL_ENGINE_RETRY),
                Step::Ran | Step::Idle => {}
            }
        }
        self.evict();
        // Every mailbox that sends to the driver holds a sender of this channel, and so does the
        // last of the renderer's to leave. The driver's rings outlive them all, because they are
        // still here in `self`.
        judge(self.quits.iter())
    }
}
