//! The actor that owns the window, run by the thread that called `play`, because the OS wants
//! its GUI there.
//!
//! It is an ordinary [`Handler`] in an ordinary [`Node`]. A [`DriverHost`] stands in for the run
//! queue's worker: it runs the mailbox until it is quiet, then [pumps](PlatformOps::pump) the OS
//! for events and gives them to the same handler as messages. Only the pump may wait.
//!
//! The driver never waits for the engine. What the engine has no room for stays in its
//! [`EngineLine`] in order, and no more OS events are read until all of it is delivered. The
//! driver's own lanes are drained throughout, which is what lets every actor that sends to it
//! make progress, the engine included.

use super::messages::{DisplayControl, DisplayData, DisplayEvent, DisplayMgmt, Window};
use super::ops::{DriverOut, PlatformOps, Pump, Refresh};
use super::pacing::Pacing;
use super::window_keeper::{Presented, WindowKeeper};
use crate::api::private::{EngineActorHandle, EngineData};
use crate::driver_line::DriverHandle;
use actor_scheduler::mealy::{Flush, Lane, Node, Step, Wiring, send_port};
use actor_scheduler::{
    Bell, Handler, HandlerError, Mail, MailboxBuilder, Message, SchedulerParams, Stateful,
};
use std::collections::VecDeque;
use std::sync::Arc;

/// Messages between two looks at the OS while the mailbox stays busy.
const BURST: usize = 256;

/// What the driver works with between messages.
pub(crate) struct Desk<Ops> {
    ops: Ops,
    keeper: WindowKeeper,
    pacing: Pacing,
}

impl<Ops: PlatformOps> Desk<Ops> {
    /// Ask `ops` for refreshes, and ask the engine for at most `frame_rate` frames a second.
    pub(crate) fn new(mut ops: Ops, frame_rate: f64) -> Self {
        ops.observe_refresh();
        Self {
            ops,
            keeper: WindowKeeper::new(Ops::FRAMES),
            pacing: Pacing::new(frame_rate),
        }
    }

    /// The engine's request for a frame, if this refresh is due one and there is somewhere to
    /// draw it.
    fn request(&mut self, tick: Refresh) -> Option<EngineData> {
        let target = self.keeper.target()?;
        self.pacing.asks(&tick).then_some(EngineData::VSync {
            target,
            timestamp: tick.timestamp,
            target_timestamp: tick.target_timestamp,
            refresh_interval: tick.refresh_interval,
        })
    }

    /// Account for what the platform reported, and lend a buffer if that makes one due.
    fn close(mut self, out: DriverOut) -> (Self, Said) {
        for event in &out.events {
            if let DisplayEvent::WindowCreated { surface } | DisplayEvent::Resized { surface } =
                event
            {
                self.keeper.observe(*surface);
            }
        }
        for window in out.released {
            self.keeper.rest(window);
        }
        let said = Said {
            events: out.events,
            request: out.refresh.and_then(|tick| self.request(tick)),
            grant: self.keeper.grant(|surface| self.ops.allocate(surface)),
        };
        (self, said)
    }
}

/// What one message made the driver tell the engine, in this order.
pub(crate) struct Said {
    events: Vec<DisplayEvent>,
    request: Option<EngineData>,
    grant: Option<Window>,
}

pub(crate) struct Driver;

impl<Ops: PlatformOps>
    Handler<(Desk<Ops>, DisplayData), (Desk<Ops>, DisplayControl), (Desk<Ops>, DisplayMgmt)>
    for Driver
{
    type Out = (Desk<Ops>, Said);

    fn handle_data(
        &self,
        (mut desk, msg): (Desk<Ops>, DisplayData),
    ) -> Result<Self::Out, HandlerError> {
        let mut out = DriverOut::default();
        match msg {
            DisplayData::Present { window } => {
                if let Presented::Blit(window) = desk.keeper.presented(window)
                    && let Some(window) = desk.ops.present(window)?
                {
                    desk.keeper.rest(window);
                }
            }
            DisplayData::Released(window) => desk.keeper.rest(window),
            DisplayData::Observed(seen) => out = seen,
        }
        Ok(desk.close(out))
    }

    fn handle_control(
        &self,
        (mut desk, msg): (Desk<Ops>, DisplayControl),
    ) -> Result<Self::Out, HandlerError> {
        let mut out = DriverOut::default();
        match msg {
            DisplayControl::FrameAnswered => desk.pacing.answered(),
            DisplayControl::FrameRate(rate) => desk.pacing.limit(rate),
            msg => desk.ops.handle_control(msg, &mut out)?,
        }
        Ok(desk.close(out))
    }

    fn handle_management(
        &self,
        (mut desk, msg): (Desk<Ops>, DisplayMgmt),
    ) -> Result<Self::Out, HandlerError> {
        let mut out = DriverOut::default();
        match msg {
            DisplayMgmt::RequestWindow => desk.keeper.request(),
            msg => desk.ops.handle_management(msg, &mut out)?,
        }
        Ok(desk.close(out))
    }
}

/// The driver's way to the engine.
///
/// It takes everything at once, so a full engine never stops the driver from hearing the
/// messages that would let the engine move. The host reads no OS events while anything waits
/// here, which bounds it by one batch of them and the answers to what the driver was asked
/// meanwhile.
pub(crate) struct EngineLine {
    engine: EngineActorHandle,
    /// Oldest first.
    waiting: VecDeque<EngineData>,
}

impl EngineLine {
    /// Hand the engine what it has room for.
    fn deliver(&mut self) -> Flush {
        while let Some(msg) = self.waiting.pop_front() {
            let mut port = Some(Message::Data(msg));
            match send_port(&mut port, &self.engine) {
                Flush::Done => {}
                Flush::Blocked => {
                    if let Some(Message::Data(msg)) = port {
                        self.waiting.push_front(msg);
                    }
                    return Flush::Blocked;
                }
                // The engine mailbox latched the driver's shutdown as it left.
                Flush::Disconnected => self.waiting.clear(),
            }
        }
        Flush::Done
    }
}

impl Wiring for EngineLine {
    type Out = Said;

    fn flush(&mut self, said: &mut Said) -> Flush {
        self.waiting
            .extend(said.events.drain(..).map(EngineData::FromDriver));
        self.waiting.extend(said.request.take());
        self.waiting
            .extend(said.grant.take().map(EngineData::WindowGranted));
        self.deliver();
        Flush::Done
    }
}

/// The driver's mailbox before it has a platform.
pub(crate) struct DriverMailbox {
    bell: Arc<Bell>,
    lanes: MailboxBuilder<DisplayData, DisplayControl, DisplayMgmt, ()>,
}

impl DriverMailbox {
    /// Give each producer room for `capacity` data messages to whoever answers `bell`.
    pub(crate) fn new(bell: Arc<Bell>, capacity: usize) -> Self {
        let lanes = MailboxBuilder::hosted(Arc::clone(&bell), capacity, SchedulerParams::DEFAULT);
        Self { bell, lanes }
    }

    pub(crate) fn add_producer(&mut self) -> DriverHandle {
        self.lanes.add_producer()
    }

    /// Give the mailbox to the thread that owns the window. `engine` hears what it has to say.
    pub(crate) fn host<Ops: PlatformOps>(
        self,
        desk: Desk<Ops>,
        engine: EngineActorHandle,
    ) -> DriverHost<Ops> {
        let line = EngineLine {
            engine,
            waiting: VecDeque::new(),
        };
        DriverHost {
            bell: self.bell,
            node: Node::new(Stateful::new(Driver, desk), self.lanes.mail(), line),
            seen: DriverOut::default(),
        }
    }
}

/// The driver with what it keeps between messages.
type Machine<Ops> = Stateful<Driver, Desk<Ops>, DisplayData, DisplayControl, DisplayMgmt>;

/// The driver's mailbox, in the hands of the thread that may touch the window.
pub(crate) struct DriverHost<Ops: PlatformOps> {
    pub(crate) bell: Arc<Bell>,
    node: Node<Machine<Ops>, EngineLine, Mail<DisplayData, DisplayControl, DisplayMgmt>>,
    /// Reused, so a pass over a quiet OS allocates nothing.
    seen: DriverOut,
}

impl<Ops: PlatformOps> DriverHost<Ops> {
    /// Run the mailbox, then give the driver what the OS has for it.
    ///
    /// [`Step::Ran`] means there is more to do at once, and [`Step::Blocked`] that the engine is
    /// full and nothing says when it no longer is.
    pub(crate) fn pass(&mut self) -> Step {
        if !self.bell.answer() {
            return Step::Halted;
        }
        let mut step = Step::Ran;
        for _ in 0..BURST {
            step = self.node.poll();
            if step != Step::Ran {
                break;
            }
        }
        if step == Step::Halted {
            return step;
        }

        let (driver, line) = self.node.parts();
        if line.deliver() == Flush::Blocked {
            // An engine that is stuck behind its application notices only when something wakes
            // it, and no refresh is read until this is delivered.
            line.engine.waker().wake();
            return match step {
                Step::Ran => Step::Ran,
                _ => Step::Blocked,
            };
        }
        // The mailbox was empty after the answer, and nobody has rung since. Whoever rings next
        // finds the bell quiet and ends the wait.
        let pump = if step == Step::Idle && !self.bell.is_rung() {
            Pump::Wait(&self.bell)
        } else {
            Pump::Look
        };
        driver
            .state_mut()
            .ops
            .pump(pump, &mut self.seen)
            .unwrap_or_else(|e| panic!("the display failed: {e}"));
        // The driver is also the engine's clock. A mailbox has none, and on a refresh the engine
        // notices an application that has stopped listening.
        if self.seen.refresh.is_some() {
            line.engine.waker().wake();
        }
        self.report();
        step
    }

    /// Tell the driver what the pump saw. Events go in one message, so a burst of resizes
    /// allocates once.
    fn report(&mut self) {
        let seen = DriverOut {
            refresh: self.seen.refresh.take(),
            events: std::mem::take(&mut self.seen.events),
            released: Vec::new(),
        };
        if seen.refresh.is_some() || !seen.events.is_empty() {
            self.node.hear(Lane::Data(DisplayData::Observed(seen)));
        }
        for window in self.seen.released.drain(..) {
            self.node.hear(Lane::Data(DisplayData::Released(window)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::private::EngineControl;
    use crate::api::public::{AppManagement, WindowDescriptor};
    use crate::display::messages::{Surface, WindowId};
    use crate::geometry::{LogicalSize, PhysicalSize};
    use crate::pixel::PlatformFrame;
    use actor_scheduler::HandlerResult;
    use actor_scheduler::mealy::{Inbox, Transducer};
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::time::{Duration, Instant};

    const ID: WindowId = WindowId::PRIMARY;

    /// A platform a test plays: it reports a surface twice as dense as it is asked for, has an
    /// event for every key pressed, and is finished with a frame as soon as it is shown.
    struct Fake<const FRAMES: usize> {
        keys: Receiver<char>,
        allocated: Sender<PhysicalSize>,
        /// Whether the last pump was told that it may wait.
        waited: bool,
        /// Rung by showing a frame, as a sender on another thread might.
        rung: Option<Arc<Bell>>,
    }

    impl<const N: usize> Fake<N> {
        fn new() -> (Self, Sender<char>, Receiver<PhysicalSize>) {
            let (keyboard, keys) = channel();
            let (allocated, allocations) = channel();
            let fake = Self {
                keys,
                allocated,
                waited: false,
                rung: None,
            };
            (fake, keyboard, allocations)
        }
    }

    fn surface(logical: LogicalSize) -> Surface {
        Surface::from_logical(ID, logical, 2.0)
    }

    impl<const N: usize> PlatformOps for Fake<N> {
        const FRAMES: usize = N;
        fn allocate(&mut self, surface: &Surface) -> PlatformFrame {
            self.allocated.send(surface.physical).expect("the test");
            crate::testing::frame(surface.physical.width(), surface.physical.height())
        }
        fn present(&mut self, window: Window) -> Result<Option<Window>, HandlerError> {
            if let Some(bell) = &self.rung {
                bell.ring();
            }
            Ok(Some(window))
        }
        fn handle_control(&mut self, msg: DisplayControl, out: &mut DriverOut) -> HandlerResult {
            if let DisplayControl::SetSize { size, .. } = msg {
                out.event(DisplayEvent::Resized {
                    surface: surface(size),
                });
            }
            Ok(())
        }
        fn handle_management(&mut self, msg: DisplayMgmt, out: &mut DriverOut) -> HandlerResult {
            if let DisplayMgmt::Create { settings } = msg {
                out.event(DisplayEvent::WindowCreated {
                    surface: surface(settings.size),
                });
            }
            Ok(())
        }
        fn pump(&mut self, pump: Pump<'_>, out: &mut DriverOut) -> HandlerResult {
            self.waited = matches!(pump, Pump::Wait(_));
            for key in self.keys.try_iter() {
                out.event(DisplayEvent::PasteData {
                    selection: crate::input::Selection::Primary,
                    text: key.into(),
                });
            }
            Ok(())
        }
    }

    fn machine<const N: usize>(frame_rate: f64) -> (Machine<Fake<N>>, Receiver<PhysicalSize>) {
        let (ops, _, allocations) = Fake::new();
        let machine = Stateful::new(Driver, Desk::new(ops, frame_rate));
        (machine, allocations)
    }

    fn create(width: u32, height: u32) -> Lane<DisplayControl, DisplayMgmt, DisplayData> {
        Lane::Management(DisplayMgmt::Create {
            settings: WindowDescriptor {
                size: LogicalSize::new(width, height),
                ..Default::default()
            },
        })
    }

    const REQUEST: Lane<DisplayControl, DisplayMgmt, DisplayData> =
        Lane::Management(DisplayMgmt::RequestWindow);

    #[test]
    fn refreshes_become_frame_requests_at_the_limit_and_only_for_a_window() {
        let (mut driver, _allocations) = machine::<1>(60.);
        let interval = Duration::from_secs_f64(1. / 120.);
        let start = Instant::now();
        let refresh = |index| {
            let timestamp = start + interval * index;
            Lane::Data(DisplayData::Observed(DriverOut {
                refresh: Some(Refresh {
                    timestamp,
                    refresh_interval: interval,
                    target_timestamp: timestamp + interval,
                }),
                ..Default::default()
            }))
        };
        assert!(driver.step(refresh(0)).unwrap().request.is_none());
        driver.step(create(20, 10)).unwrap();
        for index in 0..480 {
            match driver.step(refresh(index)).unwrap().request {
                Some(EngineData::VSync {
                    target, timestamp, ..
                }) => {
                    assert_eq!(index % 2, 0);
                    assert_eq!(target.surface.physical.width(), 40);
                    assert_eq!(timestamp, start + interval * index);
                    driver
                        .step(Lane::Control(DisplayControl::FrameAnswered))
                        .unwrap();
                }
                Some(other) => panic!("a refresh asked for {other:?}"),
                None => assert_eq!(index % 2, 1),
            }
        }
    }

    #[test]
    fn a_frame_rate_message_changes_how_many_refreshes_ask() {
        let (mut driver, _allocations) = machine::<1>(30.);
        driver.step(create(20, 10)).unwrap();
        let interval = Duration::from_secs_f64(1. / 120.);
        let start = Instant::now();
        let asked = |driver: &mut Machine<Fake<1>>, refreshes: std::ops::Range<u32>| {
            let mut requests = 0;
            for index in refreshes {
                let timestamp = start + interval * index;
                let seen = DriverOut {
                    refresh: Some(Refresh {
                        timestamp,
                        refresh_interval: interval,
                        target_timestamp: timestamp + interval,
                    }),
                    ..Default::default()
                };
                let said = driver
                    .step(Lane::Data(DisplayData::Observed(seen)))
                    .unwrap();
                if said.request.is_some() {
                    requests += 1;
                    driver
                        .step(Lane::Control(DisplayControl::FrameAnswered))
                        .unwrap();
                }
            }
            requests
        };
        assert_eq!(asked(&mut driver, 0..120), 30);
        driver
            .step(Lane::Control(DisplayControl::FrameRate(60.)))
            .unwrap();
        assert_eq!(asked(&mut driver, 120..240), 60);
    }

    /// Frames cost memory at the lattice, so a drag allocates once it is drawn into and at the
    /// size it has by then.
    fn frames_are_made_when_wanted<const N: usize>() {
        let (mut driver, allocations) = machine::<N>(60.);
        driver.step(create(40, 30)).unwrap();
        assert_eq!(allocations.try_iter().count(), 0, "nobody has asked");
        assert!(driver.step(REQUEST).unwrap().grant.is_some());
        assert_eq!(
            allocations.try_iter().collect::<Vec<_>>(),
            vec![PhysicalSize::new(80, 60); N]
        );
        for size in [(45, 25), (50, 20)] {
            let size = LogicalSize::new(size.0, size.1);
            driver
                .step(Lane::Control(DisplayControl::SetSize { id: ID, size }))
                .unwrap();
        }
        assert_eq!(allocations.try_iter().count(), 0, "nobody has asked again");
        assert!(driver.step(REQUEST).unwrap().grant.is_some());
        assert_eq!(
            allocations.try_iter().collect::<Vec<_>>(),
            vec![PhysicalSize::new(100, 40); N]
        );
    }

    #[test]
    fn frames_are_made_for_the_size_somebody_draws_at() {
        frames_are_made_when_wanted::<1>();
        frames_are_made_when_wanted::<2>();
        frames_are_made_when_wanted::<3>();
    }

    #[test]
    fn a_waiting_renderer_gets_the_frame_that_was_just_shown() {
        let (mut driver, _allocations) = machine::<1>(60.);
        driver.step(create(4, 4)).unwrap();
        let window = driver.step(REQUEST).unwrap().grant.expect("one is free");
        assert!(driver.step(REQUEST).unwrap().grant.is_none());
        let shown = driver
            .step(Lane::Data(DisplayData::Present { window }))
            .unwrap();
        assert!(shown.grant.is_some());
    }

    fn engine_mailbox(
        capacity: usize,
    ) -> MailboxBuilder<EngineData, EngineControl, AppManagement, ()> {
        let bell = Arc::new(Bell::new(None));
        MailboxBuilder::hosted(bell, capacity, SchedulerParams::DEFAULT)
    }

    /// A renderer that waits for a buffer must not wait for the frame before it to be shown,
    /// also when the driver was idle in between.
    #[test]
    fn a_request_is_granted_the_spare_before_the_frame_that_came_with_it_is_shown() {
        let mut engine = engine_mailbox(8);
        let (ops, _keyboard, _allocations) = Fake::<2>::new();
        let mut mailbox = DriverMailbox::new(Arc::new(Bell::new(None)), 8);
        let commands = mailbox.add_producer();
        let mut driver = mailbox.host(Desk::new(ops, 60.), engine.add_producer());
        let mut engine = engine.mail();
        let mut granted = || {
            let mut grants = Vec::new();
            while let Ok(msg) = engine.take() {
                if let Lane::Data(EngineData::WindowGranted(window)) = msg {
                    grants.push(window);
                }
            }
            grants
        };
        let send = |msg| commands.send(msg).expect("the driver is here");
        let create = DisplayMgmt::Create {
            settings: WindowDescriptor::default(),
        };
        send(Message::Management(create));
        send(Message::Management(DisplayMgmt::RequestWindow));
        assert_eq!(driver.pass(), Step::Idle);
        let mut held = granted().pop().expect("a buffer is free");

        for _ in 0..3 {
            send(Message::Control(DisplayControl::FrameAnswered));
            assert_eq!(driver.pass(), Step::Idle);
            send(Message::Data(DisplayData::Present { window: held }));
            send(Message::Management(DisplayMgmt::RequestWindow));
            assert_eq!(driver.node.poll(), Step::Ran);
            held = granted().pop().expect("the spare, before the frame");
            assert_eq!(driver.pass(), Step::Idle);
        }
    }

    #[test]
    fn a_full_engine_delays_events_without_holding_the_driver_or_reordering_them() {
        let mut engine = engine_mailbox(2);
        let (ops, keyboard, _allocations) = Fake::<1>::new();
        let mut mailbox = DriverMailbox::new(Arc::new(Bell::new(None)), 2);
        let commands = mailbox.add_producer();
        let mut driver = mailbox.host(Desk::new(ops, 60.), engine.add_producer());
        let mut engine = engine.mail();
        let press = |keys: &str| {
            keys.chars()
                .for_each(|key| keyboard.send(key).expect("ops"))
        };

        press("abcde");
        assert_eq!(driver.pass(), Step::Idle);
        press("f");
        for _ in 0..3 {
            commands
                .send(Message::Control(DisplayControl::Bell))
                .expect("the driver still takes commands");
            assert_eq!(driver.pass(), Step::Blocked);
        }
        let mut heard = String::new();
        while heard.len() < 6 {
            while let Ok(msg) = engine.take() {
                if let Lane::Data(EngineData::FromDriver(DisplayEvent::PasteData {
                    text, ..
                })) = msg
                {
                    heard.push_str(&text);
                }
            }
            driver.pass();
        }
        assert_eq!(heard, "abcdef");
    }

    /// Waiting with a message in the mailbox, or after a ring, would leave work until the OS has
    /// something to say.
    #[test]
    fn the_pump_waits_only_with_nothing_left_to_do() {
        let bell = Arc::new(Bell::new(None));
        let (mut ops, _keyboard, _allocations) = Fake::<1>::new();
        ops.rung = Some(Arc::clone(&bell));
        let mut mailbox = DriverMailbox::new(bell, BURST + 1);
        let commands = mailbox.add_producer();
        let mut engine = engine_mailbox(8);
        let mut driver = mailbox.host(Desk::new(ops, 60.), engine.add_producer());
        let mut engine = engine.mail();
        let mut pass = || {
            let step = driver.pass();
            (step, driver.node.parts().0.state_mut().ops.waited)
        };
        let send = |msg| commands.send(msg).expect("the driver is here");

        for _ in 0..=BURST {
            send(Message::Data(DisplayData::Observed(DriverOut::default())));
        }
        assert_eq!(pass(), (Step::Ran, false), "a message is left");
        assert_eq!(pass(), (Step::Idle, true));

        send(Message::Management(DisplayMgmt::Create {
            settings: WindowDescriptor::default(),
        }));
        send(Message::Management(DisplayMgmt::RequestWindow));
        assert_eq!(pass(), (Step::Idle, true));
        let window = std::iter::from_fn(|| engine.take().ok())
            .find_map(|msg| match msg {
                Lane::Data(EngineData::WindowGranted(window)) => Some(window),
                _ => None,
            })
            .expect("a buffer is free");
        send(Message::Data(DisplayData::Present { window }));
        assert_eq!(pass(), (Step::Idle, false), "rung during the pass");
        assert_eq!(pass(), (Step::Idle, true));
    }

    #[test]
    fn a_shutdown_ends_the_pass_before_anything_else_is_heard() {
        let mut mailbox = DriverMailbox::new(Arc::new(Bell::new(None)), 2);
        let commands = mailbox.add_producer();
        let (ops, _keyboard, _allocations) = Fake::<1>::new();
        let engine = engine_mailbox(2).add_producer();
        let mut driver = mailbox.host(Desk::new(ops, 60.), engine);
        commands.send(Message::Shutdown).expect("always fits");
        assert_eq!(driver.pass(), Step::Halted);
    }
}
