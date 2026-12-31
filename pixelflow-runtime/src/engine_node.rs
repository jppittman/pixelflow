//! The engine as mailboxes on the shared run queue.
//!
//! [`EngineCore`] keeps no state, so it runs as two: one hears the driver and one hears the
//! application. The first waits for the application and the second for the driver. As one
//! mailbox it could wait for the application while the application waited for it.

use crate::api::private::{EngineControl, EngineData};
use crate::api::public::{AppData, AppManagement, EngineEvent, EngineEventData};
use crate::coordinator_node::CoordinatorData;
use crate::driver_line::DriverLine;
use crate::engine_core::{EngineCore, EngineOut};
use actor_scheduler::mealy::{Flush, Lane, PortTarget, Transducer, Wiring, all, send_port};
use actor_scheduler::{GreenSender, Handler, HandlerError, MailboxBuilder, TrySendError};
use pixelflow_graphics::render::scene::Scene;
use std::cell::Cell;
use std::time::{Duration, Instant};

pub(crate) type EngineInput = Lane<EngineControl, AppManagement, EngineData>;

/// One of the engine's two mailboxes, before it runs.
pub(crate) type EngineMailbox = MailboxBuilder<EngineData, EngineControl, AppManagement>;

impl Transducer for EngineCore {
    type Input = EngineInput;
    type Output = EngineOut;

    fn step(&mut self, input: EngineInput) -> Result<EngineOut, HandlerError> {
        match input {
            Lane::Control(ctrl) => self.handle_control(ctrl),
            Lane::Management(mgmt) => self.handle_management(mgmt),
            Lane::Data(data) => self.handle_data(data),
        }
    }
}

/// The engine with an application in its mailbox. The application answers in the same step.
pub(crate) struct Hosted<T>(pub(crate) T);

impl<T> Transducer for Hosted<T>
where
    T: Transducer<Input = EngineEvent, Output = Option<Scene>>,
{
    type Input = EngineInput;
    type Output = EngineOut;

    fn step(&mut self, input: EngineInput) -> Result<EngineOut, HandlerError> {
        let mut out = EngineCore.step(input)?;
        let Some(event) = out.app.take() else {
            return Ok(out);
        };
        let requested = match &event {
            EngineEvent::Data(EngineEventData::RequestFrame { target, .. }) => Some(*target),
            _ => None,
        };
        let scene = self.0.step(event)?;
        let Some(target) = requested else {
            assert!(scene.is_none(), "scene returned outside a frame request");
            return Ok(out);
        };
        let reply = scene.map_or(AppData::Skipped, |scene| AppData::RenderFrame {
            target,
            scene,
        });
        let answer = EngineCore.handle_data(EngineData::FromApp(reply))?;
        out.driver = answer.driver;
        // Submitting a scene does all that the tick's nudge would have.
        out.coordinator = answer.coordinator.or(out.coordinator);
        Ok(out)
    }
}

/// How long an application may have no room for an event, which is about as long as
/// `ActorHandle::send` would wait for it.
const APP_PATIENCE: Duration = Duration::from_secs(3);

/// An application's port, which counts as gone once it has been full for [`APP_PATIENCE`].
///
/// A full port is offered its event again when the driver sees a refresh, so a window whose
/// application has stopped listening cannot outlive its patience.
pub(crate) struct Patient<App> {
    app: App,
    full_since: Cell<Option<Instant>>,
}

impl<App> Patient<App> {
    pub(crate) fn new(app: App) -> Self {
        Self {
            app,
            full_since: Cell::new(None),
        }
    }
}

impl<App: PortTarget<EngineEvent>> PortTarget<EngineEvent> for Patient<App> {
    fn try_deliver(&self, event: EngineEvent) -> Result<(), TrySendError<EngineEvent>> {
        let since = self.full_since.take();
        match self.app.try_deliver(event) {
            Err(TrySendError::Full(event)) => {
                let since = since.unwrap_or_else(Instant::now);
                if since.elapsed() >= APP_PATIENCE {
                    log::error!("the application took no event for {APP_PATIENCE:?}");
                    return Err(TrySendError::Disconnected(event));
                }
                self.full_since.set(Some(since));
                Err(TrySendError::Full(event))
            }
            heard => heard,
        }
    }
}

/// Where an [`EngineOut`] goes.
pub(crate) struct EngineWiring<App> {
    pub(crate) app: App,
    pub(crate) coordinator: GreenSender<CoordinatorData>,
    pub(crate) driver: DriverLine,
}

impl<App> EngineWiring<App> {
    /// The same edges, with `app` hearing the events.
    pub(crate) fn for_app<Other>(self, app: Other) -> EngineWiring<Other> {
        EngineWiring {
            app,
            coordinator: self.coordinator,
            driver: self.driver,
        }
    }
}

impl<App: PortTarget<EngineEvent>> Wiring for EngineWiring<App> {
    type Out = EngineOut;

    /// `quit` waits for `app`, because the application hears that the window is closing before
    /// anything closes. An application that has left ends the run. That is never a quit, not even
    /// when the event it missed was the window closing.
    fn flush(&mut self, out: &mut EngineOut) -> Flush {
        let mut app = send_port(&mut out.app, &self.app);
        if app == Flush::Disconnected {
            out.app = None;
            out.quit = false;
            self.driver.stop();
            app = Flush::Done;
        }
        if app == Flush::Done && std::mem::take(&mut out.quit) {
            self.driver.quit();
        }
        all([
            app,
            send_port(&mut out.driver, &self.driver),
            send_port(&mut out.coordinator, &self.coordinator),
        ])
    }
}

/// The application port of a mailbox that has no events to pass on.
pub(crate) struct NoApp;

impl PortTarget<EngineEvent> for NoApp {
    fn try_deliver(&self, event: EngineEvent) -> Result<(), TrySendError<EngineEvent>> {
        panic!("no application is behind this mailbox to hear {event:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display::messages::{
        DisplayControl, DisplayData, DisplayEvent, DisplayMgmt, FrameTarget, Generation, Surface,
        WindowId,
    };
    use crate::driver_line::DriverMessage;
    use crate::geometry::{LogicalSize, PhysicalSize};
    use actor_scheduler::mealy::{Inbox, Node, Step};
    use actor_scheduler::spsc::{SpscReceiver, SpscSender, spsc_channel};
    use actor_scheduler::{Bell, Mail, MailboxBuilder, Message, Run, RunQueue, SchedulerParams};
    use std::sync::Arc;
    use std::sync::mpsc::{Receiver, channel};
    use std::time::{Duration, Instant};

    const TARGET: FrameTarget = FrameTarget {
        surface: Surface {
            id: WindowId::PRIMARY,
            logical: LogicalSize::new(8, 8),
            physical: PhysicalSize::new(8, 8),
            scale: 1.0,
        },
        generation: Generation::NONE,
    };

    fn tick() -> EngineInput {
        let now = Instant::now();
        Lane::Data(EngineData::VSync {
            target: TARGET,
            timestamp: now,
            target_timestamp: now,
            refresh_interval: Duration::from_millis(16),
        })
    }

    struct Answers<F>(F);
    impl<F: FnMut(EngineEvent) -> Option<Scene>> Transducer for Answers<F> {
        type Input = EngineEvent;
        type Output = Option<Scene>;
        fn step(&mut self, event: EngineEvent) -> Result<Self::Output, HandlerError> {
            Ok((self.0)(event))
        }
    }

    fn answers_the_request(driver: &Option<DriverMessage>) -> bool {
        matches!(
            driver,
            Some(Message::Control(DisplayControl::FrameAnswered))
        )
    }

    #[test]
    fn a_hosted_scene_is_submitted_for_the_drawable_that_was_requested() {
        let mut engine = Hosted(Answers(|_| Some(crate::testing::black_scene([8, 8]))));
        let out = engine.step(tick()).unwrap();
        assert!(matches!(
            out.coordinator,
            Some(CoordinatorData::SubmitFor(generation, _)) if generation == TARGET.generation
        ));
        assert!(answers_the_request(&out.driver));
        assert!(out.app.is_none());
    }

    #[test]
    fn a_skipped_frame_answers_the_request_and_still_nudges_the_coordinator() {
        let out = Hosted(Answers(|_| None)).step(tick()).unwrap();
        assert!(answers_the_request(&out.driver));
        assert!(matches!(out.coordinator, Some(CoordinatorData::Advance)));
    }

    #[test]
    #[should_panic(expected = "scene returned outside a frame request")]
    fn a_hosted_scene_nobody_asked_for_is_an_error() {
        let mut engine = Hosted(Answers(|_| Some(crate::testing::black_scene([8, 8]))));
        engine
            .step(Lane::Data(EngineData::FromDriver(
                DisplayEvent::FocusGained {
                    id: WindowId::PRIMARY,
                },
            )))
            .unwrap();
    }

    /// An engine mailbox stepped by hand, with rings of two.
    struct Rig {
        node: Box<dyn Run>,
        input: SpscSender<EngineData>,
        control: SpscSender<EngineControl>,
        app: SpscReceiver<EngineEvent>,
        coordinator: SpscReceiver<CoordinatorData>,
        /// Rings, and says when the driver is to stop.
        driver: Arc<Bell>,
        to_driver: Mail<DisplayData, DisplayControl, DisplayMgmt>,
        quits: Receiver<()>,
    }

    impl Rig {
        fn new() -> Self {
            let (input, data) = spsc_channel(16);
            let (control, commands) = spsc_channel(2);
            let (to_app, app) = spsc_channel(2);
            let (to_coordinator, coordinator) = spsc_channel(2);
            let bell = Arc::new(Bell::new(None));
            let mut driver = MailboxBuilder::<DisplayData, DisplayControl, DisplayMgmt, ()>::hosted(
                Arc::clone(&bell),
                2,
                SchedulerParams::DEFAULT,
            );
            let (asked, quits) = channel();
            let wiring = EngineWiring {
                app: to_app,
                coordinator: GreenSender::new(to_coordinator, RunQueue::shared().place().waker()),
                driver: DriverLine::new(driver.add_producer(), asked),
            };
            let lanes = actor_scheduler::mealy::Lanes {
                control: commands,
                management: spsc_channel(1).1,
                data,
            };
            Self {
                node: Box::new(Node::new(
                    EngineCore,
                    lanes.by_priority(SchedulerParams::DEFAULT),
                    wiring,
                )),
                input,
                control,
                app,
                coordinator,
                driver: bell,
                to_driver: driver.mail(),
                quits,
            }
        }

        fn feed(&mut self, event: DisplayEvent) {
            self.input
                .try_send(EngineData::FromDriver(event))
                .expect("the input ring has room");
        }

        fn driver_stopped(&self) -> bool {
            !self.driver.answer()
        }
    }

    const ID: WindowId = WindowId::PRIMARY;

    #[test]
    fn quitting_waits_until_a_full_application_has_heard_that_the_window_closes() {
        let mut rig = Rig::new();
        rig.feed(DisplayEvent::FocusGained { id: ID });
        rig.feed(DisplayEvent::FocusLost { id: ID });
        rig.feed(DisplayEvent::CloseRequested { id: ID });
        for _ in 0..3 {
            assert_eq!(rig.node.poll(), Step::Ran);
        }
        assert_eq!(rig.node.poll(), Step::Blocked);
        assert!(
            rig.quits.try_recv().is_err(),
            "the application has not heard"
        );
        assert!(!rig.driver_stopped());

        rig.app.try_recv().expect("the first event");
        assert_eq!(rig.node.poll(), Step::Idle);
        rig.app.try_recv().expect("the second event");
        assert!(matches!(
            rig.app.try_recv(),
            Ok(EngineEvent::Control(
                crate::api::public::EngineEventControl::CloseRequested
            ))
        ));
        assert_eq!(rig.quits.try_recv(), Ok(()));
        assert!(rig.driver_stopped());
    }

    #[test]
    fn a_quit_on_the_control_lane_ends_the_run_on_purpose() {
        let mut rig = Rig::new();
        rig.control
            .try_send(EngineControl::Quit)
            .expect("the control ring has room");
        assert!(!rig.driver_stopped());
        assert_eq!(rig.node.poll(), Step::Ran);
        assert_eq!(rig.quits.try_recv(), Ok(()));
        assert!(rig.driver_stopped());
    }

    #[test]
    fn a_refresh_rate_on_the_control_lane_overtakes_data_on_its_way_to_the_driver() {
        let mut rig = Rig::new();
        rig.feed(DisplayEvent::FocusGained { id: ID });
        rig.control
            .try_send(EngineControl::UpdateRefreshRate(30.))
            .expect("the control ring has room");
        assert_eq!(rig.node.poll(), Step::Ran);
        assert!(matches!(
            rig.to_driver.take(),
            Ok(Lane::Control(DisplayControl::FrameRate(rate))) if rate == 30.
        ));
        assert!(rig.app.try_recv().is_err(), "the event waits its turn");
        assert!(!rig.driver_stopped());
    }

    #[test]
    fn a_full_coordinator_holds_a_resize_back_and_does_not_lose_it() {
        let mut rig = Rig::new();
        for width in [1, 2, 3] {
            rig.feed(DisplayEvent::Resized {
                surface: Surface {
                    physical: PhysicalSize::new(width, 8),
                    ..TARGET.surface
                },
            });
        }
        for expected in [1, 2, 3] {
            while rig.node.poll() == Step::Ran {}
            assert!(matches!(
                rig.coordinator.try_recv(),
                Ok(CoordinatorData::Resized(size)) if size == PhysicalSize::new(expected, 8)
            ));
            rig.app.try_recv().expect("the application hears of it too");
        }
    }

    #[test]
    fn an_application_that_leaves_stops_the_driver_without_a_quit() {
        let mut rig = Rig::new();
        drop(std::mem::replace(&mut rig.app, spsc_channel(1).1));
        rig.feed(DisplayEvent::FocusGained { id: ID });
        assert_eq!(rig.node.poll(), Step::Ran);
        assert!(rig.driver_stopped());
        assert!(rig.quits.try_recv().is_err());
    }

    #[test]
    fn a_window_that_closes_after_the_application_left_is_not_a_quit() {
        let mut rig = Rig::new();
        drop(std::mem::replace(&mut rig.app, spsc_channel(1).1));
        rig.feed(DisplayEvent::CloseRequested { id: ID });
        assert_eq!(rig.node.poll(), Step::Ran);
        assert!(rig.driver_stopped());
        assert!(rig.quits.try_recv().is_err());
    }

    #[test]
    fn an_engine_that_leaves_unasked_stops_the_driver_without_a_quit() {
        let mut rig = Rig::new();
        drop(std::mem::replace(&mut rig.node, Rig::new().node));
        assert!(rig.driver_stopped());
        assert!(rig.quits.try_recv().is_err());
    }
}
