//! Puts the engine together: three mailboxes on the shared run queue, the renderer they draw
//! with, and the driver on the thread that calls `play`.
//!
//! ```text
//! driver ──▶ events ──▶ application ──▶ commands ──▶ driver
//!               └──────────▶ coordinator ◀──┘
//! ```
//!
//! Every mailbox comes before the threads and handles that feed it, so nothing here sends a
//! handle in a message.

use crate::api::private::EngineActorHandle;
use crate::api::public::UnregisteredEngineHandle;
use crate::config::{EngineConfig, PerformanceConfig};
use crate::coordinator_node::{
    CoordinatorData, CoordinatorInbox, CoordinatorWiring, Drawn, coordinator,
};
use crate::display::driver::DriverActor;
use crate::display::messages::{DisplayControl, DisplayData, DisplayMgmt, WindowMeta};
use crate::display::ops::PlatformOps;
use crate::display::platform::PlatformActor;
use crate::driver_line::DriverLine;
use crate::engine_core::EngineCore;
use crate::engine_node::{EngineMailbox, EngineWiring, NoApp};
use crate::error::RuntimeError;
use crate::platform::{PlatformMemory, PlatformPixel};
use crate::vsync_actor::VsyncCommand;
use actor_scheduler::mealy::{Node, PortTarget, Transducer};
use actor_scheduler::sharded::InboxBuilder;
use actor_scheduler::{
    ActorBuilder, ActorScheduler, GreenSender, HandlerError, MailboxBuilder, Message, RunQueue,
    SchedulerParams, TrySendError, WakeHandler, green_channel,
};
use pixelflow_graphics::render::renderer::{self, RendererHandle};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

mod launch;

/// Room for messages from one sender to the driver or the engine.
const LANE_ROOM: usize = 1024;

/// Room for messages from one engine mailbox to the coordinator.
const COORDINATOR_ROOM: usize = 256;

/// Room for finished frames. The coordinator asks for one at a time.
const COMPLETION_ROOM: usize = 8;

// The host must resolve a default key action synchronously. The actor
// publishes the projection only after a successful state transition.
struct TabNavigation<T> {
    app: T,
    uses_tab: fn(&T) -> bool,
    interest: Arc<AtomicBool>,
}

impl<T: Transducer> Transducer for TabNavigation<T> {
    type Input = T::Input;
    type Output = T::Output;

    fn step(&mut self, event: Self::Input) -> Result<Self::Output, HandlerError> {
        let output = self.app.step(event)?;
        self.interest
            .store((self.uses_tab)(&self.app), Ordering::Release);
        Ok(output)
    }
}

/// Running PixelFlow engine troupe — identical startup and play API across Linux, macOS, and Web.
pub struct EngineTroupe {
    driver: ActorBuilder<DisplayData, DisplayControl, DisplayMgmt>,
    /// The driver's own producer for the mailbox that hears it.
    from_driver: EngineActorHandle,
    /// The mailbox that hears the application. It starts once the driver exists.
    commands: EngineMailbox,
    wiring: EngineWiring<NoApp>,
    unregistered: Option<UnregisteredEngineHandle>,
    /// One producer for each engine mailbox, to evict it.
    engine: [EngineActorHandle; 2],
    quits: Receiver<()>,
    pub(crate) tab_navigation: Arc<AtomicBool>,
}

/// An engine that is running, held by the thread its driver runs on.
pub(crate) struct Run<Ops: PlatformOps> {
    pub(crate) inbox: ActorScheduler<DisplayData, DisplayControl, DisplayMgmt>,
    pub(crate) driver: DriverActor<PlatformActor<Ops>>,
    engine: [EngineActorHandle; 2],
    quits: Receiver<()>,
}

/// What `play` returns.
pub(crate) type Played = Result<(), Box<dyn std::error::Error + Send + Sync>>;

impl<Ops: PlatformOps> Run<Ops> {
    /// Evict the engine now that the driver has stopped. The coordinator leaves once both engine
    /// mailboxes are gone, and the renderer once the coordinator is.
    pub(crate) fn evict(&self) {
        for mailbox in &self.engine {
            mailbox
                .send(Message::Shutdown)
                .expect("evicting a mailbox needs no room");
        }
    }
}

/// Whether anybody asked the driver to stop. A driver that stopped because a mailbox left is a
/// failed run.
fn judge(quits: impl Iterator<Item = ()>) -> Played {
    if quits.count() == 0 {
        return Err(
            "the engine stopped before anyone quit: an actor or the application is gone, or the \
             application stopped listening"
                .into(),
        );
    }
    Ok(())
}

/// Where finished frames go. The renderer's last mailbox to leave drops this, and `play` waits for
/// that as it waits for every [`DriverLine`].
struct Completions {
    coordinator: GreenSender<Drawn>,
    _quits: Sender<()>,
}

impl PortTarget<Drawn> for Completions {
    fn try_deliver(&self, drawn: Drawn) -> Result<(), TrySendError<Drawn>> {
        self.coordinator.try_deliver(drawn)
    }
}

/// Start the renderer on the shared run queue, answering the coordinator directly. It leaves
/// when the handle drops.
fn start_renderer(
    threads: usize,
    completions: Completions,
) -> RendererHandle<PlatformPixel, WindowMeta, PlatformMemory> {
    let (handle, seat) = renderer::start(RunQueue::shared(), threads, completions);
    seat.keep();
    handle
}

impl EngineTroupe {
    /// Set up the platform, and put the engine and the render coordinator on the run queue.
    pub fn with_config(mut config: EngineConfig) -> Result<Self, RuntimeError> {
        crate::platform::seal_init();
        launch::configure(&mut config);
        Self::assemble(Some(launch::waker()), &config.performance)
    }

    /// Everything but the platform.
    fn assemble(
        waker: Option<Arc<dyn WakeHandler>>,
        performance: &PerformanceConfig,
    ) -> Result<Self, RuntimeError> {
        let queue = RunQueue::shared();
        let mut driver = ActorBuilder::new(LANE_ROOM, waker);
        let pacing = driver.add_producer();
        pacing
            .send(Message::Control(DisplayControl::Pacing(
                VsyncCommand::UpdateRefreshRate(f64::from(performance.target_fps)),
            )))
            .map_err(|e| RuntimeError::InitError(format!("configure platform pacing: {e}")))?;

        let place = queue.place();
        let mut requests = InboxBuilder::new(COORDINATOR_ROOM);
        let (asked, quits) = channel();
        let mut wiring = || EngineWiring {
            app: NoApp,
            coordinator: GreenSender::<CoordinatorData>::new(
                requests.add_producer(),
                place.waker(),
            ),
            driver: DriverLine::new(driver.add_producer(), asked.clone()),
        };
        let (to_app, from_app) = (wiring(), wiring());

        let (completions, drawn) = green_channel(COMPLETION_ROOM, place.waker());
        let completions = Completions {
            coordinator: completions,
            _quits: asked.clone(),
        };
        let renderer = start_renderer(performance.render_threads, completions);
        place
            .start(Node::new(
                coordinator(),
                CoordinatorInbox {
                    drawn,
                    requests: requests.build(),
                },
                CoordinatorWiring {
                    renderer,
                    driver: DriverLine::new(driver.add_producer(), asked),
                },
            ))
            .keep();

        let mailbox = || MailboxBuilder::new(queue.place(), LANE_ROOM, SchedulerParams::DEFAULT);
        let (mut events, mut commands): (EngineMailbox, EngineMailbox) = (mailbox(), mailbox());
        Ok(Self {
            driver,
            from_driver: events.add_producer(),
            engine: [events.add_producer(), commands.add_producer()],
            unregistered: Some(UnregisteredEngineHandle {
                events,
                wiring: to_app,
                commands: commands.add_producer(),
            }),
            commands,
            wiring: from_app,
            quits,
            tab_navigation: Arc::default(),
        })
    }

    /// Give the driver its platform, and start answering the application.
    pub(crate) fn raise<Ops: PlatformOps>(self, ops: Ops) -> Run<Ops> {
        self.commands.start(EngineCore, self.wiring).keep();
        Run {
            inbox: self.driver.build(),
            driver: DriverActor::new(PlatformActor::new(ops, self.from_driver)),
            engine: self.engine,
            quits: self.quits,
        }
    }

    /// Describe when the active application uses plain Tab for navigation.
    /// Register the returned machine through the usual engine handle.
    /// Drivers with a competing focus action consult the latest successful
    /// state. Without this projection, the host keeps its default action.
    pub fn with_tab_navigation<T: Transducer>(
        &self,
        app: T,
        uses_tab: fn(&T) -> bool,
    ) -> impl Transducer<Input = T::Input, Output = T::Output> + use<T> {
        self.tab_navigation.store(uses_tab(&app), Ordering::Release);
        TabNavigation {
            app,
            uses_tab,
            interest: Arc::clone(&self.tab_navigation),
        }
    }

    /// Get the handle that registers the application.
    ///
    /// # Panics
    ///
    /// Panics the second time, because an engine runs one application.
    pub fn engine_handle(&mut self) -> UnregisteredEngineHandle {
        self.unregistered
            .take()
            .expect("an engine runs one application")
    }

    /// Drive the platform with the active platform's event loop until the run ends.
    ///
    /// # Errors
    ///
    /// Fails if the run ended without anyone quitting, because an actor or the application died.
    pub fn play(self) -> Played {
        launch::play(self)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tab_tests {
    use super::*;

    struct Pages(u8);
    impl Transducer for Pages {
        type Input = u8;
        type Output = u8;
        fn step(&mut self, n: u8) -> Result<u8, HandlerError> {
            self.0 = n;
            if n == 0 {
                return Err(HandlerError::new("no page"));
            }
            Ok(n)
        }
    }

    #[test]
    fn only_a_successful_transition_changes_tab_navigation() {
        let interest = Arc::<AtomicBool>::default();
        let mut app = TabNavigation {
            app: Pages(2),
            uses_tab: |p| p.0 == 1,
            interest: Arc::clone(&interest),
        };
        assert_eq!(app.step(1).unwrap(), 1);
        assert!(interest.load(Ordering::Acquire));
        assert!(app.step(0).is_err());
        assert!(interest.load(Ordering::Acquire));
        assert_eq!(app.step(2).unwrap(), 2);
        assert!(!interest.load(Ordering::Acquire));
    }
}
