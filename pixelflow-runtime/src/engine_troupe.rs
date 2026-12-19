//! Engine Troupe - Render pipeline actor coordination using troupe! macro.
//!
//! `EngineHandler` is the thin adapter around [`EngineCore`] (`engine_core.rs`): the core
//! decides, in the mealy-transducer style, what should happen and returns it as an
//! [`EngineOut`] word; `flush` is this file's hand-written `Wiring` — the one place that word
//! meets real channels.

use crate::api::private::{EngineControl, EngineData, GreenReadyBundle};
use crate::api::public::{AppManagement, Application};
use crate::config::EngineConfig;
use crate::coordinator_node::{CoordinatorCore, CoordinatorData, CoordinatorWiring};
use crate::display::driver::DriverActor;
use crate::display::messages::{DisplayControl, DisplayData, DisplayMgmt, WindowMeta};
use crate::display::platform::PlatformActor;
use crate::engine_core::{EngineCore, EngineOut};
use crate::error::RuntimeError;
use crate::platform::{ActivePlatform, PlatformMemory, PlatformPixel};
use actor_scheduler::host::{GreenThread, Host};
#[cfg(test)]
use actor_scheduler::mealy::{Flush, send_port};
use actor_scheduler::mealy::{Lanes, NoLane, Node, Transducer};
use actor_scheduler::{
    Actor, ActorBuilder, ActorHandle, ActorStatus, ActorTypes, GreenSender, HandlerError,
    HandlerResult, Message, SchedulerParams, SendError, SystemStatus, TroupeActor, green_channel,
};
use pixelflow_graphics::render::renderer::{RenderResponse, RendererActor};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
#[cfg(test)]
use std::time::Duration;

mod launch;
enum Registered {
    External(Arc<dyn Application + Send + Sync>),
    Inline(Box<crate::api::public::SceneApp>),
}

/// Engine handler - coordinates app, rendering, display.
pub struct EngineHandler {
    /// Handle to the display driver actor.
    driver: ActorHandle<DisplayData, DisplayControl, DisplayMgmt>,
    /// A handle to the green host itself, for the shutdown cascade — sending it
    /// `Message::Shutdown` stops the render coordinator
    /// along with everything else the host owns.
    green_host: Option<ActorHandle<!, !, !>>,
    /// The render coordinator's data lane (`coordinator_node.rs`): window grants, scene
    /// submissions, and advance nudges, relayed from the driver/app/vsync edges below. `None`
    /// until `EngineControl::GreenReady` arrives.
    coordinator: Option<GreenSender<CoordinatorData>>,
    /// Handle to self (for shutdown).
    self_handle: Option<ActorHandle<EngineData, EngineControl, AppManagement>>,
    /// Handle to the renderer response-forwarding actor (spawned in `with_config`, before the
    /// green host, via the free `spawn_renderer` function; kept only for the shutdown
    /// cascade — the renderer's own live handle belongs to the coordinator's wiring now, see
    /// `GreenReadyBundle`'s doc).
    renderer_forwarder: Option<ActorHandle<!, !, !>>,
    /// Handle to the application (for event forwarding).
    app_handle: Option<Registered>,
    /// The pure mediator: decides what to do with each message and returns it as an
    /// [`EngineOut`] word for `flush` to deliver. Owns none of the handles above.
    core: EngineCore,
}

// ActorTypes impls - required for troupe! macro
impl ActorTypes for EngineHandler {
    type Data = EngineData;
    type Control = EngineControl;
    type Management = AppManagement;
}

impl ActorTypes for DriverActor<ActivePlatform> {
    type Data = DisplayData;
    type Control = DisplayControl;
    type Management = DisplayMgmt;
}

// Generate troupe structures using macro
// Note: Renderer is NOT in the troupe - it uses a bootstrap handshake pattern
// that enforces type-level guarantees about initialization order.
//
// `driver` is `[expose]` as well as `[main]` now: the render coordinator's own green node
// (`coordinator_node.rs`, step 5c) needs a driver handle of its own, for `Present` and
// `RequestWindow` — sends the engine no longer makes on its behalf.
actor_scheduler::troupe! {
    driver: DriverActor<ActivePlatform> [main, expose],
    engine: EngineHandler [expose],
}

// Implement Actor for EngineHandler
impl Actor<EngineData, EngineControl, AppManagement> for EngineHandler {
    fn handle_data(&mut self, data: EngineData) -> HandlerResult {
        let out = self
            .core
            .step(crate::engine_core::EngineInput::Event(data))?;
        self.flush(out)
    }

    fn handle_control(&mut self, ctrl: EngineControl) -> HandlerResult {
        // Handle-carrying: intercepted before the core ever sees it, since a pure core has no
        // field to hold an `ActorHandle` in.
        let ctrl = match ctrl {
            EngineControl::GreenReady(bundle) => {
                let GreenReadyBundle {
                    coordinator,
                    host,
                    forwarder,
                } = *bundle;
                self.coordinator = Some(coordinator);
                self.green_host = Some(host);
                self.renderer_forwarder = forwarder;
                return Ok(());
            }
            other => other,
        };
        let out = self
            .core
            .step(crate::engine_core::EngineInput::Command(ctrl))?;
        self.flush(out)
    }

    fn handle_management(&mut self, mgmt: AppManagement) -> HandlerResult {
        // Handle-carrying / bootstrap messages: intercepted before the core ever sees them, for
        // the same reason as `EngineControl::GreenReady` above.
        let mgmt = match mgmt {
            AppManagement::Configure(config) => {
                // The renderer is spawned by `with_config` itself now, before the green host —
                // it needs the coordinator's management-lane sender as its forwarder's target,
                // which does not exist until bootstrap builds it (`spawn_renderer`). Nothing
                // engine-side to do with this any more but log; kept as a message rather than
                // deleted outright in case a future engine-side setting wants to ride it.
                log::info!(
                    "Engine configured: {} render threads (renderer already spawned at bootstrap)",
                    config.performance.render_threads
                );
                return Ok(());
            }
            AppManagement::RegisterApp(app) => {
                log::info!("Application handle registered");
                self.app_handle = Some(Registered::External(app));
                return Ok(());
            }
            AppManagement::RegisterMachine(app) => {
                self.app_handle = Some(Registered::Inline(app));
                return Ok(());
            }
            other => other,
        };
        let out = self
            .core
            .step(crate::engine_core::EngineInput::Application(mgmt))?;
        self.flush(out)
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        // engine has no external channels which might be busy
        Ok(ActorStatus::Idle)
    }
}

impl EngineHandler {
    /// Deliver an [`EngineOut`] — the hand-written `Wiring` for [`EngineCore`]'s output word,
    /// until the engine runs as a green node behind the generated port/wiring machinery.
    ///
    /// Order matters here in one place: `app` is flushed first and `quit` last, so a
    /// `CloseRequested` (which sets both `app` and `quit` in the same word) reaches the app
    /// before the shutdown cascade drops its handle — matching what all three quit paths did
    /// before this split.
    fn flush(&mut self, out: EngineOut) -> HandlerResult {
        if let Some(event) = out.app {
            use crate::api::public::{AppData, EngineEvent, EngineEventData};
            match self
                .app_handle
                .as_mut()
                .expect("engine event before registration")
            {
                Registered::External(app) => app.send(event).expect("application rejected event"),
                Registered::Inline(app) => {
                    let requested = match &event {
                        EngineEvent::Data(EngineEventData::RequestFrame { target, .. }) => {
                            Some(*target)
                        }
                        _ => None,
                    };
                    let scene = app.step(event)?;
                    if let Some(target) = requested {
                        let data = scene.map_or(AppData::Skipped, |scene| AppData::RenderFrame {
                            target,
                            scene,
                        });
                        let result = self.core.step(crate::engine_core::EngineInput::Event(
                            EngineData::FromApp(data),
                        ))?;
                        self.flush(result)?;
                    } else {
                        assert!(scene.is_none(), "scene returned outside a frame request");
                    }
                }
            }
        }

        if let Some(ctrl) = out.driver_control {
            self.driver
                .send(Message::Control(ctrl))
                .expect("Failed to relay control to driver");
        }

        if let Some(mgmt) = out.driver_mgmt {
            self.driver
                .send(Message::Management(mgmt))
                .expect("Failed to relay management to driver");
        }

        if let Some(data) = out.coordinator {
            self.send_coordinator(data);
        }

        if out.quit {
            self.shut_down();
        }
        Ok(())
    }

    /// The `coordinator` port: every window grant, scene submission, and advance nudge the
    /// engine relays to the render coordinator's own green node.
    ///
    /// This edge is not credit-bounded — `Submit`s are unsolicited (the app pushes frames on
    /// resize and interactive redraws, outside the vsync token protocol) and `Advance`s follow
    /// window events, which a resize drag emits in floods — so a full ring is ordinary
    /// backpressure, and the policy for that belongs to the scheduler, not here:
    /// [`GreenSender::send`] blocks with the same bounded backoff as `ActorHandle::send`, then
    /// fails with `Timeout` if the host stays unresponsive past the window. The wait cannot
    /// deadlock — the green side never *blocks* toward the engine (its wirings `send_port` and
    /// park), so the host is always live and draining while this thread waits. And the timeout
    /// is not tolerated: a wedged green host is a broken runtime, and per the fail-fast mantra
    /// the answer is a crash that says so, not quiet degradation.
    fn send_coordinator(&mut self, data: CoordinatorData) {
        let Some(tx) = &self.coordinator else {
            return; // Not configured yet, or the green host has already shut down.
        };
        match tx.send(data) {
            // Disconnected is the ordinary shutdown race: the host is gone and everything it
            // hosted dies with the process.
            Ok(()) | Err(SendError::Disconnected) => {}
            Err(SendError::Timeout) => {
                panic!("green host unresponsive: coordinator relay timed out")
            }
        }
    }

    /// The shutdown cascade all three quit paths (`EngineControl::Quit`,
    /// `AppManagement::Quit`, `DisplayEvent::CloseRequested`) share: the green host, the
    /// renderer forwarder, drop the app handle, driver, then self. Any app notification for a
    /// `CloseRequested` has already gone out via the `app` port earlier in [`Self::flush`].
    ///
    /// The renderer itself is *not* sent an explicit `Shutdown` here — it cannot be: its one
    /// live handle belongs to the coordinator's wiring (see `GreenReadyBundle`'s doc), which
    /// this cascade already reaches indirectly. Shutting down the green host drops `Host`, which
    /// drops the coordinator `Node` and its `CoordinatorWiring` along with it — including that
    /// sole renderer handle. The renderer's own scheduler sees every one of its lanes
    /// disconnect and halts gracefully (the same "all disconnected ⇒ normal shutdown" path the
    /// forwarder below already relies on one hop downstream), so the cascade still reaches it,
    /// just by the handle dropping rather than a message arriving.
    fn shut_down(&mut self) {
        if let Some(host) = &self.green_host {
            host.send(Message::Shutdown)
                .expect("Failed to shutdown green host on Quit");
        }
        // The host shutting down drops its lanes' receivers; drop our ends too so nothing
        // downstream mistakes a dead node for one still configured.
        self.coordinator = None;
        if let Some(forwarder) = &self.renderer_forwarder {
            forwarder
                .send(Message::Shutdown)
                .expect("Failed to shutdown renderer forwarder on Quit");
        }
        self.app_handle = None;
        self.driver
            .send(Message::Shutdown)
            .expect("Failed to shutdown driver on Quit");
        if let Some(self_handle) = &self.self_handle {
            self_handle
                .send(Message::Shutdown)
                .expect("Failed to shutdown engine on Quit");
        }
    }
}

// Implement TroupeActor for EngineHandler — takes ownership of per-actor Directory
impl TroupeActor<Directory> for EngineHandler {
    fn new(dir: Directory) -> Self {
        Self {
            driver: dir.driver,
            green_host: None,
            coordinator: None, // Set via EngineControl::GreenReady once the green host is up
            self_handle: Some(dir.engine),
            renderer_forwarder: None, // Set via EngineControl::GreenReady
            app_handle: None,
            core: EngineCore::new(),
        }
    }
}

// Implement TroupeActor for DriverActor — takes ownership of per-actor Directory
impl TroupeActor<Directory> for DriverActor<ActivePlatform> {
    fn new(dir: Directory) -> Self {
        DriverActor::new(PlatformActor::new(launch::ops(), dir.engine))
    }
}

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
    pub(crate) inner: Troupe,
    pub(crate) tab_navigation: Arc<AtomicBool>,
}

impl EngineTroupe {
    /// Start the platform and host the render coordinator on a green thread.
    pub fn with_config(mut config: EngineConfig) -> Result<Self, RuntimeError> {
        launch::configure(&mut config);
        let mut troupe = launch::troupe();

        // Create SPSC handles for initialization (each exposed() creates unique channels).
        // `init.driver` is the coordinator's own driver handle — grabbed here rather than with a
        // separate `exposed()` call, since one call already mints every exposed actor's handle.
        let init = troupe.exposed(); // engine: config messages; driver: the coordinator's handle

        // Configure the engine with window settings
        init.engine
            .send(Message::Management(AppManagement::Configure(
                config.clone(),
            )))
            .map_err(|e| RuntimeError::InitError(format!("Failed to configure engine: {}", e)))?;

        // ── The green host: render coordinator ────────────────────────────
        //
        // A host has no lanes of its own (all three types are `!`); work reaches it by
        // pushing straight into an adopted node's inbox with a `GreenSender` and ringing the
        // host's doorbell. `host_shutdown` is kept (handed to the engine below, for the shutdown
        // cascade); `host_kick` only lends its `Waker` to the green channels and gives the
        // scheduler its initial kick once the thread is running.
        let mut host_builder = ActorBuilder::<!, !, !>::new(1, None);
        let host_shutdown = host_builder.add_producer();
        let host_kick = host_builder.add_producer();
        let mut host_sched = host_builder.build();

        let waker = host_kick.waker();
        // The coordinator's two lanes (§5c): data, fed by the engine shell
        // (Submit/Granted/Advance) — 256 covers every vsync-token-bounded frame request plus
        // every buffer grant that could be outstanding; management, fed directly by the
        // renderer forwarder (`RenderResponse`) — bounded by the render credit (<=1 in
        // flight), so its capacity is a formality, same as the forwarder's own ring.
        let (coordinator_data_tx, coordinator_data_rx) =
            green_channel::<CoordinatorData>(256, waker.clone());
        let (coordinator_mgmt_tx, coordinator_mgmt_rx) =
            green_channel::<RenderResponse<PlatformPixel, WindowMeta, PlatformMemory>>(8, waker);

        // The renderer is spawned here now, not by the engine (§8 of the mesh migration doc):
        // it needs only `render_threads` from config and the coordinator's management-lane
        // sender as the forwarder's target, so the `SetRasterizerForwardHandle` round trip that
        // used to gate `Configure` is gone entirely.
        let (renderer, forwarder) =
            launch::spawn_renderer(config.performance.render_threads, coordinator_mgmt_tx);

        init.engine
            .send(Message::Control(EngineControl::GreenReady(Box::new(
                GreenReadyBundle {
                    coordinator: coordinator_data_tx,
                    host: host_shutdown,
                    forwarder,
                },
            ))))
            .map_err(|e| {
                RuntimeError::InitError(format!("Failed to hand green handles to engine: {}", e))
            })?;

        init.driver
            .send(Message::Control(DisplayControl::Pacing(
                crate::vsync_actor::VsyncCommand::UpdateRefreshRate(f64::from(
                    config.performance.target_fps,
                )),
            )))
            .map_err(|e| RuntimeError::InitError(format!("configure platform pacing: {e}")))?;

        let coordinator_driver = init.driver;

        std::thread::Builder::new()
            .name("green-host".to_string())
            .spawn(move || {
                let mut host = Host::new();

                let coordinator_core = CoordinatorCore::new();
                let coordinator_wiring = CoordinatorWiring {
                    renderer,
                    driver: coordinator_driver,
                };
                let coordinator_node = Node::routed(
                    coordinator_core,
                    Lanes {
                        control: NoLane::new(),
                        management: coordinator_mgmt_rx,
                        data: coordinator_data_rx,
                    },
                    coordinator_wiring,
                    SchedulerParams::DEFAULT,
                    crate::coordinator_node::coordinator_routes(),
                );
                host.adopt(coordinator_node);

                let mut green_thread = GreenThread::new(host);
                host_sched.run(&mut green_thread);
            })
            .expect("failed to spawn green host thread");
        // The scheduler blocks on its doorbell until woken; ring it once to start the sweep
        // loop, the same kick `spawn_renderer`'s `RasterizerForwarder` gives itself.
        host_kick.waker().wake();

        Ok(Self {
            inner: troupe,
            tab_navigation: Arc::default(),
        })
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

    /// Get an unregistered engine handle.
    ///
    /// Creates a new SPSC producer for the engine actor.
    /// Must be called before `play()` (which consumes the builders).
    pub fn engine_handle(&mut self) -> crate::api::public::UnregisteredEngineHandle {
        let handles = self.inner.exposed();
        crate::api::public::UnregisteredEngineHandle::new(handles.engine)
    }

    /// Get the raw engine actor handle for advanced use cases.
    ///
    /// Creates a new SPSC producer for the engine actor.
    /// Must be called before `play()` (which consumes the builders).
    pub fn raw_engine_handle(&mut self) -> crate::api::private::EngineActorHandle {
        let handles = self.inner.exposed();
        handles.engine
    }

    /// Drive the engine and platform actors using the active platform's event loop.
    pub fn play(self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        launch::play(self)
    }
}

#[cfg(test)]
mod tests {
    //! `EngineHandler`, driven directly.
    //!
    //! The render protocol itself — request/render/present, resize races, `holds_buffer` — no
    //! longer runs through the engine at all, so those interaction tests moved to
    //! `coordinator_node.rs`'s `node_tests` (see that module's doc for the full list and why
    //! each one still exists). What is left here is what the engine still actually does: relay
    //! driver/app/vsync events to the render coordinator's `CoordinatorData` port, plus its own
    //! shutdown cascade.

    use super::*;
    use crate::api::public::{AppData, WindowId};
    use crate::coordinator_node::CoordinatorData;
    use crate::display::messages::{DisplayEvent, Surface};
    use actor_scheduler::ActorScheduler;
    use actor_scheduler::spsc::{SpscReceiver, spsc_channel};
    use std::time::Instant;

    /// Scheduler tuning for the fixture: small, since nothing here approaches a real ring.
    const LANE_BURST: usize = 16;
    const LANE_BUFFER: usize = 16;

    /// The lattice the fixture scene is compiled for. These tests never bake
    /// it — they assert which port fired, not what reached a buffer — so it
    /// only has to be a legal frame; the windows they grant are this size.
    const FIXTURE_FRAME: [u32; 2] = [100, 100];

    /// A constant black scene — these tests care about which port fires, not what is drawn.
    fn manifold() -> pixelflow_graphics::render::scene::Scene {
        crate::testing::black_scene(FIXTURE_FRAME)
    }

    /// `EngineHandler` wired to a real driver scheduler (so `driver_control`/`driver_mgmt`
    /// relays are observable) and a held `coordinator` receiver (so `CoordinatorData` arrivals
    /// are observable), with no green host, thread, or renderer in the loop.
    struct SkipFrames;
    impl Transducer for SkipFrames {
        type Input = crate::api::public::EngineEvent;
        type Output = Option<pixelflow_graphics::render::scene::Scene>;
        fn step(&mut self, _event: Self::Input) -> Result<Self::Output, HandlerError> {
            Ok(None)
        }
    }

    struct Rig {
        driver_sched: ActorScheduler<DisplayData, DisplayControl, DisplayMgmt>,
        engine: EngineHandler,
        coordinator_rx: SpscReceiver<CoordinatorData>,
    }

    impl Rig {
        fn new() -> Self {
            Self::with_ring(64)
        }

        /// A rig with a chosen coordinator-ring capacity, for the overload-policy tests below —
        /// filling a 64-slot ring by hand would just bury the assertion in setup.
        fn with_ring(capacity: usize) -> Self {
            Self::with_ring_and_params(capacity, SchedulerParams::DEFAULT)
        }

        /// [`with_ring`](Self::with_ring) with explicit backoff tuning, so the timeout test can
        /// wedge in milliseconds instead of the production backoff window.
        fn with_ring_and_params(capacity: usize, params: SchedulerParams) -> Self {
            let (driver, driver_sched) = ActorScheduler::new(LANE_BURST, LANE_BUFFER);

            let waker = {
                let (handle, _sched) = ActorScheduler::<!, !, !>::new(1, 1);
                handle.waker()
            };
            let (coordinator_tx, coordinator_rx) = spsc_channel::<CoordinatorData>(capacity);
            let coordinator = GreenSender::new_with_params(coordinator_tx, waker, params);

            let engine = EngineHandler {
                driver,
                green_host: None,
                coordinator: Some(coordinator),
                self_handle: None,
                renderer_forwarder: None,
                app_handle: Some(Registered::Inline(Box::new(SkipFrames))),
                core: EngineCore::new(),
            };

            Self {
                engine,
                coordinator_rx,
                driver_sched,
            }
        }

        fn feed(&mut self, data: EngineData) {
            self.engine
                .handle_data(data)
                .expect("engine handled the message");
        }
    }

    #[test]
    fn audio_management_reaches_the_driver_without_consuming_frame_credit() {
        use crate::audio::{AudioManagement, AudioScene};
        let mut rig = Rig::new();
        let mut scene = AudioScene::default();
        let (request, mut grant) = AudioManagement::create();
        rig.engine
            .handle_management(AppManagement::Audio(
                scene.reserve_windows(1.try_into().unwrap()),
            ))
            .unwrap();
        rig.engine
            .handle_management(AppManagement::Audio(request))
            .unwrap();
        let mut driver = NoopDriver::default();
        rig.driver_sched.poll_once(&mut driver);
        let window = grant.try_recv().unwrap().unwrap();
        rig.engine
            .handle_management(AppManagement::Audio(AudioManagement::destroy(window)))
            .unwrap();
        rig.driver_sched.poll_once(&mut driver);
        assert_eq!(driver.tokens, 0);
        assert!(matches!(
            rig.coordinator_rx.try_recv(),
            Err(actor_scheduler::spsc::TryRecvError::Empty)
        ));
    }

    #[test]
    fn render_surface_relays_a_submit_to_the_coordinator() {
        let mut rig = Rig::new();
        rig.feed(EngineData::FromApp(AppData::RenderSurface(manifold())));
        assert!(matches!(
            rig.coordinator_rx.try_recv(),
            Ok(CoordinatorData::Submit(_))
        ));
    }

    #[test]
    fn skipped_frame_does_not_touch_the_coordinator() {
        let mut rig = Rig::new();
        rig.feed(EngineData::FromApp(AppData::Skipped));
        let mut spy = NoopDriver::default();
        rig.driver_sched.poll_once(&mut spy);
        assert_eq!(spy.tokens, 1);
        assert!(rig.coordinator_rx.try_recv().is_err());
    }

    #[test]
    fn window_granted_relays_to_the_coordinator() {
        use crate::display::messages::{Generation, Window, WindowMeta};

        let mut rig = Rig::new();
        let window = Window::rejoin(
            crate::testing::frame(100, 100),
            WindowMeta {
                id: WindowId(1),
                width_px: 100,
                height_px: 100,
                scale: 1.0,
                generation: Generation::NONE,
            },
        );
        rig.feed(EngineData::WindowGranted(window));
        assert!(matches!(
            rig.coordinator_rx.try_recv(),
            Ok(CoordinatorData::Granted(_))
        ));
    }

    /// Fill a rig's coordinator ring to the brim with advance nudges, via `send_port` (the
    /// scheduler's own non-blocking port sender) — the engine relay itself blocks on Full, so
    /// it can never be used to *reach* Full.
    fn fill_coordinator_ring(rig: &Rig) {
        let tx = rig
            .engine
            .coordinator
            .as_ref()
            .expect("rig always wires a coordinator");
        loop {
            let mut port = Some(CoordinatorData::Advance);
            if send_port(&mut port, tx) != Flush::Done {
                break;
            }
        }
    }

    /// The overload case review flagged on #944: unsolicited app submissions are not bounded by
    /// the vsync credit, so a full coordinator ring is ordinary backpressure. The policy is the
    /// scheduler's (`GreenSender::send`): the relay waits for the ring to drain and delivers —
    /// nothing is shed, so the newest scene can never be silently lost, and nothing panics
    /// while the host is live.
    #[test]
    fn relays_wait_out_a_full_coordinator_ring_and_lose_nothing() {
        use crate::display::messages::{Generation, Window, WindowMeta};

        let mut rig = Rig::with_ring(2);
        fill_coordinator_ring(&rig);

        // Drain the ring from another thread after a delay, standing in for the green host: the
        // engine's relays must block until space appears, then deliver.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<CoordinatorData>();
        let mut coordinator_rx = std::mem::replace(
            &mut rig.coordinator_rx,
            spsc_channel::<CoordinatorData>(1).1,
        );
        let drainer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            loop {
                match coordinator_rx.try_recv() {
                    Ok(data) => done_tx.send(data).expect("collector alive"),
                    Err(actor_scheduler::spsc::TryRecvError::Empty) => {
                        std::thread::sleep(Duration::from_millis(1))
                    }
                    Err(actor_scheduler::spsc::TryRecvError::Disconnected) => return,
                }
            }
        });

        // One of each relay against the full ring: all must block briefly and deliver.
        rig.feed(EngineData::FromApp(AppData::RenderSurface(manifold())));
        let window = Window::rejoin(
            crate::testing::frame(100, 100),
            WindowMeta {
                id: WindowId(1),
                width_px: 100,
                height_px: 100,
                scale: 1.0,
                generation: Generation::NONE,
            },
        );
        rig.feed(EngineData::WindowGranted(window));

        drop(rig); // Disconnect the sender so the drainer exits.
        drainer.join().expect("drainer exits cleanly");
        let (mut submits, mut grants) = (0, 0);
        for data in done_rx.iter() {
            match data {
                CoordinatorData::Submit(_) | CoordinatorData::SubmitFor(..) => submits += 1,
                CoordinatorData::Granted(_) => grants += 1,
                CoordinatorData::Advance | CoordinatorData::Resized(_) => {}
            }
        }
        assert_eq!(
            (submits, grants),
            (1, 1),
            "backpressure must deliver, not shed: the newest scene and the buffer both arrive"
        );
    }

    /// The other half of bounded patience: a host that stays unresponsive past the backoff
    /// window is wedged, and the relay fails loudly instead of waiting forever or dropping
    /// quietly.
    #[test]
    #[should_panic(expected = "green host unresponsive")]
    fn a_wedged_green_host_times_out_loudly() {
        // Short backoff so the test's wedged-host wait is milliseconds, not the production
        // window.
        let params = SchedulerParams {
            spin_attempts: 1,
            yield_attempts: 1,
            min_backoff: Duration::from_micros(10),
            max_backoff: Duration::from_micros(200),
            ..SchedulerParams::DEFAULT
        };
        let mut rig = Rig::with_ring_and_params(2, params);
        fill_coordinator_ring(&rig);

        // Nobody drains: the bounded backoff exhausts and the relay must panic.
        rig.feed(EngineData::FromApp(AppData::RenderSurface(manifold())));
    }

    #[test]
    fn vsync_tick_relays_advance_to_the_coordinator() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.feed(EngineData::VSync {
            target: crate::display::messages::FrameTarget {
                surface: crate::display::messages::Surface {
                    id: crate::display::messages::WindowId::PRIMARY,
                    width_px: 800,
                    height_px: 600,
                    frame_width: 800,
                    frame_height: 600,
                    scale: 1.,
                },
                generation: crate::display::messages::Generation::NONE.next(),
            },
            timestamp: now,
            target_timestamp: now,
            refresh_interval: Duration::from_millis(16),
        });
        assert!(matches!(
            rig.coordinator_rx.try_recv(),
            Ok(CoordinatorData::Advance)
        ));
    }

    #[test]
    fn window_creation_advances_and_resize_relays_the_drawable_extent() {
        let mut rig = Rig::new();
        let surface = Surface {
            id: WindowId(1),
            width_px: 100,
            height_px: 100,
            frame_width: 100,
            frame_height: 100,
            scale: 1.0,
        };

        rig.feed(EngineData::FromDriver(DisplayEvent::WindowCreated {
            surface,
        }));
        assert!(matches!(
            rig.coordinator_rx.try_recv(),
            Ok(CoordinatorData::Advance)
        ));

        rig.feed(EngineData::FromDriver(DisplayEvent::Resized { surface }));
        assert!(matches!(
            rig.coordinator_rx.try_recv(),
            Ok(CoordinatorData::Resized([100, 100]))
        ));
    }

    /// The forwarder's whole reason to exist: turn the renderer's bare `mpsc` responses into
    /// direct sends on the coordinator's management lane, rather than a bare thread nobody could
    /// signal. Exercises the actual `RasterizerForwarder`, not a stand-in — simpler now than the
    /// engine-routed version, since a `GreenSender`'s receiving end is a plain `SpscReceiver`
    /// and no engine scheduler is needed to observe arrival.
    #[test]
    fn forwarder_relays_responses_and_exits_when_the_rasterizer_disconnects() {
        use crate::display::messages::Generation;

        let waker = {
            let (handle, _sched) = ActorScheduler::<!, !, !>::new(1, 1);
            handle.waker()
        };
        let (coordinator_tx, mut coordinator_rx) =
            spsc_channel::<RenderResponse<PlatformPixel, WindowMeta, PlatformMemory>>(8);
        let coordinator = GreenSender::new(coordinator_tx, waker);

        let (response_tx, response_rx) = std::sync::mpsc::channel();

        let mut builder = ActorBuilder::new(1, None);
        let self_handle = builder.add_producer();
        let starter_handle = builder.add_producer();
        let mut forwarder_sched: ActorScheduler<!, !, !> = builder.build();
        let mut forwarder = launch::RasterizerForwarder {
            response_rx,
            coordinator,
            self_handle: Some(self_handle),
        };
        let thread = std::thread::spawn(move || forwarder_sched.run(&mut forwarder));
        starter_handle.waker().wake();

        let meta = WindowMeta {
            id: WindowId(1),
            width_px: 4,
            height_px: 4,
            scale: 1.0,
            generation: Generation::NONE,
        };
        response_tx
            .send(RenderResponse {
                frame: crate::testing::frame(4, 4),
                render_time: Some(Duration::from_millis(1)),
                meta,
            })
            .expect("forwarder thread should still be listening");

        // Dropping the sender is exactly what the real bootstrap path does when the renderer
        // shuts down; the forwarder must notice and exit rather than parking on an empty
        // doorbell forever. Joining also proves the queued response was relayed before we read
        // the coordinator channel: `mpsc` reports disconnection only after queued messages are
        // drained.
        drop(response_tx);
        thread
            .join()
            .expect("forwarder must exit once the renderer disconnects");

        let response = coordinator_rx
            .try_recv()
            .expect("the forwarder must relay the renderer response");
        assert_eq!(
            (response.meta.width_px, response.meta.height_px),
            (4, 4),
            "the forwarder must translate the renderer's response into a direct coordinator send"
        );
    }

    #[test]
    fn skipped_frame_returns_the_vsync_token() {
        let mut rig = Rig::new();
        rig.feed(EngineData::FromApp(AppData::Skipped));
        let mut spy = NoopDriver::default();
        rig.driver_sched.poll_once(&mut spy);
        assert_eq!(spy.tokens, 1);
    }

    /// No-op stand-ins for `poll_once`-based observation below: these actors are never meant to
    /// do real work, only to let a scheduler report whether a `Shutdown` landed.
    #[derive(Default)]
    struct NoopDriver {
        tokens: usize,
        audio: crate::audio::AudioWindows,
    }
    impl Actor<DisplayData, DisplayControl, DisplayMgmt> for NoopDriver {
        fn handle_data(&mut self, _msg: DisplayData) -> HandlerResult {
            Ok(())
        }
        fn handle_control(&mut self, msg: DisplayControl) -> HandlerResult {
            if matches!(
                msg,
                DisplayControl::Pacing(crate::vsync_actor::VsyncCommand::ReturnToken)
            ) {
                self.tokens += 1;
            }
            Ok(())
        }
        fn handle_management(&mut self, msg: DisplayMgmt) -> HandlerResult {
            if let DisplayMgmt::Audio(cmd) = msg {
                return self.audio.handle(cmd);
            }
            Ok(())
        }
        fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    struct NoopEngine;
    impl Actor<EngineData, EngineControl, AppManagement> for NoopEngine {
        fn handle_data(&mut self, _msg: EngineData) -> HandlerResult {
            Ok(())
        }
        fn handle_control(&mut self, _msg: EngineControl) -> HandlerResult {
            Ok(())
        }
        fn handle_management(&mut self, _msg: AppManagement) -> HandlerResult {
            Ok(())
        }
        fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    struct Never;
    impl Actor<!, !, !> for Never {
        fn handle_data(&mut self, msg: !) -> HandlerResult {
            msg
        }
        fn handle_control(&mut self, msg: !) -> HandlerResult {
            msg
        }
        fn handle_management(&mut self, msg: !) -> HandlerResult {
            msg
        }
        fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    /// Polls `sched` until it reports a `Shutdown` (`poll_once` returning `true`) or gives up —
    /// bounded so a regression fails fast with a clear message instead of hanging the suite.
    fn eventually_shuts_down<D, C, M, A: Actor<D, C, M>>(
        sched: &mut ActorScheduler<D, C, M>,
        actor: &mut A,
    ) -> bool {
        for _ in 0..10_000 {
            if sched.poll_once(actor) {
                return true;
            }
            std::thread::yield_now();
        }
        false
    }

    #[test]
    fn quit_shuts_down_the_driver_and_every_configured_handle() {
        let (driver, mut driver_sched) = ActorScheduler::new(LANE_BURST, LANE_BUFFER);
        let (self_handle, mut self_sched) = ActorScheduler::new(LANE_BURST, LANE_BUFFER);
        let (green_host, mut green_sched) = ActorScheduler::<!, !, !>::new(1, 1);
        let (forwarder, mut forwarder_sched) = ActorScheduler::<!, !, !>::new(1, 1);

        let mut engine = EngineHandler {
            driver,
            green_host: Some(green_host),
            coordinator: None,
            self_handle: Some(self_handle),
            renderer_forwarder: Some(forwarder),
            app_handle: None,
            core: EngineCore::new(),
        };

        engine
            .handle_control(EngineControl::Quit)
            .expect("quit handled");

        assert!(
            eventually_shuts_down(&mut driver_sched, &mut NoopDriver::default()),
            "the driver must always receive Shutdown on Quit"
        );
        assert!(
            eventually_shuts_down(&mut green_sched, &mut Never),
            "the green host must receive Shutdown on Quit when configured"
        );
        assert!(
            eventually_shuts_down(&mut forwarder_sched, &mut Never),
            "the renderer forwarder must receive Shutdown on Quit when configured"
        );
        assert!(
            eventually_shuts_down(&mut self_sched, &mut NoopEngine),
            "the engine must send itself Shutdown on Quit when self_handle is configured"
        );
    }
}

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
