//! Whole runs: a platform with no window server, the engine on the shared run queue, and every
//! way a run can end.

use super::*;
use crate::api::private::{EngineControl, EngineData, WindowId};
use crate::api::public::{
    AppData, AppManagement, EngineEvent, EngineEventControl, EngineEventData, EngineHandle,
    WindowDescriptor,
};
use crate::display::messages::{DisplayControl, DisplayEvent, DisplayMgmt, Surface, Window};
use crate::display::ops::{DriverOut, Pump, Refresh};
use crate::geometry::LogicalSize;
use crate::pixel::PlatformFrame;
use crate::testing::black_scene;
use actor_scheduler::mealy::PortTarget;
use actor_scheduler::spsc::{SpscSender, TryRecvError, spsc_channel};
use actor_scheduler::{HandlerResult, TrySendError};
use pixelflow_graphics::render::scene::{Scene, constant_scene_for};
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

const SIDE: u32 = 8;
const PATIENCE: Duration = Duration::from_secs(20);

/// A screen that refreshes whenever the driver looks.
struct Screen {
    shown: Arc<AtomicUsize>,
    /// Closes the window once this many frames have been shown.
    close_after: usize,
    /// The window the user has just closed.
    closed: Option<WindowId>,
    /// What the user does as soon as there is a window.
    input: Vec<DisplayEvent>,
}

const NEVER: usize = usize::MAX;

impl PlatformOps for Screen {
    const FRAMES: usize = 2;

    fn allocate(&mut self, surface: &Surface) -> PlatformFrame {
        crate::testing::frame(surface.physical.width(), surface.physical.height())
    }

    fn present(&mut self, window: Window) -> Result<Option<Window>, HandlerError> {
        if self.shown.fetch_add(1, Ordering::Relaxed) + 1 == self.close_after {
            self.closed = Some(window.id);
        }
        Ok(Some(window))
    }

    fn handle_control(&mut self, _: DisplayControl, _: &mut DriverOut) -> HandlerResult {
        Ok(())
    }

    fn handle_management(&mut self, msg: DisplayMgmt, out: &mut DriverOut) -> HandlerResult {
        if let DisplayMgmt::Create { settings } = msg {
            out.event(DisplayEvent::WindowCreated {
                surface: Surface::from_logical(WindowId::PRIMARY, settings.size, 1.0),
            });
            for event in self.input.drain(..) {
                out.event(event);
            }
        }
        Ok(())
    }

    fn pump(&mut self, _: Pump<'_>, out: &mut DriverOut) -> HandlerResult {
        std::thread::yield_now();
        if let Some(id) = self.closed.take() {
            out.event(DisplayEvent::CloseRequested { id });
        }
        let now = Instant::now();
        out.refresh = Some(Refresh {
            timestamp: now,
            target_timestamp: now,
            refresh_interval: Duration::from_secs(1),
        });
        Ok(())
    }
}

/// An engine on a thread that stands in for the platform's.
struct Running {
    shown: Arc<AtomicUsize>,
    ended: Receiver<std::thread::Result<Result<(), String>>>,
}

impl Running {
    fn start(engine: EngineTroupe, close_after: usize) -> Self {
        Self::start_with(engine, close_after, Vec::new())
    }

    fn start_with(engine: EngineTroupe, close_after: usize, input: Vec<DisplayEvent>) -> Self {
        let shown = Arc::<AtomicUsize>::default();
        let screen = Screen {
            shown: Arc::clone(&shown),
            close_after,
            closed: None,
            input,
        };
        let (end, ended) = channel();
        std::thread::spawn(move || {
            let run = std::panic::AssertUnwindSafe(|| {
                engine.raise(screen).play().map_err(|e| e.to_string())
            });
            end.send(std::panic::catch_unwind(run))
                .expect("the test waits");
        });
        Self { shown, ended }
    }

    fn until_shown(&self, frames: usize) {
        let start = Instant::now();
        while self.shown.load(Ordering::Relaxed) < frames {
            assert!(start.elapsed() < PATIENCE, "the picture froze");
            std::thread::yield_now();
        }
    }

    /// The run ends because somebody quit. `play` returns only once every mailbox that sends to
    /// the driver has left the queue.
    fn quits(self) {
        self.ended
            .recv_timeout(PATIENCE)
            .expect("the run ends")
            .expect("nothing panicked on the driver's thread")
            .expect("somebody quit");
    }

    /// The run ends, and says that it failed.
    fn fails(self) {
        let end = self.ended.recv_timeout(PATIENCE).expect("the run ends");
        assert!(!matches!(end, Ok(Ok(()))), "a failed run looks like a quit");
    }
}

fn engine() -> EngineTroupe {
    let performance = PerformanceConfig {
        target_fps: 100_000,
        render_threads: 2,
        ..Default::default()
    };
    EngineTroupe::assemble(Arc::new(Bell::new(None)), &performance)
}

fn window() -> WindowDescriptor {
    WindowDescriptor {
        size: LogicalSize::new(SIDE, SIDE),
        ..Default::default()
    }
}

/// An application in the engine's mailbox. `gone` closes when it is dropped.
struct Inline<F> {
    answer: F,
    _gone: Sender<()>,
}

impl<F: FnMut(&EngineEvent) -> Option<Scene>> Transducer for Inline<F> {
    type Input = EngineEvent;
    type Output = Option<Scene>;
    fn step(&mut self, event: EngineEvent) -> Result<Self::Output, HandlerError> {
        Ok((self.answer)(&event))
    }
}

fn wants_a_frame(event: &EngineEvent) -> bool {
    matches!(
        event,
        EngineEvent::Data(EngineEventData::RequestFrame { .. })
    )
}

fn black(event: &EngineEvent) -> Option<Scene> {
    wants_a_frame(event).then(|| black_scene([SIDE, SIDE]))
}

/// Register `answer`, and run until `close_after` frames were shown.
fn run_inline(
    close_after: usize,
    answer: impl FnMut(&EngineEvent) -> Option<Scene> + Send + 'static,
) -> (Running, EngineHandle, Receiver<()>) {
    let mut engine = engine();
    let (alive, gone) = channel();
    let app = Inline {
        answer,
        _gone: alive,
    };
    let handle = engine
        .engine_handle()
        .register_transducer(app, window())
        .expect("registers");
    (Running::start(engine, close_after), handle, gone)
}

fn assert_dropped(gone: &Receiver<()>) {
    assert_eq!(
        gone.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Disconnected),
        "a mailbox outlived the run"
    );
}

#[test]
fn closing_the_window_tells_the_application_and_ends_the_run() {
    let (heard, closes) = channel();
    let (running, _handle, gone) = run_inline(3, move |event| {
        if matches!(
            event,
            EngineEvent::Control(EngineEventControl::CloseRequested)
        ) {
            heard.send(()).expect("the test listens");
        }
        black(event)
    });
    running.quits();
    assert_eq!(closes.try_iter().count(), 1);
    assert_dropped(&gone);
}

#[test]
fn an_application_can_quit_while_frames_are_being_drawn() {
    for quit in [
        Message::Management(AppManagement::Quit),
        Message::Control(EngineControl::Quit),
    ] {
        let (running, handle, gone) = run_inline(NEVER, black);
        running.until_shown(3);
        handle.send(quit).expect("the engine is running");
        running.quits();
        assert_dropped(&gone);
        assert!(
            handle
                .send(Message::Management(AppManagement::Bell))
                .is_err(),
            "the mailbox that hears the application is gone"
        );
    }
}

#[test]
fn a_run_goes_on_after_the_application_drops_its_handle() {
    let (running, handle, gone) = run_inline(3, black);
    drop(handle);
    running.quits();
    assert_dropped(&gone);
}

#[test]
fn an_application_that_panics_ends_the_run() {
    let mut frames = 0;
    let (running, _handle, _gone) = run_inline(NEVER, move |event| {
        frames += usize::from(wants_a_frame(event));
        assert!(frames < 3, "a bug in the application");
        black(event)
    });
    running.fails();
}

/// The renderer dies while computing a lazy tile for a frame in flight.
#[test]
fn a_renderer_that_dies_ends_the_run() {
    use pixelflow_core::TileTable;
    use pixelflow_graphics::render::cell_grid::{
        CELL_STRIDE, CellGridMetrics, CellGridShape, CellGridSnapshot, CellGridView, GridCell,
    };
    let table = Arc::new(TileTable::new(4, [2, 1]));
    let origin = table
        .insert(|| panic!("a bug in a lazy tile recipe"))
        .expect("free slot");
    let [aw, ah] = table.extent();
    let shape = CellGridShape {
        cols: 1,
        rows: 1,
        atlas_width: aw as u32,
        atlas_height: ah as u32,
        frame_w: SIDE,
        frame_h: SIDE,
    };
    let metrics = CellGridMetrics {
        cell_w: SIDE as f32,
        cell_h: SIDE as f32,
        density: 1.0,
        tile_w: 4,
        tile_h: 4,
        scale: 1.0,
    };
    let mut cells = vec![0.0f32; CELL_STRIDE];
    GridCell::write_row(
        &mut cells,
        std::iter::once(GridCell {
            origin,
            foreground: [1.0; 4],
            background: [0.0, 0.0, 0.0, 1.0],
        }),
    );
    let scene: Scene = CellGridView::default()
        .frame(
            shape,
            metrics,
            CellGridSnapshot {
                cells: Arc::new(cells),
                atlas: table.into(),
                border: [0.0; 4],
            },
        )
        .into();
    let (running, _handle, _gone) = run_inline(NEVER, move |event| {
        wants_a_frame(event).then(|| scene.clone())
    });
    running.fails();
}

/// A driver that lends a buffer nobody asked for is a bug the coordinator refuses to survive.
#[test]
fn a_coordinator_that_dies_ends_the_run() {
    use crate::display::messages::Generation;
    let loan = || {
        let meta = WindowMeta {
            id: WindowId::PRIMARY,
            logical: LogicalSize::new(SIDE, SIDE),
            scale: 1.0,
            generation: Generation::NONE,
        };
        Message::Data(EngineData::WindowGranted(Window::rejoin(
            crate::testing::frame(SIDE, SIDE),
            meta,
        )))
    };
    let (running, handle, _gone) = run_inline(NEVER, |_| None);
    for _ in 0..2 {
        handle.send(loan()).expect("the engine is running");
    }
    running.fails();
}

#[test]
fn a_run_nobody_registered_for_fails_at_once() {
    let mut engine = engine();
    drop(engine.engine_handle());
    Running::start(engine, NEVER).fails();
}

/// An application with an actor of its own, behind a small ring.
struct External(SpscSender<EngineEvent>);

impl PortTarget<EngineEvent> for External {
    fn try_deliver(&self, event: EngineEvent) -> Result<(), TrySendError<EngineEvent>> {
        self.0.try_send(event)
    }
}

/// The application talks more than it listens. Its commands fill every ring between it and the
/// driver while its own ring is full of events, and everything still moves.
#[test]
fn full_rings_in_both_directions_do_not_stop_the_run() {
    const FLOOD: usize = 5_000;
    let mut engine = engine();
    let (port, mut events) = spsc_channel(1);
    let handle = engine
        .engine_handle()
        .register(External(port), window())
        .expect("registers");
    let running = Running::start(engine, NEVER);

    for n in 0..FLOOD {
        handle
            .send(Message::Management(AppManagement::SetTitle(n.to_string())))
            .expect("the engine takes commands while its events wait");
    }
    let start = Instant::now();
    while running.shown.load(Ordering::Relaxed) < 3 {
        assert!(start.elapsed() < PATIENCE, "the picture froze");
        match events.try_recv() {
            Ok(EngineEvent::Data(EngineEventData::RequestFrame { target, .. })) => {
                let scene = black_scene([SIDE, SIDE]);
                handle
                    .send(Message::Data(EngineData::FromApp(AppData::RenderFrame {
                        target,
                        scene,
                    })))
                    .expect("the engine is running");
            }
            Ok(_) => {}
            Err(TryRecvError::Empty) => std::thread::yield_now(),
            Err(TryRecvError::Disconnected) => panic!("the engine left"),
        }
    }
    // The application stops listening here, so an event is waiting for it when it quits.
    handle
        .send(Message::Management(AppManagement::Quit))
        .expect("the engine is running");
    running.quits();
}

#[test]
fn an_application_that_leaves_ends_the_run() {
    let mut engine = engine();
    let (port, events) = spsc_channel(1);
    let _handle = engine
        .engine_handle()
        .register(External(port), window())
        .expect("registers");
    drop(events);
    Running::start(engine, NEVER).fails();
}

/// The application stops listening without leaving, and the user closes the window. The ring
/// between them is full, so the application cannot be told, and the run may not go on for ever.
#[test]
fn an_application_that_stops_listening_ends_the_run() {
    // Behind a port that is full, and behind an engine mailbox that is full too.
    let stuck = [3, 2 * LANE_ROOM].map(|unheard| {
        let mut engine = engine();
        let (port, events) = spsc_channel(1);
        let handle = engine
            .engine_handle()
            .register(External(port), window())
            .expect("registers");
        let id = WindowId::PRIMARY;
        let mut input = vec![DisplayEvent::CloseRequested { id }];
        input.resize_with(unheard + 1, || DisplayEvent::FocusGained { id });
        input.rotate_left(1);
        let running = Running::start_with(engine, NEVER, input);
        (running, handle, events)
    });
    for (running, _handle, _events) in stuck {
        running.fails();
    }
}

/// The renderer answers on the coordinator's own ring. It leaves when the coordinator drops its
/// handle, and whoever waits for the run to end waits for the frame it is drawing.
#[test]
fn the_run_lasts_until_the_renderer_has_finished_its_frame_and_left() {
    use crate::display::messages::Generation;
    use pixelflow_graphics::render::renderer::RenderRequest;

    const LARGE: u32 = 2048;
    let (coordinator, mut drawn) = green_channel(8, RunQueue::shared().place().waker());
    let (running, quits) = channel();
    let renderer = start_renderer(
        2,
        Completions {
            coordinator,
            _quits: running,
        },
    );
    let meta = WindowMeta {
        id: WindowId(1),
        logical: LogicalSize::new(LARGE, LARGE),
        scale: 1.0,
        generation: Generation::NONE,
    };
    renderer
        .send(Message::Data(RenderRequest {
            scene: constant_scene_for::<PlatformPixel>([1.0; 4], [LARGE; 2]),
            frame: crate::testing::frame(LARGE, LARGE),
            meta,
        }))
        .expect("the renderer is running");
    drop(renderer);

    assert_eq!(
        quits.recv_timeout(PATIENCE),
        Err(RecvTimeoutError::Disconnected)
    );
    let response = drawn.try_recv().expect("the frame came home first");
    assert_eq!(response.meta.logical.width(), LARGE);
    assert!(response.render_time.is_some());
    assert!(matches!(drawn.try_recv(), Err(TryRecvError::Disconnected)));
}
