//! The browser principal owns presentation and the only window loan. Frames
//! are drawn on the run queue, whose workers are WASI threads.
use super::{PlatformFrame, PlatformPixel};
use crate::{
    display::{
        messages::*,
        ops::{DriverOut, PlatformOps},
    },
    input::KeySymbol,
    vsync_actor::Refresh,
};
use actor_scheduler::{
    Actor, ActorScheduler, ActorStatus, HandlerError, HandlerResult, SystemStatus, WakeHandler,
    WorkerSpawner,
};
use std::{
    cell::RefCell,
    ops::{Deref, DerefMut},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

#[link(wasm_import_module = "scheduler")]
unsafe extern "C" {
    // No pointers cross the boundary. The host only queues a future task.
    safe fn request_callback(destination: u32);
}

/// The receiving event loop's address, preserved when a sender runs in
/// another worker. JavaScript owns the ports in each execution context.
pub struct WebWaker {
    destination: u32,
    pending: AtomicBool,
}

impl WakeHandler for WebWaker {
    fn wake(&self) {
        if !self.pending.swap(true, Ordering::AcqRel) {
            request_callback(self.destination);
        }
    }
}

impl WebWaker {
    /// Construct one shared notification token per receiving scheduler.
    #[must_use]
    pub const fn new(destination: u32) -> Self {
        Self {
            destination,
            pending: AtomicBool::new(false),
        }
    }

    /// Consume this scheduler's notification before draining its mailboxes.
    /// Return false when the browser should release the callback.
    #[must_use]
    pub fn dispatch<D, C, M>(
        &self,
        scheduler: &mut ActorScheduler<D, C, M>,
        actor: &mut impl Actor<D, C, M>,
    ) -> bool {
        // A producer either published before this exchange and the drain sees
        // its work, or it observes a free token and queues another callback.
        self.pending.swap(false, Ordering::AcqRel);
        scheduler.dispatch(actor).is_continue()
    }
}

/// Start run queue workers through the browser's WASI thread host.
/// JavaScript stops the threads that are left when the main driver finishes.
pub struct WebWorkers;

impl WorkerSpawner for WebWorkers {
    fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        // Joining on the browser main thread would prevent callback dispatch.
        drop(
            std::thread::Builder::new()
                .spawn(worker)
                .expect("cannot start a worker"),
        );
    }
}

#[link(wasm_import_module = "display")]
unsafe extern "C" {
    safe fn ready(sizing: Sizing);
    safe fn present(
        pixels: *const PlatformPixel,
        source: Picture,
        width: usize,
        height: usize,
        logical_width: u32,
        logical_height: u32,
    );
}
thread_local! {
    static WAKER:Arc<WebWaker>=Arc::new(WebWaker::new(0));
    static TIMELINE:std::cell::Cell<Option<Instant>>=const {std::cell::Cell::new(None)};
    static EVENTS:RefCell<DriverOut>=RefCell::default();
    static SCALE:std::cell::Cell<f64>=const {std::cell::Cell::new(1.)};
}

pub(crate) fn waker() -> Arc<WebWaker> {
    WAKER.with(Arc::clone)
}

/// The page follows its mount only for a resizable window.
#[repr(u32)]
enum Sizing {
    Fixed = 0,
    FollowMount = 1,
}

mod events;

/// Queue a character for the driver's next scheduler turn.
pub fn key(c: char) {
    events::send_key(KeySymbol::Char(c), 0);
}

/// One observation per browser animation callback.
pub fn refresh(interval: Duration) {
    // Animation time excludes the interval while the browser is suspended.
    let timestamp = TIMELINE.with(|clock| {
        let now = clock.get().map_or_else(Instant::now, |t| t + interval);
        clock.set(Some(now));
        now
    });
    // A driver that is still delivering earlier events reads only the latest refresh.
    EVENTS.with_borrow_mut(|out| {
        out.refresh = Some(Refresh {
            timestamp,
            target_timestamp: timestamp + interval,
            refresh_interval: interval,
        });
    });
}

/// Drain one turn on the browser principal.
pub fn dispatch(
    inbox: &mut ActorScheduler<DisplayData, DisplayControl, DisplayMgmt>,
    driver: &mut super::PlatformDriver,
) -> bool {
    WAKER.with(|w| w.dispatch(inbox, driver))
}

/// The browser presentation import selects the source of the completed picture.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Picture {
    Pixels = 0,
    Surface = 1,
}

/// Both pictures of the canvas travel together with the unique window loan.
pub struct PlatformMemory {
    surface: pixelflow::PlatformSurface,
    picture: Picture,
    pixels: Vec<PlatformPixel>,
}
impl std::fmt::Debug for PlatformMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebFrame")
            .field("pixels", &self.pixels.len())
            .finish()
    }
}
impl Deref for PlatformMemory {
    type Target = [PlatformPixel];
    fn deref(&self) -> &Self::Target {
        &self.pixels
    }
}
impl DerefMut for PlatformMemory {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.picture = Picture::Pixels;
        &mut self.pixels
    }
}

impl PlatformMemory {
    fn new([width, height]: [u32; 2]) -> Self {
        Self {
            surface: pixelflow::PlatformSurface::new(),
            picture: Picture::Pixels,
            pixels: vec![
                PlatformPixel::default();
                (width as usize)
                    .checked_mul(height as usize)
                    .expect("browser frame size overflow")
            ],
        }
    }
}

impl pixelflow_graphics::render::scene::RenderTarget<PlatformPixel> for PlatformMemory {
    const SUBMIT: Option<fn(Self, &pixelflow::DeviceFrame) -> Self> = Some(|mut memory, draw| {
        draw.render(&mut memory.surface)
            .expect("render into the canvas");
        memory.picture = Picture::Surface;
        memory
    });
}

impl crate::testing::TestMemory for PlatformMemory {
    fn with_extent(width: u32, height: u32) -> (Self, u32) {
        (Self::new([width, height]), width)
    }
}

/// Browser callbacks supply events. Only the driver presents completed frames.
pub struct WebOps;
impl PlatformOps for WebOps {
    const FRAMES: usize = 1;
    fn allocate(&mut self, s: &Surface) -> PlatformFrame {
        let memory = PlatformMemory::new(s.physical.as_array());
        PlatformFrame::from_memory(
            memory,
            s.physical.width(),
            s.physical.height(),
            s.physical.width(),
        )
    }
    fn handle_data(&mut self, msg: DisplayData, out: &mut DriverOut) -> HandlerResult {
        let DisplayData::Present { window } = msg;
        let m = &window.frame.data;
        present(
            m.pixels.as_ptr(),
            m.picture,
            window.frame.width,
            window.frame.height,
            window.logical.width(),
            window.logical.height(),
        );
        out.blitted(window);
        Ok(())
    }
    fn handle_control(&mut self, c: DisplayControl, out: &mut DriverOut) -> HandlerResult {
        match c {
            DisplayControl::Pacing(_) | DisplayControl::Rendered(_) => {
                unreachable!("platform consumes pacing events")
            }
            DisplayControl::RequestPaste { selection } => {
                out.event(DisplayEvent::PasteData {
                    selection,
                    text: String::new(),
                });
                Ok(())
            }
            DisplayControl::SetSize { id, size } => {
                out.event(DisplayEvent::Resized {
                    surface: Surface::from_logical(id, size, SCALE.get()),
                });
                Ok(())
            }
            DisplayControl::SetTitle { .. }
            | DisplayControl::SetCursor { .. }
            | DisplayControl::ShowWindow { .. }
            | DisplayControl::HideWindow { .. }
            | DisplayControl::RequestRedraw { .. }
            | DisplayControl::Bell
            | DisplayControl::Copy { .. }
            | DisplayControl::ToggleFullscreen { .. } => Ok(()),
        }
    }
    fn handle_management(&mut self, msg: DisplayMgmt, out: &mut DriverOut) -> HandlerResult {
        match msg {
            DisplayMgmt::Create { settings } => {
                ready(if settings.resizable {
                    Sizing::FollowMount
                } else {
                    Sizing::Fixed
                });
                out.event(DisplayEvent::WindowCreated {
                    surface: Surface::from_logical(WindowId::PRIMARY, settings.size, 1.),
                });
            }
            // The context picks the rate, and a page has none before a gesture,
            // so there is no geometry to report yet.
            DisplayMgmt::CreateSink { settings } => session::Sinks::open(settings)?,
            // The page answers later, through `events`.
            DisplayMgmt::RequestAudioDevices => events::request_audio_devices(),
            DisplayMgmt::Destroy { id } => session::Sinks::close(id)?,
            other => panic!("unexpected Web management {other:?}"),
        }
        Ok(())
    }
    fn handle_os(
        &mut self,
        _: SystemStatus,
        out: &mut DriverOut,
    ) -> Result<ActorStatus, HandlerError> {
        EVENTS.with_borrow_mut(|events| std::mem::swap(out, events));
        Ok(ActorStatus::Idle)
    }
}

mod session;
pub(crate) mod worklet;
pub(crate) use session::start_session;

pub(super) fn set_memory_limit(_: std::num::NonZeroU64) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "Wasm memory already exists; send platformInit to the browser host before launch",
    ))
}

/// Start the same application function on every supported platform.
/// The browser calls the reactor after linking its memory and worker imports.
/// A non-success termination status fails startup in the browser host.
#[macro_export]
macro_rules! application {
    ($run:path) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn start() {
            let status = ::std::process::Termination::report($run());
            assert!(
                status == ::std::process::ExitCode::SUCCESS,
                "application startup failed"
            );
        }
    };
}
