//! The browser principal owns presentation and the only window loan. Frames
//! are drawn on the run queue, whose workers are WASI threads.
use super::{PlatformFrame, PlatformPixel};
use crate::display::{
    messages::*,
    ops::{DriverOut, PlatformOps, Pump, Refresh},
};
use actor_scheduler::{Bell, HandlerError, HandlerResult, WakeHandler, WorkerSpawner};

use std::{
    cell::RefCell,
    ops::{Deref, DerefMut},
    sync::Arc,
    time::{Duration, Instant},
};

#[link(wasm_import_module = "scheduler")]
unsafe extern "C" {
    // No pointers cross the boundary. The host only queues a future task.
    safe fn request_callback(destination: u32);
}

/// The driver's address in the page's scheduler.
const DRIVER: u32 = 0;

/// Asks the page to dispatch the driver.
struct Page;

impl WakeHandler for Page {
    fn wake(&self) {
        request_callback(DRIVER);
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
    safe fn ready();
    safe fn present(pixels: *const PlatformPixel, gpu: bool);
}
thread_local! {
    static BELL:Arc<Bell>=Arc::new(Bell::new(Some(Arc::new(Page))));
    static TIMELINE:std::cell::Cell<Option<Instant>>=const {std::cell::Cell::new(None)};
    static EVENTS:RefCell<DriverOut>=RefCell::default();
    static EXTENT:RefCell<Option<[u32; 2]>>=const {RefCell::new(None)};
}

pub(crate) fn bell() -> Arc<Bell> {
    BELL.with(Arc::clone)
}

/// Link the program before the platform grants its first frame.
pub(crate) fn link(extent: [u32; 2]) {
    assert!(
        extent[0]
            .checked_mul(extent[1])
            .and_then(|pixels| pixels.checked_mul(4))
            .is_some_and(|n| n > 0)
    );
    EXTENT.with_borrow_mut(|p| assert!(p.replace(extent).is_none(), "duplicate browser program"));
}

mod events;

/// One observation per browser animation callback.
fn refresh(interval: Duration) {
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

/// The canvas pixels travel with the unique window loan.
pub struct PlatformMemory {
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
        &mut self.pixels
    }
}

impl PlatformMemory {
    fn new([width, height]: [u32; 2]) -> Self {
        Self {
            pixels: vec![PlatformPixel::default(); (width * height) as usize],
        }
    }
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
        let extent = EXTENT.with_borrow_mut(|p| p.take().expect("browser program not linked"));
        assert_eq!(extent, s.physical.as_array());
        let memory = PlatformMemory::new(extent);
        PlatformFrame::from_memory(
            memory,
            s.physical.width(),
            s.physical.height(),
            s.physical.width(),
        )
    }
    fn present(&mut self, window: Window) -> Result<Option<Window>, HandlerError> {
        let m = &window.frame.data;
        present(m.pixels.as_ptr(), false);
        Ok(Some(window))
    }
    fn handle_control(&mut self, c: DisplayControl, out: &mut DriverOut) -> HandlerResult {
        match c {
            DisplayControl::FrameAnswered | DisplayControl::FrameRate(_) => {
                unreachable!("the driver paces itself")
            }
            DisplayControl::RequestPaste { selection } => {
                out.event(DisplayEvent::PasteData {
                    selection,
                    text: String::new(),
                });
                Ok(())
            }
            DisplayControl::SetTitle { .. }
            | DisplayControl::SetSize { .. }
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
                ready();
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
    /// The page's thread may not wait. The bell asks the page to call again instead.
    fn pump(&mut self, _: Pump<'_>, out: &mut DriverOut) -> HandlerResult {
        EVENTS.with_borrow_mut(|events| std::mem::swap(out, events));
        Ok(())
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
