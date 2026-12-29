//! The browser principal owns presentation and the only window loan. The
//! renderer coordinates persistent stripe actors on dedicated WASI threads.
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
use pixelflow_graphics::Pixel;
use pixelflow_graphics::render::raster::Rasterizers;
use pixelflow_graphics::render::scene::{RenderTarget, Scene};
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

/// Launch a troupe's non-main actors through the browser's WASI thread host.
/// JavaScript observes each worker exit after `wasi_thread_start` returns.
pub struct WebWorkers;

impl WorkerSpawner for WebWorkers {
    fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        // Joining on the browser main thread would prevent callback dispatch.
        drop(
            std::thread::Builder::new()
                .spawn(worker)
                .expect("cannot start troupe worker"),
        );
    }
}

#[link(wasm_import_module = "display")]
unsafe extern "C" {
    safe fn ready();
    safe fn present(pixels: *const PlatformPixel, gpu: bool);
}
thread_local! {
    static WAKER:Arc<WebWaker>=Arc::new(WebWaker::new(0));
    static TIMELINE:std::cell::Cell<Option<Instant>>=const {std::cell::Cell::new(None)};
    static EVENTS:RefCell<DriverOut>=RefCell::default();
    static PROGRAM:RefCell<Option<Program>>=const {RefCell::new(None)};
}

pub(crate) fn waker() -> Arc<WebWaker> {
    WAKER.with(Arc::clone)
}

struct Program {
    extent: [u32; 2],
    threads: usize,
}

/// Link the program before the platform grants its first frame.
pub(crate) fn link(extent: [u32; 2], threads: usize) {
    assert!(
        extent[0]
            .checked_mul(extent[1])
            .and_then(|pixels| pixels.checked_mul(4))
            .is_some_and(|n| n > 0)
    );
    assert!(threads > 0 && threads <= extent[1] as usize);
    PROGRAM.with_borrow_mut(|p| {
        assert!(
            p.replace(Program { extent, threads }).is_none(),
            "duplicate browser program"
        )
    });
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
    EVENTS.with_borrow_mut(|out| {
        assert!(
            out.refresh
                .replace(Refresh {
                    timestamp,
                    target_timestamp: timestamp + interval,
                    refresh_interval: interval
                })
                .is_none(),
            "refresh already queued"
        )
    });
}

/// Drain one turn on the browser principal.
pub fn dispatch(
    inbox: &mut actor_scheduler::SchedulerFor<super::PlatformDriver>,
    driver: &mut super::PlatformDriver,
) -> bool {
    WAKER.with(|w| w.dispatch(inbox, driver))
}

/// Storage and raster endpoints travel together with the unique window loan.
pub struct PlatformMemory {
    pixels: Vec<PlatformPixel>,
    surface: pixelflow_codegen::webgpu::Surface,
    extent: [u32; 2],
    raster: Rasterizers,
    gpu: bool,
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
    fn new(
        Program {
            extent: [width, height],
            threads,
        }: Program,
    ) -> Self {
        Self {
            pixels: vec![PlatformPixel::default(); (width * height) as usize],
            surface: pixelflow_codegen::webgpu::Surface::new(),
            extent: [width, height],
            raster: Rasterizers::new(threads, WebWorkers),
            gpu: false,
        }
    }
}

impl crate::testing::TestMemory for PlatformMemory {
    fn with_extent(width: u32, height: u32) -> (Self, u32) {
        let memory = Self::new(Program {
            extent: [width, height],
            threads: 1,
        });
        (memory, width)
    }
}

impl RenderTarget<PlatformPixel> for PlatformMemory {
    fn render_scene(mut frame: PlatformFrame, scene: &Scene, threads: usize) -> PlatformFrame {
        let memory = &mut frame.data;
        assert_eq!(threads, memory.raster.threads());
        let [w, h] = memory.extent;
        match scene {
            Scene::WebGpu(submission) => {
                memory.gpu = true;
                submission
                    .program()
                    .render(&mut memory.surface)
                    .expect("render WebGPU scene into canvas");
            }
            Scene::Packed(packed) => {
                if packed.present(&mut memory.surface) {
                    memory.gpu = true;
                    return frame;
                }
                memory.gpu = false;
                assert_eq!(Some(packed.shifts()), PlatformPixel::packed_shifts());
                let mut target = pixelflow_graphics::render::Frame::<PlatformPixel, _>::from_memory(
                    memory.pixels.as_mut_slice(),
                    w,
                    h,
                    w,
                );
                let pitch = w as usize;
                memory
                    .raster
                    .pixels(packed.manifold(), target.as_u32_slice_mut(), pitch, pitch);
            }
            Scene::CellGrid(grid) => {
                memory.gpu = false;
                assert_eq!(Some(grid.shifts()), PlatformPixel::packed_shifts());
                let mut target = pixelflow_graphics::render::Frame::<PlatformPixel, _>::from_memory(
                    memory.pixels.as_mut_slice(),
                    w,
                    h,
                    w,
                );
                let pitch = w as usize;
                memory.raster.render(
                    target.as_u32_slice_mut(),
                    pitch,
                    grid.band_rows(),
                    |rows, out| {
                        grid.collapse_rows(
                            pixelflow_core::IndexRange::new(0, rows.start, pitch, rows.len()),
                            out,
                            pitch,
                        );
                    },
                );
            }
        }
        frame
    }
}

/// Browser callbacks supply events. Only the driver presents completed frames.
pub struct WebOps;
impl PlatformOps for WebOps {
    const FRAMES: usize = 1;
    fn allocate(&mut self, s: &Surface) -> PlatformFrame {
        let program = PROGRAM.with_borrow_mut(|p| p.take().expect("browser program not linked"));
        assert_eq!(program.extent, [s.frame_width, s.frame_height]);
        let memory = PlatformMemory::new(program);
        PlatformFrame::from_memory(memory, s.frame_width, s.frame_height, s.frame_width)
    }
    fn handle_data(&mut self, msg: DisplayData, out: &mut DriverOut) -> HandlerResult {
        let DisplayData::Present { window } = msg;
        let m = &window.frame.data;
        present(m.pixels.as_ptr(), m.gpu);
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
                    surface: Surface {
                        id: WindowId::PRIMARY,
                        width_px: settings.width,
                        height_px: settings.height,
                        frame_width: settings.width,
                        frame_height: settings.height,
                        scale: 1.,
                    },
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
