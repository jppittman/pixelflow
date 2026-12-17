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
use actor_scheduler::{ActorStatus, HandlerError, HandlerResult, SystemStatus};
use actor_scheduler_web::{WebWaker, WebWorkers};
use pixelflow_core::lattice::manifold::image::Drawing;
use pixelflow_graphics::Pixel;
use pixelflow_graphics::render::raster::Rasterizers;
use pixelflow_graphics::render::scene::{Backend, RenderTarget, Scene};
use std::{
    cell::RefCell,
    ops::{Deref, DerefMut},
    sync::Arc,
    time::{Duration, Instant},
};

#[link(wasm_import_module = "display")]
unsafe extern "C" {
    safe fn ready();
    safe fn present(
        pixels: *const PlatformPixel,
        args: *const f32,
        count: usize,
        gpu: bool,
        tables: *const u8,
        length: usize,
        resident: usize,
        used: usize,
        total: usize,
    );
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
    image: &'static [u8],
    arguments: usize,
    threads: usize,
}

/// Link the program before the platform grants its first frame.
fn link(extent: [u32; 2], image: &'static [u8], arguments: usize, threads: usize) {
    assert!(
        extent[0]
            .checked_mul(extent[1])
            .and_then(|pixels| pixels.checked_mul(4))
            .is_some_and(|n| n > 0)
    );
    assert!(threads > 0 && threads <= extent[1] as usize);
    PROGRAM.with_borrow_mut(|p| {
        assert!(
            p.replace(Program {
                extent,
                image,
                arguments,
                threads
            })
            .is_none(),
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
    extent: [u32; 2],
    image: &'static [u8],
    drawing: Option<Box<Drawing>>,
    tables: Option<Vec<f32>>,
    stats: [usize; 3],
    raster: Rasterizers,
    args: Box<[f32]>,
    backend: Backend,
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
            image,
            arguments,
            threads,
        }: Program,
    ) -> Self {
        Self {
            pixels: vec![PlatformPixel::default(); (width * height) as usize],
            extent: [width, height],
            image,
            drawing: None,
            tables: None,
            stats: [0; 3],
            raster: Rasterizers::new(threads, WebWorkers),
            args: vec![0.; arguments].into_boxed_slice(),
            backend: Backend::Simd,
        }
    }
}
fn upload(drawing: &Drawing, raster: &mut Rasterizers) -> Vec<f32> {
    let closed = drawing.capture(|n, claim| raster.run(n, 1, |range| claim(range.start)));
    let mut tables = Vec::new();
    for b in &closed.link_signature().expanded.buffers {
        let (_, data) = closed
            .buffer_data()
            .find(|(id, _)| *id == b.id)
            .expect("missing GPU table");
        tables.extend_from_slice(data);
    }
    tables
}
impl RenderTarget<PlatformPixel> for PlatformMemory {
    fn render_scene(mut frame: PlatformFrame, scene: &Scene, threads: usize) -> PlatformFrame {
        let memory = &mut frame.data;
        assert_eq!(threads, memory.raster.threads());
        let [w, h] = memory.extent;
        let bound;
        let program = match scene {
            Scene::Packed(packed) => {
                assert_eq!(Some(packed.shifts()), PlatformPixel::packed_shifts());
                memory.backend = Backend::Simd;
                packed.manifold()
            }
            Scene::Linked { backend, args } => {
                memory.backend = *backend;
                memory.args.copy_from_slice(args);
                let drawing = memory
                    .drawing
                    .get_or_insert_with(|| Box::new(Drawing::new(memory.image)));
                if *backend == Backend::WebGpu {
                    memory
                        .tables
                        .get_or_insert_with(|| upload(drawing, &mut memory.raster));
                    memory.stats = drawing.residency();
                    return frame;
                }
                bound = drawing.bind([w, h], args);
                memory.stats = drawing.residency();
                &bound
            }
        };
        let mut target = pixelflow_graphics::render::Frame::<PlatformPixel, _>::from_memory(
            memory.pixels.as_mut_slice(),
            w,
            h,
            w,
        );
        let pitch = w as usize;
        memory
            .raster
            .pixels(program, target.as_u32_slice_mut(), pitch, pitch);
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
    fn handle_data(
        &mut self,
        DisplayData::Present { window }: DisplayData,
        out: &mut DriverOut,
    ) -> HandlerResult {
        let m = &window.frame.data;
        present(
            m.pixels.as_ptr(),
            m.args.as_ptr(),
            m.args.len(),
            m.backend == Backend::WebGpu,
            m.tables
                .as_ref()
                .map_or(std::ptr::null(), |v| v.as_ptr().cast()),
            m.tables.as_ref().map_or(0, |v| v.len() * 4),
            m.stats[0],
            m.stats[1],
            m.stats[2],
        );
        out.blitted(window);
        Ok(())
    }
    fn handle_control(&mut self, c: DisplayControl, _: &mut DriverOut) -> HandlerResult {
        panic!("unsupported Web control {c:?}")
    }
    fn handle_management(&mut self, msg: DisplayMgmt, out: &mut DriverOut) -> HandlerResult {
        let DisplayMgmt::Create { settings } = msg else {
            panic!("unexpected Web management {msg:?}")
        };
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
pub use session::{Bundle, launch, with_engine};

/// Include the host compiler's scene data in the WASI application.
#[macro_export]
macro_rules! web_scene {
    () => {{
        let (size, slots, defaults) = include!(concat!(env!("PIXELFLOW_BUILD"), "/bindings.rs"));
        $crate::platform::web::Bundle {
            size,
            slots,
            defaults,
            image: include_bytes!(concat!(env!("PIXELFLOW_BUILD"), "/scene.pfl")),
        }
    }};
}
