//! The browser principal owns presentation and the only window loan. The
//! renderer coordinates persistent stripe actors on dedicated WASI threads.
use super::{PlatformFrame, PlatformPixel};
use crate::{
    display::{
        messages::*,
        ops::{DriverOut, PlatformOps},
    },
    input::{KeySymbol, Modifiers},
    vsync_actor::Refresh,
};
use actor_scheduler::{
    Actor, ActorHandle, ActorScheduler, ActorStatus, HandlerError, HandlerResult, Message,
    SystemStatus, WorkerSpawner,
};
use actor_scheduler_web::{WebWaker, WebWorkers};
use pixelflow_graphics::render::scene::{Backend, RenderTarget, Scene};
use std::{
    cell::RefCell,
    ops::{Deref, DerefMut},
    sync::{Arc, Barrier},
    time::{Duration, Instant},
};

#[link(wasm_import_module = "display")]
unsafe extern "C" {
    safe fn ready();
    safe fn present(pixels: *const PlatformPixel, args: *const f32, count: usize, gpu: bool);
}
#[link(wasm_import_module = "pixels")]
unsafe extern "C" {
    fn collapse(first: u32, end: u32, tables: usize, args: usize, output: usize);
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
    tables: &'static [u8],
    arguments: usize,
    threads: usize,
}

/// Link the program before the platform grants its first frame.
pub fn link(extent: [u32; 2], tables: &'static [u8], arguments: usize, threads: usize) {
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
                tables,
                arguments,
                threads
            })
            .is_none(),
            "duplicate browser program"
        )
    });
}

/// Queue a browser key for the driver's next scheduler turn.
pub fn key(c: char) {
    EVENTS.with_borrow_mut(|out| {
        out.event(DisplayEvent::Key {
            id: WindowId::PRIMARY,
            symbol: KeySymbol::Char(c),
            modifiers: Modifiers::empty(),
            text: None,
        })
    });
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

struct Job {
    args: usize,
    output: usize,
}
struct Stripe {
    first: u32,
    end: u32,
    tables: &'static [u8],
    done: Arc<Barrier>,
}
impl Actor<Job, (), ()> for Stripe {
    fn handle_data(&mut self, job: Job) -> HandlerResult {
        // SAFETY: the renderer owns this frame through the barrier. Each
        // actor receives a disjoint row slice and read-only arguments.
        unsafe {
            collapse(
                self.first,
                self.end,
                self.tables.as_ptr() as usize,
                job.args,
                job.output,
            );
        }
        self.done.wait();
        Ok(())
    }
    fn handle_control(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected stripe control")
    }
    fn handle_management(&mut self, (): ()) -> HandlerResult {
        panic!("unexpected stripe management")
    }
    fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

/// Storage and stripe endpoints travel together with the unique window loan.
pub struct PlatformMemory {
    pixels: Vec<PlatformPixel>,
    stripes: Vec<(usize, ActorHandle<Job, (), ()>)>,
    done: Arc<Barrier>,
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
            tables,
            arguments,
            threads,
        }: Program,
    ) -> Self {
        let done = Arc::new(Barrier::new(threads + 1));
        let row = |i: usize| (height as usize * i / threads) as u32;
        let stripes = (0..threads)
            .map(|i| {
                let (first, end) = (row(i), row(i + 1));
                let mut actor = Stripe {
                    first,
                    end,
                    tables,
                    done: done.clone(),
                };
                let (handle, mut inbox) = ActorScheduler::new(1, 2);
                WebWorkers.spawn(move || {
                    inbox.run(&mut actor);
                });
                ((first * width) as usize, handle)
            })
            .collect();
        Self {
            pixels: vec![PlatformPixel::default(); (width * height) as usize],
            stripes,
            done,
            args: vec![0.; arguments].into_boxed_slice(),
            backend: Backend::Simd,
        }
    }
}
impl RenderTarget<PlatformPixel> for PlatformMemory {
    fn render_scene(mut frame: PlatformFrame, scene: &Scene, threads: usize) -> PlatformFrame {
        let memory = &mut frame.data;
        assert_eq!(threads, memory.stripes.len());
        memory.backend = scene.backend;
        memory.args.copy_from_slice(&scene.args);
        if scene.backend == Backend::WebGpu {
            return frame;
        }
        let output = memory.pixels.as_mut_ptr();
        for (offset, worker) in &memory.stripes {
            worker
                .send(Message::Data(Job {
                    args: memory.args.as_ptr() as usize,
                    output: output.wrapping_add(*offset) as usize,
                }))
                .expect("stripe actor unavailable");
        }
        memory.done.wait();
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
pub use session::{Bundle, with_engine};

/// Include the host compiler's scene data in the WASI application.
#[macro_export]
macro_rules! web_scene {
    () => {{
        let (size, slots, defaults) = include!(concat!(env!("PIXELFLOW_BUILD"), "/bindings.rs"));
        $crate::platform::web::Bundle {
            size,
            slots,
            defaults,
            tables: include_bytes!(concat!(env!("PIXELFLOW_BUILD"), "/tables.bin")),
        }
    }};
}
