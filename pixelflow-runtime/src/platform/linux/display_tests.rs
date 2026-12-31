//! `LinuxOps` against a real X server.
//!
//! Compiled only under `cfg(x11_display_tests)`, which `build.rs` sets when
//! `PIXELFLOW_X11_DISPLAY_TESTS` is set: by the CI job that starts Xvfb, and by nobody else.
//! A job that sets it has said a display is there, so a display that does not open fails the
//! test; nothing here skips.
//!
//! The job runs `shared` against an Xvfb with MIT-SHM and `heap` against one started with
//! `-extension MIT-SHM`, because Linux never falls back to heap memory by itself
//! (`docs/runtime/2026-12-11-zero-copy-presentation.md` §5 PR 2). Each module's tests first
//! assert the probe chose its memory, so a test run against the wrong server fails rather than
//! passing on the wrong path.

use super::LinuxOps;
use super::waker::X11Waker;
use crate::api::public::{WindowDescriptor, WindowId};
use crate::display::messages::{DisplayControl, DisplayEvent, DisplayMgmt, Surface, Window};
use crate::display::ops::{DriverOut, PlatformOps, Pump};
use crate::display::window_keeper::{Presented, WindowKeeper};
use crate::platform::linux::memory::{MemoryKind, X11Memory};
use actor_scheduler::Bell;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use x11::xlib;

/// The window every test opens: big enough for a pattern, small enough to read back whole.
const WINDOW: (u32, u32) = (96, 64);

/// How long a completion may take before the test calls it lost. The spike measured about
/// 0.5 ms; this is a bound on a hang, not a performance claim.
const COMPLETION_DEADLINE: Duration = Duration::from_secs(5);

/// The probe installs a process-wide Xlib error handler for its duration, so two tests on
/// threads of one process (plain `cargo test`) must not probe at once. Under nextest each test
/// is its own process and this is uncontended.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// A `LinuxOps` with its window created, and the surface the window reported.
struct Session {
    ops: LinuxOps,
    surface: Surface,
    _alone: MutexGuard<'static, ()>,
}

impl Session {
    /// Open the display (failing loudly if there is none), check the probe chose `expected`,
    /// and create the window.
    fn open(expected: MemoryKindName) -> Self {
        let alone = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
        let mut ops = LinuxOps::new(X11Waker::new()).unwrap_or_else(|e| {
            panic!(
                "PIXELFLOW_X11_DISPLAY_TESTS is set, so an X display was expected at \
                 DISPLAY={:?}, and it did not open: {e}",
                std::env::var("DISPLAY")
            )
        });
        assert_eq!(
            MemoryKindName::of(ops.memory),
            expected,
            "the probe chose {:?} on this server; this test is for {expected:?}",
            ops.memory
        );
        let mut out = DriverOut::default();
        ops.handle_management(
            DisplayMgmt::Create {
                settings: WindowDescriptor {
                    size: crate::geometry::LogicalSize::new(WINDOW.0, WINDOW.1),
                    title: "pixelflow x11 display test".into(),
                    resizable: true,
                    ..WindowDescriptor::default()
                },
            },
            &mut out,
        )
        .expect("creating the X window");
        let surface = out
            .events
            .iter()
            .find_map(|event| match event {
                DisplayEvent::WindowCreated { surface } => Some(*surface),
                _ => None,
            })
            .expect("Create reports WindowCreated");
        Self {
            ops,
            surface,
            _alone: alone,
        }
    }

    fn display(&self) -> *mut xlib::Display {
        self.ops.connection.display()
    }

    /// A round trip: every reply and event the server owes us is in Xlib's queue when it
    /// returns, and every request we sent (a detach included) has been executed.
    fn sync(&self) {
        // SAFETY: a round trip on a live connection.
        unsafe { xlib::XSync(self.display(), xlib::False) };
    }

    /// A keeper whose pool this platform allocated for `surface`, one frame already lent.
    fn lend(&mut self, keeper: &mut WindowKeeper, surface: Surface) -> Window {
        let ops = &mut self.ops;
        keeper.surface_changed(surface, |surface| ops.allocate(surface));
        keeper.request();
        keeper.pending_grant().expect("a fresh pool lends a frame")
    }

    /// Present `window`, returning it if it is free at once.
    fn present(&mut self, window: Window) -> Option<Window> {
        self.ops.present(window).expect("Present")
    }

    /// One non-blocking pass of the event pump, returning the frames it released.
    fn pump(&mut self) -> Vec<Window> {
        let mut out = DriverOut::default();
        self.ops.pump(Pump::Look, &mut out).expect("pump");
        out.released
    }

    /// Pump until nothing is in flight, returning every frame released on the way.
    ///
    /// # Panics
    ///
    /// Panics if a completion has not arrived within [`COMPLETION_DEADLINE`].
    fn pump_until_idle(&mut self) -> Vec<Window> {
        let deadline = Instant::now() + COMPLETION_DEADLINE;
        let mut all = Vec::new();
        while !self.ops.in_flight.is_empty() {
            assert!(
                Instant::now() < deadline,
                "{} frames still in flight after {COMPLETION_DEADLINE:?}",
                self.ops.in_flight.len()
            );
            self.sync();
            all.extend(self.pump());
        }
        all
    }
}

/// `MemoryKind` without its event number, which is the server's to choose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemoryKindName {
    Shared,
    Heap,
}

impl MemoryKindName {
    fn of(kind: MemoryKind) -> Self {
        match kind {
            MemoryKind::Shared { .. } => Self::Shared,
            MemoryKind::Heap => Self::Heap,
        }
    }
}

mod shared {
    use super::*;
    use crate::pixel::PlatformFrame;
    use crate::platform::linux::memory::SharedSegment;
    use pixelflow_core::Kernel;
    use pixelflow_graphics::render::scene::{Scene, compile_platform_packed};
    use pixelflow_graphics::scene3d::Rgba;
    use std::collections::HashSet;

    fn open() -> Session {
        Session::open(MemoryKindName::Shared)
    }

    fn segment(frame: &PlatformFrame) -> &SharedSegment {
        match &frame.data {
            X11Memory::Shared(segment) => segment,
            X11Memory::Heap(_) => panic!("a frame on a MIT-SHM display is heap memory"),
        }
    }

    /// A gradient, so a pixel in the wrong place reads back as the wrong value.
    fn gradient(width: u32, height: u32) -> Scene {
        let red = Kernel::x().mul(&Kernel::constant(1.0 / width as f32));
        let green = Kernel::y().mul(&Kernel::constant(1.0 / height as f32));
        let color = Rgba::from([red, green, Kernel::constant(0.25), Kernel::constant(1.0)]);
        Scene::from(compile_platform_packed(&color, [width, height]).frame())
    }

    /// The segment's pixels as the server reads them: put into a pixmap through MIT-SHM and
    /// read back. A pixmap, not the window, so nothing the window system draws over the
    /// window (a resize grip, a border) is mistaken for the data (§5 PR 2).
    fn server_view(session: &Session, frame: &PlatformFrame) -> Vec<u32> {
        let (width, height) = (frame.width as u32, frame.height as u32);
        let display = session.display();
        let window = session.ops.window.as_ref().expect("a window").window;
        // SAFETY: Xlib calls on a live connection; everything made here is freed here.
        unsafe {
            let depth = xlib::XDefaultDepth(display, xlib::XDefaultScreen(display)) as u32;
            let pixmap = xlib::XCreatePixmap(display, window, width, height, depth);
            let gc = xlib::XCreateGC(display, pixmap, 0, std::ptr::null_mut());
            let put = x11::xshm::XShmPutImage(
                display,
                pixmap,
                gc,
                segment(frame).image(),
                0,
                0,
                0,
                0,
                width,
                height,
                xlib::False,
            );
            assert_ne!(put, xlib::False, "XShmPutImage into the readback pixmap");
            let image = xlib::XGetImage(display, pixmap, 0, 0, width, height, !0, xlib::ZPixmap);
            assert!(!image.is_null(), "XGetImage of the readback pixmap");
            let mut pixels = Vec::with_capacity((width * height) as usize);
            for y in 0..height as i32 {
                for x in 0..width as i32 {
                    pixels.push(xlib::XGetPixel(image, x, y) as u32);
                }
            }
            xlib::XDestroyImage(image);
            xlib::XFreeGC(display, gc);
            xlib::XFreePixmap(display, pixmap);
            pixels
        }
    }

    /// SysV segments this process created that still exist, from `/proc/sysvipc/shm` (the
    /// table `ipcs -m` prints). Counted by creator pid, so segments other processes make while
    /// this test runs do not count.
    fn segments_we_created() -> usize {
        let table = std::fs::read_to_string("/proc/sysvipc/shm").expect("read /proc/sysvipc/shm");
        let mut lines = table.lines();
        let header: Vec<&str> = lines
            .next()
            .expect("a header row")
            .split_whitespace()
            .collect();
        let cpid = header
            .iter()
            .position(|column| *column == "cpid")
            .expect("a cpid column");
        let us = std::process::id().to_string();
        lines
            .filter(|row| row.split_whitespace().nth(cpid) == Some(us.as_str()))
            .count()
    }

    #[test]
    fn the_collapse_writes_into_the_segment_the_server_shows() {
        let mut session = open();
        let surface = session.surface;
        let (width, height) = (surface.physical.width(), surface.physical.height());
        let mut frame = session.ops.allocate(&surface);

        // The frame's memory is the segment itself: the same address the server reads.
        let base = frame.data.as_ptr().cast::<u8>();
        // SAFETY: the image lives as long as the frame.
        let image_data = unsafe { (*segment(&frame).image()).data.cast::<u8>() };
        assert_eq!(
            base,
            image_data.cast_const(),
            "the frame is not the segment's memory"
        );

        gradient(width, height).render(&mut frame);
        assert_eq!(
            frame.data.as_ptr().cast::<u8>(),
            base,
            "rendering moved the frame's memory"
        );

        let pitch = frame.pitch();
        let words = frame.as_u32_slice();
        let written: Vec<u32> = (0..height as usize)
            .flat_map(|y| words[y * pitch..y * pitch + width as usize].iter().copied())
            .collect();
        let distinct: HashSet<u32> = written.iter().copied().collect();
        assert!(
            distinct.len() > 1,
            "the collapse left the segment one value ({distinct:?}); a gradient was rendered"
        );

        // The visual's colour bits; the alpha byte is not shown.
        const RGB: u32 = 0x00ff_ffff;
        let shown = server_view(&session, &frame);
        let wrong = written
            .iter()
            .zip(&shown)
            .filter(|(ours, theirs)| *ours & RGB != *theirs & RGB)
            .count();
        assert_eq!(
            wrong,
            0,
            "{wrong} of {} pixels read back differently",
            written.len()
        );
    }

    #[test]
    fn a_shown_frame_comes_back_after_its_completion_event_and_exactly_once() {
        let mut session = open();
        let mut keeper = WindowKeeper::new(LinuxOps::FRAMES);
        let window = session.lend(&mut keeper, session.surface);
        let generation = window.generation;

        let emitted = session.present(window);
        assert!(
            emitted.is_none(),
            "a shared frame came back from the put itself, before the server read it"
        );
        assert_eq!(session.ops.in_flight.len(), 1);

        // The completion is now queued in Xlib, but no input has carried it in yet.
        session.sync();
        assert_eq!(
            session.ops.in_flight.len(),
            1,
            "a frame left flight with no event read"
        );

        let back = session.pump_until_idle();
        assert_eq!(back.len(), 1, "one put, {} releases", back.len());
        assert_eq!(back[0].generation, generation);

        session.sync();
        let again = session.pump();
        assert!(again.is_empty(), "a frame was released twice");
        keeper.rest(back.into_iter().next().expect("the released frame"));
        keeper.request();
        assert!(
            keeper.pending_grant().is_some(),
            "the released frame lends again"
        );
    }

    /// Rings land everywhere around the driver's last look at its mailbox, and each must end the
    /// wait that follows. A lost one hangs here, with a window and without.
    #[test]
    fn a_ring_ends_every_wait() {
        const RINGS: usize = 2_000;
        let mut session = open();
        let bell = Arc::new(Bell::new(Some(Arc::new(session.ops.waker.clone()))));
        let window = session.surface.id;
        for _ in 0..2 {
            let (ring, rung) = std::sync::mpsc::channel();
            let ringer = std::thread::spawn({
                let bell = Arc::clone(&bell);
                move || {
                    for _ in 0..RINGS {
                        ring.send(()).expect("the driver listens");
                        bell.ring();
                    }
                }
            });
            let mut heard = 0;
            while heard < RINGS {
                assert!(bell.answer(), "nobody sent a shutdown");
                heard += rung.try_iter().count();
                if heard < RINGS && !bell.is_rung() {
                    let mut out = DriverOut::default();
                    let wait = Pump::Wait(&bell);
                    session.ops.pump(wait, &mut out).expect("pump");
                }
            }
            ringer.join().expect("the ringer finished");
            if session.ops.window.is_some() {
                let destroy = DisplayMgmt::Destroy { id: window };
                session
                    .ops
                    .handle_management(destroy, &mut DriverOut::default())
                    .expect("the window was open");
            }
        }
    }

    /// Whether the server has the window mapped, after a round trip.
    fn mapped(session: &Session) -> bool {
        let window = session.ops.window.as_ref().expect("a window").window;
        session.sync();
        // SAFETY: the window is live on this connection, and the attributes are plain data.
        let attributes = unsafe {
            let mut attributes: xlib::XWindowAttributes = std::mem::zeroed();
            let status = xlib::XGetWindowAttributes(session.display(), window, &mut attributes);
            assert_ne!(status, 0, "the server knows the window");
            attributes
        };
        attributes.map_state != xlib::IsUnmapped
    }

    #[test]
    fn hiding_unmaps_the_window_and_showing_maps_it_again() {
        let mut session = Session::open(MemoryKindName::Shared);
        let id = session.surface.id;
        let control = |session: &mut Session, msg| {
            session
                .ops
                .handle_control(msg, &mut DriverOut::default())
                .expect("a window message")
        };
        assert!(mapped(&session), "a created window is shown");
        control(&mut session, DisplayControl::HideWindow { id });
        assert!(!mapped(&session));
        control(&mut session, DisplayControl::ShowWindow { id });
        assert!(mapped(&session));
        // Nothing is retained to repaint, so a redraw request changes nothing here.
        control(&mut session, DisplayControl::RequestRedraw { id });
        assert!(mapped(&session));
    }

    #[test]
    fn destroying_what_is_not_open_is_an_error_and_leaves_the_window() {
        let mut session = Session::open(MemoryKindName::Shared);
        let mut destroy = |id| {
            session
                .ops
                .handle_management(DisplayMgmt::Destroy { id }, &mut DriverOut::default())
        };
        let window = session.surface.id;
        assert!(destroy(WindowId(window.0 + 1)).is_err());
        destroy(window).expect("the window was still open");
        assert!(destroy(window).is_err(), "the window closed twice");
    }

    #[test]
    fn a_resize_storm_leaves_no_segment_behind() {
        /// More than the twenty cycles the spike ran clean.
        const RESIZES: u32 = 24;
        let mut session = open();
        let before = segments_we_created();
        let mut keeper = WindowKeeper::new(LinuxOps::FRAMES);
        let mut peak = before;
        let mut held: Option<Window> = None;

        for step in 0..RESIZES {
            let size = (WINDOW.0 - RESIZES + step, WINDOW.1 - RESIZES + step);
            let surface = Surface::from_physical(
                session.surface.id,
                crate::geometry::PhysicalSize::new(size.0, size.1),
                session.surface.scale,
            );
            // The resize supersedes the frame the renderer still holds.
            let lent = session.lend(&mut keeper, surface);
            peak = peak.max(segments_we_created());
            if let Some(stale) = held.take() {
                assert!(
                    matches!(keeper.presented(stale), Presented::Superseded),
                    "a frame from before the resize was not superseded"
                );
            }
            // Alternate: show this one (in flight across the next resize), or keep it.
            if step % 2 == 0 {
                let Presented::Blit(lent) = keeper.presented(lent) else {
                    panic!("a frame of the current size was superseded");
                };
                if let Some(back) = session.present(lent) {
                    keeper.rest(back);
                }
            } else {
                held = Some(lent);
            }
            for back in session.pump() {
                keeper.rest(back);
            }
        }
        drop(held);
        for back in session.pump_until_idle() {
            keeper.rest(back);
        }
        drop(keeper);

        assert!(
            peak >= before + LinuxOps::FRAMES,
            "the storm never had a pool of segments live (peak {peak}, before {before})"
        );
        // The detaches have been executed by the server once the round trip returns.
        session.sync();
        assert_eq!(
            segments_we_created(),
            before,
            "segments outlived their frames"
        );
    }
}

mod heap {
    use super::*;

    #[test]
    fn without_mit_shm_a_frame_is_heap_memory_presented_and_released_at_once() {
        let mut session = Session::open(MemoryKindName::Heap);
        let mut keeper = WindowKeeper::new(LinuxOps::FRAMES);
        let window = session.lend(&mut keeper, session.surface);
        assert!(
            matches!(window.frame.data, X11Memory::Heap(_)),
            "a frame on a display without MIT-SHM is not heap memory"
        );
        let generation = window.generation;

        let back = session
            .present(window)
            .expect("a heap frame comes back from the present itself");
        assert_eq!(back.generation, generation);
        assert!(
            session.ops.in_flight.is_empty(),
            "a heap frame waited for an event"
        );
    }
}
