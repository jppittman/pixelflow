//! The driver's ownership of the window's frame buffers.
//!
//! The buffers are **pulled, not pushed**: this type keeps them at rest, lends them out on
//! request, and takes them back after presentation. See §8 of
//! `docs/runtime/pixelflow-runtime-engine-mesh-migration.md` for why that direction rather than
//! the reverse — briefly, the OS decides the size, and the zero-copy design has the renderer
//! writing into memory only the platform can obtain.
//!
//! # Why this is platform-agnostic
//!
//! Nothing here is X11- or Cocoa-specific. The platform *makes* each frame
//! ([`PlatformOps::allocate`](super::ops::PlatformOps::allocate)), because only it can make memory
//! its compositor reads; this decides how many exist, which one is current, and who holds each.
//! Keeping that policy out of the `PlatformOps` impls means it is written once rather than
//! twice, and in particular not a second time in the macOS half, which cannot be compiled on a
//! Linux dev box (`docs/runtime/2026-12-11-zero-copy-presentation.md` §3.5).

use super::messages::{Generation, Surface, Window};
use crate::pixel::PlatformFrame;
use std::collections::VecDeque;

/// Observations and requests affecting the ownership of drawable memory.
pub enum WindowInput {
    /// Retire the old pool immediately, deferring allocation until demand.
    SurfaceChanged(Surface),
    /// Register demand for one drawable.
    Request,
    /// The renderer returned a frame for display.
    Present(Window),
    /// The compositor finished reading a buffer.
    Released(Window),
    /// Grant only after every resize and release in this batch is known.
    EndBatch,
}

/// An ownership transfer or a completed internal transition.
#[must_use]
pub enum WindowOutput {
    /// Materialize the latest surface and retry the pending grant.
    Allocate,
    /// Send exclusive ownership to the renderer.
    Grant(Window),
    /// Show the completed frame.
    Blit(Window),
    /// No external transfer.
    Idle,
}

impl actor_scheduler::mealy::Transducer for WindowKeeper {
    type Input = WindowInput;
    type Output = WindowOutput;
    fn step(&mut self, input: WindowInput) -> Result<WindowOutput, actor_scheduler::HandlerError> {
        match input {
            WindowInput::Present(window) => {
                if let Presented::Blit(window) = self.presented(window) {
                    return Ok(WindowOutput::Blit(window));
                }
            }
            WindowInput::Request => self.request(),
            WindowInput::Released(window) => self.rest(window),
            WindowInput::EndBatch => {
                if self.wanted && self.needs_pool && self.target().is_some() {
                    return Ok(WindowOutput::Allocate);
                }
                if let Some(window) = self.pending_grant() {
                    return Ok(WindowOutput::Grant(window));
                }
            }
            WindowInput::SurfaceChanged(surface) => self.observe(surface),
        }
        Ok(WindowOutput::Idle)
    }
}

/// What the driver should do with a buffer handed back to be presented.
///
/// Returned rather than acted on, because the blit itself is platform-specific and lives in the
/// `PlatformOps` impl. Making the two outcomes a type means the superseded case has to be
/// written down at the call site instead of being the branch someone forgets.
#[derive(Debug)]
#[must_use = "the buffer is inside; dropping this destroys a live framebuffer"]
pub enum Presented {
    /// Still a buffer the driver wants. Blit it, then give it back with [`WindowKeeper::rest`].
    Blit(Window),
    /// A resize replaced this buffer while it was out. Its pixels are internally consistent but
    /// the native window is a different shape now, so blitting it would show a stale-sized
    /// frame. The buffer is dropped here — by its owner, deliberately, which is the only way a
    /// buffer is ever allowed to die.
    Superseded,
}

/// Owns the window's frame pool on behalf of the driver: `frames` frames per generation, how
/// many being the platform's choice ([`PlatformOps::FRAMES`](super::ops::PlatformOps::FRAMES)).
#[derive(Debug)]
pub struct WindowKeeper {
    /// Frames per generation. At least one.
    frames: usize,
    /// Buffers of the current generation that nobody is drawing into or showing. At most
    /// `frames`.
    resting: VecDeque<Window>,
    /// The newest generation this keeper has observed. Anything older is a buffer a resize
    /// has replaced, wherever it currently is (renderer or platform).
    generation: Generation,
    /// Somebody asked for a buffer and has not been given one yet.
    ///
    /// Demand survives a missing surface, a minimized window, or a busy pool.
    /// The end of each driver batch joins that demand with current availability.
    wanted: bool,
    surface: Option<Surface>,
    needs_pool: bool,
}

impl WindowKeeper {
    /// No window yet; each window it is given will have `frames` frames.
    ///
    /// # Panics
    ///
    /// Panics if `frames` is zero: a pool of no frames can never grant one, and the renderer
    /// would wait forever without a word.
    #[must_use]
    pub fn new(frames: usize) -> Self {
        assert!(
            frames >= 1,
            "a window keeper needs at least one frame per window"
        );
        Self {
            frames,
            resting: VecDeque::with_capacity(frames),
            generation: Generation::NONE,
            wanted: false,
            surface: None,
            needs_pool: false,
        }
    }

    fn observe(&mut self, surface: Surface) {
        self.generation = self.generation.next();
        self.resting.clear();
        self.surface = Some(surface);
        self.needs_pool = true;
    }

    pub(super) fn target(&self) -> Option<super::messages::FrameTarget> {
        let surface = self.surface?;
        (!surface.physical.is_empty()).then_some(super::messages::FrameTarget {
            surface,
            generation: self.generation,
        })
    }

    /// Install a surface eagerly for callers managing their own pool outside the actor.
    pub fn surface_changed(
        &mut self,
        surface: Surface,
        allocate: impl FnMut(&Surface) -> PlatformFrame,
    ) {
        self.observe(surface);
        self.materialize(allocate);
    }

    pub(super) fn materialize(&mut self, mut allocate: impl FnMut(&Surface) -> PlatformFrame) {
        assert!(self.needs_pool, "duplicate pool allocation");
        let surface = self
            .target()
            .expect("allocation without drawable surface")
            .surface;
        self.needs_pool = false;
        let lattice = (
            surface.physical.width() as usize,
            surface.physical.height() as usize,
        );
        for _ in 0..self.frames {
            let frame = allocate(&surface);
            assert_eq!(
                (frame.width, frame.height),
                lattice,
                "the platform allocated a {}x{} frame for a surface whose lattice is {}x{}",
                frame.width,
                frame.height,
                lattice.0,
                lattice.1
            );
            self.resting.push_back(Window {
                id: surface.id,
                frame,
                logical: surface.logical,
                scale: surface.scale,
                generation: self.generation,
            });
        }
    }

    /// Somebody wants a buffer. Answered by [`pending_grant`](Self::pending_grant), now or as
    /// soon as one is free.
    ///
    /// Repeat requests collapse into the one outstanding want, which is why the renderer may
    /// re-ask freely — `RenderCoordinator` keeps at most one render in flight, so one ask
    /// produces at most one grant.
    pub fn request(&mut self) {
        self.wanted = true;
    }

    /// A buffer to hand out right now, if one is free and somebody is waiting for it.
    ///
    /// Call after anything that can change either half of that: a request arriving, a buffer
    /// coming back from presentation, or a resize making a new pool.
    #[must_use = "this is the grant; dropping it strands the renderer until its next request"]
    pub fn pending_grant(&mut self) -> Option<Window> {
        if !self.wanted {
            return None;
        }
        let window = self.resting.pop_front()?;
        self.wanted = false;
        Some(window)
    }

    /// Decide what to do with a buffer handed back for presentation.
    pub fn presented(&mut self, window: Window) -> Presented {
        if window.generation == self.generation {
            Presented::Blit(window)
        } else {
            log::debug!(
                "Discarding superseded buffer {} ({}x{} logical, {}x{} physical) - buffer {} is current",
                window.generation,
                window.logical.width(),
                window.logical.height(),
                window.frame.width,
                window.frame.height,
                self.generation
            );
            Presented::Superseded
        }
    }

    /// Put a buffer back at rest after it has been blitted.
    ///
    /// # Panics
    ///
    /// Panics if this would make more than `frames` buffers of the current generation rest at
    /// once: a buffer was rested twice, and two holders now share one frame.
    pub fn rest(&mut self, window: Window) {
        // A resize can land between `presented` and here, in which case this buffer is already
        // superseded and `resting` holds the new generation's buffers. Restoring it would put a
        // wrong-sized buffer back into circulation.
        if window.generation != self.generation {
            log::debug!(
                "Dropping buffer {} returned after the resize to buffer {}",
                window.generation,
                self.generation
            );
            return;
        }
        assert!(
            self.resting.len() < self.frames,
            "more than {} live buffers of generation {}: {} resting, one returned",
            self.frames,
            window.generation,
            self.resting.len()
        );
        self.resting.push_back(window);
    }
}

/// A frame at `surface`'s lattice: the allocator for tests that drive a keeper with no
/// platform.
#[cfg(test)]
pub(crate) fn frame_at(surface: &Surface) -> PlatformFrame {
    crate::testing::frame(surface.physical.width(), surface.physical.height())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{LogicalSize, PhysicalSize};

    /// The frame counts the laws are checked at: today's single buffer, the platforms' current
    /// choice, and one past it.
    const COUNTS: [usize; 3] = [1, 2, 3];

    /// Request a buffer and take whatever answer is available immediately — the two-step the
    /// driver performs on every `RequestWindow`, as one call so the tests read as asks.
    fn ask(keeper: &mut WindowKeeper) -> Option<Window> {
        keeper.request();
        keeper.pending_grant()
    }

    /// Ask until refused, returning everything lent.
    fn drain(keeper: &mut WindowKeeper) -> Vec<Window> {
        std::iter::from_fn(|| ask(keeper)).collect()
    }

    /// The platform reports `surface`, as `PlatformActor` relays it.
    fn resize(keeper: &mut WindowKeeper, surface: Surface) {
        keeper.surface_changed(surface, frame_at);
    }

    /// Present a current buffer and rest it, as the driver does after a blit.
    fn blit_and_rest(keeper: &mut WindowKeeper, window: Window) {
        let Presented::Blit(window) = keeper.presented(window) else {
            panic!("nothing resized, so this buffer is current");
        };
        keeper.rest(window);
    }

    /// A 1:1 surface, as X11 and a non-Retina Mac report.
    fn flat(width: u32, height: u32) -> Surface {
        Surface {
            id: super::super::messages::WindowId(1),
            logical: LogicalSize::new(width, height),
            physical: PhysicalSize::new(width, height),
            scale: 1.0,
        }
    }

    #[test]
    fn a_burst_materializes_only_the_demanded_lattice() {
        use WindowInput::*;
        use actor_scheduler::mealy::Transducer;
        let mut keeper = WindowKeeper::new(2);
        let mut idle = |input| assert!(matches!(keeper.step(input).unwrap(), WindowOutput::Idle));
        for i in 1..=1000 {
            idle(SurfaceChanged(flat(i, 1001 - i)));
            idle(EndBatch);
        }
        idle(Request);
        idle(SurfaceChanged(flat(0, 0)));
        idle(EndBatch);
        for i in 1..=1000 {
            idle(SurfaceChanged(flat(i, 1001 - i)));
        }
        idle(SurfaceChanged(Surface {
            scale: 2.,
            physical: PhysicalSize::new(40, 20),
            ..flat(20, 10)
        }));
        assert!(matches!(
            keeper.step(EndBatch).unwrap(),
            WindowOutput::Allocate
        ));
        let mut allocations = 0;
        keeper.materialize(|s| {
            assert_eq!(s.physical, PhysicalSize::new(40, 20));
            allocations += 1;
            frame_at(s)
        });
        assert_eq!(allocations, 2);
        let WindowOutput::Grant(window) = keeper.step(EndBatch).unwrap() else {
            panic!("missing grant")
        };
        assert_eq!(window.generation, keeper.target().unwrap().generation);
        assert!(matches!(
            keeper.step(SurfaceChanged(flat(40, 20))).unwrap(),
            WindowOutput::Idle
        ));
        assert!(matches!(
            keeper.step(Present(window)).unwrap(),
            WindowOutput::Idle
        ));
        assert!(matches!(keeper.step(EndBatch).unwrap(), WindowOutput::Idle));
    }

    fn assert_distinct(windows: &[Window], n: usize) {
        let mut addresses: Vec<_> = windows.iter().map(|w| w.frame.data.as_ptr()).collect();
        addresses.sort();
        addresses.dedup();
        assert_eq!(addresses.len(), n, "n = {n}: the frames lent share memory");
    }

    #[test]
    #[should_panic(expected = "at least one frame")]
    fn a_keeper_of_no_frames_is_refused() {
        let _keeper = WindowKeeper::new(0);
    }

    #[test]
    fn it_lends_exactly_n_distinct_frames_then_none_and_each_comes_back() {
        for n in COUNTS {
            let mut keeper = WindowKeeper::new(n);
            resize(&mut keeper, flat(4, 4));

            let lent = drain(&mut keeper);
            assert_eq!(lent.len(), n, "n = {n}: lends every frame, then refuses");
            assert_distinct(&lent, n);

            for window in lent {
                blit_and_rest(&mut keeper, window);
            }
            let again = drain(&mut keeper);
            assert_eq!(
                again.len(),
                n,
                "n = {n}: every frame is lent again once rested"
            );
            assert_distinct(&again, n);
        }
    }

    /// The reason the keeper remembers a request at all: the buffer's return and the next
    /// request travel different lanes, and the request is drained first. Refusing it outright
    /// costs a frame on *every* cycle, not just under contention.
    #[test]
    fn a_request_made_while_every_frame_is_out_is_granted_when_one_is_released() {
        for n in COUNTS {
            let mut keeper = WindowKeeper::new(n);
            resize(&mut keeper, flat(4, 4));
            let mut lent = drain(&mut keeper);
            assert!(
                ask(&mut keeper).is_none(),
                "n = {n}: all out; nothing to give"
            );

            blit_and_rest(&mut keeper, lent.pop().expect("n >= 1"));
            assert!(
                keeper.pending_grant().is_some(),
                "n = {n}: the outstanding request is answered the moment a frame is free"
            );
            assert!(
                keeper.pending_grant().is_none(),
                "n = {n}: and answering it consumes it — one request, one grant"
            );
        }
    }

    /// The one identity check the pull protocol keeps (§8). Binding the kernel to the frame
    /// makes the pixels correct *for that buffer*; it cannot make an old-sized buffer correct
    /// for a window that is now a different shape. "Wherever it is": still with the renderer,
    /// accepted for presentation but not yet rested, or at rest in the keeper.
    #[test]
    fn a_resize_supersedes_every_frame_of_the_old_generation_wherever_it_is() {
        for n in COUNTS {
            let mut keeper = WindowKeeper::new(n);
            resize(&mut keeper, flat(4, 4));
            let mut lent = drain(&mut keeper);
            // One frame is mid-presentation (accepted, not yet rested); for n > 1 one more is
            // back at rest; the rest are still with the renderer.
            let Presented::Blit(presenting) = keeper.presented(lent.pop().expect("n >= 1")) else {
                panic!("current at the time it was handed back");
            };
            if let Some(window) = lent.pop() {
                blit_and_rest(&mut keeper, window);
            }

            resize(&mut keeper, flat(8, 8));

            for old in lent {
                assert!(
                    matches!(keeper.presented(old), Presented::Superseded),
                    "n = {n}: an old frame out with the renderer must not be blitted"
                );
            }
            keeper.rest(presenting);
            let fresh = drain(&mut keeper);
            assert_eq!(
                fresh.len(),
                n,
                "n = {n}: the new generation lends exactly n; no old frame came back to rest"
            );
            assert!(
                fresh.iter().all(|w| w.logical == LogicalSize::new(8, 8)),
                "n = {n}: every frame lent after the resize is the new size"
            );
            assert_distinct(&fresh, n);
        }
    }

    /// A request that arrives while every frame is out, then a resize: the waiting renderer
    /// gets a *new* frame, without having to notice the resize or ask again.
    #[test]
    fn a_pending_request_is_answered_by_a_resize() {
        for n in COUNTS {
            let mut keeper = WindowKeeper::new(n);
            resize(&mut keeper, flat(4, 4));
            let old = drain(&mut keeper);

            resize(&mut keeper, flat(8, 8));
            let fresh = keeper
                .pending_grant()
                .expect("the resize made a pool and somebody is waiting for a frame");
            assert_eq!(fresh.logical, LogicalSize::new(8, 8), "n = {n}");
            for window in old {
                assert!(
                    matches!(keeper.presented(window), Presented::Superseded),
                    "n = {n}: an old frame is recognised as stale when it comes back"
                );
            }
        }
    }

    /// With one frame the keeper is exactly the single buffer it was before the pool: lent
    /// once, refused while out, a request then answered by its return, and a resize while it
    /// is out superseding it without waiting for it.
    #[test]
    fn with_one_frame_it_is_the_single_buffer() {
        let mut keeper = WindowKeeper::new(1);
        resize(&mut keeper, flat(4, 4));

        let window = ask(&mut keeper).expect("the buffer is resting");
        assert!(
            ask(&mut keeper).is_none(),
            "there is exactly one buffer, so a second borrower gets nothing"
        );
        blit_and_rest(&mut keeper, window);
        assert!(
            keeper.pending_grant().is_some(),
            "the refused request is answered when the buffer returns"
        );

        resize(&mut keeper, flat(4, 4));
        let old = ask(&mut keeper).expect("the buffer is resting");
        resize(&mut keeper, flat(8, 8));
        assert!(matches!(keeper.presented(old), Presented::Superseded));
        let fresh = ask(&mut keeper).expect("the resize already made the new buffer");
        assert_eq!(fresh.logical, LogicalSize::new(8, 8));
        assert!(ask(&mut keeper).is_none(), "and it is still one buffer");
    }

    #[test]
    fn a_retina_window_lends_the_lattice_and_reports_the_layout() {
        let mut keeper = WindowKeeper::new(1);
        resize(
            &mut keeper,
            Surface {
                id: super::super::messages::WindowId(1),
                logical: LogicalSize::new(400, 300),
                physical: PhysicalSize::new(800, 600),
                scale: 2.0,
            },
        );

        let window = ask(&mut keeper).expect("a buffer is resting");
        assert_eq!(
            (window.frame.width, window.frame.height),
            (800, 600),
            "the buffer is the sample lattice"
        );
        assert_eq!(
            window.logical,
            LogicalSize::new(400, 300),
            "and it still reports the point extent the scene is authored in"
        );
    }

    #[test]
    fn nothing_is_lent_before_a_window_exists() {
        let mut keeper = WindowKeeper::new(2);
        assert!(ask(&mut keeper).is_none());
    }

    /// The platform allocates, but the keeper checks what it was given: a frame at the point
    /// extent of a 2x surface is the half-density bug, and it is refused where it enters.
    #[test]
    #[should_panic(expected = "whose lattice is 800x600")]
    fn a_frame_allocated_at_the_point_extent_is_refused() {
        let mut keeper = WindowKeeper::new(2);
        keeper.surface_changed(
            Surface {
                id: super::super::messages::WindowId(1),
                logical: LogicalSize::new(400, 300),
                physical: PhysicalSize::new(800, 600),
                scale: 2.0,
            },
            |surface| crate::testing::frame(surface.logical.width(), surface.logical.height()),
        );
    }
}
