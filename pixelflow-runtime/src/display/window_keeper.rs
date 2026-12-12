//! The driver's ownership of the window swapchain buffers.
//!
//! Buffers are **pulled, not pushed**: the platform allocates a bounded swapchain
//! (2 to 3 native buffers per generation), this keeper holds idle buffers at rest,
//! lends one out on request, and takes it back after asynchronous presentation
//! completes. See §8 of `docs/runtime/pixelflow-runtime-engine-mesh-migration.md`.

use std::collections::VecDeque;

use super::messages::{Generation, Surface, Window};
use super::ops::MAX_SWAPCHAIN_DEPTH;
use crate::pixel::PlatformPixel;
use pixelflow_graphics::render::Frame;

/// What the driver should do with a buffer handed back to be presented.
///
/// Returned rather than acted on, because the blit itself is platform-specific and lives in the
/// `PlatformOps` impl. Making the two outcomes a type means the superseded case has to be
/// written down at the call site instead of being the branch someone forgets.
#[derive(Debug)]
#[must_use = "the buffer is inside; dropping this destroys a swapchain framebuffer"]
pub enum Presented {
    /// Still the buffer the driver wants. Present it, then return it via [`WindowKeeper::rest`]
    /// once the OS/GPU signals completion.
    Blit(Window),
    /// A resize replaced this buffer while it was out. Its pixels are internally consistent but
    /// the native window is a different shape now, so presenting it would show a stale-sized
    /// frame. The buffer is dropped here — by its owner, deliberately, after the renderer is
    /// done with it and before the OS ever sees it.
    Superseded,
}

/// Owns the window's swapchain frame buffers on behalf of the driver.
#[derive(Debug, Default)]
pub struct WindowKeeper {
    /// Idle buffers of the current generation, ready to lend out in FIFO order.
    resting: VecDeque<Window>,
    /// The newest generation this keeper has installed. Anything older is a buffer a resize
    /// has replaced, wherever it currently is (renderer or OS/GPU presentation queue).
    generation: Generation,
    /// Somebody asked for a buffer and has not been given one yet.
    ///
    /// There is exactly one moment at which the answer can change — a buffer becoming free —
    /// and the driver is the only actor that knows it. Without this latch, a request sent
    /// immediately after a `Present` can arrive before a buffer returns and wait for the next
    /// tick.
    wanted: bool,
}

impl WindowKeeper {
    /// No window yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of idle buffers currently resting in the current generation's swapchain.
    #[must_use]
    pub fn resting_count(&self) -> usize {
        self.resting.len()
    }

    /// Current swapchain generation.
    #[must_use]
    pub fn generation(&self) -> Generation {
        self.generation
    }

    /// The platform reported a window at this geometry and provisioned its swapchain buffers.
    ///
    /// Used for initial creation and every resize alike: any resting buffers from the previous
    /// generation are dropped immediately (nothing is reading them), while in-flight buffers
    /// (in the renderer or OS/GPU presentation queue) are retired only when they return via
    /// [`presented`](Self::presented) or [`rest`](Self::rest) and fail the generation check.
    ///
    /// # Panics
    ///
    /// Panics if `frames` is empty or exceeds [`MAX_SWAPCHAIN_DEPTH`], or if any frame's
    /// dimensions do not match `surface.frame_width` × `surface.frame_height`.
    pub fn surface_changed(&mut self, surface: Surface, frames: Vec<Frame<PlatformPixel>>) {
        assert!(
            !frames.is_empty() && frames.len() <= MAX_SWAPCHAIN_DEPTH,
            "swapchain depth must be in 1..={MAX_SWAPCHAIN_DEPTH}, got {}",
            frames.len()
        );
        self.generation = self.generation.next();
        self.resting.clear();
        for frame in frames {
            assert_eq!(
                (frame.width, frame.height),
                (surface.frame_width as usize, surface.frame_height as usize),
                "swapchain frame dimensions must match surface lattice"
            );
            self.resting.push_back(Window {
                id: surface.id,
                frame,
                width_px: surface.width_px,
                height_px: surface.height_px,
                scale: surface.scale,
                generation: self.generation,
            });
        }
    }

    /// Somebody wants a buffer. Answered by [`pending_grant`](Self::pending_grant), now or as
    /// soon as one is free.
    ///
    /// Repeat requests collapse into the one outstanding want, which is why the renderer may
    /// re-ask freely.
    pub fn request(&mut self) {
        self.wanted = true;
    }

    /// A buffer to hand out right now, if one is free and somebody is waiting for it.
    ///
    /// Call after anything that can change either half of that: a request arriving, a buffer
    /// coming back from presentation, or a resize installing a new swapchain generation.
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
                "Discarding superseded buffer {} ({}x{}) - buffer {} is current",
                window.generation,
                window.width_px,
                window.height_px,
                self.generation
            );
            Presented::Superseded
        }
    }

    /// Put a buffer back at rest after asynchronous presentation completes.
    ///
    /// If a resize landed while this buffer was in flight on the X server or GPU, its
    /// generation no longer matches `self.generation`, so it is dropped here — only now that
    /// both the renderer and the OS/GPU are done with it.
    pub fn rest(&mut self, window: Window) {
        if window.generation != self.generation {
            return;
        }
        debug_assert!(
            self.resting.len() < MAX_SWAPCHAIN_DEPTH,
            "more buffers returned for generation {} than swapchain capacity {}",
            window.generation,
            MAX_SWAPCHAIN_DEPTH
        );
        self.resting.push_back(window);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_graphics::render::FrameStorage;
    use std::any::Any;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Request a buffer and take whatever answer is available immediately — the two-step the
    /// driver performs on every `RequestWindow`, as one call so the tests read as asks.
    fn ask(keeper: &mut WindowKeeper) -> Option<Window> {
        keeper.request();
        keeper.pending_grant()
    }

    /// A 1:1 surface, as X11 and a non-Retina Mac report.
    fn flat(width: u32, height: u32) -> Surface {
        Surface {
            id: super::super::messages::WindowId(1),
            width_px: width,
            height_px: height,
            frame_width: width,
            frame_height: height,
            scale: 1.0,
        }
    }

    fn heap_swapchain(surface: Surface, depth: usize) -> Vec<Frame<PlatformPixel>> {
        (0..depth)
            .map(|_| Frame::<PlatformPixel>::new(surface.frame_width, surface.frame_height))
            .collect()
    }

    #[derive(Debug)]
    struct TrackedNativeBuffer {
        slot_id: usize,
        pixels: Vec<PlatformPixel>,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for TrackedNativeBuffer {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl FrameStorage<PlatformPixel> for TrackedNativeBuffer {
        fn as_slice(&self) -> &[PlatformPixel] {
            &self.pixels
        }
        fn as_slice_mut(&mut self) -> &mut [PlatformPixel] {
            &mut self.pixels
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn tracked_swapchain(
        surface: Surface,
        depth: usize,
        drops: &Arc<AtomicUsize>,
    ) -> Vec<Frame<PlatformPixel>> {
        let len = (surface.frame_width as usize) * (surface.frame_height as usize);
        (0..depth)
            .map(|slot_id| {
                Frame::from_storage(
                    Box::new(TrackedNativeBuffer {
                        slot_id,
                        pixels: vec![PlatformPixel::default(); len],
                        drops: Arc::clone(drops),
                    }),
                    surface.frame_width,
                    surface.frame_height,
                )
            })
            .collect()
    }

    #[test]
    fn a_buffer_is_lent_once_and_comes_back() {
        let mut keeper = WindowKeeper::new();
        let s = flat(4, 4);
        keeper.surface_changed(s, heap_swapchain(s, 1));

        let window = ask(&mut keeper).expect("the buffer is resting");
        assert!(
            ask(&mut keeper).is_none(),
            "there is exactly one buffer, so a second borrower gets nothing"
        );

        let Presented::Blit(window) = keeper.presented(window) else {
            panic!("nothing resized, so this is still the current buffer");
        };
        keeper.rest(window);
        assert!(ask(&mut keeper).is_some(), "and it is available again");
    }

    #[test]
    fn a_resize_while_the_buffer_is_out_supersedes_it() {
        let mut keeper = WindowKeeper::new();
        let s4 = flat(4, 4);
        keeper.surface_changed(s4, heap_swapchain(s4, 1));
        let old = ask(&mut keeper).expect("the buffer is resting");

        let s8 = flat(8, 8);
        keeper.surface_changed(s8, heap_swapchain(s8, 1));

        assert!(
            matches!(keeper.presented(old), Presented::Superseded),
            "an old-size buffer must not be blitted onto a resized window"
        );
        let fresh = ask(&mut keeper).expect("the resize already allocated the new buffer");
        assert_eq!(
            (fresh.width_px, fresh.height_px),
            (8, 8),
            "and the next borrower gets the new size without waiting for the old buffer"
        );
    }

    #[test]
    fn a_resize_between_presentation_and_rest_does_not_restore_the_old_buffer() {
        let mut keeper = WindowKeeper::new();
        let s4 = flat(4, 4);
        keeper.surface_changed(s4, heap_swapchain(s4, 1));
        let old = ask(&mut keeper).expect("the buffer is resting");

        let Presented::Blit(old) = keeper.presented(old) else {
            panic!("current at the time it was handed back");
        };
        let s8 = flat(8, 8);
        keeper.surface_changed(s8, heap_swapchain(s8, 1));
        keeper.rest(old);

        let fresh = ask(&mut keeper).expect("a buffer is resting");
        assert_eq!(
            (fresh.width_px, fresh.height_px),
            (8, 8),
            "the resize's buffer must survive a late return of the old one"
        );
    }

    #[test]
    fn a_retina_surface_allocates_the_lattice_not_the_layout() {
        let mut keeper = WindowKeeper::new();
        let s = Surface {
            id: super::super::messages::WindowId(1),
            width_px: 400,
            height_px: 300,
            frame_width: 800,
            frame_height: 600,
            scale: 2.0,
        };
        keeper.surface_changed(s, heap_swapchain(s, 2));

        let window = ask(&mut keeper).expect("the buffer is resting");
        assert_eq!(
            (window.frame.width, window.frame.height),
            (800, 600),
            "the buffer is the sample lattice"
        );
        assert_eq!(
            (window.width_px, window.height_px),
            (400, 300),
            "and it still reports the point extent the scene is authored in"
        );
    }

    #[test]
    fn nothing_is_lent_before_a_window_exists() {
        let mut keeper = WindowKeeper::new();
        assert!(ask(&mut keeper).is_none());
    }

    #[test]
    fn a_request_refused_while_the_buffer_is_out_is_answered_when_it_returns() {
        let mut keeper = WindowKeeper::new();
        let s = flat(4, 4);
        keeper.surface_changed(s, heap_swapchain(s, 1));
        let window = ask(&mut keeper).expect("the buffer is resting");

        assert!(ask(&mut keeper).is_none(), "it is out; nothing to give yet");

        let Presented::Blit(window) = keeper.presented(window) else {
            panic!("nothing resized");
        };
        keeper.rest(window);
        assert!(
            keeper.pending_grant().is_some(),
            "the outstanding request is answered the moment the buffer is free"
        );
        assert!(
            keeper.pending_grant().is_none(),
            "and answering it consumes it — one request, one grant"
        );
    }

    #[test]
    fn a_pending_request_is_answered_by_a_resize_allocation() {
        let mut keeper = WindowKeeper::new();
        let s4 = flat(4, 4);
        keeper.surface_changed(s4, heap_swapchain(s4, 1));
        let old = ask(&mut keeper).expect("the buffer is resting");
        assert!(ask(&mut keeper).is_none(), "out with the renderer");

        let s8 = flat(8, 8);
        keeper.surface_changed(s8, heap_swapchain(s8, 1));
        let fresh = keeper
            .pending_grant()
            .expect("the resize allocated a buffer and somebody is waiting for one");
        assert_eq!((fresh.width_px, fresh.height_px), (8, 8));

        assert!(
            matches!(keeper.presented(old), Presented::Superseded),
            "and the old one is still recognised as stale when it comes back"
        );
    }

    #[test]
    fn double_buffer_grants_distinct_slot_while_first_is_in_flight() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut keeper = WindowKeeper::new();
        let s = flat(4, 4);
        keeper.surface_changed(s, tracked_swapchain(s, 2, &drops));
        assert_eq!(keeper.resting_count(), 2);

        let frame_n = ask(&mut keeper).expect("slot 0 available");
        let slot_n = frame_n
            .frame
            .storage_ref::<TrackedNativeBuffer>()
            .unwrap()
            .slot_id;
        let Presented::Blit(in_flight_n) = keeper.presented(frame_n) else {
            panic!("frame N should blit");
        };

        // Frame N is still in flight on the OS/GPU; frame N+1 gets the distinct second slot.
        let frame_n1 = ask(&mut keeper).expect("slot 1 available concurrently");
        let slot_n1 = frame_n1
            .frame
            .storage_ref::<TrackedNativeBuffer>()
            .unwrap()
            .slot_id;
        assert_ne!(slot_n, slot_n1, "frame N+1 must use a distinct buffer");
        assert!(
            ask(&mut keeper).is_none(),
            "both buffers are busy (one presenting, one rendering)"
        );

        // Async completion of frame N recycles it and immediately satisfies the pending request.
        keeper.rest(in_flight_n);
        let recycled = keeper
            .pending_grant()
            .expect("frame N completion satisfies pending grant");
        assert_eq!(
            recycled
                .frame
                .storage_ref::<TrackedNativeBuffer>()
                .unwrap()
                .slot_id,
            slot_n
        );
        assert_eq!(drops.load(Ordering::SeqCst), 0, "no buffers destroyed yet");
    }

    #[test]
    fn rapid_resizes_retire_in_flight_native_buffers_only_after_completion() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut keeper = WindowKeeper::new();

        // Generation 1: 2 native buffers; slot 0 is in-flight on GPU/X11, slot 1 is with renderer.
        let s1 = flat(4, 4);
        keeper.surface_changed(s1, tracked_swapchain(s1, 2, &drops));
        let gen1_presenting = ask(&mut keeper).unwrap();
        let Presented::Blit(gen1_presenting) = keeper.presented(gen1_presenting) else {
            panic!("gen 1 should blit");
        };
        let gen1_rendering = ask(&mut keeper).unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // Rapid resize to generation 2 (2 buffers), then immediately to generation 3 (2 buffers).
        let s2 = flat(8, 8);
        keeper.surface_changed(s2, tracked_swapchain(s2, 2, &drops));
        // Neither gen-1 buffer was resting, so 0 drops so far.
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        let s3 = flat(16, 16);
        keeper.surface_changed(s3, tracked_swapchain(s3, 2, &drops));
        // Both idle gen-2 buffers were dropped immediately on gen-3 install.
        assert_eq!(drops.load(Ordering::SeqCst), 2);

        // Gen-1 renderer buffer returns -> superseded and dropped now.
        assert!(matches!(
            keeper.presented(gen1_rendering),
            Presented::Superseded
        ));
        assert_eq!(drops.load(Ordering::SeqCst), 3);

        // Gen-1 presenting buffer is STILL alive while OS/GPU reads it.
        assert_eq!(drops.load(Ordering::SeqCst), 3);

        // OS/GPU completion arrives -> rest() retires and drops gen-1 presenting buffer.
        keeper.rest(gen1_presenting);
        assert_eq!(drops.load(Ordering::SeqCst), 4);

        // Current generation 3 still has both buffers intact.
        assert_eq!(keeper.resting_count(), 2);
        drop(keeper);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            6,
            "all 6 allocated native buffers freed with zero leaks"
        );
    }
}
