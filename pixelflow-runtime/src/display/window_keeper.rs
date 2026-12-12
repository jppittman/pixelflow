//! The driver's ownership of the window buffer.
//!
//! The buffer is **pulled, not pushed**: this type allocates it, keeps it at rest, lends it out
//! on request, and takes it back after presentation. See §8 of
//! `docs/runtime/pixelflow-runtime-engine-mesh-migration.md` for why that direction rather than
//! the reverse — briefly, the OS decides the size, and the intended zero-copy endgame has the
//! renderer writing into memory only the driver can obtain.
//!
//! # Why this is platform-agnostic
//!
//! Nothing here is X11- or Cocoa-specific: a buffer is a [`Frame`] of platform pixels, and
//! allocating one needs a width and a height. Keeping it out of the `PlatformOps` impls means
//! the policy is written once rather than twice, and in particular means it is not written a
//! second time in the macOS half, which cannot be compiled on a Linux dev box. The ops report
//! the geometry the OS gave them; this decides what buffer exists.

use super::messages::{Generation, Surface, Window};
use crate::pixel::PlatformPixel;
use pixelflow_graphics::render::Frame;
use std::collections::VecDeque;

/// Number of framebuffers kept per current generation (double buffering).
///
/// Two buffers overlap rendering with presentation on the existing actor
/// topology: `CoordinatorNode::flush` sends `Present` (Data lane) and
/// `RequestWindow` (Management lane) together, and the scheduler drains
/// Management before Data. The spare buffer is therefore granted to the
/// renderer before the platform thread starts blitting frame N, keeping
/// steady-state memory bounded to 2x a single framebuffer.
pub const BUFFER_POOL_SIZE: usize = 2;

/// What the driver should do with a buffer handed back to be presented.
///
/// Returned rather than acted on, because the blit itself is platform-specific and lives in the
/// `PlatformOps` impl. Making the two outcomes a type means the superseded case has to be
/// written down at the call site instead of being the branch someone forgets.
#[derive(Debug)]
#[must_use = "the buffer is inside; dropping this destroys a live framebuffer"]
pub enum Presented {
    /// Still the buffer the driver wants. Blit it, then give it back with [`WindowKeeper::rest`].
    Blit(Window),
    /// A resize replaced this buffer while it was out. Its pixels are internally consistent but
    /// the native window is a different shape now, so blitting it would show a stale-sized
    /// frame. The buffer is dropped here — by its owner, deliberately, which is the only way a
    /// buffer is ever allowed to die.
    Superseded,
}

/// Owns the window's double-buffered framebuffer pool on behalf of the driver.
#[derive(Debug, Default)]
pub struct WindowKeeper {
    /// Resting buffers not currently held by the renderer or the presenter.
    /// Bounded to [`BUFFER_POOL_SIZE`] live buffers per current generation.
    resting: VecDeque<Window>,
    /// The newest generation this keeper has allocated. Anything older is a buffer a resize has
    /// replaced, wherever it currently is (renderer or presenter).
    generation: Generation,
    /// Somebody asked for a buffer and has not been given one yet.
    ///
    /// An earlier revision refused to hold this, on the grounds that a driver keeping a request
    /// would also have to decide *when* to reconsider it, which is the renderer's scheduling
    /// policy. That was wrong twice over. There is exactly one moment at which the answer can
    /// change — a buffer becoming free — and the driver is the only actor that knows it.
    /// Without this, the request and the buffer's return travel different lanes, so a request
    /// sent immediately after a `Present` is drained *before* it and refused; every frame then
    /// waits for the next tick.
    wanted: bool,
}

impl WindowKeeper {
    /// No window yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The platform reported a window at this geometry — allocate the double-buffer pool for it.
    ///
    /// Used for the initial creation and for every resize alike, because they are the same
    /// event as far as the buffers are concerned: the old ones, if any, are now the wrong size.
    /// Allocating immediately rather than deferring until outstanding buffers come back is
    /// what lets the very next request be granted at the *new* size; old buffers are dropped
    /// when they return from either the renderer or the presenter, recognised as stale by their
    /// generation.
    pub fn surface_changed(&mut self, surface: Surface) {
        self.generation = self.generation.next();
        self.resting.clear();
        for _ in 0..BUFFER_POOL_SIZE {
            self.resting.push_back(Window {
                id: surface.id,
                // The lattice, not the layout: allocating at the point extent would render at half
                // density on a Retina display and be invisible on any 1:1 monitor.
                frame: Frame::<PlatformPixel>::new(surface.frame_width, surface.frame_height),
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
    /// re-ask freely — `RenderCoordinator` keeps at most one render in flight, so one ask
    /// produces at most one grant.
    pub fn request(&mut self) {
        self.wanted = true;
    }

    /// A buffer to hand out right now, if one is free and somebody is waiting for it.
    ///
    /// Call after anything that can change either half of that: a request arriving, a buffer
    /// coming back from presentation, or a resize allocating a new pool.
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

    /// Put a buffer back at rest after it has been blitted.
    pub fn rest(&mut self, window: Window) {
        // A resize can land between `presented` and here, in which case this buffer is already
        // superseded and `resting` holds the new generation's buffers. Restoring it would put a
        // wrong-sized buffer back into circulation.
        if window.generation != self.generation {
            return;
        }
        debug_assert!(
            self.resting.len() < BUFFER_POOL_SIZE,
            "more than {} live buffers of generation {}: {} resting, one returned",
            BUFFER_POOL_SIZE,
            window.generation,
            self.resting.len()
        );
        self.resting.push_back(window);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn two_distinct_buffers_are_lent_before_none_and_both_recycle() {
        let mut keeper = WindowKeeper::new();
        keeper.surface_changed(flat(4, 4));

        let first = ask(&mut keeper).expect("first buffer is resting");
        let second = ask(&mut keeper).expect("second buffer is resting");
        assert_ne!(
            first.frame.data.as_ptr(),
            second.frame.data.as_ptr(),
            "double-buffered pool must grant two distinct backing buffers"
        );
        assert!(
            ask(&mut keeper).is_none(),
            "pool is bounded to 2 buffers, so a third borrower gets nothing"
        );

        let Presented::Blit(first) = keeper.presented(first) else {
            panic!("nothing resized, so first is still current");
        };
        keeper.rest(first);
        let recycled_first = keeper
            .pending_grant()
            .expect("the pending third ask is answered when the first buffer returns");

        let Presented::Blit(second) = keeper.presented(second) else {
            panic!("nothing resized, so second is still current");
        };
        keeper.rest(second);
        let recycled_second = ask(&mut keeper).expect("second buffer is available again");

        assert_ne!(
            recycled_first.frame.data.as_ptr(),
            recycled_second.frame.data.as_ptr(),
            "both recycled buffers remain distinct"
        );
        assert!(
            ask(&mut keeper).is_none(),
            "both recycled buffers are out again"
        );
    }

    #[test]
    fn a_resize_while_both_buffers_are_out_supersedes_both() {
        // The one identity check the pull protocol keeps (§8). Binding the kernel to the frame
        // makes the pixels correct *for that buffer*; it cannot make an old-sized buffer correct
        // for a window that is now a different shape.
        let mut keeper = WindowKeeper::new();
        keeper.surface_changed(flat(4, 4));
        let old1 = ask(&mut keeper).expect("first buffer is resting");
        let old2 = ask(&mut keeper).expect("second buffer is resting");

        keeper.surface_changed(flat(8, 8));

        assert!(
            matches!(keeper.presented(old1), Presented::Superseded),
            "first old-size buffer must not be blitted onto a resized window"
        );
        assert!(
            matches!(keeper.presented(old2), Presented::Superseded),
            "second old-size buffer must not be blitted onto a resized window"
        );
        let fresh1 = ask(&mut keeper).expect("the resize already allocated the first new buffer");
        let fresh2 = ask(&mut keeper).expect("the resize already allocated the second new buffer");
        assert_eq!((fresh1.width_px, fresh1.height_px), (8, 8));
        assert_eq!((fresh2.width_px, fresh2.height_px), (8, 8));
        assert!(
            ask(&mut keeper).is_none(),
            "new generation is also bounded to 2 buffers"
        );
    }

    #[test]
    fn a_resize_between_presentation_and_rest_does_not_restore_either_old_buffer() {
        // `presented` and `rest` are two steps because the blit in between is platform-specific,
        // and a resize can land in that gap. Putting blitted old buffers back unconditionally
        // would pollute or overwrite the new generation's pool.
        let mut keeper = WindowKeeper::new();
        keeper.surface_changed(flat(4, 4));
        let old1 = ask(&mut keeper).expect("first buffer is resting");
        let old2 = ask(&mut keeper).expect("second buffer is resting");

        let Presented::Blit(old1) = keeper.presented(old1) else {
            panic!("current at the time it was handed back");
        };
        let Presented::Blit(old2) = keeper.presented(old2) else {
            panic!("current at the time it was handed back");
        };
        keeper.surface_changed(flat(8, 8));
        keeper.rest(old1);
        keeper.rest(old2);

        let fresh1 = ask(&mut keeper).expect("first new buffer is resting");
        let fresh2 = ask(&mut keeper).expect("second new buffer is resting");
        assert_eq!(
            (fresh1.width_px, fresh1.height_px),
            (8, 8),
            "the resize's first buffer must survive late returns of old ones"
        );
        assert_eq!(
            (fresh2.width_px, fresh2.height_px),
            (8, 8),
            "the resize's second buffer must survive late returns of old ones"
        );
        assert!(
            ask(&mut keeper).is_none(),
            "late returns of superseded buffers must not grow the pool beyond 2"
        );
    }

    #[test]
    fn a_retina_surface_allocates_the_lattice_not_the_layout() {
        // The bug this type's `Surface` parameter exists to make unrepresentable: on a 2x
        // display the buffer must be twice the point extent per axis. Allocating at the point
        // extent renders at half density — and is invisible on any 1:1 monitor, which is every
        // monitor a Linux dev box is likely to have.
        let mut keeper = WindowKeeper::new();
        keeper.surface_changed(Surface {
            id: super::super::messages::WindowId(1),
            width_px: 400,
            height_px: 300,
            frame_width: 800,
            frame_height: 600,
            scale: 2.0,
        });

        let window = ask(&mut keeper).expect("a buffer is resting");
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

    /// The reason the keeper remembers a request at all: the buffer's return and the next
    /// request travel different lanes, and the request is drained first. Refusing it outright
    /// costs a frame on *every* cycle, not just under contention.
    #[test]
    fn a_request_refused_while_both_buffers_are_out_is_answered_when_one_returns() {
        let mut keeper = WindowKeeper::new();
        keeper.surface_changed(flat(4, 4));
        let first = ask(&mut keeper).expect("first buffer is resting");
        let _second = ask(&mut keeper).expect("second buffer is resting");

        assert!(
            ask(&mut keeper).is_none(),
            "both are out; nothing to give yet"
        );

        let Presented::Blit(first) = keeper.presented(first) else {
            panic!("nothing resized");
        };
        keeper.rest(first);
        assert!(
            keeper.pending_grant().is_some(),
            "the outstanding request is answered the moment a buffer is free"
        );
        assert!(
            keeper.pending_grant().is_none(),
            "and answering it consumes it — one request, one grant"
        );
    }

    /// A request that arrives while both buffers are out, then a resize: the waiting renderer gets
    /// a *new* buffer, without having to notice the resize or ask again.
    #[test]
    fn a_pending_request_is_answered_by_a_resize_allocation() {
        let mut keeper = WindowKeeper::new();
        keeper.surface_changed(flat(4, 4));
        let old1 = ask(&mut keeper).expect("first buffer is resting");
        let old2 = ask(&mut keeper).expect("second buffer is resting");
        assert!(ask(&mut keeper).is_none(), "both are out");

        keeper.surface_changed(flat(8, 8));
        let fresh = keeper
            .pending_grant()
            .expect("the resize allocated fresh buffers and somebody is waiting for one");
        assert_eq!((fresh.width_px, fresh.height_px), (8, 8));

        assert!(
            matches!(keeper.presented(old1), Presented::Superseded),
            "first old buffer is recognised as stale when it comes back"
        );
        assert!(
            matches!(keeper.presented(old2), Presented::Superseded),
            "second old buffer is recognised as stale when it comes back"
        );
    }
}
