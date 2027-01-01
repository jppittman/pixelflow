//! A pass: one frame while several helpers draw it.

use super::{RenderRequest, RenderResponse};
use crate::render::Pixel;
use crate::render::frame::Frame;
use crate::render::scene::{Scene, plane_of};
use core::ops::DerefMut;
use pixelflow_core::raster::{Bands, PitchedPlane};
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The right to draw bands of a pass, and a share of owning it. The holder of the only ticket
/// left owns the pass outright, which is what `Arc::get_mut` checks.
pub(super) type Ticket<P, Meta, M> = Arc<Pass<P, Meta, M>>;

/// A frame, its scene and its `meta`, lent to whoever holds a [`Ticket`].
pub(super) struct Pass<P: Pixel, Meta, M> {
    /// The next band nobody has claimed.
    next: AtomicUsize,
    /// How many bands have been drawn. A helper that panics gives its ticket up like any other,
    /// so owning the pass again does not mean that the frame is whole.
    drawn: AtomicUsize,
    /// `None` while the pass waits for its next request.
    job: Option<Job<P, Meta, M>>,
}

struct Job<P: Pixel, Meta, M> {
    scene: Scene,
    plane: PitchedPlane,
    bands: Bands,
    started: Instant,
    /// Nobody locks this. Only the owner of the whole pass looks inside, through `get_mut`. The
    /// lock is here so that sharing the pass neither shares `M` and `Meta` nor asserts anything
    /// about memory the bands are writing.
    loan: Mutex<(Frame<P, M>, Meta)>,
    /// The frame's first word, taken when the frame came to rest in `loan`.
    words: Words,
}

/// Where a frame's words begin.
struct Words(NonNull<u32>);

// SAFETY: this is an address. `Band::draw` is the only place that uses it, and argues there
// that no two threads touch one word.
unsafe impl Send for Words {}
// SAFETY: as for `Send`.
unsafe impl Sync for Words {}

impl<P: Pixel, Meta, M: DerefMut<Target = [P]>> Pass<P, Meta, M> {
    /// A pass with nothing to draw.
    pub(super) fn idle() -> Self {
        Self {
            next: AtomicUsize::new(0),
            drawn: AtomicUsize::new(0),
            job: None,
        }
    }

    /// Take a request on. Returns how many bands it has.
    pub(super) fn begin(&mut self, request: RenderRequest<P, Meta, M>) -> usize {
        let RenderRequest { scene, frame, meta } = request;
        let plane = plane_of(&frame);
        let bands = scene.bands::<P>(plane);
        self.next = AtomicUsize::new(0);
        self.drawn = AtomicUsize::new(0);
        let job = self.job.insert(Job {
            scene,
            plane,
            bands,
            started: Instant::now(),
            loan: Mutex::new((frame, meta)),
            words: Words(NonNull::dangling()),
        });
        if bands.count() > 0 {
            let (frame, _) = job.loan.get_mut().expect(NEVER_LOCKED);
            job.words = Words(NonNull::from(frame.as_u32_slice_mut()).cast());
        }
        bands.count()
    }

    /// Give back what [`begin`](Self::begin) took.
    ///
    /// # Panics
    ///
    /// Panics if a band was not drawn, because its helper panicked.
    pub(super) fn finish(&mut self) -> RenderResponse<P, Meta, M> {
        let job = self.job.take().expect("a pass finishes what it began");
        let [drawn, bands] = [*self.drawn.get_mut(), job.bands.count()];
        assert_eq!(
            drawn, bands,
            "a render helper panicked, and its frame is lost"
        );
        let (frame, meta) = job.loan.into_inner().expect(NEVER_LOCKED);
        RenderResponse {
            frame,
            render_time: Some(job.started.elapsed()),
            meta,
        }
    }
}

const NEVER_LOCKED: &str = "a pass's lock is never taken, so it is never poisoned";

/// One band, claimed and not yet drawn.
pub(super) struct Band<P: Pixel, Meta, M> {
    pass: Ticket<P, Meta, M>,
    words: Range<usize>,
}

impl<P: Pixel, Meta, M> Band<P, Meta, M> {
    /// Claim the next band of a pass, if any is left.
    pub(super) fn claim(pass: &Ticket<P, Meta, M>) -> Option<Self> {
        let index = pass.next.fetch_add(1, Ordering::Relaxed);
        let words = pass.job.as_ref()?.bands.words(index)?;
        Some(Self {
            pass: Arc::clone(pass),
            words,
        })
    }

    /// Draw it.
    pub(super) fn draw(self) {
        let job = self.pass.job.as_ref().expect("a claimed band has a job");
        // SAFETY: `words` was derived from the frame where it now rests, and covers every word
        // of the plane. Moving, replacing or returning the frame takes `&mut Pass`, which
        // `Arc::get_mut` gives to nobody while this band holds its ticket, so the memory is
        // live and the pointer still good. `bands` gives different indices ranges that share
        // no word, and the counter gave this index to nobody else, so this is the only
        // reference to these words. `Arc::get_mut` synchronizes with the drop of every other
        // ticket, so whoever finishes the pass sees what was written here.
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                job.words.0.as_ptr().add(self.words.start),
                self.words.len(),
            )
        };
        job.scene.draw(job.plane, self.words.start, out);
        // Whoever reads this owns the whole pass, which orders it after every drop of a ticket.
        self.pass.drawn.fetch_add(1, Ordering::Relaxed);
    }
}
