//! A pass: one frame while several helpers draw it.

use super::{RenderRequest, RenderResponse};
use crate::render::Pixel;
use crate::render::cell_grid::GridView;
use crate::render::frame::Frame;
use crate::render::scene::{Bands, Prepared, plane_of};
use actor_scheduler::Waker;
use core::ops::DerefMut;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The right to work on a pass, and a share of owning it. The holder of the only ticket
/// left owns the pass outright, which is what `Arc::get_mut` checks.
pub(super) type Ticket<P, Meta, M> = Arc<Pass<P, Meta, M>>;

/// A frame, its scene and its `meta`, lent to whoever holds a [`Ticket`].
pub(super) struct Pass<P: Pixel, Meta, M> {
    /// The tiles this frame samples that were not computed when it began, each once.
    tiles: Vec<(f32, f32)>,
    /// The next tile nobody has claimed.
    next_tile: AtomicUsize,
    /// Tiles not finished yet. No band is claimed until there are none.
    unfinished: AtomicUsize,
    /// Every helper that can hold a ticket. The last tile wakes them.
    helpers: Arc<[Waker]>,
    /// The next band nobody has claimed.
    next: AtomicUsize,
    /// How many bands have been drawn. A helper that panics gives its ticket up like any other,
    /// so owning the pass again does not mean that the frame is whole.
    drawn: AtomicUsize,
    /// `None` while the pass waits for its next request.
    job: Option<Job<P, Meta, M>>,
}

struct Job<P: Pixel, Meta, M> {
    scene: Prepared<P>,
    plane: [usize; 2],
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
    /// A pass with nothing to draw, for these helpers.
    pub(super) fn idle(helpers: Arc<[Waker]>) -> Self {
        Self {
            tiles: Vec::new(),
            next_tile: AtomicUsize::new(0),
            unfinished: AtomicUsize::new(0),
            helpers,
            next: AtomicUsize::new(0),
            drawn: AtomicUsize::new(0),
            job: None,
        }
    }

    /// Take a request on, compiling its scene if `view` does not hold the program. Returns how
    /// many tiles and bands it has.
    pub(super) fn begin(
        &mut self,
        request: RenderRequest<P, Meta, M>,
        view: &mut GridView<P>,
    ) -> usize {
        let started = Instant::now();
        let RenderRequest { scene, frame, meta } = request;
        let plane = plane_of(&frame);
        let scene = scene.prepare(view);
        let bands = scene.bands(plane);
        self.tiles.clear();
        scene.missing_tiles(plane, &mut self.tiles);
        self.next_tile = AtomicUsize::new(0);
        self.unfinished = AtomicUsize::new(self.tiles.len());
        self.next = AtomicUsize::new(0);
        self.drawn = AtomicUsize::new(0);
        let job = self.job.insert(Job {
            scene,
            plane,
            bands,
            started,
            loan: Mutex::new((frame, meta)),
            words: Words(NonNull::dangling()),
        });
        if bands.count() > 0 {
            let (frame, _) = job.loan.get_mut().expect(NEVER_LOCKED);
            job.words = Words(NonNull::from(frame.as_u32_slice_mut()).cast());
        }
        self.tiles.len() + bands.count()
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

/// What the holder of a ticket can do next.
pub(super) enum Claim<P: Pixel, Meta, M> {
    Tile(Tile<P, Meta, M>),
    Band(Band<P, Meta, M>),
    /// Nothing until the last tile wakes the helpers. Others are computing what is left.
    Rest,
    /// Everything has been claimed.
    Spent,
}

impl<P: Pixel, Meta, M> Claim<P, Meta, M> {
    /// Claim the next tile of a pass or, once all of them are finished, the next band.
    pub(super) fn next(pass: &Ticket<P, Meta, M>) -> Self {
        let tile = pass.next_tile.fetch_add(1, Ordering::Relaxed);
        if let Some(&origin) = pass.tiles.get(tile) {
            return Self::Tile(Tile {
                pass: Arc::clone(pass),
                origin,
            });
        }
        if pass.unfinished.load(Ordering::Acquire) > 0 {
            return Self::Rest;
        }
        let index = pass.next.fetch_add(1, Ordering::Relaxed);
        let job = pass.job.as_ref();
        match job.and_then(|job| job.bands.words(index)) {
            Some(words) => Self::Band(Band {
                pass: Arc::clone(pass),
                words,
            }),
            None => Self::Spent,
        }
    }
}

/// One tile, claimed. Dropping it finishes it, and the last one lets the bands be drawn.
///
/// That holds for a tile whose helper panicked as well: a band computes what it finds missing.
pub(super) struct Tile<P: Pixel, Meta, M> {
    pass: Ticket<P, Meta, M>,
    origin: (f32, f32),
}

impl<P: Pixel, Meta, M> Tile<P, Meta, M> {
    /// Compute it.
    pub(super) fn fill(&self) {
        let job = self.pass.job.as_ref().expect("a claimed tile has a job");
        job.scene.fill_tile(self.origin);
    }
}

impl<P: Pixel, Meta, M> Drop for Tile<P, Meta, M> {
    fn drop(&mut self) {
        if self.pass.unfinished.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.pass.helpers.iter().for_each(Waker::wake);
        }
    }
}

/// One band, claimed and not yet drawn.
pub(super) struct Band<P: Pixel, Meta, M> {
    pass: Ticket<P, Meta, M>,
    words: Range<usize>,
}

impl<P: Pixel, Meta, M> Band<P, Meta, M> {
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
