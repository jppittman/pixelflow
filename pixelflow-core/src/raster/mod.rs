//! Raster bands as messages on a run queue. The sender lends one synchronous
//! pass; workers claim disjoint bands until the lattice is covered.
extern crate std;
use crate::lattice::manifold::Manifold;
use actor_scheduler::{
    GreenSender, HandlerError, RunQueue, WorkerSpawner, green_channel,
    mealy::{Flush, Inbox, Node, Transducer, Wiring},
    spsc::{SpscReceiver, TryRecvError},
};
use alloc::vec::Vec;
use std::{
    ops::Range,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod native;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub use native::render;

use crate::{IndexRange, PlaneRegion};

/// A destination word determines the sample convention and store ABI.
trait Sample: Send + Sized {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self], pitch: usize);
}

impl Sample for f32 {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self], pitch: usize) {
        // SAFETY: restore the worker's mode before returning the loan. Both
        // destinations run under the same denormal mode, so one manifold
        // renders to the same values whichever word it lands in.
        let _guard = unsafe { crate::FastMathGuard::new() };
        program.collapse_rows(range.into(), out, pitch);
    }
}

impl Sample for u32 {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self], pitch: usize) {
        // SAFETY: restore the worker's mode before returning the loan.
        let _guard = unsafe { crate::FastMathGuard::new() };
        program.collapse_int_rows(
            PlaneRegion::pixels(range.x0(), range.y0(), range.width(), range.rows()),
            out,
            pitch,
        );
    }
}

struct Raster<'a> {
    program: &'a Manifold,
    origin: [usize; 2],
    width: usize,
    pitch: usize,
    chunk: usize,
    period: Option<usize>,
}

fn chunk([width, height]: [usize; 2], pitch: usize, band: usize) -> usize {
    // A shallow dense plane can expose fewer bands than workers.
    // Pitched planes keep whole rows so no claim starts in padding.
    let wide = width == pitch && width >= 16 * Manifold::SPAN_WORDS && height <= band;
    if height == 1 || wide {
        Manifold::SPAN_WORDS
    } else {
        pitch
            .checked_mul(band.min(height.max(1)))
            .expect("raster band overflow")
    }
}

// Single-worker dispatch always uses the complete extent. A pool also
// needs these exact worker claims. Split spans can straddle a row seam.
pub(crate) fn sample_regions(extent: [u32; 2]) -> Vec<[u32; 2]> {
    assert!(!extent.contains(&0), "empty sample extent");
    let [width, height] = extent.map(|n| n as usize);
    let step = chunk([width, height], width, Manifold::DEFAULT_BAND_ROWS as usize);
    if step < width {
        return (0..=step.ilog2()).map(|i| [1 << i, 1]).collect();
    }
    let rows = step / width;
    [rows, height % rows]
        .into_iter()
        .filter(|&h| h > 0 && h < height)
        .map(|h| [extent[0], h as u32])
        .collect()
}

impl<'a> Raster<'a> {
    fn new(program: &'a Manifold, width: usize, pitch: usize, height: usize) -> Self {
        let chunk = chunk([width, height], pitch, program.preferred_band_rows());
        Self {
            program,
            origin: [0, 0],
            width,
            pitch,
            chunk,
            period: None,
        }
    }

    fn claims(&self, height: usize) -> usize {
        self.len(height).div_ceil(self.chunk)
    }

    fn len(&self, height: usize) -> usize {
        if height == 1 {
            return self.width;
        }
        self.pitch
            .checked_mul(height)
            .expect("raster length overflow")
    }

    fn dispatch<T: Sample>(&self, pool: &mut Rasterizers, output: &mut [T]) {
        let len = self.len(output.len() / self.pitch);
        pool.render(&mut output[..len], 1, self.chunk, |range, out| {
            self.fill(range.start, out)
        });
    }

    fn fill<T: Sample>(&self, mut start: usize, mut out: &mut [T]) {
        while !out.is_empty() {
            let x = start % self.pitch;
            let y = start / self.pitch;
            // Periodic demands may span the end of the plane. Keep their
            // claims within a single row for resident row specializations.
            let complete = if self.period.is_none() && x == 0 {
                out.len() / self.pitch
            } else {
                0
            };
            let count = if complete > 0 {
                complete * self.pitch
            } else {
                out.len().min(self.pitch - x)
            };
            let count = if complete <= 1 && self.pitch == self.width {
                self.program.row_prefix(count)
            } else {
                count
            };
            let (region, rest) = out.split_at_mut(count);
            T::write(
                self.program,
                IndexRange::new(
                    self.origin[0].checked_add(x).expect("raster X overflow"),
                    self.origin[1].checked_add(y).expect("raster Y overflow"),
                    count.min(self.width - x),
                    complete.max(1),
                ),
                region,
                self.pitch,
            );
            // A periodic claim ends no later than its row. Reduce at the
            // seam before the next claim, even when the period is usize::MAX.
            start += count;
            if self.period == Some(start) {
                start = 0;
            }
            out = rest;
        }
    }
}

pub(crate) fn periodic(program: &Manifold, range: IndexRange, offset: u64, out: &mut [f32]) {
    let width = range.width();
    let rows = range.rows();
    let len = width.checked_mul(rows).expect("periodic raster overflow");
    assert!(len > 0, "empty periodic raster");
    let raster = Raster {
        origin: [range.x0(), range.y0()],
        period: Some(len),
        ..Raster::new(program, width, width, rows)
    };
    raster.fill((offset % len as u64) as usize, out);
}

pub(crate) fn rasterize(program: &Manifold, range: IndexRange, out: &mut [f32]) {
    let raster = Raster {
        origin: [range.x0(), range.y0()],
        ..Raster::new(program, range.width(), range.width(), range.rows())
    };
    host::dispatch(&raster, out);
}

#[cfg(target_arch = "wasm32")]
mod wasi;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use native as host;
#[cfg(target_arch = "wasm32")]
use wasi as host;

pub(crate) use host::PRODUCT_RATES;

struct Pass<'a> {
    next: AtomicUsize,
    rows: usize,
    band: usize,
    draw: &'a (dyn Fn(Range<usize>) + Sync),
}

impl Pass<'_> {
    /// Claim the next band, if any is left.
    fn claim(&self) -> Option<Range<usize>> {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        if i >= self.rows.div_ceil(self.band) {
            return None;
        }
        let start = i * self.band;
        Some(start..start.saturating_add(self.band).min(self.rows))
    }
}

#[derive(Default)]
struct Progress {
    pending: usize,
    failed: bool,
}

#[derive(Default)]
struct Fence {
    progress: Mutex<Progress>,
    done: Condvar,
}

struct Loan {
    pass: *const (),
    fence: Arc<Fence>,
    finished: bool,
}

// SAFETY: the only constructor registers this non-cloneable loan under a
// Join before publishing it. The shared Pass is Sync and the sender waits
// for every Loan to drop, even when send or a draw panics.
unsafe impl Send for Loan {}

impl Drop for Loan {
    fn drop(&mut self) {
        let mut state = self
            .fence
            .progress
            .lock()
            .expect("raster completion poisoned");
        state.failed |= !self.finished;
        state.pending -= 1;
        if state.pending == 0 {
            self.fence.done.notify_one();
        }
    }
}

struct Join<'a> {
    fence: &'a Arc<Fence>,
    pass: &'a Pass<'a>,
}
impl Drop for Join<'_> {
    fn drop(&mut self) {
        let state = self
            .fence
            .progress
            .lock()
            .expect("raster completion poisoned");
        let state = self
            .fence
            .done
            .wait_while(state, |s| s.pending != 0)
            .expect("raster completion poisoned");
        let failed = state.failed;
        drop(state);
        if failed && !std::thread::panicking() {
            panic!("rasterizer abandoned a frame loan");
        }
    }
}

/// One band of a pass on loan to the inbox that handed it out.
struct Band {
    pass: *const (),
    rows: Range<usize>,
}

// SAFETY: as for `Loan`. A band is drawn before its inbox is asked for
// another, so the loan it came from is still out.
unsafe impl Send for Band {}

/// The bands of whichever pass is on loan, shared with every other worker's
/// inbox through the pass's counter. The loan goes back once none are left.
struct Bands {
    loans: SpscReceiver<Loan>,
    loan: Option<Loan>,
}

impl Inbox for Bands {
    type Item = Band;
    fn take(&mut self) -> Result<Band, TryRecvError> {
        loop {
            let Some(mut loan) = self.loan.take() else {
                self.loan = Some(self.loans.try_recv()?);
                continue;
            };
            let pass = loan.pass;
            // SAFETY: the Join surrounding the pass outlives the loan.
            if let Some(rows) = unsafe { &*pass.cast::<Pass<'_>>() }.claim() {
                self.loan = Some(loan);
                return Ok(Band { pass, rows });
            }
            loan.finished = true;
        }
    }
}

/// Draws bands. It has no state, so the workers share one.
struct Rasterizer;
impl Transducer for Rasterizer {
    type Input = Band;
    type Output = ();
    fn step(&mut self, band: Band) -> Result<(), HandlerError> {
        // SAFETY: the band's loan is out until its inbox is asked for more.
        (unsafe { &*band.pass.cast::<Pass<'_>>() }.draw)(band.rows);
        Ok(())
    }
}

struct Drawn;
impl Wiring for Drawn {
    type Out = ();
    fn flush(&mut self, (): &mut ()) -> Flush {
        Flush::Done
    }
}

/// A single producer and the workers its bands run on. Dropping the producer
/// closes their run queue. The host owns the execution resources.
pub struct Rasterizers {
    active: usize,
    actors: Vec<GreenSender<Loan>>,
    queue: RunQueue,
    fence: Arc<Fence>,
}

impl Rasterizers {
    /// Start persistent workers on the supplied platform host.
    pub fn new(count: usize, host: impl WorkerSpawner) -> Self {
        let mut pool = Self {
            active: count,
            actors: Vec::new(),
            queue: RunQueue::new(count, host),
            fence: Arc::default(),
        };
        pool.seat(count);
        pool
    }

    fn resize(&mut self, count: usize, host: impl WorkerSpawner) {
        assert!(count > 0);
        self.active = count;
        self.queue
            .grow(count.saturating_sub(self.actors.len()), host);
        self.seat(count);
    }

    /// Give every worker a mailbox to draw from.
    fn seat(&mut self, count: usize) {
        let queue = &self.queue;
        self.actors.extend((self.actors.len()..count).map(|_| {
            let place = queue.place();
            let (tx, loans) = green_channel(2, place.waker());
            place
                .start(Node::new(Rasterizer, Bands { loans, loan: None }, Drawn))
                .keep();
            tx
        }));
    }
    /// Number of workers available to the current pass.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.active
    }

    /// Number of independent tickets for a packed frame.
    #[must_use]
    pub fn pixel_claims(program: &Manifold, width: usize, pitch: usize, height: usize) -> usize {
        Raster::new(program, width, pitch, height).claims(height)
    }

    /// Collapse a bound pixel manifold over disjoint pitched bands.
    pub fn pixels(&mut self, program: &Manifold, pixels: &mut [u32], width: usize, pitch: usize) {
        assert!(
            pitch >= width && width > 0 && pixels.len().is_multiple_of(pitch),
            "invalid pitched raster"
        );
        Raster::new(program, width, pitch, pixels.len() / pitch).dispatch(self, pixels);
    }

    /// Render one pitched output. Each callback receives exclusive rows,
    /// including their padding. The kernel owns the logical width.
    pub fn render<T: Send>(
        &mut self,
        pixels: &mut [T],
        pitch: usize,
        band: usize,
        draw: impl Fn(Range<usize>, &mut [T]) + Sync,
    ) {
        assert!(
            pitch > 0 && pixels.len().is_multiple_of(pitch),
            "incomplete pitched rows"
        );
        let height = pixels.len() / pitch;
        let address = pixels.as_mut_ptr().expose_provenance();
        self.run(height, band, |rows| {
            // SAFETY: the pass only lends disjoint whole rows of this slice
            // and joins all loans before returning, including during unwind.
            let words = unsafe {
                std::slice::from_raw_parts_mut(
                    std::ptr::with_exposed_provenance_mut::<T>(address).add(rows.start * pitch),
                    rows.len() * pitch,
                )
            };
            draw(rows, words);
        });
    }

    /// Cover each row exactly once. All writes are published before return.
    pub fn run(&mut self, rows: usize, band: usize, draw: impl Fn(Range<usize>) + Sync) {
        assert!(band > 0 && rows <= isize::MAX as usize);
        let pass = Pass {
            next: AtomicUsize::new(0),
            rows,
            band,
            draw: &draw,
        };
        let join = Join {
            fence: &self.fence,
            pass: &pass,
        };
        for actor in self.actors[..self.active].iter().take(rows.div_ceil(band)) {
            let mut state = self
                .fence
                .progress
                .lock()
                .expect("raster completion poisoned");
            if state.failed {
                break;
            }
            state.pending += 1;
            drop(state);
            let loan = Loan {
                pass: std::ptr::from_ref(join.pass).cast(),
                fence: self.fence.clone(),
                finished: false,
            };
            actor.send(loan).expect("rasterizer unavailable");
        }
        drop(join);
    }
}

#[cfg(test)]
mod tests;
