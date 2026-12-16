//! Persistent raster transducers. The sender lends one synchronous pass;
//! workers dynamically claim disjoint bands until the lattice is covered.
use actor_scheduler::{
    ActorBuilder, ActorHandle, HandlerError, Message, WorkerSpawner,
    mealy::{Flush, Lane, Transducer, Wiring},
};
use std::{
    convert::Infallible,
    ops::Range,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod native;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) use native::render;

struct Pass<'a> {
    next: AtomicUsize,
    rows: usize,
    band: usize,
    draw: &'a (dyn Fn(Range<usize>) + Sync),
}

impl Pass<'_> {
    fn drain(&self) {
        let count = self.rows.div_ceil(self.band);
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                return;
            }
            let start = i * self.band;
            (self.draw)(start..start.saturating_add(self.band).min(self.rows));
        }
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

struct Rasterizer;
impl Transducer for Rasterizer {
    type Input = Lane<Infallible, Infallible, Loan>;
    type Output = Option<Loan>;
    fn step(&mut self, input: Self::Input) -> Result<Self::Output, HandlerError> {
        let Lane::Data(loan) = input;
        // SAFETY: the Join surrounding dispatch outlives this borrow.
        unsafe { &*loan.pass.cast::<Pass<'_>>() }.drain();
        Ok(Some(loan))
    }
}

struct Return;
impl Wiring for Return {
    type Out = Option<Loan>;
    fn flush(&mut self, out: &mut Self::Out) -> Flush {
        if let Some(mut loan) = out.take() {
            loan.finished = true;
        }
        Flush::Done
    }
}

/// A single producer and its dedicated raster actors. Dropping the producer
/// closes each worker's inbox. The host owns the execution resources.
pub struct Rasterizers {
    actors: Vec<ActorHandle<Loan, Infallible, Infallible>>,
    fence: Arc<Fence>,
}

impl Rasterizers {
    /// Start persistent workers on the supplied platform host.
    pub fn new(count: usize, host: impl WorkerSpawner) -> Self {
        assert!(count > 0);
        let actors = (0..count)
            .map(|_| {
                let mut builder = ActorBuilder::new(2, None);
                let tx = builder.add_producer();
                let mut worker = builder.build_dedicated_thread(Rasterizer, Return);
                host.spawn(move || worker.run());
                tx
            })
            .collect();
        Self {
            actors,
            fence: Arc::default(),
        }
    }
    /// Number of live endpoints allocated for this renderer.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.actors.len()
    }

    /// Collapse a bound pixel manifold over disjoint pitched bands.
    pub fn pixels(
        &mut self,
        program: &pixelflow_core::lattice::manifold::Manifold,
        pixels: &mut [u32],
        width: usize,
        pitch: usize,
    ) {
        assert!(pitch >= width && width > 0, "invalid pixel width");
        self.render(pixels, pitch, program.preferred_band_rows(), |rows, out| {
            program.collapse_int_rows(
                pixelflow_core::PlaneRegion::rows(width, rows.start, rows.len()),
                out,
                pitch,
            );
        });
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
        for actor in self.actors.iter().take(rows.div_ceil(band)) {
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
            actor
                .send(Message::Data(loan))
                .expect("rasterizer unavailable");
        }
        drop(join);
    }
}

#[cfg(test)]
mod tests;
