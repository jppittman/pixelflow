use super::Rasterizers;
use super::std;
use crate::lattice::quotient::Rates;
use actor_scheduler::WorkerSpawner;
use alloc::vec::Vec;
use std::{
    cell::RefCell,
    thread::{self, JoinHandle},
};

impl Rasterizers {
    fn resize(&mut self, count: usize, host: impl WorkerSpawner) {
        assert!(count > 0);
        self.active = count;
        self.queue
            .grow(count.saturating_sub(self.actors.len()), host);
        self.seat(count);
    }
}

/// Relative compilation and tabulation prices for this raster target.
pub(crate) const PRODUCT_RATES: Rates = Rates::SIMD;

#[derive(Default)]
struct Host(RefCell<Vec<JoinHandle<()>>>);
impl WorkerSpawner for &Host {
    fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        let handle = thread::Builder::new()
            .name("pixelflow-raster".into())
            .spawn(worker)
            .expect("start rasterizer");
        self.0.borrow_mut().push(handle);
    }
}
impl Drop for Host {
    fn drop(&mut self) {
        for handle in self.0.get_mut().drain(..) {
            handle.join().expect("rasterizer panicked");
        }
    }
}

// One producer per rendering thread. Drop endpoints before joining the host.
struct Team {
    pool: Rasterizers,
    host: Host,
}
std::thread_local! {static TEAM:RefCell<Option<Team>>=const{RefCell::new(None)};}

/// Borrow the calling thread's persistent raster pool, growing it on demand.
pub fn render(count: usize, draw: impl FnOnce(&mut Rasterizers)) {
    TEAM.with_borrow_mut(|slot| {
        if let Some(team) = slot {
            team.pool.resize(count, &team.host);
            return draw(&mut team.pool);
        }
        let team = slot.insert({
            let host = Host::default();
            Team {
                pool: Rasterizers::new(count, &host),
                host,
            }
        });
        draw(&mut team.pool);
    });
}

#[cfg(test)]
#[test]
fn dense_bakes_reuse_the_renderers_workers_across_sizes() {
    let ids = || {
        TEAM.with_borrow(|slot| {
            slot.as_ref()
                .expect("native raster pool")
                .host
                .0
                .borrow()
                .iter()
                .map(|worker| worker.thread().id())
                .collect::<Vec<_>>()
        })
    };
    render(2, |pool| assert_eq!(pool.threads(), 2));
    let initial = ids();
    for width in [131_073, 32_768, 131_073] {
        let samples = crate::Lattice::frame(width, 1).bake(&crate::Kernel::x());
        assert_eq!(samples.buffer()[width - 1], (width - 1) as f32);
        assert!(ids().starts_with(&initial));
    }
    let grown = ids();
    render(1, |pool| assert_eq!(pool.threads(), 1));
    assert_eq!(ids(), grown);
}

pub(super) fn dispatch(raster: &super::Raster<'_>, out: &mut [f32]) {
    const MIN_WORDS: usize = 16 * super::Manifold::SPAN_WORDS;
    let capacity = (out.len() / MIN_WORDS).min(raster.claims(out.len() / raster.width));
    if capacity < 2 {
        return raster.fill(0, out);
    }
    let workers = std::thread::available_parallelism()
        .expect("CPU lattice worker count")
        .get()
        .min(capacity);
    if workers == 1 {
        return raster.fill(0, out);
    }
    render(workers, |pool| raster.dispatch(pool, out));
}
