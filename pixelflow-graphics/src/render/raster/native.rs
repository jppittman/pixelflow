use super::Rasterizers;
use actor_scheduler::WorkerSpawner;
use pixelflow_core::FastMathGuard;
use std::{
    cell::RefCell,
    thread::{self, JoinHandle},
};

#[derive(Default)]
struct Host(RefCell<Vec<JoinHandle<()>>>);
impl WorkerSpawner for &Host {
    fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        let handle = thread::Builder::new()
            .name("pixelflow-raster".into())
            .spawn(move || {
                // SAFETY: only raster work runs on this dedicated thread.
                let _guard = unsafe { FastMathGuard::new() };
                worker()
            })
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
    _host: Host,
}
thread_local! {static TEAM:RefCell<Option<Team>>=const{RefCell::new(None)};}

pub(in crate::render) fn render(count: usize, draw: impl FnOnce(&mut Rasterizers)) {
    TEAM.with_borrow_mut(|slot| {
        if slot
            .as_ref()
            .is_some_and(|team| team.pool.threads() != count)
        {
            *slot = None;
        }
        let team = slot.get_or_insert_with(|| {
            let host = Host::default();
            Team {
                pool: Rasterizers::new(count, &host),
                _host: host,
            }
        });
        draw(&mut team.pool);
    });
}
