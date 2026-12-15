/// Launch a troupe's non-main actors through the browser's WASI thread host.
/// JavaScript observes each worker exit after `wasi_thread_start` returns.
pub struct WebWorkers;

impl actor_scheduler::WorkerSpawner for WebWorkers {
    fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        // Joining on the browser main thread would prevent callback dispatch.
        drop(
            std::thread::Builder::new()
                .spawn(worker)
                .expect("cannot start troupe worker"),
        );
    }
}
