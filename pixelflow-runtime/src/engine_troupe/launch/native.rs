use super::super::*;
use super::{Completion, Renderer};
use actor_scheduler::ActorScheduler;

pub(crate) fn configure(_config: &mut EngineConfig) {}

pub(crate) fn troupe() -> Troupe {
    log::info!("JIT ISA tier: {}", pixelflow_codegen::isa::detect().name());
    Troupe::new_with_waker(Some(super::waker()))
}

pub(crate) fn play(troupe: Troupe) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    troupe.play()
}

/// Bridges the renderer's response channel straight into the render coordinator's own green
/// node — no engine round-trip (step 5c of the mesh migration doc).
///
/// [`RendererActor`] hands completed frames back over a bare `mpsc::Sender` so
/// pixelflow-graphics stays decoupled from any particular consumer's message enum. This actor
/// is the one place that channel meets the coordinator's management lane — `handle_os` blocking
/// on `response_rx.recv()` *is* the actor, the same way `PtyReader::handle_os` blocking on
/// `epoll_wait` is that actor's entire job.
///
/// The forward to `coordinator` uses [`GreenSender::send`], not the scheduler's port sender:
/// this is a handler pushing into another actor's inbox, not a `Wiring::flush`, so the
/// bounded-backoff-then-loud-timeout posture is the right one — `mealy::send_port` is reserved
/// for flush (see its doc).
///
/// The scheduler only calls `handle_os` after the doorbell has woken at least once, so — same
/// as `PtyReader` waiting for its first `Bind` — this actor needs one doorbell ring to start its
/// loop; `spawn_renderer` rings it right after spawning the thread. Once `handle_os` returns
/// `Busy` the scheduler keeps re-entering it without waiting on the doorbell again, so from then
/// on the loop is self-sustaining.
pub(crate) struct RasterizerForwarder {
    pub(crate) response_rx:
        std::sync::mpsc::Receiver<RenderResponse<PlatformPixel, WindowMeta, PlatformMemory>>,
    pub(crate) coordinator: GreenSender<RenderResponse<PlatformPixel, WindowMeta, PlatformMemory>>,
    /// Sends itself `Shutdown` once the renderer drops its sender, so the scheduler loop
    /// (and the OS thread underneath it) actually exits instead of parking on an empty
    /// doorbell forever. `Quit`/`AppManagement::Quit`/`CloseRequested` also send `Shutdown`
    /// here directly; this is the fallback for whichever signal arrives second.
    pub(crate) self_handle: Option<ActorHandle<Infallible, Infallible, Infallible>>,
}

impl ActorTypes for RasterizerForwarder {
    type Data = Infallible;
    type Control = Infallible;
    type Management = Infallible;
}

impl Actor<Infallible, Infallible, Infallible> for RasterizerForwarder {
    fn handle_data(&mut self, msg: Infallible) -> HandlerResult {
        match msg {}
    }

    fn handle_control(&mut self, msg: Infallible) -> HandlerResult {
        match msg {}
    }

    fn handle_management(&mut self, msg: Infallible) -> HandlerResult {
        match msg {}
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        match self.response_rx.recv() {
            Ok(response) => match self.coordinator.send(response) {
                Ok(()) => Ok(ActorStatus::Busy),
                Err(SendError::Disconnected) => {
                    log::warn!("Coordinator gone; renderer forwarder shutting down");
                    self.shut_down();
                    Ok(ActorStatus::Idle)
                }
                // The render credit bounds this edge to one in flight, so the ring should never
                // stay full past the backoff window — a timeout means the host is wedged, and
                // the answer is a loud crash, not quiet retrying.
                Err(SendError::Timeout) => {
                    panic!("green host unresponsive: coordinator forward relay timed out")
                }
            },
            Err(_) => {
                // The renderer shut down and dropped its sender; there is nothing left to
                // forward, so this actor's work is done too.
                self.shut_down();
                Ok(ActorStatus::Idle)
            }
        }
    }
}

impl RasterizerForwarder {
    fn shut_down(&mut self) {
        if let Some(handle) = self.self_handle.take()
            && let Err(e) = handle.send(Message::Shutdown)
        {
            log::debug!("Renderer forwarder self-shutdown send failed: {}", e);
        }
    }
}

/// Spawn the renderer actor with its bootstrap handshake, and the forwarder that turns its
/// bare `mpsc` responses into direct sends on the coordinator's management lane.
///
/// A free function, not a method on `EngineHandler`: nothing here needs the engine any more once
/// the forwarder's target is the coordinator instead of it (step 5c of the mesh migration doc).
/// Called once from `Troupe::with_config`, before the green-host thread spawns — it needs only
/// `render_threads` from config and the coordinator's already-built management-lane sender.
///
/// Returns the renderer's own handle (which goes straight into `CoordinatorWiring`, never to
/// the engine — see `GreenReadyBundle`'s doc for why it can't be shared) and the forwarder's
/// handle (which the engine keeps for its shutdown cascade).
pub(crate) fn spawn_renderer(render_threads: usize, coordinator: Completion) -> Renderer {
    // Step 1: Spawn renderer with setup handle
    let (setup_handle, _rasterizer_thread) =
        RendererActor::<PlatformPixel, WindowMeta, PlatformMemory>::spawn_with_setup(
            render_threads,
        );

    // Step 2: Create response channel (the forwarder receives render results here)
    let (response_tx, response_rx) =
        std::sync::mpsc::channel::<RenderResponse<PlatformPixel, WindowMeta, PlatformMemory>>();

    // Step 3: Run the forwarder as a real actor rather than a bare thread — it is addressable (a
    // real Shutdown on the Quit paths, not an implicit exit whenever the renderer happens to
    // drop its sender), managed the same way the rest of the troupe is. Its lanes are
    // `Infallible`: nothing but `Shutdown` and the doorbell ever reaches it, so
    // `data_buffer_size` of 1 is a formality.
    let mut builder = ActorBuilder::new(1, None);
    let self_handle = builder.add_producer();
    let forwarder_handle = builder.add_producer();
    let mut forwarder_scheduler: ActorScheduler<Infallible, Infallible, Infallible> =
        builder.build();
    let mut forwarder = RasterizerForwarder {
        response_rx,
        coordinator,
        self_handle: Some(self_handle),
    };
    std::thread::Builder::new()
        .name("renderer-forwarder".into())
        .spawn(move || {
            forwarder_scheduler.run(&mut forwarder);
        })
        .expect("failed to spawn renderer forwarder thread");
    // The scheduler blocks on its doorbell until woken; with `Infallible` lanes there is no
    // message to send, so ring the doorbell directly to start the loop.
    forwarder_handle.waker().wake();

    // Step 4: Complete bootstrap - register response channel and get full handle
    let rasterizer_handle = setup_handle.register(response_tx);

    log::info!("Renderer actor initialized via bootstrap");
    (rasterizer_handle, Some(forwarder_handle))
}
