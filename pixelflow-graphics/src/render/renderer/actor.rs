//! Render actor for asynchronous frame rendering.
//!
//! The `RendererActor` provides a message-based interface for parallel frame
//! rendering using the actor-scheduler's three-lane priority system:
//!
//! - **Data Lane**: Frame rendering requests with natural backpressure
//! - **Management Lane**: Thread count updates and configuration queries
//! - **Control Lane**: Shutdown and pause/resume commands
//!
//! # Bootstrap Pattern
//!
//! The actor uses a **bootstrap handshake** to ensure you can't send
//! render requests before registering where responses should go:
//!
//! ```
//! use actor_scheduler::Message;
//! use pixelflow_graphics::render::renderer::{RenderRequest, RendererActor};
//! use pixelflow_graphics::render::scene::constant_scene_for;
//! use pixelflow_graphics::{Frame, Rgba8};
//! use std::sync::mpsc;
//!
//! // Step 1: spawn, which hands back only the setup handle.
//! let (setup, thread) = RendererActor::<Rgba8>::spawn_with_setup(1);
//!
//! // Step 2: register a response channel. Only this yields a handle that can
//! // send render requests.
//! let (response_tx, response_rx) = mpsc::channel();
//! let renderer = setup.register(response_tx);
//!
//! // Step 3: send a request, and receive the rendered frame.
//! let request = RenderRequest {
//!     scene: constant_scene_for::<Rgba8>([1.0, 0.0, 0.0, 1.0], [8, 8]),
//!     frame: Frame::new(8, 8),
//!     meta: (),
//! };
//! renderer.send(Message::Data(request)).unwrap();
//! let rendered = response_rx.recv().unwrap().frame;
//! assert_eq!((rendered.data[0].r(), rendered.data[0].g()), (255, 0));
//!
//! renderer.send(Message::Shutdown).unwrap();
//! thread.join().unwrap();
//! ```

use super::messages::{
    RenderConfig, RenderControl, RenderManagement, RenderRequest, RenderResponse, RendererSetup,
    RendererSetupHandle,
};
use crate::render::Pixel;
use crate::render::scene::RenderTarget;
use actor_scheduler::mealy::{Flush, PortTarget, send_port};
use actor_scheduler::{
    Actor, ActorScheduler, ActorStatus, ActorTypes, Handler, HandlerError, HandlerResult,
    SystemStatus,
};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

// ────────────────────────────────────────────────────────────────────────────
// RenderCore: the pure decision logic
// ────────────────────────────────────────────────────────────────────────────

/// What a step decides to emit. `Default` (nothing) is for the control and management steps that
/// only change the configuration.
///
/// **A draw always fills `response`.** A render returns its frame, paused or not; see
/// [`RenderCore::render`], where the return type makes that a compile-time obligation rather
/// than a convention.
pub(crate) struct RenderCoreOut<P: Pixel, Meta = (), M = Vec<P>> {
    pub(crate) response: Option<RenderResponse<P, Meta, M>>,
    /// The answer to a [`RenderManagement::GetConfig`], with where it goes.
    pub(crate) report: Option<(Sender<RenderConfig>, RenderConfig)>,
}

// Hand-written rather than `#[derive(Default)]`: the derive macro would add a spurious
// `P: Default` bound even though `Option<RenderResponse<P>>` needs no such bound on `P`.
impl<P: Pixel, Meta, M> Default for RenderCoreOut<P, Meta, M> {
    fn default() -> Self {
        Self {
            response: None,
            report: None,
        }
    }
}

/// Marks a type that makes `T`s and never holds one, so it is `Sync` whatever `T` is.
type Produces<T> = std::marker::PhantomData<fn() -> T>;

/// Pure render decisions: pause/resume, thread count, and the actual `Scene::render` call. It
/// holds nothing. The [`RenderConfig`] in force arrives with each message and leaves with the
/// output, so a handler is a function, testable with no scheduler in the loop.
pub(crate) struct RenderCore<P: Pixel, Meta = (), M = Vec<P>> {
    _frame: Produces<(P, Meta, M)>,
}

impl<P: Pixel, Meta, M: RenderTarget<P>> RenderCore<P, Meta, M> {
    fn new() -> Self {
        Self {
            _frame: std::marker::PhantomData,
        }
    }

    /// Render a request, **always returning its frame**.
    ///
    /// The obligation is in the signature rather than in a comment: this returns
    /// `RenderResponse`, which requires a `Frame`, and the only frame in scope is the one that
    /// arrived in `request`. A paused early-return that dropped the request would leave nothing
    /// to build the return value from, so it does not compile. That matters because the frame is
    /// the caller's sole render buffer — losing it is not a dropped frame, it is a lost
    /// allocation the caller can never recover.
    ///
    /// Infallible on purpose. Rendering writes pixels into a buffer and has no failure mode,
    /// and a `Result` here would reintroduce exactly the hole this signature closes: an `Err`
    /// path carrying no frame.
    fn render(
        &self,
        config: &RenderConfig,
        request: RenderRequest<P, Meta, M>,
    ) -> RenderResponse<P, Meta, M> {
        let RenderRequest { scene, frame, meta } = request;

        if config.paused {
            log::debug!("Renderer paused; returning the frame unrendered");
            return RenderResponse {
                frame,
                render_time: None,
                meta,
            };
        }

        let start = Instant::now();
        let frame = M::render_scene(frame, &scene, config.num_threads);
        let render_time = start.elapsed();

        log::trace!(
            "Rendered {}x{} frame in {:?} ({} threads)",
            frame.width,
            frame.height,
            render_time,
            config.num_threads
        );

        // `meta` is handed straight back, never inspected — see `RenderRequest::meta`.
        RenderResponse {
            frame,
            render_time: Some(render_time),
            meta,
        }
    }
}

impl<P: Pixel, Meta, M: RenderTarget<P>>
    Handler<
        (RenderConfig, RenderRequest<P, Meta, M>),
        (RenderConfig, RenderControl),
        (RenderConfig, RenderManagement),
    > for RenderCore<P, Meta, M>
{
    type Out = (RenderConfig, RenderCoreOut<P, Meta, M>);

    /// Delegates to [`RenderCore::render`], which is where the frame-return obligation is
    /// enforced. Deliberately a one-liner: there is no branch here that could lose a frame.
    fn handle_data(
        &self,
        (config, request): (RenderConfig, RenderRequest<P, Meta, M>),
    ) -> Result<Self::Out, HandlerError> {
        let response = Some(self.render(&config, request));
        Ok((
            config,
            RenderCoreOut {
                response,
                report: None,
            },
        ))
    }

    fn handle_control(
        &self,
        (config, ctrl): (RenderConfig, RenderControl),
    ) -> Result<Self::Out, HandlerError> {
        let paused = match ctrl {
            RenderControl::Pause => true,
            RenderControl::Resume => false,
        };
        log::info!("Renderer {}", if paused { "paused" } else { "resumed" });
        Ok((RenderConfig { paused, ..config }, RenderCoreOut::default()))
    }

    fn handle_management(
        &self,
        (config, mgmt): (RenderConfig, RenderManagement),
    ) -> Result<Self::Out, HandlerError> {
        match mgmt {
            RenderManagement::SetThreadCount(count) => {
                let num_threads = count.max(1);
                log::info!(
                    "Renderer thread count updated: {} -> {}",
                    config.num_threads,
                    num_threads
                );
                Ok((
                    RenderConfig {
                        num_threads,
                        ..config
                    },
                    RenderCoreOut::default(),
                ))
            }
            RenderManagement::GetConfig { response_tx } => {
                let report = Some((response_tx, config));
                Ok((
                    config,
                    RenderCoreOut {
                        response: None,
                        report,
                    },
                ))
            }
        }
    }
}

#[cfg(test)]
mod core_tests {
    //! `RenderCore` in isolation — no threads, no bootstrap handshake, no scheduler. Mirrors
    //! `vsync_actor.rs`'s `mod tests` for `VsyncCore`.

    use super::*;
    use crate::render::color::Rgba8;
    use crate::render::frame::Frame;
    use crate::render::scene::constant_scene_for;
    use std::sync::mpsc;

    /// Opaque red — a scene has to be *some* colour; which one is not the point.
    const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

    fn request(size: u32) -> RenderRequest<Rgba8> {
        RenderRequest {
            scene: constant_scene_for::<Rgba8>(RED, [size, size]),
            frame: Frame::new(size, size),
            meta: (),
        }
    }

    /// The property `meta` exists for: a caller that must split a value apart to send the frame
    /// can send the rest of it along and get it back, instead of stashing it and reassembling
    /// on completion. `pixelflow-runtime`'s `pending_render` is exactly that stash.
    #[test]
    fn meta_round_trips_untouched_through_a_render() {
        #[derive(Debug, PartialEq)]
        struct WindowMeta {
            id: u64,
            width_px: u32,
            scale: f64,
        }

        let core = RenderCore::<Rgba8, WindowMeta>::new();
        let (_, out) = core
            .handle_data((
                RenderConfig::started(1),
                RenderRequest {
                    scene: constant_scene_for::<Rgba8>(GREEN, [8, 8]),
                    frame: Frame::new(8, 8),
                    meta: WindowMeta {
                        id: 42,
                        width_px: 1920,
                        scale: 2.0,
                    },
                },
            ))
            .unwrap();

        let response = out.response.expect("must render when not paused");
        assert_eq!(
            response.meta,
            WindowMeta {
                id: 42,
                width_px: 1920,
                scale: 2.0
            },
            "meta must come back exactly as it went in"
        );
        assert_eq!(response.frame.width, 8, "and the frame is still rendered");
    }

    #[test]
    fn an_unpaused_core_renders_and_emits_a_response() {
        let core = RenderCore::<Rgba8>::new();
        let (_, out) = core
            .handle_data((RenderConfig::started(1), request(8)))
            .unwrap();
        let response = out.response.expect("must render when not paused");
        assert_eq!(response.frame.width, 8);
        assert_eq!(response.frame.height, 8);
    }

    /// The renderer does not care where a frame's memory came from: a frame in
    /// memory that is not a `Vec`, at a pitch wider than its rows, comes back
    /// drawn and still in that memory.
    #[test]
    fn a_core_renders_into_whatever_memory_the_frame_was_lent_in() {
        let memory: Box<[Rgba8]> = vec![Rgba8::default(); 12 * 8].into_boxed_slice();
        let address = memory.as_ptr();
        let core = RenderCore::<Rgba8, (), Box<[Rgba8]>>::new();
        let (_, out) = core
            .handle_data((
                RenderConfig::started(1),
                RenderRequest {
                    scene: constant_scene_for::<Rgba8>(RED, [8, 8]),
                    frame: Frame::from_memory(memory, 8, 8, 12),
                    meta: (),
                },
            ))
            .unwrap();
        let frame = out.response.expect("must render when not paused").frame;
        assert_eq!(
            frame.data.as_ptr(),
            address,
            "the frame's own memory comes back"
        );
        assert_eq!((frame.data[0].r(), frame.data[7 * 12 + 7].r()), (255, 255));
        assert_eq!(frame.data[8].r(), 0, "padding past the row is not drawn");
    }

    #[test]
    fn a_paused_core_returns_the_frame_unrendered() {
        // Previously this asserted the response was `None` — i.e. that pausing *dropped* the
        // request. That destroyed the caller's sole render buffer, which is a lost allocation
        // rather than a skipped frame. The frame now comes back either way; only `render_time`
        // reports whether it was drawn into.
        let core = RenderCore::<Rgba8>::new();
        let (config, _) = core
            .handle_control((RenderConfig::started(1), RenderControl::Pause))
            .unwrap();

        let (_, out) = core.handle_data((config, request(8))).unwrap();
        let response = out
            .response
            .expect("a paused core must still return the caller's frame");
        assert!(
            response.render_time.is_none(),
            "and must report that it did not render"
        );
        assert_eq!(response.frame.width, 8, "the frame comes back intact");
    }

    #[test]
    fn resume_after_pause_allows_rendering_again() {
        let core = RenderCore::<Rgba8>::new();
        let (config, _) = core
            .handle_control((RenderConfig::started(1), RenderControl::Pause))
            .unwrap();
        let (config, _) = core
            .handle_control((config, RenderControl::Resume))
            .unwrap();
        let (_, out) = core.handle_data((config, request(8))).unwrap();
        let response = out.response.expect("a draw always answers");
        assert!(
            response.render_time.is_some(),
            "resume must unblock rendering"
        );
    }

    /// What a requester is told after `count` threads were asked for.
    fn reported(count: usize) -> RenderConfig {
        let core = RenderCore::<Rgba8>::new();
        let (config, _) = core
            .handle_management((
                RenderConfig::started(1),
                RenderManagement::SetThreadCount(count),
            ))
            .unwrap();
        let (response_tx, _response_rx) = mpsc::channel();
        let (_, out) = core
            .handle_management((config, RenderManagement::GetConfig { response_tx }))
            .unwrap();
        out.report.expect("a query is answered").1
    }

    #[test]
    fn set_thread_count_is_reflected_in_config() {
        let config = reported(4);
        assert_eq!(config.num_threads, 4);
        assert!(!config.paused);
    }

    #[test]
    fn zero_thread_count_is_clamped_to_one() {
        assert_eq!(
            reported(0).num_threads,
            1,
            "a thread count of 0 would never render — clamp to at least 1"
        );
    }

    /// One core, several threads, no lock: nothing a draw needs is in `self`.
    #[test]
    fn one_core_draws_on_several_threads() {
        let core = RenderCore::<Rgba8>::new();
        std::thread::scope(|threads| {
            for size in [4, 8] {
                let core = &core;
                threads.spawn(move || {
                    let message = (RenderConfig::started(1), request(size));
                    let (_, out) = core.handle_data(message).unwrap();
                    let frame = out.response.expect("a draw always answers").frame;
                    assert_eq!(frame.data[0].r(), 255);
                });
            }
        });
    }
}

// ────────────────────────────────────────────────────────────────────────────
// RendererActor: the thin adapter — bootstrap handshake, real sends
// ────────────────────────────────────────────────────────────────────────────

/// Render actor for parallel frame rendering.
///
/// Owns the response channel and startup handshake. The actor sends the
/// responses produced by `RenderCore`, and keeps the pause state and thread
/// count between messages.
///
/// Use [`spawn_with_setup`](Self::spawn_with_setup) to create and start the actor.
pub struct RendererActor<
    P: Pixel,
    Meta = (),
    M = Vec<P>,
    Reply = Sender<RenderResponse<P, Meta, M>>,
> {
    /// Channel to send completed frames back. Set during bootstrap.
    response_tx: Reply,
    /// The configuration in force: lent to the core with each message, replaced by what it
    /// returns.
    config: RenderConfig,
    core: RenderCore<P, Meta, M>,
}

impl<P, Meta, M> ActorTypes for RendererActor<P, Meta, M>
where
    P: Pixel + Send + 'static,
    Meta: Send + 'static,
    M: RenderTarget<P> + Send + 'static,
{
    type Data = RenderRequest<P, Meta, M>;
    type Control = RenderControl;
    type Management = RenderManagement;
}

impl<P, Meta, M> RendererActor<P, Meta, M>
where
    P: Pixel + Send + 'static,
    Meta: Send + 'static,
    M: RenderTarget<P> + Send + 'static,
{
    /// Connect directly to a coordinator without waiting for a worker handshake.
    pub fn spawn_linked(
        num_threads: usize,
        response_tx: actor_scheduler::GreenSender<RenderResponse<P, Meta, M>>,
        workers: impl actor_scheduler::WorkerSpawner,
    ) -> super::RendererHandle<P, Meta, M> {
        let (handle, mut inbox) = ActorScheduler::new(64, 16);
        workers.spawn(move || {
            let mut actor = RendererActor {
                response_tx,
                config: RenderConfig::started(num_threads),
                core: RenderCore::new(),
            };
            inbox.run(&mut actor);
        });
        handle
    }

    /// Spawn the render actor with a bootstrap handshake.
    ///
    /// This is the **primary way** to create a renderer. It spawns the actor
    /// thread and returns a `SetupHandle` that you must use to register your
    /// response channel before sending any render requests.
    ///
    /// # Arguments
    ///
    /// * `num_threads` - Number of worker threads for parallel rendering.
    ///   Use 1 for single-threaded, or `std::thread::available_parallelism()`
    ///   for utilizing all CPU cores.
    ///
    /// # Returns
    ///
    /// A tuple of:
    /// - `RendererSetupHandle` - Use this to register your response channel
    /// - `JoinHandle` - The thread handle for the renderer
    ///
    /// The [module docs](self) show the whole handshake.
    #[must_use]
    pub fn spawn_with_setup(
        num_threads: usize,
    ) -> (RendererSetupHandle<P, Meta, M>, JoinHandle<()>) {
        // Create the setup channel (buffer=1, only one setup message ever)
        let (setup_tx, setup_rx) = mpsc::sync_channel::<RendererSetup<P, Meta, M>>(1);

        // Spawn the actor thread
        let join_handle = thread::spawn(move || {
            // PHASE 1: Wait for setup message (blocks until register() is called)
            let setup = setup_rx
                .recv()
                .expect("Setup handle dropped without calling register()");

            // Extract response channel from setup
            let response_tx = setup.response_tx;
            let reply_tx = setup.reply_tx;

            // PHASE 2: Create the actor scheduler
            let (handle, mut scheduler) =
                ActorScheduler::<RenderRequest<P, Meta, M>, RenderControl, RenderManagement>::new(
                    64, 16,
                );

            // Send the full handle back to the caller
            reply_tx
                .send(handle)
                .expect("Setup caller dropped reply channel");

            // PHASE 3: Create actor and run
            let mut actor = RendererActor {
                response_tx,
                config: RenderConfig::started(num_threads),
                core: RenderCore::new(),
            };

            log::info!(
                "RendererActor started with {} threads",
                actor.config.num_threads
            );

            scheduler.run(&mut actor);
        });

        // Return the setup handle
        let setup_handle = RendererSetupHandle::new(setup_tx);
        (setup_handle, join_handle)
    }
}

impl<P: Pixel + Send, Meta, M: RenderTarget<P>, Reply: PortTarget<RenderResponse<P, Meta, M>>>
    Actor<RenderRequest<P, Meta, M>, RenderControl, RenderManagement>
    for RendererActor<P, Meta, M, Reply>
{
    fn handle_data(&mut self, request: RenderRequest<P, Meta, M>) -> HandlerResult {
        let (config, mut out) = self.core.handle_data((self.config, request))?;
        self.config = config;
        match send_port(&mut out.response, &self.response_tx) {
            Flush::Done => Ok(()),
            Flush::Disconnected => {
                log::debug!("Render response receiver dropped during shutdown");
                Ok(())
            }
            Flush::Blocked => panic!("render completion exceeded window credit"),
        }
    }

    fn handle_control(&mut self, ctrl: RenderControl) -> HandlerResult {
        (self.config, _) = self.core.handle_control((self.config, ctrl))?;
        Ok(())
    }

    fn handle_management(&mut self, mgmt: RenderManagement) -> HandlerResult {
        let (config, out) = self.core.handle_management((self.config, mgmt))?;
        self.config = config;
        if let Some((requester, config)) = out.report {
            // Receiver may be dropped if requester cancelled, that's fine.
            requester.send(config).ok();
        }
        Ok(())
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        // No external work to do during handle_os, just wait for messages
        Ok(ActorStatus::Idle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::color::Rgba8;
    use crate::render::frame::Frame;
    use crate::render::scene::constant_scene_for;
    use actor_scheduler::Message;
    use std::sync::mpsc;

    const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

    #[test]
    fn render_actor_basic() {
        // Step 1: Spawn with setup handle
        let (setup_handle, actor_thread) = RendererActor::<Rgba8>::spawn_with_setup(1);

        // Step 2: Create response channel and register
        let (response_tx, response_rx) = mpsc::channel();
        let handle = setup_handle.register(response_tx);

        // Create a render request (no response_tx field anymore!)
        let frame = Frame::new(64, 64);

        let request = RenderRequest {
            scene: constant_scene_for::<Rgba8>(RED, [64, 64]),
            frame,
            meta: (),
        };

        // Send render request
        handle
            .send(Message::Data(request))
            .expect("Failed to send render request");

        // Wait for response (comes through our registered channel)
        let response = response_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("Failed to receive response");

        // Verify frame was rendered
        assert_eq!(response.frame.width, 64);
        assert_eq!(response.frame.height, 64);
        assert!(
            response.render_time.is_some_and(|d| d.as_nanos() > 0),
            "an unpaused renderer reports the time it spent"
        );

        // Shutdown
        handle
            .send(Message::Shutdown)
            .expect("Failed to send shutdown");

        actor_thread.join().expect("Actor thread panicked");
    }

    #[test]
    fn render_actor_thread_count_update() {
        // Spawn with setup
        let (setup_handle, actor_thread) = RendererActor::<Rgba8>::spawn_with_setup(2);

        // Register response channel
        let (response_tx, _response_rx) = mpsc::channel();
        let handle = setup_handle.register(response_tx);

        // Update thread count
        handle
            .send(Message::Management(RenderManagement::SetThreadCount(4)))
            .expect("Failed to send SetThreadCount");

        // Query config
        let (config_tx, config_rx) = mpsc::channel();
        handle
            .send(Message::Management(RenderManagement::GetConfig {
                response_tx: config_tx,
            }))
            .expect("Failed to send GetConfig");

        let config = config_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("Failed to receive config");

        assert_eq!(config.num_threads, 4);
        assert!(!config.paused);

        // Shutdown
        handle
            .send(Message::Shutdown)
            .expect("Failed to send shutdown");

        actor_thread.join().expect("Actor thread panicked");
    }

    #[test]
    fn render_actor_pause_resume() {
        // Spawn with setup
        let (setup_handle, actor_thread) = RendererActor::<Rgba8>::spawn_with_setup(1);

        // Register response channel
        let (response_tx, response_rx) = mpsc::channel();
        let handle = setup_handle.register(response_tx);

        // Pause rendering
        handle
            .send(Message::Control(RenderControl::Pause))
            .expect("Failed to send Pause");

        // Send a render request (should be dropped because paused)
        let frame = Frame::new(32, 32);

        let request = RenderRequest {
            scene: constant_scene_for::<Rgba8>(BLUE, [32, 32]),
            frame,
            meta: (),
        };

        handle
            .send(Message::Data(request))
            .expect("Failed to send render request");

        // The frame comes back even while paused — losing it would cost the caller its only
        // render buffer. `render_time: None` is how "not drawn into" is reported.
        let response = response_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("a paused renderer must still return the frame");
        assert!(
            response.render_time.is_none(),
            "paused means not rendered, not buffer withheld"
        );

        // Resume
        handle
            .send(Message::Control(RenderControl::Resume))
            .expect("Failed to send Resume");

        // Shutdown
        handle
            .send(Message::Shutdown)
            .expect("Failed to send shutdown");

        actor_thread.join().expect("Actor thread panicked");
    }
}
