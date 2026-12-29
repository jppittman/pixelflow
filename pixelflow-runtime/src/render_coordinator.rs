//! The render coordinator: decides when a frame can be drawn, and with what.
//!
//! This is the renderer's half of the pull protocol whose other half is
//! [`WindowKeeper`](crate::display::window_keeper::WindowKeeper). The driver owns the framebuffer
//! and lends it out; this side asks for it, binds the current kernel to the buffer it was handed,
//! and gives it back to be shown.
//!
//! It holds no actor handles and performs no sends. Every decision comes out as a [`Step`] the
//! caller delivers, which is what lets the whole protocol — including the resize and
//! render-in-flight races that are awkward to provoke through a live troupe — be tested as plain
//! function calls. It is also the precondition for the coordinator becoming its own node
//! (`docs/runtime/pixelflow-runtime-engine-mesh-migration.md` §8): a node cannot be carved out of
//! logic that is interleaved with the mediator's handles.

use crate::display::messages::{Window, WindowMeta};
use crate::geometry::PhysicalSize;
use crate::platform::{PlatformMemory, PlatformPixel};
use actor_scheduler::mealy::Credit;
use pixelflow_graphics::render::renderer::{RenderRequest, RenderResponse};
use std::time::Duration;

/// A scene as it travels between the app and the renderer.
use pixelflow_graphics::render::scene::Scene;

/// What the coordinator wants delivered, having decided everything it can on its own.
///
/// Returned by every input method rather than accumulated, because at most one of these is ever
/// outstanding: a coordinator holding the buffer renders, and one without it asks. There is no
/// state in which it wants both.
#[must_use = "a Step is a decision that only takes effect when the caller delivers it"]
pub enum Step {
    /// Nothing to do — no kernel to draw, or a render already in flight.
    Idle,
    /// Ask the driver for the buffer (Management lane; carries nothing).
    RequestWindow,
    /// Send this to the renderer. Carries the buffer, so losing it strands the display.
    Render(RenderRequest<PlatformPixel, WindowMeta, PlatformMemory>),
}

/// The outcome of a completed render.
pub struct Completed {
    /// The drawn buffer and how long it took, to be handed to the driver to show.
    ///
    /// `None` when the renderer was paused and returned the buffer undrawn — presenting it
    /// would blit stale pixels, so it is retained in the coordinator instead. Pairing the two
    /// keeps "was it drawn?" a single question: the buffer and its render time are either both
    /// here or neither is.
    pub present: Option<(Window, Duration)>,
    /// What to do once `present` has been delivered.
    pub next: Step,
}

/// Decides when to render and what to render into.
///
/// Two resources have to be in hand at once: a kernel to draw and a buffer to draw into. Every
/// path that acquires either ends at [`advance`](Self::advance), so "can we render yet?" is asked
/// in one place rather than open-coded at each arrival.
pub struct RenderCoordinator {
    /// The window buffer, while it is on loan from the driver.
    ///
    /// Borrowed, not owned: it arrives in answer to a request and goes back with `Present`.
    /// Holding it is the whole of "a render can start" — there is no separate flag, and no
    /// generation kept alongside it, because the buffer carries its own.
    window: Option<Window>,
    /// A window request has been emitted and not yet answered.
    ///
    /// Paired with the driver's own latch: it holds an unanswered request until a buffer frees,
    /// so asking twice cannot make an answer come sooner — it only leaves a request alive past
    /// the grant that satisfied it, and the next buffer to appear gets handed over unasked.
    ///
    /// Ownership bounds how many *buffers* exist and says nothing about how many *requests* do,
    /// which is why this flag is not redundant with holding the buffer.
    awaiting_grant: bool,
    /// The one-outstanding-render bound on the coordinator → renderer edge.
    render_credit: Credit,
    /// Latest kernel from the app — keep-latest, so a newer one replaces any frame that has not
    /// started rendering.
    ///
    /// Not deletable in favour of a droppable port: a full ring discards the *newest* message,
    /// while keep-latest needs the *oldest* gone. If the app's last state change were the dropped
    /// one, a stale surface would sit on screen indefinitely.
    pending_scene: Option<(Option<crate::display::messages::Generation>, Scene)>,
}

impl Default for RenderCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderCoordinator {
    /// A coordinator holding neither half of a render.
    #[must_use]
    pub fn new() -> Self {
        Self {
            window: None,
            awaiting_grant: false,
            render_credit: Credit::new(1),
            pending_scene: None,
        }
    }

    /// Whether the buffer is currently in hand.
    ///
    /// Read-only on purpose: the buffer leaves only inside a [`Step::Render`], so there is no
    /// accessor that hands it out. "Who has the buffer?" means "who is drawing?", and this is how
    /// the other side of that equivalence is checked without being able to break it.
    #[must_use]
    pub fn holds_buffer(&self) -> bool {
        self.window.is_some()
    }

    /// A held loan from a retired pool cannot serve the new drawable.
    pub fn resized(&mut self, extent: PhysicalSize) -> Step {
        log::debug!("Retiring held frame on resize to {extent:?}");
        self.window = None;
        if matches!(self.pending_scene, Some((Some(_), _))) {
            self.pending_scene = None;
        }
        self.advance()
    }

    /// The app produced a new kernel. Keep-latest: it replaces any frame not yet started.
    pub fn submit(&mut self, scene: Scene) -> Step {
        self.submit_for(None, scene)
    }

    pub(crate) fn submit_for(
        &mut self,
        generation: Option<crate::display::messages::Generation>,
        scene: Scene,
    ) -> Step {
        self.pending_scene = Some((generation, scene));
        self.advance()
    }

    /// The driver answered a request with the buffer.
    pub fn granted(&mut self, window: Window) -> Step {
        self.awaiting_grant = false;
        self.hold(window);
        self.advance()
    }

    /// The renderer finished with the buffer.
    ///
    /// `render_time` is `None` when the renderer was paused and handed the buffer back
    /// undrawn; the buffer's return is unconditional, its having been drawn into is not.
    pub fn completed(
        &mut self,
        response: RenderResponse<PlatformPixel, WindowMeta, PlatformMemory>,
    ) -> Completed {
        // The render is over, so the edge's one credit is free again.
        self.render_credit.release();

        let window = Window::rejoin(response.frame, response.meta);
        match response.render_time {
            Some(render_time) => Completed {
                present: Some((window, render_time)),
                // The buffer has just left, so this asks for it back.
                next: self.advance(),
            },
            None => {
                self.hold(window);
                Completed {
                    present: None,
                    next: self.advance(),
                }
            }
        }
    }

    /// A [`Step::RequestWindow`] reached the driver. Latch it so we do not ask twice.
    ///
    /// Deliberately separate from emitting the step: a request that was never delivered must not
    /// set the latch, or the retry that would have fixed it never happens.
    pub fn request_sent(&mut self) {
        self.awaiting_grant = true;
    }

    /// A [`Step::Render`] could not be delivered, and the buffer it carried is gone with it.
    ///
    /// Gives the credit back so the edge is not permanently blocked by a render that never
    /// started. It cannot give the buffer back: `send` takes the message by value and
    /// `SendError` carries nothing, so a failed render send destroys the framebuffer and the
    /// display cannot recover. See the note in `EngineHandler`'s caller.
    pub fn render_send_failed(&mut self) {
        self.render_credit.release();
    }

    /// Take the buffer into hand.
    ///
    /// An `assert!`, not a `debug_assert!`, because the release-build alternative is worse than a
    /// crash: the buffer being overwritten is the driver's only current one, and losing it leaves
    /// a display that never draws again and cannot recover without being killed.
    fn hold(&mut self, window: Window) {
        assert!(
            self.window.is_none(),
            "a second buffer (generation {}) arrived while one was already in hand",
            window.generation
        );
        self.window = Some(window);
    }

    /// Render if both halves are in hand, and otherwise go and get the missing one.
    ///
    /// Every path that acquires either half ends here, so "can we render yet?" is asked in one
    /// place rather than open-coded at each arrival. Nothing is consumed unless a render actually
    /// starts, which is what lets the next arrival pick up whatever this call put back.
    ///
    /// Public because re-driving is an input in its own right: a vsync tick has nothing new to
    /// offer but is what retries a request lost in transit, and a window appearing or resizing is
    /// the first moment a buffer can exist to draw into. Idempotent, so calling it on a hunch
    /// costs nothing.
    pub fn advance(&mut self) -> Step {
        if self.pending_scene.is_none() {
            // Nothing to draw. Deliberately does *not* ask for the buffer: holding it idle would
            // block nothing today, but it makes "who has the buffer?" stop meaning "who is
            // drawing?", and that equivalence is what bounds the loop.
            return Step::Idle;
        }
        let Some(window) = self.window.take() else {
            // Only ask for a buffer we could actually draw into *now*. Asking while a render is
            // in flight looks harmless — the answer is normally "nothing free" — but a resize
            // allocates a replacement, which would answer the outstanding ask and leave a second
            // buffer in hand while the first is still out. The completion then arrives with
            // nowhere to put its buffer, and a *paused* completion overwrites the replacement,
            // stranding the driver's only current buffer and freezing the display.
            //
            // The credit already knows: it is the one-outstanding-render bound.
            if self.render_credit.outstanding() == 0 && !self.awaiting_grant {
                return Step::RequestWindow;
            }
            return Step::Idle;
        };

        if let Some((Some(generation), _)) = &self.pending_scene {
            if window.generation < *generation {
                // A paused renderer can return a loan from a retired pool.
                return self.advance();
            }
            if window.generation > *generation {
                log::debug!("Retiring scene for generation {generation}");
                self.pending_scene = None;
                self.hold(window);
                return Step::Idle;
            }
        }

        // The app and driver race during resize. Keep the loan for the next
        // scene, or until the driver reports that its pool was replaced.
        #[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: resize guard
        if let Some((_, Scene::Metal(scene))) = &self.pending_scene {
            let size = [window.frame.width, window.frame.height];
            if scene.extent().map(|n| n as usize) != size {
                log::warn!(
                    "Discarding Metal scene {:?} incompatible with frame {size:?}",
                    scene.extent()
                );
                self.pending_scene = None;
                self.hold(window);
                return Step::Idle;
            }
        }

        // Take the edge's single credit *before* taking the window apart — a refusal has to hand
        // both halves back intact.
        //
        // A refusal is ordinary backpressure, not an error: vsync keeps asking for frames at
        // 60Hz while a render is in flight, so a frame arriving mid-render is the common case.
        // Dropping the pair would be the expensive kind of mistake — the window in hand during an
        // in-flight render is the live buffer, so losing it strands the display at whatever the
        // in-flight render happens to produce.
        if !self.render_credit.try_consume() {
            self.window = Some(window);
            return Step::Idle;
        }

        let (_, scene) = self
            .pending_scene
            .take()
            .expect("pending_scene checked Some above");
        Step::Render(bind(scene, window))
    }
}

/// Pair a scene with the buffer it will be drawn into.
///
/// A scene is device-pixel space by construction: its kernels were compiled
/// against a frame's own lattice, so an author working in points said so in
/// the language — `Kernel::at` precomposition on the channel kernels — before
/// compiling. There is nothing to contramap here, and wrapping the scene would
/// mean recompiling its program every frame. (The HiDPI wrapper this function
/// used to apply belonged to the per-batch `Scene::Surface` lane, which S4a
/// deleted; `surface_scene_hidpi_warp.rs` went with it.)
fn bind(scene: Scene, window: Window) -> RenderRequest<PlatformPixel, WindowMeta, PlatformMemory> {
    let (frame, meta) = window.tear();
    assert!(
        frame.width > 0 && frame.height > 0,
        "cannot render into an empty frame ({}x{})",
        frame.width,
        frame.height
    );
    RenderRequest { scene, frame, meta }
}

#[cfg(test)]
mod tests {
    //! The coordinator, driven directly.
    //!
    //! No troupe, no threads, no display: the whole protocol is plain function calls, which is
    //! the point of the core holding no handles. Buffers come from a real
    //! [`WindowKeeper`] rather than being hand-built, so the two halves of the pull protocol are
    //! exercised against each other rather than against a fixture's idea of the other side.

    use super::*;
    use crate::api::public::WindowId;
    use crate::display::messages::Surface;
    use crate::display::window_keeper::{WindowKeeper, frame_at};

    /// Frames per window, as both platforms choose today: what these tests pin must hold with
    /// a spare frame in the pool, the way production runs.
    const FRAMES: usize = 2;
    use pixelflow_core::Kernel;
    use pixelflow_graphics::render::Frame;
    use pixelflow_graphics::render::renderer::RenderResponse;
    use pixelflow_graphics::render::scene::compile_platform_packed;

    /// The lattice the fixture scenes are compiled for, and the size of every
    /// window the 1:1 tests grant.
    const FIXTURE_FRAME: [u32; 2] = [100, 100];

    fn scene() -> Scene {
        crate::testing::black_scene(FIXTURE_FRAME)
    }

    /// A scene whose pixels depend on where they are sampled, so a coordinate
    /// transform applied on the way to the renderer would show up in them.
    fn ramp_scene(frame: [u32; 2]) -> Scene {
        let k = Kernel::constant;
        let axis = |v: Kernel, extent: u32| v.mul(&k(1.0 / extent as f32));
        let channels = [
            axis(Kernel::x(), frame[0]),
            axis(Kernel::y(), frame[1]),
            k(0.0),
            k(1.0),
        ];
        let color = pixelflow_graphics::scene3d::Rgba::from(channels);
        Scene::Packed(compile_platform_packed(&color, frame).frame())
    }

    /// A keeper holding one buffer at the given logical size, sampled 1:1.
    fn keeper_at(logical: (u32, u32), frame: (u32, u32), scale: f64) -> WindowKeeper {
        let mut keeper = WindowKeeper::new(FRAMES);
        let surface = Surface {
            id: WindowId(1),
            logical: crate::geometry::LogicalSize::new(logical.0, logical.1),
            physical: crate::geometry::PhysicalSize::new(frame.0, frame.1),
            scale,
        };
        keeper.surface_changed(surface, frame_at);
        keeper
    }

    /// Take the buffer out of a keeper, as a grant would.
    fn grant_from(keeper: &mut WindowKeeper) -> Window {
        keeper.request();
        keeper.pending_grant().expect("a buffer is at rest")
    }

    fn one_to_one_window() -> Window {
        grant_from(&mut keeper_at((100, 100), (100, 100), 1.0))
    }

    /// A render that finished normally, handing the buffer back drawn.
    fn drawn(
        request: RenderRequest<PlatformPixel, WindowMeta, PlatformMemory>,
    ) -> RenderResponse<PlatformPixel, WindowMeta, PlatformMemory> {
        RenderResponse {
            frame: request.frame,
            render_time: Some(Duration::from_millis(1)),
            meta: request.meta,
        }
    }

    /// A render the renderer skipped because it was paused.
    fn skipped(
        request: RenderRequest<PlatformPixel, WindowMeta, PlatformMemory>,
    ) -> RenderResponse<PlatformPixel, WindowMeta, PlatformMemory> {
        RenderResponse {
            frame: request.frame,
            render_time: None,
            meta: request.meta,
        }
    }

    #[test]
    fn same_size_replacement_never_renders_a_late_scene() {
        let mut coord = RenderCoordinator::new();
        let mut window = one_to_one_window();
        let old = window.generation;
        window.generation = old.next();
        assert_requests_window(coord.submit_for(Some(old), scene()));
        coord.request_sent();
        assert_idle(coord.resized(PhysicalSize::new(100, 100)));
        assert_idle(coord.submit_for(Some(old), scene()));
        assert_idle(coord.granted(window));
        assert!(coord.holds_buffer());
        let _request = expect_render(coord.submit_for(Some(old.next()), scene()));
    }

    fn expect_render(step: Step) -> RenderRequest<PlatformPixel, WindowMeta, PlatformMemory> {
        match step {
            Step::Render(request) => request,
            Step::RequestWindow => panic!("expected a render, got a window request"),
            Step::Idle => panic!("expected a render, got idle"),
        }
    }

    fn assert_idle(step: Step) {
        assert!(
            matches!(step, Step::Idle),
            "expected idle, got a step the caller would have delivered"
        );
    }

    fn assert_requests_window(step: Step) {
        assert!(
            matches!(step, Step::RequestWindow),
            "expected a window request"
        );
    }

    /// Holding the buffer has to keep meaning "drawing into it", so an idle coordinator does not
    /// hoard it.
    #[test]
    fn nothing_to_draw_does_not_ask_for_the_buffer() {
        let mut coord = RenderCoordinator::new();
        assert_idle(coord.advance());
        assert!(!coord.holds_buffer());
    }

    #[test]
    fn a_scene_with_no_buffer_asks_for_one() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
    }

    /// The driver latches an unanswered request, so asking again cannot make the answer come
    /// sooner — it only outlives the grant that satisfied it, and the next buffer to appear is
    /// handed over unasked.
    #[test]
    fn an_unanswered_request_is_not_repeated() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
        coord.request_sent();

        assert_idle(coord.advance());
        assert_idle(coord.submit(scene()));
    }

    /// A request that never reached the driver must be retried, or the display stops forever on
    /// one dropped message.
    #[test]
    fn an_undelivered_request_is_retried_on_the_next_tick() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
        // No `request_sent()` — the send failed.
        assert_requests_window(coord.advance());
    }

    #[test]
    fn a_granted_buffer_and_a_scene_render() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
        coord.request_sent();

        let request = expect_render(coord.granted(one_to_one_window()));
        assert_eq!((request.frame.width, request.frame.height), (100, 100));
        assert!(
            !coord.holds_buffer(),
            "the buffer left with the render request"
        );
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    mod metal_tests {
        use super::*;
        #[test]
        fn metal_resize_keeps_the_loan_until_a_matching_scene_or_pool_replacement() {
            use pixelflow_graphics::render::scene::{SceneLattice, SceneProgram};
            let color = pixelflow_graphics::scene3d::Rgba::from([
                Kernel::x(),
                Kernel::y(),
                Kernel::constant(0.),
                Kernel::constant(1.),
            ]);
            let mut small = pixelflow_core::Lattice::new([50, 50])
                .on(pixelflow_core::Metal)
                .compile_scene(&color, [])
                .expect("compile test scene");
            let mut coord = RenderCoordinator::new();
            assert_requests_window(coord.submit(small.bind([])));
            coord.request_sent();
            assert_idle(coord.granted(one_to_one_window()));
            assert!(coord.holds_buffer());
            assert_idle(coord.resized(PhysicalSize::new(50, 50)));
            assert!(!coord.holds_buffer());
            assert_requests_window(coord.submit(small.bind([])));
            coord.request_sent();
            assert_idle(coord.granted(one_to_one_window()));
            let _request = expect_render(coord.submit(scene()));
        }
    }

    /// The one-outstanding-render bound. A second scene arriving mid-render must not start
    /// another one — there is only one buffer, and it is out.
    #[test]
    fn a_second_scene_mid_render_does_not_start_a_second_render() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
        coord.request_sent();
        let _in_flight = expect_render(coord.granted(one_to_one_window()));

        assert_idle(coord.submit(scene()));
        assert_idle(coord.advance());
    }

    /// The steady state: draw, hand the buffer straight back, ask for it again.
    #[test]
    fn a_completed_render_presents_and_asks_again() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
        coord.request_sent();
        let request = expect_render(coord.granted(one_to_one_window()));

        // Something to draw next frame, so the coordinator has a reason to want it back. The
        // render is still in flight, so this starts nothing on its own.
        assert_idle(coord.submit(scene()));
        let Completed { present, next } = coord.completed(drawn(request));

        assert!(present.is_some(), "a drawn buffer goes to the driver");
        assert_requests_window(next);
        assert!(
            !coord.holds_buffer(),
            "the buffer went out with the present"
        );
    }

    /// A paused renderer hands the buffer back undrawn. Presenting it would blit stale pixels,
    /// so it is kept — and it is still in hand for the next render.
    #[test]
    fn a_skipped_render_retains_the_buffer_unpresented() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
        coord.request_sent();
        let request = expect_render(coord.granted(one_to_one_window()));

        let Completed { present, next } = coord.completed(skipped(request));
        assert!(present.is_none(), "an undrawn buffer must not be blitted");
        assert_idle(next);
        assert!(coord.holds_buffer(), "the buffer stays here");
    }

    /// The credit is the render bound, so a render that never started must give it back —
    /// otherwise the edge is blocked forever by a request that was never sent.
    #[test]
    fn a_failed_render_send_frees_the_edge() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
        coord.request_sent();
        let _lost = expect_render(coord.granted(one_to_one_window()));

        coord.render_send_failed();

        // The buffer went with the lost request, so the coordinator has nothing in hand and asks
        // again rather than sitting on a consumed credit.
        assert_requests_window(coord.submit(scene()));
    }

    /// The HiDPI case the design doc calls out as uncovered: the frame is the device lattice
    /// and may be denser than the surface's logical size.
    ///
    /// A packed scene answers it by construction rather than at bind time — its kernels were
    /// compiled against the frame's own lattice, so an author working in points precomposed the
    /// points-per-pixel embedding with `Kernel::at` before compiling — which means the
    /// coordinator must hand it through UNTOUCHED at every scale. Rendering the scene as bound
    /// and as submitted and demanding identical pixels is what catches a transform sneaking back
    /// in: a wrap would resample the ramp and every pixel would move.
    #[test]
    fn a_packed_scene_reaches_the_rasterizer_in_the_frames_own_space() {
        for (logical, frame_px, scale) in
            [((100, 100), (100, 100), 1.0), ((100, 100), (200, 200), 2.0)]
        {
            let mut coord = RenderCoordinator::new();
            let submitted = ramp_scene([frame_px.0, frame_px.1]);
            assert_requests_window(coord.submit(submitted.clone()));
            coord.request_sent();
            let request =
                expect_render(coord.granted(grant_from(&mut keeper_at(logical, frame_px, scale))));
            assert_eq!(
                (request.frame.width as u32, request.frame.height as u32),
                frame_px
            );

            let mut bound = Frame::<PlatformPixel>::new(frame_px.0, frame_px.1);
            request.scene.render(&mut bound, 1);
            let mut authored = Frame::<PlatformPixel>::new(frame_px.0, frame_px.1);
            submitted.render(&mut authored, 1);
            assert_eq!(
                bound.data, authored.data,
                "a packed scene is device-pixel space; binding it to a {scale}x frame must not \
                 transform it"
            );
        }
    }

    /// The metadata rides with the request and comes back untouched, which is what deleted the
    /// torn-`Window` stash (§7.1). If it did not survive the round trip the buffer could not be
    /// rejoined into a window at all.
    #[test]
    fn window_metadata_survives_the_round_trip() {
        let mut coord = RenderCoordinator::new();
        assert_requests_window(coord.submit(scene()));
        coord.request_sent();
        let request = expect_render(coord.granted(one_to_one_window()));
        let sent = request.meta;

        let Completed { present, .. } = coord.completed(drawn(request));
        let (window, _) = present.expect("a drawn buffer comes back to be presented");

        assert_eq!(window.logical, sent.logical);
        assert_eq!(window.generation, sent.generation);
    }

    /// With a 2-frame `WindowKeeper`, completing frame N emits `present` and immediately
    /// requests the next buffer; the keeper grants the second buffer while frame N is still
    /// in-flight in presentation, allowing frame N+1 to start rendering immediately without
    /// violating the single-render-in-flight credit bound.
    #[test]
    fn frame_n_plus_1_starts_rendering_while_frame_n_is_still_presenting() {
        let mut keeper = keeper_at((100, 100), (100, 100), 1.0);
        let mut coord = RenderCoordinator::new();

        // Frame 1: request, grant buffer A, start rendering.
        assert_requests_window(coord.submit(scene()));
        coord.request_sent();
        let buf_a = grant_from(&mut keeper);
        let buf_a_ptr = buf_a.frame.data.as_ptr();
        let render_1 = expect_render(coord.granted(buf_a));

        // Frame 2 arrives mid-render: single-render-in-flight bound keeps it queued.
        assert_idle(coord.submit(scene()));

        // Frame 1 completes: coordinator emits present(buf_a) and immediately asks for a buffer.
        let Completed { present, next } = coord.completed(drawn(render_1));
        let (presenting_a, _) = present.expect("frame 1 must be presented");
        assert_requests_window(next);
        coord.request_sent();

        // Driver accepts frame 1 for presentation, before `keeper.rest` returns it.
        let crate::display::window_keeper::Presented::Blit(in_flight_a) =
            keeper.presented(presenting_a)
        else {
            panic!("frame 1 is current");
        };

        // Keeper grants buffer B immediately while buffer A is still blitting.
        let buf_b = grant_from(&mut keeper);
        let buf_b_ptr = buf_b.frame.data.as_ptr();
        assert_ne!(
            buf_a_ptr, buf_b_ptr,
            "frame N+1 must render into the second distinct buffer"
        );

        // Coordinator immediately starts rendering frame 2 on buffer B while frame 1 is still presenting.
        let render_2 = expect_render(coord.granted(buf_b));
        assert_eq!(render_2.frame.data.as_ptr(), buf_b_ptr);

        // Single-render-in-flight bound still holds: a third scene cannot start a concurrent render.
        assert_idle(coord.submit(scene()));

        // Now frame 1 finishes presenting and recycles into the keeper.
        keeper.rest(in_flight_a);
    }
}
