use super::actor::{Dispatch, Errand, Errands, Helper, Renderer, Rendering, Return, seats};
use super::pass::Claim;
use super::*;
use crate::colors::Rgba;
use crate::render::Pixel;
use crate::render::cell_grid::{
    CELL_STRIDE, CellAtlas, CellGridLayout, CellGridMetrics, CellGridShape, CellGridSource,
    GridCell, GridView,
};
use crate::render::color::Rgba8;
use crate::render::frame::Frame;
use crate::render::packed::PackedFrame;
use crate::render::scene::{Scene, compile_packed_for, constant_scene_for};
use actor_scheduler::mealy::{PortTarget, Step};
use actor_scheduler::spsc::spsc_channel;
use actor_scheduler::{Handler, Message, Run, RunQueue, Seat, TrySendError, WorkerSpawner};
use actor_scheduler::{
    Waker,
    mealy::{Inbox, Transducer},
    spsc::TryRecvError,
};
use pixelflow::Parameter;
use pixelflow_core::TileTable;
use pixelflow_core::{Kernel, Uniform};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;
use std::time::Instant;

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
/// Longer than any frame here takes on a loaded machine.
const PATIENCE: Duration = Duration::from_secs(20);

struct Workers;

impl WorkerSpawner for Workers {
    fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        drop(std::thread::spawn(worker));
    }
}

fn queue(workers: usize) -> RunQueue {
    RunQueue::new(workers, Workers)
}

fn red(size: u32) -> RenderRequest<Rgba8> {
    tagged(size, ())
}

fn tagged<Meta>(size: u32, meta: Meta) -> RenderRequest<Rgba8, Meta> {
    RenderRequest {
        scene: constant_scene_for::<Rgba8>(RED, [size, size]),
        frame: Frame::new(size, size),
        meta,
    }
}

/// Every pixel's value names where it was sampled, so a band in the wrong place shows.
fn ramp([w, h]: [u32; 2]) -> Scene<Rgba8> {
    let ramp = |scale: f32| {
        Kernel::x()
            .add(&Kernel::y().mul(&Kernel::constant(scale)))
            .mul(&Kernel::constant(1.0 / 1024.0))
    };
    let color = Rgba::from(&[ramp(1.0), ramp(3.0), ramp(7.0), Kernel::constant(1.0)]);
    Scene::from(compile_packed_for::<Rgba8>(&color, [w, h]).frame())
}

/// A renderer and the thread that waits for it.
pub(crate) struct Studio<P: Pixel, M = Vec<P>> {
    renderer: RendererHandle<P, (), M>,
    frames: Receiver<RenderResponse<P, (), M>>,
    _seat: Seat,
}

impl<P: Pixel, M: DerefMut<Target = [P]> + Send + 'static> Studio<P, M> {
    pub(crate) fn new(threads: usize) -> Self {
        let (reply, frames) = mpsc::channel();
        let (renderer, _seat) = start(RunQueue::shared(), threads, reply);
        Self {
            renderer,
            frames,
            _seat,
        }
    }

    pub(crate) fn draw(&self, scene: Scene<P>, frame: Frame<P, M>) -> Frame<P, M> {
        let request = RenderRequest {
            scene,
            frame,
            meta: (),
        };
        let sent = self.renderer.send(Message::Data(request));
        sent.expect("a renderer");
        let response = self.frames.recv_timeout(PATIENCE);
        response.expect("a frame").frame
    }
}

/// `frame` with `scene` in it, drawn by a renderer of its own with this many threads.
pub(crate) fn drawn_by<P, M>(threads: usize, scene: &Scene<P>, frame: Frame<P, M>) -> Frame<P, M>
where
    P: Pixel,
    M: DerefMut<Target = [P]> + Send + 'static,
{
    Studio::new(threads).draw(scene.clone(), frame)
}

/// Every mailbox of a renderer is gone: the last one to leave holds the reply channel.
fn assert_gone<T>(frames: &Receiver<T>) {
    match frames.recv_timeout(PATIENCE) {
        Err(RecvTimeoutError::Disconnected) => {}
        Err(RecvTimeoutError::Timeout) => panic!("a mailbox outlived its renderer"),
        Ok(_) => panic!("a frame nobody expected"),
    }
}

fn ask(renderer: &RendererHandle<Rgba8>) -> RenderConfig {
    let (response_tx, config) = mpsc::channel();
    renderer
        .send(Message::Management(RenderManagement::GetConfig {
            response_tx,
        }))
        .expect("a renderer");
    config.recv_timeout(PATIENCE).expect("an answer")
}

// ── the handler, without a queue ────────────────────────────────────────────

type Meta = ();

/// Wakers of mailboxes that nobody started.
fn wakers(helpers: usize) -> Arc<[Waker]> {
    let queue = queue(1);
    (0..helpers).map(|_| queue.place().waker()).collect()
}

fn renderer(helpers: usize) -> Renderer<Rgba8, Meta, Vec<Rgba8>> {
    Renderer {
        helpers: wakers(helpers),
        _frame: PhantomData,
    }
}

fn rendering(num_threads: usize) -> Rendering<Rgba8, Meta, Vec<Rgba8>> {
    Rendering {
        config: RenderConfig {
            num_threads,
            paused: false,
        },
        view: GridView::default(),
        spares: spsc_channel(1).1,
    }
}

/// What a renderer with as many threads as helpers does with a request.
fn dispatch(helpers: usize, request: RenderRequest<Rgba8>) -> Dispatch<Rgba8, Meta, Vec<Rgba8>> {
    let (_, out) = renderer(helpers)
        .handle_data((rendering(helpers), request))
        .expect("a draw is never refused");
    out
}

fn tickets(threads: usize, helpers: usize, request: RenderRequest<Rgba8>) -> usize {
    let (_, out): (_, Dispatch<_, _, _>) = renderer(helpers)
        .handle_data((rendering(threads), request))
        .expect("a draw is never refused");
    assert!(out.pass.is_some());
    out.tickets
}

#[test]
fn a_pass_gets_a_ticket_per_thread_helper_or_band_whichever_is_fewest() {
    let many = 512;
    assert_eq!(tickets(3, 8, red(many)), 3);
    assert_eq!(tickets(usize::MAX, 4, red(many)), 4);
    assert_eq!(tickets(8, 8, red(1)), 1);
    let mut empty = red(8);
    empty.frame = Frame::new(8, 0);
    assert_eq!(tickets(8, 8, empty), 1, "an empty frame has to come home");
}

#[test]
fn helpers_beyond_the_cores_are_not_seated() {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    assert_eq!((seats(1), seats(usize::MAX)), (1, cores));
    // Nor does `start` try to: it could not hold this many.
    let scene = constant_scene_for::<Rgba8>(RED, [8, 8]);
    let frame = drawn_by(usize::MAX, &scene, Frame::<Rgba8>::new(8, 8));
    assert!(frame.data.iter().all(|p| p.r() == 255));
}

#[test]
fn a_paused_renderer_answers_at_once_and_keeps_its_state() {
    let renderer = renderer(2);
    let (state, _) = renderer
        .handle_control((rendering(2), RenderControl::Pause))
        .expect("pausing works");
    let (state, out) = renderer
        .handle_data((state, red(8)))
        .expect("a draw is never refused");
    assert!(state.config.paused && out.pass.is_none());
    let Some(Return::Frame(response)) = out.undrawn else {
        panic!("the frame does not come back");
    };
    assert!(response.render_time.is_none());
}

/// One handler, several threads, no lock: nothing a draw needs is in `self`.
#[test]
fn one_handler_starts_passes_on_several_threads() {
    let renderer = renderer(2);
    std::thread::scope(|threads| {
        for size in [4, 8] {
            let renderer = &renderer;
            threads.spawn(move || {
                let (_, out) = renderer
                    .handle_data((rendering(1), red(size)))
                    .expect("a draw is never refused");
                assert_eq!(out.tickets, 1);
            });
        }
    });
}

// ── requests and answers ────────────────────────────────────────────────────

#[test]
fn a_frame_comes_back_drawn_with_its_time_and_its_meta() {
    #[derive(Debug, PartialEq)]
    struct WindowMeta {
        id: u64,
        scale: f64,
    }
    let queue = queue(2);
    let (reply, frames) = mpsc::channel();
    let (renderer, _seat) = start(&queue, 2, reply);
    let meta = WindowMeta { id: 42, scale: 2.0 };
    renderer
        .send(Message::Data(tagged(64, meta)))
        .expect("a renderer");
    let response = frames.recv_timeout(PATIENCE).expect("a frame");
    assert_eq!((response.frame.width, response.frame.height), (64, 64));
    assert!(response.frame.data.iter().all(|p| p.r() == 255));
    assert!(response.render_time.is_some_and(|d| d.as_nanos() > 0));
    assert_eq!(response.meta, WindowMeta { id: 42, scale: 2.0 });
}

/// The renderer does not care where a frame's memory came from: a frame in memory that is not
/// a `Vec`, at a pitch wider than its rows, comes back drawn and still in that memory.
#[test]
fn a_frame_is_drawn_in_whatever_memory_it_was_lent_in() {
    let memory: Box<[Rgba8]> = vec![Rgba8::default(); 12 * 8].into_boxed_slice();
    let address = memory.as_ptr();
    let scene = constant_scene_for::<Rgba8>(RED, [8, 8]);
    let frame = drawn_by(1, &scene, Frame::from_memory(memory, 8, 8, 12));
    assert_eq!(frame.data.as_ptr(), address);
    assert_eq!((frame.data[0].r(), frame.data[7 * 12 + 7].r()), (255, 255));
}

/// Memory that holds its pixels inside itself, so they move when the frame does.
struct Inline([Rgba8; 64]);

impl Deref for Inline {
    type Target = [Rgba8];
    fn deref(&self) -> &[Rgba8] {
        &self.0
    }
}
impl DerefMut for Inline {
    fn deref_mut(&mut self) -> &mut [Rgba8] {
        &mut self.0
    }
}

#[test]
fn a_frame_whose_pixels_move_with_it_is_drawn_where_it_rests() {
    let memory = Inline([Rgba8::default(); 64]);
    let scene = constant_scene_for::<Rgba8>(RED, [8, 8]);
    let frame = drawn_by(2, &scene, Frame::from_memory(memory, 8, 8, 8));
    assert!(frame.data.iter().all(|p| p.r() == 255));
}

#[test]
fn a_paused_renderer_returns_the_frame_undrawn_and_resumes() {
    let queue = queue(1);
    let (reply, frames) = mpsc::channel();
    let (renderer, _seat) = start(&queue, 1, reply);
    renderer
        .send(Message::Control(RenderControl::Pause))
        .expect("a renderer");
    assert!(ask(&renderer).paused);
    renderer.send(Message::Data(red(32))).expect("a renderer");
    let response = frames.recv_timeout(PATIENCE).expect("the frame, undrawn");
    assert!(response.render_time.is_none());
    assert_eq!(response.frame.width, 32);
    assert!(response.frame.data.iter().all(|p| p.r() == 0));

    renderer
        .send(Message::Control(RenderControl::Resume))
        .expect("a renderer");
    assert!(!ask(&renderer).paused);
    renderer
        .send(Message::Data(RenderRequest {
            scene: constant_scene_for::<Rgba8>(RED, [32, 32]),
            frame: response.frame,
            meta: (),
        }))
        .expect("a renderer");
    let response = frames.recv_timeout(PATIENCE).expect("the frame, drawn");
    assert!(response.render_time.is_some());
    assert!(response.frame.data.iter().all(|p| p.r() == 255));
}

#[test]
fn the_configuration_reports_the_thread_count_asked_for() {
    let queue = queue(1);
    let (reply, frames) = mpsc::channel();
    let (renderer, _seat) = start(&queue, 2, reply);
    let config = ask(&renderer);
    assert_eq!((config.num_threads, config.paused), (2, false));
    // No threads would never draw anything.
    for (asked, reported) in [(4, 4), (0, 1)] {
        renderer
            .send(Message::Management(RenderManagement::SetThreadCount(asked)))
            .expect("a renderer");
        assert_eq!(ask(&renderer).num_threads, reported);
    }
    renderer.send(Message::Data(red(64))).expect("a renderer");
    assert!(frames.recv_timeout(PATIENCE).is_ok());
}

#[test]
fn a_frame_without_rows_or_columns_comes_back() {
    let queue = queue(1);
    let (reply, frames) = mpsc::channel();
    let (renderer, _seat) = start(&queue, 4, reply);
    for [w, h] in [[0, 0], [8, 0], [0, 8]] {
        renderer
            .send(Message::Data(RenderRequest {
                scene: constant_scene_for::<Rgba8>(RED, [8, 8]),
                frame: Frame::<Rgba8>::new(w, h),
                meta: (),
            }))
            .expect("a renderer");
        let response = frames.recv_timeout(PATIENCE).expect("an empty frame");
        assert_eq!(response.frame.data.len(), 0);
        assert!(response.render_time.is_some());
    }
}

// ── sharing the queue ───────────────────────────────────────────────────────

/// Always has another turn's work, and counts how many it got.
struct Ticker(Arc<AtomicUsize>);

impl Run for Ticker {
    fn poll(&mut self) -> Step {
        self.0.fetch_add(1, Ordering::Relaxed);
        Step::Ran
    }
}

#[test]
fn a_busy_mailbox_gets_turns_between_the_bands_of_a_frame() {
    let queue = queue(1);
    let turns = Arc::new(AtomicUsize::new(0));
    let (reply, frames) = mpsc::channel();
    let (renderer, _seat) = start(&queue, 1, Counted(reply, turns.clone()));
    let scene = ramp([64, 1024]);
    let bands = scene
        .clone()
        .prepare(&mut GridView::default())
        .bands(crate::render::scene::plane_of(&Frame::<Rgba8>::new(
            64, 1024,
        )))
        .count();
    assert!(bands >= 8, "{bands} bands do not show interleaving");
    let _ticker = queue.place().start(Ticker(turns.clone()));
    let before = turns.load(Ordering::Relaxed);
    renderer
        .send(Message::Data(RenderRequest {
            scene: scene.clone(),
            frame: Frame::<Rgba8>::new(64, 1024),
            meta: (),
        }))
        .expect("a renderer");
    let (response, after) = frames.recv_timeout(PATIENCE).expect("a frame");
    assert!(
        after - before >= bands,
        "{} turns during {bands} bands",
        after - before
    );
    let mut expected = Frame::<Rgba8>::new(64, 1024);
    scene.render(&mut expected);
    assert_eq!(response.frame.data, expected.data);
}

/// Sends each frame on with the ticker's count at that moment.
struct Counted<T>(mpsc::Sender<(T, usize)>, Arc<AtomicUsize>);

impl<T> PortTarget<T> for Counted<T> {
    fn try_deliver(&self, msg: T) -> Result<(), TrySendError<T>> {
        self.0
            .send((msg, self.1.load(Ordering::Relaxed)))
            .map_err(|refused| TrySendError::Disconnected(refused.0.0))
    }
}

/// Far more requests than any ring holds, so every edge fills and the senders feel it.
/// The request count is what fills a ring, so the frames stay small: what a frame costs
/// to draw is not under test, and at 200 pixels a side this took 20 seconds.
#[test]
fn requests_past_every_ring_are_all_answered() {
    const FRAMES: usize = 200;
    const MAX_SIDE: u32 = 24;
    for workers in [1, 4] {
        let queue = queue(workers);
        let (reply, frames) = mpsc::channel();
        let (renderer, _seat) = start(&queue, 4, reply);
        let sender = std::thread::spawn(move || {
            for i in 0..FRAMES {
                let size = 1 + (i as u32 * 37) % MAX_SIDE;
                renderer
                    .send(Message::Data(tagged(size, i)))
                    .expect("a renderer");
            }
        });
        let mut seen = vec![0; FRAMES];
        for _ in 0..FRAMES {
            let response = frames.recv_timeout(PATIENCE).expect("a frame");
            seen[response.meta] += 1;
            assert!(response.frame.data.iter().all(|p| p.r() == 255));
        }
        sender.join().expect("the sender");
        assert!(seen.iter().all(|&n| n == 1));
        assert_gone(&frames);
    }
}

#[test]
fn renderers_share_a_queue_without_sharing_frames() {
    let queue = queue(2);
    let renderers = [[96, 300], [200, 64], [33, 129]].map(|extent| {
        let (reply, frames) = mpsc::channel();
        let (renderer, seat) = start(&queue, 2, reply);
        (extent, renderer, seat, frames)
    });
    for _ in 0..8 {
        for ([w, h], renderer, ..) in &renderers {
            renderer
                .send(Message::Data(RenderRequest {
                    scene: ramp([*w, *h]),
                    frame: Frame::<Rgba8>::new(*w, *h),
                    meta: (),
                }))
                .expect("a renderer");
        }
    }
    for ([w, h], _, _, frames) in &renderers {
        let mut expected = Frame::<Rgba8>::new(*w, *h);
        ramp([*w, *h]).render(&mut expected);
        for _ in 0..8 {
            let response = frames.recv_timeout(PATIENCE).expect("a frame");
            assert_eq!(response.frame.data, expected.data);
        }
    }
}

// ── leaving ─────────────────────────────────────────────────────────────────

/// Drops what it holds on its `0`th turn.
struct Evictor(usize, Option<Seat>);

impl Run for Evictor {
    fn poll(&mut self) -> Step {
        if self.0 == 0 {
            drop(self.1.take());
            return Step::Halted;
        }
        self.0 -= 1;
        Step::Ran
    }
}

#[test]
fn a_renderer_evicted_mid_frame_returns_that_frame_and_leaves() {
    let queue = queue(1);
    let (reply, frames) = mpsc::channel();
    let (renderer, seat) = start(&queue, 1, reply);
    renderer
        .send(Message::Data(RenderRequest {
            scene: ramp([64, 4096]),
            frame: Frame::<Rgba8>::new(64, 4096),
            meta: (),
        }))
        .expect("a renderer");
    // The evictor and the helper take turns, so this lands between the frame's bands.
    let _evictor = queue.place().start(Evictor(8, Some(seat)));
    let response = frames.recv_timeout(PATIENCE).expect("the frame in hand");
    let mut expected = Frame::<Rgba8>::new(64, 4096);
    ramp([64, 4096]).render(&mut expected);
    assert_eq!(response.frame.data, expected.data);
    assert_gone(&frames);
    assert!(renderer.send(Message::Data(red(8))).is_err());
}

/// Holds its worker until the other end is dropped.
struct Gate(Receiver<()>);

impl Run for Gate {
    fn poll(&mut self) -> Step {
        self.0.recv().expect_err("nobody sends");
        Step::Halted
    }
}

/// Memory that says so when it goes with something drawn in it.
struct Witness {
    pixels: Vec<Rgba8>,
    id: usize,
    drawn: mpsc::Sender<usize>,
}

impl Deref for Witness {
    type Target = [Rgba8];
    fn deref(&self) -> &[Rgba8] {
        &self.pixels
    }
}
impl DerefMut for Witness {
    fn deref_mut(&mut self) -> &mut [Rgba8] {
        &mut self.pixels
    }
}

impl Drop for Witness {
    fn drop(&mut self) {
        if self.pixels.iter().any(|p| p.0 != 0) {
            self.drawn.send(self.id).expect("the test listens");
        }
    }
}

/// The two short frames fill the first helper's ring, so the renderer waits with the last frame
/// while the second helper is free to draw all of it.
#[test]
fn a_renderer_evicted_with_a_full_ring_returns_every_frame_it_drew() {
    const HEIGHTS: [u32; 4] = [256, 1, 1, 16];
    let scenes = HEIGHTS.map(|h| constant_scene_for::<Rgba8>(RED, [8, h]));
    for turn in 0..120 {
        let queue = queue(1);
        let (open, gate) = mpsc::channel();
        queue.place().start(Gate(gate)).keep();
        let (reply, frames) = mpsc::channel();
        let (renderer, seat) = start(&queue, 2, reply);
        let (drawn, drawings) = mpsc::channel();
        for (id, (scene, h)) in scenes.iter().zip(HEIGHTS).enumerate() {
            let memory = Witness {
                pixels: vec![Rgba8(0); 8 * h as usize],
                id,
                drawn: drawn.clone(),
            };
            renderer
                .send(Message::Data(RenderRequest {
                    scene: scene.clone(),
                    frame: Frame::from_memory(memory, 8, h, 8),
                    meta: id,
                }))
                .expect("a renderer");
        }
        drop(drawn);
        queue.place().start(Evictor(turn, Some(seat))).keep();
        drop(open);

        let mut returned = Vec::new();
        loop {
            match frames.recv_timeout(PATIENCE) {
                Ok(response) => returned.push(response.meta),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => panic!("a mailbox outlived its renderer"),
            }
        }
        drop(renderer);
        let mut drawn: Vec<usize> = drawings.iter().collect();
        returned.sort_unstable();
        drawn.sort_unstable();
        assert_eq!(drawn, returned, "evicted on turn {turn}");
    }
}

#[test]
fn shutdown_and_a_dropped_handle_leave_no_mailbox() {
    let queue = queue(2);
    let (reply, frames) = mpsc::channel();
    let (renderer, _seat) = start(&queue, 4, reply);
    renderer.send(Message::Data(red(64))).expect("a renderer");
    frames.recv_timeout(PATIENCE).expect("a frame");
    renderer.send(Message::Shutdown).expect("a renderer");
    assert_gone(&frames);

    let (reply, frames) = mpsc::channel::<RenderResponse<Rgba8>>();
    let (renderer, _seat) = start(&queue, 4, reply);
    drop(renderer);
    assert_gone(&frames);
}

#[test]
fn a_requester_that_left_does_not_stop_the_renderer() {
    let queue = queue(2);
    let (reply, frames) = mpsc::channel();
    let (renderer, _seat) = start(&queue, 2, reply);
    drop(frames);
    for _ in 0..8 {
        renderer.send(Message::Data(red(64))).expect("a renderer");
    }
    assert_eq!(ask(&renderer).num_threads, 2);
}

// ── failing ─────────────────────────────────────────────────────────────────

/// A scene that panics when it is drawn, because an argument has no value.
fn unbound(extent: [u32; 2]) -> Scene<Rgba8> {
    static ABSENT: Parameter = Parameter {
        of: "hero",
        name: "pose",
        admits: pixelflow::Admits::Finite,
        stage: pixelflow::BindingStage::Frame,
    };
    let open = Uniform::open(&ABSENT).kernel();
    let color = Rgba::from(&[(); 4].map(|()| open.clone()));
    let words = color.packed_for::<Rgba8>();
    let program = pixelflow_core::Manifold::compile(&words, extent);
    Scene::from(PackedFrame::<Rgba8>::from_bound(program))
}

#[test]
fn a_panicking_band_closes_the_reply_instead_of_returning_the_frame() {
    for threads in [1, 4] {
        let queue = queue(2);
        let (reply, frames) = mpsc::channel();
        let (renderer, _seat) = start(&queue, threads, reply);
        renderer
            .send(Message::Data(RenderRequest {
                scene: unbound([64, 256]),
                frame: Frame::<Rgba8>::new(64, 256),
                meta: (),
            }))
            .expect("a renderer");
        assert_gone(&frames);
    }
}

/// The helper that lost a band and the ones that drew the rest give up their tickets alike.
#[test]
#[should_panic(expected = "its frame is lost")]
fn a_pass_with_a_band_missing_is_never_finished() {
    let mut pass = dispatch(1, red(256)).pass.expect("a pass");
    let Claim::Band(lost) = Claim::next(&pass) else {
        panic!("a pass without tiles starts with a band");
    };
    drop(lost);
    while let Claim::Band(band) = Claim::next(&pass) {
        band.draw();
    }
    drop(Arc::get_mut(&mut pass).expect("one ticket").finish());
}

const SIDE: usize = 8;
const COLS: usize = 6;
const ROWS: usize = 8;

/// A grid whose every row shows the same `COLS` tiles, and the kernels of `COLS - 1` of them
/// recorded with `recipe` and not computed. The first is blank.
fn cold_grid(recipe: fn(usize) -> Kernel) -> (CellGridSource, Arc<TileTable>) {
    let table = Arc::new(TileTable::new(SIDE, [4, 3]));
    let mut origins = vec![table.blank()];
    origins.extend((1..COLS).map(|k| table.insert(move || recipe(k)).expect("room")));
    let mut cells = vec![0.0; COLS * ROWS * CELL_STRIDE];
    for row in cells.chunks_mut(COLS * CELL_STRIDE) {
        let cell = |&origin: &(f32, f32)| GridCell {
            origin,
            foreground: [1.0, 0.8, 0.6, 1.0],
            background: [0.0, 0.1, 0.2, 1.0],
        };
        GridCell::write_row(row, origins.iter().map(cell));
    }
    let [atlas_width, atlas_height] = table.extent().map(|n| n as u32);
    let layout = CellGridLayout {
        shape: CellGridShape {
            cols: COLS as u32,
            rows: ROWS as u32,
            atlas_width,
            atlas_height,
            frame_w: FRAME[0],
            frame_h: FRAME[1],
        },
        metrics: CellGridMetrics {
            cell_w: SIDE as f32,
            cell_h: SIDE as f32,
            density: 1.0,
            tile_w: SIDE as u32,
            tile_h: SIDE as u32,
            scale: 1.0,
        },
        border: [0.3, 0.2, 0.1, 1.0],
    };
    let source = CellGridSource {
        layout,
        cells: Arc::new(cells),
        atlas: Arc::clone(&table).into(),
    };
    (source, table)
}

/// The grid and a border on two sides.
const FRAME: [u32; 2] = [(COLS * SIDE + 3) as u32, (ROWS * SIDE + 5) as u32];

fn shade(k: usize) -> Kernel {
    Kernel::x().mul(&Kernel::constant(k as f32 / 64.0))
}

fn request(source: &CellGridSource) -> RenderRequest<Rgba8> {
    RenderRequest {
        scene: source.clone().into(),
        frame: Frame::new(FRAME[0], FRAME[1]),
        meta: (),
    }
}

fn rendered(source: &CellGridSource) -> Vec<Rgba8> {
    let mut frame = Frame::<Rgba8>::new(FRAME[0], FRAME[1]);
    Scene::from(source.clone()).render(&mut frame);
    frame.data
}

fn cold_tiles(source: &CellGridSource, table: &TileTable) -> usize {
    let mut missing = Vec::new();
    let cells = source.cells.chunks(CELL_STRIDE);
    table.missing(cells.map(|cell| (cell[0], cell[1])), &mut missing);
    missing.len()
}

#[test]
fn a_helper_computes_one_tile_a_turn_and_draws_nothing_until_all_are_ready() {
    let (source, table) = cold_grid(shade);
    let mut pass = dispatch(2, request(&source)).pass;
    assert_eq!(
        cold_tiles(&source, &table),
        COLS - 1,
        "the renderer computes none"
    );
    let mut inboxes = [(); 2].map(|()| Errands {
        tickets: spsc_channel(1).1,
        held: pass.clone(),
    });
    let [ours, theirs] = &mut inboxes;
    let mut helper = Helper(PhantomData);

    let Ok(Errand::Fill(slow)) = theirs.take() else {
        panic!("a cold frame starts with a tile");
    };
    for left in (1..COLS - 1).rev() {
        let errand = ours.take().unwrap_or_else(|_| panic!("a tile"));
        assert!(matches!(errand, Errand::Fill(_)));
        let out = helper.step(errand).expect("a tile");
        assert_eq!(cold_tiles(&source, &table), left);
        assert!(out.tile.is_some() && out.home.is_none());
    }
    // Every tile is claimed and one is not finished: nothing to do, and nothing computed twice.
    assert!(matches!(ours.take(), Err(TryRecvError::Empty)));
    assert_eq!(cold_tiles(&source, &table), 1);

    drop(helper.step(Errand::Fill(slow)).expect("the last tile"));
    let mut bands = 0;
    for inbox in &mut inboxes {
        loop {
            let errand = inbox.take().unwrap_or_else(|_| panic!("a band"));
            assert!(!matches!(errand, Errand::Fill(_)));
            if helper.step(errand).expect("a band").home.is_some() {
                break;
            }
            bands += 1;
        }
    }
    assert!(bands > 1);
    let pass = Arc::get_mut(pass.as_mut().expect("a pass")).expect("the last ticket");
    assert_eq!(pass.finish().frame.data, rendered(&source));
}

#[test]
fn a_cold_grid_is_drawn_like_scene_render_on_any_number_of_threads() {
    for workers in [1, 4] {
        let queue = queue(workers);
        let (reply, frames) = mpsc::channel();
        let (renderer, _seat) = start(&queue, 4, reply);
        for _ in 0..16 {
            // Two frames over one cold table, so that each finds the other computing its tiles.
            let (source, _) = cold_grid(shade);
            for _ in 0..2 {
                let sent = renderer.send(Message::Data(request(&source)));
                sent.expect("a renderer");
            }
            let (alone, _) = cold_grid(shade);
            let expected = rendered(&alone);
            for _ in 0..2 {
                let response = frames.recv_timeout(PATIENCE).expect("a frame");
                assert_eq!(response.frame.data, expected);
            }
        }
    }
}

#[test]
fn deferred_grids_pack_for_the_requested_pixel_type_and_rebind_the_border() {
    use crate::render::color::Bgra8;

    let (mut source, _table) = cold_grid(shade);
    let rgba = Studio::<Rgba8>::new(2);
    let bgra = Studio::<Bgra8>::new(2);
    for border in [[1., 0., 0., 1.], [0., 0., 1., 1.]] {
        source.layout.border = border;
        let a = rgba.draw(source.clone().into(), Frame::new(FRAME[0], FRAME[1]));
        let b = bgra.draw(source.clone().into(), Frame::new(FRAME[0], FRAME[1]));
        let [r, g, blue, alpha] = border;
        assert_eq!(a.data.last(), Some(&Rgba8::from_rgba(r, g, blue, alpha)));
        for (x, y) in a.data.iter().zip(&b.data) {
            assert_eq!([x.r(), x.g(), x.b(), x.a()], [y.r(), y.g(), y.b(), y.a()]);
        }
    }
}

#[test]
fn a_grid_of_no_cells_is_all_border() {
    let (mut source, table) = cold_grid(shade);
    source.layout.shape.rows = 0;
    source.cells = Arc::default();
    let frame = drawn_by::<Rgba8, _>(2, &source.clone().into(), Frame::new(FRAME[0], FRAME[1]));
    let [r, g, b, a] = source.layout.border;
    assert!(
        frame
            .data
            .iter()
            .all(|&p| p == Rgba8::from_rgba(r, g, b, a))
    );
    assert_eq!(frame.data, rendered(&source));
    drop(table);
}

#[test]
fn a_panicking_tile_closes_the_reply_and_leaves_no_mailbox() {
    let queue = queue(4);
    let (reply, frames) = mpsc::channel();
    let (renderer, _seat) = start(&queue, 4, reply);
    let (source, _) = cold_grid(|k| {
        assert!(k != 3, "a tile that cannot be computed");
        shade(k)
    });
    let table = Arc::downgrade(&match &source.atlas {
        CellAtlas::Tiles(table) => Arc::clone(table),
        CellAtlas::Texels(_) => unreachable!("a cold grid has tiles"),
    });
    renderer
        .send(Message::Data(request(&source)))
        .expect("a renderer");
    assert_gone(&frames);
    drop((renderer, source));
    // A helper that still rested with its ticket would hold the table.
    let patience = Instant::now() + PATIENCE;
    while table.strong_count() > 0 {
        assert!(Instant::now() < patience, "a helper outlived its renderer");
        std::thread::yield_now();
    }
}
