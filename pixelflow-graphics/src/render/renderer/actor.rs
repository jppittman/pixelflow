//! The mailboxes that draw frames, and [`start`], which puts them on a run queue.
//!
//! ```text
//! requests ──▶ renderer ──tickets──▶ helpers ──tickets──▶ returns ──▶ whoever asked
//!                 └───────────────frames not drawn───────────┘
//! ```
//!
//! Every edge that can wait for room points right, so none of them can wait for itself.

use super::messages::{
    RenderConfig, RenderControl, RenderManagement, RenderRequest, RenderResponse, RendererHandle,
};
use super::pass::{Band, Claim, Pass, Ticket, Tile};
use crate::render::Pixel;
use crate::render::cell_grid::GridView;
use actor_scheduler::mealy::{Flush, Inbox, Node, PortTarget, Transducer, Wiring, all, send_port};
use actor_scheduler::spsc::{SpscReceiver, SpscSender, TryRecvError, spsc_channel};
use actor_scheduler::{
    GreenSender, Handler, HandlerError, MailboxBuilder, Place, RunQueue, SchedulerParams, Seat,
    Stateful, Waker, green_channel,
};
use core::ops::DerefMut;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::mpsc::Sender;

/// Requests that can wait behind the frames being drawn.
const REQUESTS: usize = 16;
/// Frames that can wait at one helper, behind the one it works on.
const TICKETS: usize = 2;
/// Finished passes kept for the frames to come. One more than this is freed.
const SPARES: usize = 4;

/// Marks a type that makes `T`s and never holds one, so it is `Sync` whatever `T` is.
type Produces<T> = PhantomData<fn() -> T>;

/// A frame on its way home.
pub(super) enum Return<P: Pixel, Meta, M> {
    /// A ticket of a pass with nothing left to claim. The last one of a pass brings its frame.
    Ticket(Ticket<P, Meta, M>),
    /// A frame that no helper saw.
    Frame(RenderResponse<P, Meta, M>),
}

// ────────────────────────────────────────────────────────────────────────────
// The renderer
// ────────────────────────────────────────────────────────────────────────────

/// Compiles the scene of a request and decides who draws it. It draws nothing itself.
pub(super) struct Renderer<P: Pixel, Meta, M> {
    /// The helpers seated, which are the most a pass can have.
    pub(super) helpers: Arc<[Waker]>,
    pub(super) _frame: Produces<(P, Meta, M)>,
}

/// What the renderer remembers from one message to the next.
pub(super) struct Rendering<P: Pixel, Meta, M> {
    pub(super) config: RenderConfig,
    /// The last cell grid's program, for the frames of that shape to come.
    pub(super) view: GridView<P>,
    /// Passes that have been drawn and can be used again.
    pub(super) spares: SpscReceiver<Ticket<P, Meta, M>>,
}

/// Where the renderer's output goes. A draw fills exactly one of the last three.
pub(super) struct Dispatch<P: Pixel, Meta, M> {
    /// The answer to a [`RenderManagement::GetConfig`], with where it goes.
    pub(super) report: Option<(Sender<RenderConfig>, RenderConfig)>,
    pub(super) undrawn: Option<Return<P, Meta, M>>,
    pub(super) pass: Option<Ticket<P, Meta, M>>,
    /// Helpers to be given a ticket for `pass`. At least one.
    pub(super) tickets: usize,
}

impl<P: Pixel, Meta, M> Default for Dispatch<P, Meta, M> {
    fn default() -> Self {
        Self {
            report: None,
            undrawn: None,
            pass: None,
            tickets: 0,
        }
    }
}

impl<P, Meta, M>
    Handler<
        (Rendering<P, Meta, M>, RenderRequest<P, Meta, M>),
        (Rendering<P, Meta, M>, RenderControl),
        (Rendering<P, Meta, M>, RenderManagement),
    > for Renderer<P, Meta, M>
where
    P: Pixel,
    M: DerefMut<Target = [P]>,
{
    type Out = (Rendering<P, Meta, M>, Dispatch<P, Meta, M>);

    fn handle_data(
        &self,
        (mut state, request): (Rendering<P, Meta, M>, RenderRequest<P, Meta, M>),
    ) -> Result<Self::Out, HandlerError> {
        let mut out = Dispatch::default();
        if state.config.paused {
            log::debug!("Renderer paused; returning the frame unrendered");
            let RenderRequest { frame, meta, .. } = request;
            out.undrawn = Some(Return::Frame(RenderResponse {
                frame,
                render_time: None,
                meta,
            }));
            return Ok((state, out));
        }
        let mut pass = state
            .spares
            .try_recv()
            .unwrap_or_else(|_| Arc::new(Pass::idle(Arc::clone(&self.helpers))));
        let turns = Arc::get_mut(&mut pass)
            .expect("a spare pass has no other ticket")
            .begin(request, &mut state.view);
        // A frame with no bands still takes a ticket, which is what brings it home.
        let helpers = state.config.num_threads.min(self.helpers.len());
        out.tickets = helpers.min(turns.max(1));
        out.pass = Some(pass);
        Ok((state, out))
    }

    fn handle_control(
        &self,
        (mut state, ctrl): (Rendering<P, Meta, M>, RenderControl),
    ) -> Result<Self::Out, HandlerError> {
        state.config.paused = match ctrl {
            RenderControl::Pause => true,
            RenderControl::Resume => false,
        };
        log::info!("Renderer {ctrl:?}");
        Ok((state, Dispatch::default()))
    }

    fn handle_management(
        &self,
        (mut state, mgmt): (Rendering<P, Meta, M>, RenderManagement),
    ) -> Result<Self::Out, HandlerError> {
        let mut out = Dispatch::default();
        match mgmt {
            RenderManagement::SetThreadCount(count) => {
                state.config.num_threads = count.max(1);
                log::info!("Renderer thread count: {}", state.config.num_threads);
            }
            RenderManagement::GetConfig { response_tx } => {
                out.report = Some((response_tx, state.config));
            }
        }
        Ok((state, out))
    }
}

struct RendererWiring<P: Pixel, Meta, M> {
    /// First, so that it closes before the others when the renderer goes. [`Returns`] relies on
    /// that to tell a helper that left from one that died.
    returns: GreenSender<Return<P, Meta, M>>,
    helpers: Vec<GreenSender<Ticket<P, Meta, M>>>,
}

impl<P: Pixel, Meta, M> RendererWiring<P, Meta, M> {
    /// Give out every ticket of a pass, or none while a helper has no room for its own.
    ///
    /// A renderer that waited with some tickets out would share a frame it can be evicted with.
    /// The helpers could draw it, and its last owner would be an outbox that nobody delivers.
    fn flush_pass(&self, out: &mut Dispatch<P, Meta, M>) -> Flush {
        let Some(pass) = &out.pass else {
            return Flush::Done;
        };
        let [first, others @ ..] = &self.helpers[..out.tickets] else {
            unreachable!("a pass has a ticket");
        };
        if first.is_full() || others.iter().any(GreenSender::is_full) {
            return Flush::Blocked;
        }
        let shared = all(others
            .iter()
            .map(|helper| send_port(&mut Some(Arc::clone(pass)), helper)));
        // The renderer's own hold goes with the last ticket. Dropped here instead, it could
        // outlive every ticket sent, and the last one home would not own the pass.
        all([shared, send_port(&mut out.pass, first)])
    }
}

impl<P: Pixel, Meta, M> Wiring for RendererWiring<P, Meta, M> {
    type Out = Dispatch<P, Meta, M>;

    fn flush(&mut self, out: &mut Self::Out) -> Flush {
        if let Some((requester, config)) = out.report.take() {
            // A requester that has gone no longer wants to know.
            if requester.send(config).is_err() {
                log::debug!("render config requester disconnected");
            }
        }
        all([
            send_port(&mut out.undrawn, &self.returns),
            self.flush_pass(out),
        ])
    }
}

// ────────────────────────────────────────────────────────────────────────────
// The helpers
// ────────────────────────────────────────────────────────────────────────────

/// What a helper does with one turn.
pub(super) enum Errand<P: Pixel, Meta, M> {
    Fill(Tile<P, Meta, M>),
    Draw(Band<P, Meta, M>),
    /// The ticket's pass has nothing left to claim.
    GiveUp(Ticket<P, Meta, M>),
}

/// A helper's inbox: tickets come in, and tiles and bands go out for as long as a ticket has any.
pub(super) struct Errands<P: Pixel, Meta, M> {
    pub(super) tickets: SpscReceiver<Ticket<P, Meta, M>>,
    pub(super) held: Option<Ticket<P, Meta, M>>,
}

impl<P: Pixel, Meta, M> Inbox for Errands<P, Meta, M> {
    type Item = Errand<P, Meta, M>;

    fn take(&mut self) -> Result<Self::Item, TryRecvError> {
        let ticket = match self.held.take() {
            Some(ticket) => ticket,
            None => self.tickets.try_recv()?,
        };
        let errand = match Claim::next(&ticket) {
            Claim::Tile(tile) => Ok(Errand::Fill(tile)),
            Claim::Band(band) => Ok(Errand::Draw(band)),
            Claim::Rest => Err(TryRecvError::Empty),
            Claim::Spent => return Ok(Errand::GiveUp(ticket)),
        };
        self.held = Some(ticket);
        errand
    }
}

/// Computes one tile or draws one band a turn. It has no state.
pub(super) struct Helper<P: Pixel, Meta, M>(pub(super) Produces<(P, Meta, M)>);

impl<P: Pixel, Meta, M> Transducer for Helper<P, Meta, M> {
    type Input = Errand<P, Meta, M>;
    type Output = Handed<P, Meta, M>;

    fn step(&mut self, errand: Self::Input) -> Result<Self::Output, HandlerError> {
        let mut out = Handed {
            tile: None,
            home: None,
        };
        match errand {
            Errand::Fill(tile) => {
                tile.fill();
                out.tile = Some(tile);
            }
            Errand::Draw(band) => band.draw(),
            Errand::GiveUp(ticket) => out.home = Some(Return::Ticket(ticket)),
        }
        Ok(out)
    }
}

/// What a helper lets go of at the end of a turn.
pub(super) struct Handed<P: Pixel, Meta, M> {
    /// A finished tile, for the other helpers.
    pub(super) tile: Option<Tile<P, Meta, M>>,
    pub(super) home: Option<Return<P, Meta, M>>,
}

/// The one port of a helper that can be full.
struct Home<P: Pixel, Meta, M>(GreenSender<Return<P, Meta, M>>);

impl<P: Pixel, Meta, M> Wiring for Home<P, Meta, M> {
    type Out = Handed<P, Meta, M>;

    fn flush(&mut self, out: &mut Self::Out) -> Flush {
        // The last tile of a pass wakes the helpers that wait to draw its bands.
        drop(out.tile.take());
        send_port(&mut out.home, &self.0)
    }
}

// ────────────────────────────────────────────────────────────────────────────
// The way home
// ────────────────────────────────────────────────────────────────────────────

/// Everyone a frame can come back from.
struct Returns<P: Pixel, Meta, M> {
    renderer: SpscReceiver<Return<P, Meta, M>>,
    /// The helpers.
    hands: Vec<SpscReceiver<Return<P, Meta, M>>>,
}

impl<P: Pixel, Meta, M> Inbox for Returns<P, Meta, M> {
    type Item = Return<P, Meta, M>;

    /// # Panics
    ///
    /// Panics when a hand has gone and the renderer has not. A hand leaves only after the
    /// renderer, so this one panicked, and a frame it was drawing will never be whole.
    fn take(&mut self) -> Result<Self::Item, TryRecvError> {
        let mut gone = 0;
        for hand in &mut self.hands {
            match hand.try_recv() {
                Ok(item) => return Ok(item),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => gone += 1,
            }
        }
        match self.renderer.try_recv() {
            Ok(item) => Ok(item),
            Err(TryRecvError::Empty) if gone > 0 => {
                panic!("a render helper panicked, and its frame is lost")
            }
            Err(TryRecvError::Disconnected) if gone == self.hands.len() => {
                Err(TryRecvError::Disconnected)
            }
            Err(_) => Err(TryRecvError::Empty),
        }
    }
}

/// Takes tickets in and gives frames back. It has no state.
struct Finisher<P: Pixel, Meta, M>(Produces<(P, Meta, M)>);

struct Finished<P: Pixel, Meta, M> {
    response: Option<RenderResponse<P, Meta, M>>,
    spare: Option<Ticket<P, Meta, M>>,
}

impl<P: Pixel, Meta, M: DerefMut<Target = [P]>> Transducer for Finisher<P, Meta, M> {
    type Input = Return<P, Meta, M>;
    type Output = Finished<P, Meta, M>;

    fn step(&mut self, item: Self::Input) -> Result<Self::Output, HandlerError> {
        Ok(match item {
            Return::Frame(response) => Finished {
                response: Some(response),
                spare: None,
            },
            Return::Ticket(mut ticket) => {
                let response = Arc::get_mut(&mut ticket).map(Pass::finish);
                Finished {
                    spare: response.is_some().then_some(ticket),
                    response,
                }
            }
        })
    }
}

struct FinisherWiring<P: Pixel, Meta, M, Reply> {
    spares: SpscSender<Ticket<P, Meta, M>>,
    reply: Reply,
}

impl<P, Meta, M, Reply> Wiring for FinisherWiring<P, Meta, M, Reply>
where
    P: Pixel,
    Reply: PortTarget<RenderResponse<P, Meta, M>>,
{
    type Out = Finished<P, Meta, M>;

    fn flush(&mut self, out: &mut Self::Out) -> Flush {
        if let Some(spare) = out.spare.take() {
            // This edge points back at the renderer, so it never waits: a pass the renderer
            // has no room for is freed.
            if self.spares.try_send(spare).is_err() {
                log::trace!("renderer spare pool unavailable");
            }
        }
        match send_port(&mut out.response, &self.reply) {
            Flush::Disconnected => {
                log::debug!("Nobody is left to take a rendered frame");
                out.response = None;
                Flush::Done
            }
            flush => flush,
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Starting
// ────────────────────────────────────────────────────────────────────────────

/// How many helpers to seat for `threads`. A renderer with none would never draw.
pub(super) fn seats(threads: usize) -> usize {
    let threads = threads.max(1);
    std::thread::available_parallelism().map_or(threads, |cores| threads.min(cores.get()))
}

/// Start a renderer on `queue`. Every request sent to the handle comes back through `reply`.
///
/// Up to `threads` helpers draw a frame together, and no more than the machine has cores, since
/// a band is all arithmetic. At least one does. That is also the thread count the renderer
/// starts with.
///
/// Dropping the [`Seat`] or the handle stops the renderer, as does `Message::Shutdown`. Frames
/// being drawn still come back, requests that had not started are dropped, and `reply` closes
/// when the last mailbox has left.
///
/// ```
/// use actor_scheduler::{Message, RunQueue};
/// use pixelflow_graphics::render::renderer::{self, RenderRequest};
/// use pixelflow_graphics::render::scene::constant_scene_for;
/// use pixelflow_graphics::{Frame, Rgba8};
///
/// let (reply, frames) = std::sync::mpsc::channel();
/// let (renderer, _seat) = renderer::start(RunQueue::shared(), 4, reply);
/// let request = RenderRequest {
///     scene: constant_scene_for::<Rgba8>([1.0, 0.0, 0.0, 1.0], [8, 8]),
///     frame: Frame::<Rgba8>::new(8, 8),
///     meta: (),
/// };
/// renderer.send(Message::Data(request)).unwrap();
/// let rendered = frames.recv().unwrap().frame;
/// assert_eq!((rendered.data[0].r(), rendered.data[0].g()), (255, 0));
/// ```
pub fn start<P, Meta, M, Reply>(
    queue: &RunQueue,
    threads: usize,
    reply: Reply,
) -> (RendererHandle<P, Meta, M>, Seat)
where
    P: Pixel,
    Meta: Send + 'static,
    M: DerefMut<Target = [P]> + Send + 'static,
    Reply: PortTarget<RenderResponse<P, Meta, M>> + Send + 'static,
{
    let helpers = seats(threads);
    // The seats below are kept: each of these mailboxes leaves when the one before it does.
    let home = queue.place();
    let returns_from = || green_channel(TICKETS, home.waker());
    let (undrawn, from_renderer) = returns_from();
    let mut hands = Vec::with_capacity(helpers);

    let places: Vec<_> = (0..helpers).map(|_| queue.place()).collect();
    let wakers = places.iter().map(Place::waker).collect();
    let tickets = places.into_iter().map(|place| {
        let (to_helper, tickets) = green_channel(TICKETS, place.waker());
        let (done, from_helper) = returns_from();
        hands.push(from_helper);
        let inbox = Errands {
            tickets,
            held: None,
        };
        place
            .start(Node::new(Helper(PhantomData), inbox, Home(done)))
            .keep();
        to_helper
    });
    let tickets = tickets.collect();

    let (spare, spares) = spsc_channel(SPARES);
    let returns = Returns {
        renderer: from_renderer,
        hands,
    };
    let wiring = FinisherWiring {
        spares: spare,
        reply,
    };
    home.start(Node::new(Finisher(PhantomData), returns, wiring))
        .keep();

    let mut mailbox = MailboxBuilder::new(queue.place(), REQUESTS, SchedulerParams::DEFAULT);
    let handle = mailbox.add_producer();
    let renderer = Renderer {
        helpers: wakers,
        _frame: PhantomData,
    };
    let state = Rendering {
        config: RenderConfig {
            num_threads: threads.max(1),
            paused: false,
        },
        view: GridView::default(),
        spares,
    };
    let wiring = RendererWiring {
        returns: undrawn,
        helpers: tickets,
    };
    let seat = mailbox.start(Stateful::new(renderer, state), wiring);
    (handle, seat)
}
