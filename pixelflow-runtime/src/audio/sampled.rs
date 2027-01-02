//! One finite sampled field per presentation. Rows are seconds, columns
//! are source samples. Each sink selects a row and phase from its own clock,
//! counted from the pull at which it received the presentation.
use super::start;
use actor_scheduler::HandlerError;
use actor_scheduler::spsc::{SpscReceiver, SpscSender, TrySendError, spsc_channel};
use pixelflow_core::{
    Admits, BindingStage, DiscreteArgument, DiscreteParam, Kernel, Parameter, UniformBlock,
};
use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// Presentations a sink may have waiting before a pull takes them.
const PENDING_PRESENTATIONS: usize = 16;

const fn parameter(name: &'static str) -> Parameter {
    Parameter {
        of: "audio",
        name,
        admits: Admits::Finite,
        stage: BindingStage::Frame,
    }
}
static SAMPLES: Parameter = parameter("device samples into a sampled second");
static RATIO: Parameter = parameter("source samples per device sample");

struct Clip {
    rows: Vec<DiscreteArgument>,
    frames: u64,
}

type Presentation = Option<Arc<Clip>>;

/// Every sink's inbox for one window. A sink adds its own when it is prepared.
type Inboxes = Arc<Mutex<Vec<SpscSender<Presentation>>>>;

/// An interruptible, late-bound mono lattice, heard on every sink of its scene.
pub struct SampledWindow {
    row: DiscreteParam,
    inboxes: Inboxes,
    // Reclaim replaced snapshots on the producer, outside the device pull.
    retained: Vec<Arc<Clip>>,
}

impl SampledWindow {
    /// Send all rows together. The final row can be partial. Each open sink
    /// begins it at its next pull. A sink opened later does not hear it.
    pub fn present(&mut self, samples: &[f32]) -> Result<(), HandlerError> {
        assert!(!samples.is_empty(), "empty sampled presentation");
        assert!(
            samples.iter().all(|s| (-1.0..=1.0).contains(s)),
            "invalid sampled amplitude"
        );
        let width = self.row.extent()[0] as usize - 1;
        let rows = samples
            .chunks(width)
            .enumerate()
            .map(|(i, row)| {
                // One guard tap joins the last fractional sample to the next row.
                let mut data = Vec::with_capacity(width + 1);
                data.extend_from_slice(row);
                data.push(samples.get((i + 1) * width).copied().unwrap_or(0.));
                data.resize(width + 1, 0.);
                self.row.snapshot(Arc::new(data))
            })
            .collect();
        self.send(Some(Arc::new(Clip {
            rows,
            frames: samples.len() as u64,
        })))
    }

    /// Silence this window at each sink's next pull.
    pub fn stop(&mut self) -> Result<(), HandlerError> {
        self.send(None)
    }

    fn send(&mut self, clip: Presentation) -> Result<(), HandlerError> {
        self.retained.retain(|v| Arc::strong_count(v) > 1);
        let mut inboxes = self.inboxes.lock().unwrap_or_else(PoisonError::into_inner);
        let mut full = false;
        // A closed sink is gone, which is no reason to fail the others.
        inboxes.retain(|inbox| match inbox.try_send(clip.clone()) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) => {
                full = true;
                true
            }
            Err(TrySendError::Disconnected(_)) => false,
        });
        drop(inboxes);
        self.retained.extend(clip);
        if full {
            return Err(HandlerError::new("sampled audio inbox full".to_owned()));
        }
        Ok(())
    }
}

/// What a scene keeps of one window, to give each sink its own inbox.
#[derive(Clone)]
pub(super) struct Input {
    rate: NonZeroU32,
    samples: Kernel,
    ratio: Kernel,
    silence: DiscreteArgument,
    inboxes: Inboxes,
}

impl Input {
    /// The window's field, and the window that presents to it.
    pub(super) fn new(rate: NonZeroU32) -> (Self, Kernel, SampledWindow) {
        assert!(rate.get() < 1 << 24, "inexact sampled audio rate");
        let row = DiscreteParam::new([rate.get() + 1, 1]);
        let [samples, ratio] = [&SAMPLES, &RATIO].map(Kernel::open);
        // Whole samples add exactly, so where a pull begins cannot move one.
        let x = start::count(&samples.clone())
            .add(&start::count(&Kernel::x()))
            .to_real()
            .mul(&ratio.clone());
        let field = row.bilinear().at([Kernel::from(x), Kernel::from(0.)]);
        let inboxes = Inboxes::default();
        let input = Self {
            rate,
            samples,
            ratio,
            silence: row.snapshot(Arc::new(vec![0.; rate.get() as usize + 1])),
            inboxes: inboxes.clone(),
        };
        let window = SampledWindow {
            row,
            inboxes,
            retained: Vec::new(),
        };
        (input, field, window)
    }

    /// Open an inbox for a sink drawing `hz` samples each second.
    pub(super) fn receiver(&self, arguments: &mut UniformBlock, hz: NonZeroU32) -> Receiver {
        let (tx, inbox) = spsc_channel(PENDING_PRESENTATIONS);
        self.inboxes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(tx);
        start::bind(
            arguments,
            &self.ratio,
            self.rate.get() as f32 / hz.get() as f32,
        );
        Receiver {
            input: self.clone(),
            hz,
            inbox,
            current: None,
        }
    }
}

/// A sink's end of one [`SampledWindow`].
pub(super) struct Receiver {
    input: Input,
    hz: NonZeroU32,
    inbox: SpscReceiver<Presentation>,
    /// The sink's sample at the clip's first, and the clip.
    current: Option<(i64, Arc<Clip>)>,
}

impl Receiver {
    /// Take the newest presentation, which begins at `cursor`.
    pub(super) fn accept(&mut self, cursor: i64) {
        // Snapshot the prefix once. A concurrent producer cannot extend this pull.
        for _ in 0..self.inbox.len() {
            self.current = self
                .inbox
                .try_recv()
                .expect("lost sampled presentation")
                .map(|clip| (cursor, clip));
        }
    }

    /// Set the row and phase at the start of `span`, the device samples this
    /// pull may draw, and push its value onto `inputs`. Returns how many
    /// samples of `span` follow before either changes.
    pub(super) fn set(
        &mut self,
        arguments: &mut UniformBlock,
        inputs: &mut Vec<DiscreteArgument>,
        span: Range<i64>,
    ) -> usize {
        let cursor = span.start;
        let limit = usize::try_from(span.end - span.start).expect("an empty or reversed pull");
        let hz = u64::from(self.hz.get());
        let playing = self.current.as_ref().and_then(|(origin, clip)| {
            let end = u64::try_from(
                (u128::from(clip.frames) * u128::from(hz))
                    .div_ceil(u128::from(self.input.rate.get())),
            )
            .expect("clip exceeds device clock");
            let t = u64::try_from(cursor - origin).expect("clip before its origin");
            (t < end).then_some((clip, t, end))
        });
        let Some((clip, t, end)) = playing else {
            self.current = None;
            start::bind(arguments, &self.input.samples, 0.);
            inputs.push(self.input.silence.clone());
            return limit;
        };
        let x = t % hz;
        start::bind(arguments, &self.input.samples, x as f32);
        inputs.push(clip.rows[(t / hz) as usize].clone());
        let ahead = (hz - x).min(end - t);
        usize::try_from(ahead).map_or(limit, |ahead| ahead.min(limit))
    }
}
