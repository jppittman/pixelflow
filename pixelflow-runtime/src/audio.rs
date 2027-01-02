//! Sound as one kernel, sampled by any number of sinks.
//!
//! A scene is a [`Kernel`]. Adding two sounds mixes them and multiplying by a
//! gain ducks one: there is no mixer here. What a kernel cannot know is when
//! something happened and when a device will be heard, so that is all this
//! module supplies. A [`Start`] is a moment the application sets, and a kernel
//! reads the [`Time`] since then.
//!
//! Send [`CreateSink`](crate::api::public::AppManagement::CreateSink) to play a
//! scene on a device, or use [`AudioScene::prepare`] to render it offline.
//!
//! ```
//! use pixelflow_core::Kernel;
//! use pixelflow_runtime::audio::{AudioScene, Start};
//! use std::time::Instant;
//! let (drums, hit) = (Start::in_phase(), Start::whole());
//! // A ramp that repeats twice a second.
//! let time = drums.time();
//! let ramp = time.started().select(time % 0.5, 0.);
//! // Half a second of a constant.
//! let time = hit.time();
//! let sounding = time.started().and(&time.seconds().lt(&0.5.into()));
//! let pulse = sounding.select(0.25, 0.);
//! let scene = AudioScene::new(ramp.add(&pulse), [&drums, &hit]);
//!
//! let mut target = scene.prepare(8.try_into().unwrap());
//! let now = Instant::now();
//! drums.play_at(now);
//! hit.play_at(now);
//! let mut output = [0.; 6];
//! target.render(now, &mut output);
//! assert_eq!(output, [0.25, 0.375, 0.5, 0.625, 0., 0.125]);
//! ```

pub(crate) mod backend;
mod sampled;
mod slot;
mod start;
pub(crate) mod timeline;
use pixelflow_core::{DiscreteArgument, Kernel, Lattice, Manifold, UniformBlock};
pub use sampled::SampledWindow;
pub use start::{Start, Time};
use std::num::NonZeroU32;
use std::time::Instant;
use timeline::{Clock, Moment};

/// The longest run of samples one call of the kernel fills.
pub(crate) const BLOCK_SAMPLES: usize = 256;

/// A mono signal and the starts it reads. Any number of sinks may sample it.
#[derive(Clone)]
pub struct AudioScene {
    signal: Kernel,
    starts: Vec<start::Input>,
    sampled: Vec<sampled::Input>,
    image: Option<&'static [u8]>,
}

impl std::fmt::Debug for AudioScene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioScene")
            .field("starts", &self.starts.len())
            .field("sampled", &self.sampled.len())
            .finish_non_exhaustive()
    }
}

impl Default for AudioScene {
    /// Silence.
    fn default() -> Self {
        Self::new(Kernel::constant(0.), [])
    }
}

impl AudioScene {
    /// The scene that sounds like `signal`, which reads `starts`.
    ///
    /// `signal` gets its time from those starts and not from X, which counts
    /// samples within one pull. Values outside `[-1, 1]` are clipped.
    ///
    /// # Panics
    /// Panics if `signal` reads an argument that has no value and belongs to
    /// none of `starts`, since nothing would ever set it.
    #[must_use]
    pub fn new<'a>(signal: Kernel, starts: impl IntoIterator<Item = &'a Start>) -> Self {
        let starts: Vec<_> = starts.into_iter().map(Start::input).collect();
        let known: Vec<_> = starts
            .iter()
            .flat_map(start::Input::arguments)
            .chain([start::STEP.clone(), start::RATE.clone()])
            .collect();
        let arguments = &signal.link_signature().expanded.uniforms;
        for argument in arguments.iter().filter(|a| a.default.is_none()) {
            assert!(
                known.iter().any(|known| argument.id == known.into()),
                "the signal reads {}, which is not one of the scene's starts",
                argument.id
            );
        }
        Self {
            signal,
            starts,
            sampled: Vec::new(),
            image: None,
        }
    }

    /// Add a window of sampled audio at `rate` source samples each second,
    /// whose clips the application presents after the sinks start. One row
    /// program serves every presentation.
    ///
    /// # Panics
    /// Panics if `rate` is 2²⁴ or more, where an `f32` no longer counts it.
    #[must_use]
    pub fn sampled_window(&mut self, rate: NonZeroU32) -> SampledWindow {
        assert!(
            self.image.is_none(),
            "add samples before linking the signal"
        );
        let (input, field, window) = sampled::Input::new(rate);
        self.signal = self.signal.add(&field);
        self.sampled.push(input);
        window
    }

    /// The signal and its initial pull size for build-time compilation.
    #[must_use]
    pub fn signal(&self) -> (Lattice, &Kernel) {
        (Lattice::index(BLOCK_SAMPLES), &self.signal)
    }

    /// Extract the signal, for a build whose host cannot afford to.
    #[must_use]
    pub fn export(&self) -> Vec<u8> {
        let mut image = Vec::new();
        Lattice::export_row(&self.signal, BLOCK_SAMPLES as u32, &mut image);
        image
    }

    /// Link the extraction a build of this same scene exported.
    #[must_use]
    pub fn with_image(self, image: &'static [u8]) -> Self {
        Self {
            image: Some(image),
            ..self
        }
    }

    /// Compile for a sink that draws `rate` samples each second.
    ///
    /// # Panics
    /// Panics if the signal cannot be compiled, or was not the one exported.
    #[must_use]
    pub fn prepare(&self, rate: NonZeroU32) -> AudioTarget {
        let (grid, field) = self.signal();
        let signal = match self.image {
            Some(image) => Lattice::compile_row(field, BLOCK_SAMPLES as u32, Some(image)),
            None => grid.compile(field),
        };
        let mut arguments = signal.block();
        start::set_rate(&mut arguments, rate);
        let sampled = self
            .sampled
            .iter()
            .map(|input| input.receiver(&mut arguments, rate))
            .collect();
        AudioTarget {
            signal,
            arguments,
            players: self.starts.iter().cloned().map(Player::new).collect(),
            inputs: Vec::with_capacity(self.sampled.len()),
            sampled,
            rate,
            opened: None,
            cursor: 0,
        }
    }
}

/// A block held samples that are not numbers. They were drawn as silence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NotANumber;

impl std::fmt::Display for NotANumber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the audio signal is not a number")
    }
}

/// One pull: the device's clock at its first sample.
#[derive(Clone, Copy)]
struct Span {
    clock: Clock,
    /// When the sink's first sample was heard.
    opened: Moment,
}

/// A sink's side of one [`Start`].
struct Player {
    input: start::Input,
    request: slot::Request,
    /// The serial of the last start reached.
    begun: u64,
    /// This sink's sample at local time zero, or none while stopped. A sound
    /// that began before the sink opened has a negative one.
    origin: Option<i64>,
}

impl Player {
    fn new(input: start::Input) -> Self {
        Self {
            input,
            request: slot::Request::NONE,
            begun: 0,
            origin: None,
        }
    }

    fn read(&mut self) {
        if let Some(request) = self.input.latest() {
            self.request = request;
        }
    }

    /// Begin what is due by `cursor`, the next sample to be drawn. Returns the
    /// sample at which the next start falls, if one is waiting.
    fn advance(&mut self, span: Span, cursor: i64) -> Option<i64> {
        for start in [self.request.before, self.request.latest] {
            if start.serial <= self.begun {
                continue;
            }
            let due = span.clock.sample_at(start.at);
            if due > cursor {
                return Some(due);
            }
            self.begun = start.serial;
            // A sink has not missed a start from before it opened. It joins
            // the sound wherever that has got to.
            let first = if start.at < span.opened {
                due
            } else {
                self.input.first(due, cursor)
            };
            self.origin = (start.state == slot::State::Playing).then_some(first);
        }
        None
    }
}

/// One sink's compiled view of a scene, pulled by a device or offline.
pub struct AudioTarget {
    pub(crate) signal: Manifold,
    arguments: UniformBlock,
    players: Vec<Player>,
    sampled: Vec<sampled::Receiver>,
    /// The sampled windows' rows for the next block, kept to reuse its room.
    inputs: Vec<DiscreteArgument>,
    rate: NonZeroU32,
    /// When the sink's first sample was heard.
    opened: Option<Moment>,
    cursor: i64,
}

impl AudioTarget {
    /// Fill the next mono block, whose first sample is heard at `heard`.
    ///
    /// # Panics
    /// Panics if the signal is not a number.
    pub fn render(&mut self, heard: Instant, output: &mut [f32]) {
        self.render_frames(heard.into(), output, 1)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// Fill `output` for a device, which has to be given something to play
    /// whatever the signal is. A callback cannot unwind into the system that
    /// called it, so a bad sample is an error here and not a panic.
    pub(crate) fn render_frames(
        &mut self,
        heard: Moment,
        output: &mut [f32],
        channels: usize,
    ) -> Result<(), NotANumber> {
        assert!(
            channels > 0 && output.len().is_multiple_of(channels),
            "incomplete audio frame"
        );
        for player in &mut self.players {
            player.read();
        }
        for port in &mut self.sampled {
            port.accept(self.cursor);
        }
        let span = Span {
            clock: Clock {
                sample: self.cursor,
                heard,
                rate: self.rate,
            },
            opened: *self.opened.get_or_insert(heard),
        };
        let mut drawn = Ok(());
        let mut frames = output.chunks_exact_mut(channels);
        while frames.len() > 0 {
            let mut scratch = [0.; BLOCK_SAMPLES];
            let count = self.set_times(span, frames.len().min(BLOCK_SAMPLES));
            let samples = &mut scratch[..count];
            // Dropping the bound signal before the next block is what lets
            // the arguments be set in place.
            let bound = self.signal.with_uniforms(&self.arguments);
            Lattice::from_buffer(
                pixelflow_core::IndexRange::new(0, 0, samples.len(), 1),
                samples,
            )
            .collapse(&bound);
            for (&mut sample, frame) in samples.iter_mut().zip(&mut frames) {
                if sample.is_nan() {
                    drawn = Err(NotANumber);
                    frame.fill(0.);
                    continue;
                }
                frame.fill(sample.clamp(-1., 1.));
            }
            self.cursor = self
                .cursor
                .checked_add(count as i64)
                .expect("audio clock overflow");
        }
        drawn
    }

    /// Set every start's time at the cursor. Returns how many samples, up to
    /// `limit`, follow before one of those times has to be set again.
    fn set_times(&mut self, span: Span, limit: usize) -> usize {
        let mut count = limit;
        for player in &mut self.players {
            let next = player.advance(span, self.cursor);
            if let Some(ahead) = next.and_then(|due| usize::try_from(due - self.cursor).ok()) {
                count = count.min(ahead);
            }
            let elapsed = player.origin.map(|origin| self.cursor - origin);
            let same = player.input.set(&mut self.arguments, elapsed, self.rate);
            count = count.min(same);
        }
        if self.sampled.is_empty() {
            return count;
        }
        self.inputs.clear();
        for port in &mut self.sampled {
            let span = self.cursor
                ..self.cursor + i64::try_from(count).expect("a pull past the device clock");
            count = port.set(&mut self.arguments, &mut self.inputs, span);
        }
        self.signal.set_inputs(&self.inputs);
        count
    }
}
