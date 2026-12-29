//! Finite and periodic sound fields sampled on the output device's clock.
//! X is elapsed time in seconds. Each window replaces its field at the next
//! block boundary. Video frame requests never advance the audio clock.
//!
//! Pass the scene to `EngineTroupe::play_with_audio` with the `audio` feature
//! enabled, or use [AudioScene::prepare] for offline rendering. Native Linux
//! builds with audio require ALSA development headers.
//!
//! Bind sounds and create windows before preparing the device. A window
//! accepts any sound from this scene, including the universal zero field.
//!
//! ```
//! use pixelflow_core::Kernel;
//! use pixelflow_runtime::audio::{AudioScene, Sound};
//! let mut scene = AudioScene::default();
//! let window = scene.window();
//! let field = scene.bind(Kernel::x().periodic_x(0.5), ..);
//! let mut target = scene.prepare(8.try_into().unwrap());
//! window.present(field).unwrap();
//! let mut output = [0.; 2];
//! target.render(&mut output);
//! assert_eq!(output, [0., 0.125]);
//! window.present(Sound::ZERO).unwrap();
//! target.render(&mut output);
//! assert_eq!(output, [0., 0.]);
//! ```

use actor_scheduler::spsc::{SpscReceiver, SpscSender, spsc_channel};
use actor_scheduler::{HandlerError, mealy::PortTarget, spsc::TrySendError};
pub(crate) mod backend;
mod domain;
mod sampled;
pub use domain::AudioDomain;
use domain::SampleDomain;
use pixelflow_core::{Kernel, Lattice, Manifold};
pub use sampled::SampledWindow;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const PENDING_PRESENTATIONS: usize = 16;
const MIX_SAMPLES: usize = 256;

/// A bound field in one audio scene. The driver owns its prepared storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sound(Option<(NonZeroUsize, usize)>);

impl Sound {
    /// The constant zero field. Valid on every window, with no traversal.
    pub const ZERO: Self = Self(None);
}

/// Single-producer destination for ordered replacements on the device clock.
pub struct AudioWindow {
    scene: NonZeroUsize,
    tx: SpscSender<Presentation>,
    generation: Arc<AtomicUsize>,
}

struct Presentation {
    sound: Sound,
    generation: usize,
}

impl PortTarget<Sound> for AudioWindow {
    fn try_deliver(&self, sound: Sound) -> Result<(), TrySendError<Sound>> {
        assert!(
            sound.0.is_none_or(|(scene, _)| scene == self.scene),
            "sound belongs to a different audio scene"
        );
        let presentation = Presentation {
            sound,
            generation: self.generation.load(Ordering::Relaxed),
        };
        self.tx.try_send(presentation).map_err(|err| match err {
            TrySendError::Full(p) => TrySendError::Full(p.sound),
            TrySendError::Disconnected(p) => TrySendError::Disconnected(p.sound),
        })
    }
}

impl AudioWindow {
    /// Replace this window at the next device pull. Presenting the same
    /// sound restarts it. Present [Sound::ZERO] to stop without closing.
    /// The last sound queued before a pull wins.
    ///
    /// # Errors
    /// Returns an error when the inbox is full or the device has gone away.
    ///
    /// # Panics
    /// Panics if a nonzero sound belongs to another scene.
    pub fn present(&self, sound: Sound) -> Result<(), HandlerError> {
        self.try_deliver(sound)
            .map_err(|e| HandlerError::new(format!("audio presentation: {e:?}")))
    }
}

/// A sound paired with its own window for repeated triggers.
pub struct Cue {
    window: AudioWindow,
    sound: Sound,
}
impl Cue {
    /// Start or restart this sound at the next device pull.
    ///
    /// # Errors
    /// Returns an error if the window inbox is full or disconnected.
    pub fn play(&self) -> Result<(), HandlerError> {
        self.window.present(self.sound)
    }
}

enum Source {
    Continuous {
        field: Kernel,
        domain: AudioDomain,
        gain: Option<Kernel>,
    },
    Loop(pixelflow_core::DiscreteManifold),
}

/// Sounds are prepared once and may be presented on independent windows.
pub struct AudioScene {
    id: NonZeroUsize,
    sources: Vec<Source>,
    image: Option<&'static [u8]>,
    windows: Vec<Window>,
    sampled: Vec<sampled::Receiver>,
}

impl Default for AudioScene {
    fn default() -> Self {
        // Never recycle an index while an application may still hold a sound.
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        let id = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("audio scene identifiers exhausted");
        Self {
            id: NonZeroUsize::new(id).expect("zero audio scene identifier"),
            sources: Vec::new(),
            image: None,
            windows: Vec::new(),
            sampled: Vec::new(),
        }
    }
}

impl AudioScene {
    /// Extract all bound fields before the output clock is known.
    #[must_use]
    pub fn export(&self) -> Vec<u8> {
        let mut image = b"PFA1".to_vec();
        for source in &self.sources {
            let mut export =
                |field: &Kernel| Lattice::export_x(field, MIX_SAMPLES as u32, &mut image);
            match source {
                Source::Continuous { field, gain, .. } => {
                    export(field);
                    if let Some(gain) = gain {
                        export(gain);
                    }
                }
                Source::Loop(samples) => export(&samples.kernel()),
            }
        }
        image
    }

    /// Use the matching build's extracted fields at device preparation.
    #[must_use]
    pub fn with_image(mut self, bytes: &'static [u8]) -> Self {
        self.image = Some(bytes.strip_prefix(b"PFA1").expect("invalid audio image"));
        self
    }

    /// Create an initially silent window. Its last presentation survives
    /// a dropped sender, just as a triggered cue can finish after app exit.
    #[must_use]
    pub fn window(&mut self) -> AudioWindow {
        self.make_window(None)
    }

    /// Blend successive nonzero sounds on the device clock. Initial playback
    /// and explicit stops are immediate. During a blend the newest pending
    /// replacement starts at the exact sample where the blend completes.
    /// Use for ordinary tracks, not overlays that modify earlier windows.
    #[must_use]
    pub fn crossfade_window(&mut self, duration: std::time::Duration) -> AudioWindow {
        assert!(!duration.is_zero(), "empty crossfade");
        let one = Kernel::constant(1.);
        let t = Kernel::x()
            .mul(&Kernel::constant(duration.as_secs_f32().recip()))
            .min(&one);
        let ramps = [one.sub(&t), t]
            .map(|field| self.bind(field, duration).0.expect("nonzero transition").1);
        self.make_window(Some(ramps))
    }

    fn make_window(&mut self, ramp: Option<[usize; 2]>) -> AudioWindow {
        let (tx, inbox) = spsc_channel(PENDING_PRESENTATIONS);
        let generation = Arc::new(AtomicUsize::new(0));
        self.windows.push(Window {
            inbox,
            current: None,
            ramp,
            outgoing: None,
            pending: None,
            generation: generation.clone(),
            observed: 0,
        });
        AudioWindow {
            scene: self.id,
            tx,
            generation,
        }
    }

    /// Bind a kernel at Y = 0. The device supplies the sample rate.
    #[must_use]
    pub fn bind(&mut self, field: Kernel, domain: impl Into<AudioDomain>) -> Sound {
        let domain = domain.into();
        self.register(field, domain, None)
    }

    /// Repeat a sampled line with one second per row. The width is the
    /// source rate. Interpolation wraps across the final sample.
    #[must_use]
    pub fn bind_loop(&mut self, samples: pixelflow_core::DiscreteManifold) -> Sound {
        assert!(
            samples.width() > 0 && samples.height() > 0,
            "empty sampled loop"
        );
        self.push(Source::Loop(samples))
    }

    fn push(&mut self, source: Source) -> Sound {
        let index = self.sources.len();
        self.sources.push(source);
        Sound(Some((self.id, index)))
    }

    fn register(&mut self, field: Kernel, domain: AudioDomain, gain: Option<Kernel>) -> Sound {
        assert!(
            !matches!(domain,AudioDomain::Until(range) if range.end.is_zero()),
            "audio field needs positive duration"
        );
        if gain.is_none() && field.root().data().as_f32() == Some(0.) {
            return Sound::ZERO;
        }
        self.push(Source::Continuous {
            field,
            domain,
            gain,
        })
    }

    /// Bind a field and dedicate a window to it.
    #[must_use = "keep the cue to trigger this sound"]
    pub fn add(&mut self, field: Kernel, domain: impl Into<AudioDomain>) -> Cue {
        let sound = self.bind(field, domain);
        Cue {
            window: self.window(),
            sound,
        }
    }

    /// Create a finite cue that ducks all windows created before it.
    ///
    /// At each sample the mixer replaces the accumulated value with
    /// `gain(t) * mix + field(t)`. Both fields start at local time zero on
    /// each play. Later windows mix normally. A silent overlay still ducks.
    /// When the duration ends, earlier windows continue at their current phase.
    ///
    /// # Panics
    /// A zero duration panics at registration. Rendering panics if any sampled
    /// gain is outside the inclusive range 0 to 1.
    #[must_use = "keep the cue to trigger this sound"]
    pub fn add_overlay(
        &mut self,
        field: Kernel,
        duration: std::time::Duration,
        gain: Kernel,
    ) -> Cue {
        let domain = duration.into();
        let sound = self.register(field, domain, Some(gain));
        Cue {
            window: self.window(),
            sound,
        }
    }

    /// Compile at the device rate. The lattice may tabulate a proven cycle.
    ///
    /// # Panics
    /// If a nonperiodic field exceeds 2²⁴ samples or a kernel cannot be prepared.
    #[must_use]
    pub fn prepare(self, sample_rate: NonZeroU32) -> AudioTarget {
        let mut image = self.image;
        let sounds = self
            .sources
            .into_iter()
            .map(|source| {
                // Every shorter demand decomposes into powers of two.
                let regions = (0..MIX_SAMPLES.ilog2()).map(|shift| [1u32 << shift, 1]);
                let width = MIX_SAMPLES as u32;
                match source {
                    Source::Continuous {
                        field,
                        domain,
                        gain,
                    } => {
                        let mut prepare = |field: Kernel| {
                            let (field, period) = Lattice::compile_x(
                                &field,
                                sample_rate,
                                width,
                                regions.clone(),
                                image.as_mut(),
                            );
                            Signal {
                                field,
                                domain: domain.sample(sample_rate, period),
                            }
                        };
                        Prepared {
                            signal: prepare(field),
                            gain: gain.map(prepare),
                        }
                    }
                    Source::Loop(samples) => {
                        let (field, traversal) = Lattice::compile_resampled(
                            &samples,
                            sample_rate,
                            width,
                            regions,
                            image.as_mut(),
                        );
                        let domain = SampleDomain {
                            support: ..u64::MAX,
                            traversal,
                        };
                        Prepared {
                            signal: Signal { field, domain },
                            gain: None,
                        }
                    }
                }
            })
            .collect();
        assert!(
            image.is_none_or(|bytes| bytes.is_empty()),
            "trailing audio fields"
        );
        AudioTarget {
            sounds,
            windows: self.windows,
            sampled: self.sampled,
            cursor: 0,
        }
    }
}

struct Prepared {
    signal: Signal,
    gain: Option<Signal>,
}

struct Signal {
    field: Manifold,
    domain: SampleDomain,
}

struct Playback {
    index: usize,
    origin: u64,
}

struct Window {
    inbox: SpscReceiver<Presentation>,
    generation: Arc<AtomicUsize>,
    observed: usize,
    current: Option<Playback>,
    ramp: Option<[usize; 2]>,
    outgoing: Option<Playback>,
    pending: Option<usize>,
}

impl Window {
    fn accept(&mut self, cursor: u64) {
        // Snapshot the prefix once. A concurrent producer cannot extend this pull.
        let count = self.inbox.len();
        // Read the generation after the queue tail. If a new lease has
        // published, its creation necessarily precedes this observation.
        let generation = self.generation.load(Ordering::Acquire);
        if self.observed != generation {
            self.current = None;
            self.outgoing = None;
            self.pending = None;
            self.observed = generation;
        }
        for _ in 0..count {
            let presentation = self
                .inbox
                .try_recv()
                .expect("single consumer lost an audio presentation");
            if presentation.generation != generation {
                continue;
            }
            self.pending = presentation.sound.0.map(|(_, index)| index);
            if self.pending.is_none() {
                self.outgoing = None;
                self.current = None;
            }
        }
        self.begin_pending(cursor);
    }

    fn begin_pending(&mut self, cursor: u64) {
        if self.outgoing.is_none()
            && let Some(index) = self.pending.take()
        {
            let previous = self.current.replace(Playback {
                index,
                origin: cursor,
            });
            if self.ramp.is_some() {
                self.outgoing = previous;
            }
        }
    }

    fn mix_into(&mut self, sounds: &mut [Prepared], cursor: u64, mix: &mut [f32]) {
        // A queued replacement is due at an absolute sample, independent
        // of both device callbacks and scratch block boundaries.
        if self.pending.is_some() {
            let current = self
                .current
                .as_ref()
                .expect("pending without current sound");
            let [fall, _] = self.ramp.expect("pending without transition");
            let remaining = sounds[fall].signal.domain.support.end - (cursor - current.origin);
            if remaining <= mix.len() as u64 {
                let (first, rest) = mix.split_at_mut(remaining as usize);
                self.mix_span(sounds, cursor, first);
                let next = cursor.checked_add(remaining).expect("audio clock overflow");
                self.begin_pending(next);
                if !rest.is_empty() {
                    self.mix_span(sounds, next, rest);
                }
                return;
            }
        }
        self.mix_span(sounds, cursor, mix);
    }

    fn mix_span(&mut self, sounds: &mut [Prepared], cursor: u64, mix: &mut [f32]) {
        let Some(Playback { index, origin }) = self.current else {
            return;
        };
        let offset = cursor - origin;
        let mut levels = [1.; MIX_SAMPLES];
        if let Some(previous) = &self.outgoing {
            let [fall, rise] = self.ramp.expect("missing blend fields");
            let ramp = &sounds[fall].signal;
            let range = ramp.domain.restrict(offset, mix.len());
            let count = (range.end - offset) as usize;
            let done = range.end == ramp.domain.support.end;
            ramp.pull(offset, &mut levels[..count]);
            let old = &mut sounds[previous.index];
            let elapsed = cursor - previous.origin;
            if elapsed < old.signal.domain.support.end {
                let tail = old.signal.domain.restrict(elapsed, count);
                old.mix_into(tail, mix, &levels);
            }
            sounds[rise].signal.pull(offset, &mut levels[..count]);
            if done {
                self.outgoing = None;
            }
        }
        let sound = &mut sounds[index];
        let end = sound.signal.domain.support.end;
        if offset < end {
            let range = sound.signal.domain.restrict(offset, mix.len());
            sound.mix_into(range, mix, &levels);
        }
        // A short incoming cue may end while the previous track still fades.
        if self.outgoing.is_none() && offset.saturating_add(mix.len() as u64) >= end {
            self.current = None;
        }
    }
}

impl Signal {
    fn pull(&self, offset: u64, samples: &mut [f32]) {
        Lattice::collapse_periodic(&self.field, self.domain.traversal, offset, samples);
    }
}

impl Prepared {
    fn mix_into(&mut self, range: std::ops::Range<u64>, mix: &mut [f32], levels: &[f32]) {
        let mut scratch = [0.; MIX_SAMPLES];
        let samples = &mut scratch[..(range.end - range.start) as usize];
        if let Some(gain) = &mut self.gain {
            gain.pull(range.start, samples);
            for (dst, &level) in mix.iter_mut().zip(samples.iter()) {
                assert!((0.0..=1.0).contains(&level), "overlay gain outside [0, 1]");
                *dst *= level;
            }
        }
        self.signal.pull(range.start, samples);
        for ((dst, &sample), level) in mix.iter_mut().zip(samples.iter()).zip(levels) {
            assert!(
                (-1.0..=1.0).contains(&sample),
                "audio field outside [-1, 1]"
            );
            *dst += sample * level;
        }
    }
}

/// A prepared audio scene, pulled by a device or offline renderer.
pub struct AudioTarget {
    sounds: Vec<Prepared>,
    windows: Vec<Window>,
    sampled: Vec<sampled::Receiver>,
    cursor: u64,
}

impl AudioTarget {
    /// Absolute sample frame at the start of the next device request.
    #[must_use]
    pub fn cursor(&self) -> u64 {
        self.cursor
    }

    /// Fill the next mono block, clipping the sum after mixing all voices.
    pub fn render(&mut self, output: &mut [f32]) {
        self.render_frames(output, 1, |v| v);
    }

    pub(crate) fn render_frames<T: Copy>(
        &mut self,
        output: &mut [T],
        channels: usize,
        convert: impl Fn(f32) -> T,
    ) {
        assert!(
            channels > 0 && output.len().is_multiple_of(channels),
            "incomplete audio frame"
        );
        if output.is_empty() {
            return;
        }
        for window in &mut self.windows {
            window.accept(self.cursor);
        }
        for port in &mut self.sampled {
            port.accept(self.cursor, &mut self.sounds);
        }
        // Scratch capacity bounds memory, never the request or the cue boundary.
        for block in output.chunks_mut(MIX_SAMPLES * channels) {
            let mut scratch = [0.; MIX_SAMPLES];
            let mix = &mut scratch[..block.len() / channels];
            for window in &mut self.windows {
                window.mix_into(&mut self.sounds, self.cursor, mix);
            }
            for port in &mut self.sampled {
                port.mix(self.cursor, &mut self.sounds, mix);
            }
            for (frame, &sample) in block.chunks_exact_mut(channels).zip(mix.iter()) {
                frame.fill(convert(sample.clamp(-1.0, 1.0)));
            }
            self.cursor = self
                .cursor
                .checked_add(mix.len() as u64)
                .expect("audio clock overflow");
        }
    }
}
