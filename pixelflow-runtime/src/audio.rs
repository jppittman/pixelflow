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
mod management;
pub use domain::AudioDomain;
use domain::SampleDomain;
pub(crate) use management::AudioWindows;
pub use management::{AudioManagement, WindowError, WindowGrant, WindowLease};
use pixelflow_core::{IndexRange, Kernel, Lattice, Manifold};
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
    fn retire(&self) {
        self.generation
            .try_update(Ordering::Release, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("audio generation overflow");
    }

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

struct Source {
    gain: Option<Kernel>,
    field: Kernel,
    domain: AudioDomain,
}

/// Sounds are prepared once and may be presented on independent windows.
pub struct AudioScene {
    id: NonZeroUsize,
    sources: Vec<Source>,
    image: Option<&'static [u8]>,
    windows: Vec<Window>,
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
        }
    }
}

impl AudioScene {
    /// Extract all bound fields before the output clock is known.
    #[must_use]
    pub fn export(&self) -> Vec<u8> {
        let mut image = b"PFA1".to_vec();
        for source in &self.sources {
            Lattice::export_x(&source.field, MIX_SAMPLES as u32, &mut image);
            if let Some(gain) = &source.gain {
                Lattice::export_x(gain, MIX_SAMPLES as u32, &mut image);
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
        let (tx, inbox) = spsc_channel(PENDING_PRESENTATIONS);
        let generation = Arc::new(AtomicUsize::new(0));
        self.windows.push(Window {
            inbox,
            current: None,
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

    fn register(&mut self, field: Kernel, domain: AudioDomain, gain: Option<Kernel>) -> Sound {
        assert!(
            !matches!(domain,AudioDomain::Until(range) if range.end.is_zero()),
            "audio field needs positive duration"
        );
        if gain.is_none() && field.root().data().as_f32() == Some(0.) {
            return Sound::ZERO;
        }
        let index = self.sources.len();
        self.sources.push(Source {
            field,
            domain,
            gain,
        });
        Sound(Some((self.id, index)))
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
                let mut prepare = |field: Kernel| {
                    let (field, period) = prepare_field(&field, sample_rate, image.as_mut());
                    Signal {
                        field,
                        domain: source.domain.sample(sample_rate, period),
                    }
                };
                Prepared {
                    signal: prepare(source.field),
                    gain: source.gain.map(prepare),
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
            cursor: 0,
        }
    }
}

fn prepare_field(
    field: &Kernel,
    rate: NonZeroU32,
    image: Option<&mut &[u8]>,
) -> (Manifold, Option<usize>) {
    // Each shorter pull decomposes into distinct powers of two.
    let regions = (0..MIX_SAMPLES.ilog2()).map(|shift| [1u32 << shift, 1]);
    Lattice::compile_x(field, rate, MIX_SAMPLES as u32, regions, image)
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
            self.current = presentation.sound.0.map(|(_, index)| Playback {
                index,
                origin: cursor,
            });
        }
    }

    fn mix_into(&mut self, sounds: &mut [Prepared], cursor: u64, mix: &mut [f32]) {
        let Some(Playback { index, origin }) = self.current else {
            return;
        };
        let sound = &mut sounds[index];
        let offset = cursor - origin;
        let range = sound.signal.domain.restrict(offset, mix.len());
        let finished = range.end == sound.signal.domain.support.end;
        sound.mix_into(range, mix);
        if finished {
            self.current = None;
        }
    }
}

impl Signal {
    fn pull(&mut self, offset: u64, samples: &mut [f32]) {
        let mut x = (offset % self.domain.traversal.width() as u64) as usize;
        let mut remaining = &mut samples[..];
        while !remaining.is_empty() {
            let pull = IndexRange::new(x, 0, remaining.len(), 1);
            let region = pull.intersect(&self.domain.traversal);
            let (out, rest) = remaining.split_at_mut(region.width());
            Lattice::from_buffer(region, out).collapse(&self.field);
            remaining = rest;
            x += region.width();
            if self.domain.traversal.width() == x {
                x = 0;
            }
        }
    }
}

impl Prepared {
    fn mix_into(&mut self, range: std::ops::Range<u64>, mix: &mut [f32]) {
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
        for (dst, &sample) in mix.iter_mut().zip(samples.iter()) {
            assert!(
                (-1.0..=1.0).contains(&sample),
                "audio field outside [-1, 1]"
            );
            *dst += sample;
        }
    }
}

/// A prepared audio scene, pulled by a device or offline renderer.
pub struct AudioTarget {
    sounds: Vec<Prepared>,
    windows: Vec<Window>,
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

    fn render_frames<T: Copy>(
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
        // Scratch capacity bounds memory, never the request or the cue boundary.
        for block in output.chunks_mut(MIX_SAMPLES * channels) {
            let mut scratch = [0.; MIX_SAMPLES];
            let mix = &mut scratch[..block.len() / channels];
            for window in &mut self.windows {
                window.mix_into(&mut self.sounds, self.cursor, mix);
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
