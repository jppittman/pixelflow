//! Finite and periodic sound fields sampled on the output device's clock.
//! X is elapsed time in seconds. Each track replaces its field at the next
//! block boundary. Video frame requests never advance the audio clock.
//!
//! Pass the scene to `EngineTroupe::play_with_audio` with the `audio` feature
//! enabled, or use [AudioScene::prepare] for offline rendering. Native Linux
//! builds with audio require ALSA development headers.
//!
//! Bind sounds and create tracks before preparing the device. A track
//! accepts any sound from this scene.
//!
//! ```
//! use pixelflow_core::Kernel;
//! use pixelflow_runtime::audio::AudioScene;
//! let mut scene = AudioScene::default();
//! let track = scene.track();
//! let field = scene.bind(Kernel::x().periodic_x(0.5), ..);
//! let mut target = scene.prepare(8.try_into().unwrap());
//! track.play(field).unwrap();
//! let mut output = [0.; 2];
//! target.render(&mut output);
//! assert_eq!(output, [0., 0.125]);
//! track.stop().unwrap();
//! target.render(&mut output);
//! assert_eq!(output, [0., 0.]);
//! ```

use actor_scheduler::{HandlerError, mealy::PortTarget, spsc::TrySendError};
pub(crate) mod backend;
mod domain;
mod slot;
pub use domain::AudioDomain;
use domain::SampleDomain;
use pixelflow_core::{Kernel, Lattice, Manifold};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};

const MIX_SAMPLES: usize = 256;

/// A bound field in one audio scene. The driver owns its prepared storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sound(Option<(NonZeroUsize, usize)>);

impl Sound {
    /// The constant zero field. Valid on every track, with no traversal.
    const ZERO: Self = Self(None);
}

/// One line of a scene's mix, playing at most one sound at a time.
///
/// A track holds only the latest sound asked of it, so playing never
/// waits for the device and is never refused because it is behind.
pub struct Track {
    scene: NonZeroUsize,
    slot: slot::Writer,
}

impl PortTarget<Sound> for Track {
    fn try_deliver(&self, sound: Sound) -> Result<(), TrySendError<Sound>> {
        assert!(
            sound.0.is_none_or(|(scene, _)| scene == self.scene),
            "sound belongs to a different audio scene"
        );
        if self.slot.is_abandoned() {
            return Err(TrySendError::Disconnected(sound));
        }
        self.slot.replace(sound.0.map(|(_, index)| index));
        Ok(())
    }
}

impl Track {
    /// Play `sound` from the next device pull, in place of whatever was
    /// playing. Playing the same sound restarts it. The last request made
    /// before a pull wins.
    ///
    /// # Errors
    /// Returns an error when the device has gone away.
    ///
    /// # Panics
    /// Panics if the sound belongs to another scene.
    pub fn play(&self, sound: Sound) -> Result<(), HandlerError> {
        self.try_deliver(sound)
            .map_err(|e| HandlerError::new(format!("audio track: {e:?}")))
    }

    /// Fall silent from the next device pull. The track can play again.
    ///
    /// # Errors
    /// Returns an error when the device has gone away.
    pub fn stop(&self) -> Result<(), HandlerError> {
        self.play(Sound::ZERO)
    }
}

/// A sound paired with its own track for repeated triggers.
pub struct Cue {
    track: Track,
    sound: Sound,
}
impl Cue {
    /// Start or restart this sound at the next device pull.
    ///
    /// # Errors
    /// Returns an error if the device has gone away.
    pub fn play(&self) -> Result<(), HandlerError> {
        self.track.play(self.sound)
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

/// Sounds are prepared once and may be played on independent tracks.
pub struct AudioScene {
    id: NonZeroUsize,
    sources: Vec<Source>,
    image: Option<&'static [u8]>,
    players: Vec<Player>,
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
            players: Vec::new(),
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

    /// Create an initially silent track. Its last sound survives a
    /// dropped `Track`, just as a triggered cue can finish after app exit.
    #[must_use]
    pub fn track(&mut self) -> Track {
        let (writer, reader) = slot::slot();
        self.players.push(Player {
            slot: reader,
            observed: slot::Request::NONE,
            current: None,
        });
        Track {
            scene: self.id,
            slot: writer,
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

    /// Bind a field and dedicate a track to it.
    #[must_use = "keep the cue to trigger this sound"]
    pub fn add(&mut self, field: Kernel, domain: impl Into<AudioDomain>) -> Cue {
        let sound = self.bind(field, domain);
        Cue {
            track: self.track(),
            sound,
        }
    }

    /// Create a finite cue that ducks all tracks created before it.
    ///
    /// At each sample the mixer replaces the accumulated value with
    /// `gain(t) * mix + field(t)`. Both fields start at local time zero on
    /// each play. Later tracks mix normally. A silent overlay still ducks.
    /// When the duration ends, earlier tracks continue at their current phase.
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
            track: self.track(),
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
            players: self.players,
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

/// A device's side of one [`Track`].
struct Player {
    slot: slot::Reader,
    observed: slot::Request,
    current: Option<Playback>,
}

impl Player {
    fn accept(&mut self, cursor: u64) {
        let Some(request) = self.slot.latest() else {
            return;
        };
        if request.serial == self.observed.serial {
            return;
        }
        self.observed = request;
        self.current = request.sound.map(|index| Playback {
            index,
            origin: cursor,
        });
    }

    fn mix_into(&mut self, sounds: &[Prepared], cursor: u64, mix: &mut [f32]) {
        let Some(Playback { index, origin }) = self.current else {
            return;
        };
        let sound = &sounds[index];
        let range = sound.signal.domain.restrict(cursor - origin, mix.len());
        let ended = range.end == sound.signal.domain.support.end;
        sound.cover(range, mix);
        if ended {
            self.current = None;
        }
    }
}

impl Prepared {
    /// Replace what is beneath by `gain * mix + field` over `range` of this
    /// sound's local time, which starts at the first sample of `mix`.
    fn cover(&self, range: std::ops::Range<u64>, mix: &mut [f32]) {
        let mut scratch = [0.; MIX_SAMPLES];
        let samples = &mut scratch[..(range.end - range.start) as usize];
        if let Some(gain) = &self.gain {
            gain.pull(range.start, samples);
            for (dst, gain) in mix.iter_mut().zip(samples.iter()) {
                assert!((0.0..=1.0).contains(gain), "overlay gain outside [0, 1]");
                *dst *= gain;
            }
        }
        self.signal.pull(range.start, samples);
        for (dst, sample) in mix.iter_mut().zip(samples.iter()) {
            assert!((-1.0..=1.0).contains(sample), "audio field outside [-1, 1]");
            *dst += sample;
        }
    }
}

impl Signal {
    fn pull(&self, offset: u64, samples: &mut [f32]) {
        Lattice::collapse_periodic(&self.field, self.domain.traversal, offset, samples);
    }
}

/// A prepared audio scene, pulled by a device or offline renderer.
pub struct AudioTarget {
    sounds: Vec<Prepared>,
    players: Vec<Player>,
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
        for player in &mut self.players {
            player.accept(self.cursor);
        }
        // Scratch capacity bounds memory, never the request or the cue boundary.
        for block in output.chunks_mut(MIX_SAMPLES * channels) {
            let mut scratch = [0.; MIX_SAMPLES];
            let mix = &mut scratch[..block.len() / channels];
            for player in &mut self.players {
                player.mix_into(&self.sounds, self.cursor, mix);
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
