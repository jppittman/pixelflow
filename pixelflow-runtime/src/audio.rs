//! Finite and periodic sound fields, played on tracks and sampled by sinks.
//!
//! X is seconds since the sound started. A start is a point in absolute time,
//! and each sink works out which of its own samples is heard then. So any
//! number of sinks can play one scene, and none of them changes another.
//!
//! Send [`CreateSink`](crate::api::public::AppManagement::CreateSink) to play a
//! scene on a device, or use [`AudioScene::prepare`] to render it offline.
//! Bind sounds and create tracks first. A track accepts any sound from its
//! scene.
//!
//! ```
//! use pixelflow_core::Kernel;
//! use pixelflow_runtime::audio::AudioScene;
//! use std::time::{Duration, Instant};
//! let mut scene = AudioScene::default();
//! let track = scene.track();
//! let ramp = scene.bind(Kernel::x().periodic_x(0.5), ..);
//! let mut target = scene.prepare(8.try_into().unwrap());
//!
//! let start = Instant::now();
//! track.play_at(ramp, start);
//! track.stop_at(start + Duration::from_millis(375));
//! let mut output = [0.; 4];
//! target.render(start, &mut output);
//! assert_eq!(output, [0., 0.125, 0.25, 0.]);
//! ```

use actor_scheduler::{mealy::PortTarget, spsc::TrySendError};
pub(crate) mod backend;
mod domain;
mod slot;
pub(crate) mod timeline;
pub use domain::AudioDomain;
use domain::SampleDomain;
use pixelflow_core::{Kernel, Lattice, Manifold};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use timeline::{Clock, Moment};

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
/// A track is a function of absolute time, whatever is listening. So playing
/// never waits for a sink, never fails, and is heard by every sink that has
/// the scene open.
///
/// A sink may already have drawn past a start when it learns of it. It then
/// plays a finite sound whole from its next sample, and joins a repeating one
/// in phase. Playing ahead of time with [`play_at`](Self::play_at) is exact.
/// A sink opened after a start joins the sound wherever it has got to.
///
/// A track holds what it is playing and one start after that.
pub struct Track {
    scene: NonZeroUsize,
    slot: slot::Writer,
}

impl PortTarget<Sound> for Track {
    fn try_deliver(&self, sound: Sound) -> Result<(), TrySendError<Sound>> {
        self.play(sound);
        Ok(())
    }
}

impl Track {
    /// Play `sound` from now, in place of whatever was playing. Playing the
    /// same sound restarts it.
    ///
    /// # Panics
    /// Panics if the sound belongs to another scene.
    pub fn play(&self, sound: Sound) {
        self.play_at(sound, Instant::now());
    }

    /// Play `sound` from `at`. It takes the place of any start due after
    /// `at`, and what is playing carries on until then.
    ///
    /// # Panics
    /// Panics if the sound belongs to another scene.
    pub fn play_at(&self, sound: Sound, at: Instant) {
        assert!(
            sound.0.is_none_or(|(scene, _)| scene == self.scene),
            "sound belongs to a different audio scene"
        );
        self.slot
            .start(sound.0.map(|(_, index)| index), Moment::from(at));
    }

    /// Fall silent from now. The track can play again.
    pub fn stop(&self) {
        self.stop_at(Instant::now());
    }

    /// Fall silent from `at`.
    pub fn stop_at(&self, at: Instant) {
        self.play_at(Sound::ZERO, at);
    }
}

/// A sound paired with its own track for repeated triggers.
pub struct Cue {
    track: Track,
    sound: Sound,
}
impl Cue {
    /// Start or restart this sound now.
    pub fn play(&self) {
        self.play_at(Instant::now());
    }

    /// Start or restart this sound at `at`.
    pub fn play_at(&self, at: Instant) {
        self.track.play_at(self.sound, at);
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

/// Sounds and the tracks that play them. Any number of sinks may sample it.
pub struct AudioScene {
    id: NonZeroUsize,
    sources: Vec<Source>,
    image: Option<&'static [u8]>,
    tracks: Vec<slot::Reader>,
}

impl std::fmt::Debug for AudioScene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioScene")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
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
            tracks: Vec::new(),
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
        self.tracks.push(reader);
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

    /// Compile for a sink at its rate. The lattice may tabulate a proven cycle.
    ///
    /// # Panics
    /// If a nonperiodic field exceeds 2²⁴ samples or a kernel cannot be prepared.
    #[must_use]
    pub fn prepare(&self, sample_rate: NonZeroU32) -> AudioTarget {
        let mut image = self.image;
        let sounds = self
            .sources
            .iter()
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
                        let mut prepare = |field: &Kernel| {
                            let (field, period) = Lattice::compile_x(
                                field,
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
                            gain: gain.as_ref().map(prepare),
                        }
                    }
                    Source::Loop(samples) => {
                        let (field, traversal) = Lattice::compile_resampled(
                            samples,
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
            players: self.tracks.iter().cloned().map(Player::new).collect(),
            rate: sample_rate,
            opened: None,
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
    /// This sink's sample at the sound's local time zero. A sound that began
    /// before the sink opened has a negative one.
    origin: i64,
}

/// A sink's side of one [`Track`].
struct Player {
    slot: slot::Reader,
    request: slot::Request,
    /// The serial of the last start reached.
    begun: u64,
    current: Option<Playback>,
}

impl Player {
    fn new(slot: slot::Reader) -> Self {
        Self {
            slot,
            request: slot::Request::NONE,
            begun: 0,
            current: None,
        }
    }

    fn read(&mut self) {
        if let Some(request) = self.slot.latest() {
            self.request = request;
        }
    }

    fn mix_into(&mut self, sounds: &[Prepared], span: Span, mix: &mut [f32]) {
        let Span {
            clock,
            cursor,
            opened,
        } = span;
        let mut done = 0;
        for start in [self.request.before, self.request.latest] {
            if start.serial <= self.begun {
                continue;
            }
            let position = cursor + done as i64;
            let due = clock.sample_at(start.at);
            let Some(next) = usize::try_from(due.max(position) - cursor)
                .ok()
                .filter(|&next| next < mix.len())
            else {
                break;
            };
            self.sustain(sounds, position, &mut mix[done..next]);
            self.begun = start.serial;
            self.current = start.sound.map(|index| Playback {
                index,
                origin: if start.at < opened {
                    due
                } else {
                    sounds[index].origin(due, cursor + next as i64)
                },
            });
            done = next;
        }
        self.sustain(sounds, cursor + done as i64, &mut mix[done..]);
    }

    /// Mix what is already playing.
    fn sustain(&mut self, sounds: &[Prepared], cursor: i64, mix: &mut [f32]) {
        let Some(Playback { index, origin }) = self.current else {
            return;
        };
        let sound = &sounds[index];
        let offset = u64::try_from(cursor - origin).expect("sound begins after its start");
        let end = sound.signal.domain.support.end;
        if offset < end {
            sound.cover(sound.signal.domain.restrict(offset, mix.len()), mix);
        }
        if offset.saturating_add(mix.len() as u64) >= end {
            self.current = None;
        }
    }
}

/// A block of a pull, starting at sample `cursor`.
#[derive(Clone, Copy)]
struct Span {
    clock: Clock,
    cursor: i64,
    /// When the sink's first sample was heard. It has not missed a start from
    /// before that, and joins the sound wherever it has got to.
    opened: Moment,
}

impl Prepared {
    /// Local time zero for a start due at sample `due`, reached at `next`.
    ///
    /// They differ when the sink had already drawn past the start. A repeating
    /// sound keeps its phase, because staying on the beat is what it is for.
    /// A finite one is late instead, because half of it is worse.
    fn origin(&self, due: i64, next: i64) -> i64 {
        let repeats = self.signal.domain.support.end == u64::MAX;
        if repeats { due } else { next }
    }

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

/// One sink's prepared view of a scene, pulled by a device or offline.
pub struct AudioTarget {
    sounds: Vec<Prepared>,
    players: Vec<Player>,
    rate: NonZeroU32,
    opened: Option<Moment>,
    cursor: i64,
}

impl AudioTarget {
    /// Fill the next mono block, whose first sample is heard at `heard`.
    /// The sum of all tracks is clipped to `[-1, 1]`.
    pub fn render(&mut self, heard: Instant, output: &mut [f32]) {
        self.render_frames(heard.into(), output, 1);
    }

    pub(crate) fn render_frames(&mut self, heard: Moment, output: &mut [f32], channels: usize) {
        assert!(
            channels > 0 && output.len().is_multiple_of(channels),
            "incomplete audio frame"
        );
        for player in &mut self.players {
            player.read();
        }
        let clock = Clock {
            sample: self.cursor,
            heard,
            rate: self.rate,
        };
        let opened = *self.opened.get_or_insert(heard);
        // Scratch capacity bounds memory, never the request or a start.
        for block in output.chunks_mut(MIX_SAMPLES * channels) {
            let mut scratch = [0.; MIX_SAMPLES];
            let mix = &mut scratch[..block.len() / channels];
            let span = Span {
                clock,
                cursor: self.cursor,
                opened,
            };
            for player in &mut self.players {
                player.mix_into(&self.sounds, span, mix);
            }
            for (frame, &sample) in block.chunks_exact_mut(channels).zip(mix.iter()) {
                frame.fill(sample.clamp(-1.0, 1.0));
            }
            self.cursor = self
                .cursor
                .checked_add(mix.len() as i64)
                .expect("audio clock overflow");
        }
    }
}
