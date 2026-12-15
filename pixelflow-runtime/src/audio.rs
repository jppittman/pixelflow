//! Finite and periodic sound fields sampled on the output device's clock.
//! X is elapsed time in seconds. A cue starts a fresh traversal at the next
//! block boundary. Video frame requests never advance the audio clock.
//!
//! Pass the scene to `EngineTroupe::play_with_audio` with the `audio` feature
//! enabled, or use [AudioScene::prepare] for offline rendering. Native Linux
//! builds with audio require ALSA development headers.

use actor_scheduler::HandlerError;
use actor_scheduler::spsc::{SpscReceiver, SpscSender, TryRecvError, spsc_channel};
pub mod backend;
use backend::Field;
use std::num::NonZeroU32;
use std::time::Duration;

trait SoundField {
    type Line: SampleLine;
    fn prepare(self, rate: NonZeroU32) -> (Self::Line, Option<usize>);
}

trait SampleLine {
    fn collapse_into(&mut self, offset: usize, samples: &mut [f32]);
}

const PENDING_STARTS: usize = 16;
const MIX_SAMPLES: usize = 256;

/// The application end of one monophonic voice. Separate voices can overlap.
pub struct Cue(SpscSender<()>);

impl Cue {
    /// Start or restart this voice. Starts at the same sample are equivalent.
    pub fn play(&self) -> Result<(), HandlerError> {
        self.0
            .try_send(())
            .map_err(|e| HandlerError::new(format!("audio cue: {e:?}")))
    }
}

struct Source {
    field: Field,
    duration: Option<Duration>,
    starts: SpscReceiver<()>,
}

/// A collection of independently triggered, initially silent mono fields.
#[derive(Default)]
pub struct AudioScene(Vec<Source>);

impl AudioScene {
    /// Register a field at Y = 0. A duration gates playback to that interval.
    /// Pass None for unlimited traversal of a proven whole-sample period.
    #[must_use = "keep the cue to trigger this sound"]
    pub fn add(&mut self, field: Field, duration: impl Into<Option<Duration>>) -> Cue {
        let duration = duration.into();
        assert!(
            duration.is_none_or(|d| !d.is_zero()),
            "audio field needs positive duration"
        );
        let (tx, starts) = spsc_channel(PENDING_STARTS);
        self.0.push(Source {
            field,
            duration,
            starts,
        });
        Cue(tx)
    }

    /// Compile at the device rate. The lattice may tabulate a proven cycle.
    ///
    /// # Panics
    /// If a nonperiodic field exceeds 2²⁴ samples or a kernel cannot be prepared.
    #[must_use]
    pub fn prepare(self, sample_rate: NonZeroU32) -> AudioTarget {
        let rate = sample_rate.get();
        let voices = self
            .0
            .into_iter()
            .map(|source| {
                let (field, period) = source.field.prepare(sample_rate);
                let duration = source.duration.map(|d| {
                    let n = (d.as_nanos() * u128::from(rate)).div_ceil(1_000_000_000);
                    u64::try_from(n).expect("duration exceeds device clock")
                });
                assert!(
                    period.is_some() || duration.is_some_and(|n| n <= 1 << f32::MANTISSA_DIGITS),
                    "long or unlimited playback requires an exact whole-sample period"
                );
                Voice {
                    field,
                    period,
                    duration,
                    started: None,
                    starts: source.starts,
                }
            })
            .collect();
        AudioTarget { voices, cursor: 0 }
    }
}

struct Voice {
    field: <Field as SoundField>::Line,
    period: Option<usize>,
    duration: Option<u64>,
    started: Option<u64>,
    starts: SpscReceiver<()>,
}

impl Voice {
    fn accept_starts(&mut self, cursor: u64) {
        // Bound callback work even if the producer continuously posts starts.
        for _ in 0..PENDING_STARTS {
            match self.starts.try_recv() {
                Ok(()) => self.started = Some(cursor),
                // A dropped producer leaves its last sound free to finish.
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
    }

    fn mix_into(&mut self, cursor: u64, mix: &mut [f32]) {
        let Some(start) = self.started else { return };
        // Keep the device clock integral. Only the local index enters the field.
        let offset = cursor - start;
        let count = self.duration.map_or(mix.len(), |end| {
            (end - offset).min(mix.len() as u64) as usize
        });
        let mut scratch = [0.; MIX_SAMPLES];
        let samples = &mut scratch[..count];
        let mut x = match self.period {
            Some(n) => (offset % n as u64) as usize,
            None => usize::try_from(offset).expect("voice exceeds index range"),
        };
        let mut remaining = &mut samples[..];
        while !remaining.is_empty() {
            let available = self
                .period
                .map_or(remaining.len(), |n| (n - x).min(remaining.len()));
            let width = 1usize << available.ilog2();
            let (out, rest) = remaining.split_at_mut(width);
            self.field.collapse_into(x, out);
            remaining = rest;
            x += width;
            if self.period == Some(x) {
                x = 0;
            }
        }
        for (dst, &sample) in mix.iter_mut().zip(samples.iter()) {
            assert!(
                (-1.0..=1.0).contains(&sample),
                "audio field outside [-1, 1]"
            );
            *dst += sample;
        }
        if self.duration == Some(offset + count as u64) {
            self.started = None;
        }
    }
}

/// A prepared audio scene, pulled by a device or offline renderer.
pub struct AudioTarget {
    voices: Vec<Voice>,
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
        for voice in &mut self.voices {
            voice.accept_starts(self.cursor);
        }
        // Scratch capacity bounds memory, never the request or the cue boundary.
        for block in output.chunks_mut(MIX_SAMPLES * channels) {
            let mut scratch = [0.; MIX_SAMPLES];
            let mix = &mut scratch[..block.len() / channels];
            for voice in &mut self.voices {
                voice.mix_into(self.cursor, mix);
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
