//! Finite and periodic sound fields sampled on the output device's clock.
//! X is elapsed time in seconds. A cue starts a fresh traversal at the next
//! block boundary. Video frame requests never advance the audio clock.
//!
//! Pass the scene to `EngineTroupe::play_with_audio` with the `audio` feature
//! enabled, or use [AudioScene::prepare] for offline rendering. Native Linux
//! builds with audio require ALSA development headers.

use actor_scheduler::HandlerError;
use actor_scheduler::spsc::{SpscReceiver, SpscSender, TryRecvError, spsc_channel};
use pixelflow_core::{BoundManifold, IndexRange, Kernel, Lattice, Manifold};
use std::num::NonZeroU32;
use std::time::Duration;

#[cfg(feature = "audio")]
mod device;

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
    field: Kernel,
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
    pub fn add(&mut self, field: Kernel, duration: impl Into<Option<Duration>>) -> Cue {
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
                let (sampled, period) = Lattice::sample_x(&source.field, sample_rate);
                let duration = source.duration.map(|d| {
                    let n = (d.as_nanos() * u128::from(rate)).div_ceil(1_000_000_000);
                    u64::try_from(n).expect("duration exceeds device clock")
                });
                assert!(
                    period.is_some() || duration.is_some_and(|n| n <= 1 << f32::MANTISSA_DIGITS),
                    "long or unlimited playback requires an exact whole-sample period"
                );
                // Every requested width is a sum of distinct powers of two.
                let regions = (0..MIX_SAMPLES.ilog2()).map(|shift| [1u32 << shift, 1]);
                let field =
                    Manifold::compile_regions(&sampled, [MIX_SAMPLES as u32, 1], regions).bind(&[]);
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
    field: BoundManifold,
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
            self.field
                .collapse_rows(IndexRange::new(x, 0, width, 1).into(), out, width);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycles_wrap_before_float_conversion_across_odd_device_blocks() {
        let mut scene = AudioScene::default();
        let cue = scene.add(Kernel::x().periodic_x(0.375), None);
        let mut target = scene.prepare(8.try_into().unwrap());
        cue.play().unwrap();
        target.render(&mut [0.; 1]);
        target.cursor = 1 << 40;
        let mut samples = [0.; 7];
        target.render(&mut samples);
        assert_eq!(samples, [0.125, 0.25, 0., 0.125, 0.25, 0., 0.125]);

        let mut scene = AudioScene::default();
        const RATE: u32 = 48_000;
        const PERIOD_SECONDS: u32 = 120;
        const PERIOD: u64 = RATE as u64 * PERIOD_SECONDS as u64;
        // A power-of-two gain keeps the ramp in range without introducing
        // a target-dependent reciprocal estimate into the position check.
        const GAIN: f32 = 1. / 128.;
        let ramp = Kernel::x()
            .periodic_x(PERIOD_SECONDS as f32)
            .mul(&Kernel::constant(GAIN));
        let cue = scene.add(ramp, None);
        let mut target = scene.prepare(RATE.try_into().unwrap());
        cue.play().unwrap();
        target.render(&mut [0.; 1]);
        let start = PERIOD * 1_000_000 - 32;
        target.cursor = start;
        let mut samples = [0.; 65];
        target.render(&mut samples);
        for (i, sample) in samples.into_iter().enumerate() {
            let index = (start + i as u64) % PERIOD;
            let expected = index as f32 * (1. / RATE as f32) * GAIN;
            assert_eq!(sample, expected, "sample {i}, cycle index {index}");
        }
    }

    #[test]
    fn seconds_cross_block_boundaries_and_a_closed_producer_finishes() {
        let mut scene = AudioScene::default();
        let cue = scene.add(Kernel::x(), Duration::from_millis(501));
        let mut target = scene.prepare(8.try_into().unwrap());
        cue.play().unwrap();
        drop(cue);
        let mut samples = [0.; 7];
        for part in samples.chunks_mut(3) {
            target.render(part);
        }
        assert_eq!(samples, [0., 0.125, 0.25, 0.375, 0.5, 0., 0.]);
    }

    #[test]
    fn a_pull_only_evaluates_the_requested_time_interval() {
        let mut scene = AudioScene::default();
        // Values beyond one second exceed the amplitude contract. Neither
        // preparation nor an early request may evaluate and validate them.
        let cue = scene.add(Kernel::x(), Duration::from_secs(2));
        let mut target = scene.prepare(512.try_into().unwrap());
        let mut block = [1.; 513];
        target.render(&mut block);
        assert_eq!(block, [0.; 513]);
        cue.play().unwrap();
        target.render(&mut []);
        target.render(&mut block[..127]);
        target.render(&mut block[127..]);
        assert_eq!(target.cursor(), 1026);
        for (i, sample) in block.into_iter().enumerate() {
            assert_eq!(sample, i as f32 / 512.);
        }
    }

    #[test]
    #[should_panic(expected = "audio field outside")]
    fn invalid_amplitude_is_reported_on_the_pull_that_reaches_it() {
        let mut scene = AudioScene::default();
        let cue = scene.add(Kernel::x(), Duration::from_secs(2));
        let mut target = scene.prepare(4.try_into().unwrap());
        cue.play().unwrap();
        target.render(&mut [0.; 5]);
        target.render(&mut [0.; 1]);
    }

    #[test]
    fn mixes_and_restarts_at_block_boundaries_in_stereo() {
        let mut scene = AudioScene::default();
        let a = scene.add(Kernel::constant(0.75), Duration::from_secs(1));
        let b = scene.add(Kernel::constant(0.5), Duration::from_secs(1));
        let mut target = scene.prepare(2.try_into().unwrap());
        a.play().unwrap();
        b.play().unwrap();
        let mut frame = [0.; 2];
        target.render_frames(&mut frame, 2, |v| v);
        assert_eq!(frame, [1., 1.]);
        b.play().unwrap();
        let mut output = [0.; 6];
        target.render_frames(&mut output, 2, |v| v);
        assert_eq!(output, [1., 1., 0.5, 0.5, 0., 0.]);
        drop(target);
        assert!(b.play().is_err());
    }

    #[test]
    fn queue_overflow_is_reported() {
        let mut scene = AudioScene::default();
        let cue = scene.add(Kernel::constant(0.), Duration::from_secs(1));
        for _ in 0..PENDING_STARTS {
            cue.play().unwrap();
        }
        assert!(cue.play().is_err());
    }
}
