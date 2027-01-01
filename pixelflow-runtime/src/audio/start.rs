//! When a sound began, as an application sets it and as a kernel reads it.
use super::slot::{self, State};
use pixelflow_core::{
    Admits, BindingStage, Int, Kernel, Parameter, Uniform, UniformBlock, WrongArguments,
};
use std::num::NonZeroU32;
use std::ops::Rem;
use std::sync::LazyLock;
use std::time::Instant;

const fn parameter(name: &'static str) -> Parameter {
    Parameter {
        of: "audio",
        name,
        admits: Admits::Finite,
        stage: BindingStage::Frame,
    }
}
static STEP_SECONDS: Parameter = parameter("seconds per sample");
static DEVICE_RATE: Parameter = parameter("samples per second");
static WHOLE: Parameter = parameter("whole seconds since a start");
static SAMPLES: Parameter = parameter("samples into the second");

/// Each sink supplies the correctly rounded step once. A kernel division
/// may use an estimated reciprocal, which loses phase near sample boundaries.
pub(super) static STEP: LazyLock<Uniform> = LazyLock::new(|| Uniform::open(&STEP_SECONDS));

/// The sink sets this once. Keep its exact integer rate so converting to
/// another sample clock never has to recover it from a rounded reciprocal.
pub(super) static RATE: LazyLock<Uniform> = LazyLock::new(|| Uniform::open(&DEVICE_RATE));

/// The whole seconds a stopped start reads, at sample zero. The samples after
/// it are less than a second, so its time stays negative.
const STOPPED: i64 = -1;

pub(super) fn set_rate(arguments: &mut UniformBlock, rate: NonZeroU32) {
    bind(arguments, *STEP, (rate.get() as f32).recip());
    bind(arguments, *RATE, rate.get() as f32);
}

/// A whole number of samples. Integers add exactly in any order, so where a
/// pull begins cannot round a sample's time.
pub(super) fn count(samples: &Kernel) -> Int {
    samples.trunc_to_int().int()
}

/// Set `argument`, unless the compiled signal has no use for it.
pub(super) fn bind(arguments: &mut UniformBlock, argument: Uniform, value: f32) {
    match arguments.set(argument, value) {
        Ok(()) | Err(WrongArguments::Unknown(_)) => {}
        Err(refused) => panic!("{refused}"),
    }
}

/// What a sink does when it has already drawn past a start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Late {
    Whole,
    InPhase,
}

/// The arguments a kernel reads one start through. Whole seconds and samples
/// are both exact in `f32` for months, where their sum is not for minutes.
#[derive(Clone, Copy, Debug)]
struct Elapsed {
    whole: Uniform,
    samples: Uniform,
}

/// A moment the application sets and a kernel counts from: when a note was
/// struck, or when a tune began.
///
/// It is a point in absolute time, whatever is listening. So playing never
/// waits for a sink, never fails, and is heard by every sink whose scene reads
/// this start.
///
/// A sink may already have drawn past a start when it learns of it.
/// [`whole`](Self::whole) and [`in_phase`](Self::in_phase) say what it does
/// then. Playing ahead of time with [`play_at`](Self::play_at) is exact. A
/// sink opened after a start joins the sound wherever it has got to.
///
/// A start holds what is playing and one change after that.
pub struct Start {
    slot: slot::Writer,
    input: Input,
}

impl Start {
    fn new(late: Late) -> Self {
        let (slot, reader) = slot::slot();
        let elapsed = Elapsed {
            whole: Uniform::open(&WHOLE),
            samples: Uniform::open(&SAMPLES),
        };
        Self {
            slot,
            input: Input {
                reader,
                elapsed,
                late,
            },
        }
    }

    /// A start for sounds that end. A sink that learns of one late plays the
    /// sound from its beginning, because half of it is worse.
    #[must_use]
    pub fn whole() -> Self {
        Self::new(Late::Whole)
    }

    /// A start for sounds that repeat. A sink that learns of one late joins
    /// where the sound should be by now, and so stays on the beat.
    #[must_use]
    pub fn in_phase() -> Self {
        Self::new(Late::InPhase)
    }

    /// The time since this start, for a kernel to read.
    #[must_use]
    pub fn time(&self) -> Time {
        let Elapsed { whole, samples } = self.input.elapsed;
        Time {
            whole: whole.kernel(),
            samples: count(&samples.kernel()).add(&count(&Kernel::x())),
        }
    }

    /// Start or restart now.
    pub fn play(&self) {
        self.play_at(Instant::now());
    }

    /// Start or restart at `at`. It takes the place of any change due after
    /// `at`, and what is playing carries on until then.
    pub fn play_at(&self, at: Instant) {
        self.slot.request(State::Playing, at.into());
    }

    /// Stop now. It can play again.
    pub fn stop(&self) {
        self.stop_at(Instant::now());
    }

    /// Stop at `at`.
    pub fn stop_at(&self, at: Instant) {
        self.slot.request(State::Stopped, at.into());
    }

    pub(super) fn input(&self) -> Input {
        self.input.clone()
    }
}

/// The time since a [`Start`]: negative while it is stopped.
#[derive(Clone)]
pub struct Time {
    whole: Kernel,
    /// Zero-based device sample in this second.
    samples: Int,
}

impl Time {
    fn rest(&self) -> Kernel {
        self.samples.to_real().mul(&STEP.kernel())
    }

    /// The preceding sample and fractional distance to the next one in
    /// a recording that loops every `seconds` at `source_hz` samples per second.
    /// Both are relative to this start, independent of the device clock.
    /// Gate playback with [Self::started] when the start can be stopped.
    ///
    /// # Panics
    /// Panics when a loop contains more than 2²⁴ samples. A larger index
    /// cannot address every sample of a discrete kernel.
    #[must_use]
    pub fn sample_position(&self, source_hz: NonZeroU32, seconds: NonZeroU32) -> (Kernel, Kernel) {
        let hz = source_hz.get();
        assert!(
            u64::from(hz) * u64::from(seconds.get()) <= 1 << 24,
            "inexact sample index"
        );
        let clock = RATE.kernel();
        let source = Int::constant(hz as i32);
        let second = Self {
            whole: self.whole.clone(),
            samples: Int::constant(0),
        } % seconds.get() as f32;
        // A rounded quotient only chooses a nearby tap. Its signed remainder
        // is small even when both products wrap, so the difference of their
        // low words recovers the phase without adding it to a large float.
        let tap = count(&self.rest().mul(&source.to_real()).round());
        let residual = self.samples.mul(&source).sub(&tap.mul(&count(&clock)));
        let delta = residual.to_real().mul(&STEP.kernel());
        let carry = delta.floor();
        let index = count(&second).mul(&source).add(&tap).add(&count(&carry));
        (index.to_real(), delta.sub(&carry))
    }

    /// Seconds since the start. Precise while a sound is short. To repeat one,
    /// take `time % period` instead, which stays precise however long it plays.
    #[must_use]
    pub fn seconds(&self) -> Kernel {
        self.whole.add(&self.rest())
    }

    /// The mask that is true once it has started, and until it is stopped.
    #[must_use]
    pub fn started(&self) -> Kernel {
        self.seconds().ge(&Kernel::constant(0.))
    }
}

impl Rem<f32> for Time {
    type Output = Kernel;

    /// Seconds since the start, modulo `period`: in `[0, period)` once started.
    ///
    /// # Panics
    /// Panics unless `period` is positive, and finite both ways up.
    fn rem(self, period: f32) -> Kernel {
        let rate = period.recip();
        assert!(
            period > 0. && period.is_finite() && rate.is_finite(),
            "invalid period"
        );
        let [zero, length, cycle] = [0., period, -period].map(Kernel::constant);
        let rate = Kernel::constant(rate);
        // One rounding, so what is left is as exact as `t`. The quotient is
        // rounded too, so it can be a cycle out either way. The second wrap
        // makes up for the first, and the ends are clamped after it.
        let wrap = |t: &Kernel| t.mul(&rate).floor().mul_add(&cycle, t);
        let t = wrap(&wrap(&self.whole).add(&self.rest())).max(&zero);
        t.ge(&length).select(t.sub(&length), &t)
    }
}

/// A sink's end of a [`Start`]. Reading takes nothing away, so each has its own.
#[derive(Clone)]
pub(super) struct Input {
    reader: slot::Reader,
    elapsed: Elapsed,
    late: Late,
}

impl Input {
    pub(super) fn latest(&self) -> Option<slot::Request> {
        self.reader.latest()
    }

    pub(super) fn arguments(&self) -> [Uniform; 2] {
        let Elapsed { whole, samples } = self.elapsed;
        [whole, samples]
    }

    /// The sample of local time zero, for a start due at sample `due` that the
    /// sink reaches at `next`.
    pub(super) fn first(&self, due: i64, next: i64) -> i64 {
        match self.late {
            Late::Whole => next,
            Late::InPhase => due,
        }
    }

    /// Tell the kernel that `samples` have passed, or that it is stopped.
    /// Returns how many more it can count before the next whole second. Going
    /// no further makes a sample the same however it is pulled.
    pub(super) fn set(
        &self,
        arguments: &mut UniformBlock,
        samples: Option<i64>,
        rate: NonZeroU32,
    ) -> usize {
        let rate = i64::from(rate.get());
        let (whole, rest) =
            samples.map_or((STOPPED, 0), |n| (n.div_euclid(rate), n.rem_euclid(rate)));
        bind(arguments, self.elapsed.whole, whole as f32);
        bind(arguments, self.elapsed.samples, rest as f32);
        usize::try_from(rate - rest).unwrap_or(usize::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioScene;
    use std::time::Duration;

    #[test]
    fn sample_position_keeps_phase_across_large_indices_and_wrapped_products() {
        let start = Start::in_phase();
        let hz = 44_100u32;
        let length = 179u32;
        let (index, fraction) = start
            .time()
            .sample_position(hz.try_into().unwrap(), length.try_into().unwrap());
        let sink = 192_000u32;
        // A ramp sampled near its wrap distinguishes adjacent taps as well
        // as the sub-sample phase. The numerator here exceeds 2³².
        let last = Kernel::constant((hz * length - 1) as f32);
        let signal = index.ge(&last).select(
            &fraction,
            index.lt(&Kernel::constant(1.)).select(fraction.neg(), 0.),
        );
        let mut target = AudioScene::new(signal, [&start]).prepare(sink.try_into().unwrap());
        let now = Instant::now();
        start.play_at(now);
        let mut block = [0.; 16];
        let end = now + Duration::from_secs(u64::from(length));
        target.render(
            end - Duration::from_secs_f64(8. / f64::from(sink)),
            &mut block,
        );
        for (i, actual) in block.into_iter().enumerate() {
            let distance = (i as f64 - 8.) * f64::from(hz) / f64::from(sink);
            let expected = if (-1.0..0.).contains(&distance) {
                1. + distance
            } else if (0.0..1.).contains(&distance) {
                -distance
            } else {
                0.
            };
            assert!(
                (f64::from(actual) - expected).abs() < 1e-6,
                "sample {i}: {actual} != {expected}"
            );
        }
    }
}
