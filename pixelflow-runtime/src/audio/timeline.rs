//! Absolute time, shared by every sink, and one device's place on it.
use std::num::NonZeroU32;
use std::ops::Add;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const NANOS_PER_SECOND: i128 = 1_000_000_000;

/// A point on the timeline: nanoseconds from an origin fixed once per process.
///
/// An [`Instant`] cannot be stored in an atomic, nor read where there is no
/// system clock. A browser's audio thread is such a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Moment(i64);

impl Moment {
    pub(crate) const fn from_nanos(nanos: i64) -> Self {
        Self(nanos)
    }

    pub(crate) const fn nanos(self) -> i64 {
        self.0
    }
}

impl From<Instant> for Moment {
    fn from(at: Instant) -> Self {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        let origin = *ORIGIN.get_or_init(|| at);
        let nanos = |span: Duration| i64::try_from(span.as_nanos()).expect("timeline overflow");
        Self(match at.checked_duration_since(origin) {
            Some(after) => nanos(after),
            None => -nanos(origin - at),
        })
    }
}

impl Add<Duration> for Moment {
    type Output = Self;
    fn add(self, span: Duration) -> Self {
        let nanos = i64::try_from(span.as_nanos()).expect("timeline overflow");
        Self(self.0.checked_add(nanos).expect("timeline overflow"))
    }
}

/// A device's clock, as its driver last measured it: sample `sample` is heard
/// at `heard`, and the rest follow at `rate`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Clock {
    pub(super) sample: i64,
    pub(super) heard: Moment,
    pub(super) rate: NonZeroU32,
}

impl Clock {
    /// The sample heard nearest to `at`. Negative before the device's first.
    pub(super) fn sample_at(self, at: Moment) -> i64 {
        let nanos = i128::from(at.0) - i128::from(self.heard.0);
        let scaled = nanos * i128::from(self.rate.get()) + NANOS_PER_SECOND / 2;
        let samples = scaled.div_euclid(NANOS_PER_SECOND);
        self.sample + i64::try_from(samples).expect("audio clock overflow")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clock_places_moments_on_both_sides_of_its_measurement() {
        const MEASURED: i64 = 1000;
        let heard = Moment::from(Instant::now());
        let clock = Clock {
            sample: MEASURED,
            heard,
            rate: 48_000.try_into().unwrap(),
        };
        assert_eq!(clock.sample_at(heard), MEASURED);
        let second = heard + Duration::from_secs(1);
        assert_eq!(clock.sample_at(second), MEASURED + 48_000);
        // A third of a sample either way is still the same sample.
        for nanos in [-7_000, 7_000] {
            let near = Moment::from_nanos(heard.nanos() + nanos);
            assert_eq!(clock.sample_at(near), MEASURED);
        }
        let earlier = Moment::from_nanos(heard.nanos() - 1_000_000_000);
        assert_eq!(clock.sample_at(earlier), MEASURED - 48_000);
    }

    #[test]
    fn an_instant_before_the_origin_has_a_place_too() {
        let now = Instant::now();
        let origin = Moment::from(now);
        let before = Moment::from(now - Duration::from_millis(1));
        assert_eq!(before + Duration::from_millis(1), origin);
    }
}
