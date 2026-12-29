//! The acoustic field's support in time, then its restriction to a device clock.
use pixelflow_core::IndexRange;
use std::{
    num::NonZeroU32,
    ops::{RangeFull, RangeTo},
    time::Duration,
};

/// A half-open interval of local time starting at zero. Use `..end` for
/// finite support or `..` for a repeating field. The device supplies density.
#[derive(Clone, Copy, Debug)]
pub enum AudioDomain {
    /// The first sample at or after the end is outside the field.
    Until(RangeTo<Duration>),
    /// The field must have a proven whole-sample period.
    Unbounded,
}

impl From<RangeTo<Duration>> for AudioDomain {
    fn from(range: RangeTo<Duration>) -> Self {
        Self::Until(range)
    }
}
impl From<RangeFull> for AudioDomain {
    fn from(_: RangeFull) -> Self {
        Self::Unbounded
    }
}
impl From<Duration> for AudioDomain {
    fn from(end: Duration) -> Self {
        Self::Until(..end)
    }
}
impl From<Option<Duration>> for AudioDomain {
    fn from(end: Option<Duration>) -> Self {
        end.map_or(Self::Unbounded, Self::from)
    }
}

impl AudioDomain {
    pub(super) fn sample(self, rate: NonZeroU32, period: Option<usize>) -> SampleDomain {
        self.try_sample(rate, period)
            .unwrap_or_else(|reason| panic!("{reason}"))
    }

    pub(super) fn try_sample(
        self,
        rate: NonZeroU32,
        period: Option<usize>,
    ) -> Result<SampleDomain, &'static str> {
        let end = match self {
            Self::Until(range) => {
                let count = (range.end.as_nanos() * u128::from(rate.get())).div_ceil(1_000_000_000);
                u64::try_from(count).map_err(|_| "audio domain exceeds device clock")?
            }
            Self::Unbounded => u64::MAX,
        };
        let extent = period.map_or(end, |n| n as u64);
        if !(1..=1 << f32::MANTISSA_DIGITS).contains(&extent) {
            return Err("long or unlimited playback requires an exact whole-sample period");
        }
        Ok(SampleDomain {
            support: ..end,
            traversal: IndexRange::new(0, 0, extent as usize, 1),
        })
    }
}

/// Only indices inside one traversal enter a kernel as floats. A finite
/// domain can cover multiple traversals of a short periodic kernel.
pub(super) struct SampleDomain {
    pub(super) support: RangeTo<u64>,
    pub(super) traversal: IndexRange,
}

impl SampleDomain {
    /// Intersect a local pull with the support, before any field evaluation.
    pub(super) fn restrict(&self, offset: u64, width: usize) -> std::ops::Range<u64> {
        assert!(offset <= self.support.end, "pull after audio domain");
        offset..offset.saturating_add(width as u64).min(self.support.end)
    }
}
