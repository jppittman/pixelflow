//! Which display refreshes become frame requests. Only the platform observes time, and a
//! refresh asks for at most one frame.

use super::ops::Refresh;
use std::time::{Duration, Instant};

/// How many frame requests may be waiting for an answer.
const MAX_UNANSWERED: u32 = 100;

pub(super) struct Pacing {
    /// The shortest time between two requests.
    period: Duration,
    next: Option<Instant>,
    unanswered: u32,
}

impl Pacing {
    /// At most `rate` requests a second.
    pub(super) fn new(rate: f64) -> Self {
        Self {
            period: Self::period(rate),
            next: None,
            unanswered: 0,
        }
    }

    /// At most `rate` requests a second from now on. The schedule starts over at the next
    /// refresh, and requests still unanswered stay counted.
    pub(super) fn limit(&mut self, rate: f64) {
        self.period = Self::period(rate);
        self.next = None;
    }

    fn period(rate: f64) -> Duration {
        assert!(rate.is_finite() && rate > 0., "invalid frame limit {rate}");
        let period = Duration::from_secs_f64(1. / rate);
        assert!(
            !period.is_zero(),
            "frame limit exceeds timestamp resolution"
        );
        period
    }

    /// Whether this refresh asks for a frame.
    pub(super) fn asks(&mut self, tick: &Refresh) -> bool {
        let &Refresh {
            timestamp,
            refresh_interval,
            ..
        } = tick;
        assert!(
            !refresh_interval.is_zero(),
            "display reported a zero period"
        );
        // Quantize the ideal schedule to the nearest display opportunity. Carry
        // phase across fractional ratios (e.g. 60 on 144 Hz), never replay debt.
        let due = self.next.unwrap_or(timestamp);
        if self.period > refresh_interval && timestamp + refresh_interval / 2 < due {
            return false;
        }
        if self.unanswered == MAX_UNANSWERED {
            return false;
        }
        self.unanswered += 1;
        self.next = Some(
            if self.period <= refresh_interval || timestamp >= due + self.period {
                timestamp + self.period
            } else {
                due + self.period
            },
        );
        true
    }

    /// A request was drawn or skipped.
    pub(super) fn answered(&mut self) {
        self.unanswered = self.unanswered.saturating_sub(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tick(t: Instant, hz: u32) -> Refresh {
        let d = Duration::from_secs_f64(1. / f64::from(hz));
        Refresh {
            timestamp: t,
            target_timestamp: t + d,
            refresh_interval: d,
        }
    }

    #[test]
    fn display_cadence_and_fractional_caps() {
        for (hz, limit, expected) in [(60, 144, 60), (120, 60, 60), (144, 60, 60), (120, 120, 120)]
        {
            let start = Instant::now();
            let mut pacing = Pacing::new(f64::from(limit));
            let requests = (0..hz)
                .filter(|&i| {
                    let at = start + Duration::from_secs_f64(f64::from(i) / f64::from(hz));
                    let asks = pacing.asks(&tick(at, hz));
                    if asks {
                        pacing.answered();
                    }
                    asks
                })
                .count();
            assert_eq!(requests, expected);
        }
    }

    #[test]
    fn a_new_limit_starts_the_schedule_over() {
        let mut pacing = Pacing::new(1.);
        let start = Instant::now();
        let asks = |pacing: &mut Pacing, i| {
            let asks = pacing.asks(&tick(start + Duration::from_millis(17) * i, 60));
            if asks {
                pacing.answered();
            }
            asks
        };
        assert!(asks(&mut pacing, 0));
        assert!(!asks(&mut pacing, 1), "one a second");
        // Slower than the display still, so a request the old schedule owed would hold this back.
        pacing.limit(30.);
        assert!(asks(&mut pacing, 2), "the old schedule is forgotten");
        assert!(!asks(&mut pacing, 3), "thirty a second");
        assert!(asks(&mut pacing, 4));
    }

    #[test]
    fn unanswered_requests_stop_the_asking_until_one_is_answered() {
        let mut pacing = Pacing::new(120.);
        let start = Instant::now();
        let asks =
            |pacing: &mut Pacing, i| pacing.asks(&tick(start + Duration::from_millis(17) * i, 60));
        for i in 0..MAX_UNANSWERED {
            assert!(asks(&mut pacing, i));
        }
        assert!(!asks(&mut pacing, MAX_UNANSWERED));
        pacing.answered();
        assert!(asks(&mut pacing, MAX_UNANSWERED + 1));
        assert!(!asks(&mut pacing, MAX_UNANSWERED + 2));
    }
}
