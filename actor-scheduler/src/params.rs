//! What a mailbox and its senders may be tuned by.

use std::time::Duration;

/// Lane sizes, burst limits, and how long a sender waits for room.
#[derive(Debug, Clone, Copy)]
pub struct SchedulerParams {
    /// Room for each producer in the Control and Management lanes. A small ring shows an overload
    /// sooner, and a large one absorbs a longer burst.
    pub control_mgmt_buffer_size: usize,

    /// Control messages taken in a lap of the lanes, over Control's two turns.
    pub control_burst: usize,

    /// Management messages taken in a lap.
    pub management_burst: usize,

    /// Data messages taken in a lap, and so before the lanes above are looked at again.
    pub data_burst: usize,

    /// Immediate retries before a sender to a full lane yields.
    pub spin_attempts: u32,

    /// Yields before it sleeps.
    pub yield_attempts: u32,

    /// Its first sleep. Each one after is twice as long.
    pub min_backoff: Duration,

    /// The longest sleep. A sender that would need a longer one gets `SendError::Timeout`.
    pub max_backoff: Duration,

    /// A sleep is at least this percentage of its backoff, so that senders wake apart.
    pub jitter_min_pct: u64,

    /// Percentage points of jitter above the minimum.
    pub jitter_range_pct: u64,
}

impl SchedulerParams {
    /// Found by Bayesian optimization of latency, throughput and fairness. `min_backoff` stays
    /// well under a frame, and all of a sender's sleeps together under 12 s.
    pub const DEFAULT: Self = Self {
        control_mgmt_buffer_size: 118,
        control_burst: 4248,
        management_burst: 118,
        data_burst: 332,
        spin_attempts: 458,
        yield_attempts: 191,
        min_backoff: Duration::from_micros(2110),
        max_backoff: Duration::from_micros(2_965_136),
        jitter_min_pct: 73,
        jitter_range_pct: 25,
    };

    /// Panics on parameters that name no working mailbox.
    pub(crate) fn validate(&self) {
        assert!(
            self.control_mgmt_buffer_size >= 1,
            "control_mgmt_buffer_size must be >= 1, got {}",
            self.control_mgmt_buffer_size
        );
        assert!(
            self.min_backoff <= self.max_backoff,
            "min_backoff ({:?}) must be <= max_backoff ({:?})",
            self.min_backoff,
            self.max_backoff
        );
        assert!(
            self.jitter_min_pct + self.jitter_range_pct <= 100,
            "jitter_min_pct ({}) + jitter_range_pct ({}) must be <= 100",
            self.jitter_min_pct,
            self.jitter_range_pct
        );
        assert!(
            self.jitter_range_pct >= 1,
            "jitter_range_pct must be >= 1 to avoid division by zero, got {}",
            self.jitter_range_pct
        );
    }
}

impl Default for SchedulerParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_params_are_valid() {
        SchedulerParams::default().validate();
    }

    #[test]
    #[should_panic(expected = "control_mgmt_buffer_size must be >= 1")]
    fn validates_buffer_size() {
        let p = SchedulerParams {
            control_mgmt_buffer_size: 0,
            ..Default::default()
        };
        p.validate();
    }

    #[test]
    #[should_panic(expected = "jitter_min_pct")]
    fn validates_jitter_sum() {
        let p = SchedulerParams {
            jitter_min_pct: 80,
            jitter_range_pct: 30, // 80 + 30 = 110 > 100
            ..Default::default()
        };
        p.validate();
    }
}
