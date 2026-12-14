//! Frame pacing policy. Only the platform observes time. A refresh grants at most
//! one request and a submitted or skipped frame releases one credit.
use actor_scheduler::{
    HandlerError,
    mealy::{Credit, Transducer},
};
use std::{
    sync::mpsc::Sender,
    time::{Duration, Instant},
};

/// Maximum number of outstanding VSync tick requests.
const MAX_TOKENS: u32 = 100;

/// Messages TO the VSync actor (commands) - Control lane
#[derive(Debug, Clone, Default)]
pub enum VsyncCommand {
    /// Start sending vsync signals
    Start,
    /// Stop sending vsync signals (pause)
    Stop,
    /// Set the maximum application frame rate
    UpdateRefreshRate(f64),
    /// Request current FPS stats
    RequestCurrentFPS(Sender<f64>),
    /// Return a previously consumed VSync token, allowing another tick through.
    ReturnToken,
    /// Shutdown the actor
    #[default]
    Shutdown,
}
actor_scheduler::impl_control_message!(VsyncCommand);

/// Response from engine after rendering a frame - Data lane
#[derive(Debug, Clone, Copy)]
pub struct RenderedResponse {
    /// Frame number that was rendered
    pub frame_number: u64,
    /// When the frame was rendered
    pub rendered_at: Instant,
}
actor_scheduler::impl_data_message!(RenderedResponse);

/// A native display observation in the process monotonic time domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refresh {
    /// Time of the source refresh.
    pub timestamp: Instant,
    /// Expected display deadline.
    pub target_timestamp: Instant,
    /// Native period, independent of the application's frame limit.
    pub refresh_interval: Duration,
}

pub(crate) enum VsyncInput {
    Refresh(Refresh),
    Command(VsyncCommand),
    Rendered(RenderedResponse),
}

pub(crate) enum VsyncOutput {
    Request(Refresh),
    Report(Sender<f64>, f64),
    Idle,
}

pub(crate) struct VsyncCore {
    period: Duration,
    next: Option<Instant>,
    running: bool,
    credit: Credit,
    fps_start: Option<Instant>,
    frames: u64,
    fps: f64,
}

impl VsyncCore {
    pub(crate) fn started(rate: f64) -> Self {
        Self {
            period: Self::period(rate),
            next: None,
            running: true,
            credit: Credit::new(MAX_TOKENS),
            fps_start: None,
            frames: 0,
            fps: 0.,
        }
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

    fn refresh(&mut self, tick: Refresh) -> VsyncOutput {
        let Refresh {
            timestamp,
            refresh_interval,
            ..
        } = tick;
        assert!(
            !refresh_interval.is_zero(),
            "display reported a zero period"
        );
        if !self.running {
            return VsyncOutput::Idle;
        }
        // Quantize the ideal schedule to the nearest display opportunity. Carry
        // phase across fractional ratios (e.g. 60 on 144 Hz), never replay debt.
        let due = self.next.unwrap_or(timestamp);
        if self.period > refresh_interval && timestamp + refresh_interval / 2 < due {
            return VsyncOutput::Idle;
        }
        if !self.credit.try_consume() {
            return VsyncOutput::Idle;
        }
        self.next = Some(
            if self.period <= refresh_interval || timestamp >= due + self.period {
                timestamp + self.period
            } else {
                due + self.period
            },
        );
        VsyncOutput::Request(tick)
    }
}

impl Transducer for VsyncCore {
    type Input = VsyncInput;
    type Output = VsyncOutput;
    fn step(&mut self, input: Self::Input) -> Result<Self::Output, HandlerError> {
        match input {
            VsyncInput::Refresh(tick) => return Ok(self.refresh(tick)),
            VsyncInput::Rendered(sample) => {
                let start = *self.fps_start.get_or_insert(sample.rendered_at);
                let elapsed = sample.rendered_at.duration_since(start);
                self.frames += 1;
                if elapsed >= Duration::from_secs(1) {
                    self.fps = self.frames as f64 / elapsed.as_secs_f64();
                    self.frames = 0;
                    self.fps_start = Some(sample.rendered_at);
                }
            }
            VsyncInput::Command(command) => match command {
                VsyncCommand::Start => {
                    self.running = true;
                    self.next = None;
                }
                VsyncCommand::Stop | VsyncCommand::Shutdown => self.running = false,
                VsyncCommand::UpdateRefreshRate(rate) => {
                    self.period = Self::period(rate);
                    self.next = None;
                }
                VsyncCommand::ReturnToken => self.credit.release(),
                VsyncCommand::RequestCurrentFPS(tx) => {
                    return Ok(VsyncOutput::Report(tx, self.fps));
                }
            },
        }
        Ok(VsyncOutput::Idle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tick(t: Instant, hz: u32) -> Refresh {
        let d = Duration::from_secs_f64(1. / hz as f64);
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
            let mut v = VsyncCore::started(limit as f64);
            let mut requests = 0;
            for i in 0..hz {
                let sample = tick(start + Duration::from_secs_f64(i as f64 / hz as f64), hz);
                if let VsyncOutput::Request(request) = v.step(VsyncInput::Refresh(sample)).unwrap()
                {
                    assert_eq!(request, sample);
                    requests += 1;
                    v.step(VsyncInput::Command(VsyncCommand::ReturnToken))
                        .unwrap();
                }
            }
            assert_eq!(requests, expected);
        }
    }
    #[test]
    fn submission_returns_credit_and_presentation_does_not() {
        let mut v = VsyncCore::started(120.);
        let start = Instant::now();
        let observe = |v: &mut VsyncCore, i| {
            matches!(
                v.step(VsyncInput::Refresh(tick(
                    start + Duration::from_millis(i),
                    60
                )))
                .unwrap(),
                VsyncOutput::Request(_)
            )
        };
        for i in 0..MAX_TOKENS {
            assert!(observe(&mut v, u64::from(i) * 17));
        }
        v.step(VsyncInput::Rendered(RenderedResponse {
            frame_number: 1,
            rendered_at: start,
        }))
        .unwrap();
        assert!(!observe(&mut v, 2000));
        v.step(VsyncInput::Command(VsyncCommand::ReturnToken))
            .unwrap();
        assert!(observe(&mut v, 2017));
        assert!(!observe(&mut v, 2034));
    }
    #[test]
    fn restart_and_limit_changes_reset_phase() {
        let mut v = VsyncCore::started(1.);
        let t = Instant::now();
        for (i, cmd, expected) in [
            (0, VsyncCommand::Stop, false),
            (1, VsyncCommand::Start, true),
            (2, VsyncCommand::UpdateRefreshRate(120.), true),
        ] {
            v.step(VsyncInput::Command(cmd)).unwrap();
            let output = v
                .step(VsyncInput::Refresh(tick(
                    t + Duration::from_millis(i * 17),
                    60,
                )))
                .unwrap();
            assert_eq!(matches!(output, VsyncOutput::Request(_)), expected);
        }
    }
}
