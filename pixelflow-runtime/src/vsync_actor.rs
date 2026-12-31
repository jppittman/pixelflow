//! Frame pacing policy. Only the platform observes time. A refresh grants at most
//! one request and a submitted or skipped frame releases one credit.
use actor_scheduler::{
    Handler, HandlerError, Stateful,
    mealy::{Credit, Lane},
};
use std::{
    sync::mpsc::Sender,
    time::{Duration, Instant},
};

/// One request being composed and at most one waiting. Window grants
/// share the engine's data lane with refreshes. A deeper queue can delay
/// presentation by many expensive frames even when the GPU is idle.
const MAX_TOKENS: u32 = 2;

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

/// What pacing hears: commands first, then drawn frames, then refreshes.
pub(crate) type VsyncInput = Lane<VsyncCommand, RenderedResponse, Refresh>;

pub(crate) enum VsyncOutput {
    Request(Refresh),
    Report(Sender<f64>, f64),
    Idle,
}

/// What pacing remembers between messages.
pub(crate) struct Pacing {
    period: Duration,
    next: Option<Instant>,
    running: bool,
    credit: Credit,
    fps_start: Option<Instant>,
    frames: u64,
    fps: f64,
}

impl Pacing {
    fn started(rate: f64) -> Self {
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

/// The pacing decisions. Everything they depend on is the [`Pacing`] they are lent.
pub(crate) struct VsyncCore;

/// Pacing with the state it is lent.
pub(crate) type Vsync = Stateful<VsyncCore, Pacing, Refresh, VsyncCommand, RenderedResponse>;

/// Pacing that is already running, at most `rate` requests a second.
pub(crate) fn started(rate: f64) -> Vsync {
    Stateful::new(VsyncCore, Pacing::started(rate))
}

impl Handler<(Pacing, Refresh), (Pacing, VsyncCommand), (Pacing, RenderedResponse)> for VsyncCore {
    type Out = (Pacing, VsyncOutput);

    fn handle_data(
        &self,
        (mut pacing, tick): (Pacing, Refresh),
    ) -> Result<Self::Out, HandlerError> {
        let out = pacing.refresh(tick);
        Ok((pacing, out))
    }

    fn handle_control(
        &self,
        (mut pacing, command): (Pacing, VsyncCommand),
    ) -> Result<Self::Out, HandlerError> {
        match command {
            VsyncCommand::Start => {
                pacing.running = true;
                pacing.next = None;
            }
            VsyncCommand::Stop | VsyncCommand::Shutdown => pacing.running = false,
            VsyncCommand::UpdateRefreshRate(rate) => {
                pacing.period = Pacing::period(rate);
                pacing.next = None;
            }
            VsyncCommand::ReturnToken => pacing.credit.release(),
            VsyncCommand::RequestCurrentFPS(tx) => {
                let report = VsyncOutput::Report(tx, pacing.fps);
                return Ok((pacing, report));
            }
        }
        Ok((pacing, VsyncOutput::Idle))
    }

    fn handle_management(
        &self,
        (mut pacing, sample): (Pacing, RenderedResponse),
    ) -> Result<Self::Out, HandlerError> {
        let start = *pacing.fps_start.get_or_insert(sample.rendered_at);
        let elapsed = sample.rendered_at.duration_since(start);
        pacing.frames += 1;
        if elapsed >= Duration::from_secs(1) {
            pacing.fps = pacing.frames as f64 / elapsed.as_secs_f64();
            pacing.frames = 0;
            pacing.fps_start = Some(sample.rendered_at);
        }
        Ok((pacing, VsyncOutput::Idle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use actor_scheduler::mealy::Transducer;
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
            let mut v = started(limit as f64);
            let mut requests = 0;
            for i in 0..hz {
                let sample = tick(start + Duration::from_secs_f64(i as f64 / hz as f64), hz);
                if let VsyncOutput::Request(request) = v.step(VsyncInput::Data(sample)).unwrap() {
                    assert_eq!(request, sample);
                    requests += 1;
                    v.step(VsyncInput::Control(VsyncCommand::ReturnToken))
                        .unwrap();
                }
            }
            assert_eq!(requests, expected);
        }
    }
    #[test]
    fn submission_returns_credit_and_presentation_does_not() {
        let mut v = started(120.);
        let start = Instant::now();
        let observe = |v: &mut Vsync, i| {
            matches!(
                v.step(VsyncInput::Data(tick(start + Duration::from_millis(i), 60)))
                    .unwrap(),
                VsyncOutput::Request(_)
            )
        };
        for i in 0..MAX_TOKENS {
            assert!(observe(&mut v, u64::from(i) * 17));
        }
        v.step(VsyncInput::Management(RenderedResponse {
            frame_number: 1,
            rendered_at: start,
        }))
        .unwrap();
        assert!(!observe(&mut v, 2000));
        v.step(VsyncInput::Control(VsyncCommand::ReturnToken))
            .unwrap();
        assert!(observe(&mut v, 2017));
        assert!(!observe(&mut v, 2034));
    }
    #[test]
    fn slow_composition_cannot_queue_a_history_of_refreshes() {
        let mut v = started(60.);
        let start = Instant::now();
        let at = |i| tick(start + Duration::from_millis(i * 17_u64), 60);
        let mut requests = Vec::new();
        for i in 0..120 {
            if let VsyncOutput::Request(sample) = v.step(VsyncInput::Data(at(i))).unwrap() {
                requests.push(sample);
            }
        }
        assert_eq!(requests, [at(0), at(1)]);
        v.step(VsyncInput::Control(VsyncCommand::ReturnToken))
            .unwrap();
        assert!(matches!(
            v.step(VsyncInput::Data(at(120))).unwrap(),
            VsyncOutput::Request(sample) if sample == at(120)
        ));
        assert!(matches!(
            v.step(VsyncInput::Data(at(121))).unwrap(),
            VsyncOutput::Idle
        ));
    }

    #[test]
    fn restart_and_limit_changes_reset_phase() {
        let mut v = started(1.);
        let t = Instant::now();
        for (i, cmd, expected) in [
            (0, VsyncCommand::Stop, false),
            (1, VsyncCommand::Start, true),
            (2, VsyncCommand::UpdateRefreshRate(120.), true),
        ] {
            v.step(VsyncInput::Control(cmd)).unwrap();
            let output = v
                .step(VsyncInput::Data(tick(
                    t + Duration::from_millis(i * 17),
                    60,
                )))
                .unwrap();
            assert_eq!(matches!(output, VsyncOutput::Request(_)), expected);
        }
    }
}
