use crate::api::private::{EngineActorHandle, EngineData};
use crate::display::messages::{DisplayControl, DisplayData, DisplayEvent, DisplayMgmt};
use crate::display::ops::{DriverEmit, DriverOut, PlatformOps};
use crate::display::window_keeper::{WindowInput, WindowKeeper, WindowOutput};
use crate::vsync_actor::{self, Vsync, VsyncInput, VsyncOutput};
use actor_scheduler::mealy::{Flush, Transducer, send_port};
use actor_scheduler::{Actor, ActorStatus, HandlerError, HandlerResult, Message, SystemStatus};
use std::collections::VecDeque;

enum PlatformInput {
    Pacing(VsyncInput),
    Window(WindowInput),
}
impl From<WindowInput> for PlatformInput {
    fn from(input: WindowInput) -> Self {
        Self::Window(input)
    }
}
impl From<VsyncInput> for PlatformInput {
    fn from(input: VsyncInput) -> Self {
        Self::Pacing(input)
    }
}

enum Effect {
    Allocate,
    Engine(EngineData),
    Blit(DisplayData),
    Report(std::sync::mpsc::Sender<f64>, f64),
    Idle,
}

/// Private composition of frame ownership and display pacing. No native calls or sends.
struct PlatformCore {
    keeper: WindowKeeper,
    vsync: Vsync,
}
impl Transducer for PlatformCore {
    type Input = PlatformInput;
    type Output = Effect;
    fn step(&mut self, input: PlatformInput) -> Result<Effect, HandlerError> {
        Ok(match input {
            PlatformInput::Pacing(VsyncInput::Data(_)) if self.keeper.target().is_none() => {
                Effect::Idle
            }
            PlatformInput::Pacing(msg) => match self.vsync.step(msg)? {
                VsyncOutput::Request(t) => Effect::Engine(EngineData::VSync {
                    target: self.keeper.target().expect("refresh without drawable"),
                    timestamp: t.timestamp,
                    target_timestamp: t.target_timestamp,
                    refresh_interval: t.refresh_interval,
                }),
                VsyncOutput::Report(tx, fps) => Effect::Report(tx, fps),
                VsyncOutput::Idle => Effect::Idle,
            },
            PlatformInput::Window(msg) => match self.keeper.step(msg)? {
                WindowOutput::Allocate => Effect::Allocate,
                WindowOutput::Grant(window) => Effect::Engine(EngineData::WindowGranted(window)),
                WindowOutput::Blit(window) => Effect::Blit(DisplayData::Present { window }),
                WindowOutput::Idle => Effect::Idle,
            },
        })
    }
}

/// The Platform Trait.
/// Implementers must be an Actor that handles display messages.
pub trait Platform: Actor<DisplayData, DisplayControl, DisplayMgmt> + Send + 'static {}

/// A generic wrapper that turns any `PlatformOps` implementation into a `Platform` Actor.
///
/// This is the adapter half of the split described in
/// `docs/runtime/pixelflow-runtime-engine-mesh-migration.md` §5.1: [`PlatformOps`] decides and
/// returns, this type performs the one effect it cannot — the actual send to the engine. The
/// engine handle lives here rather than inside the ops precisely so that the ops stay drivable
/// without an engine.
///
/// It also owns the window buffers, via [`WindowKeeper`] — the pull protocol of §8. The ops
/// report the geometry the OS chose and, when asked, make frame memory for it
/// ([`PlatformOps::allocate`]); they know nothing about who is drawing. This decides how many
/// buffers exist and who is holding each. So two things never reach the ops at all:
/// [`DisplayMgmt::RequestWindow`], answered from the keeper, and the buffer coming back from a
/// blit, which returns to it.
///
/// It never waits for the engine. What the engine has no room for stays here in order, and no
/// more OS events are read until all of it is delivered, so the backlog holds one batch of them
/// and the answers to what the driver was asked meanwhile. The driver's own lanes are drained
/// throughout, which is what lets every actor that sends to it make progress.
///
/// It is also the engine's clock. A mailbox has none, so the driver wakes it on every refresh, and
/// it can then notice an application that has stopped listening.
pub struct PlatformActor<Ops: PlatformOps> {
    ops: Ops,
    engine_handle: EngineActorHandle,
    /// Not delivered yet, oldest first.
    backlog: VecDeque<EngineData>,
    core: PlatformCore,
    /// Reused across steps so a step's emits can be drained without reallocating the buffer.
    out: DriverOut,
}

impl<Ops: PlatformOps> PlatformActor<Ops> {
    pub fn new(mut ops: Ops, engine_handle: EngineActorHandle) -> Self {
        ops.observe_refresh();
        Self {
            ops,
            engine_handle,
            backlog: VecDeque::new(),
            core: PlatformCore {
                keeper: WindowKeeper::new(Ops::FRAMES),
                vsync: vsync_actor::started(f64::from(
                    crate::config::PerformanceConfig::default().target_fps,
                )),
            },
            out: DriverOut::default(),
        }
    }

    fn apply(&mut self, input: impl Into<PlatformInput>) -> HandlerResult {
        match self.core.step(input.into())? {
            Effect::Allocate => {
                self.core
                    .keeper
                    .materialize(|surface| self.ops.allocate(surface));
                self.apply(WindowInput::EndBatch)?;
            }
            Effect::Engine(msg) => self.backlog.push_back(msg),
            Effect::Blit(data) => self.ops.handle_data(data, &mut self.out)?,
            Effect::Report(tx, fps) => tx.send(fps).expect("FPS receiver disconnected"),
            Effect::Idle => {}
        }
        Ok(())
    }

    fn flush(&mut self) -> HandlerResult {
        let mut emits = std::mem::take(&mut self.out.emits);
        for emit in emits.drain(..) {
            match emit {
                DriverEmit::Event(event) => {
                    if let DisplayEvent::WindowCreated { surface }
                    | DisplayEvent::Resized { surface } = event
                    {
                        self.apply(WindowInput::SurfaceChanged(surface))?;
                    }
                    self.backlog.push_back(EngineData::FromDriver(event));
                }
                DriverEmit::Blitted(window) => self.apply(WindowInput::Released(window))?,
            }
        }
        assert!(
            self.out.emits.is_empty(),
            "unexpected reentrant driver output"
        );
        self.out.emits = emits;
        if let Some(tick) = self.out.refresh.take() {
            self.engine_handle.waker().wake();
            self.apply(VsyncInput::Data(tick))?;
        }
        self.apply(WindowInput::EndBatch)?;
        self.deliver();
        Ok(())
    }

    /// Hand the engine what it has room for.
    fn deliver(&mut self) {
        while let Some(msg) = self.backlog.pop_front() {
            let mut port = Some(Message::Data(msg));
            match send_port(&mut port, &self.engine_handle) {
                Flush::Done => {}
                Flush::Blocked => {
                    if let Some(Message::Data(msg)) = port {
                        self.backlog.push_front(msg);
                    }
                    // No refresh is read until this fits.
                    self.engine_handle.waker().wake();
                    return;
                }
                Flush::Disconnected => panic!("platform lost engine"),
            }
        }
    }
}

impl<Ops: PlatformOps> Actor<DisplayData, DisplayControl, DisplayMgmt> for PlatformActor<Ops> {
    fn handle_data(&mut self, msg: DisplayData) -> HandlerResult {
        match msg {
            DisplayData::Present { window } => self.apply(WindowInput::Present(window))?,
            DisplayData::PresentAudio { .. } => self.ops.handle_data(msg, &mut self.out)?,
        }
        self.flush()
    }
    fn handle_control(&mut self, msg: DisplayControl) -> HandlerResult {
        match msg {
            DisplayControl::Pacing(cmd) => self.apply(VsyncInput::Control(cmd))?,
            DisplayControl::Rendered(sample) => self.apply(VsyncInput::Management(sample))?,
            other => self.ops.handle_control(other, &mut self.out)?,
        }
        self.flush()
    }
    fn handle_management(&mut self, msg: DisplayMgmt) -> HandlerResult {
        match msg {
            DisplayMgmt::RequestWindow => self.apply(WindowInput::Request)?,
            other => self.ops.handle_management(other, &mut self.out)?,
        }
        self.flush()
    }
    fn handle_os(&mut self, status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        self.deliver();
        if !self.backlog.is_empty() {
            std::thread::yield_now();
            return Ok(ActorStatus::Busy);
        }
        let status = self.ops.handle_os(status, &mut self.out)?;
        self.flush()?;
        Ok(status)
    }
}

impl<Ops: PlatformOps> Platform for PlatformActor<Ops> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vsync_actor::{Refresh, VsyncCommand};
    use std::time::{Duration, Instant};

    #[test]
    fn virtual_refreshes_drive_the_platform_without_a_window_server() {
        let mut platform = PlatformCore {
            keeper: WindowKeeper::new(1),
            vsync: vsync_actor::started(60.),
        };
        assert!(matches!(
            platform
                .step(
                    WindowInput::SurfaceChanged(crate::display::messages::Surface {
                        id: crate::display::messages::WindowId::PRIMARY,
                        width_px: 20,
                        height_px: 10,
                        frame_width: 40,
                        frame_height: 20,
                        scale: 2.,
                    })
                    .into()
                )
                .unwrap(),
            Effect::Idle
        ));
        let start = Instant::now();
        let interval = Duration::from_secs_f64(1. / 120.);
        let mut count = 0;
        for index in 0..480 {
            let t = start + interval * index;
            let sample = Refresh {
                timestamp: t,
                refresh_interval: interval,
                target_timestamp: t + interval,
            };
            let out = platform.step(VsyncInput::Data(sample).into()).unwrap();
            match out {
                Effect::Engine(EngineData::VSync {
                    target,
                    timestamp,
                    target_timestamp,
                    refresh_interval,
                }) => {
                    assert_eq!(target.surface.frame_width, 40);
                    assert_eq!(index % 2, 0);
                    assert_eq!(
                        (timestamp, target_timestamp, refresh_interval),
                        (t, t + interval, interval)
                    );
                    count += 1;
                    assert!(matches!(
                        platform
                            .step(VsyncInput::Control(VsyncCommand::ReturnToken).into())
                            .unwrap(),
                        Effect::Idle
                    ));
                }
                Effect::Idle => assert_eq!(index % 2, 1),
                _ => panic!("refresh emitted an unrelated platform effect"),
            }
        }
        assert_eq!(count, 240);
    }

    /// Has one event for every key it is given.
    struct Keys(std::sync::mpsc::Receiver<char>);
    impl PlatformOps for Keys {
        const FRAMES: usize = 1;
        fn allocate(
            &mut self,
            _: &crate::display::messages::Surface,
        ) -> crate::pixel::PlatformFrame {
            unreachable!("no window")
        }
        fn handle_data(&mut self, _: DisplayData, _: &mut DriverOut) -> HandlerResult {
            Ok(())
        }
        fn handle_control(&mut self, _: DisplayControl, _: &mut DriverOut) -> HandlerResult {
            Ok(())
        }
        fn handle_management(&mut self, _: DisplayMgmt, _: &mut DriverOut) -> HandlerResult {
            Ok(())
        }
        fn handle_os(
            &mut self,
            _: SystemStatus,
            out: &mut DriverOut,
        ) -> Result<ActorStatus, HandlerError> {
            for key in self.0.try_iter() {
                out.event(DisplayEvent::PasteData {
                    selection: crate::input::Selection::Primary,
                    text: key.into(),
                });
            }
            Ok(ActorStatus::Idle)
        }
    }

    #[test]
    fn a_full_engine_delays_events_without_holding_the_driver_or_reordering_them() {
        use crate::api::private::EngineControl;
        use crate::api::public::AppManagement;
        use actor_scheduler::ActorScheduler;

        #[derive(Default)]
        struct Heard(String);
        impl Actor<EngineData, EngineControl, AppManagement> for Heard {
            fn handle_data(&mut self, msg: EngineData) -> HandlerResult {
                if let EngineData::FromDriver(DisplayEvent::PasteData { text, .. }) = msg {
                    self.0.push_str(&text);
                }
                Ok(())
            }
            fn handle_control(&mut self, _: EngineControl) -> HandlerResult {
                Ok(())
            }
            fn handle_management(&mut self, _: AppManagement) -> HandlerResult {
                Ok(())
            }
            fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
                Ok(ActorStatus::Idle)
            }
        }

        let (keyboard, keys) = std::sync::mpsc::channel();
        let (to_engine, mut engine) = ActorScheduler::new(2, 2);
        let mut driver = PlatformActor::new(Keys(keys), to_engine);
        let press = |keys: &str| {
            keys.chars()
                .for_each(|key| keyboard.send(key).expect("ops"))
        };
        let mut heard = Heard::default();

        press("abcde");
        driver
            .handle_os(SystemStatus::Idle)
            .expect("reads the batch");
        press("f");
        assert_eq!(
            driver.handle_os(SystemStatus::Idle).expect("does not wait"),
            ActorStatus::Busy
        );
        driver
            .handle_control(DisplayControl::Bell)
            .expect("commands are still taken");
        while heard.0.len() < 6 {
            assert!(!engine.poll_once(&mut heard));
            driver.handle_os(SystemStatus::Idle).expect("delivers");
        }
        assert_eq!(heard.0, "abcdef");
    }
}
