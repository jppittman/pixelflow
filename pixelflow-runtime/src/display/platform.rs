use crate::api::private::{EngineActorHandle, EngineData};
use crate::display::messages::{DisplayControl, DisplayData, DisplayEvent, DisplayMgmt};
use crate::display::ops::{DriverEmit, DriverOut, PlatformOps};
use crate::display::window_keeper::{WindowInput, WindowKeeper, WindowOutput};
use crate::vsync_actor::{VsyncCore, VsyncInput, VsyncOutput};
use actor_scheduler::mealy::Transducer;
use actor_scheduler::{Actor, ActorStatus, HandlerError, HandlerResult, Message, SystemStatus};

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
    vsync: VsyncCore,
}
impl Transducer for PlatformCore {
    type Input = PlatformInput;
    type Output = Effect;
    fn step(&mut self, input: PlatformInput) -> Result<Effect, HandlerError> {
        Ok(match input {
            PlatformInput::Pacing(VsyncInput::Refresh(_)) if self.keeper.target().is_none() => {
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
pub struct PlatformActor<Ops: PlatformOps> {
    ops: Ops,
    engine_handle: EngineActorHandle,
    core: PlatformCore,
    audio: crate::audio::AudioWindows,
    /// Reused across steps so a step's emits can be drained without reallocating the buffer.
    out: DriverOut,
}

impl<Ops: PlatformOps> PlatformActor<Ops> {
    pub fn new(mut ops: Ops, engine_handle: EngineActorHandle) -> Self {
        ops.observe_refresh();
        Self {
            ops,
            engine_handle,
            core: PlatformCore {
                keeper: WindowKeeper::new(Ops::FRAMES),
                vsync: VsyncCore::started(f64::from(
                    crate::config::PerformanceConfig::default().target_fps,
                )),
            },
            audio: Default::default(),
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
            Effect::Engine(msg) => self
                .engine_handle
                .send(Message::Data(msg))
                .expect("platform lost engine"),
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
                    self.engine_handle
                        .send(Message::Data(EngineData::FromDriver(event)))
                        .expect("deliver platform event");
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
            self.apply(VsyncInput::Refresh(tick))?;
        }
        self.apply(WindowInput::EndBatch)
    }
}

impl<Ops: PlatformOps> Actor<DisplayData, DisplayControl, DisplayMgmt> for PlatformActor<Ops> {
    fn handle_data(&mut self, DisplayData::Present { window }: DisplayData) -> HandlerResult {
        self.apply(WindowInput::Present(window))?;
        self.flush()
    }
    fn handle_control(&mut self, msg: DisplayControl) -> HandlerResult {
        match msg {
            DisplayControl::Pacing(cmd) => self.apply(VsyncInput::Command(cmd))?,
            DisplayControl::Rendered(sample) => self.apply(VsyncInput::Rendered(sample))?,
            other => self.ops.handle_control(other, &mut self.out)?,
        }
        self.flush()
    }
    fn handle_management(&mut self, msg: DisplayMgmt) -> HandlerResult {
        match msg {
            DisplayMgmt::Audio(command) => self.audio.handle(command)?,
            DisplayMgmt::RequestWindow => self.apply(WindowInput::Request)?,
            other => self.ops.handle_management(other, &mut self.out)?,
        }
        self.flush()
    }
    fn handle_os(&mut self, status: SystemStatus) -> Result<ActorStatus, HandlerError> {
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
            vsync: VsyncCore::started(60.),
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
            let out = platform.step(VsyncInput::Refresh(sample).into()).unwrap();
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
                            .step(VsyncInput::Command(VsyncCommand::ReturnToken).into())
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
}
