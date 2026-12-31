//! The same draw transducer retains each backend's program until the extent changes.
use super::{game::PARAMETERS, simulation::Snapshot};
use actor_scheduler::{HandlerError, mealy::Transducer};
use pixelflow_graphics::render::scene::Scene;

pub(super) trait Binder {
    fn bind(&mut self, values: [f32; PARAMETERS]) -> Scene;
}

pub(super) struct Shader<P> {
    pub(super) program: P,
    pub(super) extent: [u32; 2],
}

/// Compose the application once for desktop, browser and replay.
pub(super) fn application<P: Binder>(
    audio: Option<super::simulation::Audio>,
    compile: fn([u32; 2]) -> Shader<P>,
) -> impl Transducer<Input = pixelflow_runtime::EngineEvent, Output = Option<Scene>> {
    super::simulation::Simulation::new(audio).then(
        Draw {
            compile,
            view: None,
        }
        .on_some(),
    )
}

struct Draw<P> {
    compile: fn([u32; 2]) -> Shader<P>,
    view: Option<Shader<P>>,
}
impl<P: Binder> Transducer for Draw<P> {
    type Input = Snapshot;
    type Output = Scene;
    fn step(&mut self, Snapshot { extent, values }: Snapshot) -> Result<Scene, HandlerError> {
        if self.view.as_ref().is_none_or(|v| v.extent != extent) {
            self.view = Some((self.compile)(extent));
        }
        Ok(self
            .view
            .as_mut()
            .expect("compiled scene")
            .program
            .bind(values))
    }
}
